#!/usr/bin/env python
"""Offline probe-guided rerank selection on saved candidates.

Loads the 2k pilot candidates, scores each candidate with
  - CheXbert clinical consensus (existing C baseline)
  - decoupled visual state probe (precision / composite / change-weighted)
and evaluates the selected reports with the standard metric suite.

Usage:
  python local/tools/probe_rerank_select.py \
    --candidates_jsonl /tmp/change_pilot/rerank/rerank_details.jsonl \
    --out_dir /tmp/change_pilot/probe_rerank
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import change_probe_verifier as cpv  # noqa: E402
from change_utils import CheXbertBatchLabeler, IGNORE  # noqa: E402
from metrics.metrics import compute_all_scores  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates_jsonl", default="/tmp/change_pilot/rerank/rerank_details.jsonl")
    p.add_argument("--ann_path", default="/tmp/change_pilot/pilot_ann.json")
    p.add_argument("--label_path", default="/tmp/change_pilot/pilot_change_labels.json")
    p.add_argument("--cache_dir", default="/tmp/change_pilot/probe_cache")
    p.add_argument("--pcur_npz", default=None,
                   help="optional npz with ids + p to override current-state scores")
    p.add_argument("--cache_split", default="test")
    p.add_argument("--labels_key", default="test")
    p.add_argument("--probe_dir", default="/tmp/change_pilot/probe_verify")
    p.add_argument("--prev_scores", default="/tmp/change_pilot/rerank/scores.json")
    p.add_argument("--lam", type=float, default=0.5, help="coverage weight")
    p.add_argument("--alpha", type=float, default=2.0, help="change weighting strength")
    p.add_argument("--transition", choices=["analytic", "trained"], default="analytic")
    p.add_argument("--exclude_ids", default=None, help="txt file of ids to skip")
    p.add_argument("--ckpt_zoo_dir", default="checkpoints")
    p.add_argument("--out_dir", default="/tmp/change_pilot/probe_rerank")
    p.add_argument("--device", default="cuda")
    p.add_argument("--alphas", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip_metrics", action="store_true")
    p.add_argument("--eval_modes", nargs="+",
                   default=["candidate0", "probe_change_composite", "combined_a1.0", "oracle_change"])
    return p.parse_args()


def zscore(arr):
    arr = np.asarray(arr, dtype=np.float64)
    std = arr.std()
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / std


def change_counts(states, ref_cur, ref_chg, ref_valid):
    """chexbert states -> (correct, n, correct_nr, n_nr)."""
    def cb(s):
        return 1 if s == 1 else (0 if s == 2 else None)
    c_all = n_all = c_nr = n_nr = 0
    for j in ref_valid:
        b = cb(states[j])
        n_all += 1
        ok = int(b is not None and b == int(ref_cur[j]))
        c_all += ok
        if ref_chg[j] in (0, 1):
            n_nr += 1
            c_nr += ok
    return c_all, n_all, c_nr, n_nr


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    ckpt = torch.load(os.path.join(args.probe_dir, "probes.pt"), map_location="cpu", weights_only=False)
    models, scaler = cpv.load_probes(os.path.join(args.probe_dir, "probes.pt"), device,
                                     int(ckpt.get("hidden", 512)))
    cache = cpv.load_cache(args.cache_dir, args.cache_split)
    labels = json.load(open(args.label_path))[args.labels_key]
    idx_by_id = {sid: i for i, sid in enumerate(cache["ids"])}

    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    if getattr(args, "pcur_npz", None):
        ext = np.load(args.pcur_npz, allow_pickle=True)
        ext_map = {str(sid): k for k, sid in enumerate(ext["ids"])}
        p_cur = np.stack([
            ext["p"][ext_map[sid]] if str(sid) in ext_map else p_cur[i]
            for i, sid in enumerate(cache["ids"])])
        print(f"overrode p_cur from {args.pcur_npz}", flush=True)
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    if args.transition == "analytic":
        p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))
        p_new = p_cur * (1 - p_pri)
        p_res = (1 - p_cur) * p_pri
        p_change = p_new + p_res
    else:
        d = f_cur - f_pri
        x_trans = np.concatenate([f_cur, f_pri, d, np.abs(d)], axis=1).astype(np.float32)
        p_trans = cpv.predict_transition(models["transition"], x_trans)
        p_change = p_trans[:, :, 0] + p_trans[:, :, 1]

    rows = [json.loads(line) for line in open(args.candidates_jsonl, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    if args.exclude_ids:
        exclude = set(x.strip() for x in open(args.exclude_ids) if x.strip())
        rows = [r for r in rows if r["id"] not in exclude]
        print(f"excluded {len(exclude)} ids, rows={len(rows)}", flush=True)
    n_c = len(rows[0]["candidates"])
    labeler = CheXbertBatchLabeler(args.ckpt_zoo_dir, device=device, batch_size=64)
    flat = [t for r in rows for t in r["candidates"]]
    flat_states = labeler.label(flat)
    print(f"rows={len(rows)} candidates/row={n_c}", flush=True)

    per_row = []
    for ri, r in enumerate(rows):
        states = flat_states[ri * n_c:(ri + 1) * n_c]
        cs = np.asarray(r["candidate_scores"], dtype=np.float64)
        lab = labels.get(r["id"]) or {}
        if r["id"] in idx_by_id:
            i = idx_by_id[r["id"]]
            p = p_cur[i]
            w = (1.0 + args.alpha * p_change[i]) if lab.get("has_prior") else np.ones(cpv.NUM_FINDINGS)
        else:
            p, w = np.full(cpv.NUM_FINDINGS, 0.5), np.ones(cpv.NUM_FINDINGS)
        pr = np.array([cpv.score_candidate(s, p, "precision") for s in states])
        co = np.array([cpv.score_candidate(s, p, "composite", args.lam) for s in states])
        cc = np.array([cpv.score_candidate(s, p, "change_composite", args.lam, weights=w) for s in states])

        # reference-based change accuracy (for oracle only)
        ref_cur = lab.get("current_state")
        ref_chg = lab.get("change")
        if ref_cur and ref_chg:
            ref_valid = [j for j in range(cpv.NUM_FINDINGS)
                         if ref_cur[j] is not None and ref_chg[j] != IGNORE]
            counts = [change_counts(s, ref_cur, ref_chg, ref_valid) for s in states]
            tacc = np.array([c[0] / c[1] if c[1] else 0.0 for c in counts])
        else:
            tacc = np.zeros(n_c)

        per_row.append({
            "id": r["id"],
            "reference_report": r["reference_report"],
            "candidates": r["candidates"],
            "consensus": cs,
            "probe_precision": pr,
            "probe_composite": co,
            "probe_change_composite": cc,
            "true_change_acc": tacc,
        })

    # build selections
    selections = {}

    def add_selection(name, pick_fn):
        idxs = [int(pick_fn(r)) for r in per_row]
        selections[name] = idxs

    add_selection("candidate0", lambda r: 0)
    add_selection("consensus", lambda r: int(np.argmax(r["consensus"])))
    add_selection("probe_composite", lambda r: int(np.argmax(r["probe_composite"])))
    add_selection("probe_change_composite", lambda r: int(np.argmax(r["probe_change_composite"])))
    add_selection("oracle_change", lambda r: int(np.argmax(r["true_change_acc"])))
    for alpha in args.alphas:
        name = f"combined_a{alpha}"
        def pick(r, a=alpha):
            return int(np.argmax(zscore(r["consensus"]) + a * zscore(r["probe_change_composite"])))
        add_selection(name, pick)

    # change metrics for every selection
    change_stats = {}
    for name, idxs in selections.items():
        c_all = n_all = c_nr = n_nr = 0
        for ri, (r, k) in enumerate(zip(per_row, idxs)):
            lab = labels.get(r["id"]) or {}
            ref_cur, ref_chg = lab.get("current_state"), lab.get("change")
            if not ref_cur or not ref_chg:
                continue
            ref_valid = [j for j in range(cpv.NUM_FINDINGS)
                         if ref_cur[j] is not None and ref_chg[j] != IGNORE]
            states = flat_states[ri * n_c + k]
            c, n, cn, nn = change_counts(states, ref_cur, ref_chg, ref_valid)
            c_all += c; n_all += n; c_nr += cn; n_nr += nn
        change_stats[name] = {
            "change_acc": c_all / n_all if n_all else None,
            "new_resolved_recall": c_nr / n_nr if n_nr else None,
            "n_findings": n_all,
            "n_new_resolved": n_nr,
        }

    with open(os.path.join(args.out_dir, "change_stats.json"), "w", encoding="utf-8") as f:
        json.dump(change_stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(change_stats, indent=2))

    # standard metrics for selected modes
    metric_args = {
        "chexbert_path": os.path.join(args.ckpt_zoo_dir, "chexbert.pth"),
        "bert_path": os.path.join(args.ckpt_zoo_dir, "google-bert", "bert-base-uncased"),
        "radgraph_path": os.path.join(args.ckpt_zoo_dir, "radgraph"),
    }
    results = {}
    for name, idxs in selections.items():
        texts = [per_row[i]["candidates"][k] for i, k in enumerate(idxs)]
        refs = [per_row[i]["reference_report"] for i in range(len(per_row))]
        ids = [per_row[i]["id"] for i in range(len(per_row))]
        pd.DataFrame({"dicom_id": ids, "reference_report": refs,
                      "generated_report": texts}).to_csv(
            os.path.join(args.out_dir, f"{name}_reports.csv"), index=False)

    if args.skip_metrics:
        print("skip metrics; selection csvs saved", args.out_dir)
        return
    for name in args.eval_modes:
        if name not in selections:
            continue
        idxs = selections[name]
        texts = [per_row[i]["candidates"][k] for i, k in enumerate(idxs)]
        refs = [per_row[i]["reference_report"] for i in range(len(per_row))]
        print(f"scoring {name} ...", flush=True)
        results[name] = compute_all_scores(refs, texts, metric_args)

    # include existing baseline / consensus scores when available
    prev = args.prev_scores
    if prev and os.path.exists(prev):
        with open(prev) as f:
            prev_scores = json.load(f)
        results["baseline_official_csv"] = prev_scores.get("baseline")
        results["consensus_existing"] = prev_scores.get("consensus_rerank")

    with open(os.path.join(args.out_dir, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    keys = ["Radgraph-partial", "chexbert_5_micro_f1", "chexbert_all_micro_f1",
            "BLEU_4", "METEOR", "ROUGE_L", "CIDer"]
    lines = ["# Probe-guided rerank selection", "",
             f"- samples: {len(per_row)}",
             f"- candidates per sample: {n_c}",
             f"- modes: {', '.join(results.keys())}", "",
             "## Change consistency (micro)", "",
             "| mode | change acc | new/resolved recall |", "|---|---:|---:|"]
    for name, st in change_stats.items():
        lines.append(f"| {name} | {st['change_acc']:.4f} | {st['new_resolved_recall']:.4f} |")
    lines += ["", "## Standard metrics", "",
              "| metric | " + " | ".join(results.keys()) + " |",
              "|---|" + "---:|" * len(results)]
    for k in keys:
        row = [f"| {k} "]
        for name in results:
            v = results[name].get(k) if results[name] else None
            row.append(f"| {v:.4f} " if v is not None else "| - ")
        lines.append("".join(row) + "|")
    lines += ["", "## RCB = RadGraph + BLEU-4 + CheX-all", "",
              "| mode | RB | RC | RCB |", "|---|---:|---:|---:|"]
    for name, v in results.items():
        if not v:
            continue
        rg, b4, cx = v["Radgraph-partial"], v["BLEU_4"], v["chexbert_all_micro_f1"]
        lines.append(f"| {name} | {rg + b4:.4f} | {rg + cx:.4f} | {rg + b4 + cx:.4f} |")
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
