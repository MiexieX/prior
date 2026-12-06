#!/usr/bin/env python
"""Sweep probe coverage / change weights on the 2k pilot (dev set).

For each (lambda, alpha) we select one candidate per sample with
    score = precision_w + lambda * coverage_w,  w = 1 + alpha * P(change)
where P(change) comes from the analytic state-transition of the
current/prior state probes.  CheXbert and NLG metrics are computed to
approximate RCB (RadGraph is nearly constant across selections).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import change_probe_verifier as cpv  # noqa: E402
from change_utils import CheXbertBatchLabeler, IGNORE  # noqa: E402
from metrics.f1chexbert import F1CheXbert  # noqa: E402
from metrics.metrics import compute_nlg_scores  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates_jsonl", default="/tmp/change_pilot/rerank/rerank_details.jsonl")
    p.add_argument("--label_path", default="/tmp/change_pilot/pilot_change_labels.json")
    p.add_argument("--cache_dir", default="/tmp/change_pilot/probe_cache")
    p.add_argument("--probe_dir", default="/tmp/change_pilot/probe_verify")
    p.add_argument("--ckpt_zoo_dir", default="checkpoints")
    p.add_argument("--out_dir", default="/tmp/change_pilot/probe_sweep")
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", default="test")
    p.add_argument("--alphas", nargs="+", type=float, default=[0.0, 1.0, 2.0, 4.0])
    p.add_argument("--lams", nargs="+", type=float, default=[0.5, 1.0, 1.5])
    p.add_argument("--radgraph_const", type=float, default=0.2968)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def change_counts(states, ref_cur, ref_chg, ref_valid):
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
    cache = cpv.load_cache(args.cache_dir, args.split)
    labels = json.load(open(args.label_path))[args.split]
    idx_by_id = {sid: i for i, sid in enumerate(cache["ids"])}
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))
    p_new = p_cur * (1 - p_pri)
    p_res = (1 - p_cur) * p_pri
    p_change = p_new + p_res

    rows = [json.loads(line) for line in open(args.candidates_jsonl, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    n_c = len(rows[0]["candidates"])

    labeler = CheXbertBatchLabeler(args.ckpt_zoo_dir, device=device, batch_size=64)
    flat = [t for r in rows for t in r["candidates"]]
    states = labeler.label(flat)
    print(f"rows={len(rows)}", flush=True)

    refs = [r["reference_report"] for r in rows]
    f1 = F1CheXbert(chexbert_checkpoint=os.path.join(args.ckpt_zoo_dir, "chexbert.pth"),
                    model_checkpoint=os.path.join(args.ckpt_zoo_dir, "google-bert", "bert-base-uncased"),
                    tokenizer_checkpoint=os.path.join(args.ckpt_zoo_dir, "google-bert", "bert-base-uncased"))
    f1.refs_filename = os.path.join(args.out_dir, "refs_chexbert.txt")

    def evaluate(idxs):
        texts = [rows[i]["candidates"][k] for i, k in enumerate(idxs)]
        c_all = n_all = c_nr = n_nr = 0
        for i, k in enumerate(idxs):
            lab = labels.get(rows[i]["id"]) or {}
            ref_cur, ref_chg = lab.get("current_state"), lab.get("change")
            if not ref_cur or not ref_chg:
                continue
            ref_valid = [j for j in range(cpv.NUM_FINDINGS)
                         if ref_cur[j] is not None and ref_chg[j] != IGNORE]
            c, n, cn, nn = change_counts(states[i * n_c + k], ref_cur, ref_chg, ref_valid)
            c_all += c; n_all += n; c_nr += cn; n_nr += nn
        _, _, cr, _ = f1(hyps=texts, refs=refs)
        nlg = compute_nlg_scores(refs, texts)
        return {
            "change_acc": c_all / n_all if n_all else None,
            "new_resolved_recall": c_nr / n_nr if n_nr else None,
            "chexbert_all_micro_f1": cr["micro avg"]["f1-score"],
            "chexbert_5_micro_f1": None,
            "BLEU_4": nlg["BLEU_4"],
            "CIDEr": nlg["CIDer"],
            "METEOR": nlg["METEOR"],
            "ROUGE_L": nlg["ROUGE_L"],
        }

    results = {}
    # reference selections
    results["candidate0"] = evaluate([0] * len(rows))
    results["consensus"] = evaluate([int(np.argmax(r["candidate_scores"])) for r in rows])

    for alpha in args.alphas:
        for lam in args.lams:
            name = f"lam{lam}_a{alpha}"
            idxs = []
            for ri, r in enumerate(rows):
                if r["id"] in idx_by_id:
                    i = idx_by_id[r["id"]]
                    lab = labels.get(r["id"]) or {}
                    w = (1.0 + alpha * p_change[i]) if lab.get("has_prior") else np.ones(cpv.NUM_FINDINGS)
                    p = p_cur[i]
                else:
                    w = np.ones(cpv.NUM_FINDINGS)
                    p = np.full(cpv.NUM_FINDINGS, 0.5)
                cs = [cpv.score_candidate(states[ri * n_c + k], p, "change_composite", lam, weights=w)
                      for k in range(n_c)]
                idxs.append(int(np.argmax(cs)))
            results[name] = evaluate(idxs)
            results[name]["rcb_proxy"] = (args.radgraph_const + results[name]["chexbert_all_micro_f1"]
                                          + results[name]["BLEU_4"])
            print(f"{name}: RCB_proxy={results[name]['rcb_proxy']:.4f} "
                  f"CheXall={results[name]['chexbert_all_micro_f1']:.4f} "
                  f"B4={results[name]['BLEU_4']:.4f} "
                  f"CIDEr={results[name]['CIDEr']:.4f} "
                  f"change={results[name]['change_acc']:.4f} "
                  f"NR={results[name]['new_resolved_recall']:.4f}", flush=True)

    with open(os.path.join(args.out_dir, "sweep.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    ranked = sorted([(k, v) for k, v in results.items() if "rcb_proxy" in v],
                    key=lambda kv: kv[1]["rcb_proxy"], reverse=True)
    lines = ["# Probe score sweep (2k dev)", "",
             "| config | RCB proxy | CheX-all | BLEU-4 | CIDEr | change acc | NR recall |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in ranked:
        lines.append(f"| {k} | {v['rcb_proxy']:.4f} | {v['chexbert_all_micro_f1']:.4f} | "
                     f"{v['BLEU_4']:.4f} | {v['CIDEr']:.4f} | {v['change_acc']:.4f} | "
                     f"{v['new_resolved_recall']:.4f} |")
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
