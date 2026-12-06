#!/usr/bin/env python
"""Quantify the headroom for evidence-grounded report repair.

Given (a) the frozen DCVR probe scores for test current/prior images,
(b) the DCVR-selected report, and (c) reference-derived CheXbert states,
measure how many omissions / false assertions can be repaired by the image
evidence, at what precision, and what the resulting CheXbert micro-F1 would be.

This is a *ceiling* analysis: edits are applied at the label level (no text
generation), so it tells us whether a repair module is worth building.

Usage:
  python local/tools/analyze_repair_headroom.py \
    --labels /tmp/change_pilot/full_change_labels.json \
    --cache_dir /tmp/change_pilot/probe_cache_240k \
    --probe_path /tmp/change_pilot/probe_verify_240k/probes.pt \
    --reports_csv experiments/DCVR_v3_full/probe_change_composite_reports.csv \
    --out_dir experiments/repair_headroom
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import change_probe_verifier as cpv  # noqa: E402
from change_utils import CHANGE_TARGET_NAMES, CheXbertBatchLabeler  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="/tmp/change_pilot/full_change_labels.json")
    p.add_argument("--labels_key", default="test")
    p.add_argument("--cache_dir", default="/tmp/change_pilot/probe_cache_240k")
    p.add_argument("--cache_split", default="test")
    p.add_argument("--probe_path", default="/tmp/change_pilot/probe_verify_240k/probes.pt")
    p.add_argument("--pcur_npz", default=None,
                   help="optional npz with ids + p to override current-state scores")
    p.add_argument("--reports_csv",
                   default="experiments/DCVR_v3_full/probe_change_composite_reports.csv")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", default="experiments/repair_headroom")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--thresholds", nargs="+", type=float,
                   default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    return p.parse_args()


def rrg_state(chexbert_id):
    """Metric convention: 1/3 -> present, 0/2 -> absent."""
    return 1 if chexbert_id in (1, 3) else 0


def micro_counts(y, pred):
    """y/pred: int arrays of 0/1; returns tp, fp, fn."""
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, fn


def f1_from_counts(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else 2.0 * tp / denom


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- labels / probe scores -------------------------------------------------
    labels = json.load(open(args.labels))[args.labels_key]
    cache = np.load(os.path.join(args.cache_dir, f"{args.cache_split}.npz"), allow_pickle=True)
    ids = list(cache["ids"])
    reports = pd.read_csv(args.reports_csv)
    gen = dict(zip(reports["dicom_id"], reports["generated_report"]))

    probe_ckpt = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    hidden = probe_ckpt["hidden"]
    models, scaler = cpv.load_probes(args.probe_path, torch.device(args.device), hidden)
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_cur = cpv.predict_state(models["current"], f_cur)
    p_pri = cpv.predict_state(models["prior"], f_pri)

    if args.pcur_npz:
        ext = np.load(args.pcur_npz, allow_pickle=True)
        ext_map = {str(sid): k for k, sid in enumerate(ext["ids"])}
        p_cur = np.stack([
            ext["p"][ext_map[sid]] if sid in ext_map else np.full(len(CHANGE_TARGET_NAMES), 0.5)
            for sid in ids])

    keep = [i for i, sid in enumerate(ids)
            if sid in labels and labels[sid].get("has_prior") and sid in gen]
    print(f"samples with prior + labels + report: {len(keep)} / {len(ids)}")

    texts = [gen[ids[i]] for i in keep]
    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device,
                                   batch_size=args.batch_size)
    rep_states = labeler.label(texts)
    rep_raw = np.array([[int(s[j]) for j in range(len(CHANGE_TARGET_NAMES))]
                        for s in rep_states], dtype=np.int64)
    rep = np.vectorize(rrg_state)(rep_raw)

    y_cur = np.full((len(keep), len(CHANGE_TARGET_NAMES)), -1, dtype=np.int64)
    chg = np.full_like(y_cur, -100)
    pri_mention = np.zeros((len(keep), len(CHANGE_TARGET_NAMES)), dtype=np.int64)
    for row, i in enumerate(keep):
        rec = labels[ids[i]]
        for j in range(len(CHANGE_TARGET_NAMES)):
            v = rec["current_state"][j]
            # metric convention (rrg): blank / uncertain -> absent
            y_cur[row, j] = 1 if v == 1 else 0
            chg[row, j] = int(rec["change"][j])
            # prior report *mentions* the finding (present) -> reportable evidence
            pri_mention[row, j] = 1 if rec["prior_state"][j] == 1 else 0

    pc = p_cur[keep]
    pp = p_pri[keep]
    valid = y_cur >= 0
    print(f"valid (sample,finding) pairs: {int(valid.sum())}")

    # ---- baseline micro counts -------------------------------------------------
    base = micro_counts(y_cur[valid], rep[valid])
    base_f1 = f1_from_counts(*base)

    results = {
        "n_samples": len(keep),
        "n_pairs": int(valid.sum()),
        "baseline": {"tp": base[0], "fp": base[1], "fn": base[2], "micro_f1": base_f1},
        "oracle_repair": {},
        "rules": {},
    }

    # oracle: fix every mismatch using reference state
    rep_oracle = rep.copy()
    rep_oracle[valid] = y_cur[valid]
    tp, fp, fn = micro_counts(y_cur[valid], rep_oracle[valid])
    results["oracle_repair"] = {"tp": tp, "fp": fp, "fn": fn,
                                "micro_f1": f1_from_counts(tp, fp, fn)}

    # ---- threshold sweeps ------------------------------------------------------
    for direction in ["insert_present", "remove_present", "insert_new"]:
        rows = []
        for t in args.thresholds:
            if direction == "insert_present":
                fire = (pc > t) & (rep == 0) & valid
            elif direction == "remove_present":
                fire = (pc < 1.0 - t) & (rep == 1) & valid
            else:  # predicted new: current present, prior absent, report absent
                fire = (pc > t) & (pp < 1.0 - t) & (rep == 0) & valid

            rep2 = rep.copy()
            if direction == "insert_present" or direction == "insert_new":
                rep2[fire] = 1
            else:
                rep2[fire] = 0
            tp, fp, fn = micro_counts(y_cur[valid], rep2[valid])

            n_fire = int(fire.sum())
            n_correct = int((fire & (y_cur == (0 if direction == "remove_present" else 1))).sum())
            # among fired pairs, how many are true change (new/resolved)?
            n_change = int((fire & np.isin(chg, [0, 1])).sum())
            recall_target = None
            if direction == "insert_present":
                miss = (rep == 0) & (y_cur == 1) & valid
                recall_target = float((fire & miss).sum() / max(1, miss.sum()))
            elif direction == "remove_present":
                fp_mask = (rep == 1) & (y_cur == 0) & valid
                recall_target = float((fire & fp_mask).sum() / max(1, fp_mask.sum()))

            rows.append({
                "threshold": t,
                "fired": n_fire,
                "fired_examples": n_fire,
                "precision": float(n_correct / max(1, n_fire)),
                "true_change_among_fired": n_change,
                "recall_of_target_errors": recall_target,
                "micro_tp": tp, "micro_fp": fp, "micro_fn": fn,
                "micro_f1": f1_from_counts(tp, fp, fn),
                "delta_f1": f1_from_counts(tp, fp, fn) - base_f1,
            })
        results["rules"][direction] = rows

    # ---- per-finding breakdown at a mid threshold ------------------------------
    t = 0.8
    per_finding = []
    for j, name in enumerate(CHANGE_TARGET_NAMES):
        m = valid[:, j]
        if not m.any():
            continue
        fire = (pc[:, j] > t) & (rep[:, j] == 0) & m
        n = int(fire.sum())
        ok = int((fire & (y_cur[:, j] == 1)).sum())
        miss = (rep[:, j] == 0) & (y_cur[:, j] == 1) & m
        per_finding.append({
            "finding": name,
            "missed_present": int(miss.sum()),
            "fired_high_conf": n,
            "precision_at_fire": float(ok / max(1, n)),
            "miss_recall_at_fire": float((fire & miss).sum() / max(1, miss.sum())),
        })
    results["per_finding_t0.8"] = per_finding

    # ---- prior-report-conditioned insertion -----------------------------------
    # Does the prior report mentioning the finding tell us it is report-worthy now?
    cond = []
    for pm in [0, 1]:
        for t in args.thresholds:
            fire = (pc > t) & (rep == 0) & (pri_mention == pm)
            n = int(fire.sum())
            ok = int((fire & (y_cur == 1)).sum())
            rep2 = rep.copy()
            rep2[fire] = 1
            tp, fp, fn = micro_counts(y_cur[valid], rep2[valid])
            cond.append({
                "prior_mention": pm,
                "threshold": t,
                "fired": n,
                "precision": float(ok / max(1, n)),
                "micro_f1": f1_from_counts(tp, fp, fn),
                "delta_f1": f1_from_counts(tp, fp, fn) - base_f1,
            })
    results["prior_conditioned_insert"] = cond

    # ---- blank vs explicit-negative breakdown for insertion -------------------
    raw_break = []
    for raw in [0, 2, 3]:
        for t in args.thresholds:
            fire = (pc > t) & (rep_raw == raw) & (pri_mention == 1)
            n = int(fire.sum())
            ok = int((fire & (y_cur == 1)).sum())
            raw_break.append({"report_state": raw, "threshold": t, "fired": n,
                              "precision": float(ok / max(1, n))})
    results["insert_breakdown_by_report_state"] = raw_break

    # ---- combined remove + prior-gated insert --------------------------------
    comb = []
    for tr in args.thresholds:
        for ti in args.thresholds:
            fire_rm = (pc < 1.0 - tr) & (rep == 1)
            fire_in = (pc > ti) & (rep == 0) & (pri_mention == 1)
            rep2 = rep.copy()
            rep2[fire_rm] = 0
            rep2[fire_in] = 1
            tp, fp, fn = micro_counts(y_cur[valid], rep2[valid])
            comb.append({"t_remove": tr, "t_insert": ti,
                         "removed": int(fire_rm.sum()), "inserted": int(fire_in.sum()),
                         "micro_f1": f1_from_counts(tp, fp, fn),
                         "delta_f1": f1_from_counts(tp, fp, fn) - base_f1})
    comb.sort(key=lambda r: -r["delta_f1"])
    results["combined_top"] = comb[:10]
    results["combined_all"] = comb

    with open(os.path.join(args.out_dir, "repair_headroom.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---- human-readable summary ------------------------------------------------
    lines = []
    lines.append("# Evidence-grounded repair headroom (label-level ceiling)\n")
    lines.append(f"- samples with prior: {len(keep)}")
    lines.append(f"- valid (sample, finding) pairs: {int(valid.sum())}")
    lines.append(f"- baseline micro-F1: {base_f1:.4f} (TP={base[0]}, FP={base[1]}, FN={base[2]})")
    lines.append(f"- oracle label repair: {results['oracle_repair']['micro_f1']:.4f}\n")
    for direction, rows in results["rules"].items():
        lines.append(f"## {direction}\n")
        lines.append("| t | fired | precision | cover errors | micro-F1 | delta |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            rec = r["recall_of_target_errors"]
            rec_s = "n/a" if rec is None else f"{rec:.3f}"
            lines.append(
                f"| {r['threshold']} | {r['fired']} | {r['precision']:.3f} | "
                f"{rec_s} | {r['micro_f1']:.4f} | "
                f"{r['delta_f1']:+.4f} |")
        lines.append("")
    lines.append("## per-finding at t=0.8 (insertion)\n")
    lines.append("| finding | missed present | fired | precision | miss recall |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in per_finding:
        lines.append(f"| {r['finding']} | {r['missed_present']} | {r['fired_high_conf']} | "
                     f"{r['precision_at_fire']:.3f} | {r['miss_recall_at_fire']:.3f} |")
    lines.append("")
    lines.append("## prior-report-conditioned insertion\n")
    lines.append("| prior mentions | t | fired | precision | micro-F1 | delta |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in results["prior_conditioned_insert"]:
        lines.append(f"| {r['prior_mention']} | {r['threshold']} | {r['fired']} | "
                     f"{r['precision']:.3f} | {r['micro_f1']:.4f} | {r['delta_f1']:+.4f} |")
    lines.append("")
    lines.append("## insert breakdown by report state (prior mention=1, t=0.6)\n")
    lines.append("| CheXbert state | fired | precision |")
    lines.append("|---|---:|---:|")
    names = {0: "blank", 1: "present", 2: "negative", 3: "uncertain"}
    for r in results["insert_breakdown_by_report_state"]:
        if abs(r["threshold"] - 0.6) < 1e-9:
            lines.append(f"| {names.get(r['report_state'], r['report_state'])} | "
                         f"{r['fired']} | {r['precision']:.3f} |")
    lines.append("")
    lines.append("## combined veto + prior-gated insert (top 10)\n")
    lines.append("| t_remove | t_insert | removed | inserted | micro-F1 | delta |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in results["combined_top"]:
        lines.append(f"| {r['t_remove']} | {r['t_insert']} | {r['removed']} | "
                     f"{r['inserted']} | {r['micro_f1']:.4f} | {r['delta_f1']:+.4f} |")
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
