#!/usr/bin/env python
"""Paired bootstrap significance for two report-generation selections.

Compares a baseline selection (e.g., consensus rerank) with a new selection
(e.g., DCVR probe rerank) on the same test samples:
  - CheXbert-all micro F1 (per-sample TP/FP/FN, resampled)
  - RadGraph partial (per-sample rewards, resampled)
  - change accuracy / new-resolved recall (per-sample counts, resampled)

Usage:
  python local/tools/significance_bootstrap.py \
    --base_csv experiments/C_consensus_rerank_full/selected_reports.csv \
    --mine_csv experiments/DCVR_v3_full/probe_composite_reports.csv \
    --label_path /tmp/change_pilot/full_change_labels.json \
    --out_dir experiments/DCVR_v3_full/significance
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from change_utils import CheXbertBatchLabeler, IGNORE  # noqa: E402
from metrics.Radgraph import F1RadGraph  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_csv", required=True)
    p.add_argument("--mine_csv", required=True)
    p.add_argument("--label_path", default="/tmp/change_pilot/full_change_labels.json")
    p.add_argument("--split", default="test")
    p.add_argument("--ckpt_zoo_dir", default="checkpoints")
    p.add_argument("--out_dir", default="experiments/significance")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=9233)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


# official F1CheXbert "rrg" mode: 0/2 -> 0 (absent/blank), 1/3 -> 1 (present/uncertain)
def label_id(cid):
    return 1 if cid in (1, 3) else 0


def per_sample_chexbert_counts(ref_states, hyp_states, n_find=14):
    """counts[i] = [TP, FP, FN] over 14 findings (positive class = present).

    Matches sklearn multilabel micro avg used by F1CheXbert: 0/0 is a true
    negative and does not enter TP/FP/FN.
    """
    counts = np.zeros((len(ref_states), 3), dtype=np.float64)
    for i, (r, h) in enumerate(zip(ref_states, hyp_states)):
        for j in range(n_find):
            a, b = label_id(r[j]), label_id(h[j])
            if a == 1 and b == 1:
                counts[i, 0] += 1
            elif a == 0 and b == 1:
                counts[i, 1] += 1
            elif a == 1 and b == 0:
                counts[i, 2] += 1
    return counts


def micro_f1(counts):
    tp = counts[:, 0].sum()
    fp = counts[:, 1].sum()
    fn = counts[:, 2].sum()
    p = tp / max(tp + fp, 1e-9)
    r = tp / max(tp + fn, 1e-9)
    return 2 * p * r / max(p + r, 1e-9)


def per_sample_change_counts(states, ref_cur, ref_chg, ids, labels):
    n = len(states)
    correct = np.zeros(n)
    n_all = np.zeros(n)
    correct_nr = np.zeros(n)
    n_nr = np.zeros(n)
    for i, sid in enumerate(ids):
        lab = labels.get(sid) or {}
        rc, rch = lab.get("current_state"), lab.get("change")
        if not rc or not rch:
            continue
        s = states[i]
        for j in range(13):
            if rc[j] is None or rch[j] == IGNORE:
                continue
            n_all[i] += 1
            if rch[j] in (0, 1):
                n_nr[i] += 1
            b = 1 if s[j] == 1 else (0 if s[j] == 2 else None)
            ok = int(b is not None and b == int(rc[j]))
            correct[i] += ok
            if rch[j] in (0, 1):
                correct_nr[i] += ok
    return np.stack([correct, n_all, correct_nr, n_nr], axis=1)


def boot_diff(counts_a, counts_b, fn, n_boot, rng):
    n = len(counts_a)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = fn(counts_b[idx]) - fn(counts_a[idx])
    return diffs


def summarize(diffs, point):
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return {"point_diff": float(point), "boot_mean": float(diffs.mean()),
            "ci95": [float(lo), float(hi)], "p_value": float(min(p, 1.0))}


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    base = pd.read_csv(args.base_csv)
    mine = pd.read_csv(args.mine_csv)
    base = base.set_index("dicom_id")
    mine = mine.set_index("dicom_id")
    common = [x for x in base.index if x in mine.index]
    base = base.loc[common]
    mine = mine.loc[common]
    refs = base["reference_report"].astype(str).tolist()
    hyps_a = base["generated_report"].astype(str).tolist()
    hyps_b = mine["generated_report"].astype(str).tolist()
    ids = [str(x) for x in common]
    print(f"aligned samples: {len(ids)}", flush=True)

    labeler = CheXbertBatchLabeler(args.ckpt_zoo_dir, device=device, batch_size=64)
    states = labeler.label(refs + hyps_a + hyps_b)
    n = len(ids)
    ref_states = states[:n]
    a_states = states[n:2 * n]
    b_states = states[2 * n:]
    del labeler
    torch.cuda.empty_cache()

    c_ref = per_sample_chexbert_counts(ref_states, ref_states)
    c_a = per_sample_chexbert_counts(ref_states, a_states)
    c_b = per_sample_chexbert_counts(ref_states, b_states)
    f1_a, f1_b = micro_f1(c_a), micro_f1(c_b)
    print(f"CheXbert all micro F1: base={f1_a:.4f} mine={f1_b:.4f}", flush=True)

    # RadGraph partial per-sample rewards (all levels, use partial index 1)
    rg = F1RadGraph(reward_level="all", model_path=os.path.join(args.ckpt_zoo_dir, "radgraph"))
    _, rew_a, _, _ = rg(hyps=hyps_a, refs=refs)
    _, rew_b, _, _ = rg(hyps=hyps_b, refs=refs)
    rg_a = np.asarray(rew_a[1], dtype=np.float64)
    rg_b = np.asarray(rew_b[1], dtype=np.float64)
    print(f"RadGraph partial: base={rg_a.mean():.4f} mine={rg_b.mean():.4f}", flush=True)

    labels = json.load(open(args.label_path))[args.split]
    ch_a = per_sample_change_counts(a_states, None, None, ids, labels)
    ch_b = per_sample_change_counts(b_states, None, None, ids, labels)

    def change_acc(c):
        return c[:, 0].sum() / max(c[:, 1].sum(), 1e-9)

    def nr_recall(c):
        return c[:, 2].sum() / max(c[:, 3].sum(), 1e-9)

    results = {
        "n_samples": n,
        "chexbert_all_micro_f1": {
            "base": float(f1_a), "mine": float(f1_b),
            **summarize(boot_diff(c_a, c_b, micro_f1, args.n_boot, rng),
                        f1_b - f1_a),
        },
        "radgraph_partial": {
            "base": float(rg_a.mean()), "mine": float(rg_b.mean()),
            **summarize(boot_diff(rg_a[:, None], rg_b[:, None], lambda x: x[:, 0].mean(),
                                  args.n_boot, rng), rg_b.mean() - rg_a.mean()),
        },
        "change_acc": {
            "base": float(change_acc(ch_a)), "mine": float(change_acc(ch_b)),
            **summarize(boot_diff(ch_a, ch_b, change_acc, args.n_boot, rng),
                        change_acc(ch_b) - change_acc(ch_a)),
        },
        "new_resolved_recall": {
            "base": float(nr_recall(ch_a)), "mine": float(nr_recall(ch_b)),
            **summarize(boot_diff(ch_a, ch_b, nr_recall, args.n_boot, rng),
                        nr_recall(ch_b) - nr_recall(ch_a)),
        },
    }

    with open(os.path.join(args.out_dir, "significance.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    lines = ["# Paired bootstrap significance", "",
             f"- samples: {n}", f"- bootstrap: {args.n_boot}", "",
             "| metric | base | mine | diff | 95% CI | p |", "|---|---:|---:|---:|---|---:|"]
    for k, v in results.items():
        if not isinstance(v, dict):
            continue
        lines.append(f"| {k} | {v['base']:.4f} | {v['mine']:.4f} | {v['point_diff']:+.4f} | "
                     f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_value']:.4f} |")
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
