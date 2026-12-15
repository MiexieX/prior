#!/usr/bin/env python
"""Cross-view consensus selection for a merged anchor+aux candidate pool.

For each finding, compute the positive fraction among anchor candidates and
among aux candidates.  A finding is cross-view positive when both fractions
are high, and cross-view negative when both are low.  Candidates are scored by
agreement with this cross-view consensus, not by image probes.

This is a reference-free selector designed for view-diverse candidate pools.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from change_utils import CheXbertBatchLabeler  # noqa: E402

N_FIND = 13


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates_jsonl", required=True)
    p.add_argument("--ckpt_zoo_dir", default="checkpoints")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--pos_thr", type=float, default=0.5)
    p.add_argument("--neg_thr", type=float, default=0.2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = [json.loads(line) for line in open(args.candidates_jsonl, encoding="utf-8")]
    n_c = len(rows[0]["candidates"])
    labeler = CheXbertBatchLabeler(args.ckpt_zoo_dir, device=args.device, batch_size=args.batch_size)
    flat = [t for r in rows for t in r["candidates"]]
    states_all = labeler.label(flat)

    out = []
    for ri, r in enumerate(rows):
        states = states_all[ri * n_c:(ri + 1) * n_c]
        views = r.get("candidate_views") or ["anchor"] * n_c
        anchor_idx = [k for k, v in enumerate(views) if v == "anchor"]
        aux_idx = [k for k, v in enumerate(views) if v == "aux"]
        if not anchor_idx or not aux_idx:
            continue
        scores = []
        for k in range(n_c):
            s = 0.0
            n = 0
            for j in range(N_FIND):
                a = np.mean([1.0 if states[i][j] in (1, 3) else 0.0 for i in anchor_idx])
                u = np.mean([1.0 if states[i][j] in (1, 3) else 0.0 for i in aux_idx])
                pred = 1.0 if states[k][j] in (1, 3) else 0.0
                if a >= args.pos_thr and u >= args.pos_thr:
                    s += 1.0 if pred == 1.0 else -1.0
                    n += 1
                elif a <= args.neg_thr and u <= args.neg_thr:
                    s += 1.0 if pred == 0.0 else -1.0
                    n += 1
            scores.append(s / max(n, 1))
        k_best = int(np.argmax(scores))
        out.append({
            "id": r["id"],
            "reference_report": r["reference_report"],
            "selected_report": r["candidates"][k_best],
            "candidate0_report": r["candidates"][0],
            "best_index": k_best,
            "best_view": views[k_best],
        })

    pd.DataFrame({
        "dicom_id": [r["id"] for r in out],
        "reference_report": [r["reference_report"] for r in out],
        "generated_report": [r["selected_report"] for r in out],
    }).to_csv(os.path.join(args.out_dir, "consensus_reports.csv"), index=False)
    print(f"selected {len(out)} studies; best view counts:",
          {v: sum(1 for r in out if r["best_view"] == v) for v in set(r["best_view"] for r in out)})


if __name__ == "__main__":
    main()
