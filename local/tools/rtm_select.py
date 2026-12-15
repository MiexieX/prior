#!/usr/bin/env python
"""Reportability-aware candidate selection with the RTM.

Uses the trained RTM p(r_t) to score and select among the MVCF 12-candidate
pool.  No text is edited; the selected report is one of the existing candidates.
This is the selection pivot after the completion pilot.

Configs written to out_dir/selected/:
  candidate0
  fused_<lam>_<alpha>       fused anchor/aux mention p (MVCF baseline)
  rtm_<lam>_<alpha>         RTM p
  fusion_<beta>_<lam>_<alpha>  z(fused score) + beta * z(RTM score)

Usage:
  CUDA_VISIBLE_DEVICES=2 python local/tools/rtm_select.py \
    --candidates_jsonl experiments/mimic_cxr/ablations/mvcf/full/val_merged12.jsonl \
    --rtm_npz experiments/mimic_cxr/reportability/rtm_pilot/rtm_p_cur_val.npz \
    --fused_npz experiments/mimic_cxr/aux_cache/pcur_val_max.npz \
    --split val \
    --out_dir experiments/mimic_cxr/reportability/rtm_select_val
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

N_FIND = len(CHANGE_TARGET_NAMES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates_jsonl", required=True)
    p.add_argument("--rtm_npz", required=True)
    p.add_argument("--fused_npz", default=None,
                   help="optional fused anchor/aux mention p (MVCF baseline)")
    p.add_argument("--split", default="val")
    p.add_argument("--label_path",
                   default="experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json")
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--presence_probe",
                   default="experiments/mimic_cxr/probes_240k/probe_verify/probes.pt")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lam", nargs="+", type=float, default=[1.5])
    p.add_argument("--alpha", nargs="+", type=float, default=[1.0])
    p.add_argument("--beta", nargs="+", type=float, default=[1.0])
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    return {sid: i for i, sid in enumerate(ids)}, z["p"]


def zscore(a):
    a = np.asarray(a, dtype=np.float64)
    std = a.std()
    if std < 1e-8:
        return np.zeros_like(a)
    return (a - a.mean()) / std


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out_dir, "selected"), exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    rows = [json.loads(line) for line in open(args.candidates_jsonl, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    print(f"rows={len(rows)} candidates/row={len(rows[0]['candidates'])}", flush=True)

    rtm_map, rtm_p = load_npz(args.rtm_npz)
    fused_map = fused_p = None
    if args.fused_npz:
        fused_map, fused_p = load_npz(args.fused_npz)

    # Change weights and has_prior from the presence probes/labels.
    cache = cpv.load_cache(args.cache_dir, args.split)
    ckpt = torch.load(args.presence_probe, map_location="cpu", weights_only=False)
    models, scaler = cpv.load_probes(args.presence_probe, device,
                                     int(ckpt.get("hidden", 512)))
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))
    labels = json.load(open(args.label_path))[args.split]
    cache_idx = {sid: i for i, sid in enumerate(cache["ids"])}

    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=device, batch_size=args.batch_size)
    flat = [t for r in rows for t in r["candidates"]]
    print(f"labeling {len(flat)} candidates ...", flush=True)
    flat_states = labeler.label(flat)

    n_c = len(rows[0]["candidates"])
    per_row = []
    for ri, r in enumerate(rows):
        sid = r["id"]
        states = flat_states[ri * n_c:(ri + 1) * n_c]
        rec = labels.get(sid) or {}
        has_prior = bool(rec.get("has_prior"))
        if sid in rtm_map:
            p_rtm = rtm_p[rtm_map[sid]].astype(np.float64)
        else:
            p_rtm = np.full(N_FIND, 0.5, dtype=np.float64)
        if fused_map is not None and sid in fused_map:
            p_fused = fused_p[fused_map[sid]].astype(np.float64)
        else:
            p_fused = None
        if sid in cache_idx and has_prior:
            i = cache_idx[sid]
            qp = p_pri[i]
        else:
            qp = np.zeros(N_FIND, dtype=np.float64)
        # The change weight must use the same current probability as the score:
        # fused-p change for the fused baseline, RTM-p change for RTM.
        if has_prior:
            p_change_rtm = p_rtm * (1 - qp) + (1 - p_rtm) * qp
            p_change_fused = (p_fused * (1 - qp) + (1 - p_fused) * qp
                              if p_fused is not None else np.zeros(N_FIND))
        else:
            p_change_rtm = np.zeros(N_FIND, dtype=np.float64)
            p_change_fused = np.zeros(N_FIND, dtype=np.float64)
        per_row.append({
            "id": sid,
            "reference_report": r["reference_report"],
            "candidates": r["candidates"],
            "states": states,
            "p_rtm": p_rtm,
            "p_fused": p_fused,
            "p_change_rtm": p_change_rtm,
            "p_change_fused": p_change_fused,
            "has_prior": has_prior,
        })

    def pick_scores(scores):
        if scores is None:
            return 0
        scores = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(scores).any():
            return 0
        return int(np.argmax(scores))

    selections = {}
    # candidate0
    selections["candidate0"] = [0] * len(per_row)
    # score configs
    for lam in args.lam:
        for alpha in args.alpha:
            fused_scores, rtm_scores = [], []
            for r in per_row:
                w_rtm = (1.0 + alpha * r["p_change_rtm"]) if r["has_prior"] else np.ones(N_FIND)
                w_fused = (1.0 + alpha * r["p_change_fused"]) if r["has_prior"] else np.ones(N_FIND)
                rtm_s = np.array([cpv.score_candidate(s, r["p_rtm"], "change_composite",
                                                      lam, weights=w_rtm) for s in r["states"]])
                rtm_scores.append(rtm_s)
                if r["p_fused"] is not None:
                    fused_s = np.array([cpv.score_candidate(s, r["p_fused"], "change_composite",
                                                            lam, weights=w_fused) for s in r["states"]])
                    fused_scores.append(fused_s)
                else:
                    fused_scores.append(None)
            selections[f"rtm_l{lam}_a{alpha}"] = [pick_scores(s) for s in rtm_scores]
            if fused_map is not None:
                selections[f"fused_l{lam}_a{alpha}"] = [pick_scores(s) for s in fused_scores]
                for beta in args.beta:
                    fused_scores_arr = [s if s is not None else f for s, f in
                                        zip(fused_scores, rtm_scores)]
                    fusion = [zscore(f) + beta * zscore(r_) for f, r_ in
                              zip(fused_scores_arr, rtm_scores)]
                    selections[f"fusion_b{beta}_l{lam}_a{alpha}"] = [pick_scores(s) for s in fusion]

    summary = {}
    for name, picks in selections.items():
        recs = []
        for r, k in zip(per_row, picks):
            recs.append({
                "dicom_id": r["id"],
                "reference_report": r["reference_report"],
                "generated_report": r["candidates"][k],
            })
        out_csv = os.path.join(args.out_dir, "selected", f"{name}_reports.csv")
        pd.DataFrame(recs).to_csv(out_csv, index=False)
        # distribution of selected candidate index
        hist = np.bincount(np.asarray(picks, dtype=np.int64), minlength=n_c).tolist()
        summary[name] = {"n": len(recs), "candidate_hist": hist, "csv": out_csv}
        print(f"{name}: n={len(recs)} hist={hist}", flush=True)

    with open(os.path.join(args.out_dir, "selection_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(selections)} selections -> {args.out_dir}/selected", flush=True)


if __name__ == "__main__":
    main()
