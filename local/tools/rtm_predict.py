#!/usr/bin/env python
"""Apply a trained RTM checkpoint to a split and save p(r_t) scores.

The output npz has the same interface as the p_cur override in
reconcile_reports.py / probe_rerank_select.py:

  ids : [N] sample ids
  p   : [N, 13] reportability probabilities

Usage:
  CUDA_VISIBLE_DEVICES=2 python local/tools/rtm_predict.py \
    --model experiments/mimic_cxr/reportability/rtm_pilot/model.pt \
    --split test \
    --out experiments/mimic_cxr/reportability/rtm_pilot/rtm_p_cur_test.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import change_probe_verifier as cpv  # noqa: E402
from rtm_pilot import (  # noqa: E402
    FEATURE_NAMES,
    RTMTransformer,
    apply_scaler,
    build_split,
    load_probe_scores,
    predict,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--label_path",
                   default="experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json")
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--presence_probe",
                   default="experiments/mimic_cxr/probes_240k/probe_verify/probes.pt")
    p.add_argument("--mention_probe",
                   default="experiments/mimic_cxr/probes_240k/probe_mention/probes.pt")
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    variant = ckpt["variant"]
    scaler = ckpt["scaler"]
    feature_names = scaler["features"]
    in_dim = len(feature_names)

    cache = cpv.load_cache(args.cache_dir, args.split)
    labels = json.load(open(args.label_path))[args.split]
    p_cur_state, p_pri_state = load_probe_scores(cache, args.presence_probe, device)
    p_cur_mention, _ = load_probe_scores(cache, args.mention_probe, device)
    split = build_split(cache, labels, p_cur_state, p_pri_state, p_cur_mention)

    idx = [FEATURE_NAMES.index(f) for f in feature_names]
    X = apply_scaler(split["features"][..., idx], scaler["mean"], scaler["std"])

    model = RTMTransformer(
        in_dim=in_dim,
        d_model=ckpt["args"].get("d_model", 128),
        nhead=ckpt["args"].get("nhead", 4),
        layers=ckpt["args"].get("layers", 2),
        dropout=ckpt["args"].get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    p = predict(model, X, device=device)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, ids=np.array(split["ids"]), p=p.astype(np.float32))
    print(f"variant={variant} split={args.split} n={len(split['ids'])} "
          f"p_mean={p.mean():.4f} -> {args.out}")


if __name__ == "__main__":
    main()
