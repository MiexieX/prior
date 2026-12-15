#!/usr/bin/env python
"""Fuse anchor-view and auxiliary-view mention-probe scores into one p_cur.

Usage:
  python local/tools/build_fused_pcur.py --split val --fusion max \
    --aux_npz experiments/mimic_cxr/aux_cache/val.npz \
    --out experiments/mimic_cxr/aux_cache/pcur_val_max.npz
"""
import argparse
import os
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import change_probe_verifier as cpv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--aux_npz", required=True)
    p.add_argument("--probe_path", default="experiments/mimic_cxr/probes_240k/probe_mention/probes.pt")
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", choices=["max", "mean", "w0.7"], default="max")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cache = np.load(os.path.join(args.cache_dir, f"{args.split}.npz"), allow_pickle=True)
    ids = [str(x) for x in cache["ids"]]
    aux = np.load(args.aux_npz, allow_pickle=True)
    aux_ids = [str(x) for x in aux["ids"]]
    aux_map = {sid: i for i, sid in enumerate(aux_ids)}

    ckpt = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    models, scaler = cpv.load_probes(args.probe_path, torch.device(args.device), hidden)

    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    p_anchor = cpv.predict_state(models["current"], f_cur.astype(np.float32))

    f_aux = (aux["f_aux"] - scaler["cur_mean"]) / scaler["cur_std"]
    p_aux = cpv.predict_state(models["current"], f_aux.astype(np.float32))

    p_fused = p_anchor.copy()
    for i, sid in enumerate(ids):
        if sid not in aux_map:
            continue
        pa = p_anchor[i]
        pu = p_aux[aux_map[sid]]
        if args.fusion == "max":
            p_fused[i] = np.maximum(pa, pu)
        elif args.fusion == "mean":
            p_fused[i] = 0.5 * (pa + pu)
        else:
            p_fused[i] = 0.7 * pa + 0.3 * pu

    np.savez(args.out, ids=np.array(ids), p=p_fused.astype(np.float32))
    print(f"saved {len(ids)} fused scores ({args.fusion}) -> {args.out}")


if __name__ == "__main__":
    main()
