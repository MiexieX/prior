#!/usr/bin/env python
"""Diagnostic: does the auxiliary view improve the current-state probe?

Uses the existing mention probe on anchor features and on auxiliary-view
features, then compares per-finding AUC for anchor / aux / average / max.
No retraining.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import change_probe_verifier as cpv  # noqa: E402
from change_utils import CHANGE_TARGET_NAMES  # noqa: E402

N_FIND = len(CHANGE_TARGET_NAMES)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--aux_npz", required=True)
    p.add_argument("--probe_path", default="experiments/mimic_cxr/probes_240k/probe_mention/probes.pt")
    p.add_argument("--labels", default="experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json")
    p.add_argument("--labels_key", default="val")
    p.add_argument("--split", default="val")
    p.add_argument("--out_dir", default="experiments/mimic_cxr/ablations/aux_fusion")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cache = np.load(os.path.join(args.cache_dir, f"{args.split}.npz"), allow_pickle=True)
    ids = [str(x) for x in cache["ids"]]
    aux = np.load(args.aux_npz, allow_pickle=True)
    aux_ids = [str(x) for x in aux["ids"]]
    aux_map = {sid: i for i, sid in enumerate(aux_ids)}

    ckpt = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    models, scaler = cpv.load_probes(args.probe_path, torch.device(args.device), hidden)

    # anchor probe scores
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    p_anchor = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    # aux probe scores for the subset with aux features
    idx_aux = [i for i, sid in enumerate(ids) if sid in aux_map]
    f_aux = (aux["f_aux"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_aux = f_aux[[aux_map[ids[i]] for i in idx_aux]]
    p_aux = cpv.predict_state(models["current"], f_aux.astype(np.float32))

    labels = json.load(open(args.labels))[args.labels_key]
    y = np.full((len(ids), N_FIND), -1, dtype=np.int64)
    for i, sid in enumerate(ids):
        rec = labels.get(sid)
        if not rec:
            continue
        for j in range(N_FIND):
            v = rec["current_state"][j]
            if v is not None:
                y[i, j] = 1 if v == 1 else 0

    rows = []
    macro = {"anchor": [], "aux": [], "mean": [], "max": [], "w0.7": []}
    for j, name in enumerate(CHANGE_TARGET_NAMES):
        keep = [k for k, i in enumerate(idx_aux) if y[i, j] >= 0]
        if len(keep) < 20 or len(set(y[idx_aux[k], j] for k in keep)) < 2:
            continue
        yy = np.array([y[idx_aux[k], j] for k in keep])
        pa = p_anchor[[idx_aux[k] for k in keep], j]
        pu = p_aux[keep, j]
        scores = {
            "anchor": pa,
            "aux": pu,
            "mean": 0.5 * (pa + pu),
            "max": np.maximum(pa, pu),
            "w0.7": 0.7 * pa + 0.3 * pu,
        }
        row = {"finding": name, "n": len(keep)}
        for k, s in scores.items():
            a = float(roc_auc_score(yy, s))
            row[k] = a
            macro[k].append(a)
        rows.append(row)
    summary = {k: (float(np.mean(v)) if v else None) for k, v in macro.items()}
    print("samples with aux:", len(idx_aux), "/", len(ids))
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(f"{r['finding']:30s} n={r['n']:5d} anchor={r['anchor']:.4f} aux={r['aux']:.4f} "
              f"mean={r['mean']:.4f} max={r['max']:.4f} w0.7={r['w0.7']:.4f}")
    json.dump({"summary": summary, "per_finding": rows,
               "samples_with_aux": len(idx_aux), "samples": len(ids)},
              open(os.path.join(args.out_dir, "aux_fusion.json"), "w"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
