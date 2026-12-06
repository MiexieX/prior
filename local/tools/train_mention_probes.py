#!/usr/bin/env python
"""Train reportability-aware state probes.

The original DCVR probes ignore CheXbert-blank findings (-100).  Blank means
"the radiologist did not mention it", which the metric treats as absent, so the
probe learns image-level presence rather than report-worthiness.  This script
retrains the current/prior probes with blank -> 0 (mention supervision) while
keeping the transition probe unchanged (change labels still ignore blanks).

Usage:
  python local/tools/train_mention_probes.py \
    --cache_dir /tmp/change_pilot/probe_cache_240k \
    --label_path /tmp/change_pilot/full_240k_labels.json \
    --out_dir /tmp/change_pilot/probe_mention_240k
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
from change_utils import CHANGE_TARGET_NAMES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default="/tmp/change_pilot/probe_cache_240k")
    p.add_argument("--label_path", default="/tmp/change_pilot/full_240k_labels.json")
    p.add_argument("--out_dir", default="/tmp/change_pilot/probe_mention_240k")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--probe_batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=9233)
    return p.parse_args()


def build_mention_labels(label_map, ids):
    n = len(ids)
    j_count = len(CHANGE_TARGET_NAMES)
    cur = np.full((n, j_count), -100, dtype=np.int64)
    pri = np.full((n, j_count), -100, dtype=np.int64)
    chg = np.full((n, j_count), -100, dtype=np.int64)
    for i, sid in enumerate(ids):
        rec = label_map.get(sid)
        if not rec or not rec.get("has_prior"):
            continue
        for j in range(j_count):
            # mention supervision: explicit present -> 1, blank / negative -> 0
            cur[i, j] = 1 if rec["current_state"][j] == 1 else 0
            pri[i, j] = 1 if rec["prior_state"][j] == 1 else 0
            chg[i, j] = int(rec["change"][j])
    return cur, pri, chg


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cache_tr = cpv.load_cache(args.cache_dir, "train")
    cache_te = cpv.load_cache(args.cache_dir, "test")
    labels = json.load(open(args.label_path))
    cur_tr, pri_tr, chg_tr = build_mention_labels(labels["train"], cache_tr["ids"])
    cur_te, pri_te, chg_te = build_mention_labels(labels["test"], cache_te["ids"])

    keep_tr = (cur_tr >= 0).any(axis=1)
    keep_te = (cur_te >= 0).any(axis=1)
    for k in cache_tr:
        if k == "ids":
            cache_tr[k] = [x for x, keep in zip(cache_tr[k], keep_tr) if keep]
        else:
            cache_tr[k] = cache_tr[k][keep_tr]
    for k in cache_te:
        if k == "ids":
            cache_te[k] = [x for x, keep in zip(cache_te[k], keep_te) if keep]
        else:
            cache_te[k] = cache_te[k][keep_te]
    cur_tr, pri_tr, chg_tr = cur_tr[keep_tr], pri_tr[keep_tr], chg_tr[keep_tr]
    cur_te, pri_te, chg_te = cur_te[keep_te], pri_te[keep_te], chg_te[keep_te]
    print(f"mention-probe samples: train={len(cur_tr)} test={len(cur_te)}")

    n = len(cur_tr)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_va = max(1, int(n * args.val_ratio))
    va_idx, tr_idx = perm[:n_va], perm[n_va:]

    f_cur_tr, f_cur_va, f_cur_te = cpv.standardize(
        cache_tr["f_cur"][tr_idx], [cache_tr["f_cur"][va_idx], cache_te["f_cur"]])
    f_pri_tr, f_pri_va, f_pri_te = cpv.standardize(
        cache_tr["f_pri"][tr_idx], [cache_tr["f_pri"][va_idx], cache_te["f_pri"]])

    model_cur, m_cur = cpv.train_one_probe(
        "current", f_cur_tr, cur_tr[tr_idx], f_cur_va, cur_tr[va_idx], f_cur_te, cur_te,
        "bce", args)
    model_pri, m_pri = cpv.train_one_probe(
        "prior", f_pri_tr, pri_tr[tr_idx], f_pri_va, pri_tr[va_idx], f_pri_te, pri_te,
        "bce", args)

    def trans_features(fc, fp):
        d = fc - fp
        return np.concatenate([fc, fp, d, np.abs(d)], axis=1)

    x_tr = trans_features(f_cur_tr, f_pri_tr)
    x_va = trans_features(f_cur_va, f_pri_va)
    x_te = trans_features(f_cur_te, f_pri_te)
    model_chg, m_chg = cpv.train_one_probe(
        "transition", x_tr, chg_tr[tr_idx], x_va, chg_tr[va_idx], x_te, chg_te, "ce", args)

    torch.save({
        "current": model_cur.state_dict(),
        "prior": model_pri.state_dict(),
        "transition": model_chg.state_dict(),
        "scaler": {
            "cur_mean": cache_tr["f_cur"][tr_idx].mean(axis=0),
            "cur_std": cache_tr["f_cur"][tr_idx].std(axis=0) + 1e-6,
            "pri_mean": cache_tr["f_pri"][tr_idx].mean(axis=0),
            "pri_std": cache_tr["f_pri"][tr_idx].std(axis=0) + 1e-6,
        },
        "hidden": args.hidden,
        "num_findings": cpv.NUM_FINDINGS,
    }, os.path.join(args.out_dir, "probes.pt"))
    metrics = {"mention_current": m_cur, "mention_prior": m_pri, "transition": m_chg}
    with open(os.path.join(args.out_dir, "probe_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    for name in ["mention_current", "mention_prior", "transition"]:
        m = metrics[name]
        print(name, {k: v for k, v in m.items() if k != "per_finding"})
    print("saved", os.path.join(args.out_dir, "probes.pt"))


if __name__ == "__main__":
    main()
