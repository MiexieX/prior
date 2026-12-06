#!/usr/bin/env python
"""Merge sharded rad-dino feature files produced by
`change_probe_verifier.py extract --offset ... --limit ...`.

Shards are named  <split>_off<offset>_n<count>.npz  and merged in offset order
into <cache_dir>/<split>.npz.

Usage:
  python local/tools/merge_probe_shards.py \
    --cache_dir experiments/mimic_cxr/probes_240k/cache --split train
"""
import argparse
import glob
import os
import re

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--delete_shards", action="store_true")
    args = p.parse_args()

    pattern = os.path.join(args.cache_dir, f"{args.split}_off*_n*.npz")
    files = glob.glob(pattern)

    def offset_of(path):
        m = re.search(rf"{re.escape(args.split)}_off(\d+)_n(\d+)\.npz", os.path.basename(path))
        return int(m.group(1)) if m else -1

    files = sorted([f for f in files if offset_of(f) >= 0], key=offset_of)
    if not files:
        raise SystemExit(f"no shards found for {args.split} in {args.cache_dir}")
    print("shards:", [(os.path.basename(f), offset_of(f)) for f in files])

    ids, f_cur, f_pri, has_prior = [], [], [], []
    expected = 0
    for f in files:
        off = offset_of(f)
        if off != expected:
            raise SystemExit(f"gap: expected offset {expected}, got {off} ({f})")
        z = np.load(f, allow_pickle=True)
        n = len(z["ids"])
        ids.extend(z["ids"].tolist())
        f_cur.append(z["f_cur"])
        f_pri.append(z["f_pri"])
        has_prior.append(z["has_prior"])
        expected += n
        print(f"  {os.path.basename(f)}: {n} samples")

    out = os.path.join(args.cache_dir, f"{args.split}.npz")
    np.savez(out,
             ids=np.array(ids),
             f_cur=np.concatenate(f_cur, axis=0).astype(np.float32),
             f_pri=np.concatenate(f_pri, axis=0).astype(np.float32),
             has_prior=np.concatenate(has_prior, axis=0))
    print(f"saved {out}: {len(ids)} samples")

    if args.delete_shards:
        for f in files:
            os.remove(f)
        print("shards removed")


if __name__ == "__main__":
    main()
