#!/usr/bin/env python
"""Build 5-class progression labels from reference reports (rule-based).

For each (study, finding), scan reference sentences that assert the finding and
extract a direction word:
  0 new, 1 worse, 2 improved, 3 stable, 4 resolved; -100 = no direction.

This is a noisy but cheap label source for a progression-probe pilot.
"""
import argparse
import json
import os
import random
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from change_utils import CHANGE_TARGET_NAMES, CheXbertBatchLabeler  # noqa: E402

N_FIND = len(CHANGE_TARGET_NAMES)
DIRS = ["new", "worse", "improved", "stable", "resolved"]
PRIORITY = ["new", "worse", "improved", "stable", "resolved"]
PATTERNS = {
    "resolved": r"\b(resolved|no longer|cleared|complete resolution)\b",
    "improved": r"\b(improved|improving|decreased|smaller|less|reduced|diminish|resolving|partial resolution)\b",
    "worse": r"\b(worsened|worsening|increased|larger|progressed|progression|greater|more prominent|increasing)\b",
    "new": r"\b(new|newly|developed|interval development)\b",
    "stable": r"\b(stable|unchanged|similar|no change|persistent)\b",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int, default=50000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_path", default="experiments/mimic_cxr/progression_labels_train50k.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=128)
    return p.parse_args()


def split_sentences(text):
    text = " ".join(str(text).split())
    if not text:
        return []
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def present_set(states):
    return {j for j in range(N_FIND) if states[j] in (1, 3)}


def directions(text):
    t = text.lower()
    return {k for k, pat in PATTERNS.items() if re.search(pat, t)}


def main():
    args = parse_args()
    ann = json.load(open(args.ann_path))[args.split]
    n = len(ann)
    if args.limit and args.limit < n:
        idx = sorted(random.Random(args.seed).sample(range(n), args.limit))
        items = [ann[i] for i in idx]
    else:
        items = ann
    print(f"split={args.split} selected={len(items)}/{n}", flush=True)

    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device, batch_size=args.batch_size)
    flat = []
    spans = []
    ids = []
    for it in items:
        text = it.get("findings") or it.get("impression") or ""
        sents = split_sentences(text)
        ids.append(f"{it['subject_id']}_{it['study_id']}_{it['id']}")
        spans.append((len(flat), len(flat) + len(sents)))
        flat.extend(sents)
    print(f"sentences to label={len(flat)}", flush=True)
    states = labeler.label(flat)

    labels = {}
    counts = {d: 0 for d in DIRS}
    none = 0
    multi = 0
    for k, sid in enumerate(ids):
        s, e = spans[k]
        per = [set() for _ in range(N_FIND)]
        for i in range(s, e):
            st = states[i]
            d = directions(flat[i])
            if not d:
                continue
            for j in present_set(st):
                per[j] |= d
        out = [-100] * N_FIND
        for j in range(N_FIND):
            if not per[j]:
                continue
            if len(per[j]) > 1:
                multi += 1
            for d in PRIORITY:
                if d in per[j]:
                    out[j] = DIRS.index(d)
                    counts[d] += 1
                    break
        if all(v == -100 for v in out):
            none += 1
        labels[sid] = out
    print("direction counts:", counts, "multi:", multi, "reports_with_none:", none, flush=True)
    json.dump({"split": args.split, "ids": ids, "labels": labels,
               "counts": counts, "multi": multi, "none_reports": none},
              open(args.out_path, "w"), ensure_ascii=False)
    print("wrote", args.out_path)


if __name__ == "__main__":
    main()
