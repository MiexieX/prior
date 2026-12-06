#!/usr/bin/env python
"""Build CFRR-v3 corrupted-prefix training data.

For train samples with new/resolved findings, remove prior-report sentences that
mention those changed findings.  The model must then generate the changed
content from the images instead of copying the outdated prior sentence.  Stable
findings keep their prior sentences (copying is desired).

A fraction `--corrupt_ratio` of changed samples is corrupted; the rest keep the
real prior.  Validation entries always use the real prior, so val A/B still
measures the real inference condition.

Usage:
  python local/tools/build_cfrr_v3_prefix.py \
    --ann_path data/mimic_cxr/cfrr_pilot_ann.json \
    --prior_map data/mimic_cxr/cfrr_pilot_prior_map.json \
    --label_path experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json \
    --out_map data/mimic_cxr/cfrr_v3_prior_map.json
"""
import argparse
import json
import os
import random
import re
import sys

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from change_utils import CHANGE_TARGET_NAMES, CheXbertBatchLabeler  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="data/mimic_cxr/cfrr_pilot_ann.json")
    p.add_argument("--prior_map", default="data/mimic_cxr/cfrr_pilot_prior_map.json")
    p.add_argument("--label_path",
                   default="experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json")
    p.add_argument("--out_map", default="data/mimic_cxr/cfrr_v3_prior_map.json")
    p.add_argument("--corrupt_ratio", type=float, default=0.5)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=9233)
    return p.parse_args()


def split_sentences(text):
    text = " ".join(str(text).split())
    if not text:
        return []
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def sid_of(item):
    return f'{item["subject_id"]}_{item["study_id"]}_{item["id"]}'


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    ann = json.load(open(args.ann_path, "r"))
    prior = json.load(open(args.prior_map, "r"))
    labels = json.load(open(args.label_path, "r"))["train"]

    changed_by_id = {}
    to_label = []  # (sid, sentences)
    for item in ann["train"]:
        sid = sid_of(item)
        text = prior.get(sid, "").strip()
        rec = labels.get(sid)
        if not text or not rec:
            continue
        changed = [j for j, c in enumerate(rec.get("change", [])) if c in (0, 1)]
        if not changed:
            continue
        sents = split_sentences(text)
        if not sents:
            continue
        changed_by_id[sid] = changed
        to_label.append((sid, sents))

    print(f"train samples with changed findings + prior: {len(to_label)}", flush=True)
    flat = [(sid, k, s) for sid, sents in to_label for k, s in enumerate(sents)]
    print(f"labeling {len(flat)} prior sentences ...", flush=True)
    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device,
                                   batch_size=args.batch_size)
    states = labeler.label([x[2] for x in flat])
    sent_states = {}
    for (sid, k, _), st in zip(flat, states):
        sent_states.setdefault(sid, {})[k] = st

    out = dict(prior)  # val/test entries stay real
    n_changed = n_corrupted = n_removed = 0
    for sid, changed in changed_by_id.items():
        n_changed += 1
        if rng.random() >= args.corrupt_ratio:
            continue
        sents = split_sentences(prior[sid])
        keep = []
        removed = 0
        for k, s in enumerate(sents):
            st = sent_states.get(sid, {}).get(k)
            drop = False
            if st is not None:
                for j in changed:
                    # any explicit mention (positive/negative/uncertain) is outdated
                    if st[j] in (1, 2, 3):
                        drop = True
                        break
            if drop:
                removed += 1
            else:
                keep.append(s)
        if removed:
            out[sid] = " ".join(keep).strip()
            n_corrupted += 1
            n_removed += removed

    with open(args.out_map, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    stats = {
        "train_samples": len(ann["train"]),
        "with_changed_findings": n_changed,
        "corrupted_samples": n_corrupted,
        "removed_sentences": n_removed,
        "corrupt_ratio": args.corrupt_ratio,
        "map_entries": len(out),
        "out_map": args.out_map,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
