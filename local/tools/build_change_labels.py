#!/usr/bin/env python
"""Build report-derived interval-change labels for PriorRG Stage 2.

For each sample with a prior image:
    prior report findings  -> CheXbert states (present/absent/uncertain/blank)
    current report findings -> CheXbert states
    change = new / resolved / stable / ignore

Output JSON:
    {split: {sample_id: {
        "has_prior": bool,
        "change": [13 ints],       # -100 = ignore
        "current_state": [13 ints],
        "prior_state": [13 ints],
    }}}
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from change_utils import (
    CHANGE_TARGET_NAMES,
    IGNORE,
    NUM_CHANGE_TARGETS,
    CheXbertBatchLabeler,
    binary_state,
    change_state,
    load_prior_findings,
    study_id_from_image_path,
)


def build_split(items, labeler, prior_lookup, limit=None):
    if limit:
        items = items[:limit]

    records = []
    texts = []
    index_map = []  # (record_index, "current"/"prior")

    for item in items:
        sample_id = f"{item['subject_id']}_{item['study_id']}_{item['id']}"
        prior = item.get("prior_study")
        prior_text = None
        has_prior_image = False
        if prior:
            latest = prior.get("latest_study")
            if latest:
                has_prior_image = True
                prior_text = latest.get("findings")
                if not prior_text:
                    sid = study_id_from_image_path(latest.get("image_path"))
                    prior_text = prior_lookup.get(sid)

        record = {
            "id": sample_id,
            "has_prior": has_prior_image,
            "current_labels": None,
            "prior_labels": None,
        }
        ri = len(records)
        records.append(record)

        texts.append(item.get("findings", "") or "")
        index_map.append((ri, "current"))
        if prior_text:
            texts.append(prior_text)
            index_map.append((ri, "prior"))

    labels = labeler.label(texts)
    for (ri, kind), lab in zip(index_map, labels):
        records[ri][f"{kind}_labels"] = lab

    out = {}
    class_counts = Counter()
    valid_findings = 0
    for rec in records:
        cur = rec["current_labels"] or []
        pri = rec["prior_labels"] or []
        change = [IGNORE] * NUM_CHANGE_TARGETS
        cur_state = [None] * NUM_CHANGE_TARGETS
        pri_state = [None] * NUM_CHANGE_TARGETS
        if rec["has_prior"] and pri and cur:
            for j in range(NUM_CHANGE_TARGETS):
                ps = binary_state(pri[j])
                cs = binary_state(cur[j])
                pri_state[j] = ps
                cur_state[j] = cs
                change[j] = change_state(ps, cs)
                if change[j] != IGNORE:
                    class_counts[change[j]] += 1
                    valid_findings += 1
        out[rec["id"]] = {
            "has_prior": rec["has_prior"],
            "change": change,
            "current_state": cur_state,
            "prior_state": pri_state,
        }
    stats = {
        "samples": len(records),
        "samples_with_prior_image": sum(r["has_prior"] for r in records),
        "valid_change_labels": valid_findings,
        "class_counts": {
            "new": class_counts[0],
            "resolved": class_counts[1],
            "stable": class_counts[2],
        },
        "target_names": CHANGE_TARGET_NAMES,
    }
    return out, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    parser.add_argument("--output", default="data/mimic_cxr/priorrg_change_labels.json")
    parser.add_argument("--sectioned_csv", default="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv")
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    ann = json.load(open(args.ann_path))
    prior_lookup = load_prior_findings(args.sectioned_csv)
    labeler = CheXbertBatchLabeler(
        ckpt_dir=args.ckpt_dir, device=args.device, batch_size=args.batch_size
    )

    output = {}
    all_stats = {}
    for split in args.splits:
        if split not in ann:
            print(f"skip missing split: {split}")
            continue
        print(f"building {split}: {len(ann[split]) if not args.limit else min(args.limit, len(ann[split]))} samples")
        labels, stats = build_split(ann[split], labeler, prior_lookup, args.limit)
        output[split] = labels
        all_stats[split] = stats
        print(json.dumps({split: stats}, ensure_ascii=False, indent=2))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))
    with open(args.output.replace(".json", "_stats.json"), "w", encoding="utf-8") as f:
        json.dump(all_stats, f, ensure_ascii=False, indent=2)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
