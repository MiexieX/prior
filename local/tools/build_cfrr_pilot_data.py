#!/usr/bin/env python
"""Build CFRR pilot data: a 20k train subset + prior-report text maps.

The pilot asks whether the frozen Stage-2 generator can learn to *revise* the
patient's prior report.  We therefore need:

  1. an annotation subset with a small train split and the full val split;
  2. a JSON map sample_id -> prior report text (findings or impression).

The map is consumed by `local/tools/dataset_github.py` via
`--prior_report_path`; the text is appended to the clinical context as
"[SEP] [HISTORY] PRIOR REPORT: ...".

Usage:
  python local/tools/build_cfrr_pilot_data.py \
    --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
    --sectioned_csv /srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv \
    --out_ann data/mimic_cxr/cfrr_pilot_ann.json \
    --out_prior_map data/mimic_cxr/cfrr_pilot_prior_map.json \
    --n_train 20000
"""
import argparse
import json
import os
import random
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from change_utils import load_prior_findings, study_id_from_image_path  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--sectioned_csv", default="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv")
    p.add_argument("--out_ann", default="data/mimic_cxr/cfrr_pilot_ann.json")
    p.add_argument("--out_prior_map", default="data/mimic_cxr/cfrr_pilot_prior_map.json")
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--seed", type=int, default=9233)
    p.add_argument("--max_words", type=int, default=180,
                   help="truncate very long prior reports (encoder max is 300 tokens)")
    return p.parse_args()


def first_path(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def sample_id(item):
    return f'{item["subject_id"]}_{item["study_id"]}_{item["id"]}'


def prior_report_text(item, text_by_study):
    ps = item.get("prior_study")
    if not ps:
        return None
    latest = ps.get("latest_study")
    if not latest:
        return None
    study_id = study_id_from_image_path(first_path(latest.get("image_path")))
    if not study_id:
        return None
    text = text_by_study.get(study_id)
    if not text:
        return None
    text = " ".join(str(text).split())
    return text or None


def main():
    args = parse_args()
    random.seed(args.seed)
    print(f"loading {args.ann_path} ...", flush=True)
    ann = json.load(open(args.ann_path, "r"))
    print(f"loading prior reports {args.sectioned_csv} ...", flush=True)
    text_by_study = load_prior_findings(args.sectioned_csv)

    prior_map = {}
    stats = {}

    # ---- train: eligible samples with a prior report, then random subset ----
    train_all = ann["train"]
    eligible = []
    for item in train_all:
        text = prior_report_text(item, text_by_study)
        if not text:
            continue
        words = text.split()
        if len(words) > args.max_words:
            text = " ".join(words[:args.max_words])
        sid = sample_id(item)
        prior_map[sid] = text
        eligible.append(item)
    print(f"train: {len(eligible)} / {len(train_all)} have prior report text", flush=True)
    if args.n_train and args.n_train < len(eligible):
        train_subset = random.sample(eligible, args.n_train)
    else:
        train_subset = eligible
    stats["train"] = {
        "total": len(train_all),
        "eligible_with_prior_report": len(eligible),
        "selected": len(train_subset),
    }

    # ---- val: keep all samples; add prior text where available ----
    val_items = ann["val"]
    val_with_prior = 0
    for item in val_items:
        text = prior_report_text(item, text_by_study)
        if not text:
            continue
        words = text.split()
        if len(words) > args.max_words:
            text = " ".join(words[:args.max_words])
        prior_map[sample_id(item)] = text
        val_with_prior += 1
    stats["val"] = {"total": len(val_items), "with_prior_report": val_with_prior}

    # Keep the map only for the selected train + val (smaller, faster to load).
    keep_ids = {sample_id(x) for x in train_subset}
    keep_ids |= {sample_id(x) for x in val_items}
    prior_map = {k: v for k, v in prior_map.items() if k in keep_ids}
    stats["prior_map_entries"] = len(prior_map)

    out_ann = {"train": train_subset, "val": val_items, "test": []}
    os.makedirs(os.path.dirname(args.out_ann), exist_ok=True)
    with open(args.out_ann, "w", encoding="utf-8") as f:
        json.dump(out_ann, f, ensure_ascii=False)
    with open(args.out_prior_map, "w", encoding="utf-8") as f:
        json.dump(prior_map, f, ensure_ascii=False)
    with open(os.path.splitext(args.out_ann)[0] + "_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"wrote {args.out_ann} ({os.path.getsize(args.out_ann)/1e6:.1f} MB)")
    print(f"wrote {args.out_prior_map} ({os.path.getsize(args.out_prior_map)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
