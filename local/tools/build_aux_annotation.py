#!/usr/bin/env python
"""Build auxiliary-view annotation splits for multi-view candidate generation.

Creates a new annotation JSON whose `aux_<split>` entries use the auxiliary
image (e.g., lateral) as the anchor scan.  The original `anchor_scan` is kept
under `original_anchor_scan` for reference.
"""
import argparse
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--out_path", default="data/mimic_cxr/priorrg_mimic_cxr_aux_annotation.json")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--limit", type=int, default=None,
                   help="optional: keep only the first N items with an auxiliary view per split")
    p.add_argument("--offset", type=int, default=0,
                   help="skip the first N items with an auxiliary view")
    p.add_argument("--suffix", default="", help="suffix for output split keys")
    args = p.parse_args()

    ann = json.load(open(args.ann_path))
    out = {}
    for split in args.splits:
        items = ann[split]
        with_aux = [it for it in items
                    if (it.get("auxiliary_references") or {}).get("image_path")]
        start = args.offset
        end = None if args.limit is None else start + args.limit
        items = with_aux[start:end]
        aux_items = []
        anchor_items = []
        for it in items:
            aux = it.get("auxiliary_references") or {}
            paths = aux.get("image_path") or []
            if not paths:
                continue
            anchor_items.append(it)
            new = dict(it)
            new["original_anchor_scan"] = it.get("anchor_scan")
            new["anchor_scan"] = {
                "image_path": [paths[0]],
                "view_position": (aux.get("view_position") or [""])[:1],
            }
            aux_items.append(new)
        out[f"aux_{split}{args.suffix}"] = aux_items
        out[f"anchor_sub_{split}{args.suffix}"] = anchor_items
        print(f"{split}: {len(aux_items)} aux items")
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    json.dump(out, open(args.out_path, "w"), ensure_ascii=False)
    print("wrote", args.out_path)


if __name__ == "__main__":
    main()
