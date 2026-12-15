#!/usr/bin/env python
"""Merge anchor-view and auxiliary-view candidate pools by study id."""
import argparse
import json


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["id"]] = r
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--anchor_jsonl", required=True)
    p.add_argument("--aux_jsonl", required=True)
    p.add_argument("--out_jsonl", required=True)
    args = p.parse_args()
    a = load(args.anchor_jsonl)
    b = load(args.aux_jsonl)
    ids = [sid for sid in a if sid in b]
    n = 0
    with open(args.out_jsonl, "w") as f:
        for sid in ids:
            ra, rb = a[sid], b[sid]
            row = dict(ra)
            row["candidates"] = list(ra["candidates"]) + list(rb["candidates"])
            row["candidate_scores"] = list(ra.get("candidate_scores", [])) + list(rb.get("candidate_scores", []))
            row["candidate_views"] = ["anchor"] * len(ra["candidates"]) + ["aux"] * len(rb["candidates"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"merged {n} studies -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
