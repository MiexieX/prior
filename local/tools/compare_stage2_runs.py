#!/usr/bin/env python
"""Compare two Stage-2 training runs by their validation metrics.

Usage:
    python local/tools/compare_stage2_runs.py \
        --base /tmp/change_pilot/pilot_base \
        --change /tmp/change_pilot/pilot_change \
        --out /tmp/change_pilot/compare
"""
import argparse
import glob
import json
import os
import re

KEYS = [
    "F1-Radgraph-partial",
    "chexbert_5_micro_f1",
    "chexbert_5_macro_f1",
    "chexbert_all_micro_p",
    "chexbert_all_micro_r",
    "chexbert_all_micro_f1",
    "chexbert_all_macro_p",
    "chexbert_all_macro_r",
    "chexbert_all_macro_f1",
    "chen_bleu_1",
    "chen_bleu_2",
    "chen_bleu_3",
    "chen_bleu_4",
    "chen_meteor",
    "chen_rouge",
    "chen_cider",
    "RB",
    "RC",
    "RCB",
]


def parse_run(run_dir):
    logs = sorted(glob.glob(os.path.join(run_dir, "log_*.log")))
    blocks = []
    for log in logs:
        cur = None
        for line in open(log, errors="ignore"):
            m = re.match(r"Epoch (\d+), Validation is over, current metrics:", line)
            if m:
                cur = {"epoch": int(m.group(1))}
                blocks.append(cur)
                continue
            if cur is not None:
                m = re.match(r"([A-Za-z0-9_\-]+):\s*([-+0-9.eE]+)\s*$", line.strip())
                if m:
                    cur[m.group(1)] = float(m.group(2))
                elif line.startswith("Epoch ") and "Training is over" in line:
                    cur = None
    # A sanity-check validation may exist with only a few batches; per epoch,
    # keep the block with the largest number of scored examples (the real
    # validation), then compare by RCB only within that block.
    best = {}
    for b in blocks:
        if "RCB" not in b:
            continue
        e = b["epoch"]
        examples = b.get("chen_num_examples", 0)
        if e not in best:
            best[e] = b
            continue
        best_examples = best[e].get("chen_num_examples", 0)
        if examples > best_examples or (examples == best_examples and b["RCB"] > best[e]["RCB"]):
            best[e] = b
    if not best:
        raise ValueError(f"No validation metrics found in {run_dir}")
    best_epoch = max(best, key=lambda e: best[e]["RCB"])
    return best_epoch, best[best_epoch]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--change", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    base_epoch, base = parse_run(args.base)
    change_epoch, change = parse_run(args.change)

    rows = []
    for k in KEYS:
        if k not in base or k not in change:
            continue
        b, c = base[k], change[k]
        rows.append({
            "metric": k,
            "base": b,
            "change": c,
            "diff": c - b,
            "rel_pct": (c - b) / b * 100 if b else float("nan"),
        })

    print(f"base best epoch: {base_epoch}")
    print(f"change best epoch: {change_epoch}")
    print(f"{'metric':28s} {'base':>10s} {'change':>10s} {'diff':>10s} {'rel':>9s}")
    for r in rows:
        print(f"{r['metric']:28s} {r['base']:10.4f} {r['change']:10.4f} "
              f"{r['diff']:+10.4f} {r['rel_pct']:+8.2f}%")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "comparison.json"), "w", encoding="utf-8") as f:
            json.dump({
                "base_epoch": base_epoch,
                "change_epoch": change_epoch,
                "base": base,
                "change": change,
                "rows": rows,
            }, f, ensure_ascii=False, indent=2)
        lines = [
            "# Stage-2 pilot comparison",
            "",
            f"- base best epoch: {base_epoch}",
            f"- change best epoch: {change_epoch}",
            "",
            "| metric | base | change | diff | rel |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(
                f"| {r['metric']} | {r['base']:.4f} | {r['change']:.4f} | "
                f"{r['diff']:+.4f} | {r['rel_pct']:+.2f}% |"
            )
        with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
