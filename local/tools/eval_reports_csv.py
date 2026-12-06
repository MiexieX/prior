#!/usr/bin/env python
"""Evaluate one or more report CSVs with the standard metric suite.

CSV columns: dicom_id, reference_report, generated_report.

Usage:
  python local/tools/eval_reports_csv.py \
    --reports_csv experiments/ABN_test/candidate0_reports.csv \
                  experiments/ABN_test/consensus_selected_reports.csv \
    --out_dir experiments/ABN_test/eval
"""
import argparse
import json
import os
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from metrics.metrics import compute_all_scores  # noqa: E402

KEYS = ["Radgraph-partial", "chexbert_5_micro_f1", "chexbert_5_macro_f1",
        "chexbert_all_micro_f1", "chexbert_all_micro_p", "chexbert_all_micro_r",
        "chexbert_all_macro_f1", "BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4",
        "METEOR", "ROUGE_L", "CIDer"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_csv", nargs="+", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ckpt_dir", default="checkpoints")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    metric_args = {
        "chexbert_path": os.path.join(args.ckpt_dir, "chexbert.pth"),
        "bert_path": os.path.join(args.ckpt_dir, "google-bert", "bert-base-uncased"),
        "radgraph_path": os.path.join(args.ckpt_dir, "radgraph"),
    }
    results = {}
    for path in args.reports_csv:
        name = os.path.basename(path).replace("_reports.csv", "").replace(".csv", "")
        df = pd.read_csv(path)
        print(f"scoring {name} ({len(df)}) ...", flush=True)
        results[name] = compute_all_scores(list(df.reference_report),
                                           list(df.generated_report), metric_args)
    with open(os.path.join(args.out_dir, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    lines = ["# Report CSV evaluation", ""]
    lines.append("| metric | " + " | ".join(results) + " |")
    lines.append("|---|" + "---:|" * len(results))
    for k in KEYS:
        row = [f"| {k} "]
        for name in results:
            v = results[name].get(k)
            row.append(f"| {v:.4f} " if v is not None else "| - ")
        lines.append("".join(row) + "|")
    lines += ["", "## RCB = RadGraph + BLEU-4 + CheX-all", "",
              "| mode | RB | RC | RCB |", "|---|---:|---:|---:|"]
    for name, v in results.items():
        rg, b4, cx = v["Radgraph-partial"], v["BLEU_4"], v["chexbert_all_micro_f1"]
        lines.append(f"| {name} | {rg + b4:.4f} | {rg + cx:.4f} | {rg + b4 + cx:.4f} |")
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
