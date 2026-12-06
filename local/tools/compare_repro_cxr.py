#!/usr/bin/env python
"""Compare the original MIMIC-CXR DCVR/RAC results with the rebuilt `repro/`.

Usage:
  python local/tools/compare_repro_cxr.py \
    --orig_root experiments/mimic_cxr \
    --repro_root experiments/mimic_cxr/repro \
    --out_dir experiments/mimic_cxr/repro
"""
import argparse
import json
import os

import pandas as pd

METRICS = [
    ("Radgraph-partial", "RadGraph"),
    ("chexbert_5_micro_f1", "CheX-5"),
    ("chexbert_all_micro_f1", "CheX-all"),
    ("BLEU_4", "BLEU-4"),
    ("METEOR", "METEOR"),
    ("ROUGE_L", "ROUGE-L"),
    ("CIDer", "CIDEr"),
]


def rcb(v):
    return v["Radgraph-partial"] + v["BLEU_4"] + v["chexbert_all_micro_f1"]


def pick(d):
    """Return the first dict containing RadGraph scores."""
    for v in d.values():
        if isinstance(v, dict) and "Radgraph-partial" in v:
            return v
    raise ValueError("no metric dict found")


def report_agreement(orig_csv, repro_csv):
    if not (os.path.exists(orig_csv) and os.path.exists(repro_csv)):
        return None
    a = pd.read_csv(orig_csv)
    b = pd.read_csv(repro_csv)
    m = a.merge(b, on="dicom_id", suffixes=("_o", "_r"))
    same = (m.generated_report_o.fillna("") == m.generated_report_r.fillna("")).sum()
    return {
        "n": len(m),
        "identical": int(same),
        "identical_ratio": float(same / max(1, len(m))),
        "orig_words": float(m.generated_report_o.fillna("").str.split().str.len().mean()),
        "repro_words": float(m.generated_report_r.fillna("").str.split().str.len().mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orig_root", default="experiments/mimic_cxr")
    p.add_argument("--repro_root", default="experiments/mimic_cxr/repro")
    p.add_argument("--out_dir", default="experiments/mimic_cxr/repro")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    orig_dcvr = json.load(open(os.path.join(args.orig_root, "DCVR_test", "scores.json")))
    repro_dcvr = json.load(open(os.path.join(args.repro_root, "DCVR", "eval", "scores.json")))
    orig_rac = json.load(open(os.path.join(args.orig_root, "RAC_test", "scores.json")))
    repro_rac = json.load(open(os.path.join(args.repro_root, "RAC", "scores.json")))

    od = orig_dcvr.get("probe_change_composite") or pick(orig_dcvr)
    rd = pick(repro_dcvr)
    orr = orig_rac.get("insert") or pick(orig_rac)
    rr = repro_rac.get("insert") or pick(repro_rac)

    dcvr_agree = report_agreement(
        os.path.join(args.orig_root, "DCVR_test", "DCVR_selected_reports.csv"),
        os.path.join(args.repro_root, "DCVR", "DCVR_selected_reports.csv"))
    rac_agree = report_agreement(
        os.path.join(args.orig_root, "RAC_test", "RAC_selected_reports.csv"),
        os.path.join(args.repro_root, "RAC", "RAC_selected_reports.csv"))

    lines = ["# MIMIC-CXR reproduction check", ""]
    lines.append("| metric | DCVR orig | DCVR repro | diff | RAC orig | RAC repro | diff |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key, name in METRICS:
        lines.append(
            f"| {name} | {od.get(key, float('nan')):.4f} | {rd.get(key, float('nan')):.4f} | "
            f"{rd.get(key, 0) - od.get(key, 0):+.4f} | "
            f"{orr.get(key, float('nan')):.4f} | {rr.get(key, float('nan')):.4f} | "
            f"{rr.get(key, 0) - orr.get(key, 0):+.4f} |")
    lines.append(f"| **RCB** | {rcb(od):.4f} | {rcb(rd):.4f} | {rcb(rd) - rcb(od):+.4f} | "
                 f"{rcb(orr):.4f} | {rcb(rr):.4f} | {rcb(rr) - rcb(orr):+.4f} |")
    lines += ["", "## Selected report agreement", ""]
    for name, ag in [("DCVR", dcvr_agree), ("RAC", rac_agree)]:
        if ag is None:
            lines.append(f"- {name}: missing CSV")
        else:
            lines.append(f"- {name}: {ag['identical']}/{ag['n']} identical "
                         f"({100 * ag['identical_ratio']:.1f}%), "
                         f"words {ag['orig_words']:.1f} -> {ag['repro_words']:.1f}")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out_dir, "compare_original_vs_repro.md"), "w",
              encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
