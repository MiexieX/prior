#!/usr/bin/env python
"""Build the MIMIC-ABN test view of an existing MIMIC-CXR candidate pool.

MIMIC-ABN test (844) is a subset of MIMIC-CXR test; the model inputs
(indication/history/prior image) are identical, so the already generated
4-candidate pool can be reused.  Only the reference report changes (the paper
evaluates the Findings section only).

Outputs:
  <out_dir>/rerank_details_abn.jsonl  (844 rows, ABN references)
  <out_dir>/candidate0_reports.csv
  <out_dir>/consensus_selected_reports.csv  (C rerank subset, ABN references)
"""
import argparse
import json
import os
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)


def first_path(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def composite_id(v):
    p = first_path(v["anchor_scan"].get("image_path"))
    parts = str(p).replace("\\", "/").split("/")
    subject = parts[-3].lstrip("p")
    study = parts[-2].lstrip("s")
    dicom = parts[-1].rsplit(".", 1)[0]
    return f"{subject}_{study}_{dicom}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--abn_ann", default="data/mimic_abn/priorrg_mimic_abn_annotation.json")
    p.add_argument("--cxr_details", default="experiments/C_consensus_rerank_full/rerank_details.jsonl")
    p.add_argument("--consensus_csv", default="experiments/C_consensus_rerank_full/selected_reports.csv")
    p.add_argument("--out_dir", default="experiments/ABN_test")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ann = json.load(open(args.abn_ann))["test"]
    abn = {composite_id(v): v for v in ann}
    rows = [json.loads(line) for line in open(args.cxr_details, encoding="utf-8")]
    rows = [r for r in rows if r["id"] in abn]
    print(f"ABN test rows: {len(rows)} / {len(ann)}")

    out_rows = []
    for r in rows:
        v = abn[r["id"]]
        r = dict(r)
        r["reference_report"] = v.get("findings") or ""
        out_rows.append(r)
    with open(os.path.join(args.out_dir, "rerank_details_abn.jsonl"), "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pd.DataFrame({
        "dicom_id": [r["id"] for r in out_rows],
        "reference_report": [r["reference_report"] for r in out_rows],
        "generated_report": [r["candidates"][0] for r in out_rows],
    }).to_csv(os.path.join(args.out_dir, "candidate0_reports.csv"), index=False)

    if os.path.exists(args.consensus_csv):
        sel = pd.read_csv(args.consensus_csv)
        ref = {r["id"]: r["reference_report"] for r in out_rows}
        sel = sel[sel["dicom_id"].isin(ref)].copy()
        sel["reference_report"] = sel["dicom_id"].map(ref)
        sel.to_csv(os.path.join(args.out_dir, "consensus_selected_reports.csv"), index=False)
        print(f"consensus subset: {len(sel)}")
    print("saved", args.out_dir)


if __name__ == "__main__":
    main()
