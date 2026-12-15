#!/usr/bin/env python
"""Combine two report CSVs: use override rows for matching ids, base otherwise."""
import argparse

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_csv", required=True)
    p.add_argument("--override_csv", required=True)
    p.add_argument("--out_csv", required=True)
    args = p.parse_args()
    base = pd.read_csv(args.base_csv)
    over = pd.read_csv(args.override_csv)
    om = dict(zip(over["dicom_id"], over["generated_report"]))
    base["generated_report"] = [
        om.get(sid, rep) for sid, rep in zip(base["dicom_id"], base["generated_report"])]
    base.to_csv(args.out_csv, index=False)
    print(f"wrote {len(base)} rows; overridden {sum(sid in om for sid in base['dicom_id'])}")


if __name__ == "__main__":
    main()
