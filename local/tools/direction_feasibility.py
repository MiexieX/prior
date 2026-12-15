#!/usr/bin/env python
"""Feasibility check for Progression-Aware Rewriting (PAR).

Measures, on val reports:
  - how often reference/generated sentences use directional progression words
    (new / worse / stable / improved / resolved);
  - how often a finding's reference direction is missing or contradicted in
    the generated report.

This is a cheap, no-training diagnostic.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from change_utils import CHANGE_TARGET_NAMES, CheXbertBatchLabeler  # noqa: E402

N_FIND = len(CHANGE_TARGET_NAMES)

PATTERNS = {
    "resolved": r"\b(resolved|no longer|cleared|complete resolution)\b",
    "improved": r"\b(improved|improving|decreased|smaller|less|reduced|diminish|resolving|partial resolution)\b",
    "worse": r"\b(worsened|worsening|increased|larger|progressed|progression|greater|more prominent|increasing)\b",
    "new": r"\b(new|newly|developed|interval development)\b",
    "stable": r"\b(stable|unchanged|similar|no change|persistent)\b",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_csv", required=True)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", default="experiments/mimic_cxr/ablations/par_feasibility")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def split_sentences(text):
    text = " ".join(str(text).split())
    if not text:
        return []
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def present_set(states):
    return {j for j in range(N_FIND) if states[j] in (1, 3)}


def directions(text):
    t = text.lower()
    return {k for k, pat in PATTERNS.items() if re.search(pat, t)}


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.reports_csv)
    if args.limit:
        df = df.head(args.limit)
    refs = list(df["reference_report"].astype(str))
    gens = list(df["generated_report"].astype(str))
    ids = list(df["dicom_id"].astype(str))

    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device, batch_size=args.batch_size)

    # sentence-level labels for refs and gens
    ref_sents = [split_sentences(t) for t in refs]
    gen_sents = [split_sentences(t) for t in gens]
    flat_ref = [s for ss in ref_sents for s in ss]
    flat_gen = [s for ss in gen_sents for s in ss]
    print(f"reports={len(df)} ref_sents={len(flat_ref)} gen_sents={len(flat_gen)}", flush=True)
    ref_states = labeler.label(flat_ref)
    gen_states = labeler.label(flat_gen)

    # per-study / finding direction sets
    ref_dir = {}
    gen_dir = {}
    ri = gi = 0
    for sid, rs, gs in zip(ids, ref_sents, gen_sents):
        rd = {j: set() for j in range(N_FIND)}
        gd = {j: set() for j in range(N_FIND)}
        for s in rs:
            st = ref_states[ri]; ri += 1
            d = directions(s)
            if d:
                for j in present_set(st):
                    rd[j] |= d
        for s in gs:
            st = gen_states[gi]; gi += 1
            d = directions(s)
            if d:
                for j in present_set(st):
                    gd[j] |= d
        ref_dir[sid] = rd
        gen_dir[sid] = gd

    stats = {k: {"ref": 0, "gen": 0, "missing": 0, "match": 0, "mismatch": 0}
             for k in PATTERNS}
    per_find = {name: {"ref": 0, "gen": 0, "missing": 0, "match": 0, "mismatch": 0}
                for name in CHANGE_TARGET_NAMES}
    examples = []
    total_ref_dir = total_gen_dir = 0
    for sid in ids:
        for j in range(N_FIND):
            r = ref_dir[sid][j]
            g = gen_dir[sid][j]
            if r:
                total_ref_dir += 1
            if g:
                total_gen_dir += 1
            if not r and not g:
                continue
            name = CHANGE_TARGET_NAMES[j]
            if r:
                per_find[name]["ref"] += 1
            if g:
                per_find[name]["gen"] += 1
            if r and not g:
                per_find[name]["missing"] += 1
                for k in r:
                    stats[k]["ref"] += 1
                    stats[k]["missing"] += 1
                if len(examples) < 20:
                    examples.append({"id": sid, "finding": name, "ref_dir": sorted(r),
                                     "gen_dir": [], "ref": refs[ids.index(sid)][:300]})
            elif r and g:
                if r & g:
                    per_find[name]["match"] += 1
                    for k in r & g:
                        stats[k]["ref"] += 1
                        stats[k]["gen"] += 1
                        stats[k]["match"] += 1
                else:
                    per_find[name]["mismatch"] += 1
                    for k in r:
                        stats[k]["ref"] += 1
                        stats[k]["mismatch"] += 1
                    for k in g:
                        stats[k]["gen"] += 1
                    if len(examples) < 20:
                        examples.append({"id": sid, "finding": name,
                                         "ref_dir": sorted(r), "gen_dir": sorted(g),
                                         "ref": refs[ids.index(sid)][:300]})

    lines = ["# PAR feasibility: directional language in val reports", "",
             f"- reports: {len(df)}",
             f"- finding-level reference direction mentions: {total_ref_dir}",
             f"- finding-level generated direction mentions: {total_gen_dir}", "",
             "## Direction category counts (finding-level)", "",
             "| direction | ref | gen | missing in gen | match | mismatch |",
             "|---|---:|---:|---:|---:|---:|"]
    for k, v in stats.items():
        lines.append(f"| {k} | {v['ref']} | {v['gen']} | {v['missing']} | {v['match']} | {v['mismatch']} |")
    lines += ["", "## Per finding", "",
              "| finding | ref | gen | missing | match | mismatch |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, v in per_find.items():
        if v["ref"] or v["gen"]:
            lines.append(f"| {name} | {v['ref']} | {v['gen']} | {v['missing']} | {v['match']} | {v['mismatch']} |")
    lines += ["", "## Examples", ""]
    for e in examples[:10]:
        lines.append(f"- `{e['finding']}` ref={e['ref_dir']} gen={e['gen_dir']}")
        lines.append(f"  ref: {e['ref']}")
    open(os.path.join(args.out_dir, "README.md"), "w").write("\n".join(lines) + "\n")
    json.dump({"stats": stats, "per_finding": per_find,
               "total_ref_dir": total_ref_dir, "total_gen_dir": total_gen_dir,
               "examples": examples},
              open(os.path.join(args.out_dir, "direction_feasibility.json"), "w"),
              ensure_ascii=False, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
