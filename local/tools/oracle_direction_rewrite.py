#!/usr/bin/env python
"""Oracle direction rewriting: upper bound for Progression-Aware Rewriting.

Uses the *reference* report's direction words as an oracle direction label.
For each generated finding whose direction is missing or different, rewrite a
single-finding sentence (or append a sentence) with a direction template, then
verify with CheXbert that the finding's presence and other findings are
preserved.

Variants:
  replace           replace a single-finding generated sentence
  append            append a direction sentence
  replace_or_append replace if possible, else append
"""
import argparse
import json
import os
import re
import sys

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
PRIORITY = ["new", "worse", "improved", "stable", "resolved"]
TEMPLATES = {
    "stable": "The {name} is stable.",
    "improved": "The {name} has improved.",
    "worse": "The {name} has worsened.",
    "new": "There is a new {name}.",
    "resolved": "The {name} has resolved.",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_csv", required=True)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--variant", choices=["replace", "append", "replace_or_append"],
                   default="replace")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=128)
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


def choose_direction(ref_dirs):
    for d in PRIORITY:
        if d in ref_dirs:
            return d
    return None


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.reports_csv)
    if args.limit:
        df = df.head(args.limit)
    ids = list(df["dicom_id"].astype(str))
    refs = list(df["reference_report"].astype(str))
    gens = list(df["generated_report"].astype(str))

    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device, batch_size=args.batch_size)
    ref_sents = [split_sentences(t) for t in refs]
    gen_sents = [split_sentences(t) for t in gens]
    flat_ref = [s for ss in ref_sents for s in ss]
    flat_gen = [s for ss in gen_sents for s in ss]
    print(f"reports={len(df)} ref_sents={len(flat_ref)} gen_sents={len(flat_gen)}", flush=True)
    ref_states = labeler.label(flat_ref)
    gen_states = labeler.label(flat_gen)

    # verify templates trigger their finding positive
    valid_template = {}
    for d, tpl in TEMPLATES.items():
        if d == "resolved":
            continue
        for j, name in enumerate(CHANGE_TARGET_NAMES):
            st = labeler.label([tpl.format(name=name)])[0]
            if j in present_set(st):
                valid_template[(d, j)] = tpl.format(name=name)

    ref_dir, gen_dir = {}, {}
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

    out = {}
    stats = {"reports": len(df), "edited_reports": 0, "edits": 0,
             "by_direction": {}, "skipped_verify": 0, "skipped_no_sentence": 0,
             "variant": args.variant}
    examples = []
    for sid, ref, gen in zip(ids, refs, gens):
        text = gen
        before_all = labeler.label([text])[0]
        edited = 0
        # process findings; replacement works on current sentence list
        for j in range(N_FIND):
            r = ref_dir[sid][j]
            g = gen_dir[sid][j]
            if not r or (r & g):
                continue
            d = choose_direction(r)
            if d is None or d == "resolved":
                continue
            tpl = valid_template.get((d, j))
            if tpl is None:
                continue
            sents = split_sentences(text)
            sts = labeler.label(sents)
            single = [k for k, st in enumerate(sts) if present_set(st) == {j}]
            used = False
            if args.variant in ("replace", "replace_or_append") and single:
                # replace the last single-finding sentence
                k = single[-1]
                cand = " ".join(sents[:k] + [tpl] + sents[k + 1:]).strip()
                after = labeler.label([cand])[0]
                if j in present_set(after):
                    lost = {x for x in range(N_FIND)
                            if x in present_set(before_all) and x not in present_set(after)}
                    gained = {x for x in range(N_FIND)
                              if x not in present_set(before_all) and x in present_set(after)}
                    if not lost and gained <= {j}:
                        text = cand
                        before_all = after
                        used = True
            if not used and args.variant in ("append", "replace_or_append"):
                cand = (text.rstrip() + " " + tpl).strip()
                after = labeler.label([cand])[0]
                if j in present_set(after):
                    lost = {x for x in range(N_FIND)
                            if x in present_set(before_all) and x not in present_set(after)}
                    gained = {x for x in range(N_FIND)
                              if x not in present_set(before_all) and x in present_set(after)}
                    if not lost and gained <= {j}:
                        text = cand
                        before_all = after
                        used = True
            if used:
                edited += 1
                stats["by_direction"][d] = stats["by_direction"].get(d, 0) + 1
                if len(examples) < 15:
                    examples.append({"id": sid, "finding": CHANGE_TARGET_NAMES[j],
                                     "direction": d, "template": tpl})
            elif single:
                stats["skipped_verify"] += 1
            else:
                stats["skipped_no_sentence"] += 1
        out[sid] = text
        if edited:
            stats["edited_reports"] += 1
            stats["edits"] += edited

    pd.DataFrame({
        "dicom_id": ids,
        "reference_report": refs,
        "generated_report": [out[sid] for sid in ids],
    }).to_csv(os.path.join(args.out_dir, f"{args.variant}_reports.csv"), index=False)
    json.dump({"stats": stats, "examples": examples},
              open(os.path.join(args.out_dir, f"{args.variant}_stats.json"), "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
