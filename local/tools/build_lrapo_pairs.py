#!/usr/bin/env python
"""Build controlled LRAPO preference pairs.

For each train sample with changed findings, construct one pair where the
preferred and dispreferred reports differ ONLY in the sentence(s) of one
changed finding:

  replace : current sentence(s) replaced by the prior (outdated) sentence(s)
  add_prior: current report + prior sentence(s) for a finding the current
             report no longer mentions (resolved/omitted)
  omit    : current sentence(s) removed (finding newly present; teaches mention)

This controls for report style/length, unlike whole-report current-vs-prior
pairs.

Usage:
  python local/tools/build_lrapo_pairs.py \
    --ann_path data/mimic_cxr/cfrr_pilot_ann.json \
    --prior_map data/mimic_cxr/cfrr_pilot_prior_map.json \
    --label_path experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json \
    --out_jsonl data/mimic_cxr/lrapo_pairs_train.jsonl
"""
import argparse
import json
import os
import re
import sys

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from change_utils import CHANGE_TARGET_NAMES, CheXbertBatchLabeler  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="data/mimic_cxr/cfrr_pilot_ann.json")
    p.add_argument("--prior_map", default="data/mimic_cxr/cfrr_pilot_prior_map.json")
    p.add_argument("--label_path",
                   default="experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json")
    p.add_argument("--out_jsonl", default="data/mimic_cxr/lrapo_pairs_train.jsonl")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_pairs", type=int, default=None)
    return p.parse_args()


def split_sentences(text):
    text = " ".join(str(text).split())
    if not text:
        return []
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def sid_of(item):
    return f'{item["subject_id"]}_{item["study_id"]}_{item["id"]}'


def main():
    args = parse_args()
    ann = json.load(open(args.ann_path, "r"))["train"]
    prior = json.load(open(args.prior_map, "r"))
    labels = json.load(open(args.label_path, "r"))["train"]

    # Collect sentences for CheXbert labeling.
    jobs = []          # (sid, kind, idx, sentence)
    report_sents = {}  # sid -> {'cur': [...], 'pri': [...]}
    meta = {}
    for item in ann:
        sid = sid_of(item)
        rec = labels.get(sid)
        pri_text = prior.get(sid, "").strip()
        cur_text = str(item.get("findings", "")).strip()
        if not rec or not pri_text or not cur_text:
            continue
        changed = [j for j, c in enumerate(rec.get("change", [])) if c in (0, 1)]
        if not changed:
            continue
        cur_s = split_sentences(cur_text)
        pri_s = split_sentences(pri_text)
        if not cur_s or not pri_s:
            continue
        report_sents[sid] = {"cur": cur_s, "pri": pri_s}
        meta[sid] = {"changed": changed, "cur_text": cur_text, "pri_text": pri_text}
        for kind, sents in (("cur", cur_s), ("pri", pri_s)):
            for k, s in enumerate(sents):
                jobs.append((sid, kind, k, s))

    print(f"samples with changed findings + both reports: {len(meta)}", flush=True)
    print(f"labeling {len(jobs)} sentences ...", flush=True)
    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device,
                                   batch_size=args.batch_size)
    states = labeler.label([x[3] for x in jobs])
    sent_state = {}
    for (sid, kind, k, _), st in zip(jobs, states):
        sent_state[(sid, kind, k)] = st

    rows = []
    type_counts = {}
    for sid, m in meta.items():
        cur_s = report_sents[sid]["cur"]
        pri_s = report_sents[sid]["pri"]
        best = None
        for j in m["changed"]:
            cur_idx = [k for k in range(len(cur_s)) if sent_state[(sid, "cur", k)][j] in (1, 2, 3)]
            pri_idx = [k for k in range(len(pri_s)) if sent_state[(sid, "pri", k)][j] in (1, 2, 3)]
            if not cur_idx and not pri_idx:
                continue
            if cur_idx and pri_idx:
                # replace current finding sentence(s) with prior outdated sentence(s)
                first = cur_idx[0]
                new = []
                for k, s in enumerate(cur_s):
                    if k == first:
                        new.extend(pri_s[q] for q in pri_idx)
                    if k in cur_idx:
                        continue
                    new.append(s)
                dispref = " ".join(new)
                typ = "replace"
            elif cur_idx and not pri_idx:
                dispref = " ".join(s for k, s in enumerate(cur_s) if k not in cur_idx)
                typ = "omit"
            else:
                dispref = " ".join(cur_s + [pri_s[q] for q in pri_idx])
                typ = "add_prior"
            dispref = " ".join(dispref.split())
            if not dispref or dispref == m["cur_text"]:
                continue
            cand = {"id": sid, "preferred": m["cur_text"], "dispreferred": dispref,
                    "finding": CHANGE_TARGET_NAMES[j], "type": typ}
            # priority: replace > add_prior > omit
            prio = {"replace": 0, "add_prior": 1, "omit": 2}[typ]
            if best is None or prio < best[0]:
                best = (prio, cand)
        if best is not None:
            rows.append(best[1])
            type_counts[best[1]["type"]] = type_counts.get(best[1]["type"], 0) + 1
        if args.max_pairs and len(rows) >= args.max_pairs:
            break

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"samples": len(meta), "pairs": len(rows), "types": type_counts,
             "out_jsonl": args.out_jsonl}
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
