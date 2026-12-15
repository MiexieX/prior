#!/usr/bin/env python
"""CMSC Phase 1: candidate-pool completion.

Given a selected report (e.g., MVCF), use sentences from the other candidates
in the same study's 12-candidate pool as insertion sources for missing
findings.  A finding is inserted only when:
  - fused p_cur is above the RAC threshold;
  - at least `--min_consensus` candidates assert the finding;
  - CheXbert verify-after-edit accepts the insertion (target flips, no
    unsupported new positives).

This is the cheap pilot for merging CMSC with RAC into one completion
contribution.  No training.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import change_probe_verifier as cpv  # noqa: E402
from change_utils import (  # noqa: E402
    CHANGE_TARGET_NAMES,
    CheXbertBatchLabeler,
    load_prior_findings,
    study_id_from_image_path,
)

N_FIND = len(CHANGE_TARGET_NAMES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_csv", required=True)
    p.add_argument("--candidates_jsonl", required=True)
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--split", default="val")
    p.add_argument("--sectioned_csv", default="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv")
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--probe_path", default="experiments/mimic_cxr/probes_240k/probe_mention/probes.pt")
    p.add_argument("--pcur_npz", default=None)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--t_insert_prior", type=float, default=0.6)
    p.add_argument("--t_insert_image", type=float, default=0.8)
    p.add_argument("--min_consensus", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip_metrics", action="store_true")
    return p.parse_args()


def split_sentences(text):
    text = " ".join(str(text).split())
    if not text:
        return []
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def present_set(states):
    return {j for j in range(N_FIND) if states[j] in (1, 3)}


def first_path(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def composite_id(anchor_scan):
    path = first_path((anchor_scan or {}).get("image_path"))
    if not path:
        return None
    parts = str(path).replace("\\", "/").split("/")
    if len(parts) < 4:
        return None
    subject = parts[-3].lstrip("p")
    study = parts[-2].lstrip("s")
    dicom = parts[-1].rsplit(".", 1)[0]
    return f"{subject}_{study}_{dicom}"


def build_prior_map(args):
    ann = json.load(open(args.ann_path))[args.split]
    prior_text_by_study = load_prior_findings(args.sectioned_csv)
    id2prior = {}
    for v in ann:
        ps = v.get("prior_study")
        if not ps:
            continue
        sid = study_id_from_image_path(first_path(ps["latest_study"].get("image_path")))
        txt = prior_text_by_study.get(sid)
        cid = composite_id(v.get("anchor_scan"))
        if txt and cid:
            id2prior[cid] = " ".join(str(txt).split())
    return id2prior


def load_probe_scores(args):
    ckpt = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    models, scaler = cpv.load_probes(args.probe_path, torch.device(args.device), hidden)
    cache = cpv.load_cache(args.cache_dir, args.split)
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))
    if args.pcur_npz:
        ext = np.load(args.pcur_npz, allow_pickle=True)
        ext_map = {str(sid): k for k, sid in enumerate(ext["ids"])}
        p_cur = np.stack([
            ext["p"][ext_map[sid]] if str(sid) in ext_map else p_cur[i]
            for i, sid in enumerate(cache["ids"])])
        print(f"overrode p_cur from {args.pcur_npz}", flush=True)
    return {str(sid): i for i, sid in enumerate(cache["ids"])}, p_cur, p_pri


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.reports_csv)
    reports = dict(zip(df["dicom_id"], df["generated_report"]))
    refs = dict(zip(df["dicom_id"], df["reference_report"]))
    pool = {}
    for line in open(args.candidates_jsonl, encoding="utf-8"):
        r = json.loads(line)
        pool[r["id"]] = r["candidates"]

    id2prior = build_prior_map(args)
    idx_by_id, p_cur_all, p_pri_all = load_probe_scores(args)
    ids = [sid for sid in df["dicom_id"] if sid in idx_by_id]
    if args.limit:
        ids = ids[:args.limit]
    with_pool = [sid for sid in ids if sid in pool]
    print(f"reports={len(df)} with probe={len(ids)} with candidate pool={len(with_pool)} "
          f"with prior text={sum(i in id2prior for i in ids)}")

    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device, batch_size=args.batch_size)

    # label all candidate sentences once
    sent_records = {}
    flat = []
    for sid in with_pool:
        recs = []
        for ci, cand in enumerate(pool[sid]):
            for sent in split_sentences(cand):
                recs.append((ci, sent, len(flat)))
                flat.append(sent)
        sent_records[sid] = recs
    print(f"candidate sentences to label: {len(flat)}", flush=True)
    sent_states = labeler.label(flat) if flat else []

    # prior report sentences/states
    prior_sents, prior_states = {}, {}
    for sid in with_pool:
        txt = id2prior.get(sid)
        if not txt:
            continue
        sents = split_sentences(txt)
        prior_sents[sid] = sents
        prior_states[sid] = labeler.label(sents) if sents else []

    out = {}
    log_rows = []
    stats = {"reports": len(ids), "with_pool": len(with_pool),
             "edited_reports": 0, "inserted": 0,
             "t_prior": args.t_insert_prior, "t_image": args.t_insert_image,
             "min_consensus": args.min_consensus}
    for n, sid in enumerate(ids):
        text = reports[sid]
        if sid not in pool:
            out[sid] = text
            continue
        i = idx_by_id[sid]
        p_cur = p_cur_all[i]
        # prior mention
        pm = np.zeros(N_FIND, dtype=bool)
        if sid in prior_states:
            for s in prior_states[sid]:
                for j in present_set(s):
                    pm[j] = True

        def threshold(j):
            return args.t_insert_prior if pm[j] else args.t_insert_image

        cur_states = labeler.label([text])[0]
        # candidate sentences grouped by candidate index
        recs = sent_records[sid]
        cand_sents = []
        for ci, sent, flat_i in recs:
            cand_sents.append((ci, sent, sent_states[flat_i]))

        accepted = []
        for j in range(N_FIND):
            if p_cur[j] <= threshold(j) or cur_states[j] != 0:
                continue
            # candidate sentences asserting j; count distinct candidates
            opts = [(ci, s, st) for ci, s, st in cand_sents if j in present_set(st)]
            if not opts:
                continue
            consensus = len({ci for ci, _, _ in opts})
            if consensus < args.min_consensus:
                continue
            # prefer sentences with no other unsupported findings; then shorter
            def opt_key(item):
                ci, s, st = item
                other = present_set(st) - {j}
                bad = sum(1 for k in other if p_cur[k] <= threshold(k))
                return (bad, len(s))
            opts = sorted(opts, key=opt_key)
            inserted = False
            for ci, sent, st in opts:
                sent = " ".join(sent.split())
                if not sent or "___" in sent or "?" in sent:
                    continue
                new_text = (text.rstrip() + " " + sent).strip()
                st2 = labeler.label([new_text])[0]
                if st2[j] not in (1, 3):
                    continue
                gained = {k for k in range(N_FIND)
                          if cur_states[k] not in (1, 3) and st2[k] in (1, 3)}
                allowed = {j} | {k for k in range(N_FIND) if p_cur[k] > threshold(k)}
                if not gained <= allowed:
                    continue
                lost = {k for k in range(N_FIND)
                        if cur_states[k] in (1, 3) and st2[k] not in (1, 3)}
                if lost:
                    continue
                text, cur_states = new_text, st2
                accepted.append(j)
                inserted = True
                break
            if inserted:
                log_rows.append({
                    "id": sid,
                    "finding": CHANGE_TARGET_NAMES[j],
                    "j": j,
                    "p": float(p_cur[j]),
                    "prior_mention": int(bool(pm[j])),
                    "consensus": consensus,
                    "accepted": 1,
                })
        out[sid] = text
        if accepted:
            stats["edited_reports"] += 1
            stats["inserted"] += len(accepted)
        if (n + 1) % 200 == 0:
            print(f"{n + 1}/{len(ids)}", flush=True)

    pd.DataFrame({
        "dicom_id": ids,
        "reference_report": [refs[sid] for sid in ids],
        "generated_report": [out[sid] for sid in ids],
    }).to_csv(os.path.join(args.out_dir, "cmsc_reports.csv"), index=False)
    pd.DataFrame(log_rows).to_csv(os.path.join(args.out_dir, "insertions.csv"), index=False)
    with open(os.path.join(args.out_dir, "edit_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(stats)

    if args.skip_metrics:
        return
    from metrics.metrics import compute_all_scores  # noqa: E402
    metric_args = {
        "chexbert_path": os.path.join(args.ckpt_dir, "chexbert.pth"),
        "bert_path": os.path.join(args.ckpt_dir, "google-bert", "bert-base-uncased"),
        "radgraph_path": os.path.join(args.ckpt_dir, "radgraph"),
    }
    results = {
        "baseline": compute_all_scores([refs[sid] for sid in ids],
                                       [reports[sid] for sid in ids], metric_args),
        "cmsc": compute_all_scores([refs[sid] for sid in ids],
                                   [out[sid] for sid in ids], metric_args),
    }
    with open(os.path.join(args.out_dir, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    for name, v in results.items():
        rg, b4, cx = v["Radgraph-partial"], v["BLEU_4"], v["chexbert_all_micro_f1"]
        print(f"{name}: CheX={cx:.4f} B4={b4:.4f} RG={rg:.4f} RCB={rg + b4 + cx:.4f}")


if __name__ == "__main__":
    main()
