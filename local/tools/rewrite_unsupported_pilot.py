#!/usr/bin/env python
"""Minimal CLEAR pilot: rewrite unsupported positive assertions instead of
deleting the whole sentence.

For each sentence in a report:
  - label its CheXbert finding states;
  - unsupported = finding asserted positive/uncertain but p_cur < 1 - t_remove;
  - supported   = finding asserted positive/uncertain and p_cur >= 1 - t_remove;
  - replace the sentence with evidence-consistent statements:
      supported  -> prior clean sentence (if prior positive) or canonical positive
      unsupported-> prior negative sentence (if available) or canonical negative
  - accept only if CheXbert on the full edited report shows:
      * every target unsupported finding is no longer positive;
      * no supported finding is lost;
      * no new unsupported positive finding is gained.

This is inference-only and uses the same probe/cache as RAC. CheXbert is used
as the pilot verifier (report this caveat; a non-CheXbert verifier is a later
ablation).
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

CANONICAL_POS = {
    "Enlarged Cardiomediastinum": "The cardiomediastinal silhouette is enlarged.",
    "Cardiomegaly": "The heart is enlarged with cardiomegaly.",
    "Lung Opacity": "There is increased lung opacity.",
    "Lung Lesion": "There is a pulmonary nodule.",
    "Edema": "There is pulmonary edema.",
    "Consolidation": "There is consolidation.",
    "Pneumonia": "There is pneumonia.",
    "Atelectasis": "There is atelectasis.",
    "Pneumothorax": "There is a pneumothorax.",
    "Pleural Effusion": "There is a pleural effusion.",
    "Pleural Other": "There is pleural thickening.",
    "Fracture": "There is a rib fracture.",
    "Support Devices": "A support device is present.",
}

CANONICAL_NEG = {
    "Enlarged Cardiomediastinum": "The cardiomediastinal silhouette is not enlarged.",
    "Cardiomegaly": "The heart size is normal.",
    "Lung Opacity": "There is no increased lung opacity.",
    "Lung Lesion": "There is no pulmonary nodule.",
    "Edema": "There is no pulmonary edema.",
    "Consolidation": "There is no consolidation.",
    "Pneumonia": "There is no pneumonia.",
    "Atelectasis": "There is no atelectasis.",
    "Pneumothorax": "There is no pneumothorax.",
    "Pleural Effusion": "There is no pleural effusion.",
    "Pleural Other": "There is no pleural thickening.",
    "Fracture": "There is no rib fracture.",
    "Support Devices": "There is no support device.",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_csv", required=True)
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--split", default="val")
    p.add_argument("--sectioned_csv", default="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv")
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--probe_path", default="experiments/mimic_cxr/probes_240k/probe_mention/probes.pt")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--t_remove", type=float, default=0.5)
    p.add_argument("--include_uncertain", action="store_true",
                   help="also rewrite CheXbert-uncertain (state 3) assertions")
    p.add_argument("--clean_only", action="store_true",
                   help="only rewrite sentences whose asserted findings are all unsupported")
    p.add_argument("--require_prior_neg", action="store_true",
                   help="only rewrite a finding if the prior report explicitly negates it")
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


def load_probe_scores(args):
    ckpt = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    models, scaler = cpv.load_probes(args.probe_path, torch.device(args.device), hidden)
    cache = cpv.load_cache(args.cache_dir, args.split)
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))
    return {sid: i for i, sid in enumerate(cache["ids"])}, p_cur, p_pri


def build_prior_map(args):
    """id -> prior report text (Findings or Impression)."""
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


def choose_sentence(j, prior_sents, prior_states, p_cur, want_positive):
    """Pick a prior sentence for finding j matching the desired polarity, else canonical."""
    if prior_sents is not None:
        clean, multi = [], []
        for k, s in enumerate(prior_sents):
            st = prior_states[k]
            if want_positive:
                if st[j] not in (1, 3):
                    continue
            else:
                # only an explicit negative sentence is safe for rewriting
                if st[j] != 2:
                    continue
            cand = " ".join(s.split())
            if not cand or "___" in cand or "?" in cand:
                continue
            if present_set(st) == {j}:
                clean.append(cand)
            elif want_positive:
                # multi-finding sentence: keep only if the other findings are also supported
                if all(p_cur[k2] > 0.3 for k2 in present_set(st) if k2 != j):
                    multi.append(cand)
        if clean:
            return clean[0]
        if multi:
            return multi[0]
    return CANONICAL_POS[CHANGE_TARGET_NAMES[j]] if want_positive else CANONICAL_NEG[CHANGE_TARGET_NAMES[j]]


def rewrite_report(sid, text, p_cur, prior_sents, prior_states, labeler, t_remove,
                   include_uncertain, clean_only, require_prior_neg, log_rows):
    sents = split_sentences(text)
    if not sents:
        return text, []
    # process from the end so earlier sentence indices stay valid
    edited_findings = []
    for k in range(len(sents) - 1, -1, -1):
        sents = split_sentences(text)
        if k >= len(sents):
            continue
        sent = sents[k]
        st = labeler.label([sent])[0]
        asserted = present_set(st)
        allowed_states = (1, 3) if include_uncertain else (1,)
        unsupported = [j for j in asserted
                       if st[j] in allowed_states and p_cur[j] < 1.0 - t_remove]
        if not unsupported:
            continue
        if require_prior_neg:
            if prior_states is None:
                continue
            unsupported = [j for j in unsupported
                           if any(s[j] == 2 for s in prior_states)]
            if not unsupported:
                continue
        if clean_only and set(asserted) != set(unsupported):
            continue
        supported = [j for j in asserted if j not in unsupported]

        parts = []

        def add_part(p):
            if p and p not in parts:
                parts.append(p)

        for j in supported:
            add_part(choose_sentence(j, prior_sents, prior_states, p_cur, True))
        for j in unsupported:
            add_part(choose_sentence(j, prior_sents, prior_states, p_cur, False))
        replacement = " ".join(parts).strip()
        if not replacement:
            continue

        candidate = " ".join(sents[:k] + [replacement] + sents[k + 1:]).strip()
        before = labeler.label([text])[0]
        after = labeler.label([candidate])[0]
        # target unsupported findings must no longer be positive/uncertain
        if any(after[j] in (1, 3) for j in unsupported):
            continue
        # supported findings in this sentence must survive
        if any(after[j] not in (1, 3) for j in supported):
            continue
        # no supported finding in the rest of the report may be lost
        lost = {j for j in range(N_FIND)
                if before[j] in (1, 3) and after[j] not in (1, 3)}
        if not lost <= set(unsupported):
            continue
        # no new unsupported positive finding may be introduced
        gained = {j for j in range(N_FIND)
                  if before[j] not in (1, 3) and after[j] in (1, 3)}
        allowed_gain = set(supported) | {j for j in range(N_FIND) if p_cur[j] > 1.0 - t_remove}
        if not gained <= allowed_gain:
            continue

        log_rows.append({
            "id": sid,
            "sentence": sent,
            "replacement": replacement,
            "unsupported": [CHANGE_TARGET_NAMES[j] for j in unsupported],
            "supported": [CHANGE_TARGET_NAMES[j] for j in supported],
        })
        text = candidate
        edited_findings.extend(unsupported)
    return text, edited_findings


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.reports_csv)
    reports = dict(zip(df["dicom_id"], df["generated_report"]))
    refs = dict(zip(df["dicom_id"], df["reference_report"]))

    id2prior = build_prior_map(args)
    idx_by_id, p_cur_all, p_pri_all = load_probe_scores(args)
    ids = [sid for sid in df["dicom_id"] if sid in idx_by_id]
    if args.limit:
        ids = ids[:args.limit]
    print(f"reports={len(df)} with probe scores={len(ids)} with prior text={sum(i in id2prior for i in ids)}")

    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device, batch_size=args.batch_size)

    # prior report sentences/states
    prior_sents, prior_states = {}, {}
    for sid in ids:
        txt = id2prior.get(sid)
        if not txt:
            continue
        sents = split_sentences(txt)
        prior_sents[sid] = sents
        prior_states[sid] = labeler.label(sents) if sents else []

    out = {}
    log_rows = []
    stats = {"reports": len(ids), "edited_reports": 0, "edited_sentences": 0,
             "with_prior": sum(i in id2prior for i in ids), "t_remove": args.t_remove}
    for n, sid in enumerate(ids):
        i = idx_by_id[sid]
        text, edited = rewrite_report(
            sid, reports[sid], p_cur_all[i],
            prior_sents.get(sid), prior_states.get(sid),
            labeler, args.t_remove, args.include_uncertain, args.clean_only,
            args.require_prior_neg, log_rows)
        out[sid] = text
        if edited:
            stats["edited_reports"] += 1
            stats["edited_sentences"] += len(edited)
        if (n + 1) % 200 == 0:
            print(f"{n + 1}/{len(ids)}", flush=True)

    pd.DataFrame({
        "dicom_id": ids,
        "reference_report": [refs[sid] for sid in ids],
        "generated_report": [out[sid] for sid in ids],
    }).to_csv(os.path.join(args.out_dir, "rewrite_reports.csv"), index=False)
    pd.DataFrame(log_rows).to_csv(os.path.join(args.out_dir, "rewrites.csv"), index=False)
    with open(os.path.join(args.out_dir, "edit_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(stats)

    if args.skip_metrics:
        return
    sys.path.insert(0, SCRIPT_DIR)
    from metrics.metrics import compute_all_scores  # noqa: E402
    metric_args = {
        "chexbert_path": os.path.join(args.ckpt_dir, "chexbert.pth"),
        "bert_path": os.path.join(args.ckpt_dir, "google-bert", "bert-base-uncased"),
        "radgraph_path": os.path.join(args.ckpt_dir, "radgraph"),
    }
    results = {
        "baseline": compute_all_scores([refs[sid] for sid in ids],
                                       [reports[sid] for sid in ids], metric_args),
        "rewrite": compute_all_scores([refs[sid] for sid in ids],
                                      [out[sid] for sid in ids], metric_args),
    }
    with open(os.path.join(args.out_dir, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    for name, v in results.items():
        rg, b4, cx = v["Radgraph-partial"], v["BLEU_4"], v["chexbert_all_micro_f1"]
        print(f"{name}: CheX={cx:.4f} B4={b4:.4f} RG={rg:.4f} RCB={rg + b4 + cx:.4f}")


if __name__ == "__main__":
    main()
