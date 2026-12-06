#!/usr/bin/env python
"""Count why prior-grounded insertions fail to realize (val diagnostics)."""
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
    CHANGE_TARGET_NAMES, CheXbertBatchLabeler, load_prior_findings,
    study_id_from_image_path,
)

N_FIND = len(CHANGE_TARGET_NAMES)


def first_path(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def composite_id(anchor_scan):
    path = first_path((anchor_scan or {}).get("image_path"))
    if not path:
        return None
    parts = str(path).replace("\\", "/").split("/")
    subject = parts[-3].lstrip("p")
    study = parts[-2].lstrip("s")
    dicom = parts[-1].rsplit(".", 1)[0]
    return f"{subject}_{study}_{dicom}"


def split_sentences(text):
    text = " ".join(str(text).split())
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] if text else []


def present_set(states):
    return {j for j in range(N_FIND) if states[j] in (1, 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_csv", default="/tmp/change_pilot/val_candidates/selected_reports.csv")
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--split", default="val")
    p.add_argument("--sectioned_csv", default="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv")
    p.add_argument("--cache_dir", default="/tmp/change_pilot/probe_cache_val")
    p.add_argument("--probe_path", default="/tmp/change_pilot/probe_mention_240k/probes.pt")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--t_insert", type=float, default=0.6)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    df = pd.read_csv(args.reports_csv)
    reports = dict(zip(df["dicom_id"], df["generated_report"]))
    ann = json.load(open(args.ann_path))[args.split]
    prior_text = load_prior_findings(args.sectioned_csv)
    id2prior = {}
    for v in ann:
        ps = v.get("prior_study")
        if not ps:
            continue
        sid = study_id_from_image_path(first_path(ps["latest_study"].get("image_path")))
        txt = prior_text.get(sid)
        cid = composite_id(v.get("anchor_scan"))
        if txt and cid:
            id2prior[cid] = " ".join(str(txt).split())

    ckpt = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    models, scaler = cpv.load_probes(args.probe_path, torch.device(args.device), int(ckpt["hidden"]))
    cache = cpv.load_cache(args.cache_dir, args.split)
    idx = {sid: i for i, sid in enumerate(cache["ids"])}
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    p_cur_all = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device, batch_size=64)

    ids = [sid for sid in df["dicom_id"] if sid in idx]
    rep_states = dict(zip(ids, labeler.label([reports[sid] for sid in ids])))
    counts = {"targets": 0, "no_prior_text": 0, "no_prior_present": 0,
              "clean": 0, "multi_only": 0, "verified_clean": 0,
              "clean_but_multi": 0}
    per_finding = {n: 0 for n in CHANGE_TARGET_NAMES}
    detail = []
    for sid in ids:
        i = idx[sid]
        txt = id2prior.get(sid)
        sents = split_sentences(txt) if txt else []
        s_states = labeler.label(sents) if sents else []
        for j in range(N_FIND):
            if p_cur_all[i, j] <= args.t_insert or rep_states[sid][j] != 0:
                continue
            counts["targets"] += 1
            per_finding[CHANGE_TARGET_NAMES[j]] += 1
            if not sents:
                counts["no_prior_text"] += 1
                continue
            pres = [k for k, s in enumerate(s_states) if j in present_set(s)]
            if not pres:
                counts["no_prior_present"] += 1
                continue
            clean = [k for k in pres if present_set(s_states[k]) == {j}]
            if clean:
                counts["clean"] += 1
            else:
                counts["multi_only"] += 1
            if clean and len(pres) > len(clean):
                counts["clean_but_multi"] += 1
            detail.append({"id": sid, "finding": CHANGE_TARGET_NAMES[j],
                           "p": float(p_cur_all[i, j]), "n_present_sents": len(pres),
                           "n_clean": len(clean)})
    print(json.dumps(counts, indent=2))
    print("per finding:", json.dumps(per_finding, indent=2))
    with open("/tmp/change_pilot/insert_targets_val.json", "w") as f:
        json.dump({"counts": counts, "per_finding": per_finding, "detail": detail}, f, indent=2)


if __name__ == "__main__":
    main()
