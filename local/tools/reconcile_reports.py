#!/usr/bin/env python
"""Evidence-grounded report reconciliation (prototype).

Given a generated report, the current/prior probe probabilities, and the prior
report text, apply minimal evidence-linked edits:

  1. veto: delete a clean sentence asserting a finding that the reportability
     probe says is absent now (p_cur low);
  2. insert: append a clean prior-report sentence for a finding that the probe
     says is present now (p_cur high) but the report leaves blank;
  3. verify-after-edit: keep an edit only if re-running CheXbert on the edited
     report realizes the intended state change.

Developed on val; test is only run once with the final thresholds.

Usage:
  python local/tools/reconcile_reports.py \
    --reports_csv /tmp/change_pilot/val_candidates/selected_reports.csv \
    --split val \
    --cache_dir /tmp/change_pilot/probe_cache_val \
    --probe_path /tmp/change_pilot/probe_mention_240k/probes.pt \
    --out_dir experiments/reconcile_val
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
from metrics.metrics import compute_all_scores  # noqa: E402

N_FIND = len(CHANGE_TARGET_NAMES)

# Minimal canonical statements used when the prior report does not provide a
# clean sentence.  Each is verified to trigger exactly its own CheXbert label.
CANONICAL = {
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_csv", default="/tmp/change_pilot/val_candidates/selected_reports.csv")
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--split", default="val")
    p.add_argument("--sectioned_csv", default="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv")
    p.add_argument("--cache_dir", default="/tmp/change_pilot/probe_cache_val")
    p.add_argument("--probe_path", default="/tmp/change_pilot/probe_mention_240k/probes.pt")
    p.add_argument("--pcur_npz", default=None,
                   help="optional npz with ids + p to override current-state scores "
                        "(e.g., multi-view fused p_cur)")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", default="experiments/reconcile_val")
    p.add_argument("--t_remove", type=float, default=0.5)
    p.add_argument("--t_insert_prior", type=float, default=0.5)
    p.add_argument("--t_insert_image", type=float, default=0.7)
    p.add_argument("--thresholds_json", default=None,
                   help="per-finding insertion thresholds (from rsr_calibrate.py); "
                        "keys: prior/image, default_prior/default_image")
    p.add_argument("--label_path", default=None,
                   help="optional change-label JSON, used to log insertion truth")
    p.add_argument("--labels_key", default=None,
                   help="label split key; default: --split")
    p.add_argument("--log_insertions", default=None,
                   help="optional CSV path for per-candidate insertion decisions")
    p.add_argument("--no_canonical", action="store_true",
                   help="ablation: only use prior-report sentences")
    p.add_argument("--no_verify", action="store_true",
                   help="ablation: skip CheXbert verify-after-edit")
    p.add_argument("--modes", nargs="+", default=["veto", "insert", "both"])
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


def load_probe_scores(args):
    ckpt = torch.load(args.probe_path, map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    models, scaler = cpv.load_probes(args.probe_path, torch.device(args.device), hidden)
    cache = cpv.load_cache(args.cache_dir, args.split)
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))
    if getattr(args, "pcur_npz", None):
        ext = np.load(args.pcur_npz, allow_pickle=True)
        ext_map = {str(sid): k for k, sid in enumerate(ext["ids"])}
        p_cur = np.stack([
            ext["p"][ext_map[sid]] if str(sid) in ext_map else p_cur[i]
            for i, sid in enumerate(cache["ids"])])
        print(f"overrode p_cur from {args.pcur_npz}", flush=True)
    return {sid: i for i, sid in enumerate(cache["ids"])}, p_cur, p_pri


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


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.reports_csv)
    reports = dict(zip(df["dicom_id"], df["generated_report"]))
    refs = dict(zip(df["dicom_id"], df["reference_report"]))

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

    idx_by_id, p_cur_all, p_pri_all = load_probe_scores(args)
    ids = [sid for sid in df["dicom_id"] if sid in idx_by_id]
    if args.limit:
        ids = ids[:args.limit]
    print(f"reports={len(df)} with probe scores={len(ids)} with prior text={sum(i in id2prior for i in ids)}")

    thresh_cfg = None
    if args.thresholds_json:
        thresh_cfg = json.load(open(args.thresholds_json))
        print(f"per-finding thresholds: {args.thresholds_json}", flush=True)

    labels_key = args.labels_key or args.split
    truth_by_id = {}
    if args.label_path:
        lab = json.load(open(args.label_path)).get(labels_key, {})
        for sid, rec in lab.items():
            truth_by_id[sid] = [1 if rec["current_state"][j] == 1 else 0
                                for j in range(N_FIND)]
    log_rows = []

    def insert_threshold(j, prior_mention_flag):
        if thresh_cfg is None:
            return args.t_insert_prior if prior_mention_flag else args.t_insert_image
        key = "prior" if prior_mention_flag else "image"
        name = CHANGE_TARGET_NAMES[j]
        val = (thresh_cfg.get(key) or {}).get(name)
        if val is None:
            val = thresh_cfg.get(f"default_{key}",
                                 args.t_insert_prior if prior_mention_flag
                                 else args.t_insert_image)
        return float(val)

    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device, batch_size=args.batch_size)

    # sentence-level labels for current reports and prior reports
    rep_sents = {sid: split_sentences(reports[sid]) for sid in ids}
    flat = [(sid, k, s) for sid in ids for k, s in enumerate(rep_sents[sid])]
    flat_states = labeler.label([x[2] for x in flat]) if flat else []
    sent_states = {sid: [None] * len(rep_sents[sid]) for sid in ids}
    for (sid, k, _), st in zip(flat, flat_states):
        sent_states[sid][k] = st

    prior_sents, prior_states = {}, {}
    for sid in ids:
        txt = id2prior.get(sid)
        if not txt:
            continue
        sents = split_sentences(txt)
        prior_sents[sid] = sents
        prior_states[sid] = labeler.label(sents) if sents else []

    stats = {"reports": len(ids), "with_prior": sum(i in id2prior for i in ids),
             "modes": {}, "by_finding": {}}
    outputs = {"baseline": {sid: reports[sid] for sid in ids}}

    def apply_veto(sid, text):
        i = idx_by_id[sid]
        before_all = labeler.label([text])[0]
        targets = [j for j in range(N_FIND)
                   if p_cur_all[i, j] < 1.0 - args.t_remove and before_all[j] in (1, 3)]
        if not targets:
            return text, [], []
        sents, s_states = rep_sents[sid], sent_states[sid]
        del_idx, edited = set(), []
        for j in targets:
            cand = [k for k, s in enumerate(s_states)
                    if j in present_set(s) and present_set(s) == {j}]
            if len(cand) == 1 and cand[0] not in del_idx:
                del_idx.add(cand[0])
                edited.append(j)
        if not edited:
            return text, [], []
        new_text = " ".join(s for k, s in enumerate(sents) if k not in del_idx)
        after_all = labeler.label([new_text])[0]
        lost = {k for k in range(len(after_all))
                if before_all[k] in (1, 3) and after_all[k] not in (1, 3)}
        # collateral damage is allowed only when the lost finding is itself
        # unsupported by the current-image probe
        allowed = set(edited) | {k for k in range(N_FIND)
                                 if p_cur_all[i, k] < 1.0 - args.t_remove}
        if all(after_all[j] not in (1, 3) for j in edited) and lost <= allowed:
            return new_text, edited, [k for k in del_idx]
        return text, [], []

    def apply_insert(sid, text):
        i = idx_by_id[sid]
        p_cur = p_cur_all[i]
        pm = np.zeros(N_FIND, dtype=bool)
        if sid in prior_states:
            for s in prior_states[sid]:
                for j in present_set(s):
                    pm[j] = True

        cur_states = labeler.label([text])[0]
        targets = []
        for j in range(N_FIND):
            thr = insert_threshold(j, bool(pm[j]))
            if p_cur[j] <= thr or cur_states[j] != 0:
                continue
            sent, source = None, None
            if sid in prior_sents:
                clean, multi = [], []
                for k, s in enumerate(prior_states[sid]):
                    pres = present_set(s)
                    if j not in pres:
                        continue
                    cand = " ".join(prior_sents[sid][k].split())
                    if not cand or "___" in cand or "?" in cand:
                        continue
                    if pres == {j}:
                        clean.append(cand)
                    elif all(p_cur[k2] > 0.3 for k2 in pres if k2 != j):
                        multi.append(cand)
                if clean:
                    sent, source = clean[0], "prior_clean"
                elif multi:
                    sent, source = multi[0], "prior_multi"
            if sent is None:
                if args.no_canonical:
                    continue
                sent, source = CANONICAL[CHANGE_TARGET_NAMES[j]], "canonical"
            if sent:
                targets.append((j, sent, source))

        targets.sort(key=lambda x: -p_cur[x[0]])
        accepted, sources = [], {}
        for j, sent, source in targets:
            cand_text = (text.rstrip() + " " + sent).strip()
            ok = False
            if args.no_verify:
                text = cand_text
                cur_states[j] = 1
                ok = True
            else:
                st2 = labeler.label([cand_text])[0]
                if st2[j] in (1, 3):
                    gained = {k for k in range(len(st2))
                              if cur_states[k] not in (1, 3) and st2[k] in (1, 3)}
                    allowed = {j} | {k for k in range(N_FIND)
                                     if p_cur[k] > insert_threshold(k, bool(pm[k]))}
                    if gained <= allowed:
                        text, cur_states = cand_text, st2
                        ok = True
            if ok:
                accepted.append(j)
                sources[j] = source
            if args.log_insertions:
                log_rows.append({
                    "id": sid,
                    "finding": CHANGE_TARGET_NAMES[j],
                    "j": j,
                    "p": float(p_cur[j]),
                    "prior_mention": int(bool(pm[j])),
                    "source": source,
                    "accepted": int(ok),
                    "truth": truth_by_id.get(sid, [None] * N_FIND)[j],
                })
        return text, accepted, sources

    for mode in args.modes:
        out = {}
        n_edit_reports = 0
        n_removed = n_inserted = 0
        source_counts = {}
        by_finding = {name: {"removed": 0, "inserted": 0} for name in CHANGE_TARGET_NAMES}
        for sid in ids:
            text = reports[sid]
            removed_j, inserted_j = [], []
            if mode in ("veto", "both"):
                text, removed_j, _ = apply_veto(sid, text)
            if mode in ("insert", "both"):
                text, inserted_j, sources = apply_insert(sid, text)
                for src in sources.values():
                    source_counts[src] = source_counts.get(src, 0) + 1
            out[sid] = text
            if text != reports[sid]:
                n_edit_reports += 1
            n_removed += len(removed_j)
            n_inserted += len(inserted_j)
            for j in removed_j:
                by_finding[CHANGE_TARGET_NAMES[j]]["removed"] += 1
            for j in inserted_j:
                by_finding[CHANGE_TARGET_NAMES[j]]["inserted"] += 1
        outputs[mode] = out
        stats["modes"][mode] = {"edited_reports": n_edit_reports,
                                "removed": n_removed, "inserted": n_inserted,
                                "sources": source_counts}
        stats["by_finding"] = by_finding
        print(mode, stats["modes"][mode], flush=True)

    # save csvs
    for mode, out in outputs.items():
        pd.DataFrame({"dicom_id": ids,
                      "reference_report": [refs[sid] for sid in ids],
                      "generated_report": [out[sid] for sid in ids]}).to_csv(
            os.path.join(args.out_dir, f"{mode}_reports.csv"), index=False)

    if args.log_insertions and log_rows:
        pd.DataFrame(log_rows).to_csv(args.log_insertions, index=False)
        print(f"wrote {len(log_rows)} insertion decisions -> {args.log_insertions}")

    with open(os.path.join(args.out_dir, "edit_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    if args.skip_metrics:
        print("skip metrics; saved", args.out_dir)
        return

    metric_args = {
        "chexbert_path": os.path.join(args.ckpt_dir, "chexbert.pth"),
        "bert_path": os.path.join(args.ckpt_dir, "google-bert", "bert-base-uncased"),
        "radgraph_path": os.path.join(args.ckpt_dir, "radgraph"),
    }
    results = {}
    for mode, out in outputs.items():
        print(f"scoring {mode} ...", flush=True)
        results[mode] = compute_all_scores([refs[sid] for sid in ids],
                                           [out[sid] for sid in ids], metric_args)
    with open(os.path.join(args.out_dir, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    keys = ["Radgraph-partial", "chexbert_5_micro_f1", "chexbert_all_micro_f1",
            "BLEU_4", "METEOR", "ROUGE_L", "CIDer"]
    lines = [f"# Evidence-grounded reconciliation ({args.split})", "",
             f"- reports: {len(ids)}, with prior text: {stats['with_prior']}",
             f"- t_remove={args.t_remove}, t_insert_prior={args.t_insert_prior}, "
             f"t_insert_image={args.t_insert_image}", "",
             "## edits", "", "| mode | edited reports | removed | inserted |",
             "|---|---:|---:|---:|"]
    for mode, st in stats["modes"].items():
        lines.append(f"| {mode} | {st['edited_reports']} | {st['removed']} | {st['inserted']} |")
    lines += ["", "## metrics", "", "| metric | " + " | ".join(results) + " |",
              "|---|" + "---:|" * len(results)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(
            f"{results[m].get(k):.4f}" if results[m].get(k) is not None else "-"
            for m in results) + " |")
    lines += ["", "## RCB", "", "| mode | RB | RC | RCB |", "|---|---:|---:|---:|"]
    for m, v in results.items():
        rg, b4, cx = v["Radgraph-partial"], v["BLEU_4"], v["chexbert_all_micro_f1"]
        lines.append(f"| {m} | {rg + b4:.4f} | {rg + cx:.4f} | {rg + b4 + cx:.4f} |")
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
