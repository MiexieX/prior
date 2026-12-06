#!/usr/bin/env python
"""Zero-training headroom analysis for change-aware decoding.

Compares how well the official Stage-2 model and a locally trained Stage-2 model
describe interval changes (new / resolved / stable) between the prior and current
study. This does not modify or train any model.

Example:
    python local/tools/analyze_change_headroom.py \
        --official_csv generated_reports/mimic-cxr-generated-reports-24-03-2025_18-07-41.csv \
        --mine_csv experiments/mimic_cxr/report-generation-gpt2/finetune_20261119_153317/generated_reports/val_reports_epoch-21_25-11-2026_19-04-57.csv \
        --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
        --ckpt_dir checkpoints \
        --out_dir experiments/change_headroom
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import pandas as pd
import torch

# Make `tools` resolve to local/tools when running this file directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools.metrics.f1chexbert import (  # noqa: E402
    F1CheXbert,
    generate_attention_masks,
    tokenize,
)

# 14 CheXbert targets; the last one ("No Finding") is excluded from change labels.
TARGET_NAMES = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
    "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
    "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
    "No Finding",
]
CHANGE_NAMES = {0: "new", 1: "resolved", 2: "stable"}
IGNORE = -100
UNKNOWN = -1


class CheXbertBatchLabeler:
    """CheXbert labeler with batched inference.

    Returns, for every report, a list of 14 CheXbert class ids:
        0 = blank/not mentioned
        1 = positive/present
        2 = negative/absent
        3 = uncertain
    """

    def __init__(self, ckpt_dir, device=None, batch_size=64):
        self.batch_size = batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._f1 = F1CheXbert(
            chexbert_checkpoint=os.path.join(ckpt_dir, "chexbert.pth"),
            model_checkpoint=os.path.join(ckpt_dir, "google-bert", "bert-base-uncased"),
            tokenizer_checkpoint=os.path.join(ckpt_dir, "google-bert", "bert-base-uncased"),
            device=self.device,
        )
        self.model = self._f1.model
        self.tokenizer = self._f1.tokenizer

    @torch.no_grad()
    def label(self, texts):
        results = []
        for start in range(0, len(texts), self.batch_size):
            chunk = [str(x) if x is not None else "" for x in texts[start:start + self.batch_size]]
            encoded = tokenize(pd.Series(chunk), self.tokenizer)
            max_len = max(len(ids) for ids in encoded)
            pad_id = self.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = 0
            batch = torch.full((len(encoded), max_len), pad_id, dtype=torch.long)
            lengths = []
            for i, ids in enumerate(encoded):
                batch[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                lengths.append(len(ids))
            attn = generate_attention_masks(batch, lengths, self.device)
            logits = self.model(batch.to(self.device), attn)
            preds = [head.argmax(dim=1).cpu().tolist() for head in logits]
            for i in range(len(chunk)):
                results.append([preds[j][i] for j in range(len(preds))])
        return results


def binary_state(chexbert_id):
    """Map CheXbert class id to 1=present, 0=absent, None=ignore/uncertain."""
    if chexbert_id == 1:
        return 1
    if chexbert_id == 2:
        return 0
    return None


def change_state(prior_state, current_state):
    """0=new, 1=resolved, 2=stable, IGNORE if not comparable."""
    if prior_state is None or current_state is None:
        return IGNORE
    if prior_state == 0 and current_state == 1:
        return 0
    if prior_state == 1 and current_state == 0:
        return 1
    if prior_state == current_state:
        return 2
    return IGNORE


def read_csv_map(path):
    df = pd.read_csv(path)
    if "dicom_id" not in df.columns or "generated_report" not in df.columns:
        raise ValueError(f"Unexpected CSV columns in {path}: {df.columns.tolist()}")
    # The CSV's dicom_id is "{subject_id}_{study_id}_{dicom_id}".
    return dict(zip(df["dicom_id"].astype(str), df["generated_report"].astype(str)))


def load_prior_findings(sectioned_csv):
    """study_id -> Findings from the MIMIC-CXR sectioned report CSV."""
    if not sectioned_csv or not os.path.exists(sectioned_csv):
        return {}
    df = pd.read_csv(sectioned_csv, usecols=["study_id", "Findings", "Impression"])
    prior = {}
    for sid, findings, impression in zip(
        df["study_id"].astype(str), df["Findings"].fillna(""), df["Impression"].fillna("")
    ):
        text = str(findings).strip() or str(impression).strip()
        if text:
            prior[sid] = text
    return prior


def study_id_from_image_path(image_path):
    """p10/p10000032/s50414267/xxx.jpg -> '50414267'."""
    if not image_path:
        return None
    parts = str(image_path).replace("\\", "/").split("/")
    for part in reversed(parts):
        if part.startswith("s") and part[1:].isdigit():
            return part[1:]
    return None


def evaluate_model(name, generated_map, items, labeler, prior_lookup, batch_size=64):
    rows = []
    texts, kinds = [], []

    for item in items:
        prior = item.get("prior_study")
        prior_findings = None
        if prior:
            latest = prior.get("latest_study")
            if latest:
                prior_findings = latest.get("findings")
                if not prior_findings:
                    sid = study_id_from_image_path(latest.get("image_path"))
                    prior_findings = prior_lookup.get(sid)
        sample_id = f"{item['subject_id']}_{item['study_id']}_{item['id']}"
        generated = generated_map.get(sample_id)
        if generated is None:
            continue
        rows.append((item, sample_id, prior_findings, generated))
        texts.extend([item.get("findings", ""), prior_findings or "", generated])
        kinds.extend(["current", "prior", "generated"])

    labels = labeler.label(texts)
    by_kind = {"current": [], "prior": [], "generated": []}
    for i, kind in enumerate(kinds):
        by_kind[kind].append(labels[i])

    # Rebuild per-sample labels from the flat order.
    n = len(rows)
    cur_labels = by_kind["current"]
    pri_labels = by_kind["prior"]
    gen_labels = by_kind["generated"]

    stats = {
        "model": name,
        "samples": 0,
        "samples_with_prior": 0,
        "ref_valid_findings": 0,
        "generated_valid_findings": 0,
        "exact_correct": 0,
        "covered_correct": 0,
        "omitted": 0,
        "wrong_change": 0,
        "ref_new_resolved": 0,
        "new_resolved_correct": 0,
        "new_resolved_omitted": 0,
        "new_resolved_wrong": 0,
        "ref_stable": 0,
        "stable_correct": 0,
        "stable_omitted": 0,
        "stable_to_change": 0,
        "per_finding": defaultdict(lambda: {"n": 0, "correct": 0, "omitted": 0, "wrong": 0}),
    }

    for i, (item, sample_id, prior_findings, generated) in enumerate(rows):
        stats["samples"] += 1
        if not prior_findings:
            continue
        stats["samples_with_prior"] += 1
        for j in range(len(TARGET_NAMES) - 1):  # exclude No Finding
            ps = binary_state(pri_labels[i][j])
            cs = binary_state(cur_labels[i][j])
            ref_change = change_state(ps, cs)
            if ref_change == IGNORE:
                continue
            stats["ref_valid_findings"] += 1
            gs = binary_state(gen_labels[i][j])
            gen_change = change_state(ps, gs) if gs is not None else IGNORE
            f = stats["per_finding"][TARGET_NAMES[j]]
            f["n"] += 1

            # Count the reference class before any early `continue`, otherwise
            # omitted new/resolved cases are excluded from the denominator.
            is_ref_change = ref_change in (0, 1)
            if is_ref_change:
                stats["ref_new_resolved"] += 1
            else:
                stats["ref_stable"] += 1

            if gen_change == IGNORE:
                stats["omitted"] += 1
                f["omitted"] += 1
                if is_ref_change:
                    stats["new_resolved_omitted"] += 1
                else:
                    stats["stable_omitted"] += 1
                continue
            stats["generated_valid_findings"] += 1
            if gen_change == ref_change:
                stats["exact_correct"] += 1
                stats["covered_correct"] += 1
                f["correct"] += 1
                if is_ref_change:
                    stats["new_resolved_correct"] += 1
                else:
                    stats["stable_correct"] += 1
            else:
                stats["wrong_change"] += 1
                f["wrong"] += 1
                if is_ref_change:
                    stats["new_resolved_wrong"] += 1
                elif gen_change in (0, 1):
                    stats["stable_to_change"] += 1

    n = max(1, stats["ref_valid_findings"])
    stats["coverage"] = stats["generated_valid_findings"] / n
    stats["exact_accuracy_strict"] = stats["exact_correct"] / n
    stats["accuracy_on_covered"] = (
        stats["covered_correct"] / max(1, stats["generated_valid_findings"])
    )
    stats["omission_rate"] = stats["omitted"] / n
    stats["new_resolved_recall"] = (
        stats["new_resolved_correct"] / max(1, stats["ref_new_resolved"])
    )
    stats["new_resolved_omission_rate"] = (
        stats["new_resolved_omitted"] / max(1, stats["ref_new_resolved"])
    )
    stats["new_resolved_wrong_rate"] = (
        stats["new_resolved_wrong"] / max(1, stats["ref_new_resolved"])
    )
    stats["stable_accuracy"] = stats["stable_correct"] / max(1, stats["ref_stable"])
    stats["stable_omission_rate"] = stats["stable_omitted"] / max(1, stats["ref_stable"])
    stats["stable_accuracy_on_covered"] = (
        stats["stable_correct"] / max(1, stats["ref_stable"] - stats["stable_omitted"])
    )
    stats["stable_to_change_rate"] = stats["stable_to_change"] / max(1, stats["ref_stable"])
    stats["per_finding"] = dict(stats["per_finding"])
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official_csv", required=True)
    parser.add_argument("--mine_csv", required=True)
    parser.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    parser.add_argument("--sectioned_csv", default="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv")
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--out_dir", default="experiments/change_headroom")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    ann = json.load(open(args.ann_path))
    items = ann[args.split]
    if args.limit:
        items = items[:args.limit]

    official = read_csv_map(args.official_csv)
    mine = read_csv_map(args.mine_csv)
    prior_lookup = load_prior_findings(args.sectioned_csv)

    labeler = CheXbertBatchLabeler(
        ckpt_dir=args.ckpt_dir, device=args.device, batch_size=args.batch_size
    )

    official_stats = evaluate_model("official", official, items, labeler, prior_lookup, args.batch_size)
    mine_stats = evaluate_model("mine", mine, items, labeler, prior_lookup, args.batch_size)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "change_headroom.json"), "w", encoding="utf-8") as f:
        json.dump({"official": official_stats, "mine": mine_stats}, f, ensure_ascii=False, indent=2)

    lines = [
        "# Change-consistency headroom analysis",
        "",
        f"- split: `{args.split}`",
        f"- samples: {official_stats['samples']}",
        f"- samples with prior: {official_stats['samples_with_prior']}",
        f"- comparable findings: {official_stats['ref_valid_findings']}",
        f"- reference new/resolved findings: {official_stats['ref_new_resolved']}",
        f"- reference stable findings: {official_stats['ref_stable']}",
        "",
        "| model | coverage | strict acc | acc on covered | new/resolved recall | new/resolved omission | new/resolved wrong | stable acc (strict) | stable omission | stable→change |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in (official_stats, mine_stats):
        lines.append(
            "| {model} | {coverage:.4f} | {exact_accuracy_strict:.4f} | {accuracy_on_covered:.4f} | "
            "{new_resolved_recall:.4f} | {new_resolved_omission_rate:.4f} | {new_resolved_wrong_rate:.4f} | "
            "{stable_accuracy:.4f} | {stable_omission_rate:.4f} | {stable_to_change_rate:.4f} |".format(**s)
        )
    lines += ["", "## Per-finding (official / mine)", "",
              "| finding | n | official correct | mine correct | official omission | mine omission |",
              "|---|---:|---:|---:|---:|---:|"]
    for finding in TARGET_NAMES[:-1]:
        o = official_stats["per_finding"].get(finding, {})
        m = mine_stats["per_finding"].get(finding, {})
        lines.append(
            f"| {finding} | {o.get('n', 0)} | {o.get('correct', 0)} | {m.get('correct', 0)} | "
            f"{o.get('omitted', 0)} | {m.get('omitted', 0)} |"
        )
    lines += ["", "## Counts", "", "```json", json.dumps(
        {"official": {k: v for k, v in official_stats.items() if k != "per_finding"},
         "mine": {k: v for k, v in mine_stats.items() if k != "per_finding"}},
        ensure_ascii=False, indent=2), "```", ""]
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))


if __name__ == "__main__":
    main()
