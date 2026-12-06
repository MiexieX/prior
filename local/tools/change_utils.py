#!/usr/bin/env python
"""Utilities for report-derived interval-change labels.

CheXbert class ids:
    0 = blank / not mentioned
    1 = positive / present
    2 = negative / absent
    3 = uncertain

Change class ids used for supervision:
    0 = new       (prior absent, current present)
    1 = resolved  (prior present, current absent)
    2 = stable    (same state)
   -100 = ignore  (blank/uncertain/no prior)
"""
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools.metrics.f1chexbert import (  # noqa: E402
    F1CheXbert,
    generate_attention_masks,
    tokenize,
)

TARGET_NAMES = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
    "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
    "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
    "No Finding",
]
# No Finding is excluded from interval-change supervision (it is the inverse of
# other findings and would duplicate/cancel them).
CHANGE_TARGET_NAMES = TARGET_NAMES[:-1]
NUM_CHANGE_TARGETS = len(CHANGE_TARGET_NAMES)

CHANGE_NAMES = {0: "new", 1: "resolved", 2: "stable"}
IGNORE = -100


class CheXbertBatchLabeler:
    """Batched CheXbert report labeler."""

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
    """1=present, 0=absent, None=blank/uncertain."""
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


def load_prior_findings(sectioned_csv):
    """study_id -> report text from the MIMIC-CXR sectioned report CSV."""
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
