#!/usr/bin/env python
"""Train a 5-class progression probe on rad-dino current/prior features.

Labels come from build_progression_labels.py (rule-based direction words).
The model sees [f_cur, f_pri, diff, |diff|] + finding one-hot and predicts
new/worse/improved/stable/resolved.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import change_probe_verifier as cpv  # noqa: E402
from change_utils import CHANGE_TARGET_NAMES  # noqa: E402

N_FIND = len(CHANGE_TARGET_NAMES)
DIRS = ["new", "worse", "improved", "stable", "resolved"]


class ProgressionMLP(nn.Module):
    def __init__(self, in_dim, hidden=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 5),
        )

    def forward(self, x):
        return self.net(x)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--scaler_probe", default="experiments/mimic_cxr/probes_240k/probe_verify/probes.pt")
    p.add_argument("--train_labels", default="experiments/mimic_cxr/progression_labels_train50k.json")
    p.add_argument("--val_labels", default="experiments/mimic_cxr/progression_labels_val.json")
    p.add_argument("--out_path", default="experiments/mimic_cxr/progression_probe/progression_probe.pt")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_split(cache_dir, split):
    c = np.load(os.path.join(cache_dir, f"{split}.npz"), allow_pickle=True)
    return {str(sid): i for i, sid in enumerate(c["ids"])}, c


def build_pairs(labels_path, idx, feats, finding_onehot):
    data = json.load(open(labels_path))
    labels = data["labels"]
    xs, ys, fs = [], [], []
    for sid, arr in labels.items():
        if sid not in idx:
            continue
        i = idx[sid]
        for j, y in enumerate(arr):
            if y < 0:
                continue
            xs.append(i)
            ys.append(y)
            fs.append(j)
    print(f"{labels_path}: pairs={len(ys)}", flush=True)
    x = feats[np.array(xs)]
    f = finding_onehot[np.array(fs)]
    return np.concatenate([x, f], axis=1).astype(np.float32), np.array(ys, dtype=np.int64)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    ckpt = torch.load(args.scaler_probe, map_location="cpu", weights_only=False)
    scaler = ckpt["scaler"]
    idx_tr, ctr = load_split(args.cache_dir, "train")
    idx_va, cva = load_split(args.cache_dir, "val")

    def feats(c):
        fc = (c["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
        fp = (c["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
        return np.concatenate([fc, fp, fc - fp, np.abs(fc - fp)], axis=1).astype(np.float32)

    ftr, fva = feats(ctr), feats(cva)
    onehot = np.eye(N_FIND, dtype=np.float32)
    Xtr, ytr = build_pairs(args.train_labels, idx_tr, ftr, onehot)
    Xva, yva = build_pairs(args.val_labels, idx_va, fva, onehot)
    print("train", Xtr.shape, "val", Xva.shape, flush=True)

    # class weights
    counts = np.bincount(ytr, minlength=5).astype(np.float64)
    weights = counts.sum() / (5 * np.maximum(counts, 1))
    print("class counts", counts.tolist(), "weights", weights.round(3).tolist(), flush=True)
    w = torch.tensor(weights, dtype=torch.float32, device=device)

    model = ProgressionMLP(Xtr.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva).to(device); yva_t = torch.from_numpy(yva).to(device)
    best_f1, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        total = 0.0
        for start in range(0, len(perm), args.batch_size):
            sel = perm[start:start + args.batch_size]
            xb = Xtr_t[sel].to(device)
            yb = ytr_t[sel].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(sel)
        model.eval()
        with torch.no_grad():
            pred = model(Xva_t).argmax(dim=1).cpu().numpy()
        macro = f1_score(yva, pred, average="macro", labels=[0, 1, 2, 3, 4], zero_division=0)
        acc = float((pred == yva).mean())
        if macro > best_f1:
            best_f1 = macro
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch+1}: loss={total/len(perm):.4f} val_acc={acc:.4f} val_macroF1={macro:.4f}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xva_t).argmax(dim=1).cpu().numpy()
    print("\nval report:")
    print(classification_report(yva, pred, labels=[0, 1, 2, 3, 4],
                                target_names=DIRS, zero_division=0, digits=3))
    print("confusion matrix:\n", confusion_matrix(yva, pred, labels=[0, 1, 2, 3, 4]))
    print("majority baseline acc:", float((yva == np.bincount(ytr).argmax()).mean()))
    torch.save({"state_dict": model.state_dict(), "hidden": args.hidden,
                "dropout": args.dropout, "scaler": scaler, "dirs": DIRS},
               args.out_path)
    print("saved", args.out_path)


if __name__ == "__main__":
    main()
