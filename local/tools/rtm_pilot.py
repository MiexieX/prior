#!/usr/bin/env python
"""RTM pilot: longitudinal reportability transition model for MIMIC-CXR.

This is the val-only diagnostic for the LRR idea:

  r_t   = whether the current report should mention a finding
  s_t   = image state at t (presence probe)
  s_t-1 = image state at t-1 (presence probe)
  r_t-1 = whether the prior report mentioned the finding

We train a small transformer over the 13 findings:

  p(r_t | r_t-1, s_t, s_t-1, change, context)

and compare it with the RAC image-only mention probe on val.  No test data is
read.  The existing RAC val insertion table is used for a label-level policy
simulation.

Usage:
  CUDA_VISIBLE_DEVICES=2 python local/tools/rtm_pilot.py \
    --out_dir experiments/mimic_cxr/reportability/rtm_pilot

Outputs (out_dir):
  metrics.json          model comparison / per-finding AUC / calibration
  val_predictions.csv   per (id, finding) scores
  policy_sweep.csv      label-level insertion policies
  reportability_val_rtm.md
  model.pt              best RTM checkpoint + scaler
  config.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import change_probe_verifier as cpv  # noqa: E402
from change_utils import CHANGE_TARGET_NAMES  # noqa: E402

N_FIND = len(CHANGE_TARGET_NAMES)

FEATURE_NAMES = [
    "p_cur_state",      # presence probe, current image
    "p_pri_state",      # presence probe, prior image
    "p_new",            # analytic transition: new
    "p_resolved",       # analytic transition: resolved
    "p_change",         # analytic transition: new + resolved
    "has_prior",        # 0/1
    "prior_mention",    # r_t-1, 0/1
    "p_cur_mention",    # RAC image-only mention probe (baseline)
    "mention_x_prior",  # interaction
    "mention_x_change", # interaction
    "prior_x_change",   # interaction
]

# feature indices per variant
VARIANTS = {
    # image state + transition only (no prior mention, no mention probe)
    "state": [0, 1, 2, 3, 4, 5],
    # add prior mention: the longitudinal signal without the RAC probe
    "state_prior": [0, 1, 2, 3, 4, 5, 6],
    # add the RAC mention probe: strongest model, but partly stacking
    "full": [0, 1, 2, 3, 4, 5, 6, 7],
    # explicit interactions
    "full_interact": list(range(len(FEATURE_NAMES))),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--label_path",
                   default="experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json")
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--presence_probe",
                   default="experiments/mimic_cxr/probes_240k/probe_verify/probes.pt")
    p.add_argument("--mention_probe",
                   default="experiments/mimic_cxr/probes_240k/probe_mention/probes.pt")
    p.add_argument("--candidates_csv",
                   default="experiments/mimic_cxr/RSR/calibration_val/candidates.csv")
    p.add_argument("--calibration_json",
                   default="experiments/mimic_cxr/RSR/calibration_val/calibration.json")
    p.add_argument("--out_dir",
                   default="experiments/mimic_cxr/reportability/rtm_pilot")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=9233)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--unlabeled_weight", type=float, default=0.1,
                   help="PU-style weight for non-mentioned findings")
    p.add_argument("--val_subject_ratio", type=float, default=0.05,
                   help="subject-level holdout for early stopping")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--max_train", type=int, default=None,
                   help="debug: subsample train samples")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()))
    p.add_argument("--skip_simulate", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_probe_scores(cache, probe_path, device):
    ckpt = torch.load(probe_path, map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    models, scaler = cpv.load_probes(probe_path, torch.device(device), hidden)
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))
    return p_cur.astype(np.float32), p_pri.astype(np.float32)


def build_split(cache, labels, p_cur_state, p_pri_state, p_cur_mention):
    ids = [str(x) for x in cache["ids"]]
    n = len(ids)
    has_prior = np.zeros(n, dtype=np.float32)
    y_cur = np.zeros((n, N_FIND), dtype=np.float32)
    y_prior = np.zeros((n, N_FIND), dtype=np.float32)
    for i, sid in enumerate(ids):
        rec = labels.get(sid)
        if rec is None:
            continue
        has_prior[i] = 1.0 if rec.get("has_prior") else 0.0
        for j in range(N_FIND):
            y_cur[i, j] = 1.0 if rec["current_state"][j] == 1 else 0.0
            y_prior[i, j] = 1.0 if rec["prior_state"][j] == 1 else 0.0

    # No prior image: force prior evidence to zero rather than using the
    # zero-image probe response.
    hp = has_prior[:, None]
    pps = p_pri_state * hp
    pcs = p_cur_state
    p_new = pcs * (1.0 - pps)
    p_res = (1.0 - pcs) * pps
    p_change = p_new + p_res
    hpm = np.repeat(hp, N_FIND, axis=1)
    pm = p_cur_mention

    features = np.stack(
        [
            pcs,
            pps,
            p_new,
            p_res,
            p_change,
            hpm,
            y_prior,
            pm,
            pm * y_prior,
            pm * p_change,
            y_prior * p_change,
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "ids": ids,
        "features": features,
        "y_cur": y_cur,
        "y_prior": y_prior,
        "has_prior": has_prior,
        "p_cur_state": pcs,
        "p_pri_state": pps,
        "p_change": p_change,
        "p_cur_mention": pm,
    }


def fit_scaler(X):
    flat = X.reshape(-1, X.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(X, mean, std):
    return ((X - mean[None, None, :]) / std[None, None, :]).astype(np.float32)


def subject_holdout(ids, ratio, seed):
    subjects = np.array([sid.split("_")[0] for sid in ids])
    uniq = np.unique(subjects)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_ho = max(1, int(len(uniq) * ratio))
    ho_sub = set(uniq[:n_ho].tolist())
    mask = np.array([s in ho_sub for s in subjects], dtype=bool)
    return ~mask, mask


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class RTMTransformer(nn.Module):
    def __init__(self, in_dim, d_model=128, nhead=4, layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.finding_embed = nn.Parameter(torch.randn(1, N_FIND, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.proj(x) + self.finding_embed
        h = self.encoder(h)
        h = self.norm(h)
        return self.head(h).squeeze(-1)


def weighted_bce(logits, targets, unlabeled_weight):
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weight = torch.where(
        targets > 0.5, torch.ones_like(targets), torch.full_like(targets, unlabeled_weight)
    )
    return (loss * weight).sum() / weight.sum().clamp(min=1.0)


@torch.no_grad()
def predict(model, X, batch_size=4096, device="cuda"):
    model.eval()
    outs = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start:start + batch_size]).to(device)
        outs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(outs, axis=0)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def macro_auc(y, p, sample_mask=None, finding_mask=None, min_n=20):
    aucs = {}
    for j, name in enumerate(CHANGE_TARGET_NAMES):
        if finding_mask is not None and not finding_mask[j]:
            continue
        m = np.ones(len(y), dtype=bool) if sample_mask is None else sample_mask
        if m.sum() < min_n:
            continue
        yy, pp = y[m, j], p[m, j]
        if len(np.unique(yy)) < 2:
            continue
        aucs[name] = float(roc_auc_score(yy, pp))
    return {
        "macro_auc": float(np.mean(list(aucs.values()))) if aucs else None,
        "per_finding": aucs,
        "n_findings": len(aucs),
    }


def ece(p, y, bins=15):
    p = np.asarray(p, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    total = len(y)
    if total == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        n = int(m.sum())
        if n == 0:
            continue
        e += n / total * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(e)


def curve(p, y, grid):
    rows = []
    total_pos = int(y.sum())
    for t in grid:
        m = p >= t
        n = int(m.sum())
        tp = int((m & (y == 1)).sum())
        fp = int((m & (y == 0)).sum())
        rows.append({
            "threshold": float(t),
            "n": n,
            "tp": tp,
            "fp": fp,
            "precision": tp / n if n else None,
            "coverage": n / len(y) if len(y) else None,
            "recall": tp / total_pos if total_pos else None,
        })
    return rows


def choose_f1_threshold(p, y, min_n=30):
    total_pos = int(y.sum())
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    cum_tp = np.cumsum(ys)
    best = (1.0, 0, 0.0, 0, 0.0)
    for tau in np.unique(ps)[::-1]:
        k = int(np.searchsorted(-ps, -float(tau), side="right"))
        if k < min_n:
            continue
        tp = int(cum_tp[k - 1])
        fp = k - tp
        fn = total_pos - tp
        f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        if f1 > best[2]:
            best = (float(tau), k, float(f1), tp, fp)
    return best


def fit_temperature(p, y):
    """Grid-search temperature on holdout probabilities (logit / T)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    y = np.asarray(y, dtype=np.float64)
    best_t, best_loss = 1.0, float("inf")
    for t in np.arange(0.5, 5.01, 0.05):
        z = logit / t
        q = 1.0 / (1.0 + np.exp(-z))
        q = np.clip(q, 1e-6, 1 - 1e-6)
        loss = float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
        if loss < best_loss:
            best_t, best_loss = float(t), loss
    return best_t, best_loss


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def train_variant(name, feat_idx, split_train, split_holdout, args, device):
    Xtr = split_train["features"][..., feat_idx]
    Xho = split_holdout["features"][..., feat_idx]
    ytr = split_train["y_cur"]
    yho = split_holdout["y_cur"]

    mean, std = fit_scaler(Xtr)
    Xtr = apply_scaler(Xtr, mean, std)
    Xho = apply_scaler(Xho, mean, std)

    print(f"[{name}] Xtr={Xtr.shape} ytr={ytr.shape} Xho={Xho.shape} yho={yho.shape}",
          flush=True)
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                        pin_memory=True, drop_last=False)

    model = RTMTransformer(
        in_dim=len(feat_idx),
        d_model=args.d_model,
        nhead=args.nhead,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auc, best_epoch, best_state = -1.0, -1, None
    bad = 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        total_loss, total_n = 0.0, 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = weighted_bce(logits, yb, args.unlabeled_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * len(xb)
            total_n += len(xb)

        p_ho = predict(model, Xho, device=device)
        auc = float(roc_auc_score(yho.ravel(), p_ho.ravel())) if len(np.unique(yho)) > 1 else None
        history.append({"epoch": epoch, "train_loss": total_loss / max(total_n, 1),
                        "holdout_auc": auc})
        print(f"[{name}] epoch {epoch}: loss={history[-1]['train_loss']:.4f} "
              f"holdout_auc={auc}", flush=True)
        if auc is not None and auc > best_auc + 1e-5:
            best_auc, best_epoch, bad = auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    scaler = {"mean": mean, "std": std, "features": [FEATURE_NAMES[i] for i in feat_idx]}
    return model, scaler, {
        "variant": name,
        "features": [FEATURE_NAMES[i] for i in feat_idx],
        "best_epoch": best_epoch,
        "best_holdout_auc": best_auc,
        "history": history,
    }


def evaluate_variant(model, scaler, split, device):
    X = split["features"][..., [FEATURE_NAMES.index(f) for f in scaler["features"]]]
    X = apply_scaler(X, scaler["mean"], scaler["std"])
    p = predict(model, X, device=device)
    y = split["y_cur"]
    hp = split["has_prior"] > 0.5

    out = {
        "all": macro_auc(y, p, sample_mask=None),
        "has_prior": macro_auc(y, p, sample_mask=hp),
    }
    # flatten ECE on samples with prior (the main application)
    out["ece_has_prior"] = ece(p[hp], y[hp])
    out["ece_all"] = ece(p, y)

    # strata: prior mention, prior image state, change
    strata = {}
    for label, mask in [
        ("prior_mention=1", split["y_prior"] > 0.5),
        ("prior_mention=0", split["y_prior"] < 0.5),
        ("prior_state_hi", split["p_pri_state"] > 0.5),
        ("prior_state_lo", split["p_pri_state"] <= 0.5),
        ("change_hi", split["p_change"] > 0.5),
        ("change_lo", split["p_change"] <= 0.5),
    ]:
        m = mask & hp[:, None]
        # macro over findings, each with its own sample mask
        aucs = {}
        for j, name in enumerate(CHANGE_TARGET_NAMES):
            mm = m[:, j]
            if mm.sum() < 20 or len(np.unique(y[mm, j])) < 2:
                continue
            aucs[name] = float(roc_auc_score(y[mm, j], p[mm, j]))
        strata[label] = {
            "macro_auc": float(np.mean(list(aucs.values()))) if aucs else None,
            "n_findings": len(aucs),
        }
    out["strata"] = strata
    out["_p"] = p
    return out


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate(out_dir, split_val, predictions, variants, args):
    cand = pd.read_csv(args.candidates_csv)
    calib = json.load(open(args.calibration_json))
    base = calib["policies"]["baseline"]
    total_missed = int(calib["policies"]["total_missed_true"])

    # per (id, j) score table
    pred = []
    for i, sid in enumerate(split_val["ids"]):
        for j, name in enumerate(CHANGE_TARGET_NAMES):
            row = {
                "id": sid,
                "finding": name,
                "j": j,
                "p_mention": float(split_val["p_cur_mention"][i, j]),
                "p_cur_state": float(split_val["p_cur_state"][i, j]),
                "p_pri_state": float(split_val["p_pri_state"][i, j]),
                "p_change": float(split_val["p_change"][i, j]),
                "prior_mention": int(split_val["y_prior"][i, j] > 0.5),
                "has_prior": int(split_val["has_prior"][i] > 0.5),
                "y_cur": int(split_val["y_cur"][i, j] > 0.5),
            }
            for vname in variants:
                row[f"p_rtm_{vname}"] = float(predictions[vname][i, j])
            pred.append(row)
    pred = pd.DataFrame(pred)
    pred.to_csv(os.path.join(out_dir, "val_predictions.csv"), index=False)

    # Sanity: merged split labels must agree with the candidate table.
    chk = cand[["id", "j", "prior_mention", "has_prior"]].merge(
        pred[["id", "j", "prior_mention", "has_prior"]], on=["id", "j"],
        suffixes=("_cand", "_pred"), validate="one_to_one")
    for col in ["prior_mention", "has_prior"]:
        diff = np.abs(chk[f"{col}_cand"].astype(float) - chk[f"{col}_pred"].astype(float))
        print(f"sanity {col}: max diff={diff.max():.6f}", flush=True)
    qdiff = np.abs(cand["q_presence"].astype(float) -
                   cand.merge(pred[["id", "j", "p_cur_state"]], on=["id", "j"],
                              validate="one_to_one")["p_cur_state"].astype(float))
    print(f"sanity q_presence vs p_cur_state: max diff={qdiff.max():.6f}", flush=True)

    # Keep the candidate table's prior_mention/has_prior columns.
    pred_small = pred.drop(columns=["prior_mention", "has_prior"])
    merged = cand.merge(pred_small, on=["id", "j"], how="left", validate="one_to_one")
    first_rtm = f"p_rtm_{variants[0]}"
    print(f"candidates={len(cand)} merged={len(merged)} "
          f"missing={int(merged[first_rtm].isna().sum())}", flush=True)
    if merged[first_rtm].isna().any():
        raise RuntimeError("RTM predictions missing for some val candidates")

    # candidate-level AUC
    score_cols = ["p_mention", "p_cur_state"] + [f"p_rtm_{v}" for v in variants]
    cand_auc = {}
    for col in score_cols:
        if merged[col].nunique() < 2:
            continue
        rec = {"all": float(roc_auc_score(merged["truth"], merged[col]))}
        for label, mask in [("prior_mention", merged.prior_mention == 1),
                            ("image_only", merged.prior_mention == 0)]:
            sub = merged[mask]
            rec[label] = float(roc_auc_score(sub["truth"], sub[col])) if sub.truth.nunique() > 1 else None
        rec["ece"] = ece(merged[col].values, merged["truth"].values)
        cand_auc[col] = rec

    # policy evaluation
    truth = merged["truth"].to_numpy(np.int64)
    prior = merged["prior_mention"].to_numpy(np.int64)

    def micro_from_ins(tp_ins, fp_ins):
        tp = base["tp"] + tp_ins
        fp = base["fp"] + fp_ins
        fn = base["fn"] - tp_ins
        p = tp / max(tp + fp, 1e-9)
        r = tp / max(tp + fn, 1e-9)
        return p, r, 2 * p * r / max(p + r, 1e-9)

    def eval_mask(mask, name, score_name):
        mask = np.asarray(mask, dtype=bool)
        n = int(mask.sum())
        tp_ins = int((mask & (truth == 1)).sum())
        fp_ins = n - tp_ins
        p, r, f1 = micro_from_ins(tp_ins, fp_ins)
        return {
            "policy": name,
            "score": score_name,
            "inserted": n,
            "insert_precision": tp_ins / n if n else None,
            "insert_recall": tp_ins / total_missed if total_missed else None,
            "tp_ins": tp_ins,
            "fp_ins": fp_ins,
            "micro_p": p,
            "micro_r": r,
            "micro_f1": f1,
            "delta_f1": f1 - base["f1"],
        }

    policies = []
    # RAC baseline
    rac_mask = np.where(prior == 1,
                        merged["p_mention"].to_numpy() >= 0.6,
                        merged["p_mention"].to_numpy() >= 0.8)
    policies.append(eval_mask(rac_mask, "rac_current_0.6/0.8", "p_mention"))
    # mention global thresholds
    for t in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        policies.append(eval_mask(merged["p_mention"].to_numpy() >= t,
                                  f"mention_global_{t}", "p_mention"))
    # oracle
    policies.append(eval_mask(truth == 1, "oracle_insert_true", "oracle"))

    for vname in variants:
        pv = merged[f"p_rtm_{vname}"].to_numpy()
        # global thresholds
        for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            policies.append(eval_mask(pv >= t, f"rtm_{vname}_global_{t}", f"p_rtm_{vname}"))
        # best insertion F1
        tau, n, f1, tp, fp = choose_f1_threshold(pv, truth, min_n=30)
        policies.append(eval_mask(pv >= tau, f"rtm_{vname}_best_insert_f1(t={tau:.3f})",
                                  f"p_rtm_{vname}"))
        # matched budget with RAC
        k = int(rac_mask.sum())
        order = np.argsort(-pv, kind="mergesort")
        mask_topk = np.zeros(len(pv), dtype=bool)
        mask_topk[order[:k]] = True
        policies.append(eval_mask(mask_topk, f"rtm_{vname}_same_count_as_rac(k={k})",
                                  f"p_rtm_{vname}"))
        # prior-stratified best F1
        strat_mask = np.zeros(len(pv), dtype=bool)
        for g in [0, 1]:
            sub = prior == g
            tau_g, *_ = choose_f1_threshold(pv[sub], truth[sub], min_n=30)
            strat_mask |= sub & (pv >= tau_g)
        policies.append(eval_mask(strat_mask, f"rtm_{vname}_prior_strat_f1",
                                  f"p_rtm_{vname}"))
        # precision-target policies: largest insertion set with precision >= target
        order = np.argsort(-pv, kind="mergesort")
        ps, ys = pv[order], truth[order]
        cum_tp = np.cumsum(ys)
        for target in [0.40, 0.45, 0.50]:
            best = None
            for k in range(30, len(ps) + 1):
                tp = int(cum_tp[k - 1])
                if tp / k >= target:
                    best = (k, ps[k - 1])
            if best is not None:
                k, t = best
                mask = np.zeros(len(pv), dtype=bool)
                mask[order[:k]] = True
                policies.append(eval_mask(mask, f"rtm_{vname}_P>={target}(t={t:.3f})",
                                          f"p_rtm_{vname}"))

    pol = pd.DataFrame(policies).sort_values("micro_f1", ascending=False)
    pol.to_csv(os.path.join(out_dir, "policy_sweep.csv"), index=False)

    return {
        "candidate_auc": cand_auc,
        "policies": pol.to_dict(orient="records"),
        "rac_inserted": int(rac_mask.sum()),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_report(out_dir, metrics, sim, args):
    lines = ["# RTM pilot (val only)", ""]
    lines += [
        f"- train samples: {metrics['data']['train']}",
        f"- val samples: {metrics['data']['val']} (has_prior={metrics['data']['val_has_prior']})",
        f"- unlabeled weight: {args.unlabeled_weight}",
        f"- variants: {', '.join(metrics['variants'].keys())}",
        "",
        "## Model comparison (val, samples with prior)",
        "",
        "| score | macro AUC | ECE |",
        "|---|---:|---:|",
    ]
    for name, rec in metrics["scores"].items():
        lines.append(f"| {name} | {rec['has_prior']['macro_auc']:.4f} | {rec['ece_has_prior']:.4f} |")
    lines += ["", "## Per-finding AUC (val, samples with prior)", ""]
    # build table
    score_names = list(metrics["scores"].keys())
    header = "| finding | " + " | ".join(score_names) + " |"
    lines.append(header)
    lines.append("|---|" + "---:|" * len(score_names))
    for j, finding in enumerate(CHANGE_TARGET_NAMES):
        vals = []
        for s in score_names:
            v = metrics["scores"][s]["has_prior"]["per_finding"].get(finding)
            vals.append(f"{v:.4f}" if v is not None else "-")
        lines.append(f"| {finding} | " + " | ".join(vals) + " |")
    lines += ["", "## Candidate insertion ranking (val)", ""]
    lines += ["| score | AUC all | AUC prior | AUC image | ECE |", "|---|---:|---:|---:|---:|"]
    for col, rec in sim["candidate_auc"].items():
        def f(x):
            return f"{x:.4f}" if x is not None else "-"
        lines.append(f"| {col} | {f(rec['all'])} | {f(rec.get('prior_mention'))} | "
                     f"{f(rec.get('image_only'))} | {f(rec.get('ece'))} |")
    lines += ["", "## Insertion policies (label-level)", "",
              "| policy | inserted | insert P | insert R | micro P | micro R | micro F1 | dF1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in sim["policies"]:
        def f(x):
            return "-" if x is None else f"{x:.4f}"
        lines.append(
            f"| {row['policy']} | {row['inserted']} | {f(row['insert_precision'])} | "
            f"{f(row['insert_recall'])} | {f(row['micro_p'])} | {f(row['micro_r'])} | "
            f"{f(row['micro_f1'])} | {row['delta_f1']:+.4f} |"
        )
    lines += ["", "## Go / no-go", ""]
    best = metrics["go_no_go"]
    for k, v in best.items():
        lines.append(f"- {k}: {v}")
    with open(os.path.join(out_dir, "reportability_val_rtm.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    labels = json.load(open(args.label_path))
    cache_tr = cpv.load_cache(args.cache_dir, "train")
    cache_va = cpv.load_cache(args.cache_dir, "val")
    print(f"cache train={len(cache_tr['ids'])} val={len(cache_va['ids'])}", flush=True)

    if args.max_train:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(len(cache_tr["ids"]), size=min(args.max_train, len(cache_tr["ids"])),
                          replace=False)
        for k in list(cache_tr.keys()):
            if k == "ids":
                cache_tr[k] = [cache_tr[k][i] for i in keep]
            else:
                cache_tr[k] = cache_tr[k][keep]
        print(f"subsampled train -> {len(cache_tr['ids'])}", flush=True)

    p_cur_state_tr, p_pri_state_tr = load_probe_scores(cache_tr, args.presence_probe, device)
    p_cur_mention_tr, _ = load_probe_scores(cache_tr, args.mention_probe, device)
    p_cur_state_va, p_pri_state_va = load_probe_scores(cache_va, args.presence_probe, device)
    p_cur_mention_va, _ = load_probe_scores(cache_va, args.mention_probe, device)

    split_tr = build_split(cache_tr, labels["train"], p_cur_state_tr, p_pri_state_tr,
                           p_cur_mention_tr)
    split_va = build_split(cache_va, labels["val"], p_cur_state_va, p_pri_state_va,
                           p_cur_mention_va)
    print(f"split_tr features={split_tr['features'].shape} "
          f"split_va features={split_va['features'].shape}", flush=True)

    tr_mask, ho_mask = subject_holdout(split_tr["ids"], args.val_subject_ratio, args.seed)
    print(f"tr_mask={tr_mask.shape} ho_mask={ho_mask.shape}", flush=True)
    split_fit = {k: (v[tr_mask] if isinstance(v, np.ndarray) else [x for x, m in zip(v, tr_mask) if m])
                 for k, v in split_tr.items()}
    split_ho = {k: (v[ho_mask] if isinstance(v, np.ndarray) else [x for x, m in zip(v, ho_mask) if m])
                for k, v in split_tr.items()}
    print(f"fit={len(split_fit['ids'])} holdout={len(split_ho['ids'])}", flush=True)

    metrics = {
        "data": {
            "train": int(len(split_tr["ids"])),
            "fit": int(len(split_fit["ids"])),
            "holdout": int(len(split_ho["ids"])),
            "val": int(len(split_va["ids"])),
            "val_has_prior": int(split_va["has_prior"].sum()),
        },
        "variants": {},
        "scores": {},
        "baselines": {},
        "go_no_go": {},
    }

    # baselines
    for name, p in [("mention_probe", split_va["p_cur_mention"]),
                    ("presence_probe", split_va["p_cur_state"])]:
        # evaluate without a model
        hp = split_va["has_prior"] > 0.5
        rec = {
            "has_prior": macro_auc(split_va["y_cur"], p, sample_mask=hp),
            "ece_has_prior": ece(p[hp], split_va["y_cur"][hp]),
            "ece_all": ece(p, split_va["y_cur"]),
        }
        metrics["baselines"][name] = rec
        metrics["scores"][name] = rec

    models = {}
    for vname in args.variants:
        if vname not in VARIANTS:
            raise ValueError(f"unknown variant {vname}")
        t0 = time.time()
        model, scaler, train_info = train_variant(
            vname, VARIANTS[vname], split_fit, split_ho, args, device)
        rec = evaluate_variant(model, scaler, split_va, device)
        p = rec.pop("_p")
        metrics["variants"][vname] = {**train_info, "eval": rec}
        metrics["scores"][vname] = rec
        models[vname] = (model, scaler, p)
        print(f"[{vname}] val macro AUC={rec['has_prior']['macro_auc']:.4f} "
              f"ECE={rec['ece_has_prior']:.4f} ({time.time() - t0:.1f}s)", flush=True)

    # pick best by val macro AUC (has_prior), then candidate AUC later
    best_variant = max(metrics["variants"],
                       key=lambda v: metrics["variants"][v]["eval"]["has_prior"]["macro_auc"] or -1)
    best_model, best_scaler, best_p = models[best_variant]
    torch.save({
        "state_dict": best_model.state_dict(),
        "scaler": best_scaler,
        "args": vars(args),
        "variant": best_variant,
        "feature_names": FEATURE_NAMES,
    }, os.path.join(args.out_dir, "model.pt"))

    predictions = {v: models[v][2] for v in models}
    metrics["best_variant"] = best_variant

    if not args.skip_simulate:
        sim = simulate(args.out_dir, split_va, predictions, list(predictions), args)
        metrics["simulation"] = sim
        # go/no-go
        base_auc = metrics["baselines"]["mention_probe"]["has_prior"]["macro_auc"]
        best_auc = metrics["scores"][best_variant]["has_prior"]["macro_auc"]
        base_cand = sim["candidate_auc"].get("p_mention", {}).get("all")
        best_cand = sim["candidate_auc"].get(f"p_rtm_{best_variant}", {}).get("all")
        # matched-budget precision vs RAC
        rac = next((r for r in sim["policies"] if r["policy"] == "rac_current_0.6/0.8"), None)
        matched = next((r for r in sim["policies"]
                        if r["policy"].startswith(f"rtm_{best_variant}_same_count_as_rac")), None)
        metrics["go_no_go"] = {
            "baseline_macro_auc": base_auc,
            "best_macro_auc": best_auc,
            "delta_macro_auc": (best_auc - base_auc) if base_auc is not None and best_auc is not None else None,
            "baseline_candidate_auc": base_cand,
            "best_candidate_auc": best_cand,
            "delta_candidate_auc": (best_cand - base_cand) if base_cand is not None and best_cand is not None else None,
            "rac_inserted": sim["rac_inserted"],
            "rac_insert_precision": rac["insert_precision"] if rac else None,
            "matched_insert_precision": matched["insert_precision"] if matched else None,
            "matched_micro_f1": matched["micro_f1"] if matched else None,
            "rac_micro_f1": rac["micro_f1"] if rac else None,
        }
        write_report(args.out_dir, metrics, sim, args)
    else:
        sim = None

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        # drop history for readability? keep it
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"\nbest variant: {best_variant}")
    for name, rec in metrics["scores"].items():
        print(f"  {name:20s} macro_auc={rec['has_prior']['macro_auc']:.4f} "
              f"ece={rec['ece_has_prior']:.4f}")
    if sim is not None:
        print("candidate AUC:")
        for col, rec in sim["candidate_auc"].items():
            print(f"  {col:24s} all={rec['all']:.4f} "
                  f"prior={rec.get('prior_mention')} image={rec.get('image_only')}")
        print("top policies:")
        for row in sim["policies"][:10]:
            print(f"  {row['policy']:50s} ins={row['inserted']:5d} "
                  f"P={row['insert_precision']} R={row['insert_recall']} "
                  f"microF1={row['micro_f1']:.4f} dF1={row['delta_f1']:+.4f}")
        print("go/no-go:", json.dumps(metrics["go_no_go"], ensure_ascii=False, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
