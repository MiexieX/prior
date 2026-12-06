#!/usr/bin/env python
"""Decoupled change-probe verifier for PriorRG Stage 2.

Stage 1 of the experiment:
  1. extract frozen rad-dino features for current / prior images
  2. train lightweight state (13 findings) and transition (13 x 3) probes
  3. validate whether the probes can rank report candidates by change
     correctness (reference-free at inference; labels only for training)

Commands:
  python local/tools/change_probe_verifier.py extract  ...
  python local/tools/change_probe_verifier.py train    ...
  python local/tools/change_probe_verifier.py validate ...
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from change_utils import CHANGE_TARGET_NAMES, IGNORE, CheXbertBatchLabeler  # noqa: E402

NUM_FINDINGS = len(CHANGE_TARGET_NAMES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["extract", "train", "validate"])
    p.add_argument("--ann_path", default="/tmp/change_pilot/pilot_ann.json")
    p.add_argument("--label_path", default="/tmp/change_pilot/pilot_change_labels.json")
    p.add_argument("--images_dir", default="/srv/datasets/mimic_cxr/images")
    p.add_argument("--rad_dino_path", default="checkpoints/microsoft/rad-dino")
    p.add_argument("--ckpt_zoo_dir", default="checkpoints")
    p.add_argument("--cache_dir", default="/tmp/change_pilot/probe_cache")
    p.add_argument("--out_dir", default="/tmp/change_pilot/probe_verify")
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=9233)
    p.add_argument("--limit", type=int, default=None, help="debug: only use N samples per split")
    p.add_argument("--offset", type=int, default=0,
                   help="start offset for sharded feature extraction")
    # probe training
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--probe_batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=10)
    # validation
    p.add_argument("--candidates_jsonl", default="/tmp/change_pilot/rerank/rerank_details.jsonl")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
class PairDataset(Dataset):
    def __init__(self, ann_path, split, images_dir, processor, limit=None, offset=0):
        ann = json.load(open(ann_path))[split]
        items = [it for it in ann if len(it.get("findings_factual_serialization") or "") > 0]
        if offset:
            items = items[offset:]
        if limit:
            items = items[:limit]
        self.items = items
        self.images_dir = images_dir
        self.processor = processor

    def __len__(self):
        return len(self.items)

    def _load(self, rel_path):
        image = Image.open(os.path.join(self.images_dir, rel_path)).convert("RGB")
        return self.processor(image, return_tensors="pt").pixel_values[0]

    def __getitem__(self, idx):
        item = self.items[idx]
        sample_id = f"{item['subject_id']}_{item['study_id']}_{item['id']}"
        cur_path = item["anchor_scan"]["image_path"][0]
        cur_image = self._load(cur_path)
        prior = item.get("prior_study") or {}
        latest = prior.get("latest_study")
        if latest and latest.get("image_path"):
            pri_image = self._load(latest["image_path"])
            has_prior = True
        else:
            pri_image = torch.zeros_like(cur_image)
            has_prior = False
        return {
            "id": sample_id,
            "cur": cur_image,
            "pri": pri_image,
            "has_prior": has_prior,
        }


@torch.no_grad()
def encode_images(backbone, pixel_values):
    out = backbone(pixel_values=pixel_values).last_hidden_state
    cls = out[:, 0]
    mean = out[:, 1:].mean(dim=1)
    return torch.cat([cls, mean], dim=-1)


def extract(args):
    os.makedirs(args.cache_dir, exist_ok=True)
    processor = AutoImageProcessor.from_pretrained(args.rad_dino_path)
    backbone = AutoModel.from_pretrained(args.rad_dino_path).to(args.device).eval()

    for split in args.splits:
        ds = PairDataset(args.ann_path, split, args.images_dir, processor,
                         limit=args.limit, offset=args.offset)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, drop_last=False)
        ids, feats_cur, feats_pri, has_prior = [], [], [], []
        for step, batch in enumerate(loader):
            cur = batch["cur"].to(args.device)
            fc = encode_images(backbone, cur)
            fp = torch.zeros_like(fc)
            mask = batch["has_prior"].bool()
            if mask.any():
                fp[mask] = encode_images(backbone, batch["pri"][mask].to(args.device))
            ids.extend(batch["id"])
            feats_cur.append(fc.cpu())
            feats_pri.append(fp.cpu())
            has_prior.extend(mask.tolist())
            if (step + 1) % 50 == 0:
                print(f"[{split}] {step + 1}/{len(loader)}", flush=True)
        np.savez(
            os.path.join(args.cache_dir, f"{split}.npz")
            if (args.offset == 0 and args.limit is None)
            else os.path.join(args.cache_dir, f"{split}_off{args.offset}_n{len(ids)}.npz"),
            ids=np.array(ids),
            f_cur=torch.cat(feats_cur).numpy().astype(np.float32),
            f_pri=torch.cat(feats_pri).numpy().astype(np.float32),
            has_prior=np.array(has_prior),
        )
        print(f"saved {split}: {len(ids)} samples (offset={args.offset}) -> {args.cache_dir}", flush=True)


# --------------------------------------------------------------------------- #
# Probe models
# --------------------------------------------------------------------------- #
class MLPProbe(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_cache(cache_dir, split):
    data = np.load(os.path.join(cache_dir, f"{split}.npz"), allow_pickle=True)
    return {
        "ids": [str(x) for x in data["ids"]],
        "f_cur": data["f_cur"],
        "f_pri": data["f_pri"],
        "has_prior": data["has_prior"],
    }


def build_labels(label_map, ids):
    n = len(ids)
    cur = np.full((n, NUM_FINDINGS), -100, dtype=np.int64)
    pri = np.full((n, NUM_FINDINGS), -100, dtype=np.int64)
    chg = np.full((n, NUM_FINDINGS), -100, dtype=np.int64)
    for i, sid in enumerate(ids):
        rec = label_map.get(sid)
        if not rec:
            continue
        for j in range(NUM_FINDINGS):
            cv = rec["current_state"][j]
            pv = rec["prior_state"][j]
            cur[i, j] = -100 if cv is None else int(cv)
            pri[i, j] = -100 if pv is None else int(pv)
            chg[i, j] = int(rec["change"][j])
    return cur, pri, chg


def standardize(train, others):
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True) + 1e-6
    return [(x - mean) / std for x in [train, *others]]


def masked_bce_loss(logits, labels, pos_weight):
    mask = labels != -100
    target = torch.where(mask, labels.float(), torch.zeros_like(labels, dtype=torch.float))
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, target, pos_weight=pos_weight, reduction="none")
    return (bce * mask).sum() / mask.sum().clamp(min=1)


def masked_ce_loss(logits, labels, class_weight):
    return nn.functional.cross_entropy(
        logits.reshape(-1, 3), labels.reshape(-1), weight=class_weight, ignore_index=-100)


@torch.no_grad()
def predict_state(model, x, batch_size=512):
    model.eval()
    outs = []
    for start in range(0, len(x), batch_size):
        outs.append(torch.sigmoid(model(torch.from_numpy(x[start:start + batch_size]).to(next(model.parameters()).device))).cpu())
    return torch.cat(outs).numpy()


@torch.no_grad()
def predict_transition(model, x, batch_size=512):
    model.eval()
    outs = []
    for start in range(0, len(x), batch_size):
        logits = model(torch.from_numpy(x[start:start + batch_size]).to(next(model.parameters()).device))
        outs.append(torch.softmax(logits, dim=-1).reshape(-1, NUM_FINDINGS, 3).cpu())
    return torch.cat(outs).numpy()


def auc_safe(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def train_one_probe(name, x_tr, y_tr, x_va, y_va, x_te, y_te, kind, args):
    in_dim, out_dim = x_tr.shape[1], (NUM_FINDINGS if kind == "bce" else NUM_FINDINGS * 3)
    model = MLPProbe(in_dim, out_dim, args.hidden, args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    x_tr_t = torch.from_numpy(x_tr).to(args.device)
    y_tr_t = torch.from_numpy(y_tr).to(args.device)
    x_va_t = torch.from_numpy(x_va).to(args.device)
    y_va_t = torch.from_numpy(y_va).to(args.device)

    if kind == "bce":
        valid = y_tr != -100
        pos = ((y_tr == 1) & valid).sum(axis=0)
        neg = ((y_tr == 0) & valid).sum(axis=0)
        pw = np.clip(neg / np.maximum(pos, 1), 1.0, 10.0)
        loss_fn = lambda logits, labels: masked_bce_loss(
            logits, labels, torch.tensor(pw, dtype=torch.float32, device=args.device))
    else:
        flat = y_tr.reshape(-1)
        counts = np.bincount(flat[flat != -100], minlength=3).astype(np.float64)
        weights = np.clip(counts.sum() / np.maximum(counts, 1) / 3.0, 0.2, 5.0)
        loss_fn = lambda logits, labels: masked_ce_loss(
            logits, labels, torch.tensor(weights, dtype=torch.float32, device=args.device))

    best_va, best_state, bad = float("inf"), None, 0
    n = len(x_tr)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(n)
        for start in range(0, n, args.probe_batch_size):
            idx = torch.from_numpy(order[start:start + args.probe_batch_size]).to(args.device)
            opt.zero_grad()
            loss = loss_fn(model(x_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(x_va_t), y_va_t).item())
        if va_loss < best_va - 1e-5:
            best_va, best_state, bad = va_loss, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)

    metrics = {"best_val_loss": best_va, "epochs_run": epoch + 1}
    if kind == "bce":
        prob = predict_state(model, x_te)
        aucs, accs = [], []
        per_finding = {}
        for j, name_j in enumerate(CHANGE_TARGET_NAMES):
            valid = y_te[:, j] != -100
            if valid.sum() == 0:
                continue
            auc = auc_safe(y_te[valid, j], prob[valid, j])
            acc = float(((prob[valid, j] > 0.5) == (y_te[valid, j] == 1)).mean())
            per_finding[name_j] = {"auc": auc, "acc": acc, "n": int(valid.sum()),
                                   "pos_rate": float((y_te[valid, j] == 1).mean())}
            if auc is not None:
                aucs.append(auc)
            accs.append(acc)
        metrics["per_finding"] = per_finding
        metrics["macro_auc"] = float(np.mean(aucs)) if aucs else None
        metrics["macro_acc"] = float(np.mean(accs)) if accs else None
    else:
        prob = predict_transition(model, x_te)
        valid = y_te != -100
        pred = prob.argmax(axis=-1)
        acc = float((pred[valid] == y_te[valid]).mean()) if valid.any() else None
        from sklearn.metrics import f1_score
        f1 = f1_score(y_te[valid], pred[valid], average=None, labels=[0, 1, 2], zero_division=0)
        support = [(y_te[valid] == c).sum() for c in range(3)]
        metrics["acc"] = acc
        metrics["per_class_f1"] = {CHANGE_NAMES[c]: float(f1[c]) for c in range(3)}
        metrics["per_class_support"] = {CHANGE_NAMES[c]: int(support[c]) for c in range(3)}
        metrics["macro_f1"] = float(np.mean([f1[c] for c in range(3) if support[c] > 0]))

    return model, metrics


CHANGE_NAMES = {0: "new", 1: "resolved", 2: "stable"}


def train(args):
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cache_tr = load_cache(args.cache_dir, "train")
    cache_te = load_cache(args.cache_dir, "test")
    labels = json.load(open(args.label_path))
    cur_tr, pri_tr, chg_tr = build_labels(labels["train"], cache_tr["ids"])
    cur_te, pri_te, chg_te = build_labels(labels["test"], cache_te["ids"])

    # keep only samples with at least one valid state label (has prior)
    keep_tr = (cur_tr != -100).any(axis=1) & (pri_tr != -100).any(axis=1)
    keep_te = (cur_te != -100).any(axis=1) & (pri_te != -100).any(axis=1)
    for k in cache_tr:
        if k == "ids":
            cache_tr[k] = [x for x, keep in zip(cache_tr[k], keep_tr) if keep]
        else:
            cache_tr[k] = cache_tr[k][keep_tr]
    for k in cache_te:
        if k == "ids":
            cache_te[k] = [x for x, keep in zip(cache_te[k], keep_te) if keep]
        else:
            cache_te[k] = cache_te[k][keep_te]
    cur_tr, pri_tr, chg_tr = cur_tr[keep_tr], pri_tr[keep_tr], chg_tr[keep_tr]
    cur_te, pri_te, chg_te = cur_te[keep_te], pri_te[keep_te], chg_te[keep_te]
    print(f"probe samples: train={len(cur_tr)} test={len(cur_te)}")

    n = len(cur_tr)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_va = max(1, int(n * args.val_ratio))
    va_idx, tr_idx = perm[:n_va], perm[n_va:]

    f_cur_tr, f_cur_va, f_cur_te = standardize(cache_tr["f_cur"][tr_idx], [cache_tr["f_cur"][va_idx], cache_te["f_cur"]])
    f_pri_tr, f_pri_va, f_pri_te = standardize(cache_tr["f_pri"][tr_idx], [cache_tr["f_pri"][va_idx], cache_te["f_pri"]])

    results = {}
    # current state probe
    model_cur, m_cur = train_one_probe(
        "current", f_cur_tr, cur_tr[tr_idx], f_cur_va, cur_tr[va_idx], f_cur_te, cur_te, "bce", args)
    results["current_state"] = m_cur
    # prior state probe
    model_pri, m_pri = train_one_probe(
        "prior", f_pri_tr, pri_tr[tr_idx], f_pri_va, pri_tr[va_idx], f_pri_te, pri_te, "bce", args)
    results["prior_state"] = m_pri
    # transition probe
    def trans_features(fc, fp):
        d = fc - fp
        return np.concatenate([fc, fp, d, np.abs(d)], axis=1)
    x_tr = trans_features(f_cur_tr, f_pri_tr)
    x_va = trans_features(f_cur_va, f_pri_va)
    x_te = trans_features(f_cur_te, f_pri_te)
    model_chg, m_chg = train_one_probe(
        "transition", x_tr, chg_tr[tr_idx], x_va, chg_tr[va_idx], x_te, chg_te, "ce", args)
    results["transition"] = m_chg

    torch.save({
        "current": model_cur.state_dict(),
        "prior": model_pri.state_dict(),
        "transition": model_chg.state_dict(),
        "scaler": {
            "cur_mean": cache_tr["f_cur"][tr_idx].mean(axis=0),
            "cur_std": cache_tr["f_cur"][tr_idx].std(axis=0) + 1e-6,
            "pri_mean": cache_tr["f_pri"][tr_idx].mean(axis=0),
            "pri_std": cache_tr["f_pri"][tr_idx].std(axis=0) + 1e-6,
        },
        "hidden": args.hidden,
        "num_findings": NUM_FINDINGS,
    }, os.path.join(args.out_dir, "probes.pt"))
    with open(os.path.join(args.out_dir, "probe_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_finding"} for k, v in results.items()},
                     ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def load_probes(path, device, hidden):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    models = {}
    for name in ["current", "prior"]:
        m = MLPProbe(2 * 768, NUM_FINDINGS, hidden).to(device)
        m.load_state_dict(ckpt[name])
        models[name] = m.eval()
    m = MLPProbe(4 * 2 * 768, NUM_FINDINGS * 3, hidden).to(device)
    m.load_state_dict(ckpt["transition"])
    models["transition"] = m.eval()
    return models, ckpt["scaler"]


def report_states(labeler, texts):
    return labeler.label(texts)


def score_candidate(states14, p_present, mode="precision", lam=0.5, weights=None):
    """states14: chexbert ids (0 blank,1 pos,2 neg,3 uncertain).

    precision: weighted mean log-likelihood of the states the report claims.
    composite: precision + lam * weighted state coverage (recall-like).
    """
    s = np.asarray(states14[:NUM_FINDINGS])
    valid = np.isin(s, [1, 2])
    if not valid.any():
        return -1e9
    p = np.clip(p_present, 1e-4, 1 - 1e-4)
    ll = np.where(s == 1, np.log(p), np.log(1 - p))
    w = np.ones(NUM_FINDINGS, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    wv = w[valid]
    precision = float((ll[valid] * wv).sum() / max(wv.sum(), 1e-6))
    if mode.endswith("precision") or mode == "precision":
        return precision
    # coverage: compare stated state (present/absent) with confident probe state
    binary = np.where(s == 1, 1, np.where(s == 2, 0, -1))
    confident = (p > 0.5).astype(int)
    agree = ((binary == confident) & (binary >= 0)).astype(np.float64)
    coverage = float((agree * w).sum() / max(w.sum(), 1e-6))
    return precision + lam * coverage


def auc_binary(scores, labels):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def validate(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    ckpt = torch.load(os.path.join(args.out_dir, "probes.pt"), map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", args.hidden))
    models, scaler = load_probes(os.path.join(args.out_dir, "probes.pt"), device, hidden)
    cache = load_cache(args.cache_dir, "test")
    labels = json.load(open(args.label_path))["test"]
    idx_by_id = {sid: i for i, sid in enumerate(cache["ids"])}

    # CheXbert states for reference and generated reports
    labeler = CheXbertBatchLabeler(args.ckpt_zoo_dir, device=device, batch_size=64)
    rows = [json.loads(line) for line in open(args.candidates_jsonl, encoding="utf-8")]
    rows = [r for r in rows if r["id"] in idx_by_id and labels.get(r["id"], {}).get("has_prior")]
    print(f"validating on {len(rows)} samples with prior")

    flat_texts = []
    for r in rows:
        flat_texts.extend(r["candidates"])
        flat_texts.append(r["baseline_report"])
    flat_labels = labeler.label(flat_texts)
    n_c = len(rows[0]["candidates"])
    ref_states = {}
    for r in rows:
        ref_states[r["id"]] = labels[r["id"]]["current_state"]

    # probe probabilities for current images
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    p_cur = predict_state(models["current"], f_cur.astype(np.float32))
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    d = f_cur - f_pri
    x_trans = np.concatenate([f_cur, f_pri, d, np.abs(d)], axis=1).astype(np.float32)
    p_trans = predict_transition(models["transition"], x_trans)
    p_change = p_trans[:, :, 0] + p_trans[:, :, 1]  # new + resolved

    ref_idx = {r["id"]: idx_by_id[r["id"]] for r in rows}
    results = {
        "samples": len(rows),
        "num_candidates": n_c,
        "probe": {
            "precision_vs_change_acc": None,
            "composite_vs_change_acc": None,
            "consensus_vs_change_acc": None,
        },
        "selection": {},
        "reference_vs_generated_auc": {},
        "image_grounding_auc": None,
    }

    prec_scores, comp_scores, cons_scores, true_scores = [], [], [], []
    pc_scores, cc_scores = [], []
    within_rho = {}
    sel = {"candidate0": [], "consensus": [], "probe_precision": [], "probe_composite": [],
           "probe_change_precision": [], "probe_change_composite": [], "oracle": []}
    sel_nr = {k: [] for k in sel}
    ref_vs_gen_pairs = []
    ground_pairs = []
    pairs_data = []
    micro = {}

    # shuffled-image control: pair each report with another sample's image
    p_cur_shuffled = np.roll(p_cur, 1, axis=0)

    offset = 0
    for li, r in enumerate(rows):
        i = ref_idx[r["id"]]
        cand_states = [flat_labels[offset + k] for k in range(n_c)]
        base_state = flat_labels[offset + n_c]
        offset += n_c + 1
        ref_cur = ref_states[r["id"]]
        ref_chg = labels[r["id"]]["change"]
        ref_valid = [j for j in range(NUM_FINDINGS) if ref_cur[j] is not None and ref_chg[j] != IGNORE]

        def cand_binary(s):
            # chexbert: 1 = present, 2 = absent; label space: 1 = present, 0 = absent
            if s == 1:
                return 1
            if s == 2:
                return 0
            return None

        def change_counts(states):
            """(correct_all, n_all, correct_new_resolved, n_new_resolved) micro counts."""
            c_all = n_all = c_nr = n_nr = 0
            for j in ref_valid:
                b = cand_binary(states[j])
                n_all += 1
                if b is not None and b == int(ref_cur[j]):
                    c_all += 1
                if ref_chg[j] in (0, 1):
                    n_nr += 1
                    if b is not None and b == int(ref_cur[j]):
                        c_nr += 1
            return c_all, n_all, c_nr, n_nr

        def true_change_acc(states):
            c_all, n_all, _, _ = change_counts(states)
            return (c_all / n_all) if n_all else None

        def new_resolved_recall(states):
            _, _, c_nr, n_nr = change_counts(states)
            return (c_nr / n_nr) if n_nr else None

        p = p_cur[i]
        w = 1.0 + 2.0 * p_change[i]
        pr = [score_candidate(s, p, "precision") for s in cand_states]
        co = [score_candidate(s, p, "composite", 0.5) for s in cand_states]
        pc = [score_candidate(s, p, "change_precision", weights=w) for s in cand_states]
        cc = [score_candidate(s, p, "change_composite", lam=0.5, weights=w) for s in cand_states]
        cs = r["candidate_scores"]
        score_sets = {
            "probe_precision": pr,
            "probe_composite": co,
            "probe_change_precision": pc,
            "probe_change_composite": cc,
            "consensus": cs,
        }
        tacc = [true_change_acc(s) for s in cand_states]
        tacc = [x if x is not None else 0.0 for x in tacc]
        tnr = [new_resolved_recall(s) for s in cand_states]
        tnr = [x if x is not None else 0.0 for x in tnr]
        prec_scores.extend(pr)
        comp_scores.extend(co)
        pc_scores.extend(pc)
        cc_scores.extend(cc)
        cons_scores.extend(cs)
        true_scores.extend(tacc)

        picks = {"candidate0": 0, "oracle": int(np.argmax(tacc))}
        for name, arr in score_sets.items():
            picks[name] = int(np.argmax(arr))
        for k, kk in picks.items():
            sel[k].append(tacc[kk])
            sel_nr[k].append(tnr[kk])
            c_all, n_all, c_nr, n_nr = change_counts(cand_states[kk])
            micro.setdefault(k, [0, 0, 0, 0])
            micro[k][0] += c_all
            micro[k][1] += n_all
            micro[k][2] += c_nr
            micro[k][3] += n_nr
        if len(set(tacc)) > 1:
            pairs_data.append((score_sets, tacc))
            from scipy.stats import spearmanr
            for name, arr in score_sets.items():
                if len(set(arr)) > 1:
                    rho = spearmanr(arr, tacc).statistic
                    if not np.isnan(rho):
                        within_rho.setdefault(name, []).append(float(rho))

        # reference vs generated (baseline) under probe
        rp = score_candidate(ref_cur_of(ref_cur), p, "precision")
        gp = score_candidate(base_state, p, "precision")
        ref_vs_gen_pairs.append((rp, gp))
        # image grounding: reference report scored with own vs shuffled features
        ground_pairs.append((rp, score_candidate(ref_cur_of(ref_cur), p_cur_shuffled[i], "precision")))

    def corr(a, b):
        from scipy.stats import spearmanr
        a, b = np.asarray(a), np.asarray(b)
        if len(a) < 3:
            return None
        return float(spearmanr(a, b).statistic)

    results["probe"]["precision_vs_change_acc"] = corr(prec_scores, true_scores)
    results["probe"]["composite_vs_change_acc"] = corr(comp_scores, true_scores)
    results["probe"]["change_precision_vs_change_acc"] = corr(pc_scores, true_scores)
    results["probe"]["change_composite_vs_change_acc"] = corr(cc_scores, true_scores)
    results["probe"]["consensus_vs_change_acc"] = corr(cons_scores, true_scores)
    results["within_sample_spearman"] = {
        k: {"mean": float(np.mean(v)), "median": float(np.median(v)), "n": len(v)}
        for k, v in within_rho.items() if v}

    for k in sel:
        results["selection"][k] = float(np.mean(sel[k])) if sel[k] else None
        results.setdefault("selection_new_resolved_recall", {})[k] = (
            float(np.mean(sel_nr[k])) if sel_nr[k] else None)
        if k in micro and micro[k][1] > 0:
            c_all, n_all, c_nr, n_nr = micro[k]
            results.setdefault("selection_micro", {})[k] = {
                "change_acc": c_all / n_all,
                "new_resolved_recall": (c_nr / n_nr) if n_nr else None,
                "n_findings": n_all,
                "n_new_resolved": n_nr,
            }

    # pairwise accuracy: prefer candidate with higher true change accuracy
    for name in ["probe_precision", "probe_composite", "probe_change_precision",
                 "probe_change_composite", "consensus"]:
        y_ok, y_true = [], []
        for score_sets, tacc in pairs_data:
            score = score_sets[name]
            for a in range(len(tacc)):
                for b in range(a + 1, len(tacc)):
                    if tacc[a] == tacc[b]:
                        continue
                    y_true.append(int(tacc[a] > tacc[b]))
                    y_ok.append(int(score[a] > score[b]))
        if y_true:
            results.setdefault("pairwise", {})[name] = {
                "n_pairs": len(y_true),
                "accuracy": float(np.mean([o == t for o, t in zip(y_ok, y_true)])),
            }

    # reference vs generated (higher probe score should be reference); drop invalid -1e9 scores
    valid_rg = [(a, b) for a, b in ref_vs_gen_pairs if a > -1e8 and b > -1e8]
    ref_scores = [a for a, b in valid_rg]
    gen_scores = [b for a, b in valid_rg]
    diffs = np.array(ref_scores) - np.array(gen_scores)
    results["reference_vs_generated_auc"] = {
        "n_valid": len(valid_rg),
        "mean_ref": float(np.mean(ref_scores)) if ref_scores else None,
        "mean_gen": float(np.mean(gen_scores)) if gen_scores else None,
        "frac_ref_higher": float((diffs > 0).mean()) if len(diffs) else None,
    }
    valid_g = [(a, b) for a, b in ground_pairs if a > -1e8 and b > -1e8]
    g_own = [a for a, b in valid_g]
    g_shuf = [b for a, b in valid_g]
    g_diffs = np.array(g_own) - np.array(g_shuf)
    results["image_grounding_auc"] = {
        "n_valid": len(valid_g),
        "mean_own": float(np.mean(g_own)) if g_own else None,
        "mean_shuffled": float(np.mean(g_shuf)) if g_shuf else None,
        "frac_own_higher": float((g_diffs > 0).mean()) if len(g_diffs) else None,
    }

    with open(os.path.join(args.out_dir, "verifier_validation.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


def ref_cur_of(ref_cur):
    """reference current states (label space 0/1/None) -> chexbert id space."""
    out = []
    for x in ref_cur:
        if x is None:
            out.append(0)
        elif int(x) == 1:
            out.append(1)
        else:
            out.append(2)
    return out


if __name__ == "__main__":
    args = parse_args()
    if args.command == "extract":
        extract(args)
    elif args.command == "train":
        train(args)
    else:
        validate(args)
