#!/usr/bin/env python
"""Reportable-State Reconciliation (RSR): probe calibration + risk control.

The RAC prototype inserts a finding when P(mention | image) exceeds a global
threshold (0.6 if the prior report mentioned it, otherwise 0.8).  Those
thresholds are hand-tuned.  This tool calibrates per-finding thresholds on the
validation split with a finite-sample false-assertion bound.

Definitions
-----------
For a (sample, finding) pair:
  truth = 1  iff the reference report asserts the finding (CheXbert 1),
             0 otherwise (CheXbert 0/2/blank -- the metric convention).
  candidate insertion exists iff the DCVR-selected report leaves the finding
             blank (CheXbert 0); explicit negatives (2) are not touched.
  p      = mention-probe probability for the current image.

Risk control
-------------
For a threshold tau, the insertion set is {candidates with p >= tau}.  The
false-assertion risk is P(truth=0 | inserted).  We choose the largest set
(smallest tau) whose Clopper-Pearson upper confidence bound at 1-delta is at
most alpha.  The bound assumes exchangeability between calibration and test
(val -> test), which is the standard conformal assumption.

Outputs
-------
  calibration.json          detailed curves / per-finding stats
  thresholds_alpha*.json    flat per-finding thresholds for reconcile_reports
  reportability.md          human-readable tables

Usage:
  python local/tools/rsr_calibrate.py \
    --reports_csv experiments/mimic_cxr/DCVR_val/DCVR_selected_reports.csv \
    --split val \
    --cache_dir experiments/mimic_cxr/probes_240k/cache \
    --probe_path experiments/mimic_cxr/probes_240k/probe_mention/probes.pt \
    --presence_probe_path experiments/mimic_cxr/probes_240k/probe_verify/probes.pt \
    --label_path experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json \
    --out_dir experiments/mimic_cxr/RSR/calibration_val
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import change_probe_verifier as cpv  # noqa: E402
from change_utils import CHANGE_TARGET_NAMES, CheXbertBatchLabeler  # noqa: E402

N_FIND = len(CHANGE_TARGET_NAMES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_csv", required=True,
                   help="DCVR-selected reports (pre-RAC) for the split")
    p.add_argument("--split", default="val")
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--probe_path",
                   default="experiments/mimic_cxr/probes_240k/probe_mention/probes.pt")
    p.add_argument("--presence_probe_path", default=None,
                   help="optional DCVR presence probes, for the reportability-gap analysis")
    p.add_argument("--label_path",
                   default="experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json")
    p.add_argument("--labels_key", default=None, help="default: --split")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5])
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--min_n", type=int, default=30,
                   help="minimum calibration candidates per cell")
    p.add_argument("--threshold_grid", nargs="+", type=float,
                   default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    return p.parse_args()


def rrg_present(chexbert_id):
    return chexbert_id in (1, 3)


def load_scores(probe_path, cache, split, device):
    ckpt = torch.load(probe_path, map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    models, scaler = cpv.load_probes(probe_path, torch.device(device), hidden)
    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))
    return p_cur, p_pri


def cp_upper(k, n, delta):
    """Clopper-Pearson one-sided upper bound on a binomial rate."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - delta, k + 1, n - k))


def _descending_sets(p, y):
    """Yield (tau, n, tp) for every unique p cutoff, ties included."""
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    cum_tp = np.cumsum(ys)
    # number of elements with p >= tau: search in -ps (ascending)
    for tau in np.unique(ps)[::-1]:
        k = int(np.searchsorted(-ps, -float(tau), side="right"))
        yield float(tau), k, int(cum_tp[k - 1]) if k else 0


def choose_threshold(p, y, alpha, delta, min_n):
    """Largest insertion set whose CP upper-bound risk is <= alpha.

    Returns (tau, n_sel, err_rate, upper_bound).  tau=1.0 means "never insert".
    """
    best = (1.0, 0, float("nan"), 1.0)
    for tau, k, tp in _descending_sets(p, y):
        if k < min_n:
            continue
        err = k - tp
        ucb = cp_upper(err, k, delta)
        if ucb <= alpha:
            best = (tau, k, err / k, ucb)
    return best


def choose_f1_threshold(p, y, min_n):
    """Threshold maximizing insertion F1 (descriptive upper operating point)."""
    total_pos = int(y.sum())
    best = (1.0, 0, 0.0, 0, 0.0)
    for tau, k, tp in _descending_sets(p, y):
        fp = k - tp
        fn = total_pos - tp
        f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        if k >= min_n and f1 > best[2]:
            best = (tau, k, f1, tp, fp)
    return best


def curve(p, y, grid):
    rows = []
    total_pos = int(y.sum())
    for t in grid:
        m = p >= t
        n = int(m.sum())
        tp = int((m & (y == 1)).sum())
        fp = int((m & (y == 0)).sum())
        rows.append({
            "threshold": t,
            "n": n,
            "tp": tp,
            "fp": fp,
            "precision": tp / n if n else None,
            "coverage": n / len(y) if len(y) else None,
            "recall": tp / total_pos if total_pos else None,
        })
    return rows


def ece(p, y, bins=15):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y)
    if total == 0:
        return None
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        n = int(m.sum())
        if n == 0:
            continue
        e += n / total * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(e)


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    labels_key = args.labels_key or args.split

    df = pd.read_csv(args.reports_csv)
    if args.limit:
        df = df.head(args.limit)
    labels = json.load(open(args.label_path))[labels_key]
    cache = np.load(os.path.join(args.cache_dir, f"{args.split}.npz"), allow_pickle=True)
    ids = [str(x) for x in cache["ids"]]
    idx = {sid: i for i, sid in enumerate(ids)}

    p_cur, _ = load_scores(args.probe_path, cache, args.split, args.device)
    q_cur = None
    if args.presence_probe_path:
        q_cur, _ = load_scores(args.presence_probe_path, cache, args.split, args.device)

    keep = [sid for sid in df["dicom_id"].astype(str) if sid in idx and sid in labels]
    print(f"reports={len(df)} usable={len(keep)}", flush=True)

    gen = dict(zip(df["dicom_id"].astype(str), df["generated_report"]))
    texts = [str(gen[sid]) for sid in keep]
    labeler = CheXbertBatchLabeler(args.ckpt_dir, device=args.device,
                                   batch_size=args.batch_size)
    rep_states = labeler.label(texts)

    rows = []
    base_rows, ref_rows = [], []
    for sid, states in zip(keep, rep_states):
        i = idx[sid]
        rec = labels[sid]
        base_rows.append([1 if s in (1, 3) else 0 for s in states[:N_FIND]])
        ref_rows.append([1 if rec["current_state"][j] == 1 else 0
                         for j in range(N_FIND)])
        for j in range(N_FIND):
            # RAC only inserts when the generated report leaves the finding blank.
            if states[j] != 0:
                continue
            cur = rec["current_state"][j]
            truth = 1 if cur == 1 else 0
            prior = rec["prior_state"][j]
            prior_mention = 1 if prior == 1 else 0
            row = {
                "id": sid,
                "finding": CHANGE_TARGET_NAMES[j],
                "j": j,
                "p": float(p_cur[i, j]),
                "truth": truth,
                "prior_mention": prior_mention,
                "has_prior": int(bool(rec.get("has_prior"))),
            }
            if q_cur is not None:
                row["q_presence"] = float(q_cur[i, j])
            rows.append(row)

    cand = pd.DataFrame(rows)
    cand.to_csv(os.path.join(args.out_dir, "candidates.csv"), index=False)
    print(f"candidate insertions: {len(cand)}; truth rate={cand['truth'].mean():.3f}",
          flush=True)

    out = {
        "split": args.split,
        "reports": len(keep),
        "candidates": len(cand),
        "delta": args.delta,
        "alphas": args.alphas,
        "min_n": args.min_n,
        "overall": {},
        "by_finding": {},
        "thresholds": {},
    }

    # Overall descriptive calibration.
    for name, sub in [("mention_all", cand), ("mention_prior", cand[cand.prior_mention == 1]),
                      ("mention_image", cand[cand.prior_mention == 0])]:
        if len(sub) == 0:
            continue
        out["overall"][name] = {
            "n": len(sub),
            "truth_rate": float(sub.truth.mean()),
            "auc": float(roc_auc_score(sub.truth, sub.p)) if sub.truth.nunique() > 1 else None,
            "ece": ece(sub.p.values, sub.truth.values),
            "curve": curve(sub.p.values, sub.truth.values, args.threshold_grid),
        }
    if q_cur is not None:
        out["overall"]["presence_all"] = {
            "n": len(cand),
            "truth_rate": float(cand.truth.mean()),
            "curve": curve(cand.q_presence.values, cand.truth.values, args.threshold_grid),
        }

    # Per-finding calibration and thresholds.
    thresh_by_alpha = {a: {"prior": {}, "image": {}, "pooled": {}} for a in args.alphas}
    for j, name in enumerate(CHANGE_TARGET_NAMES):
        sub = cand[cand.j == j]
        if len(sub) == 0:
            continue
        rec = {"n": len(sub), "truth_rate": float(sub.truth.mean()),
               "curve": curve(sub.p.values, sub.truth.values, args.threshold_grid)}
        if sub.truth.nunique() > 1:
            rec["auc"] = float(roc_auc_score(sub.truth, sub.p))
        rec["ece"] = ece(sub.p.values, sub.truth.values)
        if q_cur is not None:
            rec["presence_curve"] = curve(sub.q_presence.values, sub.truth.values,
                                          args.threshold_grid)
        rec["strata"] = {}
        for sname, sval in [("prior", 1), ("image", 0)]:
            s = sub[sub.prior_mention == sval]
            if len(s) == 0:
                continue
            rec["strata"][sname] = {
                "n": len(s),
                "truth_rate": float(s.truth.mean()),
                "curve": curve(s.p.values, s.truth.values, args.threshold_grid),
            }
        out["by_finding"][name] = rec

        for a in args.alphas:
            pooled = choose_threshold(sub.p.values, sub.truth.values, a, args.delta, args.min_n)
            thresh_by_alpha[a]["pooled"][name] = pooled[0]
            for sname, sval in [("prior", 1), ("image", 0)]:
                s = sub[sub.prior_mention == sval]
                if len(s) >= args.min_n:
                    t = choose_threshold(s.p.values, s.truth.values, a, args.delta, args.min_n)
                    thresh_by_alpha[a][sname][name] = t[0]
                else:
                    thresh_by_alpha[a][sname][name] = pooled[0]
            rec.setdefault("risk_control", {})[str(a)] = {
                "pooled": pooled,
                "prior": thresh_by_alpha[a]["prior"].get(name),
                "image": thresh_by_alpha[a]["image"].get(name),
                "f1_oracle": choose_f1_threshold(sub.p.values, sub.truth.values, args.min_n),
            }

    # Global fallback thresholds (all findings pooled, per stratum).
    for a in args.alphas:
        t_prior = choose_threshold(cand[cand.prior_mention == 1].p.values,
                                   cand[cand.prior_mention == 1].truth.values,
                                   a, args.delta, args.min_n)
        t_image = choose_threshold(cand[cand.prior_mention == 0].p.values,
                                   cand[cand.prior_mention == 0].truth.values,
                                   a, args.delta, args.min_n)
        out["thresholds"][str(a)] = {
            "default_prior": t_prior[0],
            "default_image": t_image[0],
            "prior": thresh_by_alpha[a]["prior"],
            "image": thresh_by_alpha[a]["image"],
            "pooled": thresh_by_alpha[a]["pooled"],
            "global_stats": {
                "prior": {"tau": t_prior[0], "n": t_prior[1], "err": t_prior[2],
                          "ucb": t_prior[3]},
                "image": {"tau": t_image[0], "n": t_image[1], "err": t_image[2],
                          "ucb": t_image[3]},
            },
        }
        with open(os.path.join(args.out_dir, f"thresholds_alpha{a}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out["thresholds"][str(a)], f, ensure_ascii=False, indent=2)

    # ----- label-level policy evaluation ---------------------------------------
    sid2row = {sid: k for k, sid in enumerate(keep)}
    base = np.asarray(base_rows, dtype=np.int64)
    ref = np.asarray(ref_rows, dtype=np.int64)
    ci = np.array([sid2row[s] for s in cand["id"]], dtype=np.int64)
    cj = cand["j"].to_numpy(dtype=np.int64)
    cp = cand["p"].to_numpy(dtype=np.float64)
    cy = cand["truth"].to_numpy(dtype=np.int64)
    cprior = cand["prior_mention"].to_numpy(dtype=np.int64)

    def micro(pred):
        tp = int(((pred == 1) & (ref == 1)).sum())
        fp = int(((pred == 1) & (ref == 0)).sum())
        fn = int(((pred == 0) & (ref == 1)).sum())
        p = tp / max(tp + fp, 1e-9)
        r = tp / max(tp + fn, 1e-9)
        return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
                "f1": 2 * p * r / max(p + r, 1e-9)}

    base_m = micro(base)
    total_missed = int((cy == 1).sum())

    def eval_mask(mask, name):
        pred = base.copy()
        pred[ci[mask], cj[mask]] = 1
        m = micro(pred)
        n = int(mask.sum())
        tp_ins = int((mask & (cy == 1)).sum())
        return {"policy": name, "inserted": n,
                "insert_precision": tp_ins / n if n else None,
                "insert_recall": tp_ins / total_missed if total_missed else None,
                "tp_ins": tp_ins, "fp_ins": n - tp_ins,
                "micro_f1": m["f1"], "delta_f1": m["f1"] - base_m["f1"],
                "micro_p": m["precision"], "micro_r": m["recall"]}

    pol = [eval_mask(np.zeros(len(cand), dtype=bool), "baseline")]
    pol.append(eval_mask(np.where(cprior == 1, cp >= 0.6, cp >= 0.8),
                         "rac_current_0.6/0.8"))
    for t in args.threshold_grid:
        pol.append(eval_mask(cp >= t, f"global_{t}"))
    for t in [0.6, 0.7, 0.8, 0.9]:
        pol.append(eval_mask((cprior == 1) & (cp >= t), f"prior_only_{t}"))

    tau_f1 = np.ones(N_FIND)
    for j, name in enumerate(CHANGE_TARGET_NAMES):
        rc = out["by_finding"].get(name, {}).get("risk_control", {})
        # f1_oracle is the same for every alpha; take the first available entry
        for key in rc.values():
            tau_f1[j] = key["f1_oracle"][0]
            break
    pol.append(eval_mask(cp >= tau_f1[cj], "per_finding_f1"))

    for a in args.alphas:
        tau_p = np.ones(N_FIND)
        tau_i = np.ones(N_FIND)
        for j, name in enumerate(CHANGE_TARGET_NAMES):
            tau_p[j] = thresh_by_alpha[a]["prior"].get(name, 1.0)
            tau_i[j] = thresh_by_alpha[a]["image"].get(name, 1.0)
        pol.append(eval_mask(np.where(cprior == 1, cp >= tau_p[cj], cp >= tau_i[cj]),
                             f"risk_strat_alpha{a}"))
        tau_pool = np.array([thresh_by_alpha[a]["pooled"].get(name, 1.0)
                             for name in CHANGE_TARGET_NAMES])
        pol.append(eval_mask(cp >= tau_pool[cj], f"risk_pooled_alpha{a}"))
        gs = out["thresholds"][str(a)]["global_stats"]
        gp, gi = gs["prior"]["tau"], gs["image"]["tau"]
        pol.append(eval_mask(np.where(cprior == 1, cp >= gp, cp >= gi),
                             f"risk_global_alpha{a}"))

    pol.append(eval_mask(cy == 1, "oracle_insert_true"))
    out["policies"] = {"baseline": base_m, "total_missed_true": total_missed,
                       "rows": pol}
    out["policy_eval"] = {
        "base_micro_f1": base_m["f1"],
        "candidates": int(len(cand)),
        "insertable_true": total_missed,
    }

    with open(os.path.join(args.out_dir, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Markdown report.
    lines = [f"# RSR calibration ({args.split})", "",
             f"- reports: {len(keep)}, candidate insertions: {len(cand)}",
             f"- delta={args.delta}, min_n={args.min_n}, alphas={args.alphas}",
             f"- candidate truth rate: {cand.truth.mean():.3f}", "",
             "## Overall reportability curves", "",
             "| subset | n | truth rate | " +
             " | ".join(f"p@{t}" for t in args.threshold_grid) + " |",
             "|---|---:|---:|" + "---:|" * len(args.threshold_grid)]
    for name in ["mention_all", "mention_prior", "mention_image"]:
        if name not in out["overall"]:
            continue
        o = out["overall"][name]
        cells = []
        for c in o["curve"]:
            cells.append(fmt(c["precision"]))
        lines.append(f"| {name} | {o['n']} | {o['truth_rate']:.3f} | " +
                     " | ".join(cells) + " |")
    if "presence_all" in out["overall"]:
        o = out["overall"]["presence_all"]
        lines.append(f"| presence (image probe) | {o['n']} | {o['truth_rate']:.3f} | " +
                     " | ".join(fmt(c["precision"]) for c in o["curve"]) + " |")

    lines += ["", "## Per-finding risk-controlled thresholds", ""]
    for a in args.alphas:
        lines.append(f"### alpha={a} (false-assertion upper bound <= {a}, delta={args.delta})")
        lines.append("")
        lines.append("| finding | n | prior tau | image tau | prior n | image n |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for j, name in enumerate(CHANGE_TARGET_NAMES):
            rec = out["by_finding"].get(name)
            if not rec:
                continue
            s_prior = rec["strata"].get("prior", {})
            s_image = rec["strata"].get("image", {})
            lines.append(f"| {name} | {rec['n']} | "
                         f"{fmt(thresh_by_alpha[a]['prior'].get(name))} | "
                         f"{fmt(thresh_by_alpha[a]['image'].get(name))} | "
                         f"{s_prior.get('n', 0)} | {s_image.get('n', 0)} |")
        lines.append("")
    lines += ["", "## Label-level insertion policies", "",
              "| policy | inserted | insert P | insert R | micro P | micro R | micro F1 | dF1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in sorted(pol, key=lambda x: -(x["micro_f1"] or 0)):
        lines.append(
            f"| {row['policy']} | {row['inserted']} | "
            f"{fmt(row['insert_precision'])} | {fmt(row['insert_recall'])} | "
            f"{row['micro_p']:.4f} | {row['micro_r']:.4f} | "
            f"{row['micro_f1']:.4f} | {row['delta_f1']:+.4f} |")

    with open(os.path.join(args.out_dir, "reportability.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines[:40]))
    print(f"saved -> {args.out_dir}")


if __name__ == "__main__":
    main()
