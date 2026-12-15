#!/usr/bin/env python
"""View-matched reranking for a merged anchor+aux candidate pool.

Each candidate is scored against the evidence of the view that generated it:
anchor candidates use anchor-view probe scores, aux candidates use aux-view
probe scores.  This is the core of the MVCF/VMCV pilot.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import change_probe_verifier as cpv  # noqa: E402
from change_utils import CheXbertBatchLabeler, IGNORE  # noqa: E402

N_FIND = cpv.NUM_FINDINGS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates_jsonl", required=True)
    p.add_argument("--ann_path", default="data/mimic_cxr/priorrg_mimic_cxr_annotation.json")
    p.add_argument("--label_path", default="experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json")
    p.add_argument("--cache_dir", default="experiments/mimic_cxr/probes_240k/cache")
    p.add_argument("--cache_split", default="val")
    p.add_argument("--labels_key", default="val")
    p.add_argument("--probe_dir", default="experiments/mimic_cxr/probes_240k/probe_verify")
    p.add_argument("--aux_npz", required=True)
    p.add_argument("--lam", type=float, default=1.5)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--ckpt_zoo_dir", default="checkpoints")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip_metrics", action="store_true")
    return p.parse_args()


def change_counts(states, ref_cur, ref_chg, valid):
    def cb(s):
        return 1 if s == 1 else (0 if s == 2 else None)
    correct = total = nr_correct = nr_total = 0
    for j in valid:
        b = cb(states[j])
        total += 1
        ok = int(b is not None and b == int(ref_cur[j]))
        correct += ok
        if ref_chg[j] in (0, 1):
            nr_total += 1
            nr_correct += ok
    return correct, total, nr_correct, nr_total


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    ckpt = torch.load(os.path.join(args.probe_dir, "probes.pt"), map_location="cpu", weights_only=False)
    models, scaler = cpv.load_probes(os.path.join(args.probe_dir, "probes.pt"), device,
                                     int(ckpt.get("hidden", 512)))
    cache = cpv.load_cache(args.cache_dir, args.cache_split)
    ids = [str(x) for x in cache["ids"]]
    idx = {sid: i for i, sid in enumerate(ids)}
    labels = json.load(open(args.label_path))[args.labels_key]

    f_cur = (cache["f_cur"] - scaler["cur_mean"]) / scaler["cur_std"]
    p_cur = cpv.predict_state(models["current"], f_cur.astype(np.float32))
    f_pri = (cache["f_pri"] - scaler["pri_mean"]) / scaler["pri_std"]
    p_pri = cpv.predict_state(models["prior"], f_pri.astype(np.float32))

    aux = np.load(args.aux_npz, allow_pickle=True)
    aux_map = {str(s): k for k, s in enumerate(aux["ids"])}
    f_aux_all = (aux["f_aux"] - scaler["cur_mean"]) / scaler["cur_std"]
    p_aux_all = cpv.predict_state(models["current"], f_aux_all.astype(np.float32))
    p_aux = np.full_like(p_cur, np.nan)
    for i, sid in enumerate(ids):
        if sid in aux_map:
            p_aux[i] = p_aux_all[aux_map[sid]]

    rows = [json.loads(line) for line in open(args.candidates_jsonl, encoding="utf-8")]
    n_c = len(rows[0]["candidates"])
    labeler = CheXbertBatchLabeler(args.ckpt_zoo_dir, device=device, batch_size=64)
    flat = [t for r in rows for t in r["candidates"]]
    flat_states = labeler.label(flat)

    out_rows = []
    change_stats = {"viewmatched": [0, 0, 0, 0], "oracle": [0, 0, 0, 0], "candidate0": [0, 0, 0, 0]}
    for ri, r in enumerate(rows):
        sid = r["id"]
        states = flat_states[ri * n_c:(ri + 1) * n_c]
        views = r.get("candidate_views") or ["anchor"] * n_c
        i = idx.get(sid)
        if i is None:
            continue
        lab = labels.get(sid) or {}
        ref_cur, ref_chg = lab.get("current_state"), lab.get("change")
        ref_valid = []
        if ref_cur and ref_chg:
            ref_valid = [j for j in range(N_FIND)
                         if ref_cur[j] is not None and ref_chg[j] != IGNORE]

        scores = []
        for k in range(n_c):
            if views[k] == "aux" and not np.isnan(p_aux[i, 0]):
                pc = p_aux[i]
            else:
                pc = p_cur[i]
            p_new = pc * (1 - p_pri[i])
            p_res = (1 - pc) * p_pri[i]
            p_change = p_new + p_res
            w = 1.0 + args.alpha * p_change
            scores.append(cpv.score_candidate(states[k], pc, "change_composite", args.lam, weights=w))
        k_best = int(np.argmax(scores))

        # oracle by reference change accuracy
        counts = [change_counts(s, ref_cur, ref_chg, ref_valid) for s in states] if ref_cur and ref_chg else []
        if counts:
            accs = [c[0] / c[1] if c[1] else 0.0 for c in counts]
            k_oracle = int(np.argmax(accs))
            for key, k in [("oracle", k_oracle), ("candidate0", 0), ("viewmatched", k_best)]:
                c, n, cn, nn = counts[k]
                change_stats[key][0] += c
                change_stats[key][1] += n
                change_stats[key][2] += cn
                change_stats[key][3] += nn
        out_rows.append({
            "id": sid,
            "reference_report": r["reference_report"],
            "viewmatched_report": r["candidates"][k_best],
            "oracle_report": r["candidates"][k_oracle] if counts else r["candidates"][0],
            "candidate0_report": r["candidates"][0],
            "best_index": k_best,
            "best_view": views[k_best],
        })

    for key, name in [("viewmatched", "viewmatched_reports.csv"),
                      ("oracle", "oracle_change_reports.csv"),
                      ("candidate0", "candidate0_reports.csv")]:
        field = key + "_report"
        import pandas as pd
        pd.DataFrame({
            "dicom_id": [r["id"] for r in out_rows],
            "reference_report": [r["reference_report"] for r in out_rows],
            "generated_report": [r[field] for r in out_rows],
        }).to_csv(os.path.join(args.out_dir, name), index=False)

    stats = {}
    for k, v in change_stats.items():
        c, n, cn, nn = v
        stats[k] = {"change_acc": c / n if n else None,
                    "new_resolved_recall": cn / nn if nn else None,
                    "n_findings": n, "n_new_resolved": nn}
    json.dump(stats, open(os.path.join(args.out_dir, "change_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))
    print("best view counts:", {v: sum(1 for r in out_rows if r["best_view"] == v)
                                for v in set(r["best_view"] for r in out_rows)})


if __name__ == "__main__":
    main()
