#!/usr/bin/env bash
# ABN val-selected test pipeline:
#   1. generate 4-beam anchor candidates + 8 anchor / 4 aux candidates
#   2. DCVR selection + eval
#   3. RAC on DCVR + eval
#   4. MVCF selection (fused max) + eval
#   5. RAC on MVCF + eval
#
# Checkpoint: val-selected epoch 0 from
#   experiments/mimic_abn/report-generation-gpt2/finetune_20261214_valselect/checkpoint/best_model.ckpt
# Config is frozen from CXR val: DCVR lam=1.5/alpha=1.0, RAC 0.6/0.8.
set -euo pipefail

ROOT="/home/sjx/work/project/PriorRG"
cd "$ROOT"

PY="/home/sjx/miniconda3/envs/priorrg/bin/python"
export CUDA_VISIBLE_DEVICES=2
export HF_HUB_OFFLINE=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CKPT="$ROOT/experiments/mimic_abn/report-generation-gpt2/finetune_20261214_valselect/checkpoint/best_model.ckpt"
OUT="$ROOT/experiments/mimic_abn/valselect"
ANN="$ROOT/data/mimic_abn/priorrg_mimic_abn_annotation.json"
AUX_ANN="$ROOT/data/mimic_abn/priorrg_mimic_abn_aux_test.json"
CACHE="$ROOT/experiments/mimic_abn/probes/cache_abn"
LABELS="$ROOT/experiments/mimic_abn/probes/labels/priorrg_abn_change_labels.json"
PROBE_VERIFY="$ROOT/experiments/mimic_abn/probes/probe_verify"
PROBE_MENTION="$ROOT/experiments/mimic_abn/probes/probe_mention/probes.pt"
FUSED="$ROOT/experiments/mimic_abn/aux_cache/pcur_test_max.npz"

mkdir -p "$OUT"

echo "[$(date '+%F %T')] ABN val-selected test pipeline start"
echo "checkpoint=$CKPT"

# ---- 1) candidates -------------------------------------------------------
if [ ! -f "$OUT/candidates_4beam/rerank_details.jsonl" ]; then
  echo "[$(date '+%F %T')] generating 4-beam anchor candidates"
  $PY -I local/tools/rerank_pilot.py \
    --ann_path "$ANN" --split test --ckpt_path "$CKPT" \
    --out_dir "$OUT/candidates_4beam" \
    --num_candidates 4 --num_beams 4 --max_length 100 \
    --baseline_csv "" --skip_metrics
fi

if [ ! -f "$OUT/test_anchor8/rerank_details.jsonl" ]; then
  echo "[$(date '+%F %T')] generating anchor8 candidates"
  $PY -I local/tools/rerank_pilot.py \
    --ann_path "$ANN" --split test --ckpt_path "$CKPT" \
    --out_dir "$OUT/test_anchor8" \
    --num_candidates 8 --num_beams 8 --max_length 100 \
    --baseline_csv "" --skip_metrics
fi

if [ ! -f "$OUT/test_aux/rerank_details.jsonl" ]; then
  echo "[$(date '+%F %T')] generating aux4 candidates"
  $PY -I local/tools/rerank_pilot.py \
    --ann_path "$AUX_ANN" --split aux_test --ckpt_path "$CKPT" \
    --out_dir "$OUT/test_aux" \
    --num_candidates 4 --num_beams 4 --max_length 100 \
    --baseline_csv "" --skip_metrics
fi

# ---- 2) DCVR -------------------------------------------------------------
echo "[$(date '+%F %T')] DCVR selection"
$PY -I local/tools/probe_rerank_select.py \
  --candidates_jsonl "$OUT/candidates_4beam/rerank_details.jsonl" \
  --ann_path "$ANN" --label_path "$LABELS" \
  --cache_dir "$CACHE" --cache_split test --labels_key test \
  --probe_dir "$PROBE_VERIFY" --transition analytic --lam 1.5 --alpha 1.0 \
  --out_dir "$OUT/DCVR" --skip_metrics

$PY -I local/tools/eval_reports_csv.py \
  --reports_csv "$OUT/DCVR/probe_change_composite_reports.csv" \
  --out_dir "$OUT/DCVR/eval"

# ---- 3) RAC on DCVR -------------------------------------------------------
echo "[$(date '+%F %T')] RAC on DCVR"
$PY -I local/tools/reconcile_reports.py \
  --reports_csv "$OUT/DCVR/probe_change_composite_reports.csv" \
  --ann_path "$ANN" --split test \
  --cache_dir "$CACHE" --probe_path "$PROBE_MENTION" \
  --t_insert_prior 0.6 --t_insert_image 0.8 --modes insert \
  --out_dir "$OUT/RAC" --device cuda --batch_size 64

# ---- 4) MVCF -------------------------------------------------------------
echo "[$(date '+%F %T')] merging 12 candidates"
$PY -I local/tools/merge_candidate_pools.py \
  --anchor_jsonl "$OUT/test_anchor8/rerank_details.jsonl" \
  --aux_jsonl "$OUT/test_aux/rerank_details.jsonl" \
  --out_jsonl "$OUT/merged12_test.jsonl"

echo "[$(date '+%F %T')] MVCF selection (fused max)"
$PY -I local/tools/probe_rerank_select.py \
  --candidates_jsonl "$OUT/merged12_test.jsonl" \
  --ann_path "$ANN" --label_path "$LABELS" \
  --cache_dir "$CACHE" --cache_split test --labels_key test \
  --probe_dir "$PROBE_VERIFY" --transition analytic --lam 1.5 --alpha 1.0 \
  --pcur_npz "$FUSED" \
  --out_dir "$OUT/MVCF" --skip_metrics

$PY -I local/tools/eval_reports_csv.py \
  --reports_csv "$OUT/MVCF/probe_change_composite_reports.csv" \
  --out_dir "$OUT/MVCF/eval"

# ---- 5) RAC on MVCF -------------------------------------------------------
echo "[$(date '+%F %T')] RAC on MVCF"
$PY -I local/tools/reconcile_reports.py \
  --reports_csv "$OUT/MVCF/probe_change_composite_reports.csv" \
  --ann_path "$ANN" --split test \
  --cache_dir "$CACHE" --probe_path "$PROBE_MENTION" \
  --t_insert_prior 0.6 --t_insert_image 0.8 --modes insert \
  --out_dir "$OUT/MVCF_RAC" --device cuda --batch_size 64

echo "[$(date '+%F %T')] ABN val-selected test pipeline done"
