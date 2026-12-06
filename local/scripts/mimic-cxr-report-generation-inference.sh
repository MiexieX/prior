#!/usr/bin/env bash
# Local PriorRG report-generation evaluation on MIMIC-CXR.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"
source "$SCRIPT_DIR/_common.sh"

BATCH_SIZE="${BATCH_SIZE:-16}"
ANN_PATH="${ANN_PATH:-$ANN_CXR}"
TEST_CKPT="${TEST_CKPT:-$CKPT_DIR/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt}"
USE_CHANGE_BRANCH="${USE_CHANGE_BRANCH:-no}"
CHANGE_CONTEXT_GATE="${CHANGE_CONTEXT_GATE:-yes}"
CHANGE_NUM_LATENTS="${CHANGE_NUM_LATENTS:-64}"
USE_CCST="${USE_CCST:-no}"
PRIOR_REPORT_PATH="${PRIOR_REPORT_PATH:-}"
PRIOR_REPORT_MODE="${PRIOR_REPORT_MODE:-context}"
PRIOR_PREFIX_MAX_LENGTH="${PRIOR_PREFIX_MAX_LENGTH:-150}"

setup_run_log mimic_cxr report-generation-gpt2 inference

PRIOR_ARGS=()
if [ -n "$PRIOR_REPORT_PATH" ]; then
  PRIOR_ARGS=(--prior_report_path "$PRIOR_REPORT_PATH"
              --prior_report_mode "$PRIOR_REPORT_MODE"
              --prior_prefix_max_length "$PRIOR_PREFIX_MAX_LENGTH")
fi

python "$ROOT/local/main_github.py" \
  --data_name "mimic_cxr" \
  --version "best" \
  --task "report-generation-gpt2" \
  --phase "inference" \
  --run_dir "$RUN_DIR" \
  --num_gpus "$NUM_GPUS" \
  --accumulate_grad_batches "$GRAD_ACCUM" \
  --ann_path "$ANN_PATH" \
  --view_position_dict "$VIEW_DICT" \
  --images_dir "$DATA_DIR/images" \
  --max_length 100 \
  --encoder_max_length 300 \
  --num_workers "$NUM_WORKERS" \
  --is_save_checkpoint "no" \
  --test_ckpt_path "$TEST_CKPT" \
  "${PRIOR_ARGS[@]}" \
  --use_change_branch "$USE_CHANGE_BRANCH" \
  --change_context_gate "$CHANGE_CONTEXT_GATE" \
  --change_num_latents "$CHANGE_NUM_LATENTS" \
  --use_ccst "$USE_CCST" \
  --ckpt_zoo_dir "$CKPT_DIR" \
  --temporal_fusion_num_blocks 3 \
  --perceiver_num_blocks 3 \
  --num_latents 128 \
  --patience 5 \
  --pt_lr 5.0e-6 \
  --ft_lr 5.0e-5 \
  --monitor_metric "RCB" \
  --epochs 50 \
  --batch_size "$BATCH_SIZE"
