#!/usr/bin/env bash
# Local PriorRG report-generation fine-tuning on MIMIC-CXR.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"
source "$SCRIPT_DIR/_common.sh"

BATCH_SIZE="${BATCH_SIZE:-16}"
EPOCHS="${EPOCHS:-50}"
RESUME_CKPT="${RESUME_CKPT:-}"
ANN_PATH="${ANN_PATH:-$ANN_CXR}"
LOAD_CKPT="${LOAD_CKPT:-$PRETRAIN_CKPT}"
VAL_SPLIT="${VAL_SPLIT:-test}"
PT_LR="${PT_LR:-5.0e-6}"
FT_LR="${FT_LR:-5.0e-5}"
PRIOR_REPORT_PATH="${PRIOR_REPORT_PATH:-}"
PRIOR_REPORT_MODE="${PRIOR_REPORT_MODE:-context}"
PRIOR_PREFIX_MAX_LENGTH="${PRIOR_PREFIX_MAX_LENGTH:-150}"
PRIOR_PREFIX_DROPOUT="${PRIOR_PREFIX_DROPOUT:-0.15}"
USE_CHANGE_BRANCH="${USE_CHANGE_BRANCH:-no}"
CHANGE_LABEL_PATH="${CHANGE_LABEL_PATH:-}"
CHANGE_LOSS_WEIGHT="${CHANGE_LOSS_WEIGHT:-0.1}"
CHANGE_POS_WEIGHT="${CHANGE_POS_WEIGHT:-3.0}"
CHANGE_CONTEXT_GATE="${CHANGE_CONTEXT_GATE:-yes}"
CHANGE_NUM_LATENTS="${CHANGE_NUM_LATENTS:-64}"
SAVE_CKPT="${SAVE_CKPT:-yes}"
USE_CCST="${USE_CCST:-no}"
CCST_STATE_LOSS_WEIGHT="${CCST_STATE_LOSS_WEIGHT:-0.1}"
CCST_CHANGE_LOSS_WEIGHT="${CCST_CHANGE_LOSS_WEIGHT:-0.1}"
CCST_CF_INV_WEIGHT="${CCST_CF_INV_WEIGHT:-0.1}"
CCST_CF_CHANGE_WEIGHT="${CCST_CF_CHANGE_WEIGHT:-0.1}"
CCST_CF="${CCST_CF:-yes}"

setup_run_log mimic_cxr report-generation-gpt2 finetune

RESUME_ARGS=()
if [ -n "$RESUME_CKPT" ]; then
  RESUME_ARGS=(--resume "$RESUME_CKPT")
fi

CHANGE_ARGS=(
  --use_change_branch "$USE_CHANGE_BRANCH"
  --change_loss_weight "$CHANGE_LOSS_WEIGHT"
  --change_pos_weight "$CHANGE_POS_WEIGHT"
  --change_context_gate "$CHANGE_CONTEXT_GATE"
  --change_num_latents "$CHANGE_NUM_LATENTS"
  --val_split "$VAL_SPLIT"
  --use_ccst "$USE_CCST"
  --ccst_state_loss_weight "$CCST_STATE_LOSS_WEIGHT"
  --ccst_change_loss_weight "$CCST_CHANGE_LOSS_WEIGHT"
  --ccst_cf_inv_weight "$CCST_CF_INV_WEIGHT"
  --ccst_cf_change_weight "$CCST_CF_CHANGE_WEIGHT"
  --ccst_cf "$CCST_CF"
)
if [ -n "$CHANGE_LABEL_PATH" ]; then
  CHANGE_ARGS+=(--change_label_path "$CHANGE_LABEL_PATH")
fi

PRIOR_ARGS=()
if [ -n "$PRIOR_REPORT_PATH" ]; then
  PRIOR_ARGS=(--prior_report_path "$PRIOR_REPORT_PATH"
              --prior_report_mode "$PRIOR_REPORT_MODE"
              --prior_prefix_max_length "$PRIOR_PREFIX_MAX_LENGTH"
              --prior_prefix_dropout "$PRIOR_PREFIX_DROPOUT")
fi

python "$ROOT/local/main_github.py" \
  --data_name "mimic_cxr" \
  --version "best" \
  --task "report-generation-gpt2" \
  --phase "finetune" \
  --run_dir "$RUN_DIR" \
  --num_gpus "$NUM_GPUS" \
  --accumulate_grad_batches "$GRAD_ACCUM" \
  --ann_path "$ANN_PATH" \
  --view_position_dict "$VIEW_DICT" \
  --images_dir "$DATA_DIR/images" \
  --max_length 100 \
  --encoder_max_length 300 \
  --num_workers "$NUM_WORKERS" \
  --is_save_checkpoint "$SAVE_CKPT" \
  --load "$LOAD_CKPT" \
  "${RESUME_ARGS[@]}" \
  "${CHANGE_ARGS[@]}" \
  "${PRIOR_ARGS[@]}" \
  --ckpt_zoo_dir "$CKPT_DIR" \
  --temporal_fusion_num_blocks 3 \
  --perceiver_num_blocks 3 \
  --num_latents 128 \
  --patience 5 \
  --pt_lr "$PT_LR" \
  --ft_lr "$FT_LR" \
  --monitor_metric "RCB" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE"
