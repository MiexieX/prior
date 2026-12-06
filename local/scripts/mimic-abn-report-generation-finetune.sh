#!/usr/bin/env bash
# Local PriorRG report-generation fine-tuning on MIMIC-ABN.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"
source "$SCRIPT_DIR/_common.sh"

BATCH_SIZE="${BATCH_SIZE:-16}"
EPOCHS="${EPOCHS:-30}"
PT_LR="${PT_LR:-5.0e-6}"
FT_LR="${FT_LR:-5.0e-6}"
VAL_SPLIT="${VAL_SPLIT:-val}"
RESUME_CKPT="${RESUME_CKPT:-}"

EXTRA_ARGS=()
if [ -n "$RESUME_CKPT" ]; then
  EXTRA_ARGS+=(--resume "$RESUME_CKPT")
fi

setup_run_log mimic_abn report-generation-gpt2 finetune

python "$ROOT/local/main_github.py" \
  --data_name "mimic_abn" \
  --version "best" \
  --task "report-generation-gpt2" \
  --phase "finetune" \
  --run_dir "$RUN_DIR" \
  --num_gpus "$NUM_GPUS" \
  --accumulate_grad_batches "$GRAD_ACCUM" \
  --ann_path "$ANN_ABN" \
  --view_position_dict "$VIEW_DICT" \
  --images_dir "$DATA_DIR/images" \
  --max_length 100 \
  --encoder_max_length 300 \
  --num_workers "$NUM_WORKERS" \
  --is_save_checkpoint "yes" \
  --load "$PRETRAIN_CKPT" \
  --ckpt_zoo_dir "$CKPT_DIR" \
  --temporal_fusion_num_blocks 3 \
  --perceiver_num_blocks 3 \
  --num_latents 128 \
  --patience 5 \
  --val_split "$VAL_SPLIT" \
  --pt_lr "$PT_LR" \
  --ft_lr "$FT_LR" \
  --monitor_metric "RCB" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
