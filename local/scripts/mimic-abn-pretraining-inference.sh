#!/usr/bin/env bash
# Local PriorRG pretraining evaluation on the MIMIC-ABN subset.
# Uses the same images and MIMIC-CXR-trained checkpoint; only the annotation changes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"
source "$SCRIPT_DIR/_common.sh"

BATCH_SIZE="${BATCH_SIZE:-32}"

setup_run_log mimic_abn pretraining inference

python "$ROOT/local/main_github.py" \
  --data_name "mimic_abn" \
  --version "best" \
  --task "pretraining" \
  --phase "inference" \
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
  --ckpt_zoo_dir "$CKPT_DIR" \
  --test_ckpt_path "$CKPT_DIR/priorrg/mimic-cxr/pretraining/checkpoint/best_model.ckpt" \
  --temporal_fusion_num_blocks 3 \
  --perceiver_num_blocks 3 \
  --num_latents 128 \
  --patience 10 \
  --pt_lr 5.0e-5 \
  --epochs 10 \
  --batch_size "$BATCH_SIZE"
