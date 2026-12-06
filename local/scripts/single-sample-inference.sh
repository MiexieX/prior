#!/usr/bin/env bash
# Local PriorRG single-study demo (see local/main_single_sample_github.py for inputs).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"
source "$SCRIPT_DIR/_common.sh"

setup_run_log mimic_cxr report-generation-single-sample inference

python "$ROOT/local/main_single_sample_github.py" \
  --task "report-generation-single-sample" \
  --phase "inference" \
  --data_name "mimic_cxr" \
  --run_dir "$RUN_DIR" \
  --num_gpus "$NUM_GPUS" \
  --ann_path "$ANN_CXR" \
  --view_position_dict "$VIEW_DICT" \
  --images_dir "$DATA_DIR/images" \
  --ckpt_zoo_dir "$CKPT_DIR" \
  --test_ckpt_path "$CKPT_DIR/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt" \
  --max_length 100 \
  --encoder_max_length 300 \
  --num_beams 3
