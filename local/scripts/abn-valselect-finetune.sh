#!/usr/bin/env bash
# ABN report-generation fine-tuning with the *normal* protocol:
#   - initialize from the official MIMIC-CXR Stage 2 checkpoint
#   - select the checkpoint on MIMIC-ABN val (not test)
#   - test is evaluated only after val selection
#
# Default: 5 epochs (about 8-10h on one RTX 3090).  Extend by resuming if the
# val RCB curve is still improving.
set -euo pipefail

ROOT="/home/sjx/work/project/PriorRG"
cd "$ROOT"

export PRETRAIN_CKPT="${PRETRAIN_CKPT:-$ROOT/checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt}"
export RUN_DIR="${RUN_DIR:-$ROOT/experiments/mimic_abn/report-generation-gpt2/finetune_20261214_valselect}"
export VAL_SPLIT="${VAL_SPLIT:-val}"
export EPOCHS="${EPOCHS:-5}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export GRAD_ACCUM="${GRAD_ACCUM:-2}"
export PT_LR="${PT_LR:-5e-6}"
export FT_LR="${FT_LR:-5e-6}"

exec bash "$ROOT/local/scripts/mimic-abn-report-generation-finetune.sh"
