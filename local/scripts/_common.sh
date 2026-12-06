#!/usr/bin/env bash
# Shared environment/paths for local PriorRG runs.
# The calling script must set ROOT to the repository root before sourcing.

# Make the launchers work under nohup/non-interactive shells too.
if [ "${CONDA_DEFAULT_ENV:-}" != "priorrg" ]; then
  if [ -f /home/sjx/miniconda3/etc/profile.d/conda.sh ]; then
    source /home/sjx/miniconda3/etc/profile.d/conda.sh
    conda activate priorrg
  else
    echo "WARN: conda not found; please 'conda activate priorrg' manually" >&2
  fi
fi

# Default to physical GPU 2 (CUDA_VISIBLE_DEVICES remaps it to cuda:0 inside the job).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Reduce allocator fragmentation, important for 518x518 images on 24G cards.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DATA_DIR="${DATA_DIR:-/srv/datasets/mimic_cxr}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints}"
EXP_DIR="${EXP_DIR:-$ROOT/experiments}"
NUM_GPUS="${NUM_GPUS:-1}"
NUM_WORKERS="${NUM_WORKERS:-6}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"

# Default second-stage initialization. Override with your own pretraining output, e.g.
# PRETRAIN_CKPT=$PWD/experiments/mimic_cxr/pretraining/finetune_.../checkpoint/best_model.ckpt
PRETRAIN_CKPT="${PRETRAIN_CKPT:-$CKPT_DIR/priorrg/mimic-cxr/pretraining/checkpoint/best_model.ckpt}"

ANN_CXR="$ROOT/data/mimic_cxr/priorrg_mimic_cxr_annotation.json"
ANN_ABN="$ROOT/data/mimic_abn/priorrg_mimic_abn_annotation.json"
VIEW_DICT="$ROOT/data/mimic_cxr/view-positions-dict-mimic.json"

mkdir -p "$EXP_DIR"

# Create a timestamped run directory and mirror stdout/stderr into it.
# Usage: setup_run_log <dataset> <task> <phase>
setup_run_log() {
  local dataset="${1:?dataset}"
  local task="${2:?task}"
  local phase="${3:?phase}"
  RUN_DIR="${RUN_DIR:-$EXP_DIR/$dataset/$task/${phase}_$(date +%Y%m%d_%H%M%S)}"
  mkdir -p "$RUN_DIR"
  # The outer `nohup ... > my_log.log` still works; tee also keeps a copy here.
  exec > >(tee -a "$RUN_DIR/console.log") 2>&1
  echo "[$(date '+%F %T')] run_dir=$RUN_DIR"
}
