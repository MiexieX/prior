#!/usr/bin/env bash
# Resume loop for the MIMIC-ABN Stage-2 fine-tune.
#
# Runs the training script; if it is killed externally (rc != 0), resume from the
# latest last.ckpt after a short delay.  A normal EarlyStopping / max_epochs exit
# returns 0 and stops the loop.  Intended to be started via:
#   systemd-run --user --unit=abn-train --property=Restart=on-failure ...
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$ROOT/experiments/mimic_abn/report-generation-gpt2/finetune_20261203_223213"
PRETRAIN_CKPT="$ROOT/checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt"

export CUDA_VISIBLE_DEVICES=2
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

while true; do
  CKPT="$RUN_DIR/checkpoint/last.ckpt"
  if [ -f "$CKPT" ]; then RESUME="$CKPT"; else RESUME=""; fi
  echo "[$(date '+%F %T')] start resume=${RESUME:-none}"
  RUN_DIR="$RUN_DIR" RESUME_CKPT="$RESUME" PRETRAIN_CKPT="$PRETRAIN_CKPT" \
    EPOCHS=30 PT_LR=5e-6 FT_LR=5e-6 VAL_SPLIT=test \
    bash "$ROOT/local/scripts/mimic-abn-report-generation-finetune.sh"
  rc=$?
  echo "[$(date '+%F %T')] exit rc=$rc"
  if [ "$rc" -eq 0 ]; then
    break
  fi
  sleep 60
done
