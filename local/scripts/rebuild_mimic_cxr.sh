#!/usr/bin/env bash
# Rebuild the MIMIC-CXR DCVR + RAC pipeline (probes were lost with /tmp after
# the 2026-12-05 reboot).  Resumable: every step checks its output and is
# skipped if already complete.  Intended to run under systemd:
#
#   systemd-run --user --unit=mimic-cxr-rebuild \
#     --property=Restart=on-failure --property=RestartSec=60 \
#     --working-directory=$PWD /bin/bash local/scripts/rebuild_mimic_cxr.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source "$ROOT/local/scripts/_common.sh"

ANN="$ROOT/data/mimic_cxr/priorrg_mimic_cxr_annotation.json"
SECTIONED="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv"
BASE="$ROOT/experiments/mimic_cxr/probes_240k"
CACHE="$BASE/cache"
LABELS="$BASE/labels/priorrg_change_labels.json"
PROBE_VERIFY="$BASE/probe_verify"
PROBE_MENTION="$BASE/probe_mention"
CANDIDATES="$ROOT/experiments/mimic_cxr/candidates_4beam/candidate_pool.jsonl"
REPRO="$ROOT/experiments/mimic_cxr/repro"
LOG="$REPRO/rebuild.log"

mkdir -p "$CACHE" "$(dirname "$LABELS")" "$PROBE_VERIFY" "$PROBE_MENTION" \
         "$REPRO/DCVR" "$REPRO/RAC"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
py() { python -I "$@"; }

log "=== rebuild start ==="

# ---------------------------------------------------------------- labels ----
LABEL_PID=""
if [ ! -f "$LABELS" ]; then
  log "building change labels (background)"
  py "$ROOT/local/tools/build_change_labels.py" \
    --ann_path "$ANN" --output "$LABELS" \
    --sectioned_csv "$SECTIONED" --splits train val test \
    >>"$LOG" 2>&1 &
  LABEL_PID=$!
else
  log "labels exist: $LABELS"
fi

# -------------------------------------------------------------- features ----
if [ ! -f "$CACHE/test.npz" ]; then
  log "extracting test features"
  py "$ROOT/local/tools/change_probe_verifier.py" extract \
    --ann_path "$ANN" --images_dir "$DATA_DIR/images" --cache_dir "$CACHE" \
    --splits test --batch_size 32 --num_workers 6 --device cuda >>"$LOG" 2>&1 \
    || { log "test extraction failed"; exit 1; }
else
  log "test features exist"
fi

if [ ! -f "$CACHE/val.npz" ]; then
  log "extracting val features"
  py "$ROOT/local/tools/change_probe_verifier.py" extract \
    --ann_path "$ANN" --images_dir "$DATA_DIR/images" --cache_dir "$CACHE" \
    --splits val --batch_size 32 --num_workers 6 --device cuda >>"$LOG" 2>&1 \
    || { log "val extraction failed"; exit 1; }
else
  log "val features exist"
fi

# 240k train in 5 contiguous 60k shards (last one is short)
for off in 0 60000 120000 180000 240000; do
  if compgen -G "$CACHE/train_off${off}_n*.npz" > /dev/null; then
    log "train shard offset=$off exists"
    continue
  fi
  log "extracting train shard offset=$off"
  py "$ROOT/local/tools/change_probe_verifier.py" extract \
    --ann_path "$ANN" --images_dir "$DATA_DIR/images" --cache_dir "$CACHE" \
    --splits train --offset "$off" --limit 60000 \
    --batch_size 32 --num_workers 6 --device cuda >>"$LOG" 2>&1 \
    || { log "train shard offset=$off failed"; exit 1; }
done

if [ ! -f "$CACHE/train.npz" ]; then
  log "merging train shards"
  py "$ROOT/local/tools/merge_probe_shards.py" \
    --cache_dir "$CACHE" --split train --delete_shards >>"$LOG" 2>&1 \
    || { log "merge failed"; exit 1; }
else
  log "train features exist"
fi

if [ -n "$LABEL_PID" ]; then
  log "waiting for labels pid=$LABEL_PID"
  wait "$LABEL_PID" || { log "labels failed"; exit 1; }
  log "labels done"
fi

# ---------------------------------------------------------------- probes ----
if [ ! -f "$PROBE_VERIFY/probes.pt" ]; then
  log "training original (DCVR) state probes"
  py "$ROOT/local/tools/change_probe_verifier.py" train \
    --cache_dir "$CACHE" --label_path "$LABELS" \
    --out_dir "$PROBE_VERIFY" --device cuda >>"$LOG" 2>&1 \
    || { log "state probe training failed"; exit 1; }
else
  log "state probes exist"
fi

if [ ! -f "$PROBE_MENTION/probes.pt" ]; then
  log "training mention (RAC) probes"
  py "$ROOT/local/tools/train_mention_probes.py" \
    --cache_dir "$CACHE" --label_path "$LABELS" \
    --out_dir "$PROBE_MENTION" --device cuda >>"$LOG" 2>&1 \
    || { log "mention probe training failed"; exit 1; }
else
  log "mention probes exist"
fi

# ------------------------------------------------------------------ DCVR ----
if [ ! -f "$REPRO/DCVR/DCVR_selected_reports.csv" ]; then
  log "running DCVR selection"
  py "$ROOT/local/tools/probe_rerank_select.py" \
    --candidates_jsonl "$CANDIDATES" \
    --label_path "$LABELS" --labels_key test \
    --cache_dir "$CACHE" --cache_split test \
    --probe_dir "$PROBE_VERIFY" \
    --lam 1.5 --alpha 1.0 --skip_metrics --prev_scores "" \
    --out_dir "$REPRO/DCVR" >>"$LOG" 2>&1 \
    || { log "DCVR selection failed"; exit 1; }
  cp "$REPRO/DCVR/probe_change_composite_reports.csv" \
     "$REPRO/DCVR/DCVR_selected_reports.csv"
  cp "$REPRO/DCVR/probe_composite_reports.csv" \
     "$REPRO/DCVR/DCVR_alpha0_selected_reports.csv"
  cp "$REPRO/DCVR/oracle_change_reports.csv" \
     "$REPRO/DCVR/oracle_selected_reports.csv"
  py "$ROOT/local/tools/eval_reports_csv.py" \
    --reports_csv "$REPRO/DCVR/DCVR_selected_reports.csv" \
    --out_dir "$REPRO/DCVR/eval" >>"$LOG" 2>&1 \
    || { log "DCVR eval failed"; exit 1; }
else
  log "DCVR output exists"
fi

# ------------------------------------------------------------------- RAC ----
if [ ! -f "$REPRO/RAC/scores.json" ]; then
  log "running RAC completion"
  py "$ROOT/local/tools/reconcile_reports.py" \
    --reports_csv "$REPRO/DCVR/DCVR_selected_reports.csv" \
    --ann_path "$ANN" --split test \
    --cache_dir "$CACHE" --probe_path "$PROBE_MENTION/probes.pt" \
    --modes insert --out_dir "$REPRO/RAC" \
    --t_insert_prior 0.6 --t_insert_image 0.8 >>"$LOG" 2>&1 \
    || { log "RAC failed"; exit 1; }
  cp "$REPRO/RAC/baseline_reports.csv" "$REPRO/RAC/DCVR_input_reports.csv"
  cp "$REPRO/RAC/insert_reports.csv" "$REPRO/RAC/RAC_selected_reports.csv"
else
  log "RAC output exists"
fi

log "=== rebuild DONE ==="
