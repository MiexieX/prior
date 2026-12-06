#!/usr/bin/env bash
# Rebuild MIMIC-ABN probes and run DCVR + RAC on the ABN test candidates.
# Resumable: every step checks its output and is skipped if complete.
#
#   systemd-run --user --unit=mimic-abn-rebuild \
#     --property=Restart=on-failure --property=RestartSec=60 \
#     --working-directory=$PWD /bin/bash local/scripts/rebuild_mimic_abn.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source "$ROOT/local/scripts/_common.sh"

ANN="$ROOT/data/mimic_abn/priorrg_mimic_abn_annotation.json"
SECTIONED="/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv"
BASE="$ROOT/experiments/mimic_abn/probes"
CACHE="$BASE/cache_abn"
LABELS="$BASE/labels/priorrg_abn_change_labels.json"
PROBE_VERIFY="$BASE/probe_verify"
PROBE_MENTION="$BASE/probe_mention"
CANDIDATES="$ROOT/experiments/mimic_abn/candidates/candidate_pool.jsonl"
DCVR="$ROOT/experiments/mimic_abn/DCVR"
RAC="$ROOT/experiments/mimic_abn/RAC"
LOG="$ROOT/experiments/mimic_abn/logs/rebuild_abn.log"

mkdir -p "$CACHE" "$(dirname "$LABELS")" "$PROBE_VERIFY" "$PROBE_MENTION" \
         "$DCVR" "$RAC" "$(dirname "$LOG")"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
py() { python -I "$@"; }

log "=== ABN rebuild start ==="

# ---------------------------------------------------------------- labels ----
LABEL_PID=""
if [ ! -f "$LABELS" ]; then
  log "building ABN change labels (background)"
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
  log "extracting ABN test features"
  py "$ROOT/local/tools/change_probe_verifier.py" extract \
    --ann_path "$ANN" --images_dir "$DATA_DIR/images" --cache_dir "$CACHE" \
    --splits test --batch_size 32 --num_workers 6 --device cuda >>"$LOG" 2>&1 \
    || { log "ABN test extraction failed"; exit 1; }
else
  log "ABN test features exist"
fi

if [ ! -f "$CACHE/val.npz" ]; then
  log "extracting ABN val features"
  py "$ROOT/local/tools/change_probe_verifier.py" extract \
    --ann_path "$ANN" --images_dir "$DATA_DIR/images" --cache_dir "$CACHE" \
    --splits val --batch_size 32 --num_workers 6 --device cuda >>"$LOG" 2>&1 \
    || { log "ABN val extraction failed"; exit 1; }
fi

for off in 0 30000 60000; do
  if compgen -G "$CACHE/train_off${off}_n*.npz" > /dev/null; then
    log "ABN train shard offset=$off exists"
    continue
  fi
  log "extracting ABN train shard offset=$off"
  py "$ROOT/local/tools/change_probe_verifier.py" extract \
    --ann_path "$ANN" --images_dir "$DATA_DIR/images" --cache_dir "$CACHE" \
    --splits train --offset "$off" --limit 30000 \
    --batch_size 32 --num_workers 6 --device cuda >>"$LOG" 2>&1 \
    || { log "ABN train shard offset=$off failed"; exit 1; }
done

if [ ! -f "$CACHE/train.npz" ]; then
  log "merging ABN train shards"
  py "$ROOT/local/tools/merge_probe_shards.py" \
    --cache_dir "$CACHE" --split train --delete_shards >>"$LOG" 2>&1 \
    || { log "ABN merge failed"; exit 1; }
else
  log "ABN train features exist"
fi

if [ -n "$LABEL_PID" ]; then
  log "waiting for ABN labels pid=$LABEL_PID"
  wait "$LABEL_PID" || { log "ABN labels failed"; exit 1; }
  log "ABN labels done"
fi

# ---------------------------------------------------------------- probes ----
if [ ! -f "$PROBE_VERIFY/probes.pt" ]; then
  log "training ABN original state probes"
  py "$ROOT/local/tools/change_probe_verifier.py" train \
    --cache_dir "$CACHE" --label_path "$LABELS" \
    --out_dir "$PROBE_VERIFY" --device cuda >>"$LOG" 2>&1 \
    || { log "ABN state probe training failed"; exit 1; }
else
  log "ABN state probes exist"
fi

if [ ! -f "$PROBE_MENTION/probes.pt" ]; then
  log "training ABN mention probes"
  py "$ROOT/local/tools/train_mention_probes.py" \
    --cache_dir "$CACHE" --label_path "$LABELS" \
    --out_dir "$PROBE_MENTION" --device cuda >>"$LOG" 2>&1 \
    || { log "ABN mention probe training failed"; exit 1; }
else
  log "ABN mention probes exist"
fi

# ------------------------------------------------------------------ DCVR ----
if [ ! -f "$DCVR/DCVR_selected_reports.csv" ]; then
  log "running ABN DCVR selection"
  py "$ROOT/local/tools/probe_rerank_select.py" \
    --candidates_jsonl "$CANDIDATES" \
    --label_path "$LABELS" --labels_key test \
    --cache_dir "$CACHE" --cache_split test \
    --probe_dir "$PROBE_VERIFY" \
    --lam 1.5 --alpha 1.0 --skip_metrics --prev_scores "" \
    --out_dir "$DCVR" >>"$LOG" 2>&1 \
    || { log "ABN DCVR selection failed"; exit 1; }
  cp "$DCVR/probe_change_composite_reports.csv" "$DCVR/DCVR_selected_reports.csv"
  cp "$DCVR/probe_composite_reports.csv" "$DCVR/DCVR_alpha0_selected_reports.csv"
  cp "$DCVR/oracle_change_reports.csv" "$DCVR/oracle_selected_reports.csv"
  py "$ROOT/local/tools/eval_reports_csv.py" \
    --reports_csv "$DCVR/DCVR_selected_reports.csv" \
    --out_dir "$DCVR/eval" >>"$LOG" 2>&1 \
    || { log "ABN DCVR eval failed"; exit 1; }
else
  log "ABN DCVR output exists"
fi

# ------------------------------------------------------------------- RAC ----
if [ ! -f "$RAC/scores.json" ]; then
  log "running ABN RAC completion"
  py "$ROOT/local/tools/reconcile_reports.py" \
    --reports_csv "$DCVR/DCVR_selected_reports.csv" \
    --ann_path "$ANN" --split test \
    --cache_dir "$CACHE" --probe_path "$PROBE_MENTION/probes.pt" \
    --modes insert --out_dir "$RAC" \
    --t_insert_prior 0.6 --t_insert_image 0.8 >>"$LOG" 2>&1 \
    || { log "ABN RAC failed"; exit 1; }
  cp "$RAC/baseline_reports.csv" "$RAC/DCVR_input_reports.csv"
  cp "$RAC/insert_reports.csv" "$RAC/RAC_selected_reports.csv"
else
  log "ABN RAC output exists"
fi

log "=== ABN rebuild DONE ==="
