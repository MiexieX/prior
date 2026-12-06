#!/usr/bin/env bash
# Wait for the MIMIC-CXR rebuild to finish, compare original vs repro, then
# rebuild the MIMIC-ABN probes and run ABN DCVR/RAC.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source "$ROOT/local/scripts/_common.sh"

LOG="$ROOT/experiments/mimic_cxr/repro/compare.log"
mkdir -p "$(dirname "$LOG")"

echo "[$(date '+%F %T')] waiting for mimic-cxr-rebuild to finish" >>"$LOG"
while systemctl --user is-active --quiet mimic-cxr-rebuild; do
  sleep 60
done
echo "[$(date '+%F %T')] CXR rebuild inactive; running comparison" >>"$LOG"

python -I "$ROOT/local/tools/compare_repro_cxr.py" \
  --orig_root "$ROOT/experiments/mimic_cxr" \
  --repro_root "$ROOT/experiments/mimic_cxr/repro" \
  --out_dir "$ROOT/experiments/mimic_cxr/repro" >>"$LOG" 2>&1 \
  || echo "[$(date '+%F %T')] comparison failed (repro may be incomplete)" >>"$LOG"

echo "[$(date '+%F %T')] starting ABN rebuild" >>"$LOG"
bash "$ROOT/local/scripts/rebuild_mimic_abn.sh"
