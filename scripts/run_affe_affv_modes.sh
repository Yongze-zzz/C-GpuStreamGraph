#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

EXE="${EXE:-build/hybrid_sssp}"
GRAPHFILE="${GRAPHFILE:-/home/hdd/GraphDatasets/uk-2005/10/uk-2005_w.base}"
STREAM_DIR="${STREAM_DIR:-/home/hdd/GraphDatasets/uk-2005/10/threshold_insert_96_near_100k_drift10}"
UPDATE_SIZE="${UPDATE_SIZE:-$STREAM_DIR/threshold_shift.update_size}"
UPDATE_FILE="${UPDATE_FILE:-$STREAM_DIR/threshold_shift.update}"
SOURCE_NODE="${SOURCE_NODE:-23311901}"
OUT_DIR="${OUT_DIR:-build/exp/affe_affv}"
CPU_THREADS="${CPU_THREADS:-32}"
STATE_HASH="${STATE_HASH:-0}"
TUNE_FRACTION="${TUNE_FRACTION:-1.0}"
TUNE_THRESHOLD="${TUNE_THRESHOLD:-1.15}"
RESIDENT_CAPACITY="${RESIDENT_CAPACITY:-1000000}"
CALIBRATION="${CALIBRATION:-1}"
OUTLIER_RATIO="${OUTLIER_RATIO:-3.0}"
OUTLIER_STREAK="${OUTLIER_STREAK:-3}"
MODEL_MAX_CHANGE="${MODEL_MAX_CHANGE:-2.0}"
PROBE_INTERVAL="${PROBE_INTERVAL:-8}"
PROBE_FRACTION="${PROBE_FRACTION:-0.03}"
PARALLEL_MIN_VERTICES="${PARALLEL_MIN_VERTICES:-4096}"
BUFFER_SAMPLE_SHIFT="${BUFFER_SAMPLE_SHIFT:-10}"
MODES="${MODES:-gpu_only degree cost_remote cost_buffered cost_auto}"

mkdir -p "$OUT_DIR"

common=(
  --graphfile="$GRAPHFILE"
  --format=market_big
  --hybrid=0
  --SEGMENT=512
  --weight_num=1
  --weight=1
  --update_size="$UPDATE_SIZE"
  --updatefile="$UPDATE_FILE"
  --source_node="$SOURCE_NODE"
  --cache=0
  --cpu_oom_baseline=1
  --cpu_threads="$CPU_THREADS"
  --split_state_hash="$STATE_HASH"
  --split_tune_fraction="$TUNE_FRACTION"
  --split_tune_threshold="$TUNE_THRESHOLD"
  --split_resident_capacity="$RESIDENT_CAPACITY"
  --split_calibration="$CALIBRATION"
  --split_calibration_outlier_ratio="$OUTLIER_RATIO"
  --split_calibration_outlier_streak="$OUTLIER_STREAK"
  --split_calibration_max_change="$MODEL_MAX_CHANGE"
  --split_probe_interval="$PROBE_INTERVAL"
  --split_probe_fraction="$PROBE_FRACTION"
  --split_parallel_min_vertices="$PARALLEL_MIN_VERTICES"
  --split_buffer_sample_shift="$BUFFER_SAMPLE_SHIFT"
)

run_case() {
  local name="$1"
  local threshold="$2"
  local policy="$3"
  echo "[run] $name"
  "$EXE" "${common[@]}" \
    --cpu_sparse_threshold="$threshold" \
    --cpu_gpu_split_policy="$policy" \
    2>&1 | tee "$OUT_DIR/$name.log"
}

read -r -a modes <<< "$MODES"
for mode in "${modes[@]}"; do
  case "$mode" in
    gpu_only) run_case gpu_only -1 degree ;;
    degree) run_case degree 96 degree ;;
    cost_remote) run_case cost_remote 0 cost_remote ;;
    cost_buffered) run_case cost_buffered 0 cost_buffered ;;
    cost_auto) run_case cost_auto 0 cost_auto ;;
    *) echo "unknown mode: $mode" >&2; exit 2 ;;
  esac
done

rg "AFFE=|SplitBatch|SplitExec|state-hash|batch-summary" "$OUT_DIR"/*.log \
  > "$OUT_DIR/summary.log"

if [[ "$STATE_HASH" == "1" ]]; then
  python3 - "$OUT_DIR" "${modes[@]}" <<'PY'
import re
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
cases = sys.argv[2:]
pattern = re.compile(r"batch=(\d+) value=(\d+) buffer=(\d+)")
results = {}
for case in cases:
    values = {}
    for match in pattern.finditer((out_dir / f"{case}.log").read_text(errors="replace")):
        values[int(match.group(1))] = (match.group(2), match.group(3))
    results[case] = values

reference = results[cases[0]]
failed = False
for case in cases[1:]:
    if results[case] != reference:
        print(f"[hash-mismatch] {case} differs from {cases[0]}")
        failed = True
if failed:
    raise SystemExit(1)
print(f"[hash-ok] {len(reference)} batches match across {len(cases)} modes")
PY
fi
echo "[done] logs=$OUT_DIR summary=$OUT_DIR/summary.log"
