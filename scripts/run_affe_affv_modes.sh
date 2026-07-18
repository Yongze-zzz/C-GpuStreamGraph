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

run_case gpu_only -1 degree
run_case degree 96 degree
run_case cost_remote 0 cost_remote
run_case cost_buffered 0 cost_buffered
run_case cost_auto 0 cost_auto

rg "AFFE=|SplitBatch|SplitExec|state-hash|batch-summary" "$OUT_DIR"/*.log \
  > "$OUT_DIR/summary.log"

if [[ "$STATE_HASH" == "1" ]]; then
  python3 - "$OUT_DIR" <<'PY'
import re
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
cases = ["gpu_only", "degree", "cost_remote", "cost_buffered", "cost_auto"]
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
