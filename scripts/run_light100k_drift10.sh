#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

GRAPHFILE="/home/hdd/GraphDatasets/uk-2005/10/uk-2005_w.base"
STREAM_DIR="/home/hdd/GraphDatasets/uk-2005/10/threshold_insert_96_near_100k_drift10"
OUT_DIR="build/exp/threshold_insert_96_near_100k_drift10_t96_gpu"
LOG_FILE="$OUT_DIR/threshold_96_run_0.log"

mkdir -p "$OUT_DIR"

build/hybrid_sssp \
  -graphfile "$GRAPHFILE" \
  -format market_big \
  -hybrid 0 \
  -SEGMENT 512 \
  -weight_num 1 \
  -weight 1 \
  -update_size "$STREAM_DIR/threshold_shift.update_size" \
  -updatefile "$STREAM_DIR/threshold_shift.update" \
  -source_node 23311901 \
  -cache 0 \
  -cpu_oom_baseline 1 \
  -cpu_sparse_threshold 96 \
  -cpu_threads 32 \
  > "$LOG_FILE" 2>&1

python3 - "$LOG_FILE" "$OUT_DIR/split_init_by_batch.csv" <<'PY'
import csv
import re
import statistics
import sys

log_path, csv_path = sys.argv[1], sys.argv[2]
rows = []

with open(log_path, errors="replace") as log_file:
    for line in log_file:
        if "[metric][split-init]" not in line:
            continue
        data = dict(
            re.findall(
                r"(batch|split_cpu_execute_time_ms|split_gpu_execute_time_ms|"
                r"split_cpu_seed_count|split_gpu_seed_count)=([^ ]+)",
                line,
            )
        )
        cpu = float(data["split_cpu_execute_time_ms"])
        gpu = float(data["split_gpu_execute_time_ms"])
        rows.append(
            {
                "batch": int(data["batch"]),
                "cpu_seed_count": int(data["split_cpu_seed_count"]),
                "gpu_seed_count": int(data["split_gpu_seed_count"]),
                "cpu_time_ms": cpu,
                "gpu_time_ms": gpu,
                "imbalance": max(cpu, gpu) / min(cpu, gpu),
            }
        )

with open(csv_path, "w", newline="") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=[
            "batch",
            "cpu_seed_count",
            "gpu_seed_count",
            "cpu_time_ms",
            "gpu_time_ms",
            "imbalance",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

if not rows:
    raise SystemExit("No [metric][split-init] records found.")

print("batch,cpu_ms,gpu_ms,imbalance")
for row in rows:
    print(
        f"{row['batch']},{row['cpu_time_ms']:.3f},"
        f"{row['gpu_time_ms']:.3f},{row['imbalance']:.3f}"
    )
print(
    f"avg={statistics.mean(row['imbalance'] for row in rows):.3f} "
    f"max={max(row['imbalance'] for row in rows):.3f}"
)
print(f"log={log_path}")
print(f"csv={csv_path}")
PY
