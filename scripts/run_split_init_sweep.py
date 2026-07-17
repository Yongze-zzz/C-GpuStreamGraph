#!/usr/bin/env python3
import argparse
import csv
import math
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


DEFAULT_THRESHOLDS = "32,64,96,120,128,160,256"


def parse_thresholds(text):
    thresholds = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        thresholds.append(int(item))
    if not thresholds:
        raise ValueError("at least one threshold is required")
    return thresholds


def parse_key_values(line):
    data = {}
    for token in line.strip().split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        data[key] = value
    return data


def is_split_init_line(line, data):
    if "split_cpu_execute_time_ms" not in data:
        return False
    if "split_gpu_execute_time_ms" not in data:
        return False

    if "[split-init]" in line:
        return True

    # Older logs used a plain "[metric] batch=..." line for split-init.
    # Reject delta/frontier rows, which also contain split CPU/GPU times.
    if data.get("phase") == "delta":
        return False
    if "round" in data:
        return False
    return "batch" in data


def parse_split_init_records(log_path, threshold=None, run_id=0):
    records = []
    for line_no, line in enumerate(Path(log_path).read_text(errors="replace").splitlines(), 1):
        data = parse_key_values(line)
        if not is_split_init_line(line, data):
            continue

        try:
            batch = int(data["batch"])
            cpu_time = float(data["split_cpu_execute_time_ms"])
            gpu_time = float(data["split_gpu_execute_time_ms"])
        except (KeyError, ValueError):
            continue

        gap = abs(cpu_time - gpu_time)
        denom = min(cpu_time, gpu_time)
        imbalance = max(cpu_time, gpu_time) / denom if denom > 0 else math.inf
        records.append(
            {
                "threshold": threshold if threshold is not None else "",
                "run_id": run_id,
                "batch": batch,
                "cpu_time_ms": cpu_time,
                "gpu_time_ms": gpu_time,
                "time_gap_ms": gap,
                "imbalance_ratio": imbalance,
                "log_path": str(log_path),
                "line_no": line_no,
            }
        )
    return records


def finite_values(records, key):
    return [float(record[key]) for record in records if math.isfinite(float(record[key]))]


def summarize_records(threshold, records):
    summary = {
        "threshold": threshold,
        "num_records": len(records),
        "num_batches": len({record["batch"] for record in records}),
    }
    for key in ("cpu_time_ms", "gpu_time_ms", "time_gap_ms", "imbalance_ratio"):
        values = finite_values(records, key)
        if values:
            summary[f"{key}_min"] = min(values)
            summary[f"{key}_max"] = max(values)
            summary[f"{key}_avg"] = sum(values) / len(values)
        else:
            summary[f"{key}_min"] = math.nan
            summary[f"{key}_max"] = math.nan
            summary[f"{key}_avg"] = math.nan

    if records:
        max_gap = max(records, key=lambda record: float(record["time_gap_ms"]))
        max_imb = max(records, key=lambda record: float(record["imbalance_ratio"]))
        summary["max_gap_batch"] = max_gap["batch"]
        summary["max_imbalance_batch"] = max_imb["batch"]
    else:
        summary["max_gap_batch"] = ""
        summary["max_imbalance_batch"] = ""
    return summary


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_range(summary, key, unit="ms", digits=3):
    lo = summary[f"{key}_min"]
    hi = summary[f"{key}_max"]
    avg = summary[f"{key}_avg"]
    if not math.isfinite(float(lo)):
        return "n/a"
    suffix = f" {unit}" if unit else ""
    return f"{lo:.{digits}f}{suffix} -> {hi:.{digits}f}{suffix}, avg={avg:.{digits}f}{suffix}"


def write_summary_text(path, summaries):
    lines = []
    for summary in summaries:
        lines.append(f"threshold={summary['threshold']}")
        lines.append(f"  records={summary['num_records']} batches={summary['num_batches']}")
        lines.append(f"  CPU split-init time: {format_range(summary, 'cpu_time_ms')}")
        lines.append(f"  GPU split-init time: {format_range(summary, 'gpu_time_ms')}")
        lines.append(f"  CPU/GPU time gap: {format_range(summary, 'time_gap_ms')}")
        lines.append(f"  imbalance ratio: {format_range(summary, 'imbalance_ratio', unit='x', digits=3)}")
        lines.append(f"  max_gap_batch={summary['max_gap_batch']} max_imbalance_batch={summary['max_imbalance_batch']}")
        lines.append("")
    Path(path).write_text("\n".join(lines))


def build_command(args, threshold):
    cmd = [
        str(args.exe),
        "-graphfile",
        args.graphfile,
        "-format",
        args.format,
        "-hybrid",
        str(args.hybrid),
        "-SEGMENT",
        str(args.segment),
        "-weight_num",
        str(args.weight_num),
        "-weight",
        str(args.weight),
        "-update_size",
        args.update_size,
        "-updatefile",
        args.updatefile,
        "-source_node",
        str(args.source_node),
        "-cache",
        str(args.cache),
        "-cpu_oom_baseline",
        str(args.cpu_oom_baseline),
        "-cpu_sparse_threshold",
        str(threshold),
        "-cpu_threads",
        str(args.cpu_threads),
    ]
    if args.extra_args:
        cmd.extend(shlex.split(args.extra_args))
    return cmd


def run_command(cmd, cwd, log_path, echo):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        log_file.write("$ " + shlex.join(cmd) + "\n")
        log_file.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_file.write(line)
            if echo:
                print(line, end="")
        return proc.wait()


def parse_existing_specs(specs):
    parsed = []
    for index, spec in enumerate(specs):
        if ":" in spec:
            threshold_text, path_text = spec.split(":", 1)
            threshold = int(threshold_text)
            path = Path(path_text)
        else:
            threshold = index
            path = Path(spec)
        parsed.append((threshold, path))
    return parsed


def plot_summary(path, summaries):
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warn] skip plotting summary: {exc}", file=sys.stderr)
        return

    thresholds = [summary["threshold"] for summary in summaries]
    avg_gap = [summary["time_gap_ms_avg"] for summary in summaries]
    max_gap = [summary["time_gap_ms_max"] for summary in summaries]
    avg_imbalance = [summary["imbalance_ratio_avg"] for summary in summaries]
    max_imbalance = [summary["imbalance_ratio_max"] for summary in summaries]

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.8), sharex=True)
    axes[0].plot(thresholds, avg_gap, marker="o", linewidth=2.0, label="Avg time gap")
    axes[0].plot(thresholds, max_gap, marker="s", linewidth=2.0, label="Max time gap")
    axes[0].set_ylabel("|CPU - GPU| time (ms)")
    axes[0].set_title("Split-init CPU/GPU Imbalance Across Degree Thresholds")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].plot(thresholds, avg_imbalance, marker="o", linewidth=2.0, label="Avg imbalance")
    axes[1].plot(thresholds, max_imbalance, marker="s", linewidth=2.0, label="Max imbalance")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[1].set_ylabel("max(time) / min(time)")
    axes[1].set_xlabel("CPU sparse degree threshold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(
        description="Run a cpu_sparse_threshold sweep and summarize split-init CPU/GPU imbalance."
    )
    parser.add_argument("--thresholds", default=DEFAULT_THRESHOLDS, help="comma-separated degree thresholds")
    parser.add_argument("--output-dir", default="", help="default: build/exp/split_init_sweep_<timestamp>")
    parser.add_argument("--exe", default="build/hybrid_sssp")
    parser.add_argument("--cwd", default=".", help="working directory used to run the executable")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--echo", action="store_true", help="also print program output to terminal")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--parse-log",
        action="append",
        default=[],
        help="parse existing log instead of running. Format: THRESHOLD:PATH, e.g. 128:build/exp/foo.log",
    )
    parser.add_argument("--no-plot", action="store_true")

    parser.add_argument("--graphfile", default="/home/hdd/GraphDatasets/uk-2005/10/uk-2005_w.base")
    parser.add_argument("--format", default="market_big")
    parser.add_argument("--hybrid", type=int, default=0)
    parser.add_argument("--segment", type=int, default=512)
    parser.add_argument("--weight-num", dest="weight_num", type=int, default=1)
    parser.add_argument("--weight", type=int, default=1)
    parser.add_argument("--update-size", dest="update_size", default="/home/hdd/GraphDatasets/uk-2005/10/stable.update_size")
    parser.add_argument("--updatefile", default="/home/hdd/GraphDatasets/uk-2005/10/stable.update")
    parser.add_argument("--source-node", dest="source_node", type=int, default=23311901)
    parser.add_argument("--cache", type=int, default=0)
    parser.add_argument("--cpu-oom-baseline", dest="cpu_oom_baseline", type=int, default=1)
    parser.add_argument("--cpu-threads", dest="cpu_threads", type=int, default=32)
    parser.add_argument("--extra-args", default="")

    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else Path("build/exp") / f"split_init_sweep_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    return_codes = []
    if args.parse_log:
        for threshold, log_path in parse_existing_specs(args.parse_log):
            records = parse_split_init_records(log_path, threshold=threshold, run_id=0)
            all_records.extend(records)
    else:
        thresholds = parse_thresholds(args.thresholds)
        for threshold in thresholds:
            for run_id in range(args.repeat):
                log_name = f"threshold_{threshold}_run_{run_id}.log"
                log_path = output_dir / log_name
                cmd = build_command(args, threshold)
                if args.dry_run:
                    print(shlex.join(cmd))
                    continue
                print(f"[run] threshold={threshold} run={run_id} log={log_path}")
                return_code = run_command(cmd, Path(args.cwd), log_path, args.echo)
                return_codes.append((threshold, run_id, return_code))
                print(f"[done] threshold={threshold} run={run_id} return_code={return_code}")
                records = parse_split_init_records(log_path, threshold=threshold, run_id=run_id)
                all_records.extend(records)
                if return_code != 0 and args.stop_on_error:
                    raise SystemExit(return_code)

    if args.dry_run:
        return 0

    if not all_records:
        raise SystemExit("No split-init records found.")

    detail_fields = [
        "threshold",
        "run_id",
        "batch",
        "cpu_time_ms",
        "gpu_time_ms",
        "time_gap_ms",
        "imbalance_ratio",
        "log_path",
        "line_no",
    ]
    detail_csv = output_dir / "split_init_by_batch.csv"
    write_csv(detail_csv, all_records, detail_fields)

    summaries = []
    for threshold in sorted({record["threshold"] for record in all_records}, key=lambda x: int(x)):
        records = [record for record in all_records if record["threshold"] == threshold]
        summaries.append(summarize_records(threshold, records))

    summary_fields = [
        "threshold",
        "num_records",
        "num_batches",
        "cpu_time_ms_min",
        "cpu_time_ms_max",
        "cpu_time_ms_avg",
        "gpu_time_ms_min",
        "gpu_time_ms_max",
        "gpu_time_ms_avg",
        "time_gap_ms_min",
        "time_gap_ms_max",
        "time_gap_ms_avg",
        "imbalance_ratio_min",
        "imbalance_ratio_max",
        "imbalance_ratio_avg",
        "max_gap_batch",
        "max_imbalance_batch",
    ]
    summary_csv = output_dir / "split_init_summary.csv"
    summary_txt = output_dir / "split_init_summary.txt"
    write_csv(summary_csv, summaries, summary_fields)
    write_summary_text(summary_txt, summaries)

    if not args.no_plot:
        plot_summary(output_dir / "split_init_sweep_summary.png", summaries)

    print(f"[output] detail_csv={detail_csv}")
    print(f"[output] summary_csv={summary_csv}")
    print(f"[output] summary_txt={summary_txt}")
    if not args.no_plot:
        print(f"[output] plot={output_dir / 'split_init_sweep_summary.png'}")
    print("")
    print(summary_txt.read_text())

    if return_codes:
        failed = [item for item in return_codes if item[2] != 0]
        if failed:
            print(f"[warn] failed runs: {failed}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
