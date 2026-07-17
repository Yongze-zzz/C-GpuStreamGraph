#!/usr/bin/env python3
"""Generate a non-stationary stream that moves work across a degree split.

The build phase removes enough edges from sources just above the threshold to
move them to the CPU side, while insertion sinks are kept at or below the
threshold.  The restore phase applies the exact inverse updates, so every batch
has the same number of insertions/deletions and the final graph is identical to
the input graph.
"""

import argparse
import csv
import random
from array import array
from pathlib import Path


def iter_edges(path):
    with Path(path).open("r", errors="ignore") as graph_file:
        for line_no, line in enumerate(graph_file, 1):
            if not line or line[0] in "#%":
                continue
            fields = line.split()
            if len(fields) < 2:
                continue
            try:
                src = int(fields[0])
                dst = int(fields[1])
            except ValueError:
                continue
            if src != dst:
                yield line_no, src, dst


def grow(values, required_size):
    if required_size > len(values):
        values.extend(array("I", [0]) * (required_size - len(values)))


def compute_out_degrees(path, progress_every):
    degrees = array("I")
    edge_count = 0
    for line_no, src, _ in iter_edges(path):
        grow(degrees, src + 1)
        if degrees[src] == 0xFFFFFFFF:
            raise RuntimeError(f"out-degree overflow for vertex {src}")
        degrees[src] += 1
        edge_count += 1
        if progress_every and edge_count % progress_every == 0:
            print(f"[degree-pass] edges={edge_count} line={line_no}", flush=True)
    return degrees, edge_count


def choose_sources(degrees, threshold, max_cross_degree, crossings,
                   target_rewired_edges, sink_max_degree):
    crossing_candidates = []
    for vertex, degree in enumerate(degrees):
        if threshold < degree <= max_cross_degree:
            crossing_candidates.append((degree - threshold, vertex))
    crossing_candidates.sort()

    crossing_sources = []
    required_insertions = 0
    for excess, vertex in crossing_candidates:
        if crossings > 0 and len(crossing_sources) >= crossings:
            break
        if target_rewired_edges > 0 and required_insertions >= target_rewired_edges:
            break
        crossing_sources.append((vertex, excess))
        required_insertions += excess

    if crossings > 0 and len(crossing_sources) < crossings:
        raise RuntimeError(
            f"need {crossings} sources in degree range "
            f"[{threshold + 1}, {max_cross_degree}], "
            f"found {len(crossing_sources)}"
        )
    if target_rewired_edges > 0 and required_insertions < target_rewired_edges:
        raise RuntimeError(
            f"need {target_rewired_edges} rewired edges in degree range "
            f"[{threshold + 1}, {max_cross_degree}], "
            f"found {required_insertions}"
        )
    sink_sources = []
    sink_capacity = 0
    for vertex, degree in enumerate(degrees):
        if 0 < degree <= sink_max_degree:
            sink_sources.append(vertex)
            sink_capacity += threshold - degree
            if sink_capacity >= required_insertions:
                break
    if sink_capacity < required_insertions:
        raise RuntimeError(
            f"low-degree insertion capacity is {sink_capacity}, "
            f"need {required_insertions}"
        )
    return crossing_sources, sink_sources, required_insertions


def collect_source_edges(path, crossing_sources, sink_sources, progress_every):
    remaining = dict(crossing_sources)
    sink_set = set(sink_sources)
    deleted_edges = []
    sink_neighbors = {src: set() for src in sink_sources}
    edge_count = 0

    for line_no, src, dst in iter_edges(path):
        if remaining.get(src, 0) > 0:
            deleted_edges.append((src, dst))
            remaining[src] -= 1
        if src in sink_set:
            sink_neighbors[src].add(dst)
        edge_count += 1
        if progress_every and edge_count % progress_every == 0:
            print(f"[edge-pass] edges={edge_count} line={line_no}", flush=True)

    missing = [(src, count) for src, count in remaining.items() if count > 0]
    if missing:
        raise RuntimeError(f"missing outgoing edges for {len(missing)} crossing sources")
    return deleted_edges, sink_neighbors


def assign_insertions(degrees, sink_sources, sink_neighbors, crossings,
                      threshold, vertex_count, rng):
    assignments = []
    sink_idx = 0
    while len(assignments) < crossings:
        if sink_idx >= len(sink_sources):
            raise RuntimeError("ran out of low-degree insertion sources")
        src = sink_sources[sink_idx]
        capacity = threshold - degrees[src]
        neighbors = sink_neighbors[src]
        while capacity > 0 and len(assignments) < crossings:
            for _ in range(10000):
                dst = rng.randrange(vertex_count)
                if dst != src and dst not in neighbors:
                    break
            else:
                raise RuntimeError(f"cannot find a new destination for source {src}")
            neighbors.add(dst)
            assignments.append((src, dst))
            capacity -= 1
        sink_idx += 1
    return assignments


def weight(src, dst):
    return (src + dst) % 128 + 1


def split_evenly(items, count):
    return [
        items[len(items) * idx // count:len(items) * (idx + 1) // count]
        for idx in range(count)
    ]


def write_stream(out_dir, crossing_edges, insertion_edges, build_batches,
                 threshold, crossed_vertices, max_cross_degree, graph_edges,
                 seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    update_path = out_dir / "threshold_shift.update"
    size_path = out_dir / "threshold_shift.update_size"
    profile_path = out_dir / "threshold_shift.profile.csv"

    crossing_chunks = split_evenly(crossing_edges, build_batches)
    insertion_chunks = split_evenly(insertion_edges, build_batches)
    rows = []

    with update_path.open("w") as update_file, size_path.open("w") as size_file:
        batch = 0
        cumulative_updates = 0
        for phase_idx in range(build_batches):
            removed = crossing_chunks[phase_idx]
            inserted = insertion_chunks[phase_idx]
            size_file.write(f"{len(inserted)} {len(removed)}\n")
            for src, dst in inserted:
                update_file.write(f"a {src} {dst} {weight(src, dst)}\n")
            for src, dst in removed:
                update_file.write(f"d {src} {dst} {weight(src, dst)}\n")
            cumulative_updates += len(removed)
            rows.append({
                "batch": batch,
                "phase": "cpu_heavy_build",
                "insertions": len(inserted),
                "deletions": len(removed),
                "cumulative_rewired_edges": cumulative_updates,
                "planned_crossed_vertices": crossed_vertices,
            })
            batch += 1

        for phase_idx in reversed(range(build_batches)):
            removed = insertion_chunks[phase_idx]
            inserted = crossing_chunks[phase_idx]
            size_file.write(f"{len(inserted)} {len(removed)}\n")
            for src, dst in inserted:
                update_file.write(f"a {src} {dst} {weight(src, dst)}\n")
            for src, dst in removed:
                update_file.write(f"d {src} {dst} {weight(src, dst)}\n")
            cumulative_updates -= len(inserted)
            rows.append({
                "batch": batch,
                "phase": "restore",
                "insertions": len(inserted),
                "deletions": len(removed),
                "cumulative_rewired_edges": cumulative_updates,
                "planned_crossed_vertices": crossed_vertices,
            })
            batch += 1

    with profile_path.open("w", newline="") as profile_file:
        fieldnames = list(rows[0])
        writer = csv.DictWriter(profile_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metadata_path = out_dir / "threshold_shift.meta.txt"
    metadata_path.write_text(
        f"threshold={threshold}\n"
        f"max_cross_degree={max_cross_degree}\n"
        f"crossed_vertices={crossed_vertices}\n"
        f"rewired_edges={len(crossing_edges)}\n"
        f"build_batches={build_batches}\n"
        f"total_batches={build_batches * 2}\n"
        f"base_graph_edges={graph_edges}\n"
        f"seed={seed}\n"
        f"final_graph_matches_base=true\n"
    )
    return update_path, size_path, profile_path, metadata_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate degree-threshold crossing updates for initial-all experiments."
    )
    parser.add_argument("--base-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--threshold", type=int, default=96)
    parser.add_argument(
        "--crossings",
        type=int,
        default=0,
        help="maximum crossed vertices; 0 uses every vertex in the degree range",
    )
    parser.add_argument(
        "--target-rewired-edges",
        type=int,
        default=0,
        help=(
            "stop after at least this many deleted/reinserted crossing edges; "
            "candidates closest to the threshold are chosen first"
        ),
    )
    parser.add_argument("--max-cross-degree", type=int, default=160)
    parser.add_argument("--build-batches", type=int, default=5)
    parser.add_argument("--sink-max-degree", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress-every", type=int, default=100000000)
    args = parser.parse_args()

    if args.threshold <= 0 or args.crossings < 0 or args.build_batches <= 0:
        parser.error("threshold/build-batches must be positive and crossings non-negative")
    if args.target_rewired_edges < 0:
        parser.error("target-rewired-edges must be non-negative")
    if args.max_cross_degree <= args.threshold:
        parser.error("max-cross-degree must be greater than threshold")
    if not 0 < args.sink_max_degree < args.threshold:
        parser.error("sink-max-degree must be between zero and threshold")

    print("[1/4] computing out-degrees", flush=True)
    degrees, graph_edges = compute_out_degrees(
        args.base_file, args.progress_every
    )
    print(
        f"[graph] vertices={len(degrees)} edges={graph_edges}", flush=True
    )

    print("[2/4] selecting threshold-crossing and insertion sources", flush=True)
    crossing_sources, sink_sources, required_insertions = choose_sources(
        degrees,
        args.threshold,
        args.max_cross_degree,
        args.crossings,
        args.target_rewired_edges,
        args.sink_max_degree,
    )
    print(
        f"[sources] crossing={len(crossing_sources)} sinks={len(sink_sources)} "
        f"rewired_edges={required_insertions}",
        flush=True,
    )

    print("[3/4] collecting source edges", flush=True)
    crossing_edges, sink_neighbors = collect_source_edges(
        args.base_file,
        crossing_sources,
        sink_sources,
        args.progress_every,
    )
    insertion_edges = assign_insertions(
        degrees,
        sink_sources,
        sink_neighbors,
        required_insertions,
        args.threshold,
        len(degrees),
        random.Random(args.seed),
    )

    print("[4/4] writing update stream", flush=True)
    paths = write_stream(
        Path(args.out_dir),
        crossing_edges,
        insertion_edges,
        args.build_batches,
        args.threshold,
        len(crossing_sources),
        args.max_cross_degree,
        graph_edges,
        args.seed,
    )
    for path in paths:
        print(f"[output] {path}")


if __name__ == "__main__":
    main()
