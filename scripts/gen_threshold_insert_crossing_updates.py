#!/usr/bin/env python3
"""Generate a small stream whose insertions push sources above a degree split.

Each build batch inserts edges into sources at or below the threshold until they
cross to the GPU side. Deletions in the build phase are taken from low-degree
sources and are intended to be neutral with respect to the split. The restore
phase applies the exact inverse updates.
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


def compute_degrees(path, progress_every):
    degrees = array("I")
    edges = 0
    for line_no, src, _ in iter_edges(path):
        grow(degrees, src + 1)
        degrees[src] += 1
        edges += 1
        if progress_every and edges % progress_every == 0:
            print(f"[degree-pass] edges={edges} line={line_no}", flush=True)
    return degrees, edges


def choose_insert_sources(degrees, threshold, target_edges):
    candidates = []
    for vertex, degree in enumerate(degrees):
        if 0 < degree <= threshold:
            candidates.append((threshold + 1 - degree, vertex))
    candidates.sort()

    chosen = []
    required = 0
    for need, vertex in candidates:
        if required >= target_edges:
            break
        chosen.append((vertex, need))
        required += need
    if required < target_edges:
        raise RuntimeError(f"only {required} insertion capacity, need {target_edges}")
    return chosen, required


def choose_delete_sources(degrees, max_degree, target_edges):
    chosen = []
    total = 0
    for vertex, degree in enumerate(degrees):
        if 0 < degree <= max_degree:
            take = min(degree, target_edges - total)
            chosen.append((vertex, take))
            total += take
            if total >= target_edges:
                break
    if total < target_edges:
        raise RuntimeError(f"only {total} neutral deletion edges, need {target_edges}")
    return chosen


def collect_edges(path, delete_sources, insert_sources, progress_every):
    delete_remaining = dict(delete_sources)
    insert_set = {src for src, _ in insert_sources}
    delete_edges = []
    insert_neighbors = {src: set() for src, _ in insert_sources}
    edges = 0
    for line_no, src, dst in iter_edges(path):
        if delete_remaining.get(src, 0) > 0:
            delete_edges.append((src, dst))
            delete_remaining[src] -= 1
        if src in insert_set:
            insert_neighbors[src].add(dst)
        edges += 1
        if progress_every and edges % progress_every == 0:
            print(f"[edge-pass] edges={edges} line={line_no}", flush=True)
    missing = sum(delete_remaining.values())
    if missing:
        raise RuntimeError(f"missing {missing} deletion edges")
    return delete_edges, insert_neighbors


def assign_insertions(insert_sources, insert_neighbors, target_edges,
                      vertex_count, rng):
    insert_edges = []
    for src, need in insert_sources:
        neighbors = insert_neighbors[src]
        while need > 0 and len(insert_edges) < target_edges:
            for _ in range(10000):
                dst = rng.randrange(vertex_count)
                if dst != src and dst not in neighbors:
                    break
            else:
                raise RuntimeError(f"cannot find new destination for {src}")
            neighbors.add(dst)
            insert_edges.append((src, dst))
            need -= 1
        if len(insert_edges) >= target_edges:
            break
    return insert_edges


def weight(src, dst):
    return (src + dst) % 128 + 1


def split_evenly(items, count):
    return [
        items[len(items) * idx // count:len(items) * (idx + 1) // count]
        for idx in range(count)
    ]


def write_stream(out_dir, insert_edges, delete_edges, build_batches,
                 threshold, crossed_vertices, seed, restore):
    out_dir.mkdir(parents=True, exist_ok=True)
    insert_chunks = split_evenly(insert_edges, build_batches)
    delete_chunks = split_evenly(delete_edges, build_batches)
    rows = []

    with (out_dir / "threshold_shift.update").open("w") as update_file, (
        out_dir / "threshold_shift.update_size"
    ).open("w") as size_file:
        cumulative = 0
        batch = 0
        for idx in range(build_batches):
            ins = insert_chunks[idx]
            dele = delete_chunks[idx]
            size_file.write(f"{len(ins)} {len(dele)}\n")
            for src, dst in ins:
                update_file.write(f"a {src} {dst} {weight(src, dst)}\n")
            for src, dst in dele:
                update_file.write(f"d {src} {dst} {weight(src, dst)}\n")
            cumulative += len(ins)
            rows.append((batch, "gpu_heavy_build", len(ins), len(dele), cumulative))
            batch += 1

        if restore:
            for idx in reversed(range(build_batches)):
                ins = delete_chunks[idx]
                dele = insert_chunks[idx]
                size_file.write(f"{len(ins)} {len(dele)}\n")
                for src, dst in ins:
                    update_file.write(f"a {src} {dst} {weight(src, dst)}\n")
                for src, dst in dele:
                    update_file.write(f"d {src} {dst} {weight(src, dst)}\n")
                cumulative -= len(dele)
                rows.append((batch, "restore", len(ins), len(dele), cumulative))
                batch += 1

    with (out_dir / "threshold_shift.profile.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["batch", "phase", "insertions", "deletions", "cumulative_insert_cross_edges"])
        writer.writerows(rows)
    (out_dir / "threshold_shift.meta.txt").write_text(
        f"threshold={threshold}\n"
        f"crossed_vertices={crossed_vertices}\n"
        f"rewired_edges={len(insert_edges)}\n"
        f"build_batches={build_batches}\n"
        f"total_batches={build_batches * 2 if restore else build_batches}\n"
        f"seed={seed}\n"
        f"final_graph_matches_base={str(restore).lower()}\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--threshold", type=int, default=96)
    parser.add_argument("--target-rewired-edges", type=int, required=True)
    parser.add_argument("--build-batches", type=int, default=5)
    parser.add_argument("--no-restore", action="store_true")
    parser.add_argument("--neutral-delete-max-degree", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress-every", type=int, default=100000000)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    print("[1/4] computing out-degrees", flush=True)
    degrees, graph_edges = compute_degrees(args.base_file, args.progress_every)
    print(f"[graph] vertices={len(degrees)} edges={graph_edges}", flush=True)

    print("[2/4] selecting crossing insertions and neutral deletions", flush=True)
    insert_sources, required_insertions = choose_insert_sources(
        degrees, args.threshold, args.target_rewired_edges
    )
    delete_sources = choose_delete_sources(
        degrees, args.neutral_delete_max_degree, required_insertions
    )
    print(
        f"[sources] insert_crossing={len(insert_sources)} "
        f"neutral_delete_sources={len(delete_sources)} "
        f"rewired_edges={required_insertions}",
        flush=True,
    )

    print("[3/4] collecting source edges", flush=True)
    delete_edges, insert_neighbors = collect_edges(
        args.base_file, delete_sources, insert_sources, args.progress_every
    )
    insert_edges = assign_insertions(
        insert_sources, insert_neighbors, required_insertions, len(degrees), rng
    )

    print("[4/4] writing update stream", flush=True)
    write_stream(
        Path(args.out_dir),
        insert_edges,
        delete_edges,
        args.build_batches,
        args.threshold,
        len(insert_sources),
        args.seed,
        not args.no_restore,
    )


if __name__ == "__main__":
    main()
