"""Reconcile published OpenBind-0 Bench7 attention means with individual calls."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import geometric_mean


ROOT = Path(__file__).resolve().parents[1]
GROUP = ("commit", "precision_bits")
CELL = (*GROUP, "tokens")
CALL = (*CELL, "call")
CALLS = ("1", "2", "3")
PRECISIONS = ("8", "16")
LENGTHS = tuple(map(str, range(200, 1401, 200)))
FIRST_PAIRED_CHECKPOINT = 354


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint_number(label):
    require(label.startswith("C") and label[1:].isdigit(), f"invalid checkpoint {label!r}")
    return int(label[1:])


def read_rows(path, fields, *, include_checkpoint, track=None):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        require(len(set(header)) == len(header) and set(fields) <= set(header), f"{path.name}: invalid header")
        rows = {}
        for row in reader:
            if not include_checkpoint(row["commit"]):
                continue
            if track is not None and row["track"] != track:
                continue
            require(None not in row and None not in row.values(), f"{path.name}:{reader.line_num}: malformed row")
            key = tuple(row[field] for field in fields)
            require(key not in rows, f"{path.name}:{reader.line_num}: duplicate key {key}")
            rows[key] = row
    return rows


def require_keys(rows, expected, label):
    observed = set(rows)
    if observed != expected:
        missing = sorted(expected - observed)[:3]
        unexpected = sorted(observed - expected)[:3]
        raise ValueError(f"{label}: incomplete coverage (missing {missing}, unexpected {unexpected})")


def same(rows, key, *fields):
    for field in fields:
        require(len({row[field] for row in rows}) == 1, f"{key}: inconsistent {field}")


def reconcile(key, pair, rollup, reference, dense, default):
    same([pair, rollup, reference, *dense, *default], key, "sha")
    same([rollup, reference, *dense, *default], key, "commit_time_utc", "level")
    same([rollup, reference, *dense], key, "binary_sha256")
    same([reference, *dense], key, "job_sha256")
    same([pair, reference, *dense], key, "stock_ms")
    same([reference, *default], key, "log_sha256")
    same(dense, key, "log_sha256", "measurement_start_utc")
    require(all(row["attention"] == "dense" for row in dense), f"{key}: unexpected control arm")
    require([row["warm"] for row in dense] == ["no", "yes", "yes"] and
            [row["warm"] for row in default] == ["0", "1", "1"], f"{key}: invalid warm flags")

    dense_ms = [Decimal(row["total_ms"]) for row in dense]
    default_ms = [Decimal(row["total_ms"]) for row in default]
    require(all(value.is_finite() and value > 0 for value in dense_ms + default_ms), f"{key}: invalid call time")
    require(default_ms == [Decimal(reference[f"call_{call}_ms"]) for call in CALLS],
            f"{key}: default call times disagree with the sweep summary")
    before, after = sum(dense_ms[1:]) / 2, sum(default_ms[1:]) / 2
    require(before == Decimal(pair["dense_ms"]) and after == Decimal(pair["sparse_ms"]) == Decimal(reference["warm_ms"]) and
            before - after == Decimal(pair["saved_ms"]), f"{key}: published means disagree with warm calls")
    changed = int(pair["output_files_changed"])
    require(changed >= 0, f"{key}: invalid changed-file count")
    return changed, before - after, dense_ms[1:], default_ms[1:]


def check_summary(key, rollup, rows):
    # The per-length means have already been reconciled against calls 2 and 3.
    def speedup(field):
        ratios = [float(Decimal(row["stock_ms"]) / Decimal(row[field])) for row in rows]
        require(all(math.isfinite(x) and x > 0 for x in ratios), f"{key}: invalid {field} speedup")
        return geometric_mean(ratios)

    dense, sparse = speedup("dense_ms"), speedup("sparse_ms")
    expected = {"dense_geomean": dense, "sparse_geomean": sparse, "sparse_speedup_vs_dense": sparse / dense,
                "time_saved_pct": 100 * (1 - dense / sparse)}
    for field, value in expected.items():
        # Older percentages have five decimal places. Ratios have nine.
        tol = 5e-6 if field == "time_saved_pct" else 5e-10
        require(math.isfinite(value) and math.isclose(float(rollup[field]), value, rel_tol=0, abs_tol=tol),
                f"{key}: mismatched {field}")


def tally(rows):
    wins = sum(delta > 0 for delta, _, _ in rows)
    ties = sum(delta == 0 for delta, _, _ in rows)
    flips = sum((dense[0] - default[0]) * (dense[1] - default[1]) < 0 for _, dense, default in rows)
    separated = sum(max(default) < min(dense) for _, dense, default in rows)
    return len(rows), wins, ties, len(rows) - wins - ties, flips, separated


def audit(root, through=None):
    benchmarks = root / "benchmarks"
    latest = checkpoint_number(through) if through else None

    def in_scope(label):
        number = checkpoint_number(label)
        return FIRST_PAIRED_CHECKPOINT <= number and (latest is None or number <= latest)

    rollups = read_rows(root / "progress/ob0-attention.csv", GROUP, include_checkpoint=in_scope)
    pairs = read_rows(benchmarks / "ob0-attention-timings.csv", CELL, include_checkpoint=in_scope)
    dense = read_rows(benchmarks / "ob0-dense-calls.csv", CALL, include_checkpoint=in_scope)
    sources = ((rollups, "geometric-mean summaries"), (pairs, "per-length attention timings"), (dense, "dense calls"))
    checkpoint_sets = [({key[0] for key in rows}, label) for rows, label in sources]
    selected = set().union(*(labels for labels, _ in checkpoint_sets))
    for labels, source in checkpoint_sets:
        require_keys(labels, selected, f"{source} checkpoints")

    checkpoints = sorted(selected, key=checkpoint_number)
    require(checkpoints and (through is None or through in selected), "no paired records for the requested cutoff")
    groups = {(checkpoint, precision) for checkpoint in checkpoints for precision in PRECISIONS}
    cells = {(*group, length) for group in groups for length in LENGTHS}
    calls = {(*cell, call) for cell in cells for call in CALLS}
    require_keys(rollups, groups, "geometric-mean summaries")
    summaries = read_rows(benchmarks / "ob0-toma-timings.csv", CELL, include_checkpoint=selected.__contains__, track="notoma")
    default = read_rows(benchmarks / "ob0-toma-calls.csv", CALL, include_checkpoint=selected.__contains__, track="notoma")
    require_keys(pairs, cells, "per-length attention timings")
    require_keys(dense, calls, "dense calls")
    require_keys(summaries, cells, "default sweep summaries")
    require_keys(default, calls, "default calls")

    bins = {False: [], True: []}
    wins = Counter()
    starts = defaultdict(set)
    jobs = set()
    for key in sorted(cells):
        reference = summaries[key]
        dense_calls = [dense[(*key, call)] for call in CALLS]
        default_calls = [default[(*key, call)] for call in CALLS]
        changed, difference, dense_warm, default_warm = reconcile(
            key, pairs[key], rollups[key[:2]], reference, dense_calls, default_calls
        )
        bins[changed > 0].append((difference, dense_warm, default_warm))
        wins[key[:2]] += difference > 0
        starts[key[0]].add((reference["measurement_start_utc"], dense_calls[0]["measurement_start_utc"]))
        jobs.add(reference["job_sha256"])
    for key in groups:
        check_summary(key, rollups[key], [pairs[(*key, length)] for length in LENGTHS])
        require(wins[key] == int(rollups[key]["sparse_faster_lengths"]), f"{key}: mismatched faster-length count")

    offsets = []
    for checkpoint in checkpoints:
        require(len(starts[checkpoint]) == 1, f"{checkpoint}: inconsistent sweep start times")
        start_times = next(iter(starts[checkpoint]))
        default_start, dense_start = (datetime.fromisoformat(value.replace("Z", "+00:00")) for value in start_times)
        offsets.append((checkpoint, (dense_start - default_start).total_seconds()))
    return checkpoints, len(cells), len(calls) * 2, len(jobs), offsets, {key: tally(rows) for key, rows in bins.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", metavar="CHECKPOINT", help="last checkpoint to include, such as C360")
    args = parser.parse_args()
    try:
        checkpoints, pairs, calls, jobs, offsets, counts = audit(ROOT, args.through)
    except (OSError, ValueError, KeyError, csv.Error, InvalidOperation) as exc:
        parser.exit(1, f"audit failed: {exc}\n")
    print(f"{checkpoints[0]}–{checkpoints[-1]}: {pairs} pairs, {calls} calls, {jobs} distinct input digests")
    print("Dense minus default sweep start (seconds):", ", ".join(f"{label} {seconds:g}" for label, seconds in offsets))
    print("Output files      Pairs  Default wins  Ties  Losses  Sign flips  Strict wins")
    for label, changed in (("Unchanged", False), ("Changed", True)):
        n, wins, ties, losses, flips, strict = counts[changed]
        print(f"{label:15} {n:7} {wins:13} {ties:5} {losses:7} {flips:11} {strict:12}")


if __name__ == "__main__":
    main()
