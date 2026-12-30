"""Build a separate speed series for two-tier diffusion ToMA with dense attention."""
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean

FILE = "ob0-diffusion-toma.csv"
LENGTHS = tuple(str(i) for i in range(200, 1401, 200))
# Recipe documented with the sweep. Plain --toma and the retired series use different controls.
RECIPE = "dense-r2t2-atom-off"
IDENTITY = ("sha", "commit_time_utc", "binary_sha256", "level")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row in {path.name} at line {reader.line_num}")
            yield row


def cell(row):
    return row["commit"], row["precision_bits"], row["tokens"]


def ms(row, name):
    value = float(row[name])
    if value <= 0 or not math.isfinite(value):
        raise ValueError(f"Invalid {name} for {cell(row)}")
    return value


def diffusion_toma(benchmarks, pairs):
    """Recompute every point from a complete sweep paired with its unmerged control."""
    path = Path(benchmarks) / FILE
    if not path.is_file():
        return []
    rows = list(read(path))
    if not rows:
        raise ValueError(f"Empty {FILE}")
    groups = defaultdict(dict)
    for row in rows:
        commit, bits, size = cell(row)
        key = commit, bits
        if bits not in ("8", "16") or size not in LENGTHS or size in groups[key]:
            raise ValueError(f"Invalid or duplicate diffusion ToMA cell {cell(row)}")
        groups[key][size] = row

    # Match to all three actual dense calls. The default path on older
    # revisions could include sparse attention, so it cannot be the control.
    controls = defaultdict(dict)
    other_logs = set()
    for row in read(path.with_name("ob0-dense-calls.csv")):
        key = cell(row)
        if key[:2] not in groups:
            continue
        number = row["call"]
        if number not in ("1", "2", "3") or number in controls[key]:
            raise ValueError(f"Invalid or duplicate dense call {key}")
        if (row["attention"] != "dense" or row["af3_fl_sp_mode"] != "0"
                or row["token_merging"] != "off" or row["matching_files"] != "19"
                or row["warm"] != ("no" if number == "1" else "yes") or row["redos"] != "0"):
            raise ValueError(f"Invalid dense control {key}")
        controls[key][number] = row
        other_logs.add(row["log_sha256"])

    # Prevent a combined or sparse run from being relabeled as ToMA alone.
    for name in ("ob0-sparse-diffusion-toma.csv", "ob0-toma-timings.csv"):
        source = path.with_name(name)
        if source.exists():
            other_logs.update(r["log_sha256"] for r in read(source))

    points = []
    seen_logs = set()
    for (commit, bits), sizes in groups.items():
        pair = pairs.get((commit, bits))
        if pair is None or set(sizes) != set(LENGTHS):
            raise ValueError(f"Missing comparison or incomplete ToMA sweep for {commit} {bits}-bit")
        ratios, dense = [], []
        for size in LENGTHS:
            row = sizes[size]
            key = cell(row)
            calls = controls[key]
            if set(calls) != {"1", "2", "3"}:
                raise ValueError(f"Incomplete dense control for {key}")
            ref = calls["1"]
            if (any(row[k] != ref[k] or row[k] != pair[k] for k in IDENTITY)
                    or any(c[k] != ref[k] for c in calls.values()
                           for k in (*IDENTITY, "job_sha256", "log_sha256", "stock_ms", "measurement_start_utc"))):
                raise ValueError(f"Unpaired build for {key}")
            if (row["recipe"] != RECIPE or row["level"] != "2"
                    or [row[k] for k in ("recycles", "samples", "steps")] != ["10", "5", "200"]
                    or row["device"] != "H100 SXM" or row["reference"] != "28175e1d"
                    or row["job_sha256"] != ref["job_sha256"]
                    or not all(re.fullmatch(r"[a-f0-9]{64}", row[k]) for k in ("job_sha256", "binary_sha256", "log_sha256"))):
                raise ValueError(f"Unexpected ToMA inputs for {key}")
            if row["log_sha256"] in other_logs or row["log_sha256"] in seen_logs:
                raise ValueError(f"Reused log for {key}")
            seen_logs.add(row["log_sha256"])
            stock = ms(ref, "stock_ms")
            ms(ref, "total_ms")
            control_ms = (ms(calls["2"], "total_ms") + ms(calls["3"], "total_ms")) / 2
            dense.append(stock / control_ms)
            if row["warm_pdb_match"] != "yes" or row["redos"] != "0":
                raise ValueError(f"Unstable calls or retries for {key}")
            ms(row, "call_1_ms")  # First call is cold.
            warm = (ms(row, "call_2_ms") + ms(row, "call_3_ms")) / 2
            if abs(warm - ms(row, "warm_ms")) > 1e-6 or ms(row, "stock_ms") != stock:
                raise ValueError(f"Warm or stock time mismatch for {key}")
            if not math.isclose(ms(row, "speedup"), stock / warm, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Speedup mismatch for {key}")
            ratios.append(stock / warm)
        if not math.isclose(geometric_mean(dense), float(pair["dense_geomean"]), rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Dense control summary mismatch for {commit} {bits}-bit")
        score = geometric_mean(ratios)
        if not math.isfinite(score) or score <= 0:
            raise ValueError(f"Invalid speedup for {commit} {bits}-bit")
        points.append(dict(name=commit, commit=pair["sha"][:8], time=pair["commit_time_utc"],
                           precision=bits + "-bit", speedup=score))
    return sorted(points, key=lambda p: (p["time"], int(p["precision"][:-4])))
