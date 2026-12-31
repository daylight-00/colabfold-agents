"""Append independent WARP measurements after the paired C370 reruns."""
import csv
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import geometric_mean

if __package__:
    from .warp_diffusion_toma import LENGTHS, RECIPE, cell, ms, read
else:
    from warp_diffusion_toma import LENGTHS, RECIPE, cell, ms, read

FILE = "ob0-warp-calls.csv"
RERUNS = "ob0-c369-c370-reruns.csv"
# A missing log column in one of the original timing sources is an error.
TIMING_ARCHIVES = {"ob0-dense-calls.csv", "ob0-toma-timings.csv",
                   "ob0-sparse-toma-c351-calls.csv", "ob0-sparse-diffusion-toma.csv"}
ROUTES = {"dense": "warp_dense", "spatt": "warp", RECIPE: "warp_toma"}
WORKLOAD = dict(device="H100 SXM", reference="28175e1d", level="2",
                recycles="10", samples="5", steps="200")


def archived_logs(directory):
    """Read independent archives beside FILE. Subdirectories can cite the same logs."""
    for source in sorted(directory.glob("*.csv")):
        if source.name in (FILE, RERUNS) or not source.is_file():
            continue
        with source.open(encoding="utf-8", newline="") as f:
            columns = next(csv.reader(f), ())
        if "log_sha256" not in columns:
            if source.name in TIMING_ARCHIVES:
                raise ValueError(f"Missing log_sha256 in {source.name}")
            continue
        for row in read(source):
            yield row["log_sha256"]


def sweeps(benchmarks):
    """Return one point per measured revision, precision and recipe. No interpolation."""
    path = Path(benchmarks) / FILE
    result = {key: [] for key in ROUTES.values()}
    if not path.exists():
        return result

    # The job and stock timing at each length have not changed since the reruns.
    reference = {}
    logs = set()
    for old in read(path.with_name(RERUNS)):
        logs.add(old["log_sha256"])
        size = old["tokens"]
        ref = old["job_sha256"], ms(old, "stock_ms")
        if reference.setdefault(size, ref) != ref:
            raise ValueError(f"Conflicting WARP references at {size} tokens")
    if set(reference) != set(LENGTHS):
        raise ValueError("Incomplete WARP references")

    logs.update(archived_logs(path.parent))

    groups = defaultdict(dict)
    revisions = {}
    binaries = {}
    for row in read(path):
        name, bits, size = cell(row)
        recipe = row["recipe"]
        key = name, bits, recipe
        if (not re.fullmatch(r"C[1-9][0-9]*", name) or int(name[1:]) <= 370
                or bits not in ("8", "16") or recipe not in ROUTES
                or size not in LENGTHS or size in groups[key]):
            raise ValueError(f"Invalid or duplicate WARP timing for {key} at {size}")
        if (any(row[k] != v for k, v in WORKLOAD.items())
                or (row["job_sha256"], ms(row, "stock_ms")) != reference[size]
                or row["warm_pdb_match"] != "yes" or row["redos"] != "0"):
            raise ValueError(f"Unexpected workload, input or retry for {key} at {size}")
        revision = row["sha"], row["commit_time_utc"]
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        for field in ("commit_time_utc", "measurement_start_utc"):
            if datetime.strptime(row[field], fmt).strftime(fmt) != row[field]:
                raise ValueError(f"Invalid {field} at {key} {size}")
        if (not re.fullmatch(r"[a-f0-9]{40}", row["sha"])
                or revisions.setdefault(name, revision) != revision
                or binaries.setdefault(key, row["binary_sha256"]) != row["binary_sha256"]
                or not all(re.fullmatch(r"[a-f0-9]{64}", row[k])
                           for k in ("job_sha256", "binary_sha256", "log_sha256"))
                or row["log_sha256"] in logs):
            raise ValueError(f"Mixed revision, binary or reused log for {key} at {size}")
        logs.add(row["log_sha256"])
        ms(row, "call_1_ms")
        warm = (ms(row, "call_2_ms") + ms(row, "call_3_ms")) / 2
        ratio = reference[size][1] / warm
        if (abs(warm - ms(row, "warm_ms")) > 1e-6
                or not math.isclose(ms(row, "speedup"), ratio, rel_tol=0, abs_tol=1e-8)):
            raise ValueError(f"Incorrect WARP warm timing or speedup at {key} {size}")
        groups[key][size] = ratio

    if not groups:
        raise ValueError(f"Empty {FILE}")
    for (name, bits, recipe), ratios in groups.items():
        if set(ratios) != set(LENGTHS):
            raise ValueError(f"Missing lengths for {name} {bits}-bit {recipe}")
        sha, time = revisions[name]
        result[ROUTES[recipe]].append(dict(time=time, commit=sha[:8], name=name,
                                           precision=bits + "-bit",
                                           speedup=geometric_mean(ratios[n] for n in LENGTHS)))
    for points in result.values():
        points.sort(key=lambda p: (p["time"], int(p["precision"][:-4])))
    return result
