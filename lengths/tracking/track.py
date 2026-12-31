"""Recompute OpenBind-0 length checks from warm calls, using the standard library."""
import argparse
import csv
import io
import re
import statistics as st
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "c234"
GRID = tuple(range(200, 1401, 200))
STRESS = (2048, 4096)
MODES = (8, 16)
STOCK = "28175e1d780f023daffaee7b6ae2b880ef017560"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Invalid header in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Bad column count in {path.name} at line {reader.line_num}")
            yield row


def write(path, rows, check):
    out = io.StringIO()
    w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = out.getvalue().encode()
    if check:
        if path.read_bytes() != data:
            raise ValueError(f"Recompute {path.name} from the recorded calls")
    else:
        path.write_bytes(data)


def positive(text):
    v = Decimal(text)
    if not v.is_finite() or v <= 0:
        raise ValueError(f"Invalid time {text!r}")
    return v


def check_hash(s, length=64):
    if not re.fullmatch("[0-9a-f]{" + str(length) + "}", s):
        raise ValueError(f"Invalid digest {s!r}")


def put(group, key, calls):
    if key in group:
        raise ValueError(f"Duplicate timing for {key}")
    if set(calls) != {1, 2, 3}:
        raise ValueError(f"Expected three calls for {key}")
    group[key] = (calls[2] + calls[3]) / 2


def history():
    # Use the original raw data. C233 and C234 ran two processes per
    # precision at the random lengths and one process at every standard length.
    grid = {}
    stock = {}
    revisions = {}
    for tag, filename in (("C233", "bench7-parent.csv"), ("C234", "bench7.csv")):
        calls = {}
        for r in read(ORIGINAL / filename):
            if r["model"] != "openbind0" or tuple(int(r[k]) for k in
                    ("recycles", "samples", "steps", "seed")) != (10, 5, 200, 1):
                raise ValueError("Historical workload changed")
            base = r["commit"] == STOCK
            bits = 0 if base else int(r["precision"])
            n = int(r["tokens"])
            i = int(r["call"])
            if i == 4 and base and r["in_warm_mean"] == "0":
                continue
            if (i in (2, 3)) != (r["in_warm_mean"] == "1"):
                raise ValueError(f"Warm call mismatch at {tag} {n}")
            if not base:
                if r["approx"] != "2" or bits not in MODES:
                    raise ValueError("Historical precision or level changed")
                if revisions.setdefault(tag, r["commit"]) != r["commit"]:
                    raise ValueError("Multiple commits for one checkpoint")
            key = (bits, n)
            if i in calls.setdefault(key, {}):
                raise ValueError(f"Duplicate call at {tag} {n}")
            calls[key][i] = positive(r["total_ms"])
        for (bits, n), rows in calls.items():
            t = {}
            put(t, n, rows)
            if bits == 0:
                if stock.setdefault(n, t[n]) != t[n]:
                    raise ValueError(f"Stock disagreement at {n}")
            else:
                grid[tag, bits, n] = t[n]
    sizes = tuple(int(r["tokens"]) for r in read(ORIGINAL / "draw.csv") if r["panel"] == "range")
    if len(sizes) != 7 or len(set(sizes)) != 7 or set(sizes) & set(GRID):
        raise ValueError("Invalid panel of random lengths")
    hashes = {int(r["tokens"]): r["json"] for r in read(ORIGINAL / "inputs.csv")}
    raw = defaultdict(dict)
    for r in read(ORIGINAL / "calls.csv"):
        if r["panel"] != "range":
            continue
        i = int(r["call"])
        n = int(r["tokens"])
        bits = 0 if r["mode"] == "stock" else {"8a2": 8, "16a2": 16}[r["mode"]]
        if (i in (2, 3)) != (r["warm"] == "1") or int(r["retry"]) != 0:
            raise ValueError("Invalid historical run")
        key = r["arm"], bits, n, r["process"]
        if i in raw[key]:
            raise ValueError(f"Duplicate call for {key}")
        raw[key][i] = positive(r["total_ms"])
    processes = {}
    for key, calls in raw.items():
        put(processes, key, calls)
    random = {}
    for tag, bits in [(STOCK[:8], 0)] + [(t, b) for t in revisions for b in MODES]:
        for n in sizes:
            ms = [v for k, v in processes.items() if k[:3] == (tag, bits, n)]
            if len(ms) != (2 if bits else 1):
                raise ValueError(f"Missing historical process at {tag} {bits} {n}")
            if bits:
                random[tag, bits, n] = st.mean(ms)
            else:
                stock[n] = ms[0]
    if len(processes) != 63 or set(stock) != set(GRID + sizes) or len(grid) != 28:
        raise ValueError("Historical coverage changed")
    return revisions, stock, {"standard": grid, "random": random, "long": {}}, sizes, hashes


def compute(extra):
    revisions, stock, panels, sizes, hashes = history()
    refs = {"standard": GRID, "random": sizes, "long": STRESS}
    # The C364 export includes input checksums for both panels, independently
    # of its sparse attention measurements. Use just those checksums here.
    for r in read(ROOT.parent / "c364" / "timings.csv"):
        n = int(r["tokens"])
        if hashes.setdefault(n, r["job_sha256"]) != r["job_sha256"] or stock[n] != positive(r["stock_ms"]):
            raise ValueError(f"Stock or input changed at {n}")
    remaining = {(name, n) for name, sizes in refs.items() for n in sizes}
    for r in read(ROOT / "inputs.csv"):
        n, digest = int(r["tokens"]), r["job_sha256"]
        check_hash(digest)
        key = r["panel"], n
        if key not in remaining or r["msa_rows"] != "1024":
            raise ValueError(f"Unexpected input {key}")
        remaining.remove(key)
        if hashes.setdefault(n, digest) != digest:
            raise ValueError(f"Input no longer matches the earlier panel at {n}")
    if remaining:
        raise ValueError(f"Missing inputs {sorted(remaining)}")
    seen_log = set()
    binaries = {}
    for r in extra:
        tag, sha = r["release"], r["sha"]
        n, bits, name = int(r["tokens"]), int(r["precision_bits"]), r["panel"]
        if not re.fullmatch("C[1-9][0-9]*", tag) or bits not in MODES or n not in refs[name]:
            raise ValueError(f"Unexpected cell {tag} {name} {bits} {n}")
        check_hash(sha, 40)
        if revisions.setdefault(tag, sha) != sha:
            raise ValueError(f"Two commits labeled {tag}")
        if tuple(int(r[k]) for k in ("recycles", "samples", "steps", "seed", "level", "sampled_msa_rows")) != (10, 5, 200, 1, 2, 1024):
            raise ValueError(f"Workload mismatch at {tag} {n}")
        if r["setting"] != "dense" or r["device"] != "H100 SXM" or int(r["identical_files_per_call"]) != 19:
            raise ValueError(f"Run settings or outputs differ at {tag} {n}")
        for name_hash in ("job_sha256", "binary_sha256", "log_sha256", "ranked_pdb_sha256"):
            check_hash(r[name_hash])
        if hashes[n] != r["job_sha256"]:
            raise ValueError(f"Changed input at {n}")
        if binaries.setdefault(tag, r["binary_sha256"]) != r["binary_sha256"]:
            raise ValueError(f"Different executables at {tag}")
        if r["log_sha256"] in seen_log:
            raise ValueError("A log cannot supply two measurements")
        seen_log.add(r["log_sha256"])
        for phase in ("trunk_ms", "diffusion_ms", "confidence_ms"):
            if positive(r[phase]) > positive(r["warm_ms"]):
                raise ValueError(f"Bad stage time for {phase} at {tag} {n}")
        key = tag, bits, n
        put(panels[name], key, {i: positive(r[f"call{i}_ms"]) for i in (1, 2, 3)})
        if panels[name][key] != positive(r["warm_ms"]):
            raise ValueError(f"Expected the mean of calls 2 and 3 at {key}")
    for name, records in panels.items():
        for t, _, n in records:
            if any((t, bits, n) not in records for bits in MODES):
                raise ValueError(f"Missing other precision for {t} {name} {n}")
    summary, detail = [], []
    for tag in sorted(revisions, key=lambda t: int(t[1:])):
        for bits in MODES:
            ratios = {}
            for name in ("standard", "random", "long"):
                group = {n: v for (t, b, n), v in panels[name].items() if t == tag and b == bits}
                if not group:
                    continue
                if set(group) != set(refs[name]):
                    raise ValueError(f"Incomplete {name} panel for {tag} at {bits} bits")
                if name != "long":
                    ratios[name] = st.geometric_mean(stock[n] / group[n] for n in refs[name])
                for n in refs[name]:
                    ms = group[n]
                    detail.append(dict(release=tag, sha=revisions[tag], precision_bits=bits,
                                       panel=name, tokens=n, warm_ms=format(ms, "f"),
                                       stock_ms=str(stock.get(n, "")),
                                       speedup=f"{stock[n] / ms:.9f}" if n in stock else "",
                                       job_sha256=hashes[n]))
            if ratios:
                if len(ratios) != 2:
                    raise ValueError(f"Missing comparison panel for {tag} {bits}")
                a, z = ratios["standard"], ratios["random"]
                summary.append(dict(release=tag, sha=revisions[tag], precision_bits=bits,
                                    standard_speedup=f"{a:.9f}", random_speedup=f"{z:.9f}",
                                    random_vs_standard_pct=f"{100 * (z / a - 1):.6f}"))
    return summary, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check existing CSVs without writing")
    args = parser.parse_args()
    summary, detail = compute(read(ROOT / "calls.csv"))
    write(ROOT / "summary.csv", summary, args.check)
    write(ROOT / "by-length.csv", detail, args.check)
    for r in summary:
        print(r["release"], r["precision_bits"], r["standard_speedup"], r["random_speedup"])


if __name__ == "__main__":
    main()
