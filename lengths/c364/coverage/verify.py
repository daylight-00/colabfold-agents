"""Recompute the GH200 and SXM length and memory checks with the Python standard library."""
import csv
import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
DIGEST = re.compile("[a-f0-9]{64}")
BANDS = {n for n in range(577, 961) if 49 <= (n - 1) % 64 + 1 <= 64}
LENGTHS = {600, 640, 700, 832, 896, 960, 1000, 1400}


def read(name, count):
    with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == count and all(None not in r and None not in r.values() for r in rows)
    return rows


def dispatch():
    standard = set(range(200, 1401, 200))
    assert len(BANDS) == 96 and not BANDS & standard
    before, after = read("dispatch", 104), read("coverage", 25)
    data = {}
    for row in before + after:
        n = int(row["tokens"])
        assert 64 * (int(row["tiles"]) - 1) + int(row["tail"]) == n
        assert 1 <= int(row["tail"]) <= 64
        if row["sparse"]:
            assert int(row["sparse"]) + int(row["dense"]) == (216 if row["bits"] == "8" else 208)
        else:
            assert not row["dense"]
    for row in before:
        b, n = int(row["bits"]), int(row["tokens"])
        assert (b, n) not in data and b in (8, 16)
        data[b, n] = row
        if b == 16:
            assert (row["attention"] == "streamRows16_4x2K") == (n in BANDS)
            assert (int(row["sparse"] or 0) > 0) == (n not in BANDS)
        else:
            assert (int(row["sparse"] or 0) > 0) == (n >= 769)
    lens = {n for b, n in data if b == 16}
    assert lens == {n for b, n in data if b == 8}
    assert len(lens) == 52 and standard & lens == {1400}
    assert Counter((n + 63) // 64 for n in lens) == {i: 4 for i in range(10, 23)}
    alt = {int(r["tokens"]) for r in after}
    assert len(alt) == 25 and alt <= BANDS and len(alt & lens) == 6
    assert all((r["bits"], r["attention"], r["sparse"], r["dense"])
               == ("16", "streamRows16_4x4K", "200", "8") for r in after)
    print("52 lengths at both precisions, 25 extra dispatch checks, 96 lengths covered by the rule")


def timing():
    rows, summaries = read("warm-calls", 126), read("warm-summary", 21)
    indexed = {}
    for r in rows:
        n, setting = int(r["tokens"]), r["setting"]
        assert n in LENGTHS and DIGEST.fullmatch(r["summary_sha256"])
        assert re.fullmatch("[a-f0-9]{8}", r["output_prefix"])
        parts = [float(r[k + "_ms"]) for k in ("trunk", "diffusion", "confidence", "total")]
        assert all(math.isfinite(x) and x > 0 for x in parts)
        assert abs(parts[-1] - sum(parts[:3])) < 12
        expected = (("w1261", "8") if n in {600, 1000, 1400} else
                    ("w1264", "16") if n in {640, 700} else ("w1259", "16"))
        assert (r["source"], r["bits"]) == expected
        indexed.setdefault((n, setting), []).append(r)
    want = {(n, setting) for n in LENGTHS for setting in
            (("default", "pregwin4") if n in {600, 1000, 1400} else
             ("default", "dense", "hole16v2" if n < 800 else "hole16"))}
    assert set(indexed) == want == {(int(r["tokens"]), r["setting"]) for r in summaries}
    for case in indexed.values():
        case.sort(key=lambda r: (r["trial"], r["warm_call"]))
        assert [(int(x["trial"]), int(x["warm_call"])) for x in case] == [
            (j, k) for j in range(1, 4) for k in (2, 3)]
        assert len({r["output_prefix"] for r in case}) == 1
        assert len({r["summary_sha256"] for r in case}) == 1

    def fields(group, name):
        return [float(x[name + "_ms"]) for x in group]

    def saving(a, b, stat=mean):
        return 100 * (1 - stat(a) / stat(b))

    for row in sorted(summaries, key=lambda r: int(r["tokens"])):
        n, setting = int(row["tokens"]), row["setting"]
        case, base = indexed[n, setting], indexed[n, "default"]
        assert row["calls"] == "6" and row["bits"] == case[0]["bits"] and row["source"] == case[0]["source"]
        t, d = fields(case, "total"), fields(base, "total")
        tr, tr0 = fields(case, "trunk"), fields(base, "trunk")
        same = case[0]["output_prefix"] == base[0]["output_prefix"]
        assert int(row["identical_prefix"]) == int(same)
        checks = dict(mean_ms=mean(t), median_ms=median(t), fastest_ms=min(t), slowest_ms=max(t),
                      trunk_mean=mean(tr), diff_mean=mean(fields(case, "diffusion")),
                      savings_mean=saving(t, d), savings_median=saving(t, d, median),
                      savings_trunk=saving(tr, tr0), savings_call2=saving(t[::2], d[::2]),
                      savings_call3=saving(t[1::2], d[1::2]))
        for key, val in checks.items():
            assert abs(float(row[key]) - val) < .000051, (n, setting, key)
        if setting.startswith("hole"):
            assert not same and max(t) < min(d)
            print(f"{n:4d} tokens  {mean(d):.2f} -> {mean(t):.2f} ms  {saving(t,d):.2f}% saved")
        if setting == "pregwin4":
            assert same and abs(saving(t[1::2], d[1::2])) < .25


def memory():
    runs = read("window-runs", 8)
    samples = read("window-traces", 280)
    files = read("window-fingerprints", 152)
    ref, seen = None, set()
    for row in runs:
        levels = int(row["levels"])
        instrumented = int(row["instrumented"])
        call = int(row["call"])
        key = levels, instrumented, call
        assert key not in seen and levels in (4, 200) and call in (1, 2) and instrumented in (0, 1)
        seen.add(key)
        assert (row["tokens"], row["bits"], row["seed"]) == ("1838", "8", "411")
        assert all(DIGEST.fullmatch(row[k]) for k in ("log_sha256", "trace_sha256"))
        assert row["source"] == ("w1255" if levels == 200 and not instrumented else "w1260")
        assert abs(float(row["total_ms"]) - sum(float(row[k + "_ms"]) for k in
                   ("trunk", "diffusion", "confidence"))) < 15
        keys = ["source", "instrumented", "levels"]
        seq = [s for s in samples if all(s[k] == row[k] for k in keys)]
        assert [int(s["index"]) for s in seq] == list(range(int(row["readings"])))
        vals = [int(s["used_MiB"]) for s in seq]
        assert 0 < min(vals) <= max(vals) <= 97871
        assert max(vals) == int(row["peak_card_MiB"])
        if instrumented:
            assert float(row["preparation_GB"]) == (2.391 if levels == 4 else 82.055)
            assert float(row["gN_GB"]) == (1.08 if levels == 4 else 54.2)
            assert float(row["gR_GB"]) == (0.54 if levels == 4 else 27.1)
        else:
            assert max(vals) == (16932 if levels == 4 else 93512)
        outputs = {int(s["file_index"]): s["md5_prefix"] for s in files
                   if all(s[k] == row[k] for k in keys + ["call"])}
        assert sorted(outputs) == list(range(19)) and row["output_prefixes_per_call"] == "19"
        assert all(re.fullmatch("[0-9a-f]{8}", val) for val in outputs.values())
        if ref is None:
            ref = outputs
        assert ref == outputs
    print(f"Whole-card peak fell by {(93512-16932)/1024:.2f} GiB. All output prefixes agree.")


def sxm():
    rows = read("sxm", 21)
    base = "72aea288ca112902524664b686f7ef9a23f6278902f6df15c2e78ffb5d6f373a"
    screen = "70e56fc04d005ec33811e8b6b050e5f37fb24aa8c7eb0ec65afa588aeced4380"
    table = {}
    for r in rows:
        test, b, n, arm = r["test"], int(r["bits"]), int(r["tokens"]), r["arm"]
        assert (test, b, n, arm) not in table
        table[test, b, n, arm] = r
        assert r["calls"] == "2" and r["reported_repeat"] == "1"
        assert r["binary_sha256"] == (base if arm in {"c365", "win4"} else screen)
        a, d = r["trunk_ms"], r["diffusion_ms"]
        if test == "route":
            assert not d and a and re.fullmatch("[a-f0-9]{12}", r["output_prefix"])
        else:
            assert not a and d and not r["output_prefix"]
            assert r["reported_match"] == "1"
        assert 0 < float(a or d) < float(r["mean_ms"]) < 9000

    def delta(a, b):
        return round((float(a["mean_ms"]) / float(b["mean_ms"]) - 1) * 100, 2)

    for n, pct in [(767, -3.28), (891, -7.96), (1000, -0.20)]:
        ref, off, on = [table["route", 16, n, s] for s in ("c365", "off", "hole16v2")]
        for row in ref, off, on:
            same = (row["output_prefix"] == ref["output_prefix"])
            assert int(same) == int(row["reported_match"]) == int(row is not on or n == 1000)
        assert abs(delta(off, ref)) < 0.1 and delta(on, ref) == pct
        assert (n in BANDS) == (n != 1000)
    for b, expected in [(8, [0.46, 0.23, 0.33]), (16, [0.46, 0.11, -0.01])]:
        for n, pct in zip((600, 1000, 1400), expected):
            assert delta(table["window", b, n, "win4"], table["window", b, n, "c365"]) == pct
    print("H100 SXM matches the route effect at 767 and 891. All six window checks match outputs.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the checks execute.")
    dispatch()
    timing()
    memory()
    sxm()


if __name__ == "__main__":
    main()
