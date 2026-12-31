"""Reproduce the C370 target means and paired intervals from the published sample scores."""

import csv
from collections import defaultdict, namedtuple
from decimal import Decimal, InvalidOperation
from itertools import product
import math
from pathlib import Path
import random
from statistics import fmean, stdev
import sys


ROOT = Path(__file__).resolve().parent
BITS = ("8", "16")
SEEDS = tuple(range(2221, 2227))
SHARED = tuple(range(2261, 2267))
EXTRA = tuple(range(2241, 2247)) + SHARED
SAMPLES = range(5)
MODES = ("dense", "spatt", "toma")
SELECTIONS = ("all_five", "rank_selected")
Pose = namedtuple("Pose", "rank selected inter intra")
Target = namedtuple("Target", "means share inter intra")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(root, suffix, fields, *, prefix="ob0-c370"):
    rows = {}
    with (root / f"{prefix}-{suffix}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[field] for field in fields)
            require(key not in rows, f"duplicate {key}")
            rows[key] = row
    return rows


def check(row, key, **values):
    for field, value in values.items():
        # Both tables report eight decimal places.
        got = float(row[field])
        tolerance = 0 if isinstance(value, int) else 5.001e-9
        require(abs(got - value) <= tolerance, f"{key} {field}: got {got}, expected {value}")


def samples(root, name, expected, seeds, *, prefix="ob0-c370", subset=None):
    rows = read(root, name, ("series", "target", "seed", "sample", "interface"), prefix=prefix)
    poses = defaultdict(dict)
    interfaces = defaultdict(set)
    for (series, target, seed, sample, interface), row in rows.items():
        key = (series, target, int(seed), int(sample))
        flags = (row["selected"], row["overlap_between_chains"], row["overlap_inside_chain"])
        rank = float(row["ranking_score"])
        score = Decimal(row["dockq"])
        require(math.isfinite(rank) and all(v in ("0", "1") for v in flags), f"invalid pose {key}")
        require(0 <= score <= 1 and interface not in poses[key], f"invalid score {key} {interface}")
        poses[key][interface] = (Pose(rank, *map(int, flags)), score)
        interfaces[target].add(interface)

    if subset is None:
        require(len(interfaces) == 23 and sum(map(len, interfaces.values())) == 45, "wrong panel")
    else:
        require(interfaces == subset, "incorrect follow-up target or interface")
    require(poses.keys() == set(product(expected, interfaces, seeds, SAMPLES)), f"wrong sample grid in {name}")
    for key, scores in poses.items():
        require(scores.keys() == interfaces[key[1]], f"missing interface at {key}")
        require(len({pose for pose, _ in scores.values()}) == 1, f"inconsistent pose metadata at {key}")
    return poses, interfaces


def summarize(poses, series, target, selection, seeds):
    means, shares, inter, intra = [], [], 0, 0
    for seed in seeds:
        group = [poses[series, target, seed, i] for i in SAMPLES]
        # Ranking and overlap flags are repeated for each interface. Count each pose once.
        metadata = [next(iter(p.values()))[0] for p in group]
        chosen = [i for i, pose in enumerate(metadata) if pose.selected]
        require(len(chosen) == 1 and metadata[chosen[0]].rank == max(p.rank for p in metadata),
                f"wrong selection at {series} {target} {seed}")
        indices = chosen if selection == "rank_selected" else SAMPLES
        scores = [score for i in indices for _, score in group[i].values()]
        means.append(sum(scores) / len(scores))
        shares.append(fmean(x >= Decimal("0.23") for x in scores))
        inter += sum(metadata[i].inter for i in indices)
        intra += sum(metadata[i].intra for i in indices)
    return Target(means, fmean(shares), inter, intra)


def interval(changes):
    rng = random.Random(136)
    n = len(changes)
    means = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(100_000))
    return means[2499], means[97499]  # 2,500th and 97,500th ordered means


def check_panel(row, label, data, names, changes):
    _, selection, control, candidate, _ = label
    for arm, prefix in ((control, "dense"), (candidate, "candidate")):
        scores, shares, inter, intra = zip(*(data[arm][t] for t in names))
        values = {
            prefix + "_mean": fmean(map(fmean, scores)),
            prefix + "_acceptable_share": fmean(shares),
            prefix + "_interchain": sum(inter),
            prefix + "_intrachain": sum(intra),
        }
        check(row, label, **values)
    # Rows are targets, columns are paired seeds. Resample rows for the interval.
    paired = [changes[t] for t in names]
    deltas = list(map(fmean, paired))
    low, high = interval(deltas)
    n = len(SAMPLES) if selection == "all_five" else 1
    count = len(paired[0])
    check(row, label, targets=len(names), seeds=count, poses_per_arm=len(names) * count * n,
          change=fmean(deltas), lower_95=low, upper_95=high,
          se_across_seeds=stdev(map(fmean, zip(*paired))) / math.sqrt(count))


def audit(root=ROOT):
    series = [f"{bits}bit_{mode}" for bits, mode in product(BITS, MODES)]
    poses, interfaces = samples(root, "dockq", series, SEEDS)
    extra, panel = samples(root, "dockq-extra", ("8bit_dense", "8bit_spatt"), EXTRA)
    require(panel == interfaces, "extra seeds have different targets or interfaces")
    poses.update(extra)
    remaining = ("8bit_toma", "16bit_dense", "16bit_spatt", "16bit_toma")
    paired, panel = samples(root, "dockq-paired", remaining, SHARED)
    require(panel == interfaces, "paired seeds have different targets or interfaces")
    poses.update(paired)
    for table in ("dockq", "current"):
        check_tables(root, table, poses, interfaces)


def check_tables(root, table, poses, interfaces):
    targets = sorted(interfaces)
    fields = ("precision_bits", "selection", "control", "candidate")
    by_target = read(root, table + "-targets", (*fields, "target"))
    summary = read(root, table + "-summary", (*fields, "panel"))
    for bits, selection in product(BITS, SELECTIONS):
        for mode in ("spatt", "toma"):
            seeds = SEEDS
            if table == "current":
                # The two 8-bit comparisons share the 2261–2266 dense control.
                seeds += EXTRA if (bits, mode) == ("8", "spatt") else SHARED
            data = {arm: {t: summarize(poses, f"{bits}bit_{arm}", t, selection, seeds) for t in targets}
                    for arm in ("dense", mode)}
            key = (bits, selection, "dense", mode)
            changes = {}
            for t in targets:
                a, b = data["dense"][t].means, data[mode][t].means
                changes[t] = [float(y - x) for x, y in zip(a, b)]
                row = by_target.pop((*key, t))
                if table == "current":
                    check(row, (*key, t), seeds=len(seeds))
                check(row, (*key, t), interfaces=len(interfaces[t]),
                      dense_mean=fmean(a), candidate_mean=fmean(b), change=fmean(changes[t]),
                      seeds_lower=sum(x < 0 for x in changes[t]), seeds_higher=sum(x > 0 for x in changes[t]))

            # Compare all recorded samples even when reporting only the top-ranked ones.
            panels = {"all": targets}
            if mode == "toma":
                panels["changed"] = [t for t in targets if any(
                    poses[f"{bits}bit_dense", t, z, i] != poses[f"{bits}bit_toma", t, z, i]
                    for z, i in product(seeds, SAMPLES))]
                require(len(panels["changed"]) == 18, f"{bits}-bit: expected 18 changed targets")
            for panel, names in panels.items():
                label = (*key, panel)
                row = summary.pop(label)
                check(row, label, interfaces=sum(len(interfaces[t]) for t in names))
                check_panel(row, label, data, names, changes)
    require(not by_target and not summary, "unexpected rows in C370 tables")


if __name__ == "__main__":
    try:
        audit()
    except (OSError, ValueError, KeyError, TypeError, csv.Error, InvalidOperation) as exc:
        sys.exit(f"audit failed: {exc}")
    print("C370: original and current tables agree with the sample scores (184 target rows and 12 intervals each)")
