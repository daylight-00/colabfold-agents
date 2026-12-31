"""Check the 16-bit sparse repair against dense and the preceding sparse setting."""

import csv
import math
from statistics import fmean, stdev

if __package__:
    from . import audit_c370 as panel
else:
    import audit_c370 as panel

PREFIX = "ob0-c373-spatt16"
SEEDS = panel.SEEDS + panel.SHARED
REPAIR = "16bit_spatt_OWN3"


def check_bonds(root, targets):
    """Sum the number of flagged predictions from every target, including zeros."""
    counts = panel.read(root, "bonds", ("target",), prefix=PREFIX)
    panel.require(set(counts) == {(t,) for t in targets}, "wrong target list in bond counts")
    totals = []
    for arm in ("dense", "spatt", "own"):
        by_target = {}
        for target in targets:
            row = counts[target,]
            value = int(row[arm + "_flagged"])
            sd = float(row[arm + "_sd_angstrom"])
            panel.require(int(row["poses_per_arm"]) == 60 and 0 <= value <= 60
                          and math.isfinite(sd) and sd >= 0, f"invalid bond row for {target}")
            if value:
                by_target[target] = value
        totals.append(by_target)
    panel.require(totals == [{"8oja": 4}, {"8oja": 6, "8q1k": 1, "8v52": 10}, {"8oja": 4}],
                  "bond counts differ from the published panel")


def load_panel(root):
    base = [f"{b}bit_{m}" for b in panel.BITS for m in panel.MODES]
    first, interfaces = panel.samples(root, "dockq", base, panel.SEEDS)
    shared = ("8bit_toma", "16bit_dense", "16bit_spatt", "16bit_toma")
    second, pairs = panel.samples(root, "dockq-paired", shared, panel.SHARED)
    candidate, current = panel.samples(root, "samples", (REPAIR,), SEEDS, prefix=PREFIX)
    panel.require(interfaces == pairs == current, "inconsistent targets or interfaces")
    targets = sorted(interfaces)
    check_bonds(root, targets)
    return first | second | candidate, interfaces


def comparisons(root):
    poses, interfaces = load_panel(root)
    return compare(poses, interfaces, REPAIR, ("16bit_dense", "16bit_spatt"))


def compare(poses, interfaces, candidate, controls):
    """Give each target one vote in the matched 23-complex development panel."""
    targets = sorted(interfaces)
    by_target, summary = [], []
    for selection in panel.SELECTIONS:
        for control in controls:
            fields = dict(selection=selection, control=control, candidate=candidate)
            data = {arm: {t: panel.summarize(poses, arm, t, selection, SEEDS) for t in targets}
                    for arm in (control, candidate)}
            changes = []
            for target in targets:
                a, b = (data[arm][target] for arm in (control, candidate))
                delta = [float(y - x) for x, y in zip(a.means, b.means)]
                changes.append(delta)
                by_target.append(dict(**fields, target=target, interfaces=len(interfaces[target]),
                                      seeds=len(SEEDS), control_mean=fmean(a.means), candidate_mean=fmean(b.means),
                                      change=fmean(delta), seeds_lower=sum(x < 0 for x in delta),
                                      seeds_higher=sum(x > 0 for x in delta)))
            means = list(map(fmean, changes))
            low, high = panel.interval(means)
            n = len(panel.SAMPLES) if selection == "all_five" else 1
            row = dict(**fields, targets=len(targets), interfaces=sum(map(len, interfaces.values())),
                       seeds=len(SEEDS), poses_per_arm=n * len(targets) * len(SEEDS),
                       change=fmean(means), lower_95=low, upper_95=high,
                       se_across_seeds=stdev(map(fmean, zip(*changes))) / math.sqrt(len(SEEDS)))
            for name, arm in (("control", control), ("candidate", candidate)):
                values = list(data[arm].values())
                row[name + "_mean"] = fmean(fmean(t.means) for t in values)
                row[name + "_acceptable_share"] = fmean(t.share for t in values)
                row[name + "_interchain"] = sum(t.inter for t in values)
                row[name + "_intrachain"] = sum(t.intra for t in values)
            summary.append(row)
    return {"targets": by_target, "summary": summary}


def audit(root=panel.ROOT):
    validate(root, PREFIX, comparisons(root))


def validate(root, prefix, tables):
    for suffix, computed in tables.items():
        with (root / f"{prefix}-{suffix}.csv").open(newline="") as f:
            table = csv.DictReader(f)
            panel.require(table.fieldnames == list(computed[0]), f"unexpected {suffix} columns")
            expected = list(table)
        panel.require(len(expected) == len(computed), f"wrong number of {suffix} rows")
        for i, (a, b) in enumerate(zip(computed, expected), start=2):
            for key, value in a.items():
                text = f"{value:.8f}" if isinstance(value, float) else str(value)
                panel.require(text == b[key], f"{suffix} row {i} differs at {key}")


if __name__ == "__main__":
    audit()
    print("Verified 23 bond counts per setting, 92 target comparisons and four paired intervals.")