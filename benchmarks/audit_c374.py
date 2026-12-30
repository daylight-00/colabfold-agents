"""Verify the 16-bit sparse schedule and keep the selected extra seeds out of panel means."""

from decimal import Decimal
import math
from statistics import fmean, stdev

if __package__:
    from . import audit_c373 as repair
else:
    import audit_c373 as repair

panel = repair.panel
PREFIX = "ob0-c374-spatt16"
DENSE = "16bit_dense"
OWN = repair.REPAIR
SCHEDULE = "16bit_spatt_pr1607_mode3_OWN3"
ARMS = (DENSE, OWN, SCHEDULE)
FIRST = tuple(range(2321, 2337))
LAST = tuple(range(2341, 2373))
EXTRA = {"8fxv": {"A-B"}, "8iqa": {"A-B"}, "8sao": {"A-C"}}


def check_bonds(root, targets):
    rows = panel.read(root, "bonds", ("target",), prefix=PREFIX)
    panel.require(set(rows) == {(t,) for t in targets}, "incomplete C374 bond table")
    flagged = {}
    for (t,), r in rows.items():
        count, sd = int(r["schedule_flagged"]), float(r["schedule_sd_angstrom"])
        panel.require(int(r["poses_per_arm"]) == 60 and 0 <= count <= 60
                      and math.isfinite(sd) and sd >= 0, f"invalid bond values for {t}")
        if count:
            flagged[t] = count
    panel.require(flagged == {"8oja": 3, "8q1k": 1}, "wrong C374 bond counts")


def shares(poses, targets):
    """Differences in percentage points. The unit of resampling is a whole target."""
    rows = []
    pairs = [(DENSE, OWN), ("16bit_spatt", OWN), (DENSE, SCHEDULE), (OWN, SCHEDULE)]
    for choice in panel.SELECTIONS:
        rates = {arm: [panel.summarize(poses, arm, t, choice, repair.SEEDS).share for t in targets]
                 for arm in (DENSE, "16bit_spatt", OWN, SCHEDULE)}
        for control, test in pairs:
            delta = [y - x for x, y in zip(rates[control], rates[test])]
            low, high = panel.interval(delta)
            rows.append(dict(selection=choice, control=control, candidate=test,
                             targets=len(targets), seeds=len(repair.SEEDS),
                             control_pct=100 * fmean(rates[control]), candidate_pct=100 * fmean(rates[test]),
                             change_pp=100 * fmean(delta), lower_95_pp=100 * low, upper_95_pp=100 * high))
    return rows


def counts(poses, arm, t, seeds):
    """Each follow-up target has a single interface. Count one hit at most per seed."""
    means = panel.summarize(poses, arm, t, "all_five", seeds).means
    ranked = panel.summarize(poses, arm, t, "rank_selected", seeds).means
    scores = [[poses[arm, t, seed, i][next(iter(EXTRA[t]))][1] for i in panel.SAMPLES]
              for seed in seeds]
    threshold = Decimal("0.23")
    return dict(mean_dockq=fmean(means), ranked_mean_dockq=fmean(ranked),
                seeds_any=sum(max(v) >= threshold for v in scores),
                seeds_ranked=sum(x >= threshold for x in ranked),
                samples_acceptable=sum(x >= threshold for v in scores for x in v))


def followup(root, poses, interfaces):
    panel.require(all(interfaces.get(t) == v for t, v in EXTRA.items()), "follow-up interface mismatch")
    groups = [("screen", FIRST, EXTRA), ("confirmation", LAST, {"8fxv": EXTRA["8fxv"]})]
    all_poses = dict(poses)
    for stage, seeds, subset in groups:
        data, _ = panel.samples(root, stage, ARMS, seeds, prefix=PREFIX, subset=subset)
        panel.require(not data.keys() & all_poses.keys(), "reused follow-up seeds")
        all_poses.update(data)
    rows = []
    for stage, seeds, subset in [("original", repair.SEEDS, EXTRA)] + groups:
        batches = [(stage, seeds)]
        if stage == "screen":
            batches.append(("through_screen", repair.SEEDS + FIRST))
        if stage == "confirmation":
            batches.append(("through_confirmation", repair.SEEDS + FIRST + LAST))
        for t in sorted(subset):
            for which, group in batches:
                control = panel.summarize(all_poses, OWN, t, "all_five", group).means
                for arm in ARMS:
                    values = panel.summarize(all_poses, arm, t, "all_five", group).means
                    delta = [float(y - x) for x, y in zip(control, values)]
                    rows.append(dict(stage=which, target=t, arm=arm, seeds=len(group),
                                     samples=len(group) * len(panel.SAMPLES),
                                     **counts(all_poses, arm, t, group),
                                     change_from_c373=fmean(delta),
                                     se_of_change=stdev(delta) / math.sqrt(len(group))))
    return rows


def comparisons(root):
    poses, interfaces = repair.load_panel(root)
    current, extra = panel.samples(root, "samples", (SCHEDULE,), repair.SEEDS, prefix=PREFIX)
    panel.require(interfaces == extra, "C374 sample grid mismatch")
    targets = sorted(interfaces)
    check_bonds(root, targets)
    poses.update(current)
    tables = repair.compare(poses, interfaces, SCHEDULE, (DENSE, OWN))
    tables["shares"] = shares(poses, targets)
    tables["followup"] = followup(root, poses, interfaces)
    return tables


def audit(root=panel.ROOT):
    repair.validate(root, PREFIX, comparisons(root))


if __name__ == "__main__":
    audit()
    print("Verified C374 scores, bond counts, paired intervals and separate follow-up seeds.")
