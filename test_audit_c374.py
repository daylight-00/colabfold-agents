"""Checks for sparse settings, success per seed and the separate follow-up cohorts."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks import audit_c374 as check


class SparseSchedule(unittest.TestCase):
    def test_published_values(self):
        check.audit()

    def test_success_counts_use_the_declared_selection(self):
        base, interfaces = check.repair.load_panel(check.panel.ROOT)
        extra, _ = check.panel.samples(check.panel.ROOT, "samples", (check.SCHEDULE,),
                                       check.repair.SEEDS, prefix=check.PREFIX)
        rows = check.followup(check.panel.ROOT, base | extra, interfaces)
        final = [r for r in rows if r["stage"] == "through_confirmation"]
        self.assertEqual([(r["target"], r["seeds"], r["seeds_any"], r["seeds_ranked"]) for r in final],
                         [("8fxv", 60, 52, 51), ("8fxv", 60, 50, 49), ("8fxv", 60, 40, 40)])
        self.assertTrue(all(r["seeds"] <= 28 for r in rows if r["target"] != "8fxv"))

    def test_missing_pose_or_changed_interface(self):
        name = check.PREFIX + "-confirmation.csv"
        with (check.panel.ROOT / name).open(newline="") as f:
            rows = list(csv.DictReader(f))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for broken, reason in ((rows[:-1], "sample grid"),
                                   ([dict(r, interface="A-C") for r in rows], "follow-up target")):
                with self.subTest(reason=reason):
                    with (root / name).open("w", newline="") as f:
                        w = csv.DictWriter(f, list(rows[0]))
                        w.writeheader()
                        w.writerows(broken)
                    with self.assertRaisesRegex(ValueError, reason):
                        check.panel.samples(root, "confirmation", check.ARMS, check.LAST,
                                            prefix=check.PREFIX, subset={"8fxv": {"A-B"}})

    def test_same_bond_total_on_the_wrong_target(self):
        name = check.PREFIX + "-bonds.csv"
        with (check.panel.ROOT / name).open(newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r["target"] == "8oja":
                r["schedule_flagged"] = "4"
            if r["target"] == "8q1k":
                r["schedule_flagged"] = "0"
        self.assertEqual(sum(int(r["schedule_flagged"]) for r in rows), 4)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / name).open("w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with self.assertRaisesRegex(ValueError, "wrong C374 bond counts"):
                check.check_bonds(root, [r["target"] for r in rows])
