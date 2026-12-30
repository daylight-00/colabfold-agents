"""Regression checks for the published sparse-attention accuracy tables."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks import audit_c373 as check


class Sparse16Test(unittest.TestCase):
    def test_published_rows(self):
        check.audit()

    def test_incomplete_bond_panel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = check.PREFIX + "-bonds.csv"
            with (check.panel.ROOT / name).open(newline="") as f:
                rows = list(csv.DictReader(f))
            targets = {row["target"] for row in rows}
            rows = [row for row in rows if row["target"] != "8oja"]
            with (root / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "wrong target list"):
                check.check_bonds(root, targets)

    def test_wrong_total_from_rounded_percentages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = check.PREFIX + "-bonds.csv"
            with (check.panel.ROOT / name).open(newline="") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                row["own_flagged"] = "0"
            with (root / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "bond counts differ"):
                check.check_bonds(root, {row["target"] for row in rows})
