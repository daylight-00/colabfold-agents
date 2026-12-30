import csv
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from benchmarks.audit_c370 import ROOT, audit


class C370Test(unittest.TestCase):
    def test_published_tables(self):
        audit()

    def check_edit(self, suffix, edit, reason):
        with TemporaryDirectory() as tmp:
            for src in ROOT.glob("ob0-c370-dockq*.csv"):
                shutil.copyfile(src, Path(tmp) / src.name)
            path = Path(tmp) / f"ob0-c370-dockq{suffix}.csv"
            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            edit(rows)
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, reason):
                audit(Path(tmp))

    def test_sample_grid(self):
        self.check_edit("", lambda rows: rows.append(rows[0]), "duplicate")
        # 8g86 has two interfaces per pose.
        def example(rows):
            return next(row for row in rows if row["target"] == "8g86")

        def toggle(rows):
            row = example(rows)
            row["overlap_between_chains"] = "1" if row["overlap_between_chains"] == "0" else "0"

        self.check_edit("", lambda rows: rows.remove(example(rows)), "missing interface")
        self.check_edit("", toggle, "pose metadata")

    def test_ranking(self):
        def demote_winner(rows):
            for row in rows:
                if row["selected"] == "1":
                    row["ranking_score"] = "-10"

        self.check_edit("", demote_winner, "wrong selection")

    def test_tables(self):
        self.check_edit("-targets", lambda rows: rows[0].update(seeds_lower="7"), "seeds_lower")
        self.check_edit("-summary", lambda rows: rows[0].update(dense_interchain="56"), "dense_interchain")
        self.check_edit("-summary", lambda rows: rows[0].update(lower_95="-0.02461208"), "lower_95")
