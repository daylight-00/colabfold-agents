import csv
from pathlib import Path
from statistics import geometric_mean
import shutil
from tempfile import TemporaryDirectory
import unittest

from benchmarks.audit_ob0_attention import ROOT, audit, checkpoint_number
from progress.plot_ob0_lengths import measurements


ROLLUP = "progress/ob0-attention.csv"
PAIR = "benchmarks/ob0-attention-timings.csv"
DENSE = "benchmarks/ob0-dense-calls.csv"
TOMA = "benchmarks/ob0-diffusion-toma.csv"
DEFAULTS = ("benchmarks/ob0-toma-timings.csv", "benchmarks/ob0-toma-calls.csv")
SOURCES = ((ROLLUP, "geometric-mean summaries"), (PAIR, "per-length attention timings"), (DENSE, "dense calls"))


class Ob0AttentionCoverage(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in (ROLLUP, PAIR, DENSE, *DEFAULTS):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)

    def edit(self, name, edit_rows):
        path = self.root / name
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(edit_rows(rows))

    def toma_to_c370(self):
        shutil.copyfile(ROOT / TOMA, self.root / TOMA)
        self.edit(TOMA, lambda rows: (r for r in rows if r["commit"] in ("C369", "C370")))

    def test_length_plot_uses_all_three_measured_series(self):
        self.toma_to_c370()
        label, data = measurements(self.root)
        self.assertEqual(label, "C370")
        self.assertEqual(set(data), {"8", "16"})
        for bits, expected in (("8", [3.339683, 3.655134, 3.395025]),
                               ("16", [2.452296, 2.687822, 2.508689])):
            self.assertEqual([len(series) for series in data[bits]], [7, 7, 7])
            self.assertEqual([round(geometric_mean(series), 6) for series in data[bits]], expected)
        self.assertAlmostEqual(data["16"][-1][-1], 22261.35 / 8016.95)

    def test_length_plot_keeps_both_panels_on_one_commit(self):
        self.toma_to_c370()
        self.edit(TOMA, lambda rows: (r for r in rows if (r["commit"], r["precision_bits"]) != ("C370", "16")))
        self.assertEqual(measurements(self.root)[0], "C369")
        self.edit(TOMA, lambda rows: (r for r in rows if r["precision_bits"] == "8"))
        with self.assertRaisesRegex(ValueError, "both precisions"):
            measurements(self.root)

    def test_length_plot_rejects_a_partial_sweep(self):
        self.toma_to_c370()
        self.edit(TOMA, lambda rows: rows[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete ToMA sweep"):
            measurements(self.root)

    def drop_checkpoint(self, name):
        self.edit(name, lambda rows: [row for row in rows if row["commit"] != "C360"])

    def test_every_paired_source_must_cover_the_same_checkpoints(self):
        for name, label in SOURCES:
            with self.subTest(source=name):
                self.drop_checkpoint(name)
                for through in (None, "C360"):
                    with self.assertRaisesRegex(ValueError, rf"{label} checkpoints:.*missing \['C360'\]"):
                        audit(self.root, through)
                shutil.copyfile(ROOT / name, self.root / name)

    def test_agreement_on_checkpoint_does_not_allow_missing_precision(self):
        for name, _ in SOURCES:
            self.edit(name, lambda rows: [
                row for row in rows if (row["commit"], row["precision_bits"]) != ("C360", "16")
            ])
        with self.assertRaisesRegex(ValueError, r"geometric-mean summaries:.*missing \[\('C360', '16'\)\]"):
            audit(self.root)

    def test_summary_must_match_all_seven_warm_ratios(self):
        for field in ("dense_geomean", "sparse_geomean", "sparse_speedup_vs_dense", "time_saved_pct"):
            with self.subTest(field=field):
                self.edit(ROLLUP, lambda rows: [
                    dict(row, **{field: "1.5"}) if (row["commit"], row["precision_bits"]) == ("C360", "8") else row
                    for row in rows
                ])
                audit(self.root, "C359")
                with self.assertRaisesRegex(ValueError, field):
                    audit(self.root)
                shutil.copyfile(ROOT / ROLLUP, self.root / ROLLUP)

    def test_earlier_cutoff_ignores_missing_later_rows(self):
        expected = audit(self.root, "C359")
        self.drop_checkpoint(ROLLUP)
        self.assertEqual(audit(self.root, "C359"), expected)
        self.assertEqual(expected[0], [f"C{number}" for number in range(354, 360)])
        self.assertEqual(expected[1:3], (84, 504))
        self.assertEqual(audit(self.root, "C354")[1:3], (14, 84))

    def test_default_only_checkpoints_do_not_define_paired_coverage(self):
        expected = audit(self.root)
        last_paired = expected[0][-1]
        labels = set()
        for name in (ROLLUP, PAIR, DENSE, *DEFAULTS):
            with (self.root / name).open(newline="", encoding="utf-8") as stream:
                labels.update(row["commit"] for row in csv.DictReader(stream))
        future = f"C{max(map(checkpoint_number, labels)) + 1}"
        for name in DEFAULTS:
            self.edit(name, lambda rows: rows + [
                dict(row, commit=future) for row in rows if row["commit"] == last_paired
            ])
        self.assertEqual(audit(self.root), expected)
        for cutoff in ("C353", future):
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, "no paired records"):
                audit(self.root, cutoff)


if __name__ == "__main__":
    unittest.main()
