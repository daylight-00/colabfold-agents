"""Consistency checks for the separate dense-attention diffusion ToMA series."""
import csv
import tempfile
import unittest
from pathlib import Path
from statistics import geometric_mean

from progress.warp_diffusion_toma import diffusion_toma, FILE, LENGTHS, RECIPE


class DiffusionTomaTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pairs, self.refs, self.rows = {}, [], []
        for cp, bits in (("C900", "8"), ("C900", "16"), ("C902", "8")):
            shared = dict(commit=cp, precision_bits=bits, sha="a"*40, binary_sha256="b"*64, level="2",
                          commit_time_utc="2026-12-30T0" + cp[-1] + ":00:00Z")
            self.pairs[cp, bits] = dict(shared, dense_geomean="2")
            for size in LENGTHS:
                row = dict(shared, tokens=size, job_sha256=size.zfill(64), log_sha256=str(1000+len(self.refs)).zfill(64),
                           warm_pdb_match="yes", redos="0", speedup="2",
                           stock_ms="100", call_1_ms="800", call_2_ms="45", call_3_ms="55", warm_ms="50")
                for call in ("1", "2", "3"):
                    self.refs.append(dict(row, attention="dense", af3_fl_sp_mode="0", token_merging="off",
                                          matching_files="19", call=call, warm="no" if call == "1" else "yes",
                                          total_ms=row["call_" + call + "_ms"], measurement_start_utc="2026-12-30T10:00:00Z"))
                self.rows.append(dict(row, recipe=RECIPE, log_sha256=str(5000+len(self.rows)).zfill(64),
                                      speedup="4", call_2_ms="24", call_3_ms="26", warm_ms="25",
                                      device="H100 SXM", reference="28175e1d", recycles="10", samples="5", steps="200"))
        self.write("ob0-dense-calls.csv", self.refs)

    def write(self, name, rows):
        with (self.root/name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def points(self, rows):
        self.write(FILE, rows)
        return diffusion_toma(self.root, self.pairs)

    def test_absence_and_old_series_do_not_create_points(self):
        self.write("af3-ob0-speedup-toma.csv", self.rows)
        self.assertEqual(diffusion_toma(self.root, self.pairs), [])

    def test_point_uses_the_seven_warm_ratios_and_preserves_missing_sweeps(self):
        self.rows[0].update(call_2_ms="94", call_3_ms="106", warm_ms="100", speedup="1")
        points = self.points(self.rows[::-1])
        self.assertEqual([(x["name"], x["precision"]) for x in points],
                         [("C900", "8-bit"), ("C900", "16-bit"), ("C902", "8-bit")])
        self.assertAlmostEqual(points[0]["speedup"], geometric_mean([1] + [4]*6))
        self.assertAlmostEqual(points[1]["speedup"], 4)

    def test_requires_a_complete_sweep_and_matching_control(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]]):
            with self.assertRaises(ValueError):
                self.points(rows)
        for key, value in (("level", "3"), ("recipe", "legacy"), ("job_sha256", "d"*64),
                           ("binary_sha256", "f"*64), ("sha", "d"*40), ("tokens", "201"), ("device", "H200"),
                           ("steps", "20"), ("samples", "1"), ("recycles", "0"), ("reference", "other"),
                           ("stock_ms", "101"), ("warm_ms", "99"), ("speedup", "2.5"),
                           ("log_sha256", self.refs[0]["log_sha256"]), ("log_sha256", self.rows[1]["log_sha256"]),
                           ("warm_pdb_match", "no"), ("redos", "1"), ("call_2_ms", "nan"), ("call_3_ms", "0")):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.points([dict(self.rows[0], **{key: value})] + self.rows[1:])
        self.write("ob0-dense-calls.csv", self.refs[1:])
        with self.assertRaises(ValueError):
            self.points(self.rows)

    def test_no_relabeling_a_sparse_or_combined_run(self):
        with self.assertRaisesRegex(ValueError, "Unexpected ToMA inputs"):
            self.points([dict(self.rows[0], recipe="sparse-r2t2-atom-off")] + self.rows[1:])
        for name in ("ob0-sparse-diffusion-toma.csv", "ob0-toma-timings.csv"):
            self.write(name, self.rows[:1])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Reused log"):
                self.points(self.rows)
            (self.root / name).unlink()

    def test_dense_control_is_complete_unmerged_and_matched(self):
        for key, value in (("attention", "sparse"), ("af3_fl_sp_mode", "2"), ("token_merging", "on"),
                           ("matching_files", "18"), ("call", "2"), ("warm", "yes"), ("redos", "1"),
                           ("job_sha256", "c"*64), ("log_sha256", "f"*64), ("total_ms", "NaN")):
            self.write("ob0-dense-calls.csv", [dict(self.refs[0], **{key: value})] + self.refs[1:])
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.points(self.rows)

    def test_rejects_changed_control_or_missing_pair(self):
        self.pairs["C900", "16"]["dense_geomean"] = "2.1"
        with self.assertRaises(ValueError):
            self.points(self.rows)
        del self.pairs["C900", "16"]
        with self.assertRaises(ValueError):
            self.points(self.rows)


if __name__ == "__main__":
    unittest.main()
