"""Exercise the site builder in isolation so tests cannot replace published data."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent


class BuildSiteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "progress").mkdir()
        (self.root / "docs").mkdir()
        for path in (ROOT / "progress").iterdir():
            if path.suffix in (".py", ".csv"):
                shutil.copyfile(path, self.root / "progress" / path.name)

    def run_row(self, **changes):
        row = dict(gpu="NVIDIA H100 80GB HBM3", who="TEST", model="openbind0",
                   tokens=400, recycles=10, steps=200, samples=5, warm=True,
                   commit="candidate", flags="", ts="2026-12-28T10:00:00Z",
                   total_ms=1000, trunk_ms=500, diffusion_ms=300, confidence_ms=200)
        row.update(changes)
        return row

    def build(self, rows):
        log = self.root / "runs.jsonl"
        log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        subprocess.run([sys.executable, str(self.root / "progress/build_site.py"),
                        "--from", str(log)], check=True, capture_output=True, text=True)
        return json.loads((self.root / "docs/data.json").read_bytes())["timings"]

    def test_utf8_history_and_log_with_non_utf8_locale(self):
        runs = [self.run_row(commit="28175e1d", who="Zoë"), self.run_row(who="Zoë")]
        log = self.root / "runs.jsonl"
        log.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in runs), encoding="utf-8")
        env = dict(os.environ, LC_ALL="C", PYTHONCOERCECLOCALE="0")
        cmd = [sys.executable, "-X", "utf8=0", "progress/build_site.py", "--from", "runs.jsonl"]
        subprocess.run(cmd, cwd=self.root, env=env, capture_output=True, check=True)
        page = json.loads((self.root / "docs/data.json").read_bytes())
        self.assertTrue(page["warp"])
        self.assertEqual(page["timings"][0]["by"], "Zoë")
        repeat = subprocess.run(cmd, cwd=self.root, env=env, capture_output=True, check=True)
        self.assertIn(b"nothing new", repeat.stdout)

    def test_no_paired_timings_preserves_site(self):
        base = self.run_row(commit="28175e1d")
        self.build([base, self.run_row()])
        dest = self.root / "docs/data.json"
        saved = dest.read_bytes()
        for rows in ([], [base], [base, self.run_row(samples=1)], [base, self.run_row(warm=False)]):
            with self.subTest(rows=rows):
                with self.assertRaises(subprocess.CalledProcessError) as err:
                    self.build(rows)
                self.assertIn("No paired timings", err.exception.stderr)
                self.assertEqual(dest.read_bytes(), saved)

    def test_invalid_selected_duration_preserves_site(self):
        base = self.run_row(commit="28175e1d", total_ms=2000)
        self.build([base, self.run_row()])
        dest = self.root / "docs/data.json"
        saved = dest.read_bytes()
        estimate = dict(base, model="ef2", samples=1)
        for stock, row in [
            (base, self.run_row(total_ms=True)),
            (dict(base, total_ms=0), self.run_row()),
            (dict(base, total_ms=-2000), self.run_row(total_ms=-1000)),
            (dict(estimate, total_ms=-1), self.run_row(model="ef2")),
            (dict(estimate, confidence_ms=True), self.run_row(model="ef2")),
            (dict(estimate, diffusion_ms=None), self.run_row(model="ef2")),
            (dict(estimate, diffusion_ms=4e307), self.run_row(model="ef2")),
            (base, self.run_row(total_ms=0.1)),
            (base, self.run_row(total_ms=10_000_000)),
        ]:
            with self.subTest(stock=stock, row=row):
                with self.assertRaises(subprocess.CalledProcessError) as err:
                    self.build([stock, row])
                self.assertIn("400 tokens", err.exception.stderr)
                self.assertEqual(dest.read_bytes(), saved)

    def test_only_selected_durations_are_checked(self):
        base = self.run_row(commit="28175e1d", total_ms=2000)
        old = self.run_row(total_ms=False, ts="2026-12-28T09:00:00Z")
        valid = self.run_row(trunk_ms=None, confidence_ms=0)
        for runs in ([base, old, valid], [valid, old, base]):
            self.assertEqual(self.build(runs)[0]["stages"], [None, 0.3, 0.0])

    def test_dense_uses_only_matching_pairs(self):
        f = self.root / "progress/ob0-attention.csv"
        with f.open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        inputs = [self.run_row(commit="28175e1d"), self.run_row()]
        self.build(inputs)
        page = self.root / "docs/data.json"
        previous = page.read_bytes()
        self.assertEqual(len(json.loads(previous)["warp_dense"]), len(rows))
        for bad in (rows + [rows[0]], rows[:-1], [dict(rows[0], dense_geomean="nan"), *rows[1:]],
                    [dict(rows[0], sha="0" * 40), *rows[1:]], [dict(rows[0], sparse_geomean="1"), *rows[1:]]):
            with f.open("w", encoding="utf-8", newline="") as dst:
                w = csv.DictWriter(dst, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(bad)
            with self.assertRaises(subprocess.CalledProcessError):
                self.build(inputs)
            self.assertEqual(page.read_bytes(), previous)

    def test_affected_settings_can_advance_independently(self):
        from progress.warp_sweeps import FILE, LENGTHS, RECIPE, sweeps

        directory = self.root / "benchmarks"
        directory.mkdir()
        reference = "ob0-c369-c370-reruns.csv"
        shutil.copyfile(ROOT / "benchmarks" / reference, directory / reference)
        with (directory / reference).open(encoding="utf-8", newline="") as f:
            base = [r for r in csv.DictReader(f) if r["commit"] == "C370"
                    and r["precision_bits"] == "8" and r["series"] == "dense"]
        self.assertEqual({r["tokens"] for r in base}, set(LENGTHS))

        def write(rows):
            with (directory / FILE).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)

        def sample(number, bits, recipe):
            return [dict(commit="C" + str(number), sha=f"{number:08x}" * 5, precision_bits=bits,
                         commit_time_utc=f"2026-12-31T0{number - 371}:00:00Z", level="2", recipe=recipe,
                         device="H100 SXM", reference="28175e1d", recycles="10", samples="5", steps="200",
                         stock_ms=r["stock_ms"], tokens=r["tokens"], job_sha256=r["job_sha256"],
                         binary_sha256="b" * 64, log_sha256=f"{number * 100 + i:064x}",
                         measurement_start_utc="2026-12-31T05:00:00Z", warm_pdb_match="yes", redos="0",
                         call_1_ms="9000", call_2_ms="100", call_3_ms="300", warm_ms="200",
                         speedup=str(float(r["stock_ms"]) / 200)) for i, r in enumerate(base)]

        rows = sample(373, "8", RECIPE) + sample(372, "16", "dense") + sample(371, "8", "spatt")
        inputs = [self.run_row(commit="28175e1d"), self.run_row()]
        page = self.root / "docs/data.json"
        self.build(inputs)
        before = json.loads(page.read_bytes())
        write(rows)
        self.build(inputs)
        published = page.read_bytes()
        data = json.loads(published)
        for field, number, bits in (("warp", 371, 8), ("warp_dense", 372, 16), ("warp_toma", 373, 8)):
            self.assertEqual(data[field][:-1], before.get(field, []))
            point = data[field][-1]
            self.assertEqual((point["name"], point["precision"]), (f"C{number}", f"{bits}-bit"))
            product = 1
            for r in base:
                product *= float(r["stock_ms"]) / 200
            self.assertAlmostEqual(point["speedup"], product ** (1 / len(base)))
        self.assertEqual(before["timings"], data["timings"])
        for change in (dict(recipe="spatt+toma"), dict(recipe="dense"), dict(level="3"),
                       dict(commit_time_utc="2026-12-31T2:00:00Z"), dict(tokens="201"), dict(samples="1"), dict(device="H200"), dict(sha="a" * 40),
                       dict(job_sha256="a" * 64), dict(log_sha256=base[0]["log_sha256"]),
                       dict(binary_sha256="c" * 64), dict(call_1_ms="nan"), dict(call_2_ms="201"),
                       dict(recycles="9"), dict(stock_ms="700"), dict(reference="invalid"),
                       dict(speedup="inf"), dict(warm_pdb_match="no"), dict(redos="1")):
            with self.subTest(change=change):
                write([dict(rows[0], **change)] + rows[1:])
                with self.assertRaises(ValueError):
                    sweeps(directory)
        # An archived sparse + ToMA sweep has the same columns as a new standalone one.
        archive = "ob0-sparse-diffusion-toma.csv"
        shutil.copyfile(ROOT / "benchmarks" / archive, directory / archive)
        with (directory / archive).open(encoding="utf-8", newline="") as f:
            renamed = [dict(r, commit="C371", recipe=RECIPE) for r in csv.DictReader(f)
                       if r["commit"] == "C370" and r["precision_bits"] == "8"]
        self.assertEqual({r["tokens"] for r in renamed}, set(LENGTHS))
        write(renamed)
        with self.assertRaisesRegex(ValueError, "reused log"):
            sweeps(directory)
        for invalid in (rows[1:], rows + rows[:1], renamed):
            write(invalid)
            with self.assertRaises(subprocess.CalledProcessError):
                self.build(inputs)
            self.assertEqual(page.read_bytes(), published)

    def test_warp_logs_in_new_archives_and_derived_tables(self):
        from progress.warp_sweeps import FILE, sweeps

        directory = self.root / "benchmarks"
        directory.mkdir()
        for name in (FILE, "ob0-c369-c370-reruns.csv"):
            shutil.copyfile(ROOT / "benchmarks" / name, directory / name)
        with (directory / FILE).open(encoding="utf-8", newline="") as f:
            row = next(csv.DictReader(f))
        expected = sweeps(directory)

        # Stage breakdowns cite the measured log. They do not claim a new run.
        derived = directory / "ob0-c372-cupti"
        derived.mkdir()
        cited = f"tokens,log_sha256\n{row['tokens']},{row['log_sha256']}\n"
        (derived / "stage-budget.csv").write_text(cited, encoding="utf-8")
        (directory / "scores.csv").write_text("metric,score\nquality,1\n", encoding="utf-8")
        archive = directory / "new-timings.csv"
        archive.write_text("tokens,log_sha256\n200," + "f" * 64 + "\n", encoding="utf-8")
        self.assertEqual(sweeps(directory), expected)

        original = directory / "ob0-dense-calls.csv"
        original.write_text("tokens,warm_ms\n200,100\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing log_sha256 in ob0-dense-calls"):
            sweeps(directory)
        original.unlink()

        inputs = [self.run_row(commit="28175e1d"), self.run_row()]
        self.build(inputs)
        page = self.root / "docs/data.json"
        published = page.read_bytes()
        with archive.open("a", encoding="utf-8") as f:
            f.write(f"{row['tokens']},{row['log_sha256']}\n")
        with self.assertRaisesRegex(ValueError, "reused log"):
            sweeps(directory)
        with self.assertRaises(subprocess.CalledProcessError):
            self.build(inputs)
        self.assertEqual(page.read_bytes(), published)

    def test_history_check_needs_no_log_and_preserves_the_page(self):
        self.build([self.run_row(commit="28175e1d"), self.run_row()])
        (self.root / "runs.jsonl").unlink()
        dest = self.root / "docs/data.json"
        data = json.loads(dest.read_bytes())

        def check(page, error=None, extra=()):
            dest.write_text(json.dumps(page, sort_keys=True), encoding="utf-8")
            before = dest.read_bytes()
            proc = subprocess.run([sys.executable, str(self.root / "progress/build_site.py"),
                                   "--check-history", *extra], capture_output=True, text=True)
            self.assertEqual(dest.read_bytes(), before)
            if error:
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(error, proc.stderr)
            else:
                self.assertEqual(proc.returncode, 0, proc.stderr)

        check(data)
        check(data, "--check-history", ["--from", "missing.jsonl"])
        check(dict(data, history=data["history"][1:]), "history differs")
        changed = [dict(data["warp"][0], source="edited"), *data["warp"][1:]]
        check(dict(data, warp=changed), "warp differs at row 1")
        if data.get("warp_dense"):
            check(dict(data, warp_dense=[]), "warp_dense differs")
            (self.root / "progress/ob0-attention.csv").unlink()
            check(data, "warp_dense differs")
            del data["warp_dense"]
            check(data)
        if data.get("warp_merged"):
            check(dict(data, warp_merged=data["warp_merged"][:-1]), "warp_merged differs")
            (self.root / "progress/af3-ob0-speedup-toma.csv").unlink()
            check(data, "warp_merged differs")
            del data["warp_merged"]
            check(data)

    def test_preserves_sample_counts_with_matching_baselines(self):
        runs = [self.run_row(commit="28175e1d", samples=1, total_ms=2000),
                self.run_row(commit="28175e1d", samples=5, total_ms=6000),
                self.run_row(samples=1, total_ms=1000),
                self.run_row(samples=5, total_ms=2000)]
        for ordered in (runs, runs[::-1]):
            with self.subTest(reversed=ordered != runs):
                rows = self.build(ordered)
                self.assertEqual([r["samples"] for r in rows], [1, 5])
                self.assertEqual({r["samples"]: r["speedup"] for r in rows}, {1: 2, 5: 3})

    def test_explicit_precision_flags(self):
        stock = self.run_row(commit="28175e1d", total_ms=2000)
        runs = [self.run_row(flags=f) for f in ("--fp8 --no-fp8", "--no-fp8 --fp8", "--f32", "--fp8 --exact")]
        expected = {"--fp8 --no-fp8": "16-bit", "--no-fp8 --fp8": "8-bit"}
        for order in (runs, runs[::-1]):
            self.assertEqual({r["flags"]: r["mode"] for r in self.build([stock, *order])}, expected)

    def test_opt_ins_do_not_replace_a_regular_timing(self):
        stock = self.run_row(commit="28175e1d", total_ms=2000)
        regular = self.run_row(flags="--fp8 --approx=2")
        for flag in ("--toma", "--spatt"):
            with self.subTest(flag=flag):
                later = self.run_row(flags=f"--fp8 --approx=2 {flag}", total_ms=250, ts="2026-12-28T10:01:00Z")
                rows = self.build([stock, regular, later])
                self.assertEqual([(r["flags"], r["speedup"]) for r in rows], [(regular["flags"], 2)])

    def test_latest_row_within_a_display_minute(self):
        stock = [self.run_row(commit="28175e1d", samples=s) for s in (1, 5)]
        older = self.run_row(commit="bbbbbbbb", samples=5, ts="2026-12-28T10:00:03Z")
        for commit, when in [("bbbbbbbb", "10:00:51"), ("aaaaaaaa", "10:00:51"),
                             ("bbbbbbbb", "10:00:03.5"), ("aaaaaaaa", "10:01:00")]:
            newer = self.run_row(commit=commit, samples=1, ts=f"2026-12-28T{when}Z")
            runs = stock + [older, newer]
            for ordered in (runs, runs[::-1]):
                with self.subTest(commit=commit, when=when, reversed=ordered != runs):
                    rows = self.build(ordered)
                    self.assertEqual([(r["samples"], r["time"]) for r in rows],
                                     [(5, "2026-12-28T10:00Z"), (1, f"2026-12-28T{when[:5]}Z")])

    def test_fractional_update_in_one_group(self):
        early = self.run_row(ts="2026-12-28T10:00:03Z", total_ms=1500)
        late = self.run_row(ts="2026-12-28T10:00:03.5Z", total_ms=1000)
        runs = [self.run_row(commit="28175e1d"), early, late]
        for ordered in (runs, runs[::-1]):
            self.assertEqual([r["seconds"] for r in self.build(ordered)], [1.0])

    def test_same_session_stock_precedes_newer_stock(self):
        same_session = self.run_row(commit="28175e1d", total_ms=2000)
        newer = self.run_row(commit="28175e1d", total_ms=3000, ts="2026-12-28T11:00:00Z")
        rows = self.build([same_session, newer, self.run_row()])
        self.assertEqual(rows[0]["stock"], 2)
        rows = self.build([newer, self.run_row()])
        self.assertEqual(rows[0]["stock"], 3)
        latest = dict(newer, ts="2026-12-28T11:00:00.5Z", total_ms=4000)
        self.assertEqual(self.build([newer, latest, self.run_row()])[0]["stock"], 4)

    def test_esmfold_estimate_keeps_actual_and_estimated_workloads(self):
        rows = self.build([
            self.run_row(model="ef2", commit="28175e1d", samples=1, total_ms=2000),
            self.run_row(model="ef2", samples=1),
            self.run_row(model="ef2", samples=5, total_ms=2000),
        ])
        self.assertEqual(len(rows), 2)
        by_samples = {r["samples"]: r for r in rows}
        self.assertFalse(by_samples[1]["estimated"])
        self.assertTrue(by_samples[5]["estimated"])
        self.assertEqual(by_samples[5]["stock"], 4)
        self.assertEqual(by_samples[5]["stock_stages"], [0.5, 1.5, 1])

    def test_checked_in_logs_reproduce_published_rows(self):
        published = json.loads((ROOT / "docs/data.json").read_bytes())["timings"]
        for path in sorted((ROOT / "benchmarks").glob("*-runs.jsonl")):
            with self.subTest(log=path.name):
                rows = self.build([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])
                self.assertTrue(rows)
                for row in rows:
                    self.assertIn(row, published)

    def test_published_ratios_allow_for_rounding(self):
        published = json.loads((ROOT / "docs/data.json").read_bytes())["timings"]
        with (ROOT / "progress/gpu-timings.csv").open(encoding="utf-8", newline="") as src:
            csv_rows = list(csv.DictReader(src))
        values = [(r["stock"], r["seconds"], r["speedup"], 3) for r in published]
        values += [(float(r["stock_seconds"]), float(r["seconds"]), float(r["speedup"]), 2)
                   for r in csv_rows]
        for i, (stock, candidate, speedup, digits) in enumerate(values):
            with self.subTest(row=i):
                error = 0.5 * 10 ** -digits
                self.assertGreater(stock, error)
                self.assertGreater(candidate, error)
                # Both the times and their ratio are rounded independently.
                self.assertGreaterEqual(speedup + error + 1e-9,
                                        (stock - error) / (candidate + error))
                self.assertLessEqual(speedup - error - 1e-9,
                                     (stock + error) / (candidate - error))


if __name__ == "__main__":
    unittest.main()
