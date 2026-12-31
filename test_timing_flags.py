import unittest

from progress.timing_flags import scored_level, attention


class TimingFlagsTest(unittest.TestCase):
    def test_last_approx_flag(self):
        cases = {
            "--fp8": 0, "--approx": 1, "--approx=0": 0, "--approx=1": 1, "--approx=2": 2,
            "--approx=3": None, "--approx=2 --fp8 --approx=3": None, "--approx=3 --approx=2": 2,
            "--approx=3 --approx": 1, "--approx=3 --approx=0": 0,
        }
        for flags, level in cases.items():
            with self.subTest(flags=flags):
                self.assertEqual(scored_level(flags), level)

    def test_float32_reference_is_outside_both_precision_series(self):
        for flags in ("--exact", "--f32 --fp8", "--no-fp8 --exact", "--f32 --approx=0"):
            with self.subTest(flags=flags):
                self.assertIsNone(scored_level(flags))
        self.assertEqual(scored_level("--no-fp8 --out=--exact"), 0)

    def test_token_merging_is_a_separate_series(self):
        for flags in ("--toma --approx=2", "--approx=2 --toma", "--toma=0 --approx=2"):
            with self.subTest(flags=flags):
                self.assertIsNone(scored_level(flags))
        self.assertEqual(scored_level("--approx=2 --out=run--toma"), 2)

    def test_sparse_attention_is_found_in_builds_that_did_not_name_it(self):
        def kind(flags, commit="0a9d2434", gpu="NVIDIA H100 80GB HBM3", model="openbind0", tokens=1000, precision="8-bit", defines="", ts="2026-12-30T14:00:00"):
            return attention(gpu, model, tokens, precision, flags, commit, ts, defines)
        self.assertEqual(kind("--fp8 --approx=2"), "sparse")
        self.assertEqual(kind("--fp8 --approx=2", tokens=600), "dense")
        self.assertEqual(kind("--fp8"), "dense")
        self.assertEqual(kind("--fp8 --approx=2", defines="LF_FL_SP_PASSES=0 LF_SPARSE_GRID80=0"), "dense")
        self.assertEqual(kind("--fp8 --approx=2", model="mol1"), "dense")
        self.assertEqual(kind("--fp8 --approx=2", commit="7426011c"), "dense")
        self.assertEqual(kind("--no-fp8 --approx=2", model="Chai-1", precision="16-bit", commit="58750fd2"), "dense")
        self.assertEqual(kind("--no-fp8 --approx", gpu="NVIDIA A100-SXM4-40GB", model="rosettafold3", precision="16-bit"), "sparse")
        self.assertEqual(kind("--fp8 --approx=2 --spatt", model="mol1"), "sparse")

    def test_explicit_sparse_attention_is_a_separate_series(self):
        for flags in ("--spatt --approx=2", "--no-fp8 --approx=2 --spatt", "--approx=2 --spatt --toma"):
            with self.subTest(flags=flags):
                self.assertIsNone(scored_level(flags))
        self.assertEqual(scored_level("--approx=2 --out=run--spatt"), 2)

    def test_invalid_level_does_not_reuse_an_earlier_flag(self):
        for value in ("", "4", "30", "-1", "02", "2x"):
            with self.subTest(value=value):
                self.assertIsNone(scored_level("--approx=2 --approx=" + value))
