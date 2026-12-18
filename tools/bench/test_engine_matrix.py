"""Host-only checks for the checkpoint and speed gates."""

import argparse
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import engine_matrix as matrix


class EngineMatrixTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(baseline="old", bench="new", repeats=4,
                                       max_regression=5, before_run=None, timeout=1)

    def test_checkpoint_variables_match_the_harness(self):
        harness = Path(__file__).resolve().parents[2] / "tests/test_engine_conformance.rs"
        registrations = re.findall(
            r'backend!\(\s*(\w+),\s*[^,]+,\s*"(\w+)"', harness.read_text()
        )
        self.assertEqual(dict(registrations), matrix.CHECKPOINTS)

    @patch.object(matrix, "run", return_value="test result: ok. 0 passed; 0 failed;")
    def test_empty_filter_fails(self, _run):
        with self.assertRaisesRegex(ValueError, "missing"):
            matrix.check_case("unit", "fake::session", self.args)

    @patch.object(matrix, "measure")
    def test_interleaves_and_discards_token_digest(self, measure):
        measure.return_value = ({"prefill": 500, "decode": 50}, "digest", "model", {})
        row = {}
        matrix.benchmark(self.args, "checkpoint", 0, row)
        self.assertEqual([c.args[0] for c in measure.call_args_list],
                         ["old", "new", "new", "old"] * 2)
        self.assertEqual(row["change_percent"], {"decode": 0, "prefill": 0})
        self.assertNotIn("digest", repr(row))

    @patch.object(matrix, "measure")
    def test_throughput_and_token_gates_are_independent(self, measure):
        def result(speed, digest):
            return {"prefill": 500, "decode": speed}, digest, "model", {}

        self.args.repeats = 2
        for candidate, error in [(result(40, "same"), "throughput"),
                                 (result(60, "other"), "digest")]:
            base = result(50, "same")
            measure.side_effect = [base, candidate, candidate, base]
            with self.assertRaisesRegex(ValueError, error):
                matrix.benchmark(self.args, "checkpoint", 0, {})


if __name__ == "__main__":
    unittest.main()
