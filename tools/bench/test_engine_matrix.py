"""Host-only checks for the checkpoint and speed gates."""

import argparse
import unittest
from unittest.mock import patch

import engine_matrix as matrix


class EngineMatrixTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(baseline="old", bench="new", repeats=4,
                                       max_regression=5, before_run=None, timeout=1)

    @patch.object(matrix, "run")
    def test_discovers_only_compiled_backends(self, run):
        run.return_value = ('running 1 test\nLILY_BACKENDS=[["glimmer","LILY_GLIMMER_GGUF"]]\n'
                            'test generation_backends ... ok\n')
        self.assertEqual(matrix.discover("suite", self.args),
                         {"glimmer": "LILY_GLIMMER_GGUF"})
        self.assertFalse(run.call_args.kwargs["before_run"])

    @patch.object(matrix, "run")
    def test_rejects_stale_or_malformed_registry(self, run):
        for output in ("test result: ok. 0 passed", "LILY_BACKENDS=[]",
                       'LILY_BACKENDS=[["x","A"],["x","B"]]', 'LILY_BACKENDS=["x"]'):
            run.return_value = output
            with self.assertRaises(ValueError):
                matrix.discover("suite", self.args)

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
