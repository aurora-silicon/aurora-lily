"""Host-only unit tests for tools/bench/hillclimb.py."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hillclimb as hc  # noqa: E402


class FakeRunner(hc.Runner):
    """Deterministic in-memory runner for testing hill-climbing logic."""

    def __init__(
        self,
        timing_fn,
        verify_fn=None,
    ) -> None:
        super().__init__(binary="/fake/lily_unit")
        self.timing_fn = timing_fn
        self.verify_fn = verify_fn or (lambda env: (0, "test result: ok. 5 passed; 0 failed; 0 ignored;"))
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def run_binary(self, args, env_overrides, run_before_hook=False):
        self.calls.append((list(args), dict(env_overrides)))
        if "--ignored" in args:
            us = self.timing_fn(env_overrides)
            return 0, f"HILLCLIMB_METRIC name=total us={us:.3f} gbps=500.00\n"
        return self.verify_fn(env_overrides)


class HillClimbTests(unittest.TestCase):
    def test_parse_metrics_and_libtest_summary(self):
        out = (
            "running 1 test\n"
            "HILLCLIMB_METRIC name=shape_a us=12.500 gbps=410.25\n"
            "HILLCLIMB_METRIC name=total us=25.000 gbps=520.00\n"
            "test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured;\n"
        )
        metrics = hc.parse_metrics(out)
        self.assertAlmostEqual(metrics["shape_a"].us, 12.5)
        self.assertAlmostEqual(metrics["shape_a"].gbps, 410.25)
        self.assertAlmostEqual(metrics["total"].us, 25.0)
        ok, passed, failed = hc.parse_libtest_summary(out)
        self.assertTrue(ok)
        self.assertEqual((passed, failed), (3, 0))

    def test_zero_passed_tests_fails_verification_gate(self):
        ok, passed, failed = hc.parse_libtest_summary(
            "test result: ok. 0 passed; 0 failed; 2 ignored;"
        )
        self.assertFalse(ok)
        self.assertEqual((passed, failed), (0, 0))

    def test_interleaved_schedule_alternates_order(self):
        sched = hc.interleaved_schedule(4)
        self.assertEqual(
            [role for _, role in sched],
            ["base", "cand", "cand", "base", "base", "cand", "cand", "base"],
        )

    def test_rejects_fast_but_incorrect_candidate(self):
        # SG=4 is 50% faster but fails CPU-ref verification; SG=2 is 10% faster and passes.
        def timing(env):
            return {"8": 100.0, "4": 50.0, "2": 90.0}[env["SG"]]

        def verify(env):
            if env["SG"] == "4":
                return 101, "test result: FAILED. 4 passed; 1 failed; 0 ignored;"
            return 0, "test result: ok. 5 passed; 0 failed; 0 ignored;"

        runner = FakeRunner(timing, verify)
        climber = hc.HillClimber(
            runner=runner,
            knobs=[hc.Knob("SG", ("2", "4", "8"), "8")],
            probe_test="probe",
            verify_tests=["unit"],
            metric_name="total",
            repeats=4,
            warmup=0,
            min_speedup_pct=2.0,
            log_fn=lambda _msg: None,
        )
        winner = climber.run_coordinate_ascent(max_rounds=2)
        self.assertTrue(winner.accepted)
        self.assertEqual(winner.config, {"SG": "2"})
        self.assertAlmostEqual(winner.speedup_pct, 10.0, places=3)
        rejected = [r for r in climber.history if r.config == {"SG": "4"}]
        self.assertEqual(len(rejected), 1)
        self.assertFalse(rejected[0].verified)
        self.assertFalse(rejected[0].accepted)

    def test_coordinate_ascent_finds_joint_optimum(self):
        # Joint optimum is (A=2, B=4).
        table = {
            ("1", "1"): 100.0,
            ("2", "1"): 85.0,
            ("1", "4"): 92.0,
            ("2", "4"): 70.0,
        }
        runner = FakeRunner(lambda env: table[(env["A"], env["B"])])
        climber = hc.HillClimber(
            runner=runner,
            knobs=[
                hc.Knob("A", ("1", "2"), "1"),
                hc.Knob("B", ("1", "4"), "1"),
            ],
            probe_test="probe",
            verify_tests=["unit"],
            metric_name="total",
            repeats=4,
            warmup=0,
            min_speedup_pct=2.0,
            log_fn=lambda _msg: None,
        )
        winner = climber.run_coordinate_ascent(max_rounds=3)
        self.assertEqual(winner.config, {"A": "2", "B": "4"})
        self.assertTrue(winner.accepted)
        self.assertAlmostEqual(winner.speedup_pct, 30.0, places=3)

    def test_evolutionary_search_and_markdown_report(self):
        table = {
            ("1", "1"): 100.0,
            ("2", "1"): 95.0,
            ("1", "2"): 90.0,
            ("2", "2"): 75.0,
        }
        runner = FakeRunner(lambda env: table[(env["X"], env["Y"])])
        climber = hc.HillClimber(
            runner=runner,
            knobs=[
                hc.Knob("X", ("1", "2"), "1"),
                hc.Knob("Y", ("1", "2"), "1"),
            ],
            probe_test="probe",
            verify_tests=["unit"],
            metric_name="total",
            repeats=2,
            warmup=0,
            min_speedup_pct=2.0,
            log_fn=lambda _msg: None,
        )
        winner = climber.run_evolutionary(population=4, generations=2, seed=7)
        self.assertEqual(winner.config, {"X": "2", "Y": "2"})
        md = hc.format_markdown_report(
            {
                "demo": {
                    "description": "demo",
                    "probe_test": "probe",
                    "metric": "total",
                    "winner": hc.eval_result_to_dict(winner),
                    "history": [hc.eval_result_to_dict(r) for r in climber.history],
                }
            }
        )
        self.assertIn("## Preset: `demo`", md)
        self.assertIn("+25.00%", md)

    def test_kb_builder_restores_source_file_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "kernel.rs"
            src.write_text("const SG: usize = 8;\n", encoding="utf-8")
            knob = hc.Knob(
                name="SG",
                values=("4", "8"),
                default="8",
                kind="source_patch",
                file_path="kernel.rs",
                pattern=r"const SG: usize = \d+;",
                template="const SG: usize = {value};",
            )
            builder = hc.KbBuilder(root, "false", "lily_unit")
            with patch.object(hc.subprocess, "run") as mock_run:
                mock_run.return_value = hc.subprocess.CompletedProcess(
                    args=["kb"], returncode=1, stdout="", stderr="compile error"
                )
                with self.assertRaisesRegex(RuntimeError, "kb build failed"):
                    builder.build_patched([knob], {"SG": "4"}, root / "out")
            # File must be restored unconditionally.
            self.assertEqual(src.read_text(encoding="utf-8"), "const SG: usize = 8;\n")

    def test_parse_knob_spec_and_presets_valid(self):
        k = hc.parse_knob_spec("LILY_FOO=1,2,4:2")
        self.assertEqual((k.name, k.values, k.default), ("LILY_FOO", ("1", "2", "4"), "2"))
        for pr in hc.PRESETS.values():
            self.assertTrue(pr.verify_tests)
            for knob in pr.knobs:
                knob.validate()

    def test_hwlock_remote_command_formatting(self):
        runner = hc.Runner(binary="/var/tmp/lily_unit", hwlock_token="ewb-m5u.deadbeef")
        with patch.object(runner, "_run_cmd") as mock_cmd:
            mock_cmd.return_value = hc.subprocess.CompletedProcess(
                args=[], returncode=0, stdout="ok", stderr=""
            )
            rc, _ = runner.run_binary(["--ignored", "probe"], {"LILY_Q8_R1_SG": "4"})
            self.assertEqual(rc, 0)
            called = mock_cmd.call_args[0][0]
            self.assertEqual(called[:4], ["hwlock", "ssh", "ewb-m5u.deadbeef", "--"])
            self.assertIn("LILY_Q8_R1_SG=4", called[4])
            self.assertIn("/var/tmp/lily_unit", called[4])


if __name__ == "__main__":
    unittest.main()
