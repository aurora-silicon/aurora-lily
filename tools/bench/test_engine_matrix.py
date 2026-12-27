"""Host-only checks for the checkpoint and speed gates."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import engine_matrix as matrix


def make_trace(prompt_len=4, decode_steps=3, first=77):
    tokens = list(range(1, prompt_len + 1)) + [first] + list(range(10, 10 + decode_steps))
    raw = struct.pack(f"<{len(tokens)}I", *tokens)
    meta = {"tokens": len(tokens), "requests": [[0, prompt_len, len(tokens)]]}
    return raw, meta


def make_report(*, drafts=0, decode_steps=3, prompt_len=4, digest="2fd422189d0b00aa",
                mode=None, first=77, drafted=6, accepted=2, speed=50.0, **wl_extra):
    wl = {"decode_steps": decode_steps,
          "decode_mode": mode or (f"speculative_{drafts}_drafts" if drafts else "production_depth2_parked"),
          "sampling": "greedy", "prompt_len": prompt_len,
          "prompt_kind": matrix.SYNTHETIC_KIND, **wl_extra}
    prefill = {"tok_s": 500.0}
    if first is not None:
        prefill["first_token_id"] = first
    decode = {"tok_s": speed, "token_digest": digest}
    if drafts:
        decode.update(tokens=decode_steps, drafted=drafted, accepted=accepted)
    return {"schema_version": 1, "capabilities": {}, "meta": {"model_id": "model"},
            "workload": wl, "results": {"prefill": prefill, "decode": decode}}


class EngineMatrixTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(
            baseline="old", bench="new", repeats=4, max_regression=5,
            before_run=None, timeout=1, prompt_len=4, prompt_text=None, decode_steps=3,
        )

    @patch.object(matrix, "run")
    def test_discovers_only_compiled_backends(self, run):
        run.return_value = 'LILY_BACKENDS=[["glimmer","LILY_GLIMMER_GGUF"]]\n'
        self.assertEqual(matrix.discover("suite", self.args), {"glimmer": "LILY_GLIMMER_GGUF"})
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

    def test_parse_report_validates_strictly_and_handles_missing_spec_first_token(self):
        raw, meta = make_trace()
        spec = matrix.parse_report(make_report(drafts=2, first=None), raw, meta, 2, self.args)
        self.assertEqual((spec.drafted, spec.accepted), (6, 2))
        self.assertNotIn("2fd422189d0b00aa", repr(spec))
        self.assertNotIn("77", repr(spec))

        bad = [
            (make_report(), raw[:-4], meta, 0),
            (make_report(), raw, {"tokens": 8, "requests": [[0, 3, 8]]}, 0),
            (make_report(first=None), raw, meta, 0),
            (make_report(digest="0123456789abcdef"), raw, meta, 0),
            (make_report(first=78), raw, meta, 0),
            (make_report(drafts=2, mode="speculative_3_drafts"), raw, meta, 2),
            (make_report(mode="batched_rows"), raw, meta, 0),
            (make_report(drafts=2, drafted=2, accepted=3), raw, meta, 2),
            (make_report(drafts=2, drafted=True, accepted=0), raw, meta, 2),
            (make_report(digest="BAD"), raw, meta, 0),
            (make_report(speed=float("nan")), raw, meta, 0),
            (make_report(prompt_kind="text_file"), raw, meta, 0),
            (make_report(sampling="server_defaults"), raw, meta, 0),
            ({**make_report(drafts=2), "results": {"prefill": {"tok_s": 500.0},
              "decode": {"tok_s": 50.0, "token_digest": "2fd422189d0b00aa"}}}, raw, meta, 2),
        ]
        for data, trace, tmeta, drafts in bad:
            with self.assertRaises(ValueError):
                matrix.parse_report(data, trace, tmeta, drafts, self.args)

    @patch.object(matrix, "measure")
    def test_interleaves_reports_counts_paired_stats_and_keeps_private(self, measure):
        raw, _ = make_trace()
        self.args.repeats = 2
        def m(speed, drafted, accepted):
            return matrix.Measurement(
                speeds={"prefill": 500.0, "decode": speed}, model="model",
                decode_mode="speculative_2_drafts", capabilities={},
                digest="2fd422189d0b00aa", tokens_bytes=raw, drafted=drafted, accepted=accepted,
            )
        measure.side_effect = [m(50.0, 6, 2), m(55.0, 6, 2), m(51.0, 6, 2), m(52.0, 6, 2)]
        row = {}
        matrix.benchmark(self.args, "checkpoint", 2, row)
        self.assertEqual([c.args[0] for c in measure.call_args_list], ["old", "new", "new", "old"])
        self.assertEqual(row["counts"]["baseline"], {"runs": 2, "decoded_tokens": 6,
                                                     "drafted": 12, "accepted": 4})
        self.assertEqual(row["counts"]["candidate"]["accepted"], 4)
        self.assertEqual(row["range_tok_s"]["baseline"]["decode"], [50.0, 52.0])
        self.assertEqual(row["paired"]["decode"]["wins"], 1)
        self.assertEqual(row["paired"]["decode"]["losses"], 1)
        self.assertEqual(row["paired"]["decode"]["pairs"], 2)
        self.assertNotIn("2fd422189d0b00aa", repr(row))
        for changed in [m(55.0, 6, 1), m(55.0, 7, 2)]:
            measure.side_effect = [m(50.0, 6, 2), changed]
            with self.assertRaisesRegex(ValueError, "speculative counts changed"):
                matrix.benchmark(self.args, "checkpoint", 2, {})

    @patch.object(matrix, "measure")
    def test_throughput_and_identity_gates_are_independent(self, measure):
        raw, _ = make_trace()
        other_raw, _ = make_trace(first=99)
        def m(speed, dig="2fd422189d0b00aa", trace=raw, model="model", mode="production_depth2_parked"):
            return matrix.Measurement(
                speeds={"prefill": 500.0, "decode": speed}, model=model, decode_mode=mode,
                capabilities={}, digest=dig, tokens_bytes=trace,
            )
        self.args.repeats = 2
        for cand, error in [(m(40.0), "throughput"), (m(60.0, dig="fedcba9876543210"), "digest"),
                            (m(60.0, trace=other_raw), "trace"), (m(60.0, model="other"), "model"),
                            (m(60.0, mode="production_serial"), "decode mode")]:
            base = m(50.0)
            measure.side_effect = [base, cand, cand, base]
            with self.assertRaisesRegex(ValueError, error) as ctx:
                matrix.benchmark(self.args, "checkpoint", 0, {})
            self.assertNotIn("fedcba9876543210", str(ctx.exception))

    def test_measure_uses_tokens_out_prompt_text_and_redacts_stderr(self):
        with tempfile.TemporaryDirectory() as directory:
            prompt = Path(directory) / "secret-prompt.txt"
            prompt.write_text("private")
            self.args.prompt_text = prompt
            raw, meta = make_trace()
            report = make_report(prompt_kind="text_file", prompt_len=4)
            def fake_run(cmd, **kwargs):
                self.assertIn("--tokens-out", cmd)
                self.assertEqual(cmd[cmd.index("--prompt-text") + 1], str(prompt))
                self.assertEqual(kwargs.get("stderr"), subprocess.PIPE)
                stem = Path(cmd[cmd.index("--tokens-out") + 1])
                Path(cmd[cmd.index("--json-out") + 1]).write_text(json.dumps(report))
                Path(f"{stem}.json").write_text(json.dumps(meta))
                Path(f"{stem}.u32").write_bytes(raw)
                return subprocess.CompletedProcess(cmd, 0, "", "digest=2fd422189d0b00aa\n")
            with patch.object(matrix.subprocess, "run", side_effect=fake_run):
                sample = matrix.measure("lily-bench", "ckpt", 0, self.args)
            self.assertEqual(sample.tokens_bytes, raw)
            alias = Path(directory) / "alias"
            alias.symlink_to(prompt)
            self.args.prompt_text = alias
            redacted = matrix._redact(f"{alias} {prompt} digest=2fd422189d0b00aa", self.args)
            self.assertNotIn(str(alias), redacted)
            self.assertNotIn("secret-prompt", redacted)
            self.assertNotIn("2fd422189d0b00aa", redacted)


if __name__ == "__main__":
    unittest.main()
