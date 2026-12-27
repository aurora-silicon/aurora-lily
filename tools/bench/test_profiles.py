"""Regression profile tests. These need no model weights or GPU."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from profiles import BOARDS, prepare, prompt_bytes


class ProfileTests(unittest.TestCase):
    def test_fixed_inputs(self):
        import hashlib
        for name, digest in {
            "code": "0e2a10619f69e9b568e63901f1c7adfe49967f9b4c24ed23623278a67f7ee868",
            "independent": "5877f0d9bc181b93bba3c4740119d537e642f2898bb27e0e057279f4f355f7c9",
            "prose": "19f90e28a0b2fae87cde5ece7b549817ee2e9dd28d1d27be4f8b9c6550969c2f",
        }.items():
            self.assertEqual(hashlib.sha256(prompt_bytes(name)).hexdigest(), digest)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "new"
        self.args = dict(output=self.output, remote=Path("/private/work"), machine="lab",
                         models={"glimmer-q4": "/target", "glimmer-dflash2": "/assistant"},
                         base="a" * 40, head="b" * 40, pairs=5)
        self.selected = {k: v for k, v in BOARDS["j716c"].items() if k.startswith("long-")}

    def test_no_partial_plans_for_missing_assistant_or_bad_count(self):
        for arg in [dict(models={"glimmer-q4": "/target"}), dict(pairs=2), dict(pairs=6)]:
            with self.assertRaises(ValueError):
                prepare(self.selected, **(self.args | arg))
            self.assertFalse(self.output.exists())

    @patch("profiles.prompt_bytes", return_value=b"public")
    @patch("profiles.subprocess.run")
    def test_long_comparisons_differ_only_in_prompt_and_destination(self, run, _):
        prepare(self.selected, **self.args)
        self.assertEqual(run.call_count, 2)
        for call, name in zip(run.call_args_list, ("code", "independent")):
            command = call.args[0]
            for flag, value in [("--prompt-text", "/private/work/" + name),
                                ("--prompt-len", "16384"), ("--dflash2", "/assistant"),
                                ("--pairs", "5"), ("--drafts", "5")]:
                self.assertEqual(command[command.index(flag) + 1], value)
        self.assertEqual(len(json.loads((self.output / "manifest.json").read_text())["profiles"]), 2)
        with self.assertRaises(FileExistsError):
            prepare(self.selected, **self.args)


if __name__ == "__main__":
    unittest.main()
