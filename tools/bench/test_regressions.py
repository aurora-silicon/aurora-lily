"""Protect conservative selection when models, paths and shaders change."""

import subprocess
import tempfile
import unittest
from unittest.mock import patch

import regressions as r


class SelectionTests(unittest.TestCase):
    def test_shared_and_unknown(self):
        for path in ("src/kernels/inkling2.rs", "src/kernels/glm53/gemv_launch.rs", "src/kernels/vulkan/new.comp",
                     "src/graph_ir/new_exec.rs", "Cargo.lock", "src/vulkan.rs"):
            selection = r.select([path])
            self.assertEqual(sum(map(len, selection["boards"].values())), 18)
            self.assertIn("review-uncovered-paths", selection["checks"])
            self.assertIn("qwen4-packed-replay-both-gates", selection["checks"])

    def test_shared_attention_and_specialization(self):
        for path in ("src/kernels/vulkan/inkling2_attn.comp", "src/kernels/gated_attention/m8.rs"):
            selection = r.select([path])
            self.assertEqual(selection["sessions"]["j716c"], ["glimmer::session", "inkling2::session"])
            self.assertEqual(set(selection["boards"]), set(r.BOARDS))
        self.assertEqual(r.select(["src/graph_ir/gemma4_exec/load/gguf.rs"])["boards"],
                         {"j716c": ["gemma"]})

    def test_embedded_documents(self):
        self.assertEqual(r.select(["docs/server.md"])["checks"], ["docs"])
        self.assertEqual(r.select(["docs/performance.md"])["checks"], ["docs", "test_tokenizer"])
        readme = r.select(["README.md"])
        self.assertEqual(readme["boards"], {})
        self.assertEqual(readme["checks"], ["docs", "test_speculative_flash", "test_tokenizer"])

    def test_mixed(self):
        paths = ["docs/performance.md", "tools/bench/regressions.py"]
        self.assertEqual(r.select(paths)["boards"], {})
        mixed = r.select(paths + ["src/graph_ir/qwen4exp_exec/mod.rs"])
        self.assertIn("bench-tools", mixed["checks"])
        self.assertEqual(mixed["boards"]["j313"], ["iq"])
        self.assertIn("qwen4-packed-replay-both-gates", mixed["checks"])

    def test_rename_and_unusual_filename(self):
        with tempfile.TemporaryDirectory() as root, patch.object(r, "ROOT", r.Path(root)):
            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
            git("init", "-q")
            path = r.ROOT / "src/graph_ir/glimmer_exec.rs"
            path.parent.mkdir(parents=True)
            path.write_text("fixture")
            git("add", ".")
            before = subprocess.check_output(["git", "write-tree"], cwd=root).strip().decode()
            path.rename(path.with_name("mistral5_exec.rs"))
            (r.ROOT / "with\nspace").touch()
            git("add", "-A")
            after = subprocess.check_output(["git", "write-tree"], cwd=root).strip().decode()
            changed = r.changes(before, after)
            self.assertCountEqual(changed, ["src/graph_ir/glimmer_exec.rs",
                                            "src/graph_ir/mistral5_exec.rs", "with\nspace"])


if __name__ == "__main__":
    unittest.main()
