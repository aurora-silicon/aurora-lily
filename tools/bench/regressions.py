#!/usr/bin/env python3
"""Select correctness checks and prepare GPU profiles for a committed diff."""

import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path
import subprocess

from profiles import BOARDS, ROOT, prepare

# Narrow only paths with known consumers. In particular, historically named
# kernel modules such as glm53 serve several unrelated families.
FAMILIES = frozenset(p.backend for board in BOARDS.values() for p in board.values())
ATTENTION = ("src/kernels/gated_attention.rs", "src/kernels/gated_attention/*",
             "src/kernels/vulkan/inkling2_attn*", "tests/unit/kernels/gated_attention*")


def impact(path):
    # These tracked documents are also compiled into checkpoint tests.
    if path in ("README.md", "docs/performance.md"):
        tests = {"docs", "test_tokenizer"}
        if path == "README.md":
            tests.add("test_speculative_flash")
        return set(), tests
    if (path.startswith("docs/") and path.endswith(".md")) or path == "CONTRIBUTING.md":
        return set(), {"docs"}
    if path.startswith("tools/bench/") and path.endswith(".py"):
        return set(), {"bench-tools"}
    if any(fnmatchcase(path, pattern) for pattern in ATTENTION):
        return {"glimmer", "inkling2"}, {"gated-attention"}
    for backend in FAMILIES:
        root = f"src/graph_ir/{backend}_exec"
        if path == root + ".rs" or path.startswith(root + "/"):
            return {backend}, {backend}
    # Includes new backends, deleted files, shared shaders and build scripts.
    return FAMILIES, {"shared-or-unknown"}


def select(paths):
    families, checks = set(), set()
    reasons = {}
    for path in paths:
        models, tags = impact(path)
        families.update(models)
        checks.update(tags)
        reasons[path] = sorted(tags)
    if families:
        checks.update(["fmt", "strict-clippy", "core", "server", "prefill_gemm_opt",
                       "r2_generic_opt", "checkpoint-sessions"])
    if "qwen4exp" in families:
        checks.add("qwen4-packed-replay-both-gates")
    if "shared-or-unknown" in checks:
        checks.update(["review-uncovered-paths", "cpu-reference-and-fallbacks"])
    if families & {"glimmer", "inkling2"}:
        checks.add("gated-attention")
    if families:
        checks.add("speculation-with-supported-drafter")
    boards = {}
    for board, profiles in BOARDS.items():
        cases = [name for name, p in profiles.items() if p.backend in families]
        if cases:
            boards[board] = cases
    sessions = {board: sorted({BOARDS[board][k].backend + "::session" for k in cases})
                for board, cases in boards.items()}
    return dict(checks=sorted(checks), sessions=sessions, boards=boards, reasons=reasons)


def revision(ref):
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
        cwd=ROOT, text=True).strip()


def changes(base, head):
    # Decompose renames so the old and the new consumer both get tested.
    data = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-only", "-z", base, head, "--"], cwd=ROOT)
    return [p.decode(errors="surrogateescape") for p in data.split(b"\0") if p]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--prepare", metavar="DIR", type=Path)
    parser.add_argument("--board", choices=BOARDS)
    parser.add_argument("--machine")
    parser.add_argument("--models", type=Path, help="private JSON mapping of keys to target paths")
    parser.add_argument("--remote", type=Path, help="absolute staging directory on the target")
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    staging = (args.board, args.machine, args.models, args.remote)
    if bool(args.prepare) != all(staging) or (not args.prepare and any(staging)):
        parser.error("supply --prepare, --board, --machine, --models and --remote together")
    try:
        base, head = revision(args.base), revision(args.head)
        report = select(changes(base, head))
        report.update(base=base, head=head)
        if args.prepare:
            models = json.loads(args.models.read_text())
            if not isinstance(models, dict):
                raise ValueError("expected a JSON object of checkpoint paths")
            selected = {k: BOARDS[args.board][k] for k in report["boards"].get(args.board, [])}
            prepare(selected, base=base, head=head, machine=args.machine, models=models,
                    remote=args.remote, output=args.prepare, pairs=args.pairs)
        print(json.dumps(report, indent=2))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
