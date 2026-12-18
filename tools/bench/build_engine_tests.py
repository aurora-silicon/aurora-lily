#!/usr/bin/env python3
"""Bundle the exact Cargo test artifacts and tracked fixtures for a GPU host."""

import argparse
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
RELEASE_BINS = {"lily", "lily-bench", "lily-probe"}
FIXTURES = [
    "tests/goldens", "tools/reference/goldens", "tools/reference/images",
    "tools/bench/expert-usage-qwen38-flash-next.json", "dashboard/src/api/fixtures.ts",
]


def build(args):
    command = ["cargo", "test", "--locked", "--lib", "--test", "test_engine_conformance",
               "--no-run", "--message-format=json-render-diagnostics"]
    if args.target:
        command.extend(["--target", args.target])
    if args.release:
        command.append("--release")
    # Use this invocation's artifacts. A warm target directory can have
    # several binaries for the same test with different features or flags.
    artifacts = {}
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            msg = json.loads(line)
            if msg["reason"] != "compiler-artifact" or not msg["executable"]:
                continue
            name = msg["target"]["name"]
            kinds = msg["target"]["kind"]
            if msg["profile"]["test"]:
                if name == "lily" and "lib" in kinds:
                    artifacts["lily-unit"] = msg["executable"]
                elif name == "test_engine_conformance" and "test" in kinds:
                    artifacts[name] = msg["executable"]
            elif args.release and "bin" in kinds and name in RELEASE_BINS:
                # Cargo builds the package binaries for the integration test.
                artifacts[name] = msg["executable"]
        if proc.wait():
            raise SystemExit(proc.returncode)
    required = {"lily-unit", "test_engine_conformance"}
    if args.release:
        required.update(RELEASE_BINS)
    if required - artifacts.keys():
        raise SystemExit(f"missing Cargo artifacts: {sorted(required - artifacts.keys())}")
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", help="Cargo target triple")
    parser.add_argument("--release", action="store_true", help="include the release server, benchmark and probe")
    parser.add_argument("--output", required=True, type=Path, help="destination .tar.gz")
    args = parser.parse_args()
    artifacts = build(args)
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--error-unmatch", "--", *FIXTURES], cwd=ROOT,
    ).decode().rstrip("\0").split("\0")
    with tarfile.open(args.output, "w:gz", compresslevel=1) as bundle:
        for name, path in artifacts.items():
            bundle.add(path, arcname=name)
        bundle.add(ROOT / "tools/bench/engine_matrix.py", arcname="engine_matrix.py")
        for path in paths:
            bundle.add(ROOT / path, arcname="lily-test-data/" + path, recursive=False)


if __name__ == "__main__":
    main()
