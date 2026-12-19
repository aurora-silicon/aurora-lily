#!/usr/bin/env python3
"""Run one real checkpoint at a time, recording only aggregate measurements."""

import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile


def discover(binary, args):
    """Ask the prebuilt test executable which backends it actually contains."""
    text = run([binary, "--exact", "generation_backends", "--nocapture"], args,
               before_run=False)
    lines = re.findall(r"LILY_BACKENDS=(.+)$", text, re.MULTILINE)
    if len(lines) != 1:
        raise ValueError("missing backend list, rebuild test_engine_conformance")
    rows = json.loads(lines[0])
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty or malformed backend list")
    checkpoints = {}
    for row in rows:
        if (not isinstance(row, list) or len(row) != 2
                or not all(isinstance(s, str) and s for s in row)
                or row[0] in checkpoints):
            raise ValueError("duplicate or malformed backend registration")
        checkpoints[row[0]] = row[1]
    return checkpoints


def run(command, args, *, before_run=True):
    if before_run and args.before_run:
        subprocess.run([args.before_run], check=True, timeout=30)
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True,
                            timeout=args.timeout, check=False)
    if result.returncode:
        print(result.stdout, file=sys.stderr, flush=True)
        raise ValueError(f"{command[0]} exited {result.returncode}")
    return result.stdout


def check_case(binary, case, args):
    text = run([binary, "--ignored", "--exact", "--test-threads=1", case], args)
    if not re.search(r"test result: ok\. 1 passed; 0 failed;", text):
        raise ValueError(f"missing or failed test {case}")


def measure(binary, checkpoint, drafts, args):
    with tempfile.TemporaryDirectory() as directory:
        report = Path(directory) / "run.json"
        run([binary, "--model", checkpoint, "--prompt-len", str(args.prompt_len),
             "--decode-steps", str(args.decode_steps), "--drafts", str(drafts),
             "--json-out", str(report)], args)
        data = json.loads(report.read_text())
    result = data["results"]
    speeds = {phase: result[phase]["tok_s"] for phase in ("prefill", "decode")}
    if any(not math.isfinite(v) or v <= 0 for v in speeds.values()):
        raise ValueError("invalid throughput")
    return (speeds, result["decode"]["token_digest"], data["meta"]["model_id"],
            data.get("capabilities"))


def benchmark(args, checkpoint, drafts, row):
    binaries = [("candidate", args.bench)]
    if args.baseline:
        binaries.insert(0, ("baseline", args.baseline))
    row["samples"] = {name: [] for name, _ in binaries}
    identity = None
    for repeat in range(args.repeats):
        for name, binary in (binaries if repeat % 2 == 0 else reversed(binaries)):
            speeds, digest, model, capabilities = measure(binary, checkpoint, drafts, args)
            if identity is None:
                identity = (model, digest)
            if not digest or (model, digest) != identity:
                raise ValueError("model or greedy token digest changed")
            row["samples"][name].append(speeds)
            if name == "candidate":
                row["model"] = model
                row["capabilities"] = capabilities
    row["median_tok_s"] = {
        name: {k: median(s[k] for s in samples) for k in ("prefill", "decode")}
        for name, samples in row["samples"].items()
    }
    if args.baseline:
        med = row["median_tok_s"]
        row["change_percent"] = {
            k: 100 * (med["candidate"][k] / med["baseline"][k] - 1)
            for k in ("prefill", "decode")
        }
        if any(v < -args.max_regression for v in row["change_percent"].values()):
            raise ValueError("throughput outside tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", action="append",
                        help="repeat to select backends, defaults to all compiled backends")
    parser.add_argument("--speculation", action="store_true",
                        help="also require a two-token drafter for each selection")
    parser.add_argument("--conformance", required=True)
    parser.add_argument("--bench", help="also measure the selected cases")
    parser.add_argument("--baseline", help="interleave a second lily-bench executable")
    parser.add_argument("--before-run", help="executable to run before each invocation")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--max-regression", type=float, default=5, help="percent")
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.baseline and (not args.bench or args.repeats < 2 or args.repeats % 2):
        parser.error("--baseline requires --bench and an even number of repeats >= 2")
    if (min(args.repeats, args.prompt_len, args.decode_steps, args.timeout) < 1
            or not 0 <= args.max_regression <= 100):
        parser.error("require positive counts and regression tolerance in [0, 100]")
    try:
        checkpoints = discover(args.conformance, args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    for backend in args.backend or []:
        if backend not in checkpoints:
            parser.error(f"unknown backend {backend!r}, choose from {', '.join(checkpoints)}")
    results = {"prompt_len": args.prompt_len, "decode_steps": args.decode_steps,
               "max_regression_percent": args.max_regression, "cases": []}
    for backend in args.backend or checkpoints:
        variable = checkpoints[backend]
        for drafts in ([0, 2] if args.speculation else [0]):
            case = backend + ("::speculation" if drafts else "::session")
            row = {"case": case, "passed": False}
            results["cases"].append(row)
            print(f"Running {case}", flush=True)
            try:
                checkpoint = os.environ.get(variable)
                if not checkpoint or not Path(checkpoint).exists():
                    raise ValueError(f"missing {variable}")
                check_case(args.conformance, case, args)
                row["conformance"] = True
                if args.bench:
                    benchmark(args, checkpoint, drafts, row)
                row["passed"] = True
            except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
                row["error"] = str(exc)
                print(f"Failed {case} ({exc})", flush=True)
            args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return int(any(not r["passed"] for r in results["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
