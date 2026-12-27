#!/usr/bin/env python3
"""Run one real checkpoint at a time, recording only aggregate measurements."""

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys
import tempfile

PHASES = ("prefill", "decode")
PLAIN_MODES = frozenset({
    "production_serial", "production_depth2_parked", "production_depth2_concurrent",
})
DIGEST_RE = re.compile(r"^[0-9a-f]{16}$")
STDERR_DIGEST_RE = re.compile(r"\bdigest=[0-9a-fA-F]+\b")
SYNTHETIC_KIND = "u32_golden_ratio_hash_mod_vocab"


@dataclass(frozen=True)
class Measurement:
    speeds: dict
    model: str
    decode_mode: str
    capabilities: dict | None
    digest: str = field(repr=False)
    tokens_bytes: bytes = field(repr=False)
    drafted: int | None = None
    accepted: int | None = None


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_pos(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _reject_constant(_token):
    raise ValueError("malformed JSON number")


def _prompt_kind(args):
    return "text_file" if args.prompt_text is not None else SYNTHETIC_KIND


def _redact(text, args):
    text = STDERR_DIGEST_RE.sub("digest=<redacted>", text)
    prompt = args.prompt_text
    if prompt is not None and str(prompt):
        for path in sorted({str(prompt), str(Path(prompt).resolve())}, key=len, reverse=True):
            text = text.replace(path, "<prompt-text>")
    return text


def _valid_counts(drafted, accepted):
    return _is_int(drafted) and _is_int(accepted) and 0 <= accepted <= drafted


def discover(binary, args):
    """Ask the prebuilt test executable which backends it actually contains."""
    text = run([binary, "--exact", "generation_backends", "--nocapture"], args, before_run=False)
    lines = re.findall(r"LILY_BACKENDS=(.+)$", text, re.MULTILINE)
    if len(lines) != 1:
        raise ValueError("missing backend list, rebuild test_engine_conformance")
    rows = json.loads(lines[0], parse_constant=_reject_constant)
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty or malformed backend list")
    checkpoints = {}
    for row in rows:
        if (not isinstance(row, list) or len(row) != 2
                or not all(isinstance(s, str) and s for s in row) or row[0] in checkpoints):
            raise ValueError("duplicate or malformed backend registration")
        checkpoints[row[0]] = row[1]
    return checkpoints


def run(command, args, *, before_run=True, private_output=False):
    if before_run and args.before_run:
        subprocess.run([args.before_run], check=True, timeout=30)
    extra = {"stderr": subprocess.PIPE} if private_output else {}
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, text=True,
                                timeout=args.timeout, check=False, **extra)
    except subprocess.TimeoutExpired as exc:
        # TimeoutExpired includes the entire command, including prompt paths.
        raise ValueError(f"{command[0]} timed out after {args.timeout}s") from exc
    if result.returncode:
        out = (result.stdout or "") + (result.stderr or "")
        if private_output:
            out = _redact(out, args)
        if out:
            print(out, file=sys.stderr, flush=True)
        raise ValueError(f"{command[0]} exited {result.returncode}")
    return result.stdout


def check_case(binary, case, args):
    text = run([binary, "--ignored", "--exact", "--test-threads=1", case], args)
    if not re.search(r"test result: ok\. 1 passed; 0 failed;", text):
        raise ValueError(f"missing or failed test {case}")


def parse_report(data, token_bytes, trace_meta, drafts, args):
    """Validate one lily-bench report and its --tokens-out trace in memory."""
    total = args.prompt_len + 1 + args.decode_steps
    if not isinstance(token_bytes, bytes) or len(token_bytes) != total * 4:
        raise ValueError("missing or wrong-length token trace")
    req = trace_meta.get("requests") if isinstance(trace_meta, dict) else None
    if (not isinstance(trace_meta, dict) or not _is_int(trace_meta.get("tokens"))
            or trace_meta["tokens"] != total or not isinstance(req, list) or len(req) != 1
            or not isinstance(req[0], list) or not all(_is_int(v) for v in req[0])
            or req[0] != [0, args.prompt_len, total]):
        raise ValueError("malformed token trace metadata")
    if not isinstance(data, dict) or not _is_int(data.get("schema_version")) or data["schema_version"] != 1:
        raise ValueError("malformed report schema")
    caps = data.get("capabilities")
    if caps is not None and not isinstance(caps, dict):
        raise ValueError("malformed capabilities")
    meta = data.get("meta")
    model = meta.get("model_id") if isinstance(meta, dict) else None
    if not isinstance(model, str) or not model.strip():
        raise ValueError("missing or malformed model_id")
    wl = data.get("workload")
    if not isinstance(wl, dict) or not _is_int(wl.get("decode_steps")) or wl["decode_steps"] != args.decode_steps:
        raise ValueError("missing or mismatched decode_steps")
    mode = wl.get("decode_mode")
    if drafts > 0 and mode != f"speculative_{drafts}_drafts":
        raise ValueError("mismatched speculative decode_mode")
    if drafts == 0 and (not isinstance(mode, str) or mode not in PLAIN_MODES):
        raise ValueError("invalid plain decode_mode")
    if wl.get("sampling") != "greedy":
        raise ValueError("expected greedy sampling")
    if wl.get("prompt_kind") != _prompt_kind(args):
        raise ValueError("mismatched prompt_kind")
    if not _is_int(wl.get("prompt_len")) or wl["prompt_len"] != args.prompt_len:
        raise ValueError("mismatched prompt_len")
    res = data.get("results")
    prefill = res.get("prefill") if isinstance(res, dict) else None
    decode = res.get("decode") if isinstance(res, dict) else None
    if not isinstance(prefill, dict) or not isinstance(decode, dict):
        raise ValueError("missing prefill or decode results")
    speeds = {}
    for phase, section in (("prefill", prefill), ("decode", decode)):
        if not _is_pos(section.get("tok_s")):
            raise ValueError(f"invalid {phase} throughput")
        speeds[phase] = float(section["tok_s"])
    if drafts == 0 and "first_token_id" not in prefill:
        raise ValueError("missing first_token_id")
    if "first_token_id" in prefill:
        trace_first = struct.unpack_from("<I", token_bytes, args.prompt_len * 4)[0]
        if not _is_int(prefill["first_token_id"]) or prefill["first_token_id"] != trace_first:
            raise ValueError("first_token_id mismatch with token trace")
    digest = decode.get("token_digest")
    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
        raise ValueError("missing or malformed token_digest")
    # lily-bench folds u32 token IDs, not individual bytes. Its digest
    # excludes the initial draw, which belongs to the prefill phase.
    computed = 0xcbf29ce484222325
    for token, in struct.iter_unpack("<I", memoryview(token_bytes)[(args.prompt_len + 1) * 4:]):
        computed = ((computed ^ token) * 0x100000001b3) & 0xffffffffffffffff
    if digest != f"{computed:016x}":
        raise ValueError("token_digest mismatch with token trace")
    drafted = accepted = None
    if drafts > 0:
        if not _is_int(decode.get("tokens")) or decode["tokens"] != args.decode_steps:
            raise ValueError("missing or mismatched speculative decode length")
        drafted, accepted = decode.get("drafted"), decode.get("accepted")
        if not _valid_counts(drafted, accepted):
            raise ValueError("missing or invalid speculative counts")
    return Measurement(speeds, model, mode, caps, digest, token_bytes, drafted, accepted)


def measure(binary, checkpoint, drafts, args):
    with tempfile.TemporaryDirectory() as directory:
        report, stem = Path(directory) / "run.json", Path(directory) / "tokens"
        cmd = [binary, "--model", checkpoint, "--prompt-len", str(args.prompt_len),
               "--decode-steps", str(args.decode_steps), "--drafts", str(drafts),
               "--tokens-out", str(stem), "--json-out", str(report)]
        if args.prompt_text is not None:
            cmd.extend(["--prompt-text", str(args.prompt_text)])
        run(cmd, args, private_output=True)
        try:
            data = json.loads(report.read_text(), parse_constant=_reject_constant)
            trace_meta = json.loads(Path(f"{stem}.json").read_text(), parse_constant=_reject_constant)
            token_bytes = Path(f"{stem}.u32").read_bytes()
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("missing or malformed benchmark output") from exc
    return parse_report(data, token_bytes, trace_meta, drafts, args)


def benchmark(args, checkpoint, drafts, row):
    binaries = [("candidate", args.bench)]
    if args.baseline:
        binaries.insert(0, ("baseline", args.baseline))
    samples = row["samples"] = {name: [] for name, _ in binaries}
    reference = None
    for repeat in range(args.repeats):
        for name, binary in (binaries if repeat % 2 == 0 else reversed(binaries)):
            sample = measure(binary, checkpoint, drafts, args)
            if reference is None:
                reference = sample
            else:
                check_parity(reference, sample)
            samples[name].append(sample.speeds)
            if name == "candidate":
                row["model"] = sample.model
                row["decode_mode"] = sample.decode_mode
                row["capabilities"] = sample.capabilities

    row["counts"] = {}
    row["median_tok_s"] = {}
    row["range_tok_s"] = {}
    for name, runs in samples.items():
        counts = {"runs": len(runs), "decoded_tokens": len(runs) * args.decode_steps}
        if drafts:
            counts.update(drafted=reference.drafted * len(runs),
                          accepted=reference.accepted * len(runs))
        row["counts"][name] = counts
        rates = {phase: [run[phase] for run in runs] for phase in PHASES}
        row["median_tok_s"][name] = {k: median(v) for k, v in rates.items()}
        row["range_tok_s"][name] = {k: [min(v), max(v)] for k, v in rates.items()}

    if args.baseline:
        med = row["median_tok_s"]
        row["change_percent"] = {
            k: 100 * (med["candidate"][k] / med["baseline"][k] - 1)
            for k in PHASES
        }
        row["paired"] = {}
        for phase in PHASES:
            changes = [100 * (candidate[phase] / base[phase] - 1)
                       for base, candidate in zip(samples["baseline"], samples["candidate"])]
            row["paired"][phase] = {
                "pairs": len(changes),
                "wins": sum(d > 0 for d in changes),
                "ties": changes.count(0),
                "losses": sum(d < 0 for d in changes),
                "change_percent_range": [min(changes), max(changes)],
            }
        if any(v < -args.max_regression for v in row["change_percent"].values()):
            raise ValueError("throughput outside tolerance")


def check_parity(reference, sample):
    # The digest covers only decode. Verification can also change the prefill
    # draw or the number of rejected proposals without changing that digest.
    if sample.model != reference.model:
        raise ValueError("model changed")
    if sample.decode_mode != reference.decode_mode:
        raise ValueError("decode mode changed")
    if sample.digest != reference.digest:
        raise ValueError("greedy token digest changed")
    if sample.tokens_bytes != reference.tokens_bytes:
        raise ValueError("prompt or token trace changed")
    if (sample.drafted, sample.accepted) != (reference.drafted, reference.accepted):
        raise ValueError("speculative counts changed")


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
    parser.add_argument("--prompt-text", type=Path, help="text file for lily-bench --prompt-text")
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.baseline and (not args.bench or args.repeats < 2 or args.repeats % 2):
        parser.error("--baseline requires --bench and an even number of repeats >= 2")
    if args.prompt_text is not None and not args.prompt_text.is_file():
        parser.error("--prompt-text must point to an existing file")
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
    results = {"prompt_len": args.prompt_len, "prompt_kind": _prompt_kind(args),
               "decode_steps": args.decode_steps, "max_regression_percent": args.max_regression, "cases": []}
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
                row["error"] = _redact(str(exc), args)
                print(f"Failed {case} ({row['error']})", flush=True)
            args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return int(any(not r["passed"] for r in results["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
