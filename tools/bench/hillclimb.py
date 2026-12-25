#!/usr/bin/env python3
"""Correctness-gated GPU micro-kernel hill-climbing and autotuning harness.

Inspired by mlx.fast / dwijen.com kernel autotuners, this script searches over
dispatch parameters (runtime ``LILY_*`` environment variables), Vulkan shader
compile-time defines (fast ``glslc`` + ``LILY_VK_SHADER_DIR`` overrides), or
full ``kb`` incremental rebuilds. Every candidate must pass its CPU-reference
or bit-exactness unit test gate before being accepted, and timing always uses
interleaved A/B execution (baseline vs. candidate) with median + IQR statistics
to reject thermal and DVFS drift.

Works locally against a compiled ``lily_unit`` binary or remotely over
``hwlock ssh <token>`` against ``ewb-m5u`` / ``ewb-m5``. Output reports default
to ``/tmp`` so the repository stays clean.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


METRIC_RE = re.compile(
    r"HILLCLIMB_METRIC\s+name=(?P<name>\S+)\s+us=(?P<us>[0-9eE.+\-]+)"
    r"(?:\s+gbps=(?P<gbps>[0-9eE.+\-]+))?"
)
TEST_SUMMARY_RE = re.compile(
    r"test result:\s*(?P<status>\w+)\.\s*(?P<passed>\d+)\s+passed;\s*"
    r"(?P<failed>\d+)\s+failed;\s*(?P<ignored>\d+)\s+ignored;"
)
MAX_DIFF_RE = re.compile(r"max_abs_diff=(?P<diff>[0-9eE.+\-]+)")


@dataclass(frozen=True)
class Knob:
    """One tunable parameter and its ordered discrete search domain."""

    name: str
    values: tuple[str, ...]
    default: str
    kind: str = "env"  # "env", "shader_define", or "source_patch"
    # Optional metadata for source_patch / shader_define knobs:
    file_path: str | None = None
    pattern: str | None = None
    template: str | None = None

    def validate(self) -> None:
        if not self.values:
            raise ValueError(f"knob {self.name!r} has an empty domain")
        if self.default not in self.values:
            raise ValueError(
                f"knob {self.name!r} default {self.default!r} not in {self.values}"
            )
        if self.kind not in ("env", "shader_define", "source_patch"):
            raise ValueError(f"knob {self.name!r} has invalid kind {self.kind!r}")


@dataclass(frozen=True)
class Preset:
    """Built-in search specification for a shared Lily kernel family."""

    name: str
    description: str
    probe_test: str
    verify_tests: tuple[str, ...]
    metric: str
    knobs: tuple[Knob, ...]


PRESETS: dict[str, Preset] = {
    "quant": Preset(
        name="quant",
        description="Shared affine Q8 decode GEMV (quant_r1_i8 / quant_r1_i8_sets / LM head)",
        probe_test="kernels::quant::tests::quant_r1_i8_decode_timing",
        verify_tests=(
            "kernels::quant::tests::gemv_q8_matches_cpu",
            "kernels::quant::tests::gemv_quant_sets_match_separate_bits",
        ),
        metric="qwen4_weighted",
        knobs=(
            Knob("LILY_Q8_R1_SG", ("1", "2", "4", "8", "16"), "8"),
            Knob("LILY_Q8_R1_SMALL_SG", ("1", "2", "4", "8"), "8"),
            Knob("LILY_Q8_R1_LMHEAD_SG", ("1", "2", "4", "8", "16"), "8"),
            Knob("LILY_QWEN4_Q8_R4", ("0", "1"), "0"),
        ),
    ),
    "qwen-gguf": Preset(
        name="qwen-gguf",
        description="Shared GGUF Q4_K / Q8_0 decode GEMV (Qwen3.5 / Gemma 4 / GLM 5.3)",
        probe_test="kernels::qwen_gguf::tests::qwen_gguf_decode_hillclimb_timing",
        verify_tests=(
            "kernels::qwen_gguf::tests::gemv_sets_match_cpu_for_every_type_width_and_row_count",
        ),
        metric="total",
        knobs=(
            Knob("LILY_QG_Q4K_MODE", ("k4_i8_r2", "r2"), "k4_i8_r2"),
            Knob("LILY_QG_Q4K_SG", ("1", "2", "4", "8"), "2"),
            Knob("LILY_QG_Q8_R", ("1", "2", "4"), "1"),
            Knob("LILY_QG_Q8_SG", ("1", "2", "4", "8"), "4"),
        ),
    ),
    "moe": Preset(
        name="moe",
        description="Shared MoE gather decode (Q8 + Q4 gate_up and down_combine)",
        probe_test="kernels::moe::tests::moe_decode_hillclimb_timing",
        verify_tests=(
            "kernels::moe::tests::gather_gemv_q4_default_dispatch_matches_reference",
            "kernels::moe::tests::gather_gemv_q8_matches_cpu_and_variants_bit_identical",
            "kernels::moe::tests::moe_q8_down_combine_hc_inject_matches_unfused_bits",
        ),
        metric="q8_pair",
        knobs=(
            Knob("LILY_MOE_GU_SG", ("1", "2", "4", "8"), "1"),
            Knob("LILY_MOE_DOWN_ROWS", ("4", "8", "16"), "16"),
            Knob("LILY_QWEN4_MOE_M1_I8", ("1", "0"), "1"),
        ),
    ),
    "norm": Preset(
        name="norm",
        description="Shared add_rmsnorm_bf16 & rmsnorm_bf16 decode kernels",
        probe_test="kernels::norm::tests::norm_decode_hillclimb_timing",
        verify_tests=("kernels::norm::tests::",),
        metric="total",
        knobs=(
            Knob("LILY_NORM_H2048_VEC", ("0", "1"), "0"),
            Knob("LILY_NORM_VEC4", ("0", "1"), "0"),
            Knob("LILY_NORM_TG", ("64", "128", "256", "512"), "256"),
        ),
    ),
    "sample": Preset(
        name="sample",
        description="Large-vocab (V=248320) argmax_f32 / argmax_rows / top-p sampling",
        probe_test="kernels::sample::tests::argmax_sample_hillclimb_timing",
        verify_tests=(
            "kernels::elementwise::tests::argmax_f32_stages_match_first_max_reference",
            "kernels::elementwise::tests::argmax_f32_v4_matches_reference",
            "kernels::sample::tests::greedy_verification_matches_scalar_for_ragged_rows",
            "kernels::sample::tests::draws_match_the_cpu_reference",
        ),
        metric="total",
        knobs=(
            Knob("LILY_ARGMAX_GROUPS", ("32", "64", "80", "128", "160", "256"), "64"),
            Knob("LILY_ARGMAX_VEC4", ("0", "1"), "0"),
            Knob(
                "LILY_SAMPLE_PREP_GROUPS",
                ("32", "64", "80", "128", "160", "256"),
                "64",
            ),
            Knob("LILY_SAMPLE_LOCAL_GROUPS", ("32", "64", "80", "128", "160"), "64"),
        ),
    ),
}


@dataclass
class MetricSample:
    name: str
    us: float
    gbps: float | None = None


@dataclass
class EvalResult:
    config: dict[str, str]
    verified: bool
    verify_passed: int
    verify_error: str | None
    baseline_us: list[float] = field(default_factory=list)
    candidate_us: list[float] = field(default_factory=list)
    baseline_median_us: float | None = None
    baseline_iqr_us: float | None = None
    candidate_median_us: float | None = None
    candidate_iqr_us: float | None = None
    speedup_pct: float | None = None
    wins: int = 0
    repeats: int = 0
    per_metric_baseline: dict[str, float] = field(default_factory=dict)
    per_metric_candidate: dict[str, float] = field(default_factory=dict)
    accepted: bool = False


def percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile over a non-empty sorted list."""
    if not sorted_vals:
        raise ValueError("empty sample list")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def median_and_iqr(samples: list[float]) -> tuple[float, float]:
    if not samples:
        raise ValueError("cannot compute median/IQR of empty samples")
    s = sorted(samples)
    med = statistics.median(s)
    iqr = percentile(s, 0.75) - percentile(s, 0.25)
    return med, iqr


def parse_metrics(output: str, metric_regex: re.Pattern[str] = METRIC_RE) -> dict[str, MetricSample]:
    """Parse ``HILLCLIMB_METRIC`` lines from probe stdout/stderr."""
    metrics: dict[str, MetricSample] = {}
    for match in metric_regex.finditer(output):
        gd = match.groupdict()
        name = gd.get("name", "metric")
        us = float(gd["us"])
        gbps_str = gd.get("gbps")
        gbps = float(gbps_str) if gbps_str is not None else None
        metrics[name] = MetricSample(name=name, us=us, gbps=gbps)
    return metrics


def parse_libtest_summary(output: str) -> tuple[bool, int, int]:
    """Parse Rust libtest summary line; returns (ok, passed, failed)."""
    passed_total = 0
    failed_total = 0
    found = False
    for m in TEST_SUMMARY_RE.finditer(output):
        found = True
        passed_total += int(m.group("passed"))
        failed_total += int(m.group("failed"))
    if not found:
        return False, 0, 0
    return (failed_total == 0 and passed_total > 0), passed_total, failed_total


def interleaved_schedule(repeats: int) -> list[tuple[int, str]]:
    """Return balanced ABBA / BAAB interleaved pairs for ``repeats`` rounds.

    Each round produces two runs: one ``"base"`` and one ``"cand"``. Alternating
    order per round cancels linear thermal or DVFS drift.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    schedule: list[tuple[int, str]] = []
    for r in range(repeats):
        pair = ("base", "cand") if (r % 2 == 0) else ("cand", "base")
        for role in pair:
            schedule.append((r, role))
    return schedule


class Runner:
    """Executes test/probe binaries locally or remotely via ``hwlock ssh``."""

    def __init__(
        self,
        binary: str,
        hwlock_token: str | None = None,
        before_run: str | None = None,
        timeout: int = 300,
        remote_stage_dir: str = "/var/tmp/lily-hillclimb-spv",
    ) -> None:
        self.binary = binary
        self.hwlock_token = hwlock_token
        self.before_run = before_run
        self.timeout = timeout
        self.remote_stage_dir = remote_stage_dir

    def _run_cmd(self, cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=False,
        )

    def run_binary(
        self,
        args: list[str],
        env_overrides: dict[str, str],
        run_before_hook: bool = False,
    ) -> tuple[int, str]:
        if run_before_hook and self.before_run:
            if self.hwlock_token:
                hook_cmd = ["hwlock", "ssh", self.hwlock_token, "--", self.before_run]
            else:
                hook_cmd = ["bash", "-lc", self.before_run]
            hook = self._run_cmd(hook_cmd)
            if hook.returncode != 0:
                raise RuntimeError(
                    f"before-run hook failed ({hook.returncode}): {hook.stderr.strip()}"
                )

        if self.hwlock_token:
            for k in env_overrides:
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                    raise ValueError(f"invalid env var name: {k!r}")
            env_prefix = " ".join(
                f"{k}={shlex.quote(v)}" for k, v in sorted(env_overrides.items())
            )
            bin_cmd = " ".join(shlex.quote(x) for x in [self.binary, *args])
            remote_cmd = f"{env_prefix} {bin_cmd}".strip()
            proc = self._run_cmd(
                ["hwlock", "ssh", self.hwlock_token, "--", remote_cmd]
            )
        else:
            env = os.environ.copy()
            env.update(env_overrides)
            proc = self._run_cmd([self.binary, *args], env=env)
        return proc.returncode, proc.stdout + "\n" + proc.stderr

    def stage_shader_dir(self, local_dir: Path) -> str:
        """Make compiled ``.spv`` files visible to the target host."""
        if not self.hwlock_token:
            return str(local_dir)
        # Ensure remote directory exists and sync only the .spv files.
        mk = self._run_cmd(
            [
                "hwlock",
                "ssh",
                self.hwlock_token,
                "--",
                f"mkdir -p {shlex.quote(self.remote_stage_dir)}",
            ]
        )
        if mk.returncode != 0:
            raise RuntimeError(f"remote mkdir failed: {mk.stderr.strip()}")
        sync = self._run_cmd(
            [
                "hwlock",
                "run",
                self.hwlock_token,
                "--",
                "bash",
                "-lc",
                f'rsync -az --delete -e "$HWLOCK_SSH" '
                f'{shlex.quote(str(local_dir))}/ '
                f'"$HWLOCK_HOST":{shlex.quote(self.remote_stage_dir)}/',
            ]
        )
        if sync.returncode != 0:
            raise RuntimeError(f"rsync shaders failed: {sync.stderr.strip()}")
        return self.remote_stage_dir

    def stage_binary(self, local_binary: Path) -> str:
        """Stage a ``kb``-rebuilt binary locally or over ``hwlock``."""
        if not self.hwlock_token:
            return str(local_binary)
        remote_dir = str(Path(self.binary).parent)
        remote_tmp = f"{self.binary}.cand"
        sync = self._run_cmd(
            [
                "hwlock",
                "run",
                self.hwlock_token,
                "--",
                "bash",
                "-lc",
                f'rsync -az -e "$HWLOCK_SSH" {shlex.quote(str(local_binary))} '
                f'"$HWLOCK_HOST":{shlex.quote(remote_tmp)}',
            ]
        )
        if sync.returncode != 0:
            raise RuntimeError(
                f"rsync binary to {remote_dir} failed: {sync.stderr.strip()}"
            )
        return remote_tmp


class ShaderBuilder:
    """Fast per-shader ``glslc`` compiler for ``LILY_VK_SHADER_DIR`` sweeps."""

    def __init__(
        self,
        shader_src: Path,
        kernels: list[str],
        include_dir: Path | None = None,
        glslc: str = "glslc",
    ) -> None:
        self.shader_src = shader_src
        self.kernels = kernels
        self.include_dir = include_dir or shader_src.parent
        self.glslc = glslc

    def compile(self, defines: dict[str, str], out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        for kernel in self.kernels:
            spv_path = out_dir / f"{kernel}.spv"
            cmd = [
                self.glslc,
                "-O",
                "--target-env=vulkan1.3",
                f"-I{self.include_dir}",
                f"-DKERNEL_{kernel}",
                *(f"-D{k}={v}" for k, v in sorted(defines.items())),
                "-o",
                str(spv_path),
                str(self.shader_src),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"glslc failed for {kernel} ({defines}): {proc.stderr.strip()}"
                )
        return out_dir


class KbBuilder:
    """Incremental ``kb`` builder for Rust/shader compile-constant sweeps.

    Temporarily patches tracked source files according to ``source_patch`` knobs,
    invokes ``kb run --get ...``, and unconditionally restores the working tree
    in a ``finally`` block.
    """

    def __init__(
        self,
        repo_root: Path,
        kb_command: str,
        artifact_relpath: str,
        timeout: int = 1800,
    ) -> None:
        self.repo_root = repo_root
        self.kb_command = kb_command
        self.artifact_relpath = artifact_relpath
        self.timeout = timeout

    def build_patched(
        self, knobs: list[Knob], config: dict[str, str], out_binary: Path
    ) -> Path:
        originals: dict[Path, str] = {}
        try:
            for knob in knobs:
                if knob.kind != "source_patch":
                    continue
                if not knob.file_path or not knob.pattern or not knob.template:
                    raise ValueError(
                        f"source_patch knob {knob.name} requires file_path, pattern, template"
                    )
                target = self.repo_root / knob.file_path
                if target not in originals:
                    originals[target] = target.read_text(encoding="utf-8")
                text = target.read_text(encoding="utf-8")
                replacement = knob.template.format(value=config[knob.name])
                updated, count = re.subn(knob.pattern, replacement, text, count=1)
                if count != 1:
                    raise RuntimeError(
                        f"pattern {knob.pattern!r} matched {count} times in {target}"
                    )
                target.write_text(updated, encoding="utf-8")

            build_start_ts = time.time()
            proc = subprocess.run(
                [
                    "kb",
                    "run",
                    "--get",
                    self.artifact_relpath,
                    "--",
                    "bash",
                    "-lc",
                    self.kb_command,
                ],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"kb build failed ({proc.returncode}): {proc.stderr[-1500:]}"
                )
            # Locate fetched artifact in latest kb-out directory written by this build.
            kb_out = self.repo_root / "kb-out"
            matches = sorted(
                (
                    p
                    for p in kb_out.rglob(Path(self.artifact_relpath).name)
                    if p.stat().st_mtime >= build_start_ts - 1.0
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not matches:
                raise RuntimeError(
                    f"kb build succeeded but artifact {self.artifact_relpath} not found in kb-out/"
                )
            out_binary.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(matches[0], out_binary)
            return out_binary
        finally:
            for path, content in originals.items():
                path.write_text(content, encoding="utf-8")


class HillClimber:
    """Coordinates verification-gated interleaved A/B search over a knob space."""

    def __init__(
        self,
        runner: Runner,
        knobs: list[Knob],
        probe_test: str,
        verify_tests: list[str],
        metric_name: str,
        repeats: int = 4,
        warmup: int = 1,
        min_speedup_pct: float = 2.0,
        min_win_ratio: float = 0.75,
        max_abs_diff: float | None = None,
        metric_regex: re.Pattern[str] = METRIC_RE,
        shader_builder: ShaderBuilder | None = None,
        kb_builder: KbBuilder | None = None,
        extra_env: dict[str, str] | None = None,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        for k in knobs:
            k.validate()
        self.runner = runner
        self.knobs = knobs
        self.probe_test = probe_test
        self.verify_tests = verify_tests
        self.metric_name = metric_name
        self.repeats = repeats
        self.warmup = warmup
        self.min_speedup_pct = min_speedup_pct
        self.min_win_ratio = min_win_ratio
        self.max_abs_diff = max_abs_diff
        self.metric_regex = metric_regex
        self.shader_builder = shader_builder
        self.kb_builder = kb_builder
        self.extra_env = dict(extra_env or {})
        self.log = log_fn
        self.history: list[EvalResult] = []
        self._cache: dict[tuple[tuple[str, str], ...], EvalResult] = {}
        self._failed_verify: dict[tuple[tuple[str, str], ...], EvalResult] = {}

    def default_config(self) -> dict[str, str]:
        return {k.name: k.default for k in self.knobs}

    def _config_key(self, cfg: dict[str, str]) -> tuple[tuple[str, str], ...]:
        return tuple((k.name, cfg[k.name]) for k in self.knobs)

    def _prepare_runtime(
        self, cfg: dict[str, str], work_dir: Path
    ) -> tuple[Runner, dict[str, str]]:
        env = dict(self.extra_env)
        shader_defs: dict[str, str] = {}
        has_source_patch = False
        for knob in self.knobs:
            val = cfg[knob.name]
            if knob.kind == "env":
                env[knob.name] = val
            elif knob.kind == "shader_define":
                shader_defs[knob.name] = val
            elif knob.kind == "source_patch":
                has_source_patch = True

        active_runner = self.runner
        if shader_defs:
            if not self.shader_builder:
                raise RuntimeError("shader_define knobs require ShaderBuilder")
            spv_dir = self.shader_builder.compile(shader_defs, work_dir / "spv")
            staged = self.runner.stage_shader_dir(spv_dir)
            env["LILY_VK_SHADER_DIR"] = staged

        if has_source_patch:
            if not self.kb_builder:
                raise RuntimeError("source_patch knobs require KbBuilder")
            local_bin = self.kb_builder.build_patched(
                self.knobs, cfg, work_dir / "lily_unit_cand"
            )
            staged_bin = self.runner.stage_binary(local_bin)
            active_runner = Runner(
                binary=staged_bin,
                hwlock_token=self.runner.hwlock_token,
                before_run=self.runner.before_run,
                timeout=self.runner.timeout,
                remote_stage_dir=self.runner.remote_stage_dir,
            )

        return active_runner, env

    def verify(self, cfg: dict[str, str], runner: Runner, env: dict[str, str]) -> tuple[bool, int, str | None]:
        """Mandatory correctness gate: runs every verification filter."""
        if not self.verify_tests:
            raise ValueError("verify_tests must not be empty (correctness gate is mandatory)")
        total_passed = 0
        for test_filter in self.verify_tests:
            rc, out = runner.run_binary(
                ["--test-threads=1", test_filter],
                env,
                run_before_hook=False,
            )
            ok, passed, failed = parse_libtest_summary(out)
            if rc != 0 or not ok:
                tail = "\n".join(out.strip().splitlines()[-12:])
                return (
                    False,
                    total_passed + passed,
                    f"verify filter {test_filter!r} failed (rc={rc}, passed={passed}, failed={failed}): {tail}",
                )
            if self.max_abs_diff is not None:
                for m in MAX_DIFF_RE.finditer(out):
                    diff = float(m.group("diff"))
                    if diff > self.max_abs_diff:
                        return (
                            False,
                            total_passed + passed,
                            f"max_abs_diff {diff} exceeded gate {self.max_abs_diff}",
                        )
            total_passed += passed
        return True, total_passed, None

    def _run_probe(self, runner: Runner, env: dict[str, str]) -> dict[str, MetricSample]:
        rc, out = runner.run_binary(
            ["--ignored", "--exact", "--test-threads=1", "--nocapture", self.probe_test],
            env,
            run_before_hook=True,
        )
        if rc != 0:
            tail = "\n".join(out.strip().splitlines()[-12:])
            raise RuntimeError(f"probe {self.probe_test!r} failed (rc={rc}): {tail}")
        metrics = parse_metrics(out, self.metric_regex)
        if self.metric_name not in metrics:
            raise RuntimeError(
                f"probe {self.probe_test!r} did not emit metric {self.metric_name!r}; "
                f"got {sorted(metrics.keys())}"
            )
        return metrics

    def evaluate(self, baseline_cfg: dict[str, str], candidate_cfg: dict[str, str]) -> EvalResult:
        """Verify candidate, then run interleaved A/B timing against baseline."""
        key = self._config_key(candidate_cfg)
        if key in self._failed_verify:
            return self._failed_verify[key]
        if key in self._cache and baseline_cfg == self.default_config():
            return self._cache[key]

        with tempfile.TemporaryDirectory(prefix="lily_hc_") as td:
            work = Path(td)
            cand_runner, cand_env = self._prepare_runtime(candidate_cfg, work / "cand")
            ok, passed, err = self.verify(candidate_cfg, cand_runner, cand_env)
            if not ok:
                res = EvalResult(
                    config=dict(candidate_cfg),
                    verified=False,
                    verify_passed=passed,
                    verify_error=err,
                    repeats=self.repeats,
                    accepted=False,
                )
                self.history.append(res)
                self._failed_verify[key] = res
                if baseline_cfg == self.default_config():
                    self._cache[key] = res
                self.log(f"[REJECT verify] {candidate_cfg} -> {err}")
                return res

            base_runner, base_env = self._prepare_runtime(baseline_cfg, work / "base")

            # Warmup (discarded) to stabilize clocks and pipelines.
            for _ in range(self.warmup):
                self._run_probe(base_runner, base_env)
                if candidate_cfg != baseline_cfg:
                    self._run_probe(cand_runner, cand_env)

            base_samples: list[float] = []
            cand_samples: list[float] = []
            base_all: dict[str, list[float]] = {}
            cand_all: dict[str, list[float]] = {}

            for _round_idx, role in interleaved_schedule(self.repeats):
                if role == "base":
                    ms = self._run_probe(base_runner, base_env)
                    base_samples.append(ms[self.metric_name].us)
                    for k, v in ms.items():
                        base_all.setdefault(k, []).append(v.us)
                else:
                    ms = self._run_probe(cand_runner, cand_env)
                    cand_samples.append(ms[self.metric_name].us)
                    for k, v in ms.items():
                        cand_all.setdefault(k, []).append(v.us)

            b_med, b_iqr = median_and_iqr(base_samples)
            c_med, c_iqr = median_and_iqr(cand_samples)
            speedup_pct = ((b_med - c_med) / b_med) * 100.0 if b_med > 0 else 0.0
            wins = sum(1 for b, c in zip(base_samples, cand_samples) if c < b)
            accepted = (
                candidate_cfg != baseline_cfg
                and speedup_pct >= self.min_speedup_pct
                and (wins / self.repeats) >= self.min_win_ratio
            )

            res = EvalResult(
                config=dict(candidate_cfg),
                verified=True,
                verify_passed=passed,
                verify_error=None,
                baseline_us=base_samples,
                candidate_us=cand_samples,
                baseline_median_us=b_med,
                baseline_iqr_us=b_iqr,
                candidate_median_us=c_med,
                candidate_iqr_us=c_iqr,
                speedup_pct=speedup_pct,
                wins=wins,
                repeats=self.repeats,
                per_metric_baseline={k: statistics.median(v) for k, v in base_all.items()},
                per_metric_candidate={k: statistics.median(v) for k, v in cand_all.items()},
                accepted=accepted,
            )
            self.history.append(res)
            if baseline_cfg == self.default_config():
                self._cache[key] = res

            tag = "ACCEPT" if accepted else "KEEP-BASE"
            self.log(
                f"[{tag:9}] {candidate_cfg} | base={b_med:.2f}us (IQR {b_iqr:.2f}) "
                f"cand={c_med:.2f}us (IQR {c_iqr:.2f}) | {speedup_pct:+.2f}% "
                f"({wins}/{self.repeats} wins, {passed} tests ok)"
            )
            return res

    def run_coordinate_ascent(self, max_rounds: int = 3) -> EvalResult:
        """Coordinate-ascent hill-climber over the knob tuple."""
        incumbent = self.default_config()
        best_res = self.evaluate(incumbent, incumbent)
        if not best_res.verified:
            raise RuntimeError(f"baseline failed verification: {best_res.verify_error}")

        for round_idx in range(max_rounds):
            improved = False
            self.log(f"--- Coordinate ascent round {round_idx + 1} (incumbent={incumbent}) ---")
            for knob in self.knobs:
                best_for_knob: EvalResult | None = None
                for val in knob.values:
                    if val == incumbent[knob.name]:
                        continue
                    cand = dict(incumbent)
                    cand[knob.name] = val
                    res = self.evaluate(incumbent, cand)
                    if res.accepted and (
                        best_for_knob is None
                        or (res.speedup_pct or 0.0) > (best_for_knob.speedup_pct or 0.0)
                    ):
                        best_for_knob = res
                if best_for_knob is not None:
                    incumbent = dict(best_for_knob.config)
                    best_res = best_for_knob
                    improved = True
                    self.log(
                        f"  -> New incumbent after {knob.name}: {incumbent} "
                        f"({best_res.speedup_pct:+.2f}%)"
                    )
            if not improved:
                break

        # Final head-to-head verification of winner against the original default.
        default_cfg = self.default_config()
        if incumbent != default_cfg:
            self.log(f"--- Final head-to-head: default {default_cfg} vs winner {incumbent} ---")
            best_res = self.evaluate(default_cfg, incumbent)
        return best_res

    def run_grid(self) -> EvalResult:
        """Exhaustive Cartesian product search against the default baseline."""
        default_cfg = self.default_config()
        best_res = self.evaluate(default_cfg, default_cfg)
        if not best_res.verified:
            raise RuntimeError(f"baseline failed verification: {best_res.verify_error}")

        domains = [k.values for k in self.knobs]
        for combo in itertools.product(*domains):
            cand = {k.name: v for k, v in zip(self.knobs, combo)}
            if cand == default_cfg:
                continue
            res = self.evaluate(default_cfg, cand)
            if res.accepted and (
                not best_res.accepted
                or (res.speedup_pct or 0.0) > (best_res.speedup_pct or 0.0)
            ):
                best_res = res
        return best_res

    def run_evolutionary(
        self, population: int = 8, generations: int = 3, seed: int = 42
    ) -> EvalResult:
        """Seeded evolutionary hill-climber with elitism, mutation, and crossover."""
        rng = random.Random(seed)
        default_cfg = self.default_config()
        best_res = self.evaluate(default_cfg, default_cfg)
        if not best_res.verified:
            raise RuntimeError(f"baseline failed verification: {best_res.verify_error}")

        def random_cfg() -> dict[str, str]:
            return {k.name: rng.choice(k.values) for k in self.knobs}

        def mutate(cfg: dict[str, str]) -> dict[str, str]:
            out = dict(cfg)
            k = rng.choice(self.knobs)
            others = [v for v in k.values if v != out[k.name]]
            if others:
                out[k.name] = rng.choice(others)
            return out

        def crossover(a: dict[str, str], b: dict[str, str]) -> dict[str, str]:
            return {
                k.name: (a[k.name] if rng.random() < 0.5 else b[k.name])
                for k in self.knobs
            }

        seen: set[tuple[tuple[str, str], ...]] = {self._config_key(default_cfg)}
        pop: list[EvalResult] = [best_res]

        while len(pop) < population:
            cand = random_cfg()
            key = self._config_key(cand)
            if key in seen:
                if len(seen) >= _domain_size(self.knobs):
                    break
                continue
            seen.add(key)
            res = self.evaluate(default_cfg, cand)
            if res.verified:
                pop.append(res)

        for gen in range(generations):
            pop.sort(
                key=lambda r: r.candidate_median_us
                if r.candidate_median_us is not None
                else float("inf")
            )
            elites = pop[: max(2, len(pop) // 2)]
            self.log(
                f"--- Evolutionary gen {gen + 1}: best={elites[0].config} "
                f"({elites[0].speedup_pct or 0.0:+.2f}%) ---"
            )
            children: list[EvalResult] = []
            attempts = 0
            while len(children) < max(2, population // 2) and attempts < population * 4:
                attempts += 1
                if len(elites) >= 2 and rng.random() < 0.5:
                    p1, p2 = rng.sample(elites, 2)
                    cand = mutate(crossover(p1.config, p2.config))
                else:
                    cand = mutate(rng.choice(elites).config)
                key = self._config_key(cand)
                if key in seen:
                    continue
                seen.add(key)
                res = self.evaluate(default_cfg, cand)
                if res.verified:
                    children.append(res)
            pop = elites + children

        pop.sort(
            key=lambda r: r.candidate_median_us
            if r.candidate_median_us is not None
            else float("inf")
        )
        winner = pop[0]
        if winner.accepted:
            return winner
        return best_res


def _domain_size(knobs: list[Knob]) -> int:
    total = 1
    for k in knobs:
        total *= len(k.values)
    return total


def format_markdown_report(results_by_preset: dict[str, dict[str, Any]]) -> str:
    """Render a clean Markdown Pareto/winner table across all explored knobs."""
    lines = ["# Lily Micro-Kernel Hill-Climb Report", ""]
    for preset_name, payload in results_by_preset.items():
        lines.append(f"## Preset: `{preset_name}` ({payload['description']})")
        lines.append("")
        lines.append(f"- Probe: `{payload['probe_test']}` (objective: `{payload['metric']}`)")
        lines.append(f"- Winner: `{payload['winner']['config']}` "
                     f"(accepted={payload['winner']['accepted']}, "
                     f"speedup={payload['winner']['speedup_pct'] or 0.0:+.2f}%)")
        lines.append("")
        lines.append(
            "| Config | Verified | Base Med (us) | Base IQR | Cand Med (us) | Cand IQR | Speedup | Wins | Accepted |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in payload["history"]:
            cfg_str = ", ".join(f"{k}={v}" for k, v in row["config"].items())
            ver = f"OK ({row['verify_passed']})" if row["verified"] else "FAIL"
            b_med = f"{row['baseline_median_us']:.2f}" if row["baseline_median_us"] is not None else "-"
            b_iqr = f"{row['baseline_iqr_us']:.2f}" if row["baseline_iqr_us"] is not None else "-"
            c_med = f"{row['candidate_median_us']:.2f}" if row["candidate_median_us"] is not None else "-"
            c_iqr = f"{row['candidate_iqr_us']:.2f}" if row["candidate_iqr_us"] is not None else "-"
            spd = f"{row['speedup_pct']:+.2f}%" if row["speedup_pct"] is not None else "-"
            wins = f"{row['wins']}/{row['repeats']}" if row["verified"] else "-"
            acc = "YES" if row["accepted"] else "no"
            lines.append(f"| `{cfg_str}` | {ver} | {b_med} | {b_iqr} | {c_med} | {c_iqr} | {spd} | {wins} | {acc} |")
        lines.append("")
        if payload["winner"].get("per_metric_candidate"):
            lines.append("### Winner Per-Shape Breakdown")
            lines.append("")
            lines.append("| Shape / Metric | Baseline (us) | Winner (us) | Speedup |")
            lines.append("|---|---:|---:|---:|")
            b_map = payload["winner"]["per_metric_baseline"]
            c_map = payload["winner"]["per_metric_candidate"]
            for m_name in sorted(c_map.keys()):
                b_val = b_map.get(m_name)
                c_val = c_map[m_name]
                if b_val and b_val > 0:
                    spd = ((b_val - c_val) / b_val) * 100.0
                    lines.append(f"| `{m_name}` | {b_val:.2f} | {c_val:.2f} | {spd:+.2f}% |")
                else:
                    lines.append(f"| `{m_name}` | - | {c_val:.2f} | - |")
            lines.append("")
    return "\n".join(lines)


def parse_knob_spec(spec: str, kind: str = "env") -> Knob:
    """Parse ``NAME=v1,v2,v3[:default]`` into a :class:`Knob`."""
    if "=" not in spec:
        raise ValueError(f"invalid knob spec {spec!r}: expected NAME=v1,v2,...")
    name, rest = spec.split("=", 1)
    default_override: str | None = None
    if ":" in rest:
        rest, default_override = rest.rsplit(":", 1)
    values = tuple(v.strip() for v in rest.split(",") if v.strip())
    if not values:
        raise ValueError(f"knob {name!r} has no values")
    default = default_override if default_override is not None else values[0]
    knob = Knob(name=name.strip(), values=values, default=default, kind=kind)
    knob.validate()
    return knob


def eval_result_to_dict(res: EvalResult) -> dict[str, Any]:
    return {
        "config": res.config,
        "verified": res.verified,
        "verify_passed": res.verify_passed,
        "verify_error": res.verify_error,
        "baseline_us": res.baseline_us,
        "candidate_us": res.candidate_us,
        "baseline_median_us": res.baseline_median_us,
        "baseline_iqr_us": res.baseline_iqr_us,
        "candidate_median_us": res.candidate_median_us,
        "candidate_iqr_us": res.candidate_iqr_us,
        "speedup_pct": res.speedup_pct,
        "wins": res.wins,
        "repeats": res.repeats,
        "per_metric_baseline": res.per_metric_baseline,
        "per_metric_candidate": res.per_metric_candidate,
        "accepted": res.accepted,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Correctness-gated GPU micro-kernel hill-climber for aurora-lily."
    )
    p.add_argument(
        "--preset",
        choices=[*PRESETS.keys(), "all"],
        help="Built-in shared-kernel tuning preset (or 'all').",
    )
    p.add_argument(
        "--binary",
        required=True,
        help="Path to lily_unit binary (local path, or remote path when --hwlock-token is set).",
    )
    p.add_argument(
        "--hwlock-token",
        help="Run commands remotely on a leased Mac via `hwlock ssh <token>`.",
    )
    p.add_argument(
        "--before-run",
        help="Optional shell command executed before each timing invocation (e.g. max fans).",
    )
    p.add_argument(
        "--strategy",
        choices=["coordinate", "grid", "evolutionary"],
        default="coordinate",
        help="Search strategy (default: coordinate).",
    )
    p.add_argument("--repeats", type=int, default=4, help="Interleaved A/B rounds (default: 4).")
    p.add_argument("--warmup", type=int, default=1, help="Warmup probe invocations (default: 1).")
    p.add_argument("--max-rounds", type=int, default=2, help="Max coordinate-ascent rounds.")
    p.add_argument("--population", type=int, default=8, help="Evolutionary population size.")
    p.add_argument("--generations", type=int, default=3, help="Evolutionary generations.")
    p.add_argument("--seed", type=int, default=42, help="PRNG seed for evolutionary search.")
    p.add_argument(
        "--min-speedup-pct",
        type=float,
        default=2.0,
        help="Minimum median speedup %% required to accept a candidate (default: 2.0).",
    )
    p.add_argument(
        "--min-win-ratio",
        type=float,
        default=0.75,
        help="Minimum fraction of interleaved rounds candidate must win (default: 0.75).",
    )
    p.add_argument("--timeout", type=int, default=300, help="Per-command timeout in seconds.")
    p.add_argument(
        "--iters",
        type=int,
        help="Optional LILY_HILLCLIMB_ITERS override for faster/deeper sweeps.",
    )
    # Custom (non-preset) tuning arguments:
    p.add_argument("--probe-test", help="Custom #[ignore] timing probe test name.")
    p.add_argument(
        "--verify-test",
        action="append",
        default=[],
        help="Custom correctness unit test filter (repeatable).",
    )
    p.add_argument("--metric", help="Objective HILLCLIMB_METRIC name (default: preset's or 'total').")
    p.add_argument(
        "--knob",
        action="append",
        default=[],
        help="Custom env knob as NAME=v1,v2,...[:default] (repeatable).",
    )
    p.add_argument(
        "--shader-define",
        action="append",
        default=[],
        help="Shader compile-time define knob as NAME=v1,v2,...[:default] (uses glslc + LILY_VK_SHADER_DIR).",
    )
    p.add_argument("--shader-src", help="Path to Vulkan .comp file for --shader-define sweeps.")
    p.add_argument(
        "--shader-kernel",
        action="append",
        default=[],
        help="Kernel entry name(s) to compile from --shader-src (without KERNEL_ prefix).",
    )
    p.add_argument("--out-json", help="Output JSON report path (default: /tmp/lily-hillclimb-<ts>.json).")
    p.add_argument("--out-md", help="Output Markdown report path (default: /tmp/lily-hillclimb-<ts>.md).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_json = Path(args.out_json or f"/tmp/lily-hillclimb-{ts}.json")
    out_md = Path(args.out_md or f"/tmp/lily-hillclimb-{ts}.md")

    runner = Runner(
        binary=args.binary,
        hwlock_token=args.hwlock_token,
        before_run=args.before_run,
        timeout=args.timeout,
    )
    extra_env: dict[str, str] = {}
    if args.iters is not None:
        extra_env["LILY_HILLCLIMB_ITERS"] = str(args.iters)

    shader_builder: ShaderBuilder | None = None
    if args.shader_define:
        if not args.shader_src or not args.shader_kernel:
            raise SystemExit("--shader-define requires --shader-src and --shader-kernel")
        shader_builder = ShaderBuilder(Path(args.shader_src), args.shader_kernel)

    tasks: list[tuple[str, str, str, list[str], str, list[Knob]]] = []
    if args.preset:
        names = list(PRESETS.keys()) if args.preset == "all" else [args.preset]
        for name in names:
            pr = PRESETS[name]
            knobs = list(pr.knobs)
            knobs.extend(parse_knob_spec(s, "env") for s in args.knob)
            knobs.extend(parse_knob_spec(s, "shader_define") for s in args.shader_define)
            tasks.append(
                (
                    pr.name,
                    pr.description,
                    args.probe_test or pr.probe_test,
                    args.verify_test or list(pr.verify_tests),
                    args.metric or pr.metric,
                    knobs,
                )
            )
    else:
        if not args.probe_test or not args.verify_test:
            raise SystemExit("Either --preset or both --probe-test and --verify-test are required")
        knobs = [parse_knob_spec(s, "env") for s in args.knob]
        knobs.extend(parse_knob_spec(s, "shader_define") for s in args.shader_define)
        if not knobs:
            raise SystemExit("At least one --knob or --shader-define is required")
        tasks.append(
            (
                "custom",
                f"Custom sweep on {args.probe_test}",
                args.probe_test,
                list(args.verify_test),
                args.metric or "total",
                knobs,
            )
        )

    results_by_preset: dict[str, dict[str, Any]] = {}
    for name, desc, probe, verifies, metric, knobs in tasks:
        print(f"\n=== Hill-climbing preset: {name} ({desc}) ===")
        climber = HillClimber(
            runner=runner,
            knobs=knobs,
            probe_test=probe,
            verify_tests=verifies,
            metric_name=metric,
            repeats=args.repeats,
            warmup=args.warmup,
            min_speedup_pct=args.min_speedup_pct,
            min_win_ratio=args.min_win_ratio,
            shader_builder=shader_builder,
            extra_env=extra_env,
        )
        if args.strategy == "coordinate":
            winner = climber.run_coordinate_ascent(max_rounds=args.max_rounds)
        elif args.strategy == "grid":
            winner = climber.run_grid()
        else:
            winner = climber.run_evolutionary(
                population=args.population,
                generations=args.generations,
                seed=args.seed,
            )
        results_by_preset[name] = {
            "description": desc,
            "probe_test": probe,
            "verify_tests": verifies,
            "metric": metric,
            "strategy": args.strategy,
            "winner": eval_result_to_dict(winner),
            "history": [eval_result_to_dict(r) for r in climber.history],
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results_by_preset, indent=2) + "\n", encoding="utf-8")
    report_md = format_markdown_report(results_by_preset)
    out_md.write_text(report_md + "\n", encoding="utf-8")
    print(f"\nWrote JSON report: {out_json}")
    print(f"Wrote Markdown report: {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
