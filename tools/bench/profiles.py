"""Reproduce the GPU comparisons used for the executor policy change.

Profiles describe workloads, never hardware eligibility. Keep checkpoint locations
in a private JSON object on the build host, keyed by the checkpoint names below.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
# Pin public input bytes even when the files themselves are being refactored.
INPUT_REV = "b17bc21eec33dec326da8b4dc82f3535f2f9afe0"
INPUTS = {
    "code": ("src/engine/rows.rs", "src/engine.rs"),
    "independent": ("src/graph_ir/runner/forward.rs",),
    "prose": ("docs/architecture.md",),
}


@dataclass(frozen=True)
class Profile:
    backend: str
    checkpoint: str
    prompt: str
    tokens: int
    steps: int
    drafts: int = 0
    limit_gb: float | None = None
    assistant: str | None = None
    tree: bool = True


def air(context, budget):
    return {
        "dense": Profile("qwen36", "dense-q4", "prose", context, 96),
        "inkling": Profile("inkling2", "inkling-iq2", "code", 512, 96, limit_gb=budget),
        "iq": Profile("qwen4exp", "qwen4-iq1", "code", 512, 96, 3, 8.5, tree=False),
    }


def glimmer(prompt, tokens):
    return Profile("glimmer", "glimmer-q4", prompt, tokens, 128, 5, assistant="glimmer-dflash2")


QWEN = Profile("qwen4exp", "qwen4-oq8e", "code", 1024, 128, 3)
BOARDS = {
    "j313": air(256, 8.2),
    "j713": air(2048, 8.5),
    "j716c": {
        "inkling": Profile("inkling2", "inkling-q4", "independent", 2048, 128),
        "glimmer": glimmer("code", 4096),
        "long-code": glimmer("code", 16384),
        "long-rust": glimmer("independent", 16384),
        "gemma": Profile("gemma4", "gemma-q5", "prose", 1024, 96),
        "qwen": QWEN,
        "glm": Profile("glm53", "glm-q2", "code", 512, 64),
        "deepseek": Profile("deepseek4", "deepseek-iq2", "prose", 512, 64),
    },
    "j775d": {
        "glimmer": glimmer("prose", 1024),
        "long-rust": glimmer("independent", 16384),
        "qwen": QWEN,
        "mistral": Profile("mistral5", "mistral-nano", "prose", 512, 64),
    },
}


def prompt_bytes(name):
    return b"".join(subprocess.check_output(
        ["git", "show", f"{INPUT_REV}:{path}"], cwd=ROOT
    ) for path in INPUTS[name])


def prepare(selected, *, base, head, machine, models, remote, output, pairs):
    """Stage fresh-process plans without loading a checkpoint or contacting a Mac."""
    if pairs < 5 or pairs % 2 == 0:
        raise ValueError("use one warmup followed by an even number of pairs (at least 5 total)")
    if not remote.is_absolute() or base == head or not selected:
        raise ValueError("require an absolute remote path, distinct revisions and a nonempty selection")
    required = {key for p in selected.values() for key in (p.checkpoint, p.assistant) if key}
    for key in sorted(required):
        if not isinstance(models.get(key), str) or not Path(models[key]).is_absolute():
            raise ValueError(f"missing absolute checkpoint path for {key}")
    output.mkdir(mode=0o700, parents=True)
    hashes = {}
    for name in sorted({p.prompt for p in selected.values()}):
        data = prompt_bytes(name)
        (output / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    for name, p in selected.items():
        case = output / name
        case.mkdir()
        command = [
            "aurora-bench", "lily", "plan", "--mode", "fresh-process",
            "--pairs", str(pairs), "--machine", machine,
            "--claim-scope", "combined-stack", "--base-rev", base, "--target-rev", head,
            "--base-bin", str(remote / "lily-control"),
            "--target-bin", str(remote / "lily-candidate"), "--model", models[p.checkpoint],
            "--prompt-text", str(remote / p.prompt), "--prompt-len", str(p.tokens),
            "--decode-steps", str(p.steps), "--drafts", str(p.drafts),
            "--env", "LILY_ANE_PREFILL=0", "--env", "LILY_ADAPTIVE_DEPTH=0",
            "--out-dir", "out", "--out", str(case / "plan.json"), "--no-record",
        ]
        if p.assistant:
            command += ["--dflash2", models[p.assistant]]
        if p.limit_gb:
            command += ["--memory-limit-gb", str(p.limit_gb)]
        if not p.tree:
            command += ["--env", "LILY_QWEN4_TREE=0"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    # Write the manifest last so interrupted preparation is distinguishable.
    manifest = dict(base=base, head=head, machine=machine, pairs=pairs,
                    input_rev=INPUT_REV, sha256=hashes,
                    profiles={name: asdict(p) for name, p in selected.items()})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
