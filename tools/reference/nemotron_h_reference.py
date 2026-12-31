#!/usr/bin/env python3
r"""Four-layer Nemotron 3.5 Transcribe decoder parity, without the BF16 download.

Use the original IQ4_NL decoder GGUF and NVIDIA's config.json (only the
text_config). The first four blocks exercise Mamba-2 and MoE, not attention,
MTP or audio. Requires torch 2.16.0 (CPU), transformers 5.27.1 and gguf 0.19.0.

    curl -fL https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/raw/c889ab03f31f12d73b74227bc56f3d3b22ac1fa6/config.json -o config.json
    .venv/bin/python tools/reference/nemotron_h_reference.py \
        --model decoder.gguf --config config.json --probe target/release/lily-probe \
        --out /tmp/nemotron-l4

Pass --long for a 38-token prefill instead of eight, and --require-int8 to
fail if the probe does not trace an INT8 dispatch. The output directory must
be new. It holds the teacher sequence and both
records for compare.py; the temporary four-layer GGUF is removed on exit.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import gguf
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

import compare
from mistral5_reference import lock


ARCH = "nemotron_h_moe"
BLOCKS = ["linear_attention", "moe"] * 2

# NVIDIA tokenizer at the revision above, no special tokens:
# "Transcribe the following audio in English. The quick brown fox jumps over the lazy dog."
PROMPT = [6881, 13089, 1278, 3629, 16023, 1294, 7846, 1046]
CONTINUATION = [1531, 7586, 22980, 94137, 72993, 2136, 1278, 42757, 10575, 1046]


def truncate(source, dest):
    """Keep the original packed tensor bytes, including embeddings and head."""
    reader = gguf.GGUFReader(source)
    if reader.fields["general.architecture"].contents() != ARCH:
        raise ValueError(f"expected a {ARCH} GGUF")
    writer = gguf.GGUFWriter(dest, ARCH)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        value = field.contents()
        if name == f"{ARCH}.block_count":
            value = len(BLOCKS)
        elif name == f"{ARCH}.nextn_predict_layers":
            value = 0
        elif name in (f"{ARCH}.attention.head_count_kv", f"{ARCH}.feed_forward_length"):
            value = value[:len(BLOCKS)]
        writer.add_key_value(name, value, *field.types)
    for t in reader.tensors:
        if t.name.startswith("blk.") and int(t.name.split(".")[1]) >= len(BLOCKS):
            continue
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def weight_names():
    yield "model.embeddings.weight", "token_embd.weight"
    yield "model.norm_f.weight", "output_norm.weight"
    yield "lm_head.weight", "output.weight"
    for i, block in enumerate(BLOCKS):
        layer = f"model.layers.{i}."
        prefix = f"blk.{i}."
        yield layer + "norm.weight", prefix + "attn_norm.weight"
        if block == "linear_attention":
            names = {
                "in_proj.weight": "ssm_in.weight",
                "conv1d.weight": "ssm_conv1d.weight",
                "conv1d.bias": "ssm_conv1d.bias",
                "dt_bias": "ssm_dt.bias",
                "A_log": "ssm_a",
                "D": "ssm_d",
                "norm.weight": "ssm_norm.weight",
                "out_proj.weight": "ssm_out.weight",
            }
        else:
            names = {
                "gate.weight": "ffn_gate_inp.weight",
                "gate.e_score_correction_bias": "exp_probs_b.bias",
                "experts.up_proj": "ffn_up_exps.weight",
                "experts.down_proj": "ffn_down_exps.weight",
                "shared_experts.up_proj.weight": "ffn_up_shexp.weight",
                "shared_experts.down_proj.weight": "ffn_down_shexp.weight",
            }
        for hf, packed in names.items():
            yield layer + "mixer." + hf, prefix + packed


@torch.inference_mode()
def reference(path, config_path, sequence):
    cfg = json.loads(config_path.read_text())["text_config"]
    if cfg["model_type"] != "nemotron_h" or cfg["layers_block_type"][:4] != BLOCKS:
        raise ValueError("expected the Nemotron 3.5 Transcribe decoder config")
    cfg["layers_block_type"] = BLOCKS
    if cfg["time_step_limit"] == [0.0, {"__float__": "Infinity"}]:
        cfg["time_step_limit"] = [0.0, float("inf")]
    config = NemotronHConfig(**cfg, experts_implementation="eager")
    with torch.device("meta"):
        model = NemotronHForCausalLM(config)
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    weights = {}
    for key, name in weight_names():
        t = tensors[name]
        data = gguf.dequantize(t.data, t.tensor_type)
        w = torch.from_numpy(data if data.flags.writeable else data.copy())
        if key.endswith(".A_log"):
            # GGUF stores -exp(A_log) for use directly in the scan.
            w = (-w.flatten()).log()
        elif key.endswith(".conv1d.weight"):
            w = w.unsqueeze(1)
        elif name.endswith((".ssm_norm.weight", ".ssm_d")):
            w = w.flatten()
        weights[key] = w
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval()
    ids = torch.tensor([sequence])
    logits = model(ids, use_cache=False, logits_to_keep=0).logits[0]
    if len(logits) != ids.size(1) or not torch.isfinite(logits).all():
        raise ValueError("missing or non-finite HF logits")
    return logits


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(args, path):
    # Repeat the sentence to cross the 32-row threshold without a tokenizer.
    prompt = PROMPT + CONTINUATION * 3 if args.long else PROMPT
    sequence = prompt + CONTINUATION
    with lock():
        truncate(args.model, path)
        logits = reference(path, args.config, sequence)
        gc.collect()  # Release any module cycles before dropping the lock.
    # The HF weights are gone before lily-probe acquires the same instance lock.
    argmax = logits.argmax(dim=-1).tolist()
    top = []
    follow = []
    for pos, token in enumerate(CONTINUATION + [argmax[-1]], start=len(prompt) - 1):
        values, ids = logits[pos].topk(8)
        top.append({"position": pos, "ids": ids.tolist(), "logits": values.tolist(),
                    "logsumexp": logits[pos].double().logsumexp(0).item()})
        # The probe feeds 'chosen' to its next step regardless of the two argmaxes.
        follow.append({"chosen": token, "ids": ids.tolist()})
    teacher = args.out / "follow.json"
    lily = args.out / "lily.json"
    hf = args.out / "hf.json"
    write_json(teacher, {"prompt_token_ids": prompt, "steps": follow})
    probe_run = subprocess.run(
        [args.probe, "--model", path, "--follow", teacher, "--out", lily],
        env={**os.environ, "LILY_TRANSCRIBE_TRACE_ROUTES": "1"},
        stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
    )
    sys.stderr.write(probe_run.stderr)
    lines = set(probe_run.stderr.splitlines())
    routes = {name: f"SALM route: {name}" in lines
              for name in ("grouped", "int8", "staged", "fa")}
    print(f"prefill: {len(prompt)} tokens; SALM routes: {json.dumps(routes)}")
    if probe_run.returncode:
        return probe_run.returncode
    probe = json.loads(lily.read_text())
    if probe["prompt_token_ids"] != prompt:
        raise ValueError("probe used a different prompt")
    for step, entry in zip(probe["steps"], top, strict=True):
        pos = entry["position"]
        if step["position"] != pos:
            raise ValueError("probe and HF positions differ")
        entry["lily_ids"] = step["ids"]
        entry["at_lily_ids"] = logits[pos, step["ids"]].tolist()
        chosen = step["chosen"]
        if chosen != argmax[pos]:
            # Score both disputed tokens even if one fell outside the other's top 8.
            gap = step["logits"][step["ids"].index(chosen)] - step["at_ref_ids"][0]
            other = (logits[pos, argmax[pos]] - logits[pos, chosen]).item()
            print(f"pos {pos}: lily {chosen} over {argmax[pos]} by {gap:.6f}; "
                  f"HF {argmax[pos]} over {chosen} by {other:.6f}")
    write_json(hf, {"prompt_token_ids": sequence,
                    "argmax": argmax, "top8_last": top})
    result = compare.main(lily, hf)
    if args.require_int8 and not routes["int8"]:
        print("required INT8 dispatch not observed", file=sys.stderr)
        return 2
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--long", action="store_true", help="prefill 38 tokens instead of 8")
    parser.add_argument("--require-int8", action="store_true",
                        help="fail unless the probe traces an INT8 dispatch")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        return run(args, Path(tmp) / "decoder.gguf")


if __name__ == "__main__":
    raise SystemExit(main())
