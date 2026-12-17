# Mistral 5 Nano Preview on Linux

Use the [original NemoChonk Nano checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
Review the model license there before downloading. Keep `params.json`,
`tekken.json`, `consolidated.safetensors.index.json` and all four shards
together. The directory takes about 63.3 GB. No conversion is needed.

```sh
model=~/models/NemoChonk-Nano-95B-A7B-Preview
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir "$model"
./target/release/lily --model "$model" --bind 127.0.0.1:8080 --stats-db off
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","reasoning_effort":"low","max_tokens":512,
       "messages":[{"role":"user","content":"What is 17 times 23?"}]}'
```

Chat uses Tekken v15. Only template markup becomes special tokens. A
message quoting `[/INST]` stays inside its turn. The three effort levels
are low, high (default) and max. For OpenAI clients, medium maps to high,
xhigh to max, and disabled thinking to low. Even low can produce a
`[THINK]` block. Allow enough tokens for both reasoning and the answer.
There is no forced reasoning cutoff. The sampling defaults are temperature
1, top-p 1 and min-p 0.005, subject to Lily's sampler candidate cap.
For raw completions include any desired BOS and control tokens yourself.

## Memory and limits

The Vulkan graph keeps about 57.9 GB of weights resident when the
device budget covers them, scratch and a full session (at least 60 GB).
With a smaller budget, for example `--memory-limit-gb 24`, Lily keeps the
dense weights resident and uses the remaining space for a least recently
used expert cache per layer. Very small budgets share one staging area
across layers. The startup log reports the placement and prompt chunk
size. `Cached(n)` means n slots per layer, `Shared(n)` means n slots in
total. `LILY_EXPERT_SLOTS` caps the total slot count (minimum 10).

These budgets target Apple Silicon on Linux. On a Radeon iGPU with
512 MiB of dedicated VRAM, the driver reported a much larger usable heap
but failed GPU address mapping during a 20 GiB run (Linux 7.3.8,
2026-12-17). The submission thread blocked in the kernel even after the
server stopped listening. Avoid running the full checkpoint there.

The small-memory path needs about 10 GB for the dense weights plus
space for the tokenizer, scratch and sessions. Each router waits for the
GPU to select its ten experts. A cold decode step reads about 936 MB from
the checkpoint. Use local SSD storage.

Each active session has about 32 MB of recurrent state plus 20 KiB per
token for keys, values and indexer keys. A checkpoint copies only the
recurrent state.

This implementation covers single-sequence text generation, streaming,
tools and session reuse in memory and on disk. Prefill processes up to eight
tokens together. Streamed experts shared by several rows in the chunk
are read just once. The server caps context at 262,144 tokens. Start with
short prompts. Vision, MTP, batched decode and the Flash variant are
unsupported. The graph uses float32 caches regardless of `--kv-cache`.
It uses BF16 dense weights directly, with float32 accumulation and no
runtime FP8 rounding. Expect differences from the NVIDIA FP8 path.

## Checking numerics

The [Mistral reference](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/main/vllm/models/mistral/mistral_large5/nvidia)
describes the three wide residual streams, three sequential delta updates
per GDP layer, and shortcut MoE. The router and latent input read the
pre-mixer streams. The shared expert reads after the mixer. DSA switches
from dense attention to the highest-scoring 2,048 positions at token
2,049. There is no rotary transform.

Run separately from a server. The CPU check replays the same tokens and
compares the recorded logits with the float32 equations.

```sh
printf '[1,36]\n' > /tmp/nano-ids.json
./target/release/lily-probe --model "$model" --tokens /tmp/nano-ids.json \
  --max-tokens 1 --out /tmp/nano-probe.json
.venv/bin/python tools/reference/mistral5_reference.py "$model" /tmp/nano-probe.json
LILY_MISTRAL5_DIR="$model" cargo test --locked --lib mistral5 -- --ignored --test-threads=1
```
