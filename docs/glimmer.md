# Muse Glimmer 1.5 30B

The Linux Vulkan backend runs text generation from Meta's
[INT4 Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).
The [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
is optional. Use its safetensors directory. The loader checks the target's
geometry, quantization, layer schedule and special tokens before uploading
weights. Other target formats, GGUF assistants and image or video inputs
are unsupported.

## Run

```sh
dir="$HOME/models/glimmer15"
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --local-dir "$dir"
model="$dir/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
./target/release/lily --model "$model" --max-seq 32768
```

To try speculative decoding, stop the plain server first.

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  config.json model.safetensors --local-dir "$dir/assistant"
./target/release/lily --model "$model" --max-seq 32768 \
  --dflash2 "$dir/assistant" --mtp-drafts 5
```

The target file occupies 15.7 GB. The assistant adds 5.5 GB on disk and
uses lily's Q8_0 projection packing by default. Allow additional memory
for scratch, session checkpoints and the OS. Start with a small context on
a memory-constrained machine. The server takes the lower of the requested
context, the model's 1,048,576-token limit and any memory-plan cap.

## Requests

Use `muse-glimmer-1.5-30b` at `/v1/chat/completions`. The tokenizer and
template come from the target GGUF. The template accepts `low`, `medium`,
`high` and `xhigh` reasoning effort. Disabling thinking requests the
lowest effort and can still produce reasoning. Messages to `self` become
`reasoning_content`. Commentary and replies to the user become `content`.
ATEM invocations addressed to a declared function become tool calls.
The end-of-message token separates recipients inside a turn. Only end of
turn and end of text stop generation. Raw completions keep the wire format.

## Execution

* The 52 dense layers alternate three 2,048-token local layers with one
  global layer. Local attention rotates adjacent Q/K pairs. Global layers
  use no RoPE. Both use 32 query heads, two KV heads and a sigmoid gate.
* Local KV rings keep one extra prefill chunk for parallel writes. The
  13 global layers grow with the session, adding 13 KiB per token. Both
  use FP16 regardless of `--kv-cache`. Checkpoints save the live windows.
  Disk persistence and session rotation are available for the target alone.
  Rotation also requires a resident load without a memory limit.
* Prefill uses chunks up to 512 tokens and matrix units where available.
  Decode and verification share Q4_K matrix-vector kernels. A fused kernel
  applies the post-projection norm, residual add and next input norm.
* DFlash2 takes the residuals after zero-based layers 1, 13, 25, 37 and 49.
  It shares the embedding and output tables. Its bidirectional block has
  one anchor and 15 prediction slots. `--mtp-drafts` caps verification
  work. By default lily considers five proposals and uses selector
  confidence to trim the tail. `LILY_DRAFT_GATE=0` disables trimming and
  changes the default cap to two. Rejected rows stay outside the live cache and are overwritten
  on the next step. The verifier also supports sampled context copying.

## Check the port

Run the kernel comparisons on a Vulkan device. To exercise the actual
GGUF metadata, escaped user text and every effort level, also run the
ignored checkpoint test.

```sh
cargo test --locked --lib glimmer
LILY_GLIMMER_GGUF="$model" cargo test --locked --lib -- \
  --ignored glimmer_published_checkpoint --test-threads=1
```

Use `lily-probe --model "$model" --tokens prompt.json --out result.json`
with a JSON array of token IDs to compare greedy steps against another
runtime using the same file. For performance measurements use
`lily-bench` and interleave runs on the same input with and without
`--dflash2 "$dir/assistant" --drafts 5`. Acceptance depends on the prompt.
