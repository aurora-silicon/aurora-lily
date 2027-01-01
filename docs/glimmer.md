# Muse Glimmer 1.5 30B

The Linux Vulkan backend runs text generation from Meta's
[INT4 Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).
It also accepts llama.cpp GGUF conversions with Q4_K, Q5_K, Q6_K, Q8_0 or
BF16 weights, including mixtures such as Q4_K with Q6_K value projections.
Projections and the output table can also use IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S or IQ4_XS, and the embedding table IQ3_XXS.
Norms must be F32. The memory example below uses Meta's Q4_K weights.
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
  Sessions persist to disk with the assistant's context when it is loaded.
* With or without DFlash2, a resident target without a memory limit can
  decode up to four requests in one GPU pass. Each request keeps its own
  position, rings, global cache and sampler. Set `--max-batch 1` for
  serial service.
* Shared verification packs predictions from several requests into one
  target pass. When the attention split would change the order of sums,
  the rows run attention separately while keeping projections together.
* With DFlash2 the [scheduler](server.md#batching) compares shared GPU
  steps with speculative turns. Shared steps project the packed residuals
  together and update each request's assistant rings at its own position.
  A request can resume speculation without replaying its history. Between
  speculative turns each request keeps its proposals and their probabilities.
* Prefill uses chunks up to 512 tokens and matrix units where available.
  On Linux GPUs without 16x16 matrix units that support 8x8 FP16 subgroup
  matrices, attention uses 8x8 subgroup-matrix kernels with multi-group key
  splitting for long-context decode. Decode and verification share
  matrix-vector kernels. Projections with matching weight types can run in a
  single dispatch. A fused kernel applies the post-projection norm, residual
  add and next input norm.
* With DFlash2 loaded, Linux GPUs with matrix units use a wide Q8_0
  kernel for target projections and the shared vocabulary head. It
  shares activation loads across four weight rows. The choice stays
  fixed for every row count so that decode and verification agree.
  Short batches can be slower with this kernel, so base loads keep
  their existing Q8_0 path. For comparisons, `LILY_G16_KERNELS=0`
  disables both wide Q8_0 and wide Q4_K kernels.
* DFlash2 takes the residuals after zero-based layers 1, 13, 25, 37 and 49.
  It shares the embedding and output tables. Its bidirectional block has
  one anchor and 15 prediction slots. `--mtp-drafts` caps verification
  work. By default lily considers five proposals and uses selector
  confidence to trim the tail. `LILY_DRAFT_GATE=0` disables trimming and
  changes the default cap to two. Rejected rows stay outside the live
  cache and are overwritten on the next step. The verifier also supports
  sampled context copying.
* `LILY_GLIMMER_QUEUE_DRAFT=1` enables experimental GPU selection of the
  next DFlash2 anchor. The host submits the assistant before waiting for
  verification. The first block, steps near the context limit and steps
  spanning the 256 or 1024 position attention split use host selection.
  Leave it unset for the original schedule.
* On Linux GPUs with matrix units and at least 256 threads per workgroup,
  greedy solo DFlash2 speculation builds a Markov draft tree (up to 16 nodes
  total) and verifies all nodes in one tree-masked target pass. Set
  `LILY_GLIMMER_TREE=0` to force linear drafting. `LILY_GLIMMER_TREE_BUDGET`
  overrides the node budget (`2..=16`; default scales with context: 16 below
  64k, 12 below 192k, 8 below 384k, 6 above). `LILY_GLIMMER_TREE_DEPTH`
  overrides the maximum tree depth (`1..=15`; default 12, bounded by the
  assistant's block capacity, remaining context, and `budget - 1`).
  `LILY_GLIMMER_TREE_MIN_PROB` overrides the cumulative branch probability
  floor in `(0, 1)` (default `0.005` below 64k, `0.02` at or above 64k).
  Setting `LILY_GLIMMER_GQA16=0` or `LILY_G16_KERNELS=0` falls both linear
  and tree global attention back to the split-K kernel.

* Without matrix units, a prompt chunk of more than 16 rows submits each
  layer as its own GPU job, so a chunk over low-bit weights stays within the
  time the kernel driver gives a job. Decode and verify passes stay one job.
* With DFlash2 loaded, Glimmer packs Q4_K activations once per eligible
  cooperative-matrix projection group of 9 to 16 rows. This covers tree
  and linear target passes, including context copying, packed verification
  across requests, the target vocabulary head and the tree assistant head.
  Every matrix in a group must qualify. Packing reuses prefill scratch
  with the same BF16 rounding as direct loads.
  `LILY_GLIMMER_PACK_VERIFY=0` restores direct loads for these projections
  and leaves the F32 K/V tile enabled.
* For 16 such rows and row-major Q4_K attention weights, Glimmer tiles
  the two 256-row K and V projections together in one dispatch. Each
  subgroup handles two rows at a time with the same F32 reduction
  as scalar decode. This separates Q and gate so they can share one
  packed input. It requires the wide Q4_K and cooperative-matrix kernels.
  `LILY_GLIMMER_TILE_KV=0` restores the original Q/K/V/gate dispatches
  and disables Q/gate packing. Smaller batches, mixed quantization within
  the attention group and repacked weights keep their usual paths.

## Check the port

Run the kernel comparisons on a Vulkan device. The session check uses
the target alone to test interrupted prefill, prefix forks and snapshot
restore. The speculation check also needs the assistant and exercises
draft verification and rollback.

```sh
cargo test --locked --lib -- glimmer tiled_q4_k_kv packed_q4_k_verify \
  gemv_q4_k_r4_matches_cpu_and_is_row_invariant_m1_to_m8 --test-threads=1
LILY_GLIMMER_GGUF="$model" cargo test --release --locked \
  --test test_engine_conformance -- --ignored glimmer::session --test-threads=1
LILY_GLIMMER_GGUF="$model" LILY_DFLASH2="$dir/assistant" \
  cargo test --release --locked --test test_engine_conformance -- \
  --ignored glimmer::speculation --test-threads=1
```

Use `lily-probe --model "$model" --tokens prompt.json --out result.json`
with a JSON array of token IDs to compare greedy steps against another
runtime using the same file. For performance measurements use
`lily-bench` and interleave runs on the same input with and without
`--dflash2 "$dir/assistant" --drafts 5`. Acceptance depends on the prompt.

### M5 Max check on 2026-12-18

On a 128 GB M5 Max running Linux 7.3.0-daily31+, commit `c703ad6`
produced identical greedy token traces with and without the assistant
on a repetitive Python completion. After one warm-up pair, three
interleaved pairs gave the following decode rates. The assistant accepted
53 of 55 proposals in each measured run. Less predictable prompts can
benefit less or slow down.

| Configuration | Run 1 (tok/s) | Run 2 (tok/s) | Run 3 (tok/s) |
|---|---:|---:|---:|
| Plain | 32.8 | 32.7 | 32.7 |
| DFlash2, up to five proposals | 51.0 | 51.0 | 51.0 |

The bench binary's SHA-256 was
`4a3ede7a8af7568a2347e7c5d494e40242f7a8398b8f236bea15dd6879409d2c`.
To reproduce the workload, generate the input below and alternate
`lily-bench --model "$model" --prompt-text text --prompt-len 192 --decode-steps 64 --json-out run.json --tokens-out run`
with the same command plus `--dflash2 "$dir/assistant" --drafts 5`.
Use a separate output stem for each run.

```python
with open("text", "w") as f:
    f.write("<|begin_of_text|># Python unit conversion utilities\n\n")
    for unit, factor in [
        ("kilometers", 1000), ("centimeters", 0.01), ("miles", 1609.344),
        ("feet", 0.3048), ("inches", 0.0254), ("millimeters", 0.001),
        ("yards", 0.9144),
    ]:
        for src, dst, op in [(unit, "meters", "*"), ("meters", unit, "/")]:
            f.write(f"def {src}_to_{dst}(value: float) -> float:\n")
            f.write(f'    """Convert {src} to {dst}."""\n')
            f.write(f"    return value {op} {factor}\n\n")
```

The numerical comparison used llama.cpp on CPU with the same GGUF.
Following the reference tokens, the five greedy choices after a 2,601-token
prompt all matched. Seven of eight matched after the six-token prompt
beginning with BOS and `The capital of France is`. On step six the two
leading tokens exchanged places, with a reference log-probability gap of
0.0073. The largest absolute difference in log probability at the reference
winner across the two probes was 0.024. This check exercises the local
ring wrap but does not establish accuracy at the full context limit.
