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

For concurrent text generation, use `--mtp-drafts 0` on a resident load
without a memory limit. Up to four requests can decode in one GPU pass.
Each session owns its recurrent state, attention history and sampler.
Set `LILY_BATCH_VERIFY=copy` with that flag to check one suffix prediction
per request when replay state fits in unused scratch. Narrow loads
without that space retain one-token steps.
Streaming experts, loading the MTP head or setting `--max-batch 1` keeps
service serial. See [batching](server.md#batching) for admission limits.

Streaming responses, tools and session reuse in memory and on disk are
supported in both modes. Resident models use up to 1,024
prompt rows on GPUs with verified matrix support. Other GPUs and
streamed models default to at most eight rows. Streamed experts shared by several
rows in the chunk are read just once. The server caps context at 262,144
tokens. Start with short prompts. Vision and the Flash variant are
unsupported. The graph uses float32 caches regardless of `--kv-cache`.
It uses BF16 dense weights directly, with float32 accumulation and no
runtime FP8 rounding. Expect differences from the NVIDIA FP8 path.

## Matrix prefill

Lily automatically uses wide prefill on Linux with resident weights and
verified 16×16 BF16 matrix support. It also uses FP16 projections on a
compatible ANE when memory permits. Start Lily with no tuning flags.

```sh
./target/release/lily --model "$model" \
  --bind 127.0.0.1:8080 --stats-db off
```

Check for `split BF16 true` and the actual row count in the startup log.
Lily chooses the largest power of two from 32 to 1,024 that fits after
reserving the session and MTP scratch. Set `LILY_PREFILL_CHUNK` to compare
specific widths. With streamed experts or too little space, Lily retains
the narrow GPU graph. A partial chunk under 32 tokens always uses the
original projections. Decode and MTP verification are unchanged.

The first recurrent block keeps the original float reduction. On a
2,051-token prompt, starting matrix multiplication at the input changed
the top token and raised KL divergence from the reference to 0.684.
Starting after the first block restored the top token and brought KL
down to 0.0067. The effect of rounding on routing varied across prompts
and did not decrease consistently as more blocks stayed in float.

The matrix kernels read the checkpoint's BF16 weights directly. They
round each float input to BF16 and also multiply the BF16 residual of
that rounding, accumulating both products in float. With at least 128
rows and 24 KiB of workgroup memory, the GPU groups the ten selections
per token by expert. Each tile evaluates up to sixteen selections with
the same MXFP4 weights using a 4-subgroup shared-LUT kernel (`nano_mx_fast`,
bit-identical to `nano_mx`; set `LILY_NANO_MX_FAST=0` to use the original
single-subgroup kernel) and writes results back in router order. Smaller
wide batches group four selections at a time with the original float
arithmetic. The indexer scores up to 32 queries at once, keeping each
query's causal limit and its own 2,048 selected keys. At 1,024 rows
the indexer reuses 128 MiB of matrix scratch for scores between
projections. That leaves more room for ANE surfaces while preserving
the requested session length.

Matrix reduction order and input rounding can change logits and expert
selection. Disk caches separate matrix and float sessions. Use
`LILY_ANE_PREFILL=0` for GPU-only matrix prefill. With no other overrides,
`LILY_NANO_MATRIX=0` restores the original eight-row float path and turns
off automatic ANE prefill. Set `LILY_NANO_MATRIX_R16=0|1` to force the
32-row (`0`) or spill-free 16-row (`1`) BF16 matrix kernel (default:
16-row for 128 rows or fewer, 32-row above).

## ANE prefill

The default 1,024-row matrix graph uses the ANE for chunks of at least
512 tokens. Smaller prompts and short final chunks stay on the GPU.
The ANE runs its entire compiled width even for a partly filled chunk.
At 512 tokens the two paths took about the same time on the M5 Max.
Narrower programs and the float graph retain the 32-row minimum.
Set `LILY_ANE_PREFILL=fp16` to request it explicitly, including
when `LILY_NANO_MATRIX=0`. Lily compiles the projections at startup.

Look for `Nano ANE: 12 GDP programs` in the startup log. Each program
projects the same input to queries, keys, values and output gates. While
it runs, Borealis evaluates the routed experts from the pre-attention
residual. The recurrent updates and sparse attention stay on the GPU.
Only prompt processing uses the ANE. Short tails, decoding, MTP proposals
and verification use the original GPU weights.

The default program writes all four projections into one packed surface.
Set `LILY_NANO_ANE_MULTI_OUTPUT=1` to try separate output surfaces on H17
with extended LOAD support. The four outputs share the input, one submission
and one completion fence. The GPU still converts each output to float.
Check the startup log for `multi-output` or `packed`. If the first program
cannot load with four outputs, Lily retries with the packed layout. If a
later multi-output program cannot load, Lily keeps the ones already loaded.
Disk sessions distinguish the layouts.

To check DMA-BUF interop on H17 without a checkpoint, run the ignored
`h17_projection_group_matches_packed` and `h17_nano_gdp_timing` library
tests with `--test-threads=1 --nocapture`. The timing test compares the
original single-output runner, the packed group and four output surfaces
at 1,024 rows using synthetic weights. It includes packing, synchronization
and unpacking. It excludes the concurrent routed experts, so measure full
prefill separately before choosing a layout.

The loader requires Linux ANE ABI v3 with DMA-BUF and sync file support.
It reserves space for the requested context and speculation before adding
programs. It chooses routed GDP layers from the output end to limit
how far FP16 differences propagate. The 1,024-row matrix graph can use
up to twelve layers. Other graphs keep the eight-layer limit, and
a smaller memory budget can reduce either count. With streamed experts,
no compatible ANE or insufficient memory, Lily keeps GPU prefill.
An execution error fails the request because the recurrent state may
already have advanced.
After a failure in an accelerated chunk, later requests run all GDP
projections on the GPU until restart.

The ANE uses FP16 activations and its own FP16 copy of the projection
weights. On the tested kernel, twelve layers require about 2.75 GB of
memory outside Vulkan, up from 1.83 GB for eight. Startup also takes
longer because Lily compiles four additional programs.
Rounding can change routing, logits and generated tokens. Disk sessions
are separated by precision, layer count and chunk settings.

- `LILY_ANE_PREFILL=0` keeps all operations on the GPU.
- `LILY_ANE_PREFILL_M` sets the ANE chunk width (default 128, or the
  GPU chunk width with matrix prefill).
  `LILY_ANE_PREFILL_MIN_ROWS` sets the smallest eligible chunk.
- `LILY_ANE_PREFILL_LAYERS` can lower the layer cap. To reproduce the
  previous policy, set `LILY_ANE_PREFILL_LAYERS=8` and
  `LILY_ANE_PREFILL_MIN_ROWS=32`.
- For a GPU-only control at the same width, set `LILY_ANE_PREFILL=0` and
  `LILY_PREFILL_CHUNK=128`. Both width settings take powers of two from
  8 through 1,024. The ANE minimum must fit the selected width.

To compare the final distributions with GPU-only prefill, including the
transition to sparse attention, run the checkpoint test on an idle machine.

```sh
LILY_MISTRAL5_DIR="$model" \
  cargo test --release \
  --locked --lib nano_ane_matches_gpu_prefill -- --ignored --nocapture
```

### Matrix prefill measurements

On 17 December 2026, build `fa10461` with explicit matrix settings on a
128 GB M5 Max ran Linux 7.3.0-daily29+ and
Borealis on mains power, with maximum fans before each benchmark.
The prompt was the first 1,024 tokens of the Python reference. Each
warmed run generated 64 tokens greedily with adaptive MTP. All nine
runs produced the same token IDs (digest `77d8d9ffdd106816`). The table
reports medians and prefill ranges, interleaved ABC, CBA, BAC.

| Configuration | Prompt tokens/s (range) | Prompt time | Decode tokens/s |
| --- | ---: | ---: | ---: |
| A · Original GPU + ANE, 128 rows (`aed162c`) | 236.0 (236.0–236.1) | 4.339 s | 65.4 |
| B · Matrix GPU, 1,024 rows | 1,098.4 (1,096.3–1,099.9) | 0.932 s | 66.5 |
| C · Matrix GPU + ANE, 1,024 rows | 1,139.0 (1,138.5–1,141.5) | 0.899 s | 65.7 |

The combined path saved 3.44 seconds per prompt. The ANE contributed
33 ms at the same width and required 1.81 GB plus about two seconds
once at model load. The second control run accepted 26 of 41 proposals
and decoded at 55.3 tokens/s. The others accepted 36 of 57. No runs
were discarded. These are warm prefill results for one text and length.

Use the original benchmark binary for A. For B and C, run the new
binary with `LILY_ANE_PREFILL=0` for B and no overrides for C.

```sh
./target/release/lily-bench \
  --model "$model" --prompt-text tools/reference/mistral5_reference.py \
  --prompt-len 1024 --decode-steps 64 --drafts 3 --json-out nano-matrix.json
```

On the checkpoint test, float grouping preserved the eight-row logits
and MTP proposals exactly. Matrix GPU and matrix GPU plus ANE preserved
the top token at 1,025, 2,051 and 2,115 tokens. KL divergence from the
float reference peaked at 0.00674 and 0.00661 respectively (rounded up).
At the default 131,072-token server context the combined path loaded
eight ANE programs. Repeating a 2,192-token HTTP prompt reused 2,191
tokens and produced the same response.

### Original ANE measurements

The following results predate expert grouping and matrix prefill.
On 17 December 2026 the 128 GB M5 Max ran Linux 7.3.0 with Borealis,
mains power and maximum fans. Each row is the median of three warmed
runs interleaved across the same binary. The workload used the first
1,024 tokens of the Python reference followed by 64 greedy decode steps
with adaptive MTP. All nine runs generated the same 64 tokens.

| Prefill | Prompt tokens/s (range) | Prompt time | Decode tokens/s |
| --- | ---: | ---: | ---: |
| GPU, 8 rows | 189.9 (189.7–190.1) | 5.392 s | 66.3 |
| GPU, 128 rows | 224.6 (224.4–224.6) | 4.560 s | 66.3 |
| GPU + ANE, 128 rows | 235.9 (235.8–236.0) | 4.341 s | 65.2 |

Wider GPU batches saved 832 ms. The ANE saved another 219 ms at the
same width. The difference in decode speed falls within normal run
variation. The ANE setup took 1.7–1.9 seconds once per model load, so
a warm server benefits more than a single short request.

```sh
# Use the pre-matrix build (aed162c) to reproduce this table.
for mode in 0:8 0:128 fp16:128; do
  width=${mode#*:}
  LILY_ANE_PREFILL=${mode%:*} LILY_PREFILL_CHUNK="$width" \
    LILY_ANE_PREFILL_M="$width" ./target/release/lily-bench \
    --model "$model" --prompt-text tools/reference/mistral5_reference.py \
    --prompt-len 1024 --decode-steps 64 --drafts 3 --json-out "nano-$mode.json"
done
```

The GPU-only paths produced identical logits and MTP proposals on
129- and 2,051-token inputs. With the last eight routed GDP projections
on the ANE, the top token stayed the same and KL divergence from the
GPU distribution was 0.000003 and 0.000010 respectively. An earlier
experiment using the first twelve GDP layers changed the top token on
the longer input (KL 1.296). This is why Lily limits the offload to late
layers.

## GPU decode

For one to four rows, a single GPU dispatch computes the six GDP
projections that share an input. Each workgroup reads one matrix and
writes to that projection's original buffer. This saves five dispatches
per recurrent block, or 160 per target pass. The BF16 weights, float32
dot products and reduction order stay the same. The ANE path still
produces four projections and leaves beta and decay on the GPU.

For resident targets of one to four rows without an ANE handoff, the
GPU can run the shortcut experts alongside attention. Both read the
incoming residual. The three GDP convolutions update separate histories
and verification checkpoints, so they can also run together. The shared
expert waits for the updated residual and the routed branch to finish
using its scratch. Readout and sampling resume serial execution. Larger
batches, ANE handoffs and streamed experts keep their previous ordering.

Lily submits these short target passes as one GPU job when all experts
are resident, no ANE handoff is needed and the context fits the dense
attention window (2,048 tokens). Longer contexts keep bounded batches
because the sparse indexer can scan up to a million keys.

For fewer than 32 rows, the GPU reads each pair of MXFP4 expert weights
with one byte lookup from a 256-entry workgroup shared-memory table.
Both values are exactly representable in half precision and widen to
float32 before the dot product. The scales and accumulation stay in
float32. Single-token decode projections and MXFP4 expert kernels can
evaluate 1, 2 or 4 output rows per subgroup while reusing each loaded
activation vector across rows with bit-identical float32 reduction order.
By default Lily uses `2` rows per subgroup for dense and GDP projections
on matrix-unit GPUs (`1` elsewhere) and `4` rows per subgroup for
`nano_expert`; set `LILY_NANO_LINEAR_R`, `LILY_NANO_GDP_R` or
`LILY_NANO_EXPERT_R` to `1`, `2` or `4` to override. Attention loads four keys per subgroup and gathers 16 values
per thread at a time. Dense and indexed reads both accumulate values
in their original order. These kernels also serve short prompt chunks
and verification, including long copies.

For each run of at most four rows (`run.len <= 4`) with at least 256
keys, sparse attention splits the position range across eight
workgroups per head instead of one. Gating per run rather than on the
total pass width keeps a session's attention numerics invariant across
multi-session and verify batches; the `mqa_partial` scratch buffer is
sized for all eight pass rows (`ROWS = 8` on Linux, ~1 MiB). Each
split keeps its own softmax peak and denominator, and a combine pass
rescales the partials into the global frame. The sums keep the
original order inside each split, so the result matches the
single-workgroup kernel to f32 softmax tolerance rather than
bit-for-bit. Set `LILY_NANO_MQA_SPLIT=0` to restore the original
kernel. Prefill uses the original kernel, since it already has one
workgroup per row.

## Multi-token prediction

The server uses the checkpoint's MTP layer when all experts fit and
there is room for the extra weights, verification scratch and requested
session. With streamed experts or a tight budget, the server keeps using
plain decoding. Check the startup log for placement and verification width.

By default the GPU chooses how far to draft on each step. It always
computes the first proposal. A raw softmax maximum of at least 0.5
allows the second proposal to run. A maximum of at least 0.8 on the
second allows the third. The GPU sets the dispatch counts for skipped
proposals to zero, so the chain needs no host round trip between tokens.

Before verification Lily keeps the first proposal and trims the rest at
the first low-confidence position. The thresholds for keeping completed
proposals are 0.4 for the second and 0.3 for the third. For example, a
second proposal at 0.5 goes to verification but does not trigger a third.
These decisions use the raw logits before temperature and truncation.
They do not depend on which token the sampler draws at that position.

ContextCopy can replace the neural chain when the current suffix matches
12 or more earlier tokens. It proposes up to seven tokens, then up to
15 on a 64-token match after a fully accepted copy. During a sustained
match Lily can skip the neural pass. This works for greedy and sampled
requests. A copied token has proposal probability one, so the same
rejection sampler can check it against the target.

- `--mtp-drafts 0` turns off solo speculation. A positive value caps the neural
  chain at up to three. Exact suffix copies have a separate limit.
- `LILY_ADAPTIVE_DEPTH=0` fixes the requested neural depth (default two).
  Confidence trimming still applies after the full chain runs.
- `LILY_DRAFT_GATE=0` disables both GPU gating and confidence trimming.
  With adaptive depth enabled, the shared controller then chooses zero
  to three drafts using recent acceptance and step times.
- `LILY_CONTEXT_COPY=0` disables copies and their extra scratch space.

The draft layer combines the next token's embedding with the preceding
hidden state. Each subsequent proposal uses the draft layer's own output.
The target checks the whole chain in one pass. On rejection Lily restores
the recurrent state at the accepted prefix and discards the unused cache
entries. Sampling uses the proposal probabilities for rejection sampling.
Greedy decoding checks each proposal against the target's top token.

MTP needs a budget of 60.3 GB plus the session reserve. It adds 12 KiB per
recurrent snapshot and 2.5 KiB per cached token. Plain and MTP sessions
have separate disk formats. With another 480 MiB free, Lily packs a Q4
copy of the vocabulary projection at load time to reduce draft bandwidth.
The target always uses the checkpoint's BF16 projection. Set
`LILY_NANO_BF16_DRAFT=1` to use it for proposals too.

After reserving the session and draft projection, Lily allows 480 MiB
of extra scratch for a 16-row verifier or 160 MiB for eight rows. With
less room it uses the original four rows. One row holds the pending
token. The prompt chunk width is independent of the verification width.

To compare fixed depths, use a real text file with at least 256 tokens.
The JSON reports include generated token IDs and the speculative runs
also report accepted and drafted counts.

```sh
for n in 0 1 2 3; do
  LILY_ADAPTIVE_DEPTH=0 LILY_DRAFT_GATE=0 LILY_CONTEXT_COPY=0 \
    ./target/release/lily-bench \
    --model "$model" --prompt-text prompt.txt --prompt-len 256 \
    --decode-steps 128 --drafts "$n" --json-out "nano-$n.json"
done
```

For the normal adaptive policy, run `lily-bench --drafts 3` without those
environment overrides. Set `LILY_TRACE_SPEC=1` to inspect draft lengths and
copy decisions on a synthetic prompt. The trace includes token IDs.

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
.venv/bin/python tools/reference/mistral5_reference.py "$model" /tmp/nano-ids.json --drafts 3
LILY_MISTRAL5_DIR="$model" cargo test --locked --lib mistral5 -- --ignored --test-threads=1 --skip nano_ane_matches_gpu_prefill
```
