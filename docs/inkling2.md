# Inkling 2 Mini

lily serves Thinking Machines Lab's **Inkling 2 Mini** (26.4B total parameters,
~3.4B–5.4B active: 24 physical layers with layers 6–17 looped 3 times for 48
logical layer visits, 128 routed experts top 8 with SITU activation,
relative-position attention with zero sink and causal short convolutions) from
published GGUF files on the Linux/Vulkan backend (both M5 matrix-unit GPUs and
M4 / non-matrix-unit GPUs).

Both native Thinking Machines safetensors directories (`thinkingmachines/Inkling-2-Mini`
— BF16 dense weights, NVFP4 layers 0–19 experts, MXFP8 layers 20–23 experts, and
`mtp.safetensors` DSpark drafter) and published GGUFs (`ggml-org/Inkling-2-Mini-GGUF`
mainline `inkling2_loop` and Unsloth's root `inkling2` looped GGUFs) load directly
without external conversion.

Resident loads without a drafter or memory limit batch up to four
requests during decode. Each request retains separate KV and short
convolution histories for each visit to a layer. The GPU prepares these
histories together, then computes attention with each request's own
position and key chunks. Adjacent rows with the same number of partial
results share a reduction. A row that writes its final result directly
skips the reduction. Use `--mtp-drafts 0`
to leave the companion unloaded or `--max-batch 1` for serial service.

## Files for 16 GB, 32 GB, 64 GB and 128 GB machines

| Machine | Repository | File / Directory | Size | Notes |
|---|---|---|---|---|
| 16 GB | `unsloth/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.49 GB | Fits resident with slim DFlash2 under `--memory-limit-gb 8.8` (`--checkpoints-per-session 1`) |
| 16 GB | `unsloth/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 9.14 GB | Higher-quality 2-bit dynamic quant for 16 GB |
| 32 GB | `ggml-org/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-IQ4_NL.gguf` | 17.63 GB | 4-bit layers 0–19 experts, Q8_0 layers 20–23 & attention |
| 32 GB | `unsloth/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.63 GB | Unsloth dynamic 4-bit quant |
| 32–64 GB | `thinkingmachines/Inkling-2-Mini` | HF checkpoint directory | 19.6 GB | Native NVFP4 (L0–19) + MXFP8 (L20–23) + BF16 + `mtp.safetensors`; ~19.9 GB resident |
| 64 GB | `ggml-org/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-Q8_0.gguf` | 27.82 GB | Near-lossless 8-bit |
| 128 GB | `ggml-org/Inkling-2-Mini-GGUF` | `Inkling-2-Mini-BF16.gguf` | 52.23 GB | Full BF16 reference precision |

Optional add-ons (automatically discovered beside the model GGUF, or inside the native HF directory):

- **DSpark speculative drafter**: `mtp.safetensors` (0.61 GB, bundled in
  `thinkingmachines/Inkling-2-Mini`) or GGUF drafters from
  `unsloth/Inkling-2-Mini-GGUF`, in either of its two GGUF layouts. Since
  2026-11-23 the repository root's `dspark-Inkling-2-Mini-Q8_0.gguf` (0.50 GB,
  also in `Mainline_Support/`) is the llama.cpp mainline layout, which folds the
  drafter's `hidden_out` into the unembedding (`markov_w2`); the earlier layout
  is the root's `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (0.40 GB, the same file
  as `Old_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`) and
  `dspark/dspark-Inkling-2-Mini-BF16.gguf` (0.65 GB). lily takes the smallest
  drafter that loads from the model's folder and `dspark/`: the old Q8_0, then
  the mainline Q8_0, then a BF16. The layouts differ only in where the Markov
  correction meets the quantized LM head, so they accept the same drafts up to
  near-ties. The mainline file adds one `[vocab, rank]` GEMV per draft, but its
  drafts do not depend on each other before the LM head, so lily unembeds them
  in one GEMV of the draft head where that gives each draft the same bits as
  one at a time; it measures this at load and says so on stderr. With the
  published Q4_K head on a base M5 MacBook Air a draft step then costs about
  the same with either file (9.6 against 9.5 to 9.7 ms at `--mtp-drafts 3`,
  2026-12-13). A `dflash` GGUF that does not load is named on stderr rather
  than skipped silently. Enabled with `--mtp-drafts 3` (up to 7). The server's
  adaptive depth may also take plain steps without drafts where DSpark's
  acceptance is too low to pay for its verify rows (`docs/server.md`,
  "Speculative depth"). When the main LM head is BF16, lily drafts with a Q8_0
  copy of it (Q4_0 under a memory limit, `--memory-limit-gb` or the automatic
  one) while keeping exact BF16 `output.weight` for speculative verification.
- **DFlash2 parallel block-diffusion drafter** (`--dflash2` / `LILY_DFLASH2`):
  [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
  (5-layer bidirectional block-diffusion drafter with `block_size=8`, 2048-token
  sliding window, `final_logit_softcapping=30.0` with `after_correction` Markov
  selector; quantized to `Q8_0` on unconstrained loads ~594 MiB, or `Q4_K` with
  opt-in `Q8_0` selector codebooks ~260 MiB and a compact `2080`-slot KV ring
  under `--memory-limit-gb` on non-matrix-unit GPUs). Taps the same 4 logical visit
  points as DSpark (`[5, 23, 41, 48]`), pairs with a single-pass wide `Q8_0`
  draft LM head on full-resident native loads (`--mtp-drafts 7`), and
  outperforms DSpark across 1K, 4K, and 8K context with 128/128 bit-exact greedy
  parity (hybrid DSpark fallback stays opt-in via `LILY_DFLASH2_HYBRID=1`).
  DFlash2's confidence gate prices proposals with a fixed verify cost measured
  with every expert resident, so under SSD expert streaming or a memory limit
  `AdaptiveDepth` sets the depth from measured step times instead, and the gate
  trims proposals below it. `LILY_DFLASH2_SELF_GATE=1` or `=0` forces either
  choice on every load. `LILY_VERIFY_COST=first,marginal` (both finite and
  positive, e.g. `1.07,0.07`) replaces the gate's cost curve, including a
  tuned one.
- **Vision tower** (`mmproj`): `src/inkling2/vision.rs` implements the
  `inkling2v` ViT + projector (`mmproj-F16.gguf` / `mmproj-BF16.gguf` /
  `mmproj-Inkling-2-Mini-Q8_0.gguf`); HTTP image-request routing for 20x20
  patches and Inkling 2 placeholders is a follow-up.

## Running it

```sh
# 16 GB (M4 Air / low-RAM): UD-Q2_K_XL or UD-IQ2_XXS
./target/release/lily --model ~/models/Inkling-2-Mini-UD-Q2_K_XL.gguf \
  --memory-limit-gb 10.2 --mtp-drafts 0 --checkpoints-per-session 1 \
  --decode-checkpoint-tokens 0 --pin-weights off

# 32 GB: IQ4_NL (or UD-Q4_K_XL) with DSpark speculative decoding
./target/release/lily --model ~/models/Inkling-2-Mini-IQ4_NL.gguf \
  --memory-limit-gb 22 --mtp-drafts 3 --decode-checkpoint-tokens 0 \
  --pin-weights off

# 32 GB / 64 GB / 128 GB: native Thinking Machines HF directory (NVFP4 + MXFP8 + BF16 + DFlash2)
./target/release/lily --model ~/models/Inkling-2-Mini-native \
  --dflash2 ~/models/Inkling-2-Mini-DFlash2 --mtp-drafts 7 --pin-weights off

# 32 GB / 64 GB / 128 GB: native Thinking Machines HF directory (NVFP4 + MXFP8 + BF16 + mtp.safetensors)
./target/release/lily --model ~/models/Inkling-2-Mini-native \
  --memory-limit-gb 44 --mtp-drafts 3 --pin-weights off

# 64 GB / 128 GB: full Q8_0 or BF16 GGUF with DSpark + vision mmproj beside it
./target/release/lily --model ~/models/Inkling-2-Mini-Q8_0.gguf \
  --memory-limit-gb 44 --mtp-drafts 3 --pin-weights off
```

## Architecture & kernels

- `src/inkling2/`: `config` (parses HF `config.json`, mainline `inkling2_loop`,
  and Unsloth `inkling2`), `native` (direct `thinkingmachines/Inkling-2-Mini`
  safetensors + `mtp.safetensors` loader with lossless parallel NVFP4 repack and
  MXFP8→Q8_0 conversion), `schema` (validates every tensor's shape and GGML
  block type, including optional per-expert NVFP4/MXFP4 `.scale` tensors),
  `reference` (f32 CPU reference for every op), `dspark` (3-layer DFlare
  drafter + `rnn_hidden` Markov head), `vision` (23-layer `inkling2v` ViT with
  2D RoPE, LayerScale, 2x2 merge + GELU-ERF projector), `ane_prefill` (H16/H17
  ANE prefill offload), and `tokenizer` (GPT-4o / o200k BPE + chat template).
  Execution, 48-slot KV + short-conv state, looped core, auto memory limit,
  and 2-tensor GGUF SSD expert streaming live in `src/graph_ir/inkling2_exec/`
  (on tight-RAM Linux laptops, streamed reads default to `POSIX_FADV_DONTNEED`
  and auto-ANE takes only the memory above 75% expert residency, skipping
  when there is none, unless `LILY_ANE_PREFILL` is set).
  For a near-resident GGUF, automatic placement can concentrate the
  shortfall in one quantization bucket if it retains at least 7/8 of its
  experts. Single-token decode records each visit's routed IDs separately
  in prompt scratch. Fully pinned buckets share the next CPU cache wait,
  with a final wait before scratch reuse. Multi-row passes and expert
  tracing retain a wait per visit. Explicit `--expert-slots` keeps the
  proportional slot split.
- Unsloth GGUFs store the loop controllers in F32 although every value is
  exactly BF16. The loader repacks each looped layer whose 12 controller
  tensors pass that check to BF16 and leaves their F32 ranges unmapped
  (-54 MiB pinned for UD-Q2_K_XL, half the controller bytes read per token).
  The 1..=4 row BF16 controller kernels sum in the F32 kernels' order and
  runs over 8 rows widen the weights back to F32 first (exact bit-identity
  on 1..=4 and >8 rows; 5..=8 row full-norm verify steps on matrix-unit GPUs
  accumulate eight-wide in F32, differing only in rounding;
  `src/graph_ir/inkling2_exec/load.rs`).
  `LILY_INKLING2_REPACK_BF16=0` keeps the F32 tensors for an A/B on one binary.
- Under `--memory-limit-gb` (or the automatic 16 GB limit) on GPUs without
  matrix units, Inkling 2 keeps `token_embd.weight` file-backed via shared
  `PagedEmbed` (`-235 MiB` on `IQ4_XS`; override with `LILY_EMBED_PAGED=1` /
  `0`), caps prompt prefill scratch to 256 rows (`-430+ MiB` vs 1024-row
  scratch), skips the 24 MiB `rel_table` scratch buffer on GPUs where `m8`
  attention always fuses relative-position bias inline, and packs DFlash2 with
  `Q4_K` linears, opt-in `Q8_0` selector codebooks (`-92 MiB`), and a
  `2080`-slot ring so `UD-IQ2_XXS` + DFlash2 fit resident under
  `--memory-limit-gb 8.8` (`--checkpoints-per-session 1`) with bit-exact
  target logits.
- On GPUs with 8x8 FP16 matrices but no 16x16 matrix units, that 256-row chunk
  widens to 512 rows when every expert is resident and the usable context stays
  the same. `LILY_PREFILL_CHUNK=<rows>` (a power of two from 32 to 1024) asks for
  another chunk on any GPU, with or without a memory limit. Under a limit it can
  cost context or expert slots, and the limit can still narrow it.
- On GPUs without matrix units, Inkling 2 defaults to `q8` K/V caches
  (`--kv-cache q8` / `LILY_KV_CACHE=q8`): 32-value `i8` groups with `f16`
  scales (`17/32` of F16 size: `1.0625` vs `2` bytes/value) across `kv_prep`,
  `kv_prep_prefill`, `attention_m8*`, `attention_split_fused`, and
  `attention_fused` (`attention_split_rel` stays F16-only), keeping separate
  disk-tier checkpoints from F16 runs. Pass `--kv-cache bf16` (or
  `LILY_KV_CACHE=bf16`) for F16 caches. Matrix-unit GPUs keep F16 caches
  (`q8` is ignored there); `--kv-cache nvfp4` and `nvfp4h` are refused.
- `src/kernels/inkling2.rs` and the `inkling2` Vulkan compute shaders in
  `src/kernels/vulkan/` (`inkling2_norm_mix.comp`, `inkling2_attn.comp`,
  `inkling2_gemm.comp`, `inkling2_moe_decode.comp`, `inkling2_ctrl_dspark.comp`,
  `inkling2_sgemm_m8.comp` for `IQ4_XS` projections and `IQ3_XXS` experts in
  prefill, etc.):
  RMSNorm, per-head L2 clip with log-scale `tau`, vectorized block
  attention-residual mix with optional fused RMSNorm, rank-64 F32/BF16 cross-pass
  loop controllers, static and dynamic causal short convolutions (parallel
  prefill + sequential decode/verify), tiled relative-position bias, Split-K GQA
  attention (decode/verify + DSpark), matrix-unit FlashAttention
  (`inkling2_attn_mu`, `AD=128`, `BQ=16`, `BK=128`) with implicit zero sink and
  fused sigmoid gate, subgroup top-8 sigmoid router with bias & `route_scale`,
  SITU activation, constant-cache LUT NVFP4 & specialized fused decode/verify
  MoE kernels (1..8 token tiles for IQ/Q2_0 paths), and matrix-unit grouped MoE kernels
  (`inkling2_gemm_moe_gu_situ_*`, `inkling2_gemm_moe_down_*`) covering all 20
  GGML types (including `NVFP4`, `Q2_0`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ1_M`,
  `IQ4_XS`, `MXFP4`, `IQ4_NL`, `Q8_0`, `BF16`).
- `lily-inkling2`: bring-up, profiling (`--kernel-profile`, `--ctx-len`), and
  benchmark tool (`fit`, `chat`, `bench`, `profile`).

## Measured throughput

### M5 Max (128 GB `j716c`, Linux / Borealis, matrix units)

- Native `thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2`
  (`--dflash2 ~/models/Inkling-2-Mini-DFlash2 --mtp-drafts 7`, exact oMLX
  `code_python.txt` raw continuation, 3-trial medians, max fans, 2026-12-08,
  128/128 bit-exact greedy parity vs plain & DSpark):
  - **1K**: **104.1 tok/s** greedy (`109.1` peak, +17.1% vs same-session DSpark
    `88.9`) / **88.8 tok/s** sampled (`93.4` peak, +11.6% vs DSpark `79.6`).
  - **4K**: **133.7 tok/s** greedy (`135.4` peak, +27.6% vs same-session DSpark
    `104.8`) / **120.0 tok/s** sampled (`169.1` peak, +34.8% vs DSpark `89.0`),
    4K PP **2,595 tok/s**.
  - **8K**: **150.0 tok/s** greedy (`159.4` peak, 2.00× vs same-session DSpark
    `74.9`) / **144.6 tok/s** sampled (`155.0` peak, +22.2% vs DSpark `118.3`),
    8K PP **2,629 tok/s**.
- Native `thinkingmachines/Inkling-2-Mini` (19.9 GB resident, 4.1 s load,
  bundled `mtp.safetensors` + Q4_0 draft LM head):
  - **Prefill**: **2,420 tok/s** at 1,024 tokens, **2,361 tok/s** at 4,096 tokens
    (1.74 s), **2,122 tok/s** end-to-end on the 5,318-token `served5.py`
    `long-context` prompt (2.50 s TTFT).
  - **Decode**: **49.6 tok/s** plain decode (`--mtp-drafts 0`), **83.6 tok/s**
    at `--mtp-drafts 3` and **87.2 tok/s** at `--mtp-drafts 5` (1,024-token
    prompt), **59.3 tok/s** at 4,096-token context (`--mtp-drafts 3`), and
    **54.6–78.3 tok/s** across the 5-prompt `served5.py` suite (**78.3 tok/s**
    on `code`, **60.0 tok/s** on 5,318-token `long-context`).
- `Inkling-2-Mini-Q8_0.gguf` (27.81 GB) + `dspark-Inkling-2-Mini-Q8_0.gguf` (0.40 GB):
  - **Prefill**: **2,291 tok/s** at 1,024 tokens, **2,214 tok/s** at 4,096 tokens
    (1.85 s), **1,946 tok/s** on the 5,321-token `served5.py` `long-context` prompt.
  - **Decode**: **52.4 tok/s** plain decode (`--mtp-drafts 0`), **80.5 tok/s**
    at `--mtp-drafts 3` and **81.7 tok/s** at `--mtp-drafts 5` (1,024-token
    prompt), **59.9 tok/s** at 4,096-token context (`--mtp-drafts 3`).

### 16 GB M4 Air (Linux 7.3.0 / Borealis)

- `Inkling-2-Mini-UD-Q2_K_XL.gguf` (9.14 GB) + `dspark-Inkling-2-Mini-Q8_0.gguf` (0.40 GB)
  with `--memory-limit-gb 10.6 --mtp-drafts 3 --checkpoints-per-session 1 --decode-checkpoint-tokens 0 --pin-weights off`
  (11.4 GB on the GPU, up to 37 852 tokens of context with 1 snapshot and DSpark):
  **17.8 tok/s** end-to-end decode (73 generated tokens, 50/66 drafts accepted, 19.5 tok/s GPU steady-state,
  identical greedy token IDs to plain decode), **13.0 tok/s** plain decode (`77.2 ms/tok`),
  **49.9 tok/s** prefill (256 tokens, 64-row chunks).

### Inkling 2 batching and checkpoint measurements

The December 19 experiments used Linux Vulkan builds based on
`2b2b423`. The measurements below refer to the original builds.
The corresponding commits after rebasing onto `cc22a31` are included
so the changes can be inspected in this branch.

| Measured build | Rebased commit | State of the implementation |
|---|---|---|
| `1a4b14e` | `0ccb415` | Before the NVFP4 verification fix |
| `de8126d` | `962c78c` | Batched decode with full-ring copies |
| `20581d5` | `2dba509` | Packed checkpoints and convolution histories |

#### Batched attention on a reduced native checkpoint (2026-12-19)

To fit four resident sessions on the M4 Air, the test kept all 48 layer
visits and the original attention weights, with the first 16 experts in
each layer, eight selected per token, and the first 16,384 vocabulary
entries. The full checkpoint can have different throughput and routing.

The table gives aggregate decode tokens/s, median and range over four
interleaved pairs on mains power. Both builds ran `lily-bench` with
`--prompt-len 64 --decode-steps 32 --gpu-timing`, GPU parking, greedy
sampling, `LILY_ANE_PREFILL=0` and the indicated `--batch-rows`.

| Rows | Serial attention within each batch | Grouped attention |
|---:|---:|---:|
| 1 | 18.92 (18.79–19.32) | 18.97 (18.61–19.27) |
| 2 | 27.23 (27.14–27.33) | 27.57 (27.41–27.79) |
| 4 | 26.25 (26.14–26.38) | 26.86 (26.76–26.94) |

All paired token digests matched. The throughput changes fall inside
the usual 3–4% noise band. A separate four-row kernel profile confirmed
that the same 192 M8 attention splits needed 48 combines per step, down
from 192. Rows with different chunk counts can need more combines.

#### Sharing weights across decode sessions (2026-12-19)

On Vulkan, two to four sessions can share the BF16 attention output
projection when it runs in the fused short-convolution kernel. Each row
reads and advances its own three-token history. The matrix-unit path
keeps its existing projection. In the first experiment, resident NVFP4
layers also grouped requests that chose the same expert to reuse the
gate and up weights. These intermediate builds still issued the down
projection separately for each session.

On the M4 Air, four interleaved runs per build and row count compared
grouped attention alone, then the shared BF16 projection, then both
weight optimizations. Values are aggregate decode tokens/s, median
(range). The runs used mains power, GPU parking, greedy sampling,
`LILY_ANE_PREFILL=0`, `--prompt-len 64`, `--gpu-timing` and the indicated
`--batch-rows`. Both fixtures kept the first 16,384 vocabulary entries.

| Fixture | Rows | Grouped attention | + BF16 projection | + NVFP4 gate/up |
|---|---:|---:|---:|---:|
| 48 visits, 16 experts | 1 | 19.23 (18.86–19.36) | — | 19.19 (18.92–19.49) |
| 48 visits, 16 experts | 2 | 27.37 (27.23–27.64) | 30.55 (30.38–30.61) | 31.18 (30.78–31.47) |
| 48 visits, 16 experts | 4 | 26.82 (26.14–26.91) | 36.44 (36.27–36.99) | 41.26 (41.02–41.41) |
| First 6 layers, 128 experts | 2 | 211.75 (210.05–212.67) | 230.31 (226.42–234.02) | 232.01 (230.84–233.33) |
| First 6 layers, 128 experts | 4 | 266.89 (266.59–268.06) | 318.82 (311.98–319.87) | 315.95 (312.39–317.90) |

The 48-visit fixture above ran 32 decode steps. Selecting eight of just
16 experts favors sharing. With four rows, gate/up reuse added 13.2%
over the projection alone. The second fixture kept all 128 experts in
the first six layers, disabled looping and ran 96 steps. There the
incremental change was within the 3–4% noise band at both widths.
Compare builds within each fixture. Neither measures full-model speed.

Separate four-row profiles on the 48-visit fixture showed 48 projection
dispatches per step, down from 192, and 44 grouped NVFP4 gate/up
dispatches. All timed token digests matched across builds. Both fixtures
also passed the serial comparison for logits, draws and penalty counts.

#### Batched expert projections on Vulkan (2026-12-19)

In `20581d5`, resident NVFP4 and Q8_0 layers can share gate and up
weights across requests routed to the same expert. The fused down
projection interleaves sessions over the same output channels in one
dispatch. It weights each lane before summing across experts and updates
each request's own convolution history. The top-eight NVFP4 kernel
processes pairs of output channels. A separate four-row profile counted
1,011 dispatches per step across 48 visits, down from 1,443.

Both tests below used mains power, Vulkan, GPU parking, greedy decoding,
`LILY_ANE_PREFILL=0`, `--prompt-len 64` and `--gpu-timing`. The 48-visit
fixture ran 32 steps with 16 experts per layer. The first six layers
ran 128 steps with all 128 experts and no loop. Both used the first
16,384 vocabulary entries. Values are aggregate decode tokens/s,
median (range) of four interleaved pairs at each `--batch-rows` setting.
The last column is the median of the four paired percentage changes.

| Chip | Visits | Rows | Control | Batched projections | Paired change |
|---|---:|---:|---:|---:|---:|
| M1 | 48 | 1 | 11.10 (11.08–11.12) | 11.24 (11.22–11.24) | +1.3% |
| M1 | 48 | 2 | 14.38 (14.34–14.40) | 19.02 (18.96–19.19) | +32.4% |
| M1 | 48 | 4 | 16.62 (16.57–16.63) | 28.56 (28.52–28.65) | +72.1% |
| M4 | 48 | 1 | 19.08 (18.83–19.24) | 19.00 (18.94–19.33) | +0.2% |
| M4 | 48 | 2 | 27.15 (27.04–27.25) | 33.22 (33.00–33.56) | +22.2% |
| M4 | 48 | 4 | 26.11 (26.09–26.22) | 48.02 (47.90–48.38) | +84.0% |
| M1 | 6 | 1 | 78.55 (78.07–78.83) | 82.82 (82.72–82.93) | +5.4% |
| M1 | 6 | 2 | 111.04 (110.94–111.14) | 131.06 (130.92–131.20) | +18.0% |
| M1 | 6 | 4 | 132.11 (131.57–132.11) | 187.99 (187.98–188.84) | +42.6% |
| M4 | 6 | 1 | 147.15 (145.97–147.78) | 147.95 (146.38–148.89) | +0.5% |
| M4 | 6 | 2 | 210.35 (208.90–210.75) | 240.86 (237.23–241.13) | +14.3% |
| M4 | 6 | 4 | 261.90 (255.09–264.33) | 337.62 (333.62–340.28) | +28.6% |

Every pair had identical token digests on its own device. M4 used
`2b2b423` as the control. M1 used the same code with only the BF16
loop-order fix. The M1 compiler had unrolled some one-row reductions
differently from the wider ones, so the old build already gave
different logits when another row joined. Tests compare logits, draws
and penalty counts against serial decode and repeat with fully
populated histories past the physical wrap.

The BF16 fix can change a solo result on M1. Using the 48-visit
fixture, a teacher-forced probe compared the top 32 logits over four
synthetic prompts, 196 positions in total. The optimized build matched
the BF16-ordered control at every position on both chips. Compared
with unmodified main, one M1 position changed its top token. The old
and new winning margins were 0.012 and 0.054. M4 matched throughout.
The NVFP4 verification fix in `de8126d` keeps the retained prefix
independent of how many rejected tokens also chose its experts. The
DSpark rollback and sampled replay checks passed on the M1 fixture
with 48 visits and the full vocabulary.

The ordinary single-request path was timed separately without
`--batch-rows`. Six interleaved repeats on the 48-visit fixture used a
64-token prompt and 48 decode steps. Median throughput on unmodified
main and `20581d5` was 11.12 and 11.28 tokens/s on M1, 16.37 and 16.62
on M4. Paired changes were within the usual 3–4% noise band. Each
device produced the same token digest in every timed solo run.

A separate six-layer run used 64 prompt and 64 decode tokens with
`--sample --seed 42`. At three and four rows each device produced the
same token digests for a given width on both builds, with parking on
and off. With parking on, four interleaved pairs gave median paired
gains of 30.6% and 41.9% on M1, 23.0% and 28.2% on M4. With
`--no-park` the corresponding gains were 30.5% and 41.9% on M1,
21.7% and 27.4% on M4. The parking modes ran in separate blocks,
so only comparisons within each mode were interleaved.

These results cover reduced checkpoints on Linux. Expert overlap is
higher with 16 experts, and the six-layer run omits the loop and the
last four layers. Neither run predicts full-checkpoint throughput.

#### Short sessions and checkpoint costs (2026-12-19)

A resident base session that fits in one 256-token chunk starts with
256 local K/V slots per visit. At the first growth past that chunk,
one GPU pass moves the written prefixes into full rings while the rows
are still at their absolute positions. Longer prompts start with full
rings. Fitted and speculative sessions also start with full rings, so
their existing peak reserve still covers growth one global pair at a time.

On the 48-visit configuration a fresh 64-token state holds 47.9 MB,
down from 215.6 MB. The convolution histories share one allocation,
with separate views for each visit. A checkpoint keeps those histories
and the last 1,024 local rows at most, in the same chronological byte
order as the existing disk format. The target snapshot takes
3,833,856 bytes plus 163,840 bytes per retained row. Drafter state is
separate. The allocation and the copy happen at checkpoint boundaries.

The table shows save time in ms, including allocation, with nonzero
synthetic histories at the native dimensions. The control uses the
full-ring copies from `de8126d`, and the candidate uses the session
code from `20581d5`. Each process checked live, saved and restored
bytes in a warm-up, then timed three saves and restores per position.
Values are the median (range) of four interleaved process medians on
mains power. The last position splits each local ring at physical wrap.

| Position | M1 control | M1 packed | M4 control | M4 packed |
|---:|---:|---:|---:|---:|
| 31 | 821.84 (821.66–822.45) | 0.95 (0.93–0.96) | 78.35 (78.33–78.64) | 0.50 (0.43–0.55) |
| 256 | 821.82 (821.64–822.40) | 2.14 (2.11–2.17) | 78.36 (78.10–78.49) | 1.17 (1.15–1.20) |
| 1,024 | 821.83 (821.76–822.35) | 6.16 (6.13–6.19) | 78.30 (78.11–78.43) | 6.10 (5.29–6.19) |
| 1,300 | 821.85 (821.72–822.54) | 20.01 (19.96–20.54) | 78.42 (78.35–78.50) | 4.31 (3.82–6.35) |

A separate allocation test grew a 64-token state at positions 65, 129,
257, 513 and 1,025. The control kept full local rings and copied growing
global prefixes on the CPU. Across four interleaved processes with four
timed iterations each, median total allocation and growth time fell from
263.66 to 22.36 ms on M1 and from 34.46 to 26.28 ms on M4. On M4 the
initial allocation alone took longer (3.71 vs 2.56 ms). The cumulative
time through 256 tokens was similar (5.68 vs 5.72 ms).

#### HTTP checkpoint and replay measurements (2026-12-19)

To isolate the session changes, compare `de8126d` and `20581d5` with
the same decode kernels. Both runs used 16 experts and the full
vocabulary. Each trial started a fresh server on mains power with
`--max-seq 1536 --mtp-drafts 0 --decode-checkpoint-tokens 16`,
one prompt checkpoint, disk caching and stats off. The batch and session
limits both equalled the client count. The table gives the elapsed time
from sending the fresh greedy requests until all clients finished.
Values are medians (ranges) in ms over four interleaved pairs.

| Chip and fixture | Clients | Control | Packed | Median paired change |
|---|---:|---:|---:|---:|
| M1, 48 visits | 1 | 7,580 (7,549–7,591) | 5,069 (5,045–5,086) | −33.1% |
| M4, last six layers | 4 | 1,903 (1,882–1,906) | 1,795 (1,789–1,814) | −5.3% |

M1 processed a 31-token prompt and generated 43 tokens, saving two
decode checkpoints. M4 processed prompts of 31, 52, 73 and 94 tokens
and generated 43, 29, 68 and 49 tokens respectively. A separate replay
of the first prompt reused 30 tokens in every trial. Output hashes,
finish reasons and token counts matched. The time saved depends on the
number of checkpoints, the window size and the device.

With the default session limit, each machine also kept ten short
sessions resident through four greedy and six seeded requests with
frequency penalties on the sampled requests. Each response matched
the serial run. The M1 cache used about 1.2 GB. An earlier build
(`1a4b14e`) ran out of device memory on the third serial request under
the same settings.

A separate M4 batch mixed prompts of 232, 250, 1,009 and 1,267 tokens.
During generation two sessions grew beyond 256 tokens, one crossed the
1,024-token window and one wrapped its 1,280-slot ring. Replaying each
prompt reused all but its last token. All four responses matched across
fresh and replayed requests in both serial and four-row runs.
