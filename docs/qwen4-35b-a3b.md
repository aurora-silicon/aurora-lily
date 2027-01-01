# Qwen4-35B-A3B from Unsloth GGUFs (16 GB to 128 GB tiers)

lily serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) directly
from [Unsloth's published GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
through the `qwen4exp` engine (`src/qwen4exp/`, `src/kernels/qwen_gguf.rs`,
`src/kernels/vulkan/qwen_gguf.comp`, `qwen_gguf_gemm.comp`,
`qwen_gguf_g16_{gemv,sgemm,hc,moe_iq,moe_q8}.comp`, `qwen_gguf_sgemm_moe.comp`, `gemm_scalar.comp`).
It runs on both M5-family GPUs (using direct-BF16 shared-B and split-K
cooperative-matrix prompt GEMMs, 8-subgroup union-block sparse Flash Attention
with BF16 KV staging, fused BF16 prefill hyper-connection up+mix and fused
`Q8_0` inject+RMSNorm+inject transitions, parallel O(n) MoE grouping, vectorized
grouped-MoE dequant, subgroup gated RMSNorm, spill-free tiled PLE conv1d,
128B-coalesced decode GEMVs, 1-row `Q8_0` / fused BF16 hyper-connection reads,
and register-resident 256-TG GDN decode) and non-matrix-unit GPUs (M4/M1–M3 and RADV, using direct-FP16
half-block fused-dequant dense prefill GEMMs, single-pass 32×128 grouped-MoE
prefill GEMMs, 8-lanes/row decode GEMVs (32 lanes/row for `Q5_K` and `Q6_K` with
`shaderInt8`), shared-LUT IQ MoE decode, 2-row
`Q8_0` / parallel-epilogue `K`-quant hyper-connection reads, and automatic
Linux `accel/ane` ABI v3 `dma-buf` + `SYNC_FD` dense prefill offload on
H16/H17 ANE devices, all with zero `BFloat16TypeKHR` or
`CooperativeMatrixKHR` SPIR-V capabilities; only the
[`Cm8F32` GEMVs](#cm8f32-gemvs-in-speculative-sessions) of a speculative session
on M1 to M4 declare `CooperativeMatrixKHR`).

## Architecture

Qwen4-35B-A3B uses the `qwen4exp` hybrid architecture at a 35B-total / 3B-active
scale:

- **40 trunk layers** (30 Gated DeltaNet + 10 Qwen Sparse Attention at 3:1) plus
  **1 embedded MTP draft layer** (`blk.40.*`, full attention).
- **Hidden size** `H = 2048`, **4 hyper-connection streams** (`hc_width = 8192`,
  `hc_lowrank = 256`).
- **MoE**: 256 routed experts, 8 active per token, `moe_intermediate_size = 512`,
  plus 1 gated shared expert (`shared_expert_intermediate_size = 512`).
  Expert-pruned (REAP) GGUFs with 8 to 256 experts per layer load as well; the
  8 active ones stay.
- **Attention**: 16 query heads, 2 KV heads (`head_dim = 256`, 64 rotary dims),
  4-head sparse indexer (`head_dim = 128`, `top_k = 2048`, compress ratio 4).
- **GDN**: 16 key heads (`head_dim = 128`), 32 value heads (`head_dim = 128`),
  4-tap causal conv.
- **Per-layer n-gram embedding (PLE / engram)**: layer 1, 16 heads × 128 dims
  (`160 003 584` rows in Unsloth's split file 2), paged on demand from disk /
  page cache rather than mapped into GPU memory.
- **Tokenizer and chat template**: `pre = "qwen4"` (BPE with `ignore_merges` and
  248 320 tokens) and reasoning effort levels `('xhigh', 'high', 'low', 'off')`.
  Requests passing OpenAI `reasoning_effort: "medium"` are mapped to `"high"` on
  this template, and `tool_call_id` is forwarded on `tool` messages.

### Agnes 3.1 Flash

The same executor accepts the 48-layer, 2048-wide Agnes 3.1 Flash
`qwen4exp` GGUF. The IQ4_XS file includes a paged Q4_0 n-gram table
and the MTP head at block 48. No separate table is needed. The API
currently reports the shared model ID `qwen4-35b-a3b`. The original
`agnes_moe` safetensors directory requires conversion.

## Recommended quants by RAM tier

Unsloth publishes each quant as a 2-file split: file 1 holds the 40 trunk layers
and embedded MTP draft layer, and file 2 holds the paged n-gram table
(`per_layer_token_embd.weight`). Point `--model` at `*-00001-of-00002.gguf`;
lily automatically discovers the sibling `*-00002-of-00002.gguf` in the same
directory.

| Tier   | Unsloth quant | File 1 (trunk + MTP) | File 2 (paged engram) | Total on disk | Notes |
|--------|---------------|---------------------:|----------------------:|--------------:|-------|
| 16 GB  | `UD-IQ1_M`    |             10.81 GB |    11.52 GB (`IQ4_NL`) |      22.33 GB | Auto-fits out of the box on 16 GB (~11.2 GB allocated; 40K plain / 8K MTP with 7 snapshots, longer with 1 snapshot). |
| 32 GB  | `UD-IQ4_NL`   |             21.57 GB |    11.52 GB (`IQ4_NL`) |      33.09 GB | Auto-fits out of the box on 32 GB (~22.4 GB allocated, 32K context with MTP / 57K without). Shares file 2 with `UD-IQ1_M`. |
| 64 GB  | `UD-Q6_K_XL`  |             30.45 GB |    21.76 GB (`Q8_0`)   |      52.21 GB | `Q6_K`/`Q8_0` experts, `Q8_0` dense projections, `Q8_0` engram. |
| 128 GB | `UD-Q8_K_XL`  |             40.53 GB |    21.76 GB (`Q8_0`)   |      62.29 GB | `Q8_0`/`BF16` experts and projections. Optional 40.96 GB lossless `BF16` engram via `--ngram-checkpoint`. |

`UD-IQ1_M` and `UD-IQ4_NL` share the exact same `IQ4_NL` file 2 (identical
SHA-256), and `UD-Q6_K_XL` and `UD-Q8_K_XL` share the exact same `Q8_0` file 2.

Attention, GDN, hyper-connection, shared-expert and LM-head projections load as
`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_NL`, `IQ4_XS`, `F16`, `F32` or `BF16`; the
token embedding takes the same types except `IQ4_XS`, `F16` and `F32`.

### Swapping the engram table

Unsloth also publishes standalone engram files under `engram/` in four formats
(`IQ4_NL` 11.52 GB, `Q5_1` 15.36 GB, `Q8_0` 21.76 GB, `BF16` 40.96 GB). lily's
paged engram loader (`PagedTable::open_gguf`) supports all four directly. Pass
any of them with `--ngram-checkpoint` (or `LILY_NGRAM_TABLE`) to override the
auto-discovered file 2 — for example, pairing `UD-Q8_K_XL` with the lossless
`BF16` engram on a 128 GB machine:

```sh
./target/release/lily \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  --ngram-checkpoint ~/models/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-BF16.gguf_file \
  --max-seq 131072
```

## Running it

On 16 GB and 32 GB machines, lily automatically derives a safe GPU memory limit
from the machine's RAM, live `MemAvailable`, Vulkan working set, and any
explicit `aurora` DRM limit when `--memory-limit-gb` is omitted, enabling paged
token embeddings and fitting the context and prefill chunk to what remains.
On Linux machines without GPU matrix units that expose a healthy ABI v3 ANE
node (`/dev/accel/accel*`, H16/H17) with `dma-buf` + `SYNC_FD` interop, **ANE
prefill offload** (`src/qwen4exp/ane_prefill.rs`) engages automatically in
`int8` precision (`chunk_m = 512`, `min_rows = 32`; on matrix-unit GPUs it stays
opt-in and defaults `min_rows = 256` to avoid padding overhead on short prompts):
GDN `[qkv; z]` + `out_proj`,
attention `[q; k; v]` + `o_proj` (overlapping GPU `in_proj_a`/`in_proj_b` and
`indexer.qk_proj`), and fused SwiGLU shared-expert FFNs (overlapping GPU routed
MoE on both non-matrix-unit and cooperative-matrix GPUs). When all trunk experts fit resident, ANE caps total physical ANE resident
memory (both Vulkan-imported `dma-buf` surfaces and non-Vulkan kernel HWX/snapshot
allocations) to spare headroom above resident experts (up to `4 GiB`); when SSD
expert streaming is active, ANE caps total resident memory to
`min(spare / 4, 1.5 GiB)` to preserve decode expert cache hit rate. Override with
`LILY_ANE_PREFILL=0|all:int8|all:int4|all:fp16`, `LILY_ANE_PREFILL_MIXER=0|1`,
`LILY_ANE_PREFILL_SHARED=0|1`, `LILY_ANE_PREFILL_M=<rows>`,
`LILY_ANE_PREFILL_SHARED_M=<rows>`,
`LILY_ANE_PREFILL_MIN_ROWS=<rows>`, `LILY_ANE_PREFILL_LAYERS=<n>`, or
`LILY_ANE_NO_DMABUF=1` (disables auto-selection on its own; pair with an
explicit `LILY_ANE_PREFILL=all:int8` to force the CPU `mmap` fallback).
When the full checkpoint's trunk experts do not fit inside that budget (for
example `UD-IQ1_M` on a 16 GB laptop running a desktop session or at stock
`gpu_mem_limit_pct=0`, or `UD-IQ4_NL` on 16 GB), **multi-bucket GGUF SSD expert
streaming** engages automatically: non-expert weights and the MTP draft head
(`blk.40.*`) stay mapped and excluded from expert eviction, trunk experts are grouped by quant
type into contiguous GPU slabs (3 buckets for `UD-IQ1_M`), and cold experts are
read on demand via parallel positioned I/O (`pread`). If the kernel enforces a
tighter runtime allocation cap than reported, the loader binary-searches the
largest slab that fits before reading anything from disk. Pass
`--memory-limit-gb` or `LILY_EXPERT_SLOTS` to override it.

```sh
# 16 GB tier (UD-IQ1_M, auto-fits ~11.2 GB GPU allocation out of the box)
./target/release/lily \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf \
  --mtp-drafts 2 --checkpoints-per-session 1 --decode-checkpoint-tokens 0 --pin-weights off

# 32 GB tier (UD-IQ4_NL, auto-fits ~22.4 GB GPU allocation out of the box)
./target/release/lily \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --mtp-drafts 2 --pin-weights off

# 64 GB tier (UD-Q6_K_XL)
./target/release/lily \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --mtp-drafts 2

# 128 GB tier (UD-Q8_K_XL)
./target/release/lily \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  --max-seq 131072 --mtp-drafts 2
```

The server advertises model id `qwen4-35b-a3b` on `/v1/models`. On Linux, if
`--memory-limit-gb` exceeds the GPU heap reported by Vulkan (for example on a
64 GB machine at the kernel's default 50% `gpu_mem_limit_pct`, ~32.4 GB), lily
automatically lowers the fit to stay within the GPU working set (512-row prefill
chunks and ~24–28K context with MTP on `UD-Q6_K_XL`); raising
`gpu_mem_limit_pct` and `heap_memory_percent=0.84` unlocks the full 44.7 GiB
budget. On 16 GB M1/M4 kernels where G17 idle VM reclaim is not active yet, the
default 50% per-client unreclaimable cap is 7,732 MiB — raise it live before
loading `UD-IQ1_M` (10.81 GB) with
`echo 84 | sudo tee /sys/class/drm/card*/device/gpu_mem_limit_pct` (or
persistently via `options aurora mem_limit_pct=84 client_mem_limit_pct=84` in
`/etc/modprobe.d/`); if an allocation hits that cap, lily prints the exact
sysfs path in the error message. On G17 (M5) kernels with idle VM reclaim
(Borealis then exposes `VK_EXT_pageable_device_local_memory`, and
`held_limit` in `gpu_memory` is nonzero) the same 50% cap bounds only memory
reclaim cannot release, such as the GGUF pages lily imports from the page
cache, not GPU memory. When Borealis also reports a heap budget above the cap
(`heap_memory_percent=0.84`), the automatic limit leaves it out, lily imports
up to the cap less 384 MiB and reads the rest of the file into GPU memory:
22.3 GiB instead of 14.5 GiB on a 32 GB M5, all experts resident with
`UD-IQ4_XS`. The stock driver admits half of RAM, so there the cap still
applies, as it does on GPUs without idle reclaim. Borealis's budget follows
free memory: at 0.84 it is above the cap only while more than about 70% of
RAM is available on a 32 GB Mac (about 75% on 16 GB), and on a busier desktop
the limit stays at the cap.

### Vision (`mmproj`)

Unsloth publishes the Qwen4-35B-A3B vision tower (`qwen3vl_merger`, 27 blocks,
0.90 GB in BF16) as `mmproj-BF16.gguf`, `mmproj-F16.gguf`, and `mmproj-F32.gguf`
at the root of `unsloth/Qwen4-35B-A3B-GGUF`. Place any of them either in the
same folder as the model GGUF or in its parent directory (matching Unsloth's repo
layout) and lily loads it automatically (preferring `BF16 > F16 > F32`), or pass
`--mmproj <PATH>` explicitly. Pass `--vision off` to skip loading the vision
tower and reclaim 0.90 GB of GPU memory on tight tiers.

### Adaptive-Looped-Qwen4 sidecar

lily supports the [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B)
looped-core sidecar (`loop_sidecar.safetensors` + `loop_sidecar.json`, ~24.9 MiB)
on top of any standard Qwen4-35B-A3B GGUF without re-quantizing or modifying
the base weights (`src/qwen4exp/loop_sidecar.rs`, `src/kernels/loop_sidecar.rs`,
`src/kernels/vulkan/loop_sidecar.comp`):

- **Execution model**: shares the frozen base weights across `T` passes over
  the core block (`L12..L28`), injecting `WorkspaceEntry` at core entry (`L12`)
  and `CrossPassMixer` before `L15, L19, L23, L27` on passes `p >= 1`. KV and
  GDN states follow `commit_p1`: pass 0 writes the permanent cache and state,
  extra passes run against the pre-core GDN state, and the pass-0 caches/state
  are restored before the coda (`L28..L39`).
- **Adaptive early-exit**: at `T = 3` (the default), the 4-stream
  hyper-connection unit-residual syndrome at `L27` selects per token whether to
  exit after pass 1 (`syn1 <= tau_p1`), pass 2 (`syn2 <= tau_p2`), or run pass
  3. Decode exits early without running skipped passes; prefill selects per-row
  outputs across the chunk.
- **Flags and env vars**: pass `--loop-sidecar <FILE_OR_DIR>` (or
  `LILY_LOOP_SIDECAR`), with optional `--loop-passes <1..=4>`
  (`LILY_LOOP_PASSES`), `--loop-adaptive <true|false>` (`LILY_LOOP_ADAPTIVE`),
  `--loop-tau-p1 <F32>` (`LILY_LOOP_TAU_P1`), and `--loop-tau-p2 <F32>`
  (`LILY_LOOP_TAU_P2`). `lily-bench` also accepts `--loop-sidecar`,
  `--loop-passes`, and `--loop-adaptive`.
- **Defaults and isolation**: enabling a sidecar defaults `--mtp-drafts` to `0`
  (plain decode, no speculative drafting), disables continuous batching
  (single-request decode), and folds the sidecar header hash and loop parameters
  into the checkpoint identity so disk-tier prefix caches stay isolated from
  plain Qwen4 sessions. On Linux with ANE prefill enabled, `run_prefill_ane`
  executes the full `commit_p1` looped core (including `WorkspaceEntry`,
  `CrossPassMixer`, and adaptive early-exit row selection) and prioritizes the
  looped core layers (`L12..L27`) first when loading under a partial
  `LILY_ANE_PREFILL_LAYERS` or memory cap so every loaded ANE layer is reused
  across all `T` core passes.

```sh
./target/release/lily \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --loop-sidecar ~/models/Adaptive-Looped-Qwen4-35B-A3B/loop_sidecar.safetensors
```

### Vulkan tuning switches

Set these before starting `lily`, `lily-bench` or `lily-probe`. They read the
settings once and log non-default overrides at startup. Values accept
`1/true/on/yes` and `0/false/off/no`, ignoring case and surrounding whitespace.
Unset or unrecognized values keep the defaults.

| Variable | Default | Effect |
|---|---|---|
| `LILY_QSA_BLK_OVERLAP` | On | Overlap block-key generation with dense decode attention. Sparse scoring still waits for the keys. |
| `LILY_AFFINE_I8_G64` | On | Allow groups of 64 activations in eligible affine INT8 projections. Disable to force groups of 32. |
| `LILY_FUSED_PRODUCER_I8_PREP` | On | Quantize activations inside gated RMSNorm or attention gating before eligible affine Q4/Q8 output projections. |
| `LILY_FUSED_PRODUCER_I8_G64` | Off | Use groups of 64 for those fused producers. Lily ignores this setting and omits it from the log if either of the preceding two switches is off. |
| `LILY_FUSED_MIXER_HC_WIDE` | On | Extend mixer hyper-connection fusion from 8 to 16 rows. |
| `LILY_QG_CM8` | On | Use the `Cm8F32` GEMVs for 4 to 8 rows in the target trunk of a speculative session on M1 to M4 ([below](#cm8f32-gemvs-in-speculative-sessions)). Only `0` turns it off, and it is not logged. |
| `LILY_QG_SGEMM_SMALL_M16` | On | On GPUs with 8x8 cooperative matrices (M1 to M4), give dense GEMMs of at most 16 rows the 16x32 tile whatever the output width, instead of a 64x128 tile that is at least three quarters padding. `0` restores the choice by workgroup count. Not logged. |

Fused producers default to groups of 32 to preserve greedy output. In the
[original M5 Ultra comparison](https://github.com/aurora-silicon/aurora-lily/pull/325)
(Qwen4-35B-A3B-oQ8e-mtp, 4K/16K with and without DFlash2, three interleaved
ABBA repeats), groups of 32 matched all four greedy runs. Groups of 64
improved prefill by 1.1–1.8% but changed three of four greedy runs and reduced
DFlash2 decode throughput by 15.1% and 2.5%.

## Loader notes

Beyond the `qwen4exp` GGUF transformations described in
[qwen38-q2.md](qwen38-q2.md), Unsloth's Qwen4-35B-A3B GGUFs use several newer
llama.cpp `qwen4exp` conventions handled by `src/qwen4exp/gguf.rs`:

- **Merged projections**: `hc_*_down_inject.weight` (zero-copy row views into
  `down` and `inject`), `attn_qkv_gate.weight` (regrouped into `[qkv, z]`), and
  `ssm_beta_alpha.weight` (stored as `[beta ; alpha]` in llama.cpp and split /
  regrouped into lily's `[alpha ; beta]`).
- **K-quant `ssm_out` column regrouping**: when `ssm_out.weight` uses a 256-value
  super-block format (`Q4_K`/`Q5_K`/`Q6_K`, as in `UD-IQ1_M`) across 128-wide
  GDN value heads, each super-block spans two value heads. The loader
  dequantizes each row, regroups its value heads, and repacks into `Q8_0`
  (32-value blocks) in parallel on load.
- **Paged quantized embeddings**: under `--memory-limit-gb`, `token_embd.weight`
  (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, or `BF16`) stays off the GPU and is
  dequantized on demand for host-known prompt/decode tokens, while the draft
  head keeps only its narrow vocabulary rows resident.
- **`IQ3_S` routed experts**: `ffn_{gate,up,down}_exps.weight` also load as
  `IQ3_S`, for routed experts only. Matrix-unit GPUs run them on the ungrouped
  expert kernels, since the grouped prefill GEMMs have no `IQ3_S` form.
- **Metadata**: `qwen4exp.vocab_size` and `qwen4exp.ple.row_count` are optional
  and inferred from `tokenizer.ggml.tokens.len()` and `ple.head_offsets` +
  `ple.head_vocab_sizes` when absent; `ffn_gate_inp_shexp.weight` is accepted as
  either `[H]` or `[H, 1]`.

## Performance (M1 Air, 16 GB)

Measured 2026-12-05 on a 16 GB M1 MacBook Air (J313, Apple G13G 8-core fanless
GPU, AC power, Linux `7.3.0-daily7+`, Mesa Borealis) with `UD-IQ1_M` at stock
50% Vulkan heap (zero flags, zero sysfs tweaks; automatic GGUF SSD expert
streaming across 3 quant buckets, `5,223 / 10,240` experts resident plain /
`4,469 / 10,240` with MTP, up from `4,059` / `3,305` on `a0f418a` via the
512 MiB Vulkan working-set headroom rule):

| Workload (`40L`, `UD-IQ1_M`, stock zero flags) | Baseline (`a0f418a`) | Optimized | Speedup |
|---|---:|---:|---|
| `lily-bench` 512p / 64d, `--drafts 0` | 78.9 tok/s prefill / 13.2 tok/s decode | **94.0 tok/s** / **14.1 tok/s** | **+19.1%** prefill, **+6.8%** decode (bit-exact digest `28ec96408ee1cc44`; misses `17.5% → 9.9%`) |
| `lily-bench` 512p / 64d, `--drafts 2` | 78.2 tok/s prefill / 15.8 tok/s decode | **91.4 tok/s** / **17.4 tok/s** | **+16.9%** prefill, **+10.5%** decode (bit-exact digest `28ec96408ee1cc44`; 88.4% draft acc) |
| `lily-bench` 128p / 64d, `--drafts 0` | 58.9 tok/s prefill / 14.0 tok/s decode | **66.5 tok/s** prefill | **+12.9%** prefill |
| `lily-bench` 128p / 64d, `--drafts 2` | 58.2 tok/s prefill / 11.3 tok/s decode | **64.8 tok/s** (warm) / **14.9 tok/s** | **+11.3%** prefill, **+31.9%** decode |

On a 16-layer resident interleaved A/B (3 rounds, `LILY_QWEN_LAYERS=16`,
`--drafts 0`), prefill rises from `153.5` to **`170.4 tok/s`** at 128p
(**+11.0%**) and from `197.5` to **`227.9 tok/s`** at 512p (**+15.4%**), and
decode rises from `38.6–39.1` to **`39.1–39.5 tok/s`** (**+1.2%**). On
`--kernel-profile` (16L, 512p/16d), prefill GPU kernel time drops from
`2,593.3` to `2,250.4 ms` (**-13.2%**: `qg_sgemm_moe_gate_up_iq2_xxs`
`447.2 → 256.1 ms` **1.75×**, `qg_sgemm_moe_down_iq2_xxs` `248.5 → 154.8 ms`
**1.61×**, `qg_sgemm_q5_k` `-9.5%`, `qg_sgemm_q4_k` `-4.7%`, `qg_sgemm_q8_0`
`-3.4%`), and decode GPU kernel time drops from `57.34` to `54.06 ms`
(**-5.7%**: `qg_hc_read_down_q8_0` `7.77 → 6.10 ms` **-21.4%**,
`qg_hc_read_up_mix_q4_k` `3.72 → 3.17 ms` **-14.8%**). `lily-probe --follow` on
the full 40-layer model matches **17/17** greedy tokens against `a0f418a`
(`mean KL = 1.91e-3`).

Previously measured 2026-12-04 on `a78adf2` (resident `10.7 GB` with raised
`gpu_mem_limit_pct=84`, `4.4 s` load, 0 swapins): `31.7–34.7 tok/s` prefill
(2.7× slower than current stock 512p), `13.4–13.6 tok/s` plain decode,
`19.0 tok/s` synthetic `--drafts 2`, and `15.4–17.1 tok/s` live HTTP server
decode (`--mtp-drafts 2`, 60–73% draft acceptance).

## Performance (M4 Air, 16 GB)

Measured 2026-12-04 on a 16 GB M4 MacBook Air (J713, Apple G16G B0 8-core
fanless GPU, 120 GB/s unified memory, AC power, Linux `7.3.0-daily6+`, Mesa
Borealis) with `UD-IQ1_M` alongside an active desktop session (Hyprland +
desktop apps holding `2.48 GB` of GPU memory, `~10.0 GiB` `MemAvailable`):

### Full 40-layer + MTP (`--mtp-drafts 2`, zero `--memory-limit-gb` flags)

GGUF SSD expert streaming (`src/experts/expert_store.rs`, `expert_cache.rs`,
3 quant-type buckets across 40 trunk layers, resident MTP `blk.40.*`) fits full
40-layer `UD-IQ1_M` with 32 760-token fitted context out of the box:

| Workload (`40L`, `UD-IQ1_M`) | GPU cap / resident experts | Prefill | Decode | Notes |
|---|---|---:|---:|---|
| Live `lily` HTTP server, `--mtp-drafts 2` | stock `gpu_mem_limit_pct=0` (auto `7.5 GiB`, 5 089 / 10 240) | — | **22.9–28.7 tok/s** | 75–79% draft acc across factual, Rust coding, and math (`think low`); 8.5 s load, zero sysfs tweaks |
| Live `lily` HTTP server, `--mtp-drafts 2` | `gpu_mem_limit_pct=84` (auto `8.7 GiB`, 6 655 / 10 240) | — | **27.9–29.9 tok/s** | 75–79% draft acc, 2.8% decode miss rate; 6.3 s load |
| `lily-bench` 128p / 128d real text, `--drafts 0` | `gpu_mem_limit_pct=84` (auto `8.8 GiB`, 7 478 / 10 240) | 65.6 tok/s (cold) | **24.6 tok/s** | 3.7% decode miss rate |
| `lily-bench` 128p / 128d real text, `--drafts 2` | `gpu_mem_limit_pct=84` (auto `9.0 GiB`, 6 952 / 10 240) | **163.9 tok/s** (warm) | **27.1 tok/s** | 56.9% draft acc, 0.9% decode miss rate; bit-exact 128-token digest parity with `--drafts 3` |
| `lily-bench` 512p / 128d, `--drafts 0` / `--drafts 2` | `gpu_mem_limit_pct=84` (auto `8.7–8.8 GiB`) | 137.3 / **197.8 tok/s** | 25.2 / **35.3 tok/s** | 85.4% draft acc (`+40%` over plain), 0.9% decode miss rate; bit-exact 128-token digest parity across `--drafts 0/2/3` |

`lily-qwen38 selfcheck` on the full 40-layer model at stock `gpu_mem_limit_pct=0`
passed with zero flags (argmax `271 == 271`, KL `6.09e-3`, finite, 0 stale reads,
0 timed-out waits).

### `Cm8F32` GEMVs in speculative sessions

With drafts on (`--mtp-drafts` / `--drafts` above 0), the target trunk's `Q5_K`
and `Q6_K` GEMVs on M1 to M4 take `qg_cm8_gemv_*` (`qwen_gguf_cm8_gemv.comp`) for
4 to 8 rows: 8x8x8 F32 cooperative matrices. They do the same work at every row
count, while the standard kernels (`qg_g16_gemv_*`) do more with each row, so 1
to 3 rows stay on those. A verify pass has one row more than drafts: a single
stream at `--mtp-drafts 2` stays on the standard kernels, while deeper drafts,
copied drafts and batched verify can take `Cm8F32`. The split at 4 rows has not
been timed against the standard kernels yet, nor has the mode end to end.

The mode is chosen once, when the model loads. It needs `shaderInt8`, the F32
8x8x8 subgroup shape, and a startup probe that finds the matrix elements in the
lanes the shader expects; otherwise the session stays on the standard kernels.
So do sessions with `--drafts 0`, the MTP layer, the draft head, and GPUs with
matrix units (M5), which skip the probe. `--kernel-profile` shows which kernels
ran.

**Parity:** both paths compute in F32 but round at different places, so logits
differ in the last bits and a near tie can pick another token. A row's bits
depend on whether its pass had fewer than 4 rows, so greedy output and digests
are no longer guaranteed to match `--drafts 0` or another `--mtp-drafts`. The M1
and M4 digest matches in this document were measured before this mode.
`LILY_QG_CM8=0` turns it off together with its probe, and gives the other arm of
an A/B on one binary.

### ANE prefill A/B (M4 Air, `H16` `/dev/accel/accel0`, `int8`, `dma-buf` + `SYNC_FD`)

Measured 2026-12-04 on the same 16 GB M4 Air (J713, stock `gpu_mem_limit_pct=0`,
`UD-IQ1_M`, default auto-ANE with zero env overrides vs `LILY_ANE_PREFILL=0`):

| Workload (`512p`, `--drafts 0`) | GPU-only (`LILY_ANE_PREFILL=0`) | Auto-ANE (`int8`, `chunk_m=512`) | Prefill speedup | Parity |
|---|---:|---:|---:|---|
| 16-layer resident (`LILY_QWEN_LAYERS=16`, 3-round interleaved) | 509.3–510.3 tok/s (mean 509.8; decode 70.7) | **718.5–723.1 tok/s** (mean **720.2**; decode 70.0; 16/16 layers, 372 MiB surfaces, 1.76 s load) | **+41.3%** | — |
| 40-layer full SSD-streaming (`LILY_EXPERT_NOCACHE=1`, 2-round interleaved) | 146.7–147.1 tok/s (mean 146.9; decode 17.5; 5 727 experts) | **160.7–160.8 tok/s** (mean **160.8**; decode 16.5; 22/40 mixer + 21/40 shared, 509 MiB surfaces, 2.47 s load) | **+9.5%** | Bit-exact 16-token digest; 0 stale reads / timeouts |
| 40-layer `lily-probe --follow` (80-token prompt + 16 decode steps) | Reference | Default Auto-ANE (22/40 mixer + 21/40 shared) | — | **17/17 exact match**, step-0 max `|Δlogit|` `0.748`, top-10 KL `7.85e-3` |

### Resident kernel A/B (`36L`, `--drafts 0`)

Interleaved A/B (`LILY_QWEN_LAYERS=36`, `--memory-limit-gb 10.5`,
`LILY_PREFILL_CHUNK=256`, `--drafts 0`, 100% resident weights):

| Workload (`36L` resident, `--drafts 0`) | Baseline (`a78adf2`) | Optimized (warm / cool) | Speedup |
|---|---:|---:|---:|
| `lily-bench` 128p prefill | 61.1–61.2 tok/s | **167.8–181.2** (cool **207.2**) tok/s | **2.75–3.39×** |
| `lily-bench` 512p prefill | 64.7–65.0 tok/s | **212.5–214.2** (cool **239.4**) tok/s | **3.28–3.68×** |
| `lily-bench` decode (32d) | 27.8–28.1 tok/s | **36.1–36.9** (cool **37.3**) tok/s | **1.30–1.32×** |

On a 32-layer `--kernel-profile` pass (128p / 4d, `--drafts 0`), GPU kernel
time drops from `1,849.9 ms` to `536.1 ms` (**3.45×**) in prefill (routed MoE
`1,241.9 → 244.7 ms`, **5.08×**; dense projections `572.3 → 254.7 ms`,
**2.25×**) and from `32.28 ms` to `23.71 ms` (**1.36×**, `965 → 640`
dispatches/pass with all 65 hyper-connection reads fused) in decode. For speculative verify passes (`m = 2..4`), exact-F32 grouped MoE verify kernels
(`moe_verify_grouped`) cut 32-layer routed MoE GPU time by 7.2% at `m=3` and
14.0% at `m=4` on synthetic tokens (and further on real text with shared
experts) while staying bit-exact with `m=1` gathers. On 2026-12-05, the
single-pass 32×128 grouped-MoE, direct-FP16 dense dequant, and 2-row/parallel
HC read improvements further lifted M4 Air GPU-only throughput in interleaved
A/B against `a0f418a`: 16L resident prefill `508.9 → 531.2 tok/s` (**+4.4%**,
`qg_sgemm_moe_gate_up_iq2_xxs` `-16.1%`, `qg_sgemm_q5_k` `-7.3%`,
`qg_sgemm_q4_k` `-4.5%`), 16L decode GPU sum `13.58 → 13.48 ms`
(`qg_hc_read_up_mix_q4_k` `-15.4%`), and 40L stock 512p `199.6 → 214.5 tok/s`
prefill (**+7.5%**) / `25.0 → 25.3` plain (`29.4 → 31.2` `--drafts 2`,
**+6.2%**) decode with bit-exact digest `8cc496bad5e6bca6`. Full 40-layer
headless M4 Air numbers are pending.

## Performance (M5 Air, 32 GB, Adaptive-Looped Qwen4)

Measured 2026-12-16 on a 32 GB M5 MacBook Air (J813, Apple G17G 10-core fanless
GPU with 16×16 BF16 cooperative-matrix units, 153 GB/s unified memory, H17 ANE
`/dev/accel/accel0` ABI v3, Mesa Borealis) running `UD-IQ4_XS` with
`loop_sidecar.safetensors` (`T = 3`, `adaptive = true`, core `L12..L27`,
`--memory-limit-gb 24.4`, 100% resident experts, 2-round interleaved `4096p/16d`
A/B, bit-exact 16-token digest `ffc5f284171a2caa`):

| Config (`4096p`, looped `T=3`) | ANE RAM (`surfaces + non_vk`) | `4096p` Prefill (2-round mean) | vs GPU `c1024` | vs GPU `c2048` | `lily-probe --follow` (17 steps vs GPU BF16) |
|---|---:|---:|---:|---:|---|
| GPU-only `LILY_PREFILL_CHUNK=1024` | 0 | 450.7 tok/s (`9.09 s`) | baseline | — | Reference |
| GPU-only `LILY_PREFILL_CHUNK=2048` | 0 | **544.3 tok/s** (`7.53 s`) | **+20.8%** | baseline | Bit-exact (`r128` 128-row MoE tiles) |
| ANE 16L core (`L12..27`), `all:fp16`, `M=704`, `c2048` | 2.66 GiB (`552 + 2168 MiB`) | **566.7 tok/s** (`7.23 s`) | **+25.7%** | **+4.1%** | **17/17 exact**, step-0 `max\|ΔL\|` `0.421`, mean KL `4.16e-3` |
| ANE 16L core (`L12..27`), `all:int8`, `M=704`, `c2048` (warm A/B) | 1.61 GiB | **555.7 tok/s** vs `524.7` (`c2048`) / `432.0` (`c1024`) | **+28.6%** | **+5.9%** | **17/17 exact**, step-0 `max\|ΔL\|` `1.556`, mean KL `3.15e-2` |

At `1024p` (`LILY_PREFILL_CHUNK=1024`), 16L core `all:int8` (`M=640`) lifts
prefill from `470.8` to **`522.6 tok/s`** (**+11.0%**; 40L reaches `552.0 tok/s`,
**+17.2%**). On `ctx.matrix_units()` GPUs, `prefill_moe_ane_shared` dispatches
cooperative-matrix `moe_grouped_routed_with_steps` (overlapping ANE `shared_ffn`
sub-chunks across grouping, `gate_up`, and `down`), and `min_rows` defaults to
`256` so short prompts stay on GPU. ANE remains opt-in on `ctx.matrix_units()`
GPUs so wider M5 Pro/Max GPUs keep their GPU-only default.

## Performance (M5 Max, 128 GB)

Measured 2026-12-05 on a 16-inch M5 Max MacBook Pro (J716c, 40-core Apple G17X
GPU with 16×16 BF16 cooperative-matrix units, ~614 GB/s unified memory, AC
power, Linux `7.3.0-daily7+`, Mesa Borealis) with `UD-Q8_K_XL` (`40.53 GB`
file 1 + `21.76 GB` paged `Q8_0` engram, 100% resident trunk + MTP, 3-round
interleaved A/B medians against `4712257`):

| Workload (`40L`, `UD-Q8_K_XL`) | Baseline (`4712257`) | Optimized | Speedup |
|---|---:|---:|---:|
| `lily-bench` 512p prefill (`--drafts 0`) | 3,832.9 tok/s (`133.6 ms`) | **3,988.7 tok/s** (`128.4 ms`) | **+4.1%** |
| `lily-bench` 4096p prefill (`--drafts 0`) | 4,847.0 tok/s (`845.1 ms`) | **5,756.2 tok/s** (`711.6 ms`) | **+18.8%** |
| `lily-bench` 8192p prefill (`--drafts 0`) | 4,501.0 tok/s (`1,820.0 ms`) | **5,559.0 tok/s** (`1,473.7 ms`) | **+23.5%** |
| `lily-bench` 4096p real-text prefill (`--drafts 0`) | 4,727.9 tok/s (`866.3 ms`) | **5,624.6 tok/s** (`728.2 ms`) | **+19.0%** |
| `lily-bench` 8192p real-text prefill (`--drafts 0`) | 4,386.5 tok/s (`1,867.5 ms`) | **5,445.3 tok/s** (`1,504.4 ms`) | **+24.1%** |
| `lily-bench` decode, 512p / 64d (`--drafts 0`) | 86.7 tok/s | **87.2 tok/s** | **+0.6%** |
| `lily-bench` decode, 4096p / 64d (`--drafts 0`) | 84.4 tok/s | **85.5 tok/s** | **+1.3%** |
| `lily-bench` decode, 8192p / 64d (`--drafts 0`) | 84.2 tok/s | **85.4 tok/s** | **+1.4%** |
| `lily-bench` 4096p / 64d (`--drafts 2`, 89.1% acc) | 149.7 tok/s | **150.0 tok/s** | **+0.2%** |
| `lily-bench` 4096p / 64d (`--drafts 3`, 85.2% acc) | 152.9 tok/s | **162.6 tok/s** | **+6.3%** |
| `lily-bench` 8192p / 64d (`--drafts 2`, 95.5% acc) | 154.4 tok/s | **156.6 tok/s** | **+1.4%** |
| `lily-bench` 8192p / 64d (`--drafts 3`, 92.2% acc) | 170.0 tok/s | **171.6 tok/s** | **+0.9%** |

On `--kernel-profile` at 8192p (two 4096-token chunks), the 8-subgroup
union-block sparse Flash Attention kernel (`qsa_attn_union_nax` with one-time
per-layer BF16 KV staging) cuts QSA attention GPU time **2.56×**
(`206.0 → 80.44 ms/chunk`, `-251 ms` at 8192p), fused `Q8_0` prefill HC
transitions (`qg_hc_inject_rmsnorm_inj_q8_0`) cut inject+norm+inject GPU time
**1.86×** (`53.99 → 29.04 ms/chunk`, eliminating 80 `dequant_q8_0` and 80 GEMM
dispatches per chunk), subgroup `gated_rmsnorm_bf16_sg` runs **2.58×** faster
(`13.60 → 5.28 ms/chunk`), spill-free `ple_conv1d_prefill_tiled_bf16` runs
**12.2×** faster (`7.59 → 0.62 ms/chunk`), and vectorized `GM_FAST_Q8_0` +
shared-`MatB` grouped-MoE trims another `10.9 ms/chunk` (`gate_up`
`124.1 → 118.5 ms`, `down` `72.6 → 67.3 ms`). In decode and speculative verify,
1-row `qg_hc_read_down_q8_0_r1` trims HC down-read time from `1.03 → 0.91 ms`
(`m=1`) and `1.86 → 1.45 ms` (`m=4`, `-22%`).

Every workload produced 100% deterministic 64-token greedy digests across all
3 rounds (with bit-identical baseline parity on 4096p `--drafts 0/2/3` digest
`dd72b1b755347f23` and 8192p `--drafts 2/3` digest `8daa7959039b70fa`).
`lily-probe --follow` against `4712257` matches **17/17** greedy tokens on the
short coding prompt (`mean top-10 KL = 8.75e-3`) and **14/17** on a 3072-token
sparse-attention prompt (`max |Δlogit| = 0.736`, `mean top-10 KL = 1.28e-2`).
(Cumulative gain over pre-optimization `b784b79` from 2026-12-04: 512p prefill
`2,347.6 → 3,988.7 tok/s` **+69.9%**, 4096p prefill `4,216.4 → 5,756.2 tok/s`
**+36.5%**, 512p plain decode `75.2 → 87.2 tok/s` **+16.0%**.)

### Follow-up A/B: swizzled zero-barrier prefill GEMM & parallel-`m` `Q8_0` MoE

Measured 2026-12-05 on the same M5 Max 128 GB (`AC=1`, Linux `7.3.0-daily8+`
with desktop compositor, Mesa Borealis `26.3.0_devel.202610230917.2e0bdb2326f`,
3-round interleaved A/B medians against `64067e9`):

| Workload (`40L`, `UD-Q8_K_XL`) | Baseline (`64067e9`) | Optimized | Speedup |
|---|---:|---:|---:|
| `lily-bench` 512p prefill (`--drafts 0`) | 3,728.2 tok/s (`137.3 ms`) | **3,800.9 tok/s** (`134.7 ms`) | **+2.0%** |
| `lily-bench` 4096p prefill (`--drafts 0`) | 5,047.1 tok/s (`811.6 ms`) | **5,379.0 tok/s** (`761.5 ms`, peak `5,414.4`) | **+6.6%** |
| `lily-bench` 4096p prefill (`--drafts 3`) | 5,017.8 tok/s (`816.3 ms`) | **5,362.2 tok/s** (`763.9 ms`) | **+6.9%** |
| `lily-bench` 8192p prefill (`--drafts 0`) | 4,892.4 tok/s (`1,674.4 ms`) | **5,216.9 tok/s** (`1,570.3 ms`, peak `5,233.2`) | **+6.6%** (`-104.1 ms`) |
| `lily-bench` 8192p prefill (`--drafts 3`) | 4,846.9 tok/s (`1,690.2 ms`) | **5,092.0 tok/s** (`1,608.8 ms`, peak `5,173.4`) | **+5.1%** |
| `lily-bench` 4096p / 64d (`--drafts 3`, `85.2%` acc) | 162.2 tok/s (`394 ms`) | **167.0 tok/s** (`383 ms`) | **+3.0%** |
| `lily-bench` 8192p / 64d (`--drafts 3`) | 102.2 tok/s (`45.7%` acc) | **176.2 tok/s** (`363 ms`, `92.2%` acc) | **176.2 tok/s** |
| `lily-bench` decode, 512p / 64d (`--drafts 0`) | 87.7 tok/s | **87.4 tok/s** | -0.3% (within noise) |
| `lily-bench` decode, 4096p / 8192p (`--drafts 0`) | 85.7 / 85.4 tok/s | **85.7 / 85.4 tok/s** | 0.0% |

Switching dense BF16 prefill GEMMs to zero-barrier `gemm_bf16_nt_nax` by default
(`LILY_GEMM_SHB=1` opt-in) with an 8-wide N-strip L2 tile swizzle cuts dense
BF16 prefill GEMM GPU time from `338.4 → 287.65 ms/chunk` (`-15.0%`, `-101.4 ms`
at 8192p). Parallelizing `qg_g16_moe_down2_q8_0` across tokens along
`gl_WorkGroupID.y` with a scalar accumulator and native `unpack8` Q8_0 decoding
(guarded on `shaderInt8`) cuts `moe_down2_q8_0` at `m=4` from `2.181 → 1.708 ms`
(`-21.7%`), lifting `4096p d=3` speculative decode `+3.0%` at bit-identical
digest `dd72b1b755347f23` and reaching `176.2 tok/s` at `8192p d=3` (digest
`8daa7959039b70fa`, deterministic across all 3 rounds).

### Deeper MTP drafting (`--drafts 4..7`), wide GEMVs, and decode/verify fusions

Measured 2026-12-06 on the same M5 Max 128 GB (`AC=1`, Linux `7.3.0-daily8+`
with desktop compositor, Mesa Borealis, 3-round interleaved A/B medians against
`06ed2e2`, which already includes `gdn_step_regscan`):

| Workload (`40L`, `UD-Q8_K_XL`) | Baseline (`06ed2e2`) | Optimized | Speedup |
|---|---:|---:|---|
| `lily-bench` 512p prefill (`--drafts 0`) | 3,835.5 tok/s (`133.5 ms`) | **3,857.9 tok/s** (`132.7 ms`, peak `3,886.4`) | **+0.6%** |
| `lily-bench` 4096p prefill (`--drafts 0` / `d=3`) | 5,428.1 / 5,388.0 tok/s | **5,437.1 / 5,414.5 tok/s** (peak `5,448.8`) | **+0.2–0.5%** |
| `lily-bench` 8192p prefill (`--drafts 0` / `d=3`) | 5,241.4 / 5,204.1 tok/s | **5,261.2 / 5,208.3 tok/s** (peak `5,263.3`) | **+0.1–0.4%** |
| `lily-bench` 4096p / 64d (`--drafts 3`, `85.2%` acc) | 169.2 tok/s (`378.2 ms`) | **171.4 tok/s** (`373.4 ms`) | **+1.3%** |
| `lily-bench` 4096p / 64d (`--drafts 5`, `78.5%` acc) | 169.2 tok/s (`d=3` cap) | **179.4 tok/s** (`356.7 ms`) | **+6.0%** |
| `lily-bench` 4096p / 64d (`--drafts 5`, `LILY_DRAFT_GATE=force`, `94.3%` acc) | 169.2 tok/s (`d=3` cap) | **181.2 tok/s** (`353.3 ms`) | **+7.1%** |
| `lily-bench` 8192p / 64d (`--drafts 3`, `92.2%` acc) | 178.5 tok/s (`358.4 ms`) | **180.0 tok/s** (`355.5 ms`) | **+0.8%** |
| `lily-bench` 8192p / 64d (`--drafts 5`, `86.7%` acc) | 178.5 tok/s (`d=3` cap) | **193.6 tok/s** (`330.5 ms`, peak **`193.9`**) | **+8.5%** |
| `lily-bench` 8192p / 64d (`--drafts 6` / `7`) | 178.5 tok/s (`d=3` cap) | **190.0 / 188.1 tok/s** (`80.3%` / `77.1%` acc) | **+6.4% / +5.4%** |
| `lily-bench` plain decode, 512p / 4K / 8K (`--drafts 0`) | 89.0 / 87.0 / 86.7 tok/s | **89.1 / 87.0 / 87.0 tok/s** | **+0.0–0.3%** |

Raising `MAX_DRAFTS` from `3` to `7` (with dynamic `SpecScratch` sizing so
`--mtp-drafts <= 3` allocates zero extra memory and relaxing the GPU-position
single-row indexer block bound for deeper chains), extending fused
`gguf_project_sets`, `qg_g16_gemv_{bf16,q8_0,q6_k}`, `qg_hc_read_down_q8_0_r1`,
`qg_hc_read_up_mix_bf16`, and `qg_g16_moe_down2_q8_0[_i8]` to `m = 5..8`
(cutting `m = 6` verify from `1,050 → 850` dispatches and `27.22 → 22.65 ms`
in `--kernel-profile`), adding `gemm_bf16_nt_nax_m16` (`0.061 → 0.023 ms` in
draft), fusing `sdpa_decode_combine_bf16_gate[_bits]` (`0.140 → 0.096 ms` in
decode, `-10` dispatches/barriers), `ple_decode_fused_bf16` (`-3` dispatches),
`gdn_verify_regscan` (`0.945 ms` at `m=4` → `0.770 ms` at `m=6`, `-60`
dispatches/barriers), and multi-row `q_norm_rope_split_rows` /
`k_norm_rope_scatter_rows` (`-40` dispatches/barriers in verify and prefill),
plus upgrading `qg_hc_up_mix_prefill_bf16` to a 32×64 tile with 128 B
cache-line epilogue, lifts speculative decode to **193.6 tok/s** (`193.9` peak)
at 8K `d=5` and **181.2 tok/s** at 4K `d=5` gated. All 4K (`dd72b1b755347f23`)
and 8K (`8daa7959039b70fa`) speculative digests match `06ed2e2` bit-for-bit
across `d=3..7`, and `lily-probe --follow` matches **17/17** greedy tokens with
`max |Δlogit| = 0.000000` and `mean top-10 KL = 0.000e+00`.

## Verification

Verified live end-to-end across all four Unsloth tiers on Linux Vulkan (RADV,
non-matrix-unit path) on 2026-12-03:

- `UD-IQ1_M` (16 GB tier): `lily-qwen38 selfcheck` passed (argmax `271 == 271`,
  KL `9.04e-4`, finite); HTTP server at `--memory-limit-gb 12` fitted 49 144
  tokens (11.4 GB allocated), `--mtp-drafts 2` matched `--mtp-drafts 0`
  verbatim on greedy generation (96/96 tokens, 81.9% draft acceptance).
- `UD-IQ4_NL` (32 GB tier): `lily-qwen38 selfcheck` passed (argmax `271 == 271`,
  KL `7.19e-4`, finite); HTTP server at `--memory-limit-gb 22` fitted 32 760
  tokens with MTP (57 336 without), `--mtp-drafts 2` matched `--mtp-drafts 0`
  verbatim on greedy generation (96/96 tokens, 71.8% draft acceptance).
- `UD-Q6_K_XL` (64 GB tier): `lily-qwen38 selfcheck` passed (argmax `271 == 271`,
  KL `3.27e-3`, finite); HTTP server at `--memory-limit-gb 34` fitted 237 560
  tokens with MTP (31.9 GB allocated), `/v1/models` returned `qwen4-35b-a3b`,
  `--mtp-drafts 2` ran at 76.0% draft acceptance matching plain greedy output
  up to a single newline rounding tie.
- `UD-Q8_K_XL` (128 GB tier): `lily-qwen38 selfcheck` passed (argmax
  `271 == 271`, KL `1.32e-3`, finite) and matched `UD-Q6_K_XL` on greedy chat.
- Unit and GPU tests cover every quant type (`IQ1_M`, `IQ2_XXS/XS/S`,
  `IQ3_XXS`, `IQ4_NL/XS`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q5_1`,
  `BF16`, `MXFP4`), GGUF paged engram tables, quantized paged embeddings,
  K-quant `ssm_out` column regrouping, Qwen4 tokenizer/chat template effort
  mapping, and zero matrix-unit SPIR-V capabilities across all 169 non-matrix
  Qwen4 shaders.
- Verified on Apple M5 Pro (`G17S B1`, 64 GB, Linux/Borealis, cooperative-matrix
  path): `qwen4_grouped_experts_match_gathers_for_all_tier_types` passes across
  all 9 tier quant pairs in both 64-row and 128-row tiles; `UD-Q6_K_XL` passed
  `lily-qwen38 selfcheck` (argmax `271 == 271`, KL `4.07e-2`, finite) and live
  HTTP serving with `--mtp-drafts 2` (~82–89 tok/s decode, 70.9% draft
  acceptance, matching `--mtp-drafts 0` on greedy generation); `mmproj-BF16.gguf`
  auto-discovers and loads (0.89 GB, 27 blocks) and encodes 256×256 images in
  ~20 ms on GPU.

## DFlash2 parallel block-diffusion drafter

Pass `--dflash2 <DIR>` (or set `LILY_DFLASH2=<DIR>`) to `lily` or `lily-bench`
to run an external `DFlash2DraftModel` checkpoint such as
[`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
(or [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), same layout and config)
on Qwen4-35B-A3B, [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
on Qwen3.8-Flash-Next, or [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
on GLM-5.3-Flash (`src/dflash2.rs`, `src/kernels/dflash2.rs`,
`src/kernels/vulkan/dflash2.comp`). Under a memory limit (e.g. 16–32 GB Macs or
`--memory-limit-gb`) or with `LILY_DFLASH2_HYBRID=0`, `--dflash2` replaces the
checkpoint's built-in `blk.40` MTP head (`1.72 GB`) to save `~1.2 GB`. On
unconstrained loads (e.g. 64–128 GB Macs), `blk.40` stays resident alongside
DFlash2 for reactive hybrid fallback when generation recalls prompt context
evicted past DFlash2's 2,048-token sliding window:

- **Architecture:** 5 causal sliding-window (`W = 2048`, 4096-slot power-of-two
  KV ring, 20.0 MiB/session) GQA + SwiGLU layers wrapped with 2-tap grouped
  dynamic causal convolutions, tapping the trunk's mixed attention inputs
  entering layers `[20, 24, 28, 32, 36]` (`target_layer_ids = [19, 23, 27, 31, 35]`),
  followed by target `lm_head`, exact row-wise top-16, and the rank-256 bilinear
  Markov candidate selector (supporting both greedy and exact Leviathan–Chen
  `T > 0` speculative sampling with a bit-31 RNG namespace disjoint from target
  and `blk.40` MTP draws).
- **Hybrid DFlash2 ↔ MTP switching (`HybridDrafter`):** On unconstrained loads
  when `blk.40` is present (`LILY_DFLASH2_HYBRID=0` disables), prefill populates
  both `mtp_catch_up` and DFlash2's trailing 2K ring, and each verify step
  keeps the inactive drafter's cache warm (`mtp_block_caches`, ~0.13 ms/step
  while DFlash2 drafts; `materialize_ctx` while MTP drafts). Every generation
  starts on DFlash2 and stays on DFlash2 while `pos <= 2048`. Past `pos = 2048`,
  if DFlash2's rolling accepted drafts/step drops below `1.35` over ≥8 neural
  steps (`DECAY = 0.88`), the switcher probes `blk.40` MTP for 6 steps and
  locks onto whichever drafter achieves higher measured `tok/s` (≥3% win) with
  a 24-step cooldown. Plain-decode (`--drafts 0`) stretches invalidate `blk.40`
  fallback on that state until reset.
- **Footprint & quantization:** `514.2 MiB` resident for DFlash2 by default
  (packs layer dense weights, `fc`, `conv.kernel_projection`, and
  `selector.hidden_projection` to `Q8_0` on load; under `--memory-limit-gb`
  or auto low-RAM limits on non-matrix-unit GPUs, defaults to `Q4_K` to
  return ~190–280 MiB to the expert slab; overridable with
  `LILY_DFLASH2_PACK=q4|q8|bf16` or legacy `LILY_DFLASH2_Q8=0` for `753.7 MiB`
  BF16), a compact `window + 32` sliding KV ring (`2080` slots instead of
  `4096`), plus `1.72 GB` for `blk.40` when hybrid mode is active.
  Draft `lm_head` uses the narrow 98K head (`DRAFT_LOW_ROWS` + special tokens,
  widening automatically via `DraftVocab` while 2 of the last 128 tokens are
  outside it, as in Polish or Chinese text;
  `LILY_DRAFT_HEAD=full` disables), and `topk16_f32` skips the `-inf` gap
  (`49` vs `122` workgroups). Cumulative selector-confidence gating
  (`gate_dflash2_proposals`) trims low-confidence verify rows when the trunk
  runs exact-F32 `m = 1..=8` G16 kernels (`LILY_DRAFT_GATE=0` disables); when
  active, `LanguageModel::self_gating_drafts` skips outer `AdaptiveDepth`
  throttling so neural drafting steps propose at `max_k` (outside verbatim
  `ContextCopy` streaks that skip neural drafting) while the cumulative gate
  picks the per-step verify depth. All 11 custom GLSL kernels use
  `LILY_BF16_BITS` with zero `BFloat16TypeKHR` or `CooperativeMatrixKHR`
  capabilities.
- **Server notes:** Sessions persist to the disk tier with their DFlash2 context.
  Resident Qwen4 loads with DFlash2 support continuous batching and wide
  batched verification (`m = 17..=64`); see [docs/server.md](server.md#batching).
- **Measured on `ewb-m5` (16" M5 Max 128 GB, Linux `7.3.0-daily8+`, `UD-Q8_K_XL`
  with Dec 7 grafted MTP, 2026-12-08, rebased on `7d12e07`, stock defaults:
  `DRAFT_GATE` + `self_gating_drafts` + `ContextCopy` + hybrid MTP ON, fans
  maxed):**
  - GSM8K 73p/512d greedy (`d=5`): **170.9 tok/s** hybrid (**173.3 tok/s** pure
    DFlash2, `71.0%` acc) vs **155.8 tok/s** Dec 7 MTP (**+9.7–11.2%**) and
    **86.6 tok/s** plain decode (**1.97–2.00×**); exact greedy digest match
    (`4fc4dcfb0aee8fae`).
  - Coding chat (Rust LRU) 61p/512d (`d=5`, pure DFlash2): **141.1 tok/s**
    greedy (`64.8%` acc) vs **130.7 tok/s** Dec 7 MTP (**+8.0%**, exact digest
    `7890cc57bf3bfb0d`); **151.6 tok/s** sampled (`T=1.0, top_k=20,
    top_p=0.95`, `70.5%` acc) vs **122.6 tok/s** Dec 7 MTP (**+23.7%**).
  - Fixed-prompt Python continuation (`lily-bench`, `d=5`, greedy, bit-exact):
    - `1024p/128d` (`SUM1K`): **173.9 tok/s** (`79.6%` acc) vs **156.3 tok/s**
      Dec 7 MTP (**+11.3%**).
    - `8192p/128d` raw continuation (`PY8K`): **197.8 tok/s** hybrid / **198.0**
      pure DFlash2 (`82.4%` acc, digest `ca47cea135eb91b8`) vs **178.6 tok/s**
      Dec 7 MTP (**+10.8%**, zero false switch).
  - Exact-oMLX `code_python.txt` live HTTP benchmark (`max_tokens=128`,
    `ignore_eos=true`, fresh UUID prefixes, `1K / 4K / 8K`, stock server
    defaults):
    - `pp1024` (`d=5`): hybrid **167.2** greedy / **171.2** sampled tok/s
      (pure DFlash2 `176.6` / `152.3`) vs Dec 7 MTP `144.9` / `152.6` tok/s
      (**+15.4% / +12.2%**).
    - `pp8192` greedy (`d=5`): hybrid **149.7 tok/s** (pure DFlash2 `144.9`)
      vs Dec 7 MTP `145.4 tok/s` (**+3.0%**).
    - Identical-prompt 256-token `pp4096` / `pp8192` chat summarization
      (evicted prefix recall, bit-exact SHA-256 across all 3 modes including
      mid-generation DFlash2 ↔ MTP transitions): hybrid recovers **`143.6 → 152.5 tok/s`**
      on `pp4096 top0` (`157.2` MTP), **`153.4`** on `pp4096 off50k` (`151.2`
      MTP), and **`133.8 → 145.5 tok/s`** on `pp8192 off50k` (`147.0` MTP).
      Overriding `sliding_window` above the configured `2048` to `4096` or
      `8192` reduced measured acceptance (`66.5% → 49.8% / 46.7%` at `pp4096`,
      `61.5% → 52.8% / 51.1%` at `pp8192`), which is why hybrid fallback to
      full-context QSA `blk.40` is used instead.
  - `lily-bench --dflash2 <DIR>` defaults `--drafts` to `5` (and rejects
    explicit `--drafts 0`); pass `--mtp-drafts` / `--drafts` explicitly to
    override depth.
  - Draft pass cost at `pp4096` (full 2048-token sliding ring, batched
    3-dispatch rollback, GQA-8 shared-KV tiled attention, fused
    `conv_add_rmsnorm`, concurrent 5-layer `materialize_ctx`, narrow 98K LM
    head + gap-skipping `topk16`): **`2.28 ms`** (`92` dispatches) at `m=6`,
    **`1.85 ms`** at `m=4`, **`1.46 ms`** at `m=2` (down from `2.89 ms` /
    `162` dispatches at `61p`).

```sh
./target/release/lily \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  --dflash2 ~/models/Qwen4-35B-A3B-Dflash2 \
  --mtp-drafts 5
```
