# Architecture

How the engine is put together on Aurora Linux: the unified `GraphModel`
engine (`src/graph_ir/`), the Apple Silicon Linux transport below it (Mesa
Borealis Vulkan + `drm/aurora` + `accel/ane`), the compute shader suite
(`crates/lily-shaders`), speculative decoding, memory layout, session caching,
and the HTTP server. Lily targets Apple Silicon from M1 through M5 Ultra on
Aurora Linux; `src/lib.rs` mounts `src/vulkan.rs` under the legacy module name
`pub mod metal` so model and kernel dispatch code preserves a single explicit
`MetalContext` / `ComputePass` API.

## Adding a generation model

See the [model port guide](adding-a-model.md) for kernel choices, assistant
integration, and a worked test sequence. For a new checkpoint, check whether
a preset can express it using the generic runner. An exact schedule plugs
into the same `GraphModel`. The adapter implements the contracts in
[the engine](../src/engine.rs).

| Contract | What the backend supplies |
|---|---|
| `LanguageModel` | Construction, checkpoint metadata, and one decode step |
| `MemoryPolicy` | Resident and paged storage, session costs, and load limits |
| `Prefill` | Prompt execution, cancellation boundaries, and optional media |
| `Persistence` | Snapshot identifier and reader for compatible disk entries |
| `Scheduling` | GPU batches, parking, or isolated samplers for session rotation |
| `Speculation` | Proposals, verification, rollback, and sampled copy support |

`Capabilities::of` queries the loaded configuration so a base
checkpoint and an assisted or memory-limited load advertise their exact
runtime capabilities.

Each graph executor implements [`ExecutorMemory`](../src/graph_ir/engine/memory.rs)
for its loaded layout. The adapter applies the common 1 MiB minimum, takes
expert statistics and capacity from the same cache, and reports or warms the
same n-gram table. The generic runner keeps its KV-only floor. Exact schedules
use a 256-token session unless their executor specifies a different minimum.
A failed size calculation saturates at `u64::MAX` during fit searches and
fails admission before slot allocation. Only an unknown cost (`None`) uses
the bytes-per-token fallback.

`GraphModel` (`src/graph_ir/`) is the single, default, unified generation
engine registered in `generation_backends!` (`src/registry.rs`). It combines
the generic `LoadedGraph` runner (`src/graph_ir/runner/`) with exact-schedule
executors (`qwen4exp_exec/`, `gemma4_exec.rs`, `inkling2_exec/`,
`glimmer_exec.rs`, `glm53_exec.rs`, `deepseek4_exec.rs`, `mistral5_exec.rs`)
to drive all 8 generation model families (`qwen36`, `gemma4`, `glimmer`,
`glm53`, `deepseek4`, `qwen4exp`, `inkling2`, and `mistral5`) plus arbitrary
`lily-graph.json` checkpoints (`lily wire` / `--auto-wire`). It supplies
`lily`, `lily-bench`, `lily-probe`, `lily-qwen38`, `lily-inkling2`,
conformance tests, and the benchmark matrix via static dispatch selected at
startup.

Embedding models (`EmbeddingGemma 2`, `Mistral-Multimodal-Embed-1B`) register
with `EmbeddingBackend` (`src/registry.rs`) and share [the embedding worker](../crates/lily-serve/src/embedding.rs) for
the bounded worker queue, GPU thread, [request limits](../crates/lily-serve/src/admission.rs), output encoding,
and usage accounting.

The [adapter](../src/graph_ir/engine.rs) declares each executor with its
state, batch scratch and snapshot. The generated matches keep those four
types paired and construct each exact executor’s batch scratch. Optional
draft buffers belong to the executor that uses them. Packed verification
usually has a fixed row limit. Gemma also checks the available rows at
the furthest key position, which can reduce that limit. The modules in [engine/](../src/graph_ir/engine/) follow the
lifetime of a request.

| When | Responsibility |
|---|---|
| Open a checkpoint | `loading.rs` selects a preset or validates an explicit graph and constructs the executor. |
| Admit a request | `memory.rs` exposes costs and reserves. `session.rs` creates the state and scratch and handles prefix copies, snapshots and disk reads. |
| Process a prompt | `prefill.rs` handles cancellation, chunk limits, media and ANE tuning. |
| Generate tokens | `decode.rs` encodes GPU steps or advances an adaptive step. `speculation.rs` handles proposals, verification and rollback. |
| Share the GPU | `scheduling.rs` packs independent runs, parks submissions and keeps samplers attached to their slots. |

Gemma 4 keeps the [execution schedule](../src/graph_ir/gemma4_exec.rs)
separate from [checkpoint loading and fitting](../src/graph_ir/gemma4_exec/load.rs).
The [GGUF mapper](../src/graph_ir/gemma4_exec/load/gguf.rs) and
[MLX reader](../src/graph_ir/gemma4_exec/load/mlx.rs) resolve the same graph
layer names. [Speculation](../src/graph_ir/gemma4_exec/speculation.rs) owns the
assistant and proposal distributions. [ANE prefill](../src/graph_ir/gemma4_exec/ane.rs)
keeps the GPU and accelerator synchronization together.

Key shared subsystems for model executors:

- [Gated attention](../src/kernels/gated_attention.rs) owns the common
  128-wide KV layout, split grid and reductions for Inkling and Glimmer.
  The [8×8×8](../src/kernels/gated_attention/m8.rs) and
  [matrix-unit](../src/kernels/gated_attention/matrix.rs) paths keep their
  own eligibility checks. Existing public Inkling kernel paths still work.

- **Projections, MoE, and ANE (`src/kernels/`, `src/ane/`):**
  `kernels::projection::ProjectionRows` selects small-row GEMV vs prompt GEMM
  at the graph's threshold. [GGUF launch selection](../src/kernels/glm53/gemv_launch.rs)
  keeps fallback shader names and workgroup sizes together. The
  [generic GGUF table](../src/kernels/linear.rs) sets each format's chunk
  limit from its compiled shader names. IQ4_XS can plan eight rows for G16
  while generic dispatch still chunks at four. GLM's
  [delta attention](../src/kernels/glm53/kda.rs) and
  [latent attention](../src/kernels/glm53/dsa.rs) own their respective
  state updates and synchronization. `kernels::grouped_moe` handles grouped
  expert dispatch. `src/ane/ffn*` (`ane_ffn`) manages ANE program loading, memory
  admission, shared external `dma-buf` surface pools, and simultaneous
  ANE+GPU split prefill (`LILY_ANE_GPU_SPLIT`, falling back to legacy
  `LILY_ANE_FFN_SPLIT`): per-chip calibrated auto shares
  (`ane_ffn::calibration`), channel-split dense FFN (`run_ffn_layer_split`),
  simultaneous token-split (`run_ffn_layer_token_split`) for non-channel-split
  `FusedSubgraph` layers (`[0..split)` ANE concurrent with `[split..m)` GPU),
  mixer token-split (`run_mixer_in`/`run_mixer_out`), and shared-expert ANE
  overlap with GPU routed MoE (`kick_shared_ffn` + `prefill_moe_ane_shared`).
- **Prefill, rings, and media (`src/engine/`):** `engine::prefill` drives
  resumable prompt chunks; `engine::cache` implements circular windows and
  grouped copies; `engine::media` holds image spans and 3-axis M-RoPE
  positions.
- **Batching and parking (`engine::batch`, `engine::rows`,
  `engine::scheduling`):** `engine::rows` maps packed activations to
  independent sessions and samples by persistent slot; `engine::batch` owns
  the host/GPU handshake and parked pass alternation; `engine::scheduling`
  swaps samplers as requests enter or leave a batch.
- **Calibration and speculation (`engine::calibration`, `engine::proposals`,
  `kernels::sample`, `spec_control`):** common 48 GiB wide-verification gate,
  measured proposal cost curves (`VerifyCost`), DFlash2/MTP proposal staging,
  verifier sampling, and `queue_draft` for GPU-selected draft anchors.
- **GGUF mapping, expert streaming, and disk persistence (`gguf::Mapped`,
  `experts::expert_cache`, `engine::PrefixVisitor`):** zero-copy read-only
  GGUF mappings, host-driven SSD expert streaming, and single-definition
  prefix serialization for disk-tier restores.
- **Conformance:** run the generated session and speculation suites via
  [CONTRIBUTING.md](../CONTRIBUTING.md#engine-conformance).

### Universal MLX quantization and declarative graph IR

`kernels::mlx_ext` (`mlx_quant_ext.comp`, `moe_mlx_ext.comp`) extends the
affine 4/8-bit substrate to arbitrary MLX affine bit widths
(`bits ∈ {2, 3, 5, 6}`, `group_size ∈ {32, 64, 128}`) and OCP MXFP8
(`F8_E4M3` codes + `UE8M0` shared exponents, `group_size = 32`), covering
dense GEMV / small-M (`m = 1..=16`), dense BF16 dequantization for large-M
NAX GEMMs, fused MoE decode/verify, and `16×16×16` NAX grouped MoE prefill.
`ple_gather_qbits_bf16` gathers quantized embeddings and paged n-gram tables
across `bits ∈ {2, 3, 4, 5, 6, 8}`. On oMLX `qwen4_moe` / `qwen4_exp`
checkpoints, 2/3/5-bit tensors stay natively packed while 6-bit tensors unpack
losslessly to 8-bit by default so tuned Q8 skinny/NAX/HC kernels apply
(`LILY_NATIVE_Q6=1` keeps 6-bit packed). Qwen4 oMLX directories shipping
`tiktoken.model` without `tokenizer.json` convert natively into an in-memory
BPE tokenizer (`src/qwen4exp/tokenizer.rs`).

For checkpoints without a preset executor, `src/graph_ir/` provides a
declarative `ModelGraphSpec` (`schema_version = 1`):

- `graph_ir::inspect`: summarizes `config.json` and collapses repeated layer
  tensors (`model.layers.{layer}.*`) into a compact inspection prompt.
- `graph_ir::validate`: checks 100% safetensors coverage, tensor shapes,
  dtypes, bit widths, and symbolic SSA activation widths, emitting repair
  prompts on error.
- `graph_ir::optimize`: fuses sibling linear projections sharing an input and
  storage layout (`Q/K/V`, `gate/up`) into `FusedLinear`.
- `graph_ir::wire`: closed-loop synthesis and repair against any local
  OpenAI-compatible endpoint (`lily wire` / `--auto-wire`), writing
  `<model-dir>/lily-graph.json`.
- `graph_ir::runner`: loads and executes any validated `ModelGraphSpec` on
  Lily's Vulkan (and optional ANE token/channel-split) kernels (`--verify-gpu`
  runs a finite-logit smoke test under the instance lock).
  [Forward execution](../src/graph_ir/runner/forward.rs) owns pass ordering.
  [Projections](../src/graph_ir/runner/projection.rs) pair scratch requirements
  with device and host routes. [Experts](../src/graph_ir/runner/experts.rs)
  and [Gated DeltaNet](../src/graph_ir/runner/recurrent.rs) consume those
  same routes.
- `graph_ir::engine`: implements `GraphModel` (`ARCH = "graph_ir"`), uniting
  preset executors, generic `LoadedGraph`, multimodal towers
  (`src/graph_ir/vision.rs`: Qwen4 3-axis M-RoPE vision, Gemma 4 vision/audio,
  `GlimmerVision`, `Inkling2Vision`), SSD `ExpertCache` streaming, ANE
  prefill, speculative decoding, continuous batching, and disk persistence.

### From load to execution

`engine::memory` queries host memory (`/proc/meminfo`), Vulkan heap budgets
(`VK_EXT_memory_budget`), and any `drm/aurora` driver cap. The loader selects
quantization/repacking, expert residency, and fit context length. The server
warms scratch buffers and constructs one `ExecutionPlan` from measured GPU
allocations and model costs, counting mapped weights and expert slabs once
while keeping paged tables separate. The plan sets both the session cache
budget and the scheduler's admission limit.

## GPU and ANE transports: Aurora Linux Vulkan and ANE

`src/vulkan.rs` (mounted as `crate::metal`) drives Mesa Borealis Vulkan 1.3
over `ash` and the `drm/aurora` kernel driver across M1–M5 Ultra. Compute
shaders (`src/kernels/vulkan/*.comp`, `*.glsl`) are compiled from GLSL to
SPIR-V at build time by `crates/lily-shaders/build.rs` using `glslc`, with a
per-shader content-hashed cache (`LILY_SHADER_CACHE_DIR` or
`$OUT_DIR/vulkan-cache`) so Rust edits never re-embed 94 MB of SPIR-V and
shader edits only rebuild touched kernels. See
[src/kernels/vulkan/PORTING.md](../src/kernels/vulkan/PORTING.md) for the
shader ABI and Borealis/AGX compiler rules.

### Hardware capability tiers

[Vulkan matrix checks](../src/vulkan/matrix.rs) match device shapes and reject
incompatible SPIR-V before module creation. Startup probes select kernel families automatically:

- **M5 / M5 Ultra (AGX3 NAX, `ctx.matrix_units()`):** `16×16×16`
  cooperative-matrix GEMM (`VK_KHR_cooperative_matrix`), direct INT8-activation
  dense and grouped MoE prefill (`Q8_0`, `Q4_K`, `Q5_K`, affine Q4/Q8),
  `skinny_cmat` small-M GEMM, repacked `Q8_0` (`Q8_0NaxTile16x32`) and `Q4_K`
  NAX projections, and register-shuffle NAX vision FlashAttention
  (`vision_attn_nax_d72`) + fused-epilogue vision GEMMs.
- **M4 (`ctx.matrix8_bf16()`, H16 ANE):** hardware `8×8×8` BF16 cooperative-matrix
  vision attention (`vision_attn_m8_d72`) and GEMMs (`vision_gemm_m8`,
  `gemm_m8.comp`), G16 tiled SGEMM / grouped MoE SGEMM, row-own sliding-window
  attention (`attention_swa_non_nax.comp`, BF16 and Q4), and simultaneous
  GPU+ANE prefill via `/dev/accel/accel*`.
- **M1–M3 (G13/G14/G15):** matrix-free row-own sliding-window attention
  (`attention_swa_non_nax.comp`), FP16-FMA tiled BF16 prompt projections
  (`qg_sgemm_bf16` with exact-FP32 overflow/subnormal replay), streaming
  `Q6_K` dots, and 4-row-per-subgroup vision attention
  (`vision_attn_row4_d72`) + FP16-FMA vision GEMMs.

### Explicit pass model (`MetalContext` / `ComputePass`)

The Vulkan transport keeps an explicit, low-overhead pass contract:

- **Device-address binding:** every buffer and inline parameter binds by
  64-bit GPU device address (`VK_KHR_buffer_device_address`) through push
  constants and a per-pass 16-byte-aligned parameter arena. Because inline
  parameters are addresses, `ComputePass::dispatch_with` accepts either host
  bytes or a word of a resident GPU buffer (`Param::Gpu`), letting an earlier
  dispatch in the same pass decide dynamic offsets/counts (such as accepted
  speculative draft counts) with zero host round trip.
- **Explicit barriers:** serial passes insert full compute memory barriers
  between dispatches; concurrent passes group independent dispatches into
  dependency levels separated by explicit level barriers so Mesa Borealis
  overlaps same-level work.
- **Buffer lifetimes:** an encoded pass holds raw 64-bit GPU addresses with no
  reference count back to `Buffer`. Every buffer touched by a pass must
  outlive the pass's completion (production code binds session/scratch buffers;
  unit tests must keep inputs in locals).
- **Zero-copy weight mapping:** `lily::init_vulkan_env()` defaults
  `hk_host_memory_read_only=true` at process entry so `new_buffer_mapped`
  imports read-only file mappings directly from the Linux page cache via
  `VK_EXT_external_memory_host` rather than copying weights into anonymous GPU
  memory.
- **Host/GPU synchronization and parking:** passes signal timeline/fence
  events on completion. When a decode loop needs host-staged data (such as
  paged n-gram rows or paged token embeddings), **parking** encodes and
  submits step `N + 1` while step `N` runs, blocking only before the first
  dispatch that reads host-staged inputs. The host polls completion at
  `POLL_INTERVAL` (20 µs) to minimize wake-up latency without mispredicting
  pass lengths. Speculative verify passes commit whole once draft proposals
  and n-gram rows are staged.

### Zero-copy `accel/ane` interop (`src/ane/`)

On Apple Silicon Linux machines exposing ABI v3 `/dev/accel/accel*` (such as
M4 H16 and M5 H17), `crates/lily-ane/src/hwx.rs` compiles dense `conv1x1` projections and
fused SwiGLU FFN subgraphs in pure Rust directly into HWX microcode.
`crates/lily-ane/src/runtime.rs` and `src/ane/ffn.rs` export ANE I/O surfaces (including
shared external surface pairs) as Linux `dma-buf`s imported once into Borealis
Vulkan, chaining GPU `<->` ANE work in-kernel through `SYNC_FILE` external
semaphores tracked in `PendingRing` with zero CPU copies (or CPU `mmap`
fallback under `LILY_ANE_NO_DMABUF=1`).

## Qwen4 / Qwen3.8-Flash-Next graph anatomy

Most of lily's advanced mechanisms (hybrid recurrent/sparse caches, paged
n-grams, speculative trees, wide MoE verification, low-RAM expert streaming,
and 3-axis M-RoPE vision) were engineered around `qwen4_exp`
(`Qwen3.8-Flash-Next`, 48 layers, hidden 2560, vocab 248 320, 262K max
context) and `Qwen4-35B-A3B` (40 layers, 256 experts, top-8):

- **Hybrid attention (3:1 GDN + QSA):** 36 Gated DeltaNet layers carry fixed
  recurrent state (48 × 128 × 128 f32 per layer, 113 MB total on 48L, stored
  in checkpoints compressed to block-32 INT8 by default via
  `--cached-states int8`, ~3.76× smaller than FP32) plus a short convolution
  window. 12 Qwen Sparse Attention layers (24Q / 2KV, head dim 256) run dense
  up to 2 051 tokens, then use a deterministic 4:1 block-key indexer to select
  the top 512 blocks (2 048 tokens) plus the uncompressed tail. The raw
  indexer keys behind a block key are read only until the block is complete,
  so each layer keeps the latest ones in a ring of two prefill chunks (at
  least 1 024 rows), and a checkpoint carries the last four.
- **MoE + hyper-connections:** 512 routed experts (top 10) plus a gated shared
  expert per layer, connected across a 4-stream residual (`4 × 2560 = 10 240`)
  via low-rank Q8 stream mixers (`down`/`up`) and per-layer `inject` gates.
  During Qwen4 GGUF verification, the fused Q8 output projection uses the
  same 32-lane reduction as the R1 and R4 projections for all one to eight
  rows. This keeps the order of FP32 additions stable before BF16 rounding
  when the number of accepted drafts changes.
- **Paged hashed n-gram embedding (PLE):** at layer 2, 16 token-history hashes
  index a 32 GB table (320M rows × 160 values at 4-bit group 32 on
  Qwen3.8-Flash-Next, or file 2 of Unsloth's 2-file Qwen4-35B-A3B GGUFs).
  Hashing runs on the host and copies only the 16 needed rows per token from
  the page cache (`pread` / `mmap` with `mincore` + `madvise(WILLNEED)`
  batching and optional low-priority `--ngram-preload`). Multi-chunk prefills
  double-buffer chunk `k + 1`'s gather while the GPU executes chunk `k`.
- **Built-in MTP head:** a single attention + MoE draft block driven by
  `fc_hidden(norm(stream)) + fc_embedding(norm(embed(next_token)))` feeding
  the shared LM head (or a narrow/Q4 draft head). During prefill and batched
  decode catch-up, execution stops once the head's KV/indexer caches are
  updated.
- **Unread last layer:** a prefill chunk whose hidden rows nobody reads ends the
  trunk in the same way. Its last layer projects and stores its KV/indexer rows
  and skips attention, the output projection and the MoE, which leaves the
  session bit for bit as a full layer does. Logits, a draw, a loaded MTP head, a
  looped core and a DFlash2 tap on that layer keep it whole
  (`last_rows_read` in `qwen4exp_exec/forward.rs`). The dual-chunk ANE pipeline
  always runs it whole.

The other 7 generation families (`qwen36` / Agnes 3.0 / Qwen3.5, `gemma4`,
`glimmer`, `glm53`, `deepseek4`, `inkling2`, `mistral5`) have dedicated per-model
notes in `docs/` (`gemma4.md`, `glm53.md`, `deepseek4.md`, `inkling2.md`,
`glimmer.md`, `mistral5.md`, `agnes3.md`, `qwen4-35b-a3b.md`, `qwen38-q2.md`).

## The kernel set

Kernels live in `src/kernels/*.rs` (Rust dispatch) and
`src/kernels/vulkan/*.comp` (GLSL compute shaders):

- **Dense and quantized projections:** `quant` (affine Q4/Q8 GEMV), `mlx_ext`
  (2/3/5/6-bit affine + MXFP8), `gemm` (`16×16×16` NAX and `8×8×8` M4 GEMMs),
  `skinny` (small-M GEMMs for decode/verify/batching), `projection`
  (`ProjectionRows` batching planner), plus model-family GGUF kernels
  (`qwen_gguf`, `glm53`, `gemma4`, `inkling2`, `deepseek4`, `qwen36`).
- **MoE:** `moe`, `grouped_moe`, `moe_dispatch`, `fp4_moe` — top-k routing,
  slot remapping for `ExpertCache`, coalesced `uvec4` decode/small-M gathers,
  and two-bucket indirect sorted NAX MoE (`moe_sorted_nax.comp`) for wide
  `m = 17..=64` verification.
- **Attention, GDN, and hyper-connections:** `attention` (dense, split-K,
  non-NAX row-own SWA, `q8`/`q4`/`nvfp4`/`nvfp4h`/`bf16` KV), `qsa` (sparse indexer +
  gathered attention), `gdn` (token-serial `gdn_prefill_regscan`, chunked WY
  prefill, fused decode/verify + batched rollback replay), `hc` (4-stream
  read/inject), `ple` (n-gram gather).
- **Sampling, speculation, and vision:** `sample` (GPU penalties, top-k/top-p/
  min-p, Leviathan speculative sampling), `spec` + `qwen4_tree` (accept,
  rollback, Markov tree), `vision` (2D RoPE, bilinear pos-embed, NAX/M8/row4
  bidirectional FlashAttention), `norm`, `elementwise`, `state_codec`.

## The vision tower

Qwen4 / Qwen3.8-Flash-Next multimodal checkpoints carry a 27-block BF16 ViT
(hidden 1152, 16 heads × 72, MLP 4304, `2×2` patch merger to 2560) whose
merged visual embeddings scatter directly over `<|image_pad|>` positions in
the text embedding, paired with 3-axis interleaved M-RoPE (`T`, `H`, `W`
sections `[11, 11, 10]`) and a per-sequence `rope_delta` carried into decode.
The exact preprocessing, resizing, patchify, and tower specification is
documented in [tools/reference/VISION.md](../tools/reference/VISION.md).

- **Preprocessing (`src/qwen4exp/image.rs`):** decodes PNG (`png`) and JPEG
  (`zune-jpeg`) data URIs on the host, applies `smart_resize` under
  `--image-max-pixels` (default `2 097 152` = 2 048 tokens) and
  `--image-min-pixels` (`65 536`), runs PIL-matching separable antialiased
  bicubic resampling with intermediate uint8 rounding, normalizes to `[-1, 1]`,
  and packs block-major patch rows.
- **GPU execution (`src/kernels/vision.rs`, `src/qwen4exp/vision.rs`):**
  supports both BF16 weights and affine MLX quantized vision weights. On M5
  NAX it uses register-shuffle `vision_attn_nax_d72` and fused-epilogue GEMMs;
  on M4 `vision_attn_m8_d72` + `vision_gemm_m8`; on M1–M3 `vision_attn_row4_d72`
  + FP16-FMA GEMMs.
- **Session cache identity:** images are hashed by SHA-256 of their normalized
  pixel rows and grid dimensions so cached prefixes containing images only
  match when the exact image tokens match.

### How the tower was verified

Verification is split into four independent comparisons implemented in
`tools/reference/hf_vision_reference.py`, `tools/reference/compare_vision.py`,
and `tests/unit/qwen4exp/`:

1. **Preprocessing (`preprocess`):** `src/qwen4exp/image.rs` vs torchvision
   `Qwen2VLImageProcessorFast` on the four synthetic images in
   `tools/reference/images/` (checked automatically by `cargo test` in
   `tests/unit/qwen4exp/image.rs`).
2. **Tower (`tower`):** BF16 GPU vision tower vs f32 CPU reference on
   identical `pixel_values`, judged against the measured BF16 rounding floor
   in `tools/reference/goldens/vision_tolerance_floors.json`.
3. **Positions (`positions`):** exact match on `input_ids`,
   `mm_token_type_ids`, `image_grid_thw`, 3-axis `position_ids`, and
   `rope_deltas` (`tests/unit/qwen4exp/positions.rs`).
4. **End-to-end 4-layer forward (`forward`):** teacher-forced logits with an
   image vs the text-only control (`tools/reference/compare.py`).

## Speculative decoding

Every speculative path preserves exact target sampling distribution: under
greedy decoding a draft is accepted iff it equals the target's argmax; under
sampling the verifier runs Leviathan et al. speculative sampling against the
drafter's kept distribution `q` and the target's distribution `p` using
disjoint RNG domains.

- **Nemotron 3.5 Transcribe (experimental, opt-in):** set
  `LILY_NEMOTRON_TRANSCRIBE_MTP=1` and `LoadOptions.mtp_drafts = 1` together
  to load the decoder GGUF's inline `nextn` block. Its NoPE attention, ReLU²
  MoE and final LayerNorm share the target embedding and LM head. The generic
  runner primes draft KV with the same soft audio rows as the target.
  `GraphModel::speculate_transcribe` takes the last unfed prompt ID after
  `prefill_until_media`, applies the speech script guard before verification,
  and returns greedy tokens including the stop ID. Temperature sampling stays
  on the ordinary speech decoder. With only one draft, every Mamba-2 mixer
  needs one post-anchor snapshot of its FP32 scan state and convolution
  history: rejection swaps both back, acceptance leaves both in place.
  Wider windows are refused because they would need partial replay.
- **GPU-decided acceptance:** the draft pass runs immediately after the verify
  pass; `spec_accept` counts leading matches `a` on the GPU and writes a
  control block consumed by subsequent dispatches via `Param::Gpu`, removing
  the host round trip between verify and draft.
- **Rollback without mid-state bloat:** on Qwen4,
  `gdn_verify_conv_gated_fused` saves only the single pre-verify GDN state and
  per-row FP32 `(decay, beta)` gates (`mid_count = 0`), cutting verify traffic
  and scratch memory across wide speculative windows. Full acceptance exits
  immediately; partial acceptance runs one batched replay
  (`gdn_rollback_replay_batched`) overlapping with the draft head
  (`LILY_GDN_REPLAY=0` restores per-row snapshots for debugging).
- **DFlash / DFlash2 (`src/dflash2.rs`, `src/dflash2_batch.rs`):** parallel
  block-diffusion drafters stream-quantize BF16 weights on load in ~4 MiB
  chunks directly into `Q8_0NaxTile16x32`, `Q8_0`, `Q4_K`, or BF16 GPU
  tensors without staging a full BF16 copy in host RAM. On unconstrained loads
  they keep the built-in MTP / DSpark head for reactive fallback past DFlash2's
  sliding window (`LILY_DFLASH2_HYBRID=0` disables hybrid fallback).
- **Cost-aware Markov tree (`qwen4_tree.comp`):** enabled by default on Qwen4
  with DFlash2 (`LILY_QWEN4_TREE=0` disables), pruning multi-branch trees
  against measured `VerifyCost` (`LILY_QWEN4_TREE_BUDGET`,
  `LILY_QWEN4_TREE_DEPTH`, `LILY_QWEN4_TREE_MIN_PROB`,
  `LILY_QWEN4_TREE_OVERHEAD`) and falling back with zero overhead to linear
  drafting when branching does not pay off.
- **Wide `m = 17..=64` batched DFlash2 verify & two-bucket indirect sorted
  NAX MoE:** Qwen4 batched DFlash2 verification scales up to
  `BATCH_VERIFY_MAX_ROWS = 64` (`LILY_BATCH_VERIFY_MAX_ROWS`), growing
  `verify_prefill` lazily, chunking `lm_head` to `<= 16` rows, and gating
  `n = 17..=64` behind `LILY_WIDE_VERIFY_CLIFF`. For `m = 17..=64`,
  `moe_sort_tiles_t16` counting-sorts expert assignments into two indirect
  dispatch buckets — coalesced `uvec4` Q8 for 1–4 pairs/expert and `16×16×16`
  NAX (`moe_sorted_nax.comp`) for `> 4` pairs/expert and Q4 — with fused
  `moe_combine_rows_gate_add_hc_inject` and non-NAX fallback.
- **Burst `ContextCopy` (`<= 255` tok/step) & `SpecController` handoff:**
  verbatim suffix matches verify up to 15 tokens on standard verify passes and
  up to 255 tokens per step via prefill-path burst verification on Qwen4
  (keeping decode-precision `gdn_verify_conv_gated_decode_packed` with
  deferred state commit). Exiting a verbatim streak hands straight back to
  DFlash2 via `SpecController` (`ContextCopy::exited_verbatim_streak`).
- **Idle MTP weight skip:** `spec::control::decide_mtp_load` skips loading
  unused MTP head weights when `--mtp-drafts 0` or when `--dflash2` supersedes
  MTP without hybrid fallback.
- **`join-preserves-drafts`:** in continuous batching (`crates/lily-serve/src/batch.rs`,
  `crates/lily-serve/src/batch/verify.rs`), `PendingDraft` is keyed to
  `(anchor_pos, anchor_token)`, preserving valid in-flight per-request drafts
  across solo-to-batch preemption, new request admissions, and trimmed greedy
  prefixes.

## Memory layout

At startup, `engine::memory` calculates the effective working set from the
smaller of host RAM (minus the OS/page-cache reserve: 12 GB or 1/6 of RAM),
Vulkan heap size, live Vulkan memory budget (`VK_EXT_memory_budget`), any
`drm/aurora` cap, and `--memory-limit-gb` (if given). Weights map read-only
from the page cache (`VK_EXT_external_memory_host`); paged n-gram tables and
streamed experts live outside the GPU allocation counter.

### K/V cache formats (`KvFormat::{Bf16, Q8, Q4, Nvfp4, Nvfp4H}`)

`--kv-cache` / `LILY_KV_CACHE` selects the attention K/V cache representation
("The 8-bit K/V cache" is the default on Qwen and non-matrix-unit Inkling 2):

- **`q8`** (default on Qwen and non-matrix-unit Inkling 2): signed 8-bit
  values with one f16 scale per 32 values (`q8_0`, 14 976 B/token on
  Qwen3.8-Flash-Next, 45% smaller than `bf16`; teacher-forced KL ~2e-3 to
  4e-3 vs `bf16` at equal decode/prefill speed). Indexer and block keys stay
  BF16.
- **`q4`**: affine 4-bit unsigned codes with f16 scale + min per 32 values
  (`q4_gs32`, 20 B per 32 values = `0.625 B/val`, 1.7× smaller than `q8` and
  3.2× smaller than `bf16`), shared across Qwen4 and generic `GraphModel`
  full-attention models (`qwen36`, wired checkpoints).
- **`nvfp4`**: block-16 packed E2M1 codes with one E4M3 scale byte per 16
  values (~1.9× smaller than `q8`, matching Qwen4's native QAT KV format).
- **`nvfp4h`** (Qwen4 only): `nvfp4` rows hardened against outliers. The mean
  of the keys (tokens 16 to 271, taken before RoPE) is subtracted before
  quantization and its product with the query is added back to the score. Each
  row is stored through a 256-point Walsh-Hadamard transform. The first 16 and
  the newest 256 tokens are also kept in bf16 and read from there. The
  additions take 280 640 B per cache whatever the context (7.0 MiB a session
  on Qwen3.8-Flash-Next with its MTP layer). Drafts are verified as a line, not as a tree, and
  a multi-pass `--loop-sidecar` is refused (`src/kernels/kv_nvfp4h.rs`).
- **`bf16`**: full model precision (F16 on Inkling 2; 27 456 B/token on
  Qwen3.8-Flash-Next).

Each KV format and checkpoint identity (hash of config + tensor table) uses an
isolated disk-tier directory so incompatible sessions never mix.

### Dynamic `ExpertCache` borrowing

Under low-RAM expert streaming ([low-ram-experts.md](low-ram-experts.md)),
`ExpertCache` dynamically borrows idle KV-cache and vision-scratch headroom
when active sessions sit below peak reservation: `IdleMemoryPool` tracks free
KV/vision bytes, `BorrowPlan` (`src/experts/expert_cache/plan.rs`) converts
available bytes to whole expert slots, `SlotPolicy::grow_borrowed` /
`shrink_borrowed` expands and shrinks trailing borrowed slots under a
busy-tick guard without eroding base pinned slots, and `ExpertBorrowManager`
deterministically reclaims borrowed slots before KV cache growth or vision
tower passes.

## The session cache

A session (`crates/lily-serve/src/session.rs`) holds one token lineage, its growable
attention/indexer caches (growing in 8 192-token steps on Qwen4), and
recurrent-state checkpoints:

- **Prompt-end checkpoints** (`--checkpoints-per-session`, default 3): taken
  at `prompt_len - 1` (or before a template's non-persisted `reply_suffix`
  such as Gemma 4's empty thought header) so follow-up turns resume without
  re-prefilling.
- **Re-tokenization-tolerant decode checkpoints**
  (`--decode-checkpoint-tokens`, default `2048`): takes thinned in-answer
  checkpoints alongside 64-token prefix-block boundaries and assistant-turn
  boundary analysis so follow-up turns whose client re-tokenized a prior reply
  or tool call cut back only to the nearest matching 64-token boundary.
- **Disk tier (`crates/lily-serve/src/disk.rs`):** evicted sessions spill asynchronously
  (write-ahead between requests and between batched decode stretches on
  full-memory loads; synchronously under `ExpertCache`) to `--disk-cache-dir` (default
  `$XDG_CACHE_HOME/lily/sessions`, `0700` dirs / `0600` files), bounded by
  `--disk-cache-bytes` (default `100G`) and `--disk-cache-ttl` (default `3d`).
  `--disk-cache-daily-writes` (default `0`, no limit) bounds what the tier
  writes in any 24 hours (`write_budget.rs`): writes are counted per hour in
  `write-ledger.json` at the root of the directory, before they start.
  Below 8 GB of free space on the volume the least recently used entries make
  room for a real spill or durable prefix entry, which is refused only when
  that gives too little back; speculative write-ahead refuses without deleting
  existing copies, and the session still spills when actually evicted. If
  writing the next resident session displaces an earlier copy in eviction
  order, idle writes pause until the next session release.
  All 8 generation backends support disk restore for base text checkpoints.
- **Restore beside running requests:** with other requests decoding, a session
  that is only on disk is read back on the `lily-restore` thread
  (`SessionStore::start_restore`). The engine thread makes room, opens the
  files and allocates the state without its zero fill
  (`engine::new_state_to_fill`); the thread zeroes the buffers and reads the
  files; the engine thread then restores the recurrent checkpoint and hands
  the session to the ordinary lookup. The entry stays on disk until its
  request is done, so a client that leaves during the read loses nothing. A
  request that runs alone reads its session in place.

### Durable prefix entries

When two distinct requests share a long common preamble (at least
`--durable-min-tokens`, default `1024`) past the furthest resumable checkpoint
— typical of coding-agent system prompts and tool schemas — the server writes
a **durable prefix entry** at the divergence point into the disk tier so
subsequent agent sessions resume straight past the preamble without
re-prefilling it.

## The server

`crates/lily-serve/src/lib.rs` runs a single engine thread owning the GPU and
model alongside worker threads handling HTTP/1.1 (`crates/lily-serve/src/http.rs`):

- **Per-account instance lock (`src/instance.rs`):** every weight-loading
  binary takes a non-blocking `flock(LOCK_EX | LOCK_NB)` on
  `~/.cache/lily/instance.<host>.lock` (using `/etc/machine-id` or hostname;
  `/dev/shm/lily-<uid>/instance.lock` for accounts without a home) and exits
  with status `75` (`EX_TEMPFAIL`) if another instance of the same account is
  running. The kernel releases the lock automatically on any exit.
- **Chat prompt encoding (`src/tokenizer.rs`):** an HTTP thread renders and
  encodes the whole conversation before the request is queued. Text between
  two special tokens of the template is encoded on its own, and
  `src/tokenizer/segment_cache.rs` remembers its ids, so a follow-up encodes
  only the turns that are new or changed. The cache is keyed by the full text
  and bounded at 8 192 entries and 16 MiB per loaded tokenizer.
- **Weight residency priority (`crates/lily-serve/src/pin.rs`):** `--pin-weights
  auto|always|off` and `--pin-hold` (default `1m`) use
  `VK_EXT_pageable_device_local_memory` on Linux to raise weight-buffer device
  memory priority to `1.0` while requests are active and lower it back to
  `0.5` after `--pin-hold`, under memory pressure (`warning` deferred until
  in-flight requests finish; `critical` immediately), or before idle unload.
  While pinned on Linux, the server also locks its own executable, library,
  heap, and stack mappings on fault (`mlock2(..., MLOCK_ONFAULT)`, within
  `RLIMIT_MEMLOCK`) and unlocks them on release.
  Expert-cache slabs and paged n-gram tables are never pinned.
- **Idle unload (`--idle-unload`):** spills resident sessions to disk, cancels
  any running n-gram preload, and drops weights and GPU buffers after an idle
  period; the next request transparently reloads the model.
- **GPU fault recovery:** if a Vulkan command buffer fails or hangs past the
  `drm/aurora` job limit, the engine marks the current request failed, tears
  down and rebuilds the Vulkan context and model state cleanly, and resumes
  serving subsequent requests.
- **Embedded dashboard and recorder (`crates/lily-serve/src/dashboard.rs`,
  `crates/lily-serve/src/recorder.rs`):** serves the embedded Vue app at `/` and loopback
  `/v1/lily/*` endpoints with a non-blocking SQLite recorder (`--stats-db`,
  default `$XDG_STATE_HOME/lily/lily.sqlite`); see [dashboard.md](dashboard.md).

### Thinking controls

`src/thinking.rs` enforces four optional stream-level controls for models with
`</think>` blocks without adding GPU overhead when inactive (see
[server.md](server.md#thinking-controls)):

- **`thinking_budget`:** tracks reasoning tokens per effort tier
  (`low=8000,medium=8000,xhigh=16000` default) and closes cleanly at a line or
  sentence end outside code fences and tool calls once reached.
- **`thinking_nudges`:** inserts brief guidance at 50%, 75%, and 90% of the
  budget at line boundaries.
- **`tool_call_ends_thinking`:** inserts `</think>` immediately before a
  line-start `<tool_call>` outside code fences.
- **`strict_thinking`:** replaces an end-of-turn token drawn inside an open
  `<think>` block with `\n</think>\n\n` once even when budgets are off.

Inserted tokens are fed back into the model as exact encoded token IDs so
multi-turn session caching continues seamlessly through them.

### Continuous batching

`crates/lily-serve/src/batch.rs` and `crates/lily-serve/src/batch/` admit up to four concurrent active
requests (`--max-batch`, default 4, capped by cache budget; serial under
memory limits or `ExpertCache`):

- **Shared GPU passes (`engine::rows::Layout`):** independent sessions pack
  into one `m`-row GPU step sharing weight reads across projections and
  output heads, with grouped attention (`grouped_gemma_attention`,
  batched GLM 5.3 DSA, and batched Qwen4 Q8 attention) sharing barriers across
  rows.
- **Admission order:** requests start in arrival order while they fit the
  cache budget beside the running ones. One that does not fit is held, and
  up to four later requests that do fit may start ahead of it; then nothing
  else starts until it does. Held requests count towards `--queue`, leave
  with their client, and wait for the next engine after a GPU fault.
- **Prefill interleaving:** long prefills run one chunk at a time and yield to
  ongoing decode batches between chunks so interactive token latency stays low.
- **Disk restores:** a request whose session has to come from the disk tier
  keeps a row place and its bytes while the session is read back, and starts
  once it is there. The other rows decode on and other requests may start;
  one that needs the disk too waits, as there is one restore at a time.
- **Adaptive shared-step vs speculative-turn scheduling:** when both shared
  steps and speculation are available, the scheduler benchmarks shared steps
  against per-request speculative turns and switches dynamically (plus shared
  multi-request verification up to 8 rows on standard paths or up to 64 rows
  on Qwen4 DFlash2, preserving valid in-flight drafts via
  `join-preserves-drafts`).
- **Parked batch steps:** when the same active set continues without
  admission, cache growth, or token insertion, step `N + 1` is parked behind
  step `N` alternating draw buffers to hide host readback latency.

## What is deliberately not here

- **Multi-tenant isolation:** Lily serves one trusted principal per server
  instance; the session cache is shared across all clients.
- **Distributed / multi-node inference:** Lily targets a single Apple Silicon
  Aurora Linux machine with unified memory.
- **Speculative megakernels with cross-workgroup spinlocks:** Apple GPUs do
  not guarantee forward progress across co-scheduled workgroups under desktop
  compositor contention, so synchronization stays explicit between levels.
