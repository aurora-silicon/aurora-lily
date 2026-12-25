# Vulkan Compute Shader Contract and Borealis Driver Notes

Lily runs exclusively on Vulkan (Mesa Borealis on Apple Silicon Linux).
`src/lib.rs` mounts `src/vulkan.rs` as `pub mod metal` (a legacy module name
inherited from the upstream port) so dispatch wrappers in `src/kernels/*.rs`
share a single explicit `MetalContext` / `ComputePass` API. Every compute
kernel is GLSL in `src/kernels/vulkan/*.comp` (with shared headers in
`src/kernels/vulkan/*.glsl`), compiled to SPIR-V at build time by
`crates/lily-shaders/build.rs` using `glslc`.

`norm.comp`, `elementwise.comp`, and `gemm.comp` are clean examples of the
shader conventions below.

## The contract

- **One file, many kernels.** `crates/lily-shaders/build.rs` compiles each
  `.comp` once per kernel: every `KERNEL_<name>` identifier the file mentions
  becomes a kernel `<name>` (passed to `ctx.pipeline("<name>", ...)`), built
  with `-DKERNEL_<name>`. Put each kernel's `main()` (and kernel-private
  declarations) under `#ifdef KERNEL_<name>`; kernels of one family share
  code under `#if defined(KERNEL_a) || defined(KERNEL_b)` and specialize by
  `#ifdef`. Use the prefix `KERNEL_` for nothing else. Every kernel name must
  be unique across all `.comp` files. Helpers shared across files go in a
  `.glsl` header.
- **Test kernels.** Unit-test shaders live in `tests/vulkan/*.comp`, compiled
  by `crates/lily-shaders/build.rs` with the same `KERNEL_` convention and
  `-I src/kernels/vulkan`.
- **Arguments.** `arg(i)` (`common.glsl`) is the 64-bit GPU buffer device
  address bound at slot `i`, pointing either to a device tensor (already at
  its byte offset) or to inline parameter bytes in the pass's arena. Read
  four-byte scalar params with `arg_u32(i)`, `arg_i32(i)`, or `arg_f32(i)`.
  For hot kernels whose Rust wrapper always binds host-constant parameters
  (never `Arg::Gpu` / `Param::Gpu`), `arg_u32_ro(i)` and `arg_f32_ro(i)` load
  through `U32RO` (`readonly`, SPIR-V `NonWritable`) so the compiler can
  hoist them and derived uniform expressions into the shader preamble.
  Kernels using `readonly` data buffer references (`*RO`) must enforce
  input/output disjointness in their Rust wrappers (`ensure_disjoint`).
  Larger parameter structs are read through a `scalar`-layout buffer
  reference at `arg(i)` matching the Rust struct's `#[repr(C)]` layout.
  Read and write memory through the buffer references in `common.glsl`:
  `BF16(arg(0)).v[i]`, `U32(address).v[i]`, `F32x4(...)`, etc.
- **64-bit offsets.** A GLSL array index is 32-bit (`x.v[uint64]` does not
  compile). Put the wide part into the base address:
  `BF16(arg(0) + 2 * uint64_t(row) * H).v[i]` (scaled by element size in
  bytes). Do this wherever `row * stride` can exceed 2^32 elements; model
  weights here reach tens of GB.
- **Types.** `bfloat16_t` (`GL_EXT_bfloat16`): `float(x)` widens exactly and
  `bfloat16_t(f)` rounds to nearest even via `common.glsl`'s `bf16(f)` macro
  (the driver's raw conversion truncates). Vector conversions must use
  `bf16(v)` (`bf16vec4(v)` of a `vec4` truncates; `bf16vec4(a, b, c, d)` of
  four `bfloat16_t`s is fine), and constant initializers must use raw bits.
  16-bit IEEE float is `float16_t`; vector types are `bf16vec4`, `vec4`,
  `uvec4`; unsigned scalars are `uint8_t`, `uint16_t`, `uint64_t`. Bit casts
  use `floatBitsToUint`, `uintBitsToFloat`, `bfloat16BitsToUintEXT`, and
  `uintBitsToBFloat16EXT`.
- **Grid.** The workgroup size is passed via specialization constants from
  the Rust dispatch — never hardcode `local_size` in a `.comp` file.
  `common.glsl` exposes legacy grid-input aliases (`thread_position_in_grid`,
  `threadgroup_position_in_grid`, `thread_index_in_threadgroup`,
  `thread_position_in_threadgroup`, `simdgroup_index_in_threadgroup`,
  `thread_index_in_simdgroup`, `threads_per_threadgroup`, and
  `threads_per_grid` = `lily_dispatch.grid`).
- **`Grid::Threads` dispatches.** Vulkan always dispatches whole workgroups,
  so any `Grid::Threads` kernel must guard out-of-bounds invocations with
  `if (!LILY_THREAD_IN_GRID) return;`. After that guard, a subgroup may be
  partially inactive and lane 0 may be inactive — use
  `gl_SubgroupInvocationID == subgroupBallotFindLSB(subgroupBallot(true))`
  for "one active lane". A kernel with `barrier()` must never return early in
  a subset of threads: guard the body instead. `Grid::Threadgroups`
  dispatches need no guard.
- **Subgroups.** Apple GPUs use 32-lane subgroups (`subgroupAdd`,
  `subgroupMin`, `subgroupMax`, `subgroupExclusiveAdd`, `subgroupShuffle`,
  `subgroupShuffleXor`, `subgroupBroadcast`, `subgroupBroadcastFirst`, and
  `GL_KHR_shader_subgroup_vote` / ballot ops). For tree reductions, prefer
  `subgroupShuffleXor` with constant masks `16, 8, 4, 2, 1`, which is defined
  on every lane.
- **Workgroup memory.** Shared arrays are declared at file scope inside the
  kernel's `#ifdef` (`shared T x[N];`), synchronized with `barrier()`.
  Atomics use `atomicAdd`/`atomicXor`/etc. on `shared` variables or buffer
  references.
- **Arithmetic and `float16_t` rounding.** Keep exact reduction order and
  rounding boundaries; unit tests check against `tests/support/cpu_ref.rs`
  with tight tolerances and several paths assert bit-identity. Mark
  order-sensitive accumulations `precise`. Do not write `half` through
  `packHalf2x16` (it truncates on this driver). `float16_t(f)` rounds on
  store, but the compiler folds `float(float16_t(f))` in registers back to
  unrounded `f` — where a kernel needs the rounded f16 value back in f32
  (e.g., `attention_common.glsl`, `q4_common.glsl`, `nvfp4_common.glsl`),
  round in integer math instead. `precise` does not apply to `exp` or other
  extended instructions. Give a `precise` helper only value parameters and
  locals, never a buffer-reference load in the same function: `glslang`
  aliases all buffer-reference accesses, causing a single `precise` load to
  disable FMA contraction across the entire shader even if the helper is dead
  (`common.glsl`, `LILY_PRECISE_LEGACY`).
- **Params are loads.** `arg(i)` is a push constant, read once per dispatch,
  while `arg_u32(i)` loads from device memory: hoist param loads outside
  loops.
- **Templates and macros.** GLSL has no C++ templates or recursion; express
  kernel families via `#define`d constants per `KERNEL_` branch or
  function-like macros.
- **Cooperative matrix ops.** On M5 / AGX3 (`ctx.matrix_units()`), matrix
  kernels use `16×16×16` cooperative matrices (`matmul.glsl`, `gemm.comp`):
  each subgroup owns `16×16` tiles along the K walk, indexing accumulator
  elements with `mat_row`/`mat_col`. Never let `coopMatLoad` read past a
  tensor's end: stage edge tiles (`MAT_STAGE`). On M4 (`ctx.matrix8_bf16()`),
  `gemm_m8.comp` and `vision_gemm_m8` use `8×8×8` BF16 cooperative matrices
  with cooperative loads and stores. On M1–M3 (no usable matrix units),
  prefill uses FP16-FMA tiled SGEMMs (`sgemm.comp`, `qwen_gguf_g16_sgemm.comp`,
  etc.).
- **The one-job limit.** The `drm/aurora` kernel driver enforces a ~2 s job
  timeout; keep per-dispatch work bounded well below it.

## Driver notes

Things Mesa Borealis and the AGX3 compiler do that naive GLSL trips over:

- **Wide bfloat loads.** A `bf16vec4` read through `BF16x4` lowers to four
  16-bit loads (2-byte alignment). On hot paths, load `uvec4` words through
  `U32x4` (16 bytes, eight bfloats) and widen them directly:
  `uintBitsToFloat(w << 16)` and `uintBitsToFloat(w & 0xffff0000u)`.
- **Lookup tables.** Never put large dynamically indexed lookup tables in
  `const` arrays or initialized global arrays: `glslc -O` (`private-to-local`)
  lowers both to a `Function`-scope array filled by `OpStore` on every
  invocation, causing 2–8 KB/thread of scratch spills on AGX. Static IQ
  quantization tables live in a device read-only buffer (`lily_iq_luts()`,
  uploaded once in `src/vulkan.rs` and passed via specialization constants 3
  and 4) and are read through `RO_U32`/`RO_U32x4`.
- **Code size.** Everything is inlined and compiled per workgroup size.
  Unrolling loops over large format-dispatch switches produces megabytes of
  SPIR-V; keep unrolled bodies tight and leave cold paths in loops.
- **Cooperative matrices.** Check `ctx.matrix_units()` before dispatching
  `16×16×16` register-indexed kernels (`matmul.glsl`). The startup probe
  verifies the hardware lane layout and the loader enforces it. Both
  `16×16×16` and `8×8×8` paths accumulate BF16 products in F32. Subgroup-scope
  matrix ops require the entire subgroup in uniform control flow.
- **Subgroup shuffles** with an out-of-range source lane are undefined, not
  zero.
- **Out-of-bounds reads** fault the GPU job; always clamp or mask pointer
  walks explicitly.

## What is fast on this compiler and GPU

Measured on M5 Max under Mesa Borealis (2026-11):

- **Loads are the unit of cost.** A cache hit costs ~5–6 adds (~13 when
  address-dependent on a prior load); DRAM costs ~0.3 µs. Prefer few, wide,
  independent 16-byte (`U32x4`) loads issued together, avoiding pointer-chase
  chains.
- **Live registers bound occupancy.** Past ~123 live 32-bit values the
  compiler spills to per-thread stack memory. Dynamically indexed local
  arrays of accumulators or matrices spill to stack memory: keep them named
  scalars or unrolled constant indices.
- **Row addresses.** Write `base + uint64_t(row) * (element_size * stride)`
  with both factors 32-bit (one multiply); index a loop-invariant 64-bit base
  with a 32-bit index so loads fold `base64 + (index32 << shift)` natively.
- **32-bit alignment.** A 32-bit load ignores the low two address bits; keep
  alignment branches when reading arbitrary offsets. 16-bit vector loads of
  2–4 elements are exact at any 2-byte offset.
- **Shuffles.** `subgroupShuffleXor` with a constant mask (1..31) is one
  instruction; a non-constant mask costs ~20 adds. `subgroupAdd` is one
  instruction and reduces as a pairwise tree over adjacent lanes (pinned by
  unit tests for bit-identical sums).
- **Loops.** Annotate hot loops with `[[unroll]]` or `[[dont_unroll]]`.
  Automatic unrolling on non-constant bounds creates nested guarded blocks
  that can run slower than the loop. Replace non-constant divisions with
  power-of-two shifts where possible.
- **Avoid speculative lane loads.** A load waits for every cache line touched
  by active lanes; do not point idle lanes at unrelated addresses.
- **Concurrent dispatches.** Dispatches without a barrier between them
  overlap on Borealis. Independent small-weight work (e.g., router level) is
  cheaper as separate dispatches; large shared-input projections are cheaper
  fused. A kernel with >512 bytes of per-thread scratch forces serialization.
- **Matrix lane layout.** `mat_a_col` and helpers in `matmul.glsl` match
  Mesa Borealis's lowering; changes must stay in sync with Mesa.
- **`fma()` vs `precise dot()`.** The compiler may split `fma()`; a
  `precise dot()` enforces an in-order FMA chain.

## Build and test

On an Aurora Linux Apple Silicon host with Mesa Borealis (Vulkan 1.3) and
`glslc` on `PATH` (`crates/lily-shaders/build.rs` compiles every
`src/kernels/vulkan/*.comp` and `tests/vulkan/*.comp` to SPIR-V with a
content-hashed cache at `$LILY_SHADER_CACHE_DIR` or `$OUT_DIR/vulkan-cache`):

```sh
cargo build --release --locked
cargo test --profile release-test --locked --lib kernels::<module> -- --test-threads=1
```

Run one GPU user at a time: concurrent GPU work invalidates timings and two
model loads exhaust memory. Kernel unit tests live in
`tests/unit/kernels/<module>.rs` against `tests/support/cpu_ref.rs`; ignored
`*_timing` and `*_probe` tests print timings (`--ignored --nocapture`). A
missing shader fails at runtime with `"has no Vulkan shader"`.

To compile one shader kernel standalone without rebuilding the crate, run
`glslc --target-env=vulkan1.3 -O -fshader-stage=compute -DKERNEL_<name> -I src/kernels/vulkan <file.comp> -o <name>.spv`.

Environment variables:

- `LILY_VK_SHADER_DIR=<dir>`: load `<dir>/<kernel>.spv` in place of the
  embedded SPIR-V to iterate on a shader without a Rust rebuild.
- `LILY_SHADER_CACHE_DIR=<dir>`: shared per-shader SPIR-V cache across
  worktrees (atomic temp-file renames).
- `MESA_SHADER_CACHE_DIR=<fresh dir>` (or `MESA_SHADER_CACHE_DISABLE=true`):
  bypass Mesa's on-disk pipeline cache when iterating on shaders or drivers.
- `LILY_PROFILE=1`: print per-pass GPU time; `lily-bench --kernel-profile`
  prints per-kernel GPU ms (one command buffer per dispatch, which overstates
  small dispatches that normally overlap).
- `LILY_VK_TRACE=<file>`: write a Chrome/Perfetto-style pass timeline.
- `LILY_VK_BATCH`, `LILY_VK_WINDOW`: dispatches per command buffer and
  command buffers in flight. `LILY_VK_CLOCK=0` disables the CPU clock hold.
- `LILY_FUSE_LEVELS=1`: send shared-input projections fused for drivers whose
  dispatches do not overlap.

A GPU fault or job timeout reports `"Vulkan command buffer failed"` (or times
out); check `dmesg` / the `drm/aurora` kernel log for the hardware fault
details.
