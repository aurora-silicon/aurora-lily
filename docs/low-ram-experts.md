# Low-RAM Expert Streaming (`ExpertCache`)

How lily runs mixture-of-experts checkpoints whose routed experts exceed
available GPU memory or physical RAM on Aurora Linux (from 16 GB M1/M4 Airs
running `Qwen4-35B-A3B` / `Gemma 4 26B-A4B` / `Inkling 2 Mini` up to 64 GB
machines running `Qwen3.8-Flash-Next`), using host-driven NVMe streaming,
usage-guided slot placement, and dynamic borrowing of idle KV/vision headroom.

## Why host-driven streaming

MoE routing is heavily skewed: on real code and documentation prompts, roughly
half of a checkpoint's `(layer, expert)` slices carry ~90% of routing traffic,
and two thirds carry ~95%+. Keeping a hot resident subset of routed experts in
GPU memory and streaming only the cold tail on demand avoids the severe page
thrashing of blind demand-paged mappings (where random 2–3 MB expert misses
fault one page at a time) while maintaining bit-identical numerics to a fully
resident load.

## Automatic planning and CLI knobs

At load time, `src/experts/expert_cache/plan.rs` computes the available GPU
budget from:

1. Physical RAM (`/proc/meminfo`) minus the OS/page-cache reserve (12 GB or
   1/6 of RAM),
2. The live Vulkan heap and memory budget (`VK_EXT_memory_budget`, leaving
   512 MiB of headroom for Mesa Borealis when system RAM exceeds the Vulkan
   heap),
3. Any `drm/aurora` driver allocation ceiling, and
4. `--memory-limit-gb <GiB>` (optional user cap; lowers the target GB for GB
   out of the expert slab without ever encroaching on the OS reserve).

When the full checkpoint plus scratch and one full session at `--max-seq` does
not fit, lily automatically switches into expert-streaming mode:

- **Qwen3.8-Flash-Next (affine Q4/Q4-XL):** reserves one full `--max-seq`
  session with `q8` KV by default (~2.7 GB at 131 072 tokens, ~4.9 GB at
  262 144). The cache also supports `q4` and `nvfp4`. Lily serves requests
  serially (`--max-batch` above 1 and `--kv-cache bf16` refuse
  to start), and keeps speculative decoding active (the draft head's own
  experts stay resident).
- **GGUF MoE models (`Qwen4-35B-A3B`, `Gemma 4 26B-A4B`, `Inkling 2 Mini`):**
  multi-bucket GGUF SSD streaming (`src/experts/expert_store.rs`,
  `src/experts/expert_cache.rs`) automatically engages when experts do not fit
  alongside weights, scratch, and a minimum context session. On tight-RAM
  16 GB laptops, streamed reads default to `POSIX_FADV_RANDOM` +
  `POSIX_FADV_DONTNEED` so expert reads do not bloat the Linux page cache and
  evict resident weights (`LILY_EXPERT_NOCACHE=0|1` overrides).

Environment and CLI controls:

- `--memory-limit-gb <GiB>`: cap lily's GPU allocation footprint (excludes the
  Linux page cache serving paged n-grams and streamed experts).
- `LILY_MEMORY_GB=<GB>`: plan as if the machine had `GB` of physical RAM (for
  testing smaller-machine plans on a larger workstation).
- `LILY_EXPERT_SLOTS=<N>`: override the planned slab slot count explicitly.
- `LILY_EXPERT_USAGE=<path>`: load an initial `expert-usage.json` ranking
  (otherwise checks `expert-usage.json` in the disk-cache directory first,
  then beside the checkpoint, falling back to an all-LRU slab when no ranking
  exists).
- `LILY_EXPERT_USAGE_OUT=<path>` / `lily-bench --expert-usage-out <path>`:
  persist live usage counts (default for the server:
  `$XDG_CACHE_HOME/lily/sessions/expert-usage.json`, written every 5 minutes
  and on shutdown).
- `LILY_EXPERT_LRU_SHARE=<0..1>`: fraction of slab slots dedicated to the LRU
  cold region (default `0.10` with a usage ranking, `1.0` when uniform).
- `LILY_EXPERT_HALF_LIFE=<tokens>`: decay half-life in decoded tokens (default
  `500`; `0` disables decay).
- `LILY_EXPERT_ADAPT=0`: record live counts without promoting LRU slots into
  pinned roles.

## Architecture (`src/experts/`)

`ExpertCache` (`src/experts/expert_cache.rs`) and `ExpertStore` / `SlotPolicy`
(`src/experts/expert_store.rs`) implement the GPU/host streaming protocol:

1. **Unified slot slab:** a single GPU allocation holds `S` expert slots;
   every MoE layer views the slab and holds a `U32 [E]` slot-indirection
   table. Decode gathers and small-M prefill kernels read remapped IDs
   (`moe_remap_slots`), and grouped GEMMs indirect through the table
   (`moe_build_blocks`). When every expert fits in the slab, outputs are
   bit-identical to the resident path.
2. **Per-layer GPU/host handshake:** after top-k routing, the GPU signals a
   `routed` event and waits on `ready`. The cache's service thread reads the
   routed expert IDs, resolves hits and misses through `SlotPolicy`, updates
   slot tables, and signals `ready`. Prefill passes submit layer by layer so
   long cold sweeps never hit the kernel GPU job timeout.
3. **Scan-resistant eviction:** prefill sweeps evict prefill-loaded slots MRU
   (falling back to LRU among decode-hot slots) so sequential layer scans and
   looped models recycle a rolling window instead of thrashing the hot
   multi-turn decode working set. Decode misses reclaim prefill-only slots
   before touching decode-hot slots.

### Dynamic `ExpertCache` borrowing

When active sessions use less KV cache or vision scratch than the peak
reservation budgeted at startup, `ExpertCache` dynamically expands into that
idle headroom (`src/experts/expert_cache/plan.rs`):

- `IdleMemoryPool` tracks unallocated KV-cache and vision-scratch bytes.
- `BorrowPlan` converts idle bytes into whole trailing expert slots.
- `SlotPolicy::grow_borrowed` and `shrink_borrowed` expand and contract the
  trailing borrowed region under a busy-tick guard without touching base
  pinned slots.
- `ExpertBorrowManager` deterministically reclaims borrowed slots before KV
  cache growth or vision tower passes run.

### The read threads

Misses are read directly from checkpoint files via positioned reads (`pread`)
into GPU-accessible slot memory, parallelizing each missed expert's tensor
regions across a persistent `rayon` thread pool owned by `ExpertCache` (plus
the service thread itself) rather than spawning threads per resolution.

### Usage that decays

Live routing counts distinguish decode-class passes (single decode and verify
steps, weight `100` per lookup because a decode miss stalls that token) from
prefill sweeps (weight `1`, since prefill touches nearly every expert per
chunk). Every `LiveUsage::HALF_LIFE_TOKENS` decoded tokens (default 500,
overridable via `LILY_EXPERT_HALF_LIFE`), all scores — including the initial
prior — halve so residency tracks the current session's working set. Every 480
resolutions, hot LRU slots that surpass the coldest unprotected pinned slots
by 1.5× and at least two decode lookups take over their pinned roles in place
(no bytes copied; protected from demotion for 9 600 resolutions).

## Offline replay and prefetch tools

### Replaying agent sessions

`src/experts/cache_replay.rs` and the `lily-cache-replay` binary replay
recorded routing traces (`STEM.routing.u32`) through the exact `SlotPolicy`
without loading a model or touching the GPU, sweeping LRU shares, half-lives,
and NVMe timing models calibrated by `lily-ssd-probe` (`--timed`). Use
`lily-render-chat` to render chat conversations into token traces (keep all
recorded traces outside the repository).

### Prefetch from a prediction file

`src/experts/expert_prefetch.rs` implements an optional prediction-file
prefetch interface (`lily-cache-replay --prefetch`) that reads per-position
predicted expert lists ahead of the router so offline experiments can quantify
decode-miss reductions under calibrated NVMe latency.

### A whole-token predictor from the hidden state

`tools/bench/expert_predictor.py` is an offline PyTorch research script that
trains and evaluates a leave-one-session-out predictor mapping position `p`'s
final hidden state to position `p + 1`'s routed experts across layers, writing
prediction files consumed by `lily-cache-replay --prefetch`. Keep routing
traces, hidden states, and predictor outputs outside the repository.
