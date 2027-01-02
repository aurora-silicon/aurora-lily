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
  262 144). The cache also supports `q4`, `nvfp4` and `nvfp4h`. Lily serves requests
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
- `LILY_NO_DRAFT_HEAD=1`: draft from the file's own LM head. By default a
  Qwen4 GGUF whose LM head is `Q6_K`, `Q8_0`, `BF16` or `F16` gets a 4-bit copy
  for its MTP drafts: of the whole head (273 MiB for Qwen4-35B-A3B) when at
  least 70% of the experts stay resident, otherwise of the 98 580 rows of the
  narrow draft vocabulary (108 MiB, and only where that is at most a sixteenth
  of the experts' room). Drafts that need the whole vocabulary then read the
  file's head.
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
- `LILY_EXPERT_DIRECT=0`: end the command buffer at every cached GGUF decode
  layer instead of answering the running pass (for A/B measurements).
- `LILY_PREFILL_LAYER_GROUP=<tokens>`: prompt tokens a Qwen4 or Gemma 4
  prefill takes through the layers together (default `8192` for Qwen4, `4096`
  for Gemma 4, `0` runs each chunk through all layers first). Gemma 4 rounds
  it down to a multiple of 1024 and takes fewer than 2048 as `0`.
- `LILY_EXPERT_HITS_FIRST=0`: make prefill wait for every missing expert
  before it runs the resident ones (for A/B measurements).
- `LILY_EXPERT_LOOKAHEAD=<N>`: experts of the next layer predicted per row and
  read ahead in GGUF decode (default: as many as a row routes to; `0` off).
- `LILY_EXPERT_LEND=0`: keep the KV memory a Qwen4 GGUF session does not use yet
  idle instead of lending it to the experts (default on, see
  [below](#idle-kv-memory-of-a-qwen4-gguf)).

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

   A GGUF decode or verify pass does not end its command buffer at each
   layer. It posts the routed ids to shared memory, tagged with the request's
   sequence number, and a small kernel looks for the answer before the
   experts run (`DirectLane`). The next layer still never starts before the
   service thread has answered, and the output is bit-identical. The GPU
   waits for the read itself, inside one job of about two seconds. After a
   read of more than 20 ms the next 4096 requests therefore go through the
   events again. A read that stalls for more than about a second ends the
   wait: the pass reports an error, its results are refused, and the model
   has to be reloaded, where the events would have waited up to 30 s. Passes
   that route more than 256 ids always use the events, and so does an Inkling
   visit whose wait also covers earlier visits to resident layers.

   A Qwen4 text prompt longer than one chunk runs layer by layer over groups
   of up to 8192 tokens: every chunk of the group passes a layer before the
   first enters the next, so a layer's experts are read once per group
   instead of once per chunk. The chunks and their order within a layer stay
   the same, and so does the output. The group's residual streams (128 MiB
   for Qwen4-35B-A3B) come out of the expert slots. A model that fits without
   streaming, or a limit without room for them, keeps the chunk order, as do
   images, looped layers, all-position logits, ANE prefill, safetensors
   checkpoints and prompts prefilled between other requests' decode steps.
   A cancelled request stops between groups, not between chunks. The reserve
   leaves the chunk the size the memory limit allows. Setting a larger
   `LILY_PREFILL_CHUNK` also reserves its scratch and prefills faster, but it
   can round differently.

   Gemma 4 26B-A4B GGUFs do the same over groups of up to 4096 tokens, with
   the same exceptions. Its two streams take 88 MiB. They come out of the
   planned expert slots, so the prompt run and the context stay as they were.
   Slots set with `--expert-slots` are kept: there the streams take context
   instead, and with less than 16K tokens left the chunk order stays.

   Prefill through the INT8 grouped GEMMs (GGUF experts on GPUs with INT8
   matrix units, 24 rows or more) splits this in two. `ready` rises once when
   the resident experts are looked up, so the GPU runs them while the missing
   ones are read, and again when those are loaded, for a second pass over
   their tiles only. The missing experts' slots travel in a separate table
   and enter the layer's own table after the layer has finished, so a pass
   never finds a slot that was filled while it ran. The output is
   bit-identical to waiting for all of them.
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

These slots are part of a slab that is allocated whole, so they move no memory.

### Idle KV memory of a Qwen4 GGUF

A Qwen4 GGUF load plans memory for its longest context, and a session allocates
its KV caches in steps of 8 192 tokens. `ExpertLender`
(`src/experts/expert_cache/lend.rs`) puts experts in the difference:

- **A block** is a buffer of its own with a slot for every expert of one layer.
  The kernels take the address of a layer's stacks and its slot table per
  dispatch, so a layer that has a block costs the GPU nothing extra. No shader
  knows of it, and there is no sparse binding.
- **Lending** happens at the start of a prefill, layer by layer, in the order of
  how often the experts the slab leaves on disk are used. The layer's resident
  experts are copied to the block, the rest are read when they are routed to,
  and its slab slots go to the layers that stay. Two growth steps stay free.
- **Taking back** happens before the KV caches grow or a new session allocates,
  last lent first and only as many blocks as needed: the GPU comes to rest, the
  layer's most used experts are copied back to the slab, its passes read the slab
  again, and the buffer is freed. The layer gets back every pinned slot it gave
  up. Its other experts take only slots that the last pass did not use. Verify
  passes encoded ahead are dropped and encoded again, because they name the
  buffers as they were.

What the process has allocated on the device is the only account. While a layer
has a block it stays within the weights, the scratch and one session at the
longest context, which is what the load planned within `--memory-limit-gb`. So
whatever is allocated later asks for room first: session checkpoints, also those
restored from disk, the wider scratch of a long copy burst, and the logits of a
prefill that returns them all. The checkpoints the load planned for take no
block. Those of further sessions do. Only the buffers for the parameters of a
pass do not ask. They start at 1 MiB for each pass in flight, and the next
request for room counts them.

How much there is to lend follows from the context the load settled on and the
size of a layer. A block is lent whole, so a short context or a large quant can
leave room for none. The load keeps the longest prefill chunk that leaves room
for 32 768 tokens, and the scratch of a longer chunk can take the room of a
block. The log names each change and the time it took (`expert cache: N layers
lent idle KV memory`).

A load lends only with a memory limit, given or automatic, and it does not use
the logical slots above. Nothing is lent, and those slots stay as they are, with

- DFlash2, whose rings are allocated after the load;
- a vision tower, whose scratch is allocated with the first image and is in no
  budget. An `mmproj` found beside the checkpoint counts; `--vision off` leaves
  it out;
- `LILY_EXPERT_LEND=0`.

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

### Reading the next layer's experts ahead (GGUF)

A decode step, or a verify pass of up to 8 rows, also runs the next layer's
router on the current layer's FFN input, in the dependency levels the
layer's own router uses. The predicted ids travel with the layer's request.
Once that request is resolved, the service thread takes LRU slots for the
predicted experts that are not resident and reads them in the background,
at most four at once, while the GPU runs the layer. When the next layer
asks, a landed read is a hit, one in flight is waited for, and one that has
not started is read with the misses or, if it was not routed to, dropped.
A wrong prediction costs a slot and a read; the output does not depend on
the predictions. The expert cache's closing line reports how many reads
were useful.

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
