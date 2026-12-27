# Adding a generation model

The [engine contracts](architecture.md#adding-a-generation-model) separate
the model graph from serving. [Glimmer](glimmer.md) is a dense Vulkan
example with a sliding cache, full attention and an optional assistant.

## Choose the smallest integration

For a dense decoder, start with [`example_llama_spec`](../src/graph_ir/spec.rs)
and the [preset builders](../src/graph_ir/presets.rs). If the existing
operations, state layout and execution order fit, validate the spec and run
it with `LoadedGraph`. Qwen3.5 uses this route even with recurrent layers.
A new preset can reuse the existing generic backend and its session tests.

For a different schedule, follow [Glimmer](../src/graph_ir/glimmer_exec.rs)
through the [adapter](../src/graph_ir/engine.rs).

1. Declare the executor, state, batch scratch and snapshot together in
   `define_graph_backends!`. Keep the platform condition on the row, as
   Mistral does. Use the typed matches for shared operations. A mismatched
   state and snapshot must fail before copying any bytes.
2. Connect checkpoint construction in [loading.rs](../src/graph_ir/engine/loading.rs).
   Check both a direct checkpoint and a directory with an explicit graph.
   Keep the loaded context cap, maximum prefill chunk and eligibility for
   pipelined decode tied to the executor through `decode_limits()`. Glimmer requires its canonical
   layout for pipelining. Qwen4 and Mistral can require host work per step.
3. Account for persistent and transient buffers separately. Glimmer's
   `session_cost` charges global KV by capacity, local KV by allocated ring
   slots and assistant KV only for assisted loads. Test the fitted and
   resident cases before advertising batch widths. Implement
   `new_batch_scratch(ctx, capacity)` on the executor. The typed inventory
   calls it with the capped context size. Keep optional buffers with their
   owner, as Qwen4 does for DFlash2. Glimmer uses a fixed batch allocation
   and can ignore the size.

   Implement [`ExecutorMemory`](../src/graph_ir/engine/memory.rs) beside the
   executor. Report growth per token, session bytes including checkpoints,
   the configured limit, weight buffers and the actual KV label. Return
   the live expert cache to opt into slot and statistics reporting. Only
   opt into single-session admission if loading used that reservation.
   Override the default 256-token floor for fixed costs such as Gemma's
   sliding rings or Mistral's two recurrent copies and 4K KV.
   Implement [`DraftPolicy`](../src/graph_ir/engine/speculation.rs) even
   without a neural drafter. Declare copy capacity and sampled-copy support
   explicitly. Opt into trimming, calibration, serial ramp and zero-draft
   verification only when the executor implements that protocol. Supply
   `max_verify_block_drafts()` separately from total packed row capacity.
   Gemma also checks the end position against its sliding ring.

4. Trace one real request through [prefill](../src/graph_ir/engine/prefill.rs),
   [decode](../src/graph_ir/engine/decode.rs) and
   [speculation](../src/graph_ir/engine/speculation.rs). Check where inputs
   become ready and where the GPU signals completion. Qwen4 signals its
   scratch fence after sampling. Keep that ordering local to its path.
5. Exercise [session restore](../src/graph_ir/engine/session.rs) and
   [scheduling](../src/graph_ir/engine/scheduling.rs) before enabling
   persistence or parked batches. The server and benchmark both use the
   resulting `GraphModel` capabilities.

## Establish the checkpoint contract

Record the exact checkpoint revision, quantization, reference runtime and
tokenizer. Check dimensions, tensor layouts, attention schedule, special
tokens, normalization and output scaling at load time. Follow the reference
one token at a time with the same token IDs. Compare logits or log
probabilities as well as winners. A positive scale can leave the greedy
winner unchanged while altering sampled acceptance.

Check how the template ends a message and a turn. Glimmer uses a message
boundary between recipients, including reasoning, tool calls and replies.
Exercise escaped user text, stops, streaming and tool results separately.

## Choose existing operations by shape

| Operation | Starting point | Check before sharing |
|---|---|---|
| Mapped GGUF weights | `gguf::Mapped` | Block type, row stride, padded and real vocabulary |
| Short projections | `kernels::projection::ProjectionRows` | Input type, reduction for the workload, maximum rows per dispatch |
| Long prompt projections | `ProjectionRows::prepare` | Matrix unit availability, conversion scratch and fallback |
| Gated grouped-query attention | `kernels::gated_attention` | Head width, grouping, attention sink, relative bias and cache layout |
| Expert routing | `kernels::grouped_moe` and `experts::expert_cache` | Routed rows, expert residency and memory limits |
| Prefix persistence | `engine::PrefixVisitor` and `GlimmerGraphState` | Segment order, ring wrap, restore into a shorter prefix |

For mixed prompt projections, follow the calls to
[`ProjectionRows::project_large_with_scratch`](../src/kernels/projection.rs)
in GLM and DeepSeek. Handle small rows with the executor's exact reduction
first. Pass the remaining weights, input and conversion scratch together.
The planner checks quantization, layout, device support and scratch space.
It can convert the input once for a compatible group, then reuse the same
buffer across Q8, K-quant and BF16 groups in order.

Choose the fallback according to the kernels the executor actually calls.
GLM uses `MatrixUnitsGemmBx` because its BF16 path needs matrix units.
DeepSeek uses `AlwaysGemmBxWith` for its wider set of weights, including
F16. Keep adapter additions and output barriers in the executor. Run
`projection_large_with_scratch_mixed_m31_m32` across the Q8 cutoff and
compare against both single-weight calls and the CPU reference.

For Glimmer a six-row verification (one input and five drafts) fits one
eight-row Q4_K projection dispatch. Nine rows need a second dispatch.
Measure both sides of each crossover before choosing a default. Keep the
same reduction when a tail chunk is shorter. Test attention across a local
window wrap and a prefill chunk boundary. A parallel write must leave every
key needed by the earliest query intact. Include that extra storage and
temporary growth allocations in `MemoryPolicy`.

For 128-wide gated attention, start with
[the shared kernels](../src/kernels/gated_attention.rs). Inkling uses
the implicit sink and can fuse relative bias. [Glimmer](../src/kernels/gated_attention/glimmer.rs)
selects the sink-free specialization and checks that packed verification
preserves the decode reduction grid. Keep model-specific packing and
tree masks there. Test both sides of a chunk boundary before widening
a run.

### Reusing a projection fast path

For standard GGUF rows, pass the real weight sets and activation strides to
`kernels::glm53::gemv_sets`. Matrix and G16 paths get first choice. The
[remaining launch choices](../src/kernels/glm53/gemv_launch.rs) pair a
shader with its output rows and thread count. A Q8 group of six may share
two rows but cannot share four across a group boundary. DeepSeek requests
`gemv_sets_r2` explicitly for its 1024-column case. The shared selector
still checks the layout and falls back to ordinary paired loads when
shader Int8 is unavailable.

Check a new specialization at the last supported width and the first
unsupported width, with padded and grouped inputs. Compare against both
the CPU and the one-row path. Use the ignored `gemv_rows_timing` test
with `LILY_GLM53_ROWS=1,4` and a fixed `LILY_GLM53_REPEAT` for interleaved
trials, then check model-level output, acceptance and memory as described below.

## Feed prompts and restore sessions

Use `engine::prefill::chunks` for fixed-size prompt runs. The callback
advances the target and any assistant context before it returns. Only the
last run can produce the initial draw. The returned count is the exact
resumable prefix, including when cancellation happens before the first
submission. Validate token IDs and reserve capacity in the graph.
`with_lookahead` also lends the next slice so a paged embedding can stage
it while the GPU runs. Qwen4 keeps its adaptive scheduling loop for runs
whose sizes depend on earlier results.

For a circular cache, set `engine::cache::Ring` to the logical window and
the allocated slot count. `runs(pos)` visits the live rows oldest first.
Glimmer uses those runs as views and reads the same segments from disk.
Gemma uses `transfers` to pack a fixed-size allocation, leaving the unused
tail untouched. Before taking an earlier checkpoint, call `holds` with the
first position fed after restore and the maximum number of speculative
writes beyond the committed position. Include both target and draft rings.
Gemma tracks the furthest verified position so a rejected row only limits
historical snapshots until ordinary decoding catches up.

Use `engine::checkpoint` to record the file generation before mapping a GGUF
and check it again after loading. Include every sidecar and execution setting
that affects the stored values in the format tag, or disable persistence for
that configuration. Derive read sizes from the validated graph. For a
compressed prefix with ratio `r`, visit `tokens / r` complete rows and skip
`written / r - tokens / r` on restore. The last incomplete group belongs in
the recurrent snapshot. Compare the live layout with a snapshot at a short
prefix, a group boundary and after wrap. Exercise truncated and trailing
bytes too. See the GLM and DeepSeek session tests for small examples.

Use `copy_prefix` for contiguous elements of the same type, and
`host_copy_at` for strided layouts such as Qwen36's per-head KV. Both
require idle host-visible storage. For a group of device copies, pass
source and destination pairs in submission order to `blit_tensors`.
The graph remains responsible for synchronization and for deciding which
state must be restored after a rejection.

## Batch independent sessions

Use `engine::rows::Layout` to pass one sequence or independent sessions
through the same graph. Run projections and the output head on all rows.
Use `ProjectionRows::prepare` once per shared input and `project` for
each group of independent outputs. Choose the `GemvMode` for the workload
at load or graph selection time. Keep it fixed through decode, verification
and short tails. For example, Glimmer selects `WideVerify` when DFlash2 is
loaded. During short runs the planner gathers matching weight types,
column counts and row strides into dispatches of up to four outputs.
During prefill the GEMMs can share one BF16 conversion. Keep the output
barrier in the graph after the last independent dispatch.

Use `compatible_groups` directly for wider specialized kernels such as
Inkling's eight-output BF16 projection. Keep fused kernels with their own
input layouts (Gemma's quantized activations, Qwen's K-split GEMVs)
ahead of the general path. Checkpoint validation must still require equal
types for weights read together by an indivisible kernel such as routed
expert gate/up.

Use `layout.runs()` at each operation that reads or changes session state.
Pass the run's state, `run.packed(tensor, width)` and the explicit run
length to the kernel. At offset zero the binding covers the original
allocation, which can be larger than the live rows. See Glimmer's local
and global attention and Qwen3.5/3.6's recurrent updates. For a ring with
a fixed write limit, use `layout.chunks(limit)` as in Gemma 4 and Inkling 2.
Index the packed tensor with `run.offset` and add only the returned
within-run offset to the session position. For sparse attention, decide
which keys to select per run. GLM 5.3 and DeepSeek V4 share query
projections across rows even when only one session needs the indexer.

Advertise `Scheduling::max_batch_rows` only on loads that can resume
single-session decode immediately after a batch. Budget sampler slots
with `resize_session_slots`. Implement `rows::BatchScratch` with the
verification buffers and a sampler per persistent slot. For a graph that
only needs input IDs, implement `rows::DeviceGraph` and include
`rows::device_batch!();` in its `Scheduling` implementation. Every token
lookup must use the supplied `ids`, including auxiliary embeddings.
Provide two distinct U32 buffers that can each hold a whole batch.
The first pass reads the token buffer and writes the draw buffer.
Each queued pass exchanges their roles and samples by slot.

Use `note_input` for host history that can be recorded after submission.
The supplied position is the one the token occupied. Leave GPU buffers
untouched there. For a graph that needs late host inputs or work after
sampling, use `rows::submit`, `rows::sample` and `batch::park` as Qwen4
does. Issue the wait at the first dependency on the staged inputs.

To batch with a drafter, update its caches at each step, even when the
target advances without proposing. Include any independent growth limit in
`DecodeStateApi::capacity` before allowing parked submissions. Override
`advance_batch` when the head advances differently from plain solo decode.
Use `supports_speculation_turns` only when a sampler swap also preserves
the next proposals and their probability distributions. Test with
`engine::rows::tests::compare_assisted` and supply a fingerprint of live
assistant state. The test compares that state after a parked chain and
resumes verification after other requests have used the same scratch.

To verify predictions for several requests together, advertise the
**total** safe row count through `Scheduling::max_verify_batch_rows`.
Cap each run separately with `max_verify_block_drafts` if replay space is
limited. Reserve any extra buffers in `resize_session_slots` so admission
includes their cost. If attention scratch constrains the width at long
contexts, override `verify_rows_at`. It receives an upper bound on the
exclusive key end for this pass. Check the actual bound in `verify_batch`
for direct callers. A `Layout::Blocks` run includes the pending input and
can have zero proposals. Use the packed offset for scratch and the
request's own position for caches. Preserve serial reductions even when
the packed width would select a different kernel.

Use `rows::verify` for target draws and call `rows::finish_block` inside
`finish_verify_block` for penalty rollback and position advance. Restore
the last retained hidden state, recurrent state and any assistant state
before scratch is reused. Include speculative writes when checking which
ring snapshots remain valid. Run `rows::tests::compare_blocks` to check
unequal histories, reordered sampler slots, partial acceptance, penalty
counts and the next step's logits against independent streams. Cover
both base and assisted loads before enabling both. For loads supporting
eight packed rows, `rows::tests::compare_four_blocks` exercises all four
slots after reservation, including an uneven seven-row pass.

Use `engine::rows::tests::compare` to compare every logit, draw and penalty
histogram with serial streams as a batch grows, shrinks and reorders.
Its queued chain checks each draw and the final logits and penalties
after draining. The Glimmer ring test uses generated weights. Set the
relevant checkpoint variable (`LILY_QWEN36_GGUF`, `LILY_GLIMMER_GGUF`, `LILY_GEMMA4_GGUF`,
`LILY_INKLING2_GGUF`, `LILY_GLM53_GGUF`, `LILY_DS4_GGUF`, `LILY_MISTRAL5_DIR`
or `LILY_MODEL_DIR_FLASH`) for the remaining tests. Nano fills real prompts
across the sparse boundary. Inkling 2 also checks populated histories
across physical wrap and compares logits at cache growth and rewind.
Use a resident load to exercise short local rings. A fitted GGUF keeps
full rings and still tests global growth. Qwen4 compares parked and
ordinary batches at the same width, including the draft caches. Run
each in a separate process on a machine with enough memory for a
resident load.

```sh
cargo test --release --locked --lib -- --ignored --test-threads=1 glimmer_batch_matches_serial_at_ring_wrap
cargo test --release --locked --lib -- --ignored --test-threads=1 continuous_batch_matches_serial_logits_and_draws
cargo test --release --locked --lib -- --ignored --test-threads=1 glimmer_published_batch_matches_serial
cargo test --release --locked --lib -- --ignored --test-threads=1 gemma4_batch_matches_serial
cargo test --release --locked --lib -- --ignored --test-threads=1 inkling2_batch_matches_serial
cargo test --release --locked --lib -- --ignored --test-threads=1 inkling2_batch_wraps_with_prefilled_history
cargo test --release --locked --lib -- --ignored --test-threads=1 inkling2_grown_session_replays_exact_logits
cargo test --release --locked --lib -- --ignored --test-threads=1 glm53_batch_matches_serial
cargo test --release --locked --lib -- --ignored --test-threads=1 deepseek4_batch_matches_serial
cargo test --release --locked --lib -- --ignored --test-threads=1 nano_batch_matches_serial
cargo test --release --locked --lib -- --ignored --test-threads=1 qwen4_parked_rows_keep_their_samplers
```

Use `lily-bench --batch-rows 2` and `--batch-rows 4` with the same prompt
length and decode steps as a single-session control. Report aggregate and
per-request throughput separately.

For a resident Qwen4 target with DFlash2, run the packed checkpoint test
with `LILY_MODEL_DIR_FLASH` and `LILY_DFLASH2` set to their directories.
Two sessions of different lengths each stop after their pending input.
The next turn reuses the same scratch. Both scheduling entry points must
produce identical proposals and target draws with the full budget. Run
with cost pruning on for two repeating sequences, then off for two
irregular sequences that must fill every draft slot.

```sh
for gate in 1 0; do
  LILY_DRAFT_GATE=$gate LILY_BATCH_DFLASH2=1 LILY_DFLASH2_HYBRID=0 \
    cargo test --profile release-test --locked --test test_engine_conformance \
    -- --ignored --test-threads=1 --exact qwen4_packed_draft_replay || exit 1
done
```

## Connect an assistant

1. Validate the assistant against `DFlash2TargetInfo`. Identify the exact
   residual taps and whether the assistant consumes normalized embeddings.
   Glimmer consumes raw embeddings and completed layer outputs. Inkling
   normalizes its embeddings first.
2. Materialize context keys and values as the target advances. Use
   `DFlash2Config::attn_block_len` to distinguish causal prefixes from a
   bidirectional block that needs every mask slot. The verification cap can
   be smaller than the block.
3. Use `encode_draft_block_body` and `encode_draft_block_tail` around the
   target's output projection. Keep position selection, barriers and queue
   dependencies with the graph. If the draft can select its own anchor
   using `kernels::spec::spec_accept`, encode it behind the verifier and
   use `engine::proposals::queue_draft`. Keep the verifier draws readable
   until the host consumes them. Check that all possible accepted lengths
   use the same reduction order. See `GlimmerGraphExec::verify` for the
   fallback when a block crosses an attention split boundary.
4. After completion, use `engine::proposals::Proposals::new` when the first token is a
   proposal, or `after_anchor` when slot zero is the input. Confidence always
   starts at zero. Pass `None` for an ungated run. Otherwise set
   `VerifyCost` from the measured first and marginal costs relative to one
   target row. `VerifyCost::DEFAULT` is a fallback calibrated on Qwen4.
5. Use `stage` to remember exactly which proposals own the sampled
   distributions, or `read` if the graph already tracks them. Check early
   stops, rejected rows, penalty counts and external copy proposals.
   Use `VerifySampling` and `spec_control::kept_rows` for the common parts.

For chained MTP, `Proposals::stage_chain` passes the live token IDs and
scores to the model's selection function. Qwen36 gates on cumulative
probability. GLM also checks the probability of each later slot. Both keep
the complete sampled chain. Models using the narrow Qwen draft head can
store `engine::draft_vocab::DraftVocab` with each session and checkpoint.

## Register and exercise the backend

For a new family, add one row to `generation_backends!` in [the registry](../src/registry.rs).
Include any platform condition, a module identifier, the shared `GraphModel` type, the
checkpoint environment variable, whether the base checkpoint must support
disk restore, and a pattern covering all architecture aliases. The row
generates both conformance cases. Capabilities of a loaded model still come
from `Capabilities::of`. For a standard GGUF, extend
`gguf_preset_spec` and `gguf_stop_ids` in the adapter using the checkpoint
configuration and tokenizer. Check `checkpoint_model_type` for direct files
and `has_builtin_graph_dir` for directories that bypass auto-wiring. The server
reads the context limit from the architecture key. Qwen4 converts its
different GGUF schema before registry dispatch. Check the ID exposed by
`served_id` and the options accepted by `ensure_loop_sidecar_supported`.
Directory aliases and GGUF metadata can differ even for the same family.

For a Linux Glimmer checkpoint, after setting `LILY_GLIMMER_GGUF` and
`LILY_DFLASH2`, run the following on a machine with sufficient memory.

```sh
cargo test --locked --lib glimmer
cargo test --locked --lib engine::
cargo test --locked --test test_engine_conformance -- \
  --ignored --test-threads=1 glimmer::
```

The base case requires disk restore. The assisted case exercises seeded
replay and rollback. See [the matrix](../tools/README.md#benchengine_matrixpy)
for interleaved release comparisons. Separate prefill from decode and test
both predictable and low-acceptance inputs. A synthetic benchmark cannot
establish a universal draft depth.
