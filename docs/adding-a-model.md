# Adding a generation model

The [engine contracts](architecture.md#adding-a-generation-model) separate
the model graph from serving. [Glimmer](glimmer.md) is a dense Vulkan
example with a sliding cache, full attention and an optional assistant.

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
| Short projections | `kernels::projection::gemv_sets_chunked` | Input type, compatible weights, maximum rows per dispatch |
| Long prompt projections | `glimmer::graph` | Matrix unit availability, conversion scratch and fallback |
| Gated grouped-query attention | `kernels::inkling2::glimmer_attention` | Head width, grouping, attention sink, relative bias and cache layout |
| Expert routing | `kernels::grouped_moe` and `experts::expert_cache` | Routed rows, expert residency and memory limits |
| Prefix persistence | `engine::PrefixVisitor` and `glimmer::cache` | Segment order, ring wrap, restore into a shorter prefix |

For Glimmer a six-row verification (one input and five drafts) fits one
eight-row Q4_K projection dispatch. Nine rows need a second dispatch.
Measure both sides of each crossover before choosing a default. Keep the
same reduction when a tail chunk is shorter. Test attention across a local
window wrap and a prefill chunk boundary. A parallel write must leave every
key needed by the earliest query intact. Include that extra storage and
temporary growth allocations in `MemoryPolicy`.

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
   dependencies with the graph. See `qwen4exp::spec` for GPU selection of
   the next anchor and `glimmer::spec` for host selection.
4. After completion, use `dflash2::Proposals::new` when the first token is a
   proposal, or `after_anchor` when slot zero is the input. Confidence always
   starts at zero. Pass `None` for an ungated run. Otherwise set
   `VerifyCost` from the measured first and marginal costs relative to one
   target row. `VerifyCost::DEFAULT` is a fallback calibrated on Qwen4.
5. Use `stage` to remember exactly which proposals own the sampled
   distributions, or `read` if the graph already tracks them. Check early
   stops, rejected rows, penalty counts and external copy proposals.
   Use `VerifySampling` and `spec_control::kept_rows` for the common parts.

## Register and exercise the backend

Add one row to `generation_backends!` in [the registry](../src/registry.rs).
Include any platform condition, a module identifier, the Rust type, the
checkpoint environment variable, whether the base checkpoint must support
disk restore, and a pattern covering all architecture aliases. The row
generates both conformance cases. Capabilities of a loaded model still come
from `Capabilities::of`.

For a Linux Glimmer checkpoint, after setting `LILY_GLIMMER_GGUF` and
`LILY_DFLASH2`, run the following on a machine with sufficient memory.

```sh
cargo test --locked --lib glimmer
cargo test --locked --lib dflash2::proposals
cargo test --locked --test test_engine_conformance -- \
  --ignored --test-threads=1 glimmer::
```

The base case requires disk restore. The assisted case exercises seeded
replay and rollback. See [the matrix](../tools/README.md#benchengine_matrixpy)
for interleaved release comparisons. Separate prefill from decode and test
both predictable and low-acceptance inputs. A synthetic benchmark cannot
establish a universal draft depth.
