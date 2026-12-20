# Gemma 4 & MedGemma 2

lily serves Gemma 4 and MedGemma 2 models from published GGUF files on the
Linux/Vulkan backend:

- **Gemma 4 26B-A4B / MedGemma 2 26B-A4B** (`25.2B` total, `3.8B` active: 30
  layers, 128 routed experts top 8 plus dense MLP, 256K context, optional
  `gemma4v` vision tower with `head_dim=72`, post-pool `v.std_bias`/`v.std_scale`,
  and non-causal SWA attention over image spans).
- **MedGemma 2 E4B / Gemma 4 E4B** (dense 42 layers, Per-Layer Embeddings with
  `ple_dim=256`, 18 trailing shared-KV layers over 24 KV-owning layers, 128K
  context, optional `gemma4v` vision tower with `head_dim=64` + `gemma4a`
  Conformer audio tower).
- **Gemma 4 E2B** (served as `gemma-4-e2b`; dense 35 layers, Per-Layer
  Embeddings with `ple_dim=256`, 20 trailing shared-KV layers over 15
  KV-owning layers, one KV head, 128K context). Its `feed_forward_length` is a list, one MLP width a layer:
  6144 in the KV-owning layers, 12288 in the shared-KV ones. Text only so
  far: on unsloth's Q4_K_M, against llama.cpp on the same file and tokens
  (600 tokens of human text continued in a model turn), mean NLL 3.025
  (llama.cpp 3.024), KL divergence 0.011, 95% top-1 agreement (M5,
  2026-12-13); the vision and audio towers are not checked.

The implementation follows llama.cpp's (MIT, credited in `NOTICE`), which is
also the reference lily's results are checked against.

## Files for 16 GB and 32 GB machines

The GPU gets at most `heap_memory_percent` (0.84) of the machine's memory
and the desktop needs some, so lily keeps everything it allocates under
11 GB on a 16 GB machine and under 24 GB on a 32 GB one.

| machine | file (huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | GB | context |
|---|---|---|---|
| 16 GB | `gemma-4-26B-A4B-it-UD-IQ2_M.gguf` | 10.01 | 22.7K (7.9K with the draft model) |
| 32 GB | `gemma-4-26B-A4B-it-UD-Q5_K_M.gguf` | 21.15 | 45K |

The contexts are what `--memory-limit-gb` fits with the flags below.

The routed experts' down projections are 704 values wide, not a multiple of
256, so no file stores them as K-quants: the 2-bit files keep them at 4 bits
(IQ4_NL) and put the low bits in the gate/up experts. Measured with
llama.cpp on the same chat-shaped text (KL divergence from the Q8_0 file,
per token): UD-IQ2_M 0.158 on model-written answers and 0.298 on human text
continued in a chat turn, against 0.220/0.352 for bartowski's IQ2_S and
0.324/0.484 for IQ2_XXS; UD-Q5_K_M 0.0036/0.017. The Q8_0 file (26.8 GB)
does not fit 24 GB, nor does UD-Q6_K at 32K.

Block types: dense projections and embeddings accept `Q8_0`, `Q6_K`, `Q5_K`,
`Q4_K`, `Q5_0`, `Q5_1`, `Q4_0`, `Q4_1`, `IQ4_NL`, `IQ4_XS`, `F16`, and `BF16`;
routed experts additionally accept `IQ2_XXS`, `IQ2_S`, `Q4_K`, `Q5_K`, `Q6_K`,
`Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `Q4_0`, `F16`, and `BF16` (covering Unsloth
UD quants as well as standard `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `Q8_0` files).
Companion multimodal projectors (`mmproj-*.gguf` with `gemma4v` vision and/or
`gemma4a` audio towers) are auto-discovered beside the model GGUF or passed
explicitly with `--mmproj <PATH>` (disabled with `--vision off`).

## Running it

```sh
# 16 GB: everything under 11.0 GB, a 22.7K-token context
lily --model ~/models/gemma-4-26B-A4B-it-UD-IQ2_M.gguf --memory-limit-gb 10.2 \
    --mtp-drafts 0 --checkpoints-per-session 1 --decode-checkpoint-tokens 0 \
    --pin-weights off
# 16 GB with ggml-org's Q4_0 draft model beside the file: a 7.9K-token
# context, faster on code and English (below)
lily --model ~/models/gemma-4-26B-A4B-it-UD-IQ2_M.gguf --memory-limit-gb 10.2 \
    --mtp-drafts 2 --checkpoints-per-session 1 --decode-checkpoint-tokens 0 \
    --pin-weights off
# 32 GB: under 23.6 GB, a 45K-token context, two drafts a step
lily --model ~/models/gemma-4-26B-A4B-it-UD-Q5_K_M.gguf --memory-limit-gb 22 \
    --mtp-drafts 2 --decode-checkpoint-tokens 0 --pin-weights off
```

Run with `hk_host_memory_read_only=true hk_host_memory_import_read_only=true`:
the weights are mapped read-only from the page cache. On Linux Vulkan without
G16 kernels (`!ctx.g16()`), `LILY_GEMMA4_MOE_GU_IQ2_R` selects the output rows
per subgroup (`1`, `2`, or `4`; default `2`) for the bit-exact IQ2_XXS routed
expert gate/up kernel, and `LILY_GEMMA4_MOE_DOWN_IQ4_R` selects the output rows
per subgroup (`1`, `2`, or `4`; auto default on matrix-unit GPUs: `1` at `m=1`,
`2` for `m=2..=7`, `4` for `m>=8`; `1` elsewhere) for the bit-exact IQ4_NL
routed expert down kernel.

- `--memory-limit-gb` (GiB): when omitted on 16–32 GB machines, lily derives
  an automatic memory limit from physical RAM, live `MemAvailable`, Vulkan
  working set, and any `aurora` DRM cap. For MoE checkpoints (`26B-A4B`) whose
  routed experts do not fit alongside weights, scratch, and a minimum 4K
  session, 2-tensor GGUF SSD expert streaming engages automatically (with
  `POSIX_FADV_RANDOM` + `POSIX_FADV_DONTNEED` on tight-RAM Linux laptops;
  override via `LILY_EXPERT_NOCACHE=0|1` or `--expert-slots` /
  `LILY_EXPERT_SLOTS`). On Linux machines without GPU matrix units exposing
  ABI v3 ANE (`/dev/accel/accel*`), dense shared GeGLU + attention prefill
  offload (`src/gemma4/ane_prefill.rs`) is supported via `LILY_ANE_PREFILL`
  and skipped automatically when SSD expert residency is below 75% so ANE
  does not evict decode expert slots. At load lily measures the weights and the
  scratch and fits the longest context whose session at its largest (the
  caches at the full context, the session's snapshots, growth) fits the
  rest; the server caps `--max-seq` there, answers a longer prompt with a
  400, keeps that session's room free in its cache and serves one request
  at a time. It also picks the prompt run (1024, 512 or 256 tokens; the
  scratch grows about 0.3 MB a run token, and longer runs prefill faster):
  the longest that still fits 32K tokens of context, or as many as
  256-token runs fit when that is less (the 16 GB tier keeps 256, the
  32 GB one takes 1024). Without a limit runs are 1024 tokens. Gemma's
  snapshots are large (the sliding-window layers' last
  1024 positions: 0.21 GB each), so the tiers keep fewer of them:
  `--checkpoints-per-session` (prompt-end checkpoints, 3 by default) and
  `--decode-checkpoint-tokens 0` (no checkpoints inside answers, 4 by
  default). With the defaults the same limit fits 12K tokens on 32 GB,
  and the 16 GB one refuses to load (less than 4K tokens).
- `--mtp-drafts N` (N <= 3): speculative decoding with Gemma's draft model,
  the `gemma4-assistant` GGUF lily looks for beside the model
  (`mtp-gemma-4-26B-A4B-it.gguf` from the same repository, Q8_0, 0.45 GB, or
  ggml-org's `mtp-gemma-4-26B-A4B-it-Q4_0.gguf`, 0.24 GB; for E4B,
  `mtp-gemma-4-E4B-it.gguf`, Q8_0, 0.08 GB). A draft model may have fewer
  query heads than the target as long as each K/V head it reads gets an even
  number of them (E4B's has 4 over the target's 2; the target has 8). Beside
  E4B Q4_K_M, the default two drafts made served greedy decode 32.8% faster
  on a MacBook Air M5 (37.6 to 49.9 tok/s, the geometric mean of seven
  requests; three drafts: 30.9%; 2026-12-12). Drafts are greedy
  and proposed while the draft model's probability of them is at least 0.3;
  the verify pass draws under the request's sampler. The default is on;
  on 16 GB the Q4_0 draft model costs 15K tokens of context (22.7K to 7.9K),
  so both configurations are listed above.
- Reasoning: `chat_template_kwargs: {"enable_thinking": true}` makes the
  model think in its `<|channel>thought ... <channel|>` block, returned as
  `reasoning_content`. Tool calls (`<|tool_call>call:name{...}<tool_call|>`)
  come back as OpenAI tool calls, and tool results go back through the
  template.

Memory with the two configurations above (lily's allocation counter; the
load's fit, printed at start): on 16 GB, 10.1 GB of weights and scratch and
at most 0.82 GB for the request's session (its caches at the full 22.7K
context, its checkpoint, the layer its growth holds twice), which is the
10.95 GB limit. On 32 GB, 22.0 GB of weights, the draft model and scratch
(1024-token prompt runs) and at most 1.58 GB for the session (45K tokens,
three checkpoints), the 23.6 GB limit. A request drops the checkpoints its
release would drop before it takes a new one, so a session never holds
more than the store keeps. A session holds the 5 global layers' K/V for
its whole context (12.8 KB a token) and a ring of the last 1024 + 256
positions for the 25 sliding-window layers (0.26 GB); a checkpoint keeps
the rings' last 1024 positions (0.21 GB). In the global layers V is the K
projection (rmsnorm(k)) and K is rope(V k_norm) turning only the first 64
of 256 pairs, so their K caches keep only those pairs' values and
attention takes the rest from V (times k_norm).

## What runs

`src/gemma4/`: `config` (the GGUF metadata, checked), `model` (weights mapped
from the file, caches, the forward pass), `draft` (the draft model),
`engine` (the engine interface), `tokenizer` (the tokenizers JSON and
template from the GGUF). Kernels: `src/kernels/gemma4.rs`,
`vulkan/gemma4.comp` and `gemma4_gemm.comp`; the projections use the GGUF
GEMV and GEMM of `kernels/glm53` with Gemma's block types added.

A decode step is one pass: GGUF GEMVs for the projections, per-head norms
and RoPE with the K/V store, attention over 256-key chunks (two query heads
a subgroup, four keys a step), the router, the routed experts (a subgroup a
row), and row kernels that fuse the norms around each sublayer. In a MoE checkpoint
whose projections are Q5_K, on a GPU outside the G16 kernel set (M1 to M4,
G13 to G16, keep `gemv_g16.comp`), the projections of a step or a verify
pass of up to eight rows take their activations as int8 (`gemma4_q8x.comp`)
and multiply in integers, two byte products a 32-bit multiply: the same
results bit for bit as a multiply a byte, its three-row dispatches (the
verify pass of two drafts) in 30% less time and served decode with two
drafts 6.8% faster (geometric mean of seven requests, 55.2 to 59.0 tok/s;
8.9% with a fixed draft depth; UD-IQ2_M on a MacBook Air M5, 2026-12-12). A prompt
runs in passes of up to 1024 rows: bfloat-input GEMMs on the matrix units,
the routed experts grouped by expert on the matrix units, and flash
attention on the matrix units (`gemma4_attn.comp`: 16 rows of a KV head's
query heads a threadgroup, f16 operands, f32 sums), 256 rows at a time.

`lily-gemma4` is the bring-up tool: `score` (teacher-forced NLL of token-id
cases, comparable with `tools/reference/gemma4/llama_score.c` on the same
file), `chat`, `bench`, `spec`, `state-check`, `mem`, `fit` (the context a
`--memory-limit-gb` fits).

## Quality and speed (M5 Max, 2026-11-15)

Against llama.cpp on the same file and tokens, per-token mean NLL:
UD-Q5_K_M 0.164 (llama.cpp 0.164) on model-written chat answers, 2.955
(2.956) on human text continued in a chat turn; UD-IQ2_M 0.330 (0.334) and
2.918 (2.927). The KL divergence from llama.cpp to lily on the same weights
is 0.0018 / 0.010 on UD-Q5_K_M, about half of what Q8_0 to UD-Q5_K_M costs
(0.0036 / 0.017), and 0.0077 / 0.026 on UD-IQ2_M, 5% and 9% of what Q8_0 to
UD-IQ2_M costs (0.158 / 0.298). llama.cpp's CPU path quantizes the
activations to 8 bits; lily keeps them f32.

`lily-gemma4 bench` (greedy, English text, 1024-token prompt runs) and
`spec` (2 drafts, greedy, 256 tokens), Mesa `mesa-night`:

| | UD-IQ2_M | UD-Q5_K_M |
|---|---|---|
| prefill 1K / 4K / 16K tokens | 3920 / 3750 / 3310 tok/s | 3560 / 3440 / 3060 tok/s |
| prefill 31K | | 2710 tok/s |
| decode, plain (1K / 4K / 16K context) | 8.3 / 8.5 / 9.3 ms a step | 9.8 / 9.9 / 10.9 ms |
| decode, 2 drafts (code, prose, Italian) | 153, 133, 112 tok/s (Q4_0 draft) | 164, 134, 122 tok/s |

Served (the standard five requests, 400-token answers): the 16 GB
configuration decodes at 124 tok/s (116 after the 4.9K-token prompt, which
prefills at 2520 tok/s); the 32 GB one at 140 to 164 tok/s with 66 to 84% of
the drafts accepted, its 4.9K-token prompt at 3270 tok/s.

## MedGemma 2 Benchmarks (Linux Vulkan)

Measured with `lily-gemma4 bench --n 128 --runs 2`, `lily-gemma4 mem --ctx 8192 --checkpoints 1`,
and `lily` HTTP serving (`--mtp-drafts 0`):

| Metric | MedGemma 2 E4B (`Q4_K_M` + `mmproj Q8_0`) | MedGemma 2 26B-A4B (`Q4_K_M` + `mmproj Q8_0`) |
|---|---|---|
| Memory (8K ctx, 1 ckpt, text / +mmproj) | 6.23 / 6.80 GB | 17.22 / 18.23 GB |
| Prefill 1K / 4K / 16K tokens | 2421 / 2328 / 1969 tok/s | 2468 / 2340 / 1956 tok/s |
| Decode, plain (1K / 4K / 16K ctx) | 63.3 / 62.3 / 57.2 tok/s (15.4 / 15.8 / 17.2 ms) | 65.3 / 63.9 / 59.4 tok/s (15.1 / 15.4 / 16.5 ms) |
| Vision tower: 256×256 (81 tok) / 1024×1024 (441 tok) | 33.6 ms / 144.5 ms | 70.0 ms / 359.7 ms |
| Audio tower: 4s (88 tok) / 15s (375 tok) | 13.3 ms / 16.8 ms | — (vision-only mmproj) |
| HTTP decode (post-image/audio) | 66.1–66.7 tok/s | 67.9–70.1 tok/s |
| KL divergence vs `llama.cpp` (`llama_score`) | 0.00062 (100% top-1) | 0.00538 (100% top-1) |

- Multimodal (`/v1/chat/completions` and `lily-gemma4 chat --image ... --audio ...`):
  when a companion `mmproj` GGUF is present (or passed via `--mmproj`), `lily`
  accepts OpenAI `image_url` / `input_image` data URIs (`gemma4v` dynamic
  resolution, 70–1120 soft tokens) and, on E4B checkpoints with an audio tower,
  `input_audio` / `audio_url` payloads (`gemma4a` 16 kHz log-mel Conformer,
  30s chunking). On 26B-A4B, sliding-window layers run non-causal attention
  within each image span while global layers remain causal; E4B and audio spans
  remain causal and zero per-layer embedding token IDs on soft-token rows.

Resident models without a memory limit or expert cache batch up to four
requests during decode, including loads with the companion. Each request
has its own KV cache and last hidden state. Shared verification restores
the hidden vector at each request's last retained input so the companion
can continue after a rejection. See [batching](server.md#batching).

On ordinary shared steps, attention rotates and stores the rows together, then
splits the keys into disjoint regions of the existing partial buffer.
Adjacent rows with the same chunk count share a combine dispatch.
`grouped_gemma_attention_matches_serial` checks the resulting heads and
int8 projection inputs for unequal histories and wrapped sliding windows.
Use `--mtp-drafts 0` to leave the companion unloaded
or `--max-batch 1` to serve one request at a time.

Metal kernels and video input remain unsupported.
