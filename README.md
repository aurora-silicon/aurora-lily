# lily on Linux

Fast local inference of mixture-of-experts, hybrid language models, and
multimodal embedding models on Apple Silicon running Linux. lily is a compact
inference server with hand-written GPU kernels; this fork runs it on Linux
through Vulkan (Mesa's Borealis driver) on machines ranging from a
16 GB laptop to a 128 GB workstation. The server is OpenAI-compatible
(`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`,
tools, `reasoning_content`, streaming) and is used daily as a coding-agent
backend.

For offline transcription, speaker labels, word times and translation, see
[Nemotron 3.5 Transcribe](docs/nemotron-transcribe.md). Its dedicated server
accepts multipart audio and chat requests with `input_audio`.

| Memory | Model                        | Weights                              | Speculative drafts            |
|--------|------------------------------|--------------------------------------|-------------------------------|
| 16 GB  | Mistral-Multimodal-Embed-1B  | HF BF16 safetensors (1.07–2.60 GB)   | – (embeddings: text/img/vid)  |
| 16 GB  | Qwen3.5-4B / 9B              | Q4_K conversion below                | embedded MTP head             |
| 16 GB  | Gemma 4 26B-A4B    | unsloth's UD-IQ2_M GGUF              | optional: Gemma's draft model |
| 16 GB  | Inkling 2 Mini     | unsloth's UD-Q2_K_XL / UD-IQ2_XXS    | optional: DSpark (Q8_0)       |
| 16 GB  | Qwen4-35B-A3B      | unsloth's UD-IQ1_M GGUF              | its MTP head                  |
| 32 GB  | [Muse Glimmer 1.5 30B](docs/glimmer.md) | Meta INT4 Q4_K GGUF (text) | optional DFlash2 assistant |
| 32 GB  | Qwen3.6-35B-A3B    | ggml-org's Q4_K_M GGUF               | its MTP head                  |
| 32 GB  | Qwen4-35B-A3B      | unsloth's UD-IQ4_NL GGUF             | its MTP head                  |
| 32 GB  | Gemma 4 26B-A4B    | unsloth's UD-Q5_K_M GGUF             | Gemma's draft model           |
| 32 GB  | Inkling 2 Mini     | ggml-org's IQ4_NL / unsloth UD-Q4_K_XL | DSpark (Q8_0)               |
| 32 GB  | Agnes 3.0 Flash    | lily's q4_k conversion               | its MTP head                  |
| 64 GB  | Qwen3.6-35B-A3B    | ggml-org's Q8_0 GGUF                 | its MTP head                  |
| 64 GB  | Qwen4-35B-A3B      | unsloth's UD-Q6_K_XL GGUF            | its MTP head                  |
| 64 GB  | Inkling 2 Mini     | ggml-org's Q8_0 GGUF                 | DSpark (Q8_0 / BF16)          |
| 64 GB  | Qwen3.8-Flash-Next | antirez's Q2 GGUF                    | its MTP head                  |
| 64 GB  | Agnes 3.0 Flash    | lily's q8_0 conversion               | its MTP head                  |
| 128 GB | [Mistral 5 Nano Preview](docs/mistral5.md) | original NemoChonk 95B BF16 + MXFP4 | automatic matrix + ANE prefill and native MTP when supported (resident, text only) |
| 128 GB | Qwen3.8-Flash-Next | lily's 4-bit conversions (q4-xl, q4) | its MTP head                  |
| 128 GB | Qwen4-35B-A3B      | unsloth's UD-Q8_K_XL GGUF            | its MTP head                  |
| 128 GB | Inkling 2 Mini     | ggml-org's BF16 GGUF                 | DSpark (BF16)                 |
| 128 GB | GLM 5.3 Flash      | antirez's Q2 GGUF                    | its MTP block                 |
| 128 GB | DeepSeek V4 Flash  | antirez's Q2 GGUF                    | DSpark                        |

For rows marked as conversions, use the model's quantization recipe.
The other GGUFs load as published. On the smaller
machines `--memory-limit-gb` keeps everything lily allocates on the GPU
(weights, scratch and the active session) within the budget the machine
leaves the GPU, and fits the longest context that budget allows.

## Hardware

- **M5 family** (GPUs with matrix units): every model above. Developed and
  measured on a 16-inch M5 Max MacBook Pro with 128 GB. The base M5 and M5
  Pro use the same kernels; their GPUs and memory bandwidth are smaller, so
  expect lower numbers than the tables below.
- **M4 family** (no matrix units): Qwen3.5-4B and 9B run with embedded MTP
  heads. Gemma 4 and Inkling 2 Mini run with tiled GEMMs and decode kernels
  tuned for the M4's GPU (Inkling 2 Mini also runs its DSpark speculative
  drafter on the GPU, [docs/inkling2.md](docs/inkling2.md)).
  Mistral-Multimodal-Embed-1B runs with universal GPU kernels plus automatic
  H16 ANE offload ([docs/mistral-embed.md](docs/mistral-embed.md)). Agnes 3.0 Flash
  has a path without matrix units too, verified on another GPU without them
  but not yet measured on an M4 ([docs/agnes3.md](docs/agnes3.md)).
  Qwen4-35B-A3B runs on non-matrix-unit GPUs with tuned FP16-FMA prefill GEMMs,
  8-lanes/row decode GEMVs, exact-F32 grouped verify MoE, automatic H16 ANE
  `int8` prefill offload via `dma-buf` + `SYNC_FD`, and automatic GGUF
  SSD expert streaming ([docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md)),
  serving full 40-layer `UD-IQ1_M` with MTP drafting on a 16 GB M4 Air even
  alongside an active desktop session.
  The other models' kernels need matrix units and are refused on these GPUs.
  Mesa offers the M4 8 x 8 cooperative matrices, which run on the same ALUs
  as its FMAs; lily's matrix kernels need the M5's 16 x 16 ones, so the M4
  keeps the tiled GEMM path.
- **M1 to M3 families** (no matrix units either): these take the same path
  as the M4, selected the same way, so the same models are offered and the others
  are refused. Measured on a 16-inch M1 Max (64 GB, Linux, Mesa
  Borealis) with Gemma 4 UD-IQ2_M (about 42 tokens/s decode and about
  300 tokens/s prefill on a 4 452-token prompt, loaded in 4.9 s,
  [#38](https://github.com/aurora-silicon/aurora-lily/issues/38)) and on a
  16 GB M1 MacBook Air (J313) with Qwen4-35B-A3B `UD-IQ1_M` (66–94 tok/s
  prefill, 14.1 tok/s plain / 17.4 tok/s drafted decode on stock 50% Vulkan
  heap with zero flags; 15.4–17.1 tok/s live server with `--mtp-drafts 2`;
  [docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md)) and
  Mistral-Multimodal-Embed-1B ([docs/mistral-embed.md](docs/mistral-embed.md)).
  Other models and flags on these GPUs are untested.

## Speed

Benchmarks are organized by Apple Silicon machine (M5 Max, M4 Air, M1), with
language models and multimodal embeddings separated under each machine.

### M5 Max (128 GB)

#### Chat / language models

The server as each configuration runs it (the commands below), on five chat requests, greedy, 400
generated tokens each: four short coding-agent questions (40–90 prompt tokens) and one long-context
request (a 14 000-character source file to summarize, 4 200–4 900 prompt tokens). Tokens per second,
measured 2026-12-01 on `main` (`73a8ab3`) with Linux `7.3.0-daily2+` and Mesa Borealis
(`26.3.0-devel git-0d2c782050`), each taking the second of two back-to-back runs (the first pays
cold page-cache costs on the large checkpoints). Qwen3.6 rows are from the 2026-11-15 run on `main`
(`7838f9b`); Inkling 2 Mini runs its native NVFP4+MXFP8 checkpoint ([docs/inkling2.md](docs/inkling2.md)),
and Agnes 3.0 Flash is set up in [docs/agnes3.md](docs/agnes3.md):

| Memory | Model              | Weights     |  Decode | Drafts accepted | Prefill, long prompt | Prefill, short prompts |
|--------|--------------------|-------------|--------:|----------------:|---------------------:|-----------------------:|
| 16 GB  | Gemma 4            | UD-IQ2_M    | 134–143 |               – |                3 637 |              866–1 047 |
| 32 GB  | Qwen3.6 [^q36]     | Q4_K_M      | 138–149 |          82–87% |                3 710 |                580–860 |
| 32 GB  | Gemma 4            | UD-Q5_K_M   | 142–194 |          67–93% |                3 587 |                810–974 |
| 32 GB  | Agnes 3.0 Flash    | Q4_K        |   41–46 |          74–90% |                  729 |                380–418 |
| 64 GB  | Qwen3.6 [^q36]     | Q8_0        | 138–145 |          83–90% |          3 170–3 450 |                570–690 |
| 64 GB  | Qwen3.8-Flash-Next | Q2          |  91–108 |          68–89% |                1 783 |                252–306 |
| 64 GB  | Inkling 2 Mini     | NVFP4+MXFP8 |  84–113 |          30–52% |                2 444 |                320–395 |
| 128 GB | Qwen3.8-Flash-Next | q4-xl       | 111–132 |          70–90% |                2 087 |                387–469 |
| 128 GB | DeepSeek V4 Flash  | Q2          |   57–61 |          67–84% |                  968 |                141–185 |
| 128 GB | GLM 5.3 Flash      | Q2          |   50–54 |          66–83% |                  652 |                194–212 |

[^q36]: Carried from 2026-11-15 (`main` `7838f9b`); Qwen3.6 checkpoints were not re-measured on 2026-12-01.

- **Qwen4-35B-A3B (`UD-Q8_K_XL`, 128 GB)** — measured separately via `lily-bench` on 2026-12-05 (Linux `7.3.0-daily7+` headless / `7.3.0-daily8+` desktop, Mesa Borealis, 3-round interleaved medians): **85.4–87.7 tok/s** plain decode (`--drafts 0`), **150.0–176.2 tok/s** speculative decode (`--drafts 2/3`, 85–96% acceptance; **167.0 tok/s** at `4096p d=3` and **176.2 tok/s** at `8192p d=3`), and **5 379–5 756 tok/s** 4096p / **5 217–5 559 tok/s** 8192p prefill (**+6.6–6.9%** in same-boot interleaved A/B over `64067e9`, [docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md)).

- Decode is the range over the five requests; drafts are on wherever the configuration has a draft
  model or head (the 16 GB Gemma setting leaves them off to save memory).
- Short prompts mostly measure fixed per-request costs. Agent output (tool calls, code copied from the
  context) drafts well, so decode in agent use is often faster than this set.
- On the 140 W adapter, minutes of continuous GPU load can exceed what the adapter and battery supply,
  and the GPU then clocks down. These are short runs; long batch jobs may see lower numbers.

#### Multimodal embeddings

Measured 2026-12-01 on Linux `7.3.0-daily2+` and Mesa Borealis (`26.3.0-devel git-0d2c782050`):

**Mistral-Multimodal-Embed-1B** (`lily-mistral-embed bench --iters 7 --warmup 2`, `M5Hybrid` default:
`2.60 GB` GPU RAM, `0.32 s` load, `~42–44 TFLOPS` sustained on vision/video;
[docs/mistral-embed.md](docs/mistral-embed.md)):

| Workload | Latency (median) | Throughput |
|---|---:|---:|
| Text 1× (6 tok) | 2.05 ms | 487.1 req/s |
| Text 32× (726 tok) | 19.01 ms | 1 684 text/s (38.2k tok/s) |
| Text long 1× (515 tok) | 16.17 ms | 61.8 req/s (31.8k tok/s) |
| Image 1× (448×448) | 28.82 ms | 34.7 img/s |
| Image 8× (448×448) | 177.20 ms | 45.1 img/s |
| Image 1× / 8× (1036×1036) | 205.5 / 1 540 ms | 4.87 / 5.19 img/s |
| Video 1× (16f 224×224) | 84.14 ms | 11.9 clip/s (190 frames/s) |

**EmbeddingGemma 2** (`lily-embed bench`, `BF16` 533M / `Q8_0` 296M + `mmproj-BF16`;
[docs/embeddinggemma2.md](docs/embeddinggemma2.md)):

| Workload | `BF16` median | `BF16` throughput | `Q8_0` median | `Q8_0` throughput |
|---|---:|---:|---:|---:|
| Text `1×32` | 2.33 ms | 429 seq/s (13.7k tok/s) | 2.67 ms | 375 seq/s (12.0k tok/s) |
| Text `1×512` | 10.12 ms | 98.8 seq/s (50.6k tok/s) | 9.47 ms | 105.6 seq/s (54.1k tok/s) |
| Text `64×64` (4 096 tok) | 33.36 ms | 1 918 seq/s (122.8k tok/s) | 33.78 ms | 1 895 seq/s (121.3k tok/s) |
| Image `1×280` / `8×280` | 38.4 / 243.4 ms | 26.0 / 32.9 img/s | 37.3 / 250.1 ms | 26.8 / 32.0 img/s |
| Audio `5s` / `30s` | 19.1 / 34.9 ms | 52.3 / 28.6 seq/s | 19.3 / 30.4 ms | 51.8 / 32.8 seq/s |
| Video `8×140` | 110.7 ms | 9.0 clip/s | 111.7 ms | 9.0 clip/s |

#### Compared with macOS

The same M5 Max under macOS, as published by the projects lily on Linux follows:

| Model                    | Engine on macOS   | Prefill, macOS     | Prefill, Linux           | Decode, macOS               | Decode, Linux                 |
|--------------------------|-------------------|--------------------|--------------------------|-----------------------------|-------------------------------|
| Qwen3.8-Flash-Next q4-xl | lily (Metal) [^1] | 2 410–2 524        | 2 087 (4.5K)             | 77–80 plain, 98–107 drafted | 111–132 drafted               |
| DeepSeek V4 Flash Q2     | ds4 (Metal) [^2]  | 790 (2K), 710 (4K) | 968 (4.4K)               | 39 plain                    | 57–61 with DSpark             |

[^1]: [fabiogreter's lily](https://github.com/fabiogreter/lily-qwen3.8-flash-next), `docs/performance.md`
    (2026-10-12): fresh prompts over HTTP, 4K–64K tokens, 2 drafts.
[^2]: [antirez's ds4](https://github.com/antirez/ds4), `speed-bench/m5_max.csv`.

Drafted decode on Linux beats macOS on both models, and DeepSeek V4 Flash prefill beats `ds4` on
Metal by ~36% at 4K; Qwen3.8-Flash-Next prefill is now within ~15% of lily on Metal.
Neither project publishes M5 Max numbers for the other models.

### M4 Air (16 GB)

#### Chat / language models

Measured 2026-12-01 on a 16 GB M4 MacBook Air (J713, 10-core CPU, 8-core GPU + H16 ANE, fanless, on
AC) at `main` (`73a8ab3`) with Linux `7.3.0-daily2+` and Mesa Borealis (`26.3.0-devel git-0d2c782050`).
Rates are tokens per second from the model `bench`, `spec`, and `profile` commands (64 greedy output
tokens; Gemma 4 drafted is served over HTTP with 128 output tokens):

| Model           | Weights    |                Prefill | Decode, plain | Decode, drafted | Notes                                                                                     |
|-----------------|------------|-----------------------:|--------------:|----------------:|-------------------------------------------------------------------------------------------|
| Qwen3.5-4B      | Q4_K       | 733–813 (ANE) / 224 (GPU) |     33.5–35.0 |       40.3–41.2 | 1K / 256p; auto H16 ANE `all:int4` (3.6× vs GPU); `--drafts 2`, 98% acc                   |
| Qwen3.5-9B      | Q4_K       | 154 (16L ANE) / 120 (GPU) |     19.8–20.1 |       25.4–25.6 | 1K / 256p; 16L FFN-only ANE; `--drafts 2`, 100% acc                                       |
| Gemma 4 26B-A4B | UD-IQ2_M   |            206.5–222.7 |     34.0–36.2 |       40.6–42.4 | 256p–1K bench; drafted served (`--memory-limit-gb 10.15 --max-seq 2048 --mtp-drafts 2`)   |
| Inkling 2 Mini  | UD-Q2_K_XL |                   73.4 |     22.8–24.1 |            32.2 | 256p bench; drafted is `profile` `verify(4)` (3.27 tok/step)                              |
| Qwen4-35B-A3B   | UD-IQ1_M   |            163.9–197.8 |     24.6–25.2 | 27.9–29.9 (served) / 35.3 (bench) | Full 40L + `--mtp-drafts 2` via GGUF SSD expert streaming alongside desktop (`gpu_mem_limit_pct=84`, 32K ctx); 22.9–28.7 tok/s served at stock `gpu_mem_limit_pct=0` |

- **H16 ANE prefill (`src/ane/ffn.rs`).** Dense `qwen35` models automatically offload prefill to the
  M4's H16 Apple Neural Engine over zero-copy `dma-buf` + `SYNC_FD` fences (`all:int4` by default).
  On Qwen3.5-4B, all 32 fused SwiGLU FFN subgraphs and 64 mixer projections load onto ANE (~12.8 s),
  boosting 1K prefill from `224` to **`813 tok/s` (3.6×)** while keeping exact `64/64` greedy parity.
- **Qwen3.5-9B on 16 GB.** The 5.8 GB Q4_K checkpoint fits comfortably alongside a desktop session
  with `LILY_ANE_PREFILL=0` (`120 tok/s` prefill, `20.0 / 25.6 tok/s` plain / drafted) or capped
  FFN-only ANE (`LILY_ANE_PREFILL=int4 LILY_ANE_PREFILL_LAYERS=16 LILY_ANE_PREFILL_MIXER=0`,
  `154 tok/s` prefill).
- **Automatic dense ANE admission.** Lily uses the smaller of the live memory ceiling and
  `--memory-limit-gb` (if set). It budgets weights, GPU scratch and one session with checkpoints
  before loading FFNs, then mixer projections. Without an explicit memory limit, if a session
  growing to `--max-seq` would already exceed that ceiling on GPU alone, ANE admission reserves
  for 4096 tokens instead (or the model window if shorter). This leaves the server context and
  cache policy unchanged. Long requests can still run out of memory. Setting
  `LILY_ANE_PREFILL_LAYERS` bypasses automatic admission and can exhaust memory on 16 GB machines.
- **Fanless thermal throttling.** The M4 Air clocks down under sustained GPU load as the die reaches
  80–100 °C. Heat-soaked runs measure lower than cool starts.
- **Qwen4-35B-A3B (`UD-IQ1_M`) on 16 GB M4 Air.** Fused-dequant FP16-FMA dense and grouped MoE
  prefill GEMMs (`qwen_gguf_g16_sgemm.comp`, `qwen_gguf_sgemm_moe.comp`), 8-lanes/row decode GEMVs,
  shared-LUT IQ MoE decode, exact-F32 grouped verify MoE (`m=2..4`), and fused `Q8_0`/`K`-quant
  hyper-connection reads lift 36-layer resident interleaved A/B throughput from `61.1–65.1` to
  **`167.8–214.2 tok/s`** prefill (`207.2–239.4` cool start, **2.75–3.68×**) and `27.9–28.1` to
  **`36.1–37.3 tok/s`** plain decode (**1.30–1.32×**). Multi-bucket GGUF SSD expert streaming
  (`src/experts/expert_store.rs`, `expert_cache.rs`) automatically engages when available RAM or
  the GPU allocation ceiling cannot hold all 40 layers + MTP resident, serving full 40-layer
  `UD-IQ1_M` with `--mtp-drafts 2` and 32K context right alongside an active desktop session at
  **`22.9–28.7 tok/s`** (stock `gpu_mem_limit_pct=0`, zero flags) or **`27.9–29.9 tok/s`**
  (`gpu_mem_limit_pct=84`, 2.8% decode miss rate); see
  [docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md).
- **Served overhead.** Serving over HTTP (`/v1/chat/completions`) adds fixed per-request framing
  overhead on short prompts; see [docs/gemma4.md](docs/gemma4.md) and
  [docs/inkling2.md](docs/inkling2.md) for per-model notes and memory flags.

#### Multimodal embeddings

Measured 2026-12-01 on Linux `7.3.0-daily2+` and Mesa Borealis (`26.3.0-devel git-0d2c782050`):

**Mistral-Multimodal-Embed-1B** (`lily-mistral-embed bench --iters 7 --warmup 2`, `Q8_32` + fused
zero-copy H16 ANE FP16 offload: `1.75 GB` GPU RAM, `5.37 s` load; GPU-only uses `1.07 GB` RAM and
`0.56 s` load; [docs/mistral-embed.md](docs/mistral-embed.md)):

| Workload | GPU + H16 ANE (default) | Throughput | GPU-only (`Q8_32`) |
|---|---:|---:|---:|
| Text 1× (6 tok) | 9.84 ms | 101.6 req/s | 10.38 ms (96.3 req/s) |
| Text 32× (726 tok) | 203.5 ms (min 176.2 ms) | 157–182 text/s | 444.6 ms (72.0 text/s) |
| Text long 1× (515 tok) | 180.8 ms | 5.53 req/s (2 848 tok/s) | 338.7 ms (1 521 tok/s) |
| Image 1× (448×448) | 351.4 ms (cool 279.6 ms) | 2.85–3.58 img/s | 555.6 ms (1.80 img/s) |
| Image 8× (448×448) | 2 791 ms (warm) | 2.87 img/s | 4 445 ms (1.80 img/s) |
| Video 1× (16f 224×224) | 706.6 ms (min 639.0 ms) | 1.42–1.56 clip/s (23–25 frames/s) | 1 991 ms (0.50 clip/s) |

Fused H16 ANE offload delivers **1.9–2.8× higher throughput** than pure GPU across batched text,
long text, images, and 16-frame video (`5.2–5.8 TFLOPS` sustained on a fanless M4 Air).

**EmbeddingGemma 2** (`lily-embed bench`, `BF16` 533M / `Q8_0` 296M + `mmproj-BF16`, GPU-only;
[docs/embeddinggemma2.md](docs/embeddinggemma2.md)):

| Workload | `BF16` median | `BF16` throughput | `Q8_0` median (warm) | `Q8_0` throughput |
|---|---:|---:|---:|---:|
| Text `1×32` | 27.0 ms | 37.1 seq/s (1 186 tok/s) | 25.9 ms | 38.6 seq/s (1 236 tok/s) |
| Text `1×512` | 158.9 ms | 6.3 seq/s (3 222 tok/s) | 156.7 ms | 6.4 seq/s (3 266 tok/s) |
| Text `64×64` (4 096 tok) | 838 ms | 76.4 seq/s (4 888 tok/s) | 863 ms | 74.1 seq/s (4 745 tok/s) |
| Image `1×280` | 1 467 ms | 0.7 img/s | 1 674 ms | 0.6 img/s |
| Audio `5s` / `30s` | 93.8 / 507.8 ms | 10.7 / 2.0 seq/s | 108.8 / 581.8 ms | 9.2 / 1.7 seq/s |
| Video `8×140` | 5 060 ms | 0.2 clip/s | 4 737 ms | 0.2 clip/s |

### M1 (Air 16 GB & Max 64 GB)

#### Chat / language models

Measured on a 16-inch M1 Max (64 GB, Linux, Mesa Borealis,
[#38](https://github.com/aurora-silicon/aurora-lily/issues/38)) and on a 16 GB
M1 MacBook Air (J313, 8-core fanless GPU, Linux `7.3.0-daily7+`, Mesa Borealis,
2026-12-05):

| Model | Machine | Weights | Prefill | Decode, plain | Decode, drafted | Notes |
|---|---|---|---:|---:|---:|---|
| Gemma 4 26B-A4B | M1 Max (64 GB) | UD-IQ2_M | ~300 tok/s | ~42 tok/s | — | 4 452-token prompt, loaded in 4.9 s |
| Qwen4-35B-A3B | M1 Air (16 GB) | UD-IQ1_M | 66.5–94.0 tok/s | 14.1 tok/s | 15.4–17.1 (served) / 17.4 (stock 50% bench) | 128p–512p stock zero-flag GGUF streaming (`7.3.0-daily7+`, 5 223/4 469 experts resident); `--mtp-drafts 2` |

#### Multimodal embeddings (`Mistral-Multimodal-Embed-1B`)

Measured 2026-12-01 on a 16 GB M1 MacBook Air (J313, 7-core fanless GPU, `Q8_32` default,
`1.07 GB` GPU RAM, `0.84 s` load, Linux 7.3.0 / Mesa Borealis):

| Workload | Latency (median) | Throughput |
|---|---:|---:|
| Text 1× (6 tok) | 20.55 ms | 48.7 req/s |
| Text 32× (726 tok) | 811.9 ms | 39.4 text/s |
| Text long 1× (515 tok) | 641.4 ms | 1.56 req/s (803 tok/s) |
| Image 1× (448×448) | 1 095 ms | 0.91 img/s |
| Image 8× (448×448) | 8 760 ms | 0.91 img/s |
| Video 1× (16f 224×224) | 3 752 ms | 0.27 clip/s (4.3 frames/s) |

### Quality

Against ds4's 100 official continuations, on the same GGUF files ds4 runs:

| Model                 | NLL, lily |    NLL, ds4 | First tokens right, lily | First tokens right, ds4 |
|-----------------------|----------:|------------:|-------------------------:|------------------------:|
| Qwen3.8-Flash-Next Q2 |     0.354 |       0.353 |                   68/100 |                  70/100 |
| DeepSeek V4 Flash Q2  |     0.396 |       0.398 |                   55/100 |                  56/100 |
| GLM 5.3 Flash Q2      |     0.465 | 0.458–0.462 |                   91/100 |               89–90/100 |

Against llama.cpp on the same file:

| Model           | Weights   | Check                                           | lily            |
|-----------------|-----------|-------------------------------------------------|-----------------|
| Qwen3.6-35B-A3B | Q4_K_M    | NLL per token, 24 long texts                    | 1.813 [^3]      |
| Qwen3.6-35B-A3B | Q8_0      | NLL per token, 24 long texts                    | 1.812 [^3]      |
| Gemma 4         | UD-Q5_K_M | KL divergence from llama.cpp, chat / human text | 0.0017 / 0.0107 |
| Gemma 4         | UD-IQ2_M  | KL divergence from llama.cpp, chat / human text | 0.0080 / 0.0282 |

[^3]: Within 0.002 of llama.cpp before the chunked prefill (#24), whose bf16 operands added 0.001
    (Q4_K_M) and 0.003 (Q8_0).

Speculative output equals plain greedy decoding up to rounding ties.

For `Mistral-Multimodal-Embed-1B` against the PyTorch `bf16` reference
([docs/mistral-embed.md](docs/mistral-embed.md)): minimum cosine similarity across M5 Max, M4 Air
(with H16 ANE), and M1 Air is `0.99991–0.99995` on text, `0.9997` on lossless PNG (`0.9950–0.9969`
on JPEG due to `zune-jpeg` vs `libjpeg-turbo` chroma upsampling), and `0.9967–0.9981` on 16-frame
video.

### Memory

| Memory | Configuration                                                | Allocated on the GPU                     | Longest context                      |
|--------|--------------------------------------------------------------|------------------------------------------|--------------------------------------|
| 16 GB  | Gemma 4 UD-IQ2_M, `--memory-limit-gb 10.2`                   | 11.0 GB                                  | 21 248 (10 496 with the draft model) |
| 16 GB  | Inkling 2 Mini UD-Q2_K_XL, `--memory-limit-gb 10.6` (M4 Air) | 11.4 GB                                  | 37 852 (with DSpark, 1 snapshot)     |
| 16 GB  | Qwen4-35B-A3B UD-IQ1_M (auto memory limit, M1 Air)           | 11.2 GB, plus 11.5 GB engram paged       | 40 952 plain (8 184 with MTP & 7 snapshots; longer with 1 snapshot) |
| 32 GB  | Qwen3.6 Q4_K_M, `--memory-limit-gb 22`                       | 23.6 GB                                  | 52 088                               |
| 32 GB  | Gemma 4 UD-Q5_K_M, `--memory-limit-gb 22`                    | 23.6 GB                                  | 55 296                               |
| 32 GB  | Agnes 3.0 Flash q4_k, `--memory-limit-gb 22`                 | 23.6 GB                                  | 77 428 (123 688 at 25 on 36 GB)      |
| 64 GB  | Qwen3.6 Q8_0, `--memory-limit-gb 44`                         | 47.2 GB                                  | 262 144                              |
| 64 GB  | Qwen3.8-Flash-Next Q2, `--memory-limit-gb 44.7`              | 48.0 GB                                  | 73 720 (163 832 without drafts)      |
| 128 GB | Qwen3.8-Flash-Next q4-xl                                     | 75 GB, plus the 32 GB n-gram table paged | 131 072                              |
| 128 GB | GLM 5.3 Flash Q2                                             | 100 GB                                   | 65 536                               |
| 128 GB | DeepSeek V4 Flash Q2                                         | 95 GB                                    | 65 536                               |

`--memory-limit-gb` counts GiB (the GPU column is decimal GB). Except for the M4 Air row, fits are
measured on the M5 Max; on the M4 Air, Gemma 4 uses 512-row prompt runs and fits 21 760 tokens
in 10.1 GB. A memory-limited configuration serves one request at a time.

## Running it

You need:

- Linux on Apple Silicon with the [aurora-silicon](https://github.com/aurora-silicon)
  kernel (`main`), including the GPU compute-time allowance
  (aurora-silicon/linux #1752); on the M5 Max, the GPU mailbox interrupt fix
  (#1844) for full decode speed.
- Mesa's Borealis from aurora-silicon/mesa `aurora-wip` (M5 cooperative matrix
  is enabled by default). The AGX compiler
  pull requests #370 to #375, #379 and #380 were in the 2026-11-15 build measured above;
  they add 2–15% to prefill.
- The Rust toolchain pinned by `rust-toolchain.toml`.

Weights are mapped read-only from the page cache rather than copied
(`lily::init_vulkan_env()` defaults `hk_host_memory_read_only=true` at
process entry), and the GPU heap needs more than half of RAM:

```sh
export VK_ICD_FILENAMES=$MESA/share/vulkan/icd.d/aurora_icd.aarch64.json
export LD_LIBRARY_PATH=$MESA/lib
export heap_memory_percent=0.84
export hk_host_memory_read_only=true hk_host_memory_import_read_only=true

cargo build --release --locked
```

Then one of (a `.gguf` path selects the model from its metadata; draft
models and support files are found beside the model):

```sh
# 16 GB: Mistral-Multimodal-Embed-1B (text, image, video over /v1/embeddings; docs/mistral-embed.md)
./target/release/lily --model ~/models/Mistral-Multimodal-Embed-1B

# 16 GB: Qwen3.5-4B (or 9B), quantized with the recipe below
./target/release/lily --model ~/models/Qwen3.5-4B-Q4_K.gguf \
  --max-seq 16384 --memory-limit-gb 9 --mtp-drafts 2

# 16 GB: Gemma 4, everything under 11 GB (add --mtp-drafts 2 with the draft model)
./target/release/lily --model ~/models/gemma-4-26B-A4B-it-UD-IQ2_M.gguf \
  --memory-limit-gb 10.2 --mtp-drafts 0 --checkpoints-per-session 1 \
  --decode-checkpoint-tokens 0 --pin-weights off

# 16 GB: Inkling 2 Mini UD-Q2_K_XL with DSpark beside the model (docs/inkling2.md)
./target/release/lily --model ~/models/Inkling-2-Mini-UD-Q2_K_XL.gguf \
  --memory-limit-gb 10.6 --mtp-drafts 3 --checkpoints-per-session 1 \
  --decode-checkpoint-tokens 0 --pin-weights off

# 16 GB–128 GB: Qwen4-35B-A3B Unsloth 2-file GGUFs (docs/qwen4-35b-a3b.md;
# auto-discovers sibling *-00002-of-00002.gguf engram and auto-fits the memory
# limit on 16–32 GB machines; pass --memory-limit-gb to override)
./target/release/lily \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf \
  --mtp-drafts 2 --checkpoints-per-session 1 --decode-checkpoint-tokens 0 --pin-weights off

# 32 GB: Qwen3.6 Q4_K_M, or Gemma 4 UD-Q5_K_M with
#   --memory-limit-gb 22 --mtp-drafts 2 --decode-checkpoint-tokens 0 --pin-weights off
./target/release/lily --model ~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf --memory-limit-gb 22

# 64 GB: Qwen3.6 Q8_0 (--memory-limit-gb 44), or Qwen3.8-Flash-Next Q2, whose
# n-gram table is paged from a lily checkpoint of the model (docs/qwen38-q2.md)
./target/release/lily --model ~/models/Qwen3.8-Flash-Next-Q2/Qwen3.8-Flash-Next-Q2.gguf \
  --ngram-checkpoint ~/models/Qwen3.8-Flash-Next-lily-q4-xl --memory-limit-gb 44.7

# 128 GB: Qwen3.8-Flash-Next q4-xl
./target/release/lily --model ~/models/Qwen3.8-Flash-Next-lily-q4-xl --max-seq 131072

# 128 GB: GLM 5.3 Flash
./target/release/lily --model ~/models/GLM-5.3-Flash-Q2/GLM-5.3-Flash-Q2.gguf \
  --max-seq 65536 --cache-bytes 9G --pin-weights off --mtp-drafts 1 --max-batch 1

# 128 GB: DeepSeek V4 Flash with DSpark
./target/release/lily --model ~/models/DeepSeek-V4-Flash-Q2/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
  --max-seq 65536 --cache-bytes 9G --pin-weights off --mtp-drafts 5 --max-batch 1
```

The server listens on `127.0.0.1:8000` unless `--bind` says otherwise; an
address that is not loopback needs `--api-key-file` ([docs/server.md](docs/server.md),
"Who may call it"). Only
one model fits in 128 GB at a time; every loader takes a machine-wide
instance lock before mapping weights (per account on Linux).

### Quantizing Qwen3.5 (16 GB)

Start from bartowski's BF16 text GGUF (which includes the embedded MTP layer).
Recurrent, attention and dense FFN projections can mix Q4_K and Q8_0.
This recipe uses Q4_K throughout the recurrent projections so they share
one decode dispatch, and Q8_0 for the vocabulary matrices. Use a separate
directory for each model and a recent `llama.cpp` build.

```sh
size=4B  # or 9B
file="Qwen_Qwen3.5-${size}-bf16.gguf"
curl -fL --retry 3 -o "$file" \
  "https://huggingface.co/bartowski/Qwen_Qwen3.5-${size}-GGUF/resolve/main/$file"
llama-quantize --pure --token-embedding-type q8_0 --output-tensor-type q8_0 \
  --tensor-type ssm_alpha=q4_k --tensor-type ssm_beta=q4_k \
  "$file" "Qwen3.5-${size}-Q4_K.gguf" Q4_K
```

## The models

- **[Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)**:
  Mistral's 1B contrastive embedding model (`mistral_contrastive`) encoding
  text, native-resolution images, and multi-frame videos into a shared
  1024-dimensional space over `POST /v1/embeddings`. Loads the published BF16
  safetensors directly and quantizes linear weights on load where it wins:
  on M5 (`2.60 GB` hybrid: Split `Q8_32` GEMV for short text + 16×16 NAX BF16
  GEMMs and software-pipelined NAX FlashAttention), M4 (`1.75 GB` Split `Q8_32`
  GPU plus automatic zero-copy fused H16 ANE FP16 offload, 2.0–2.8× faster on
  batches, images and video), and M1–M3 (`1.07 GB` Split `Q8_32` GPU, -47%
  memory) ([docs/mistral-embed.md](docs/mistral-embed.md)).
- **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**: Qwen's `qwen4_exp` preview: 48 layers (36 Gated
  DeltaNet, 12 sparse attention with an indexer), 512 experts with 10
  active, a four-stream gated residual, a 32 GB hashed n-gram embedding and
  a draft head. Two 4-bit conversions,
  **[q4-xl](https://huggingface.co/fabiogreter/Qwen3.8-Flash-Next-lily-q4-xl)**
  (recommended, 106.9 GB; attention, shared expert, LM head and embedding at
  8 bits) and **[q4](https://huggingface.co/fabiogreter/Qwen3.8-Flash-Next-lily-q4)**
  (105.5 GB), made by `tools/convert/convert_qwen38_flash_next.py`
  ([format](docs/qwen38-flash-next-checkpoint-format.md)), and antirez's Q2
  GGUF for 64 GB machines ([docs/qwen38-q2.md](docs/qwen38-q2.md)).
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**: 40-layer
  `qwen4exp` hybrid (30 Gated DeltaNet + 10 Qwen Sparse Attention at 3:1),
  256 experts with 8 active and a gated shared expert, 4 hyper-connection
  streams, a paged n-gram embedding table (file 2 of Unsloth's 2-file GGUFs,
  or swapped via `--ngram-checkpoint`) and an embedded MTP draft layer;
  recommended quants for 16 / 32 / 64 / 128 GB tiers
  ([docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md)).
- **Qwen3.5-4B / 9B**: dense Gated DeltaNet and gated attention models with
  embedded MTP heads, served through the Qwen3.6 code for 16 GB machines.
- **Qwen3.6-35B-A3B**: Gated DeltaNet and gated attention at 3:1, 256
  experts with 8 active and a gated shared expert, an MTP head loaded from
  ggml-org's separate MTP file.
- **[Agnes 3.0 Flash](https://huggingface.co/Agnes-AI/Agnes-3.0-Flash)**: the
  open-weight Preview, Qwen3.5's dense decoder (Gated DeltaNet and gated
  attention at 3:1, a SwiGLU MLP, an MTP layer) with 64 trained layers of its
  72; lily serves `tools/convert/convert_agnes3_flash.py`'s GGUFs through the
  Qwen3.6 code ([docs/agnes3.md](docs/agnes3.md)).
- **Gemma 4 26B-A4B**: 25 sliding-window and 5 global attention layers, a
  dense GeGLU MLP and 128 experts with 8 active in every layer; drafts from
  Gemma's own draft model, which reads the target's caches
  ([docs/gemma4.md](docs/gemma4.md)).
- **Muse Glimmer 1.5 30B** runs a dense 52-layer text graph with gated
  grouped-query attention, sliding and global caches, and optional DFlash2
  speculation ([setup and formats](docs/glimmer.md)).
- **Inkling 2 Mini**: 26.4B total / ~3.4B–5.4B active looped MoE (24 physical
  layers with layers 6–17 looped 3× for 48 logical visits, 128 routed experts
  with 8 active and SITU activation, relative-position attention with zero
  sink, and causal short convolutions); optional GPU DSpark speculative
  drafter ([docs/inkling2.md](docs/inkling2.md)).
- **GLM 5.3 Flash**: KDA linear attention and DSA sparse attention at 3:1,
  288 experts with one shared, four hyper-connection streams and a built-in
  MTP block ([docs/glm53.md](docs/glm53.md)).
- **DeepSeek V4 Flash**: multi-query attention over a 128-row window plus
  compressed rows (ratio 4 with a sparse indexer, or 128), FP8 KV rounding,
  256 experts with 6 active and a shared one, four hyper-connection streams;
  drafts from DSpark, antirez's three-stage block drafter
  ([docs/deepseek4.md](docs/deepseek4.md)).
- **EmbeddingGemma 2**: 24-layer dense encoder with Per-Layer Embeddings,
  bidirectional sliding-window/full FlashAttention, Matryoshka projections,
  full multimodal towers (vision, audio, video via `ffmpeg`/`ffprobe`, and
  interleaved inputs via `--mmproj` auto-discovery), and packed zero-padding
  multi-sequence batching via `lily-embed` and `POST /v1/embeddings`
  ([docs/embeddinggemma2.md](docs/embeddinggemma2.md)).

Every GGUF is checked against a schema of its tensors before anything is
mapped, and every model has a CPU reference of its operations for
layer-by-layer comparison.

## How the Linux engine works

`src/vulkan.rs` implements the engine's explicit GPU transport over Vulkan
(mounted under the legacy `crate::metal` module name from the upstream port),
all compute shaders are GLSL in `src/kernels/vulkan/` compiled to SPIR-V at
build time by `crates/lily-shaders` with `glslc`
([shader contract](src/kernels/vulkan/PORTING.md)), and `GraphModel`
(`src/graph_ir/`) drives all eight generation model families plus self-wired
`lily-graph.json` checkpoints (`lily wire`).

- **Matrix units.** On the M5, prompt GEMMs and attention run on the GPU's
  matrix units through Vulkan's cooperative-matrix extensions (`16×16×16`). On
  M4 (`matrix8_bf16`) and M1–M3 GPUs without `16×16×16` NAX units, dense and
  MoE prefill use tuned tiled FP16-FMA GEMMs (plus `8×8×8` BF16 cooperative
  matrices on M4 where beneficial) and zero-copy H16 Apple Neural Engine
  (`accel/ane`) offload via `dma-buf` + `SYNC_FILE` fences (`src/ane/`).
- **Kernels shaped for the GPU.** A branch waits for every load in flight,
  registers bound how many loads stay in flight, dispatches in one
  dependency level do not overlap, and each dispatch fetches its code cold:
  hot kernels are specialized for the model's fixed shapes, kept small, and
  same-level work is fused.
- **Weights from the page cache.** Checkpoints are imported read-only
  (`VK_EXT_external_memory_host`), not copied.
- **The driver and kernel underneath.** Bringing lily up found and fixed
  problems below it, filed to aurora-silicon's Mesa and Linux trees: a stall
  where one client's long compute work starved other clients, barrier and
  compiler costs in the AGX3 backend, bfloat16 rounding, and a GPU mailbox
  that had fallen back to polling.

## Server features

- **Session cache.** Each conversation's state stays resident within a GPU
  memory budget; evicted sessions move to disk and survive restarts; shared
  agent preambles are stored once ([docs/architecture.md](docs/architecture.md)).
- **Batching.** Up to four requests decode together on eligible Qwen4,
  Qwen3.5/3.6, Gemma 4, Inkling 2, Muse Glimmer 1.5, GLM 5.3 Flash,
  DeepSeek V4 Flash and Mistral 5 Nano loads. See
  [server settings](docs/server.md) for memory and drafter restrictions.
- **Thinking controls.** A thinking budget with nudges; a tool call drawn
  inside the reasoning ends it ([docs/server.md](docs/server.md)).
- **Timings.** Every response carries prefill and decode rates, cached
  tokens and draft acceptance; `tools/opencode-plugin-timings/` shows them in
  opencode.

## Tests

```sh
cargo test --locked
```

The build compiles Vulkan shaders to SPIR-V. The test suite checks GPU
kernels against CPU references and exercises the API without a checkpoint.
Tests that need weights are ignored by default and take `LILY_MODEL_DIR_FLASH` (Qwen3.8-Flash-Next),
`LILY_QWEN36_GGUF`, `LILY_GLM53_GGUF`, `LILY_DS4_GGUF` or `LILY_GEMMA4_GGUF`.
[CONTRIBUTING.md](CONTRIBUTING.md) has the gates.

## Where it comes from

- **[Perplexity's lily](https://github.com/perplexityai/pplx-garden/tree/main/lily)**
  ([write-up](https://www.perplexity.ai/hub/blog/optimizing-on-device-inference-for-apple-silicon)):
  the original kernel foundations (4-bit weight streaming adapted from MLX,
  tensor-op GEMMs, the MoE, Gated DeltaNet and attention kernels) and server
  architecture.
- **[fabiogreter/lily-qwen3.8-flash-next](https://github.com/fabiogreter/lily-qwen3.8-flash-next)**:
  the Qwen3.8-Flash-Next graph and converter, speculative decoding with the
  model's draft head, the session cache, and the kernel tuning the Vulkan
  kernels follow. The Qwen3.8-Flash-Next checkpoints are this work.
- **[antirez/ds4](https://github.com/antirez/ds4)** (MIT): the reference
  implementation GLM 5.3 Flash and DeepSeek V4 Flash follow, the quantized
  GGUFs lily loads, and the official continuation fixtures lily is scored on.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT): the graphs
  Qwen3.6, Agnes 3.0 Flash, Gemma 4 and Inkling 2 Mini follow (plus Gemma's
  draft loop and Inkling 2's DSpark drafter), and the reference Qwen3.6 and
  Gemma 4 are scored against; **ggml** for the GGUF block formats (Q8_0, Q5_1,
  Q4_0, Q4_K, Q5_K, Q6_K, Q2_K, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4), which lily's decoders reproduce
  bit for bit, and the reference quantizers lily's converter ports.

## License

Apache-2.0. `NOTICE` records the upstream copyrights and the MLX, MLX-LM,
ds4 and llama.cpp/ggml (MIT) code adapted here. The models are under their
own licences, stated on their checkpoints' cards.
