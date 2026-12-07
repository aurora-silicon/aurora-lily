# Mistral Multimodal Embed (`Mistral-Multimodal-Embed-1B`)

lily serves Mistral AI's **Mistral-Multimodal-Embed-1B** (`mistral_contrastive`,
[announcement](https://mistral.ai/news/mistral-multimodal-embed/)) directly from
the published Hugging Face safetensors directory on the Linux/Vulkan backend
across all Apple Silicon Macs: M5 (16×16 BF16 cooperative matrix units), M4
(universal GPU kernels plus automatic H16 ANE offload), and M1–M3 (universal
GPU kernels).

The checkpoint is ~2.4 GB on disk. By default (`LILY_MISTRAL_EMBED_WEIGHTS=auto`),
M1–M4 quantize linear weights on the fly into 16-byte-aligned Split `Q8_32`
(**1.07 GB** GPU-only; **1.75 GB** with H16 ANE FP16 programs on M4), while M5
uses `hybrid` weights (**2.60 GB**: `Q8_32` for bandwidth-bound `M <= 8` text
GEMV + native `BF16` for 44-TFLOPS cooperative-matrix GEMM). Native `bf16`
(2.01 GB) and pure `q8` (1.07 GB) are also selectable via
`LILY_MISTRAL_EMBED_WEIGHTS=auto|q8|bf16|hybrid`. It encodes text,
native-resolution images, and multi-frame videos into a shared 1024-dimensional
L2-normalized embedding space.

## Running it

Download the published Hugging Face checkpoint (`mistralai/Mistral-Multimodal-Embed-1B`)
and point `lily` at its directory (no conversion required):

```sh
./target/release/lily --model ~/models/Mistral-Multimodal-Embed-1B --bind 127.0.0.1:8000
```

`lily` automatically detects `"model_type": "mistral_contrastive"` from
`config.json` and exposes:

- `POST /v1/embeddings` (OpenAI-compatible, plus multimodal inputs)
- `GET /v1/models`
- `GET /health`

### `POST /v1/embeddings` request format

`input` accepts a single item or a mixed batch of items:

- **Text**: a JSON string (`"iconic windmill"`), an array of token IDs
  (`[1, 2345, 2]`), or `{"type": "text", "text": "..."}`.
- **Image**: `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`
  (or `{"type": "image", "image": "data:..."}`). Supports PNG and JPEG data
  URIs.
- **Video**: `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`
  (decoded via `ffmpeg` into uniformly sampled frames, default 16 frames at
  224 px) or pre-extracted frames
  `{"type": "video", "frames": ["data:image/jpeg;base64,...", ...]}`.

Optional top-level fields:

- `encoding_format`: `"float"` (default) or `"base64"` (little-endian `f32`).
- `dimensions`: `1..=1024` (truncates to the leading `dimensions` elements and
  L2-renormalizes when `normalize` is `true`).
- `normalize`: `true` (default) or `false`.
- `image_size`: longest-edge pixels for images (`28..=2048`, default `448` from
  `preprocessor_config.json`).
- `image_transform`: `"keep_ratio"` (default), `"squash"`, or `"center_crop"`.
- `video_size`: longest-edge pixels for video frames (`28..=2048`, default `224`).
- `video_num_frames`: sampled frames per video (`1..=128`, default `16`).

Remote `http://` / `https://` URLs are never fetched by the server.

### CLI tool (`lily-mistral-embed`)

`lily-mistral-embed` runs offline similarity checks, PyTorch golden parity verification,
and benchmarks without starting the HTTP server:

```sh
# Cross-modal cosine similarity matrix
./target/release/lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B \
  similarity \
  --text "iconic windmill" --text "a statue in a sunny square" \
  --image image_00.jpg --video video_02.mp4

# Verify numerical parity against a PyTorch reference JSON
./target/release/lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B \
  parity --golden pytorch_golden.json \
  --image image_00.jpg --image image_01.jpg --video video_02.mp4

# Benchmark text, image, and 16-frame video throughput
./target/release/lily-mistral-embed --model ~/models/Mistral-Multimodal-Embed-1B \
  bench --iters 7 --warmup 2 --image-size 448
```

## Architecture and kernels

- **Text tower**: 14 layers (`dim=1792`, 14 heads × 128, `ff=4864` SwiGLU,
  RMSNorm `eps=1e-5`, 1D interleaved RoPE `theta=1e6`, Tekken 131k tokenizer
  with `BOS=1`, `EOS=2`), EOS-token pooling, linear `1792→1024`, f32 L2 norm.
- **Vision tower**: native-resolution `Conv2d(3, 1024, k=14, s=14)` patchifier
  with exact OpenCV `INTER_AREA` longest-edge resizing (multiple of 28) and
  CLIP normalization, `ln_pre`, 24 layers (`dim=1024`, 8 heads × 128,
  `ff=4096` SwiGLU, 2D interleaved RoPE), `pre_mm_projector_norm`, 2×2
  `PatchMerger` (`F.unfold` `(d, kh, kw)` channel order),
  `contrastive_pre_norm`, `amax` pooling, `visual_projection 1024→1024`, f32
  L2 norm.
- **Temporal video encoder**: 4 layers (`dim=1024`, 8 heads × 128, `mlp=4096`
  exact-erf GELU with biases, LayerNorm `eps=1e-5`, 3D rotate-half RoPE with
  `n_t=22, n_h=21, n_w=21`, `theta=1e4`), final LayerNorm, then the shared
  `contrastive_pre_norm` → `amax` → `visual_projection` → f32 L2 norm.
- **GPU kernels**:
  - `src/kernels/vulkan/mistral_embed.comp`: universal `LILY_BF16_BITS`
    shaders requiring no `BFloat16` or `CooperativeMatrix` SPIR-V capability
    (runs identically on M1, M4, and M5): norms, RoPE 1D/2D/3D, `PatchMerger`,
    pooling, BF16 and Split `Q8_32` GEMV (`M <= 8`, 8-element/lane zero-spill
    `unpackSnorm4x8`), FP16-FMA-widened tiled BF16 & Split `Q8_32` SGEMM (`KS=32`,
    with post-K-loop overflow fallback), 13.6 KB shared-memory block-tiled
    `D=128` FlashAttention (`attn_scalar_d128`), and fused GPU↔ANE bridge
    kernels (`rmsnorm_to_ane_f16`, `ane_add_rmsnorm_to_ane_f16`,
    `ane_unpack_qkv_rope_1d/2d`).
  - `src/kernels/vulkan/mistral_embed_attn_mu.comp`: M5 16×16 BF16
    cooperative-matrix `D=128` FlashAttention (`BQ=32, BK=64`, software-pipelined
    K and V loads) over packed variable-length sequences (causal and bidirectional).
  - `src/kernels/vulkan/mistral_embed_gemm_q8_mu.comp`: M5 16×16 BF16
    cooperative-matrix Split `Q8_32` GEMM (used when `LILY_MISTRAL_EMBED_WEIGHTS=q8`
    is forced on M5; `auto` uses `BF16` NAX GEMM for `M > 8` and `Q8_32` GEMV
    for `M <= 8`).
  - On non-matrix-unit GPUs (M1–M4), multi-image and multi-frame vision batches
    exceeding `1 024` patches are automatically sub-batched into `<= 1 024`-patch
    GPU submissions to stay well within the Aurora GPU watchdog budget and hit
    the single-chunk fused ANE fast path on M4.
- **H16 ANE offload (`src/mistral_embed/ane.rs`)**:
  - Controlled by `LILY_ANE_EMBED=auto|fp16|int8|off` (default `auto`).
  - `auto` activates zero-copy `dma-buf` + `SYNC_FD` FP16 ANE offload on
    non-matrix-unit GPUs with `/dev/ane0` (M4), compiling all 126 `.hwx`
    programs in parallel across CPU cores and fusing `rmsnorm → ANE pack`,
    `ANE QKV unpack + RoPE`, and `ANE O/FFN unpack + add_rmsnorm → next ANE pack`
    when `M <= chunk_m` (`vision_m=1024`, `text_m=512`, `min_m=64`).
  - On M5 (`matrix_units=true`), `auto` stays GPU-only because the 40-core NAX
    GPU runs >40 TFLOPS end-to-end.
  - `fp16` keeps cosine similarity `>= 0.995` across all modalities; `int8` is
    available for experimentation only (degrades vision cosine to ~0.34).

## Numerical parity

Verified against the official PyTorch `transformers` reference
(`tools/reference/mistral_embed_reference.py`, both `bf16` and `f32`) on
Mistral's published sample assets (`image_00.jpg`, `image_01.jpg`,
`video_02.mp4`, and four English/French texts):

| Machine | Backend (default `auto`) | Text min cos (vs bf16 / f32) | Image min cos (JPEG / lossless PNG) | Video 16f min cos (vs bf16) |
|---|---|---|---|---|
| M5 Max (128 GB) | Vulkan NAX `hybrid` (`2.60 GB`) | `0.999953` / `0.999953` | `0.996886` (JPEG) | `0.998063` |
| M4 Air (16 GB) | Vulkan `q8_32` + H16 ANE `fp16` (`1.75 GB`) | `0.999912` / `0.999905` | `0.9950` (JPEG) | `0.9967` |
| M1 Air (16 GB) | Vulkan `q8_32` (`1.07 GB`) | `0.999915` / `0.999920` | `0.995947` (JPEG) | `0.997602` |
| x86-64 Vulkan | Vulkan `bf16` / `q8_32` | `0.999951` / `0.999877` | `0.9967` (JPEG) / `0.999707` (PNG) | `0.999654` / `0.999470` |

The ~0.003 delta on JPEG inputs is strictly due to `zune-jpeg` vs
`libjpeg-turbo` 4:2:0 chroma upsampling; on the identical decoded RGB pixels
saved as lossless PNG, image cosine similarity is `0.999707` vs `bf16`
(`0.999545` vs `f32`). Tokenizer output is an exact token-for-token match with
Hugging Face `AutoTokenizer`.

## Measured speed

Measured 2026-12-01 with `lily-mistral-embed bench` on Linux 7.3.0 and Mesa
Borealis across all three Aurora Apple Silicon test Macs (default `auto` mode,
medians in ms, GPU + model forward pass):

| Workload | M5 Max (128 GB, NAX `hybrid`) | M4 Air (16 GB, `q8_32` + fused H16 ANE) | M4 Air (`q8_32` GPU-only) | M1 Air (16 GB, `q8_32` GPU) |
|---|---:|---:|---:|---:|
| Load time & GPU RAM | `0.32 s` (`2.60 GB`) | `5.37 s` (`1.75 GB`) | `0.56 s` (`1.07 GB`) | `0.84 s` (`1.07 GB`) |
| Text 1× (6 tok) | **2.05 ms** (`487.1 req/s`) | **9.84 ms** (`101.6 req/s`) | 10.38 ms | **20.55 ms** (`48.7 req/s`) |
| Text 32× (726 tok) | **19.01 ms** (`1 683.8 text/s`) | **203.5 ms** (min `176.2 ms`, `157–182 text/s`) | 444.58 ms | **811.90 ms** (`39.4 text/s`) |
| Text long 1× (515 tok) | **16.17 ms** (`31 846 tok/s`) | **180.8 ms** (`2 848 tok/s`) | 338.74 ms | **641.42 ms** (`802.9 tok/s`) |
| Image 1× (448×448) | **28.82 ms** (`34.7 img/s`) | **351.4 ms** (cool min `279.6 ms`, `2.8–3.6 img/s`) | 555.57 ms | **1 094.74 ms** (`0.91 img/s`) |
| Image 8× (448×448) | **177.20 ms** (`45.1 img/s`) | **2 791 ms** (`2.9 img/s`) | 4 444.94 ms | **8 760 ms** (`0.91 img/s`) |
| Image 1× (1036×1036) | **205.46 ms** (`4.9 img/s`) | – | – | – |
| Image 8× (1036×1036) | **1 540.4 ms** (`5.2 img/s`) | – | – | – |
| Video 1× (16f 224×224) | **84.14 ms** (`11.9 clip/s`) | **706.6 ms** (min `639.0 ms`, `1.4–1.6 clip/s`) | 1 990.95 ms | **3 751.74 ms** (`0.27 clip/s`) |

On the fanless M4 Air, fused H16 ANE offload delivers a **1.9–2.8× speedup**
over GPU-only on batched text, long text, images, and 16-frame video while
shrinking total GPU memory to **1.75 GB** (`1.07 GB` GPU-only on M1/M4). On the
M5 Max, `hybrid` mode cuts single-query text latency by **31%** (`2.69 → 2.05 ms`,
`487 req/s`) while sustaining **>41–44 TFLOPS** end-to-end on batched images
and 16-frame video (and **91.3 ms** end-to-end over HTTP `POST /v1/embeddings`
for 2 texts + 1 JPEG + 1 16-frame MP4 video).
