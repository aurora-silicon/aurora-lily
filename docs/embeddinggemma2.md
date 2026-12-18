# EmbeddingGemma 2 on lily (Linux Vulkan)

`lily` and `lily-embed` run Google's **EmbeddingGemma 2** full multimodal embedding stack (`gemma-embedding2` text GGUF + `mmproj` vision and audio GGUF) across **text**, **image**, **audio**, **video**, and arbitrary interleaved combinations directly on the GPU via cooperative-matrix and fused Vulkan kernels.

## Highlights

- **Text backbone**: 24 transformer + PLE layers (`hidden = 512`, `ff = 2048`, `ple_dim = 512`, `embd_out = 768`), 20 SWA layers (`n_head = 4, n_kv = 2, head_dim = 256, window = 1024`), 4 global layers (`5, 11, 17, 23`, `n_head = 4, n_kv = 1, head_dim = 512`), bidirectional non-causal attention (`scale = 1.0`), unshifted RMSNorm weights, NeoX RoPE, mean pooling prior to `output.weight`, and Matryoshka `768 -> d` truncation + L2 normalization.
- **Vision tower (`gemma4v`)**: 16-layer 2D-RoPE ViT with `3x3` spatial pooling and linear projector into the text embedding space, backed by pure-Rust PNG/JPEG decoding (WebP/GIF/BMP/TIFF go through `ffmpeg`) and bicubic aspect-preserving resizing.
- **Audio tower (`gemma4a`)**: 12-layer SSCP Conv2D (subgroup-parallel `eg2_a_sscp_conv2d_g32`) + Conformer encoder with precomputed per-layer relative positional encoding (`rpe_k`) and per-head GPU attention (`head_dim = 128`), fed by 16 kHz mono decoding (WAV natively, other formats through `ffmpeg`) and 128-bin log-mel extraction.
- **Video & interleaved inputs**: native `.mp4`/container decoding via `ffmpeg`/`ffprobe` (configurable FPS, frame budget, soft-token limit, optional frame timestamps and audio track) and arbitrary interleaved sequences of text, images, audio, and video.
- **Zero-padding packed multi-sequence batching**: variable-length text and compatible multimodal requests pack contiguously up to `MAX_PACK_TOKENS = 4096` with per-token `[seq_start, seq_end)` bounds and SWA clamping.
- **Checkpoints & `mmproj` discovery**: `BF16`, `Q8_0`, and `UD-Q4_K_XL` text GGUFs; companion `mmproj*.gguf` files beside `--model` are auto-discovered unless disabled with `--vision off` (`lily`) or `--no-mmproj` (`lily-embed`).
- **Strict HTTP security**: `/v1/embeddings` refuses remote URLs (`http:`, `https:`, `file:`) and accepts inline `data:...;base64,...` / base64 media payloads only.

On GPUs with INT8 matrix support, packing several small images or short
multimodal sequences can cross the threshold for quantizing activations.
The vision and text passes keep their standalone precision when every image
has at most 32 patches or every multimodal sequence has at most 32 tokens,
respectively. The image projector uses the same rule for pooled tokens.

## Measured Performance (Apple M5 Pro, Linux Vulkan Borealis)

### Text Backbone (CLI `lily-embed` vs `llama-embedding`)

5-repeat interleaved A/B comparison against `llama-embedding -ngl 99 -c 8192 -b 8192 -ub 8192` (steady-state inference latency excluding model load/startup):

| Quant | Workload | `lily-embed` median [min..max] | Rate | `llama.cpp` Vulkan median | Speedup |
|---|---|---:|---:|---:|---:|
| BF16 (533M) | `1 x 27` | **3.08 ms** `[3.04..3.13]` | 324.9 seq/s · 8,772 tok/s | 10.83 ms | **3.52x** |
| BF16 (533M) | `1 x 2115` | **53.62 ms** `[52.71..65.68]` | 18.6 seq/s · 39,441 tok/s | 325.09 ms | **6.06x** |
| BF16 (533M) | `64 x 69` (4416 tok) | **98.21 ms** `[79.63..100.90]` | 651.7 seq/s · 44,966 tok/s | 316.25 ms | **3.22x** |
| Q8_0 (296M) | `1 x 27` | **3.45 ms** `[3.41..3.49]` | 289.8 seq/s · 7,824 tok/s | 12.59 ms | **3.65x** |
| Q8_0 (296M) | `1 x 2115` | **64.16 ms** `[54.40..68.23]` | 15.6 seq/s · 32,966 tok/s | 331.96 ms | **5.17x** |
| Q8_0 (296M) | `64 x 69` (4416 tok) | **87.70 ms** `[86.94..88.83]` | 729.8 seq/s · 50,353 tok/s | 251.09 ms | **2.86x** |
| UD-Q4_K_XL (168M) | `1 x 27` | **4.38 ms** `[4.37..4.40]` | 228.3 seq/s · 6,164 tok/s | 11.10 ms | **2.53x** |
| UD-Q4_K_XL (168M) | `1 x 2115` | **56.13 ms** `[55.98..56.29]` | 17.8 seq/s · 37,679 tok/s | 321.50 ms | **5.73x** |
| UD-Q4_K_XL (168M) | `64 x 69` (4416 tok) | **90.48 ms** `[88.38..112.81]` | 707.3 seq/s · 48,806 tok/s | 270.20 ms | **2.99x** |

Note: `64 x 69` (4,416 tokens) exceeds `MAX_PACK_TOKENS = 4096` and splits cleanly across two passes (`59 + 5` sequences). Single-pass `64 x 64` (4,096 tokens) packs all 64 sequences into one GPU submission.

### Multimodal `POST /v1/embeddings` (`lily` vs `llama-server`)

5-repeat interleaved end-to-end HTTP A/B comparison against `llama-server --embeddings -ngl 99 -c 8192 -b 8192 -ub 8192` using identical prompts and token counts:

#### `Q8_0` (`embeddinggemma-2-Q8_0.gguf` + `mmproj-embeddinggemma-2-BF16.gguf`)

| Workload | Prompt tokens | `lily` median `[min..max]` ms | `llama-server` median `[min..max]` ms | Speedup |
|---|---:|---:|---:|---:|
| `text` | 10 | **2.69** `[2.58..3.29]` | 10.19 `[10.07..10.54]` | **3.79x** |
| `image` (768×768 PNG) | 260 | **81.71** `[81.28..81.85]` | 199.44 `[198.52..200.56]` | **2.44x** |
| `audio_3s` (3s WAV) | 79 | **22.67** `[22.50..27.44]` | 47.03 `[42.95..47.62]` | **2.07x** |
| `audio_15s` (15s WAV) | 379 | **61.49** `[61.38..61.62]` | 90.97 `[87.35..92.61]` | **1.48x** |
| `video_4f` (4 frames + 3s WAV) | 461 | **94.53** `[93.67..100.30]` | 262.24 `[245.96..266.08]` | **2.77x** |
| `mixed` (text + PNG + WAV) | 344 | **98.16** `[97.78..103.47]` | 277.82 `[271.08..282.01]` | **2.83x** |

#### `BF16` (`embeddinggemma-2-BF16.gguf` + `mmproj-embeddinggemma-2-BF16.gguf`)

| Workload | Prompt tokens | `lily` median `[min..max]` ms | `llama-server` median `[min..max]` ms | Speedup |
|---|---:|---:|---:|---:|
| `text` | 10 | **2.93** `[2.90..3.33]` | 10.63 `[10.13..11.00]` | **3.63x** |
| `image` (768×768 PNG) | 260 | **78.44** `[77.98..81.76]` | 206.99 `[204.11..250.81]` | **2.64x** |
| `audio_3s` (3s WAV) | 79 | **26.65** `[22.49..27.25]` | 48.46 `[42.02..51.35]` | **1.82x** |
| `audio_15s` (15s WAV) | 379 | **59.60** `[59.32..63.47]` | 98.63 `[92.26..100.67]` | **1.65x** |
| `video_4f` (4 frames + 3s WAV) | 461 | **89.24** `[86.49..92.44]` | 257.45 `[240.13..265.21]` | **2.89x** |
| `mixed` (text + PNG + WAV) | 344 | **95.17** `[94.43..100.74]` | 281.54 `[256.95..288.80]` | **2.96x** |

Note: `video_4f` compares four pre-extracted PNG frames (`80` soft tokens each) plus a 3s WAV audio clip because `llama-server` does not decode `.mp4` containers directly. `lily` also decodes `video_url` `.mp4` natively via `ffmpeg`/`ffprobe`.

## Multimodal Numerical Parity (`lily` vs `llama-server`)

Measured on real `BF16` and `Q8_0` checkpoints (`local_multimodal_parity_matches_llama_server`):

| Workload | Tokens (`lily` / `llama-server`) | `BF16` cosine | `Q8_0` cosine | Notes |
|---|---:|---:|---:|---|
| `text` | 10 / 10 | **0.999996** | **0.999995** | Exact token parity |
| `png` | 260 / 260 | **0.999980** | **0.999971** | Exact patch count + soft tokens |
| `png_640x480` | 134 / 134 | **0.999963** | **0.999946** | Proves bicubic resize matches `llama.cpp` |
| `jpg` | 134 / 134 | **0.999824** | **0.999845** | `zune-jpeg` vs `stb_image` IDCT/YCbCr delta |
| `wav` | 79 / 79 | **0.999989** | **0.999984** | Direct 16 kHz PCM + mel match |
| `mp3` | 79 / 79 | **0.999943** | **0.999935** | MP3 decoder delta vs `minimp3` |
| `video_mp4` | 461 / 461 | **0.999961** | **0.999955** | 4 frames + 3s audio |
| `mixed` | 344 / 344 | **0.999987** | **0.999975** | Interleaved text + PNG + WAV |

Text-only `lily-embed compare` likewise achieves cosine `>= 0.99993` against `llama-embedding` across short, batched, and 3,129-token SWA inputs, with exact token-id parity against `llama-tokenize`.

## CLI (`lily-embed`)

```sh
# Embed inline text, newline-separated files (--file), or single documents (--doc)
./target/release/lily-embed embed \
  --model /path/to/embeddinggemma-2-Q8_0.gguf \
  --text "task: search result | query: What is fast Vulkan inference?" \
  --dimensions 256 --json

# Embed multimodal & interleaved inputs (auto-discovers mmproj beside --model; or pass --mmproj)
./target/release/lily-embed embed \
  --model /path/to/embeddinggemma-2-Q8_0.gguf \
  --text "search: " --image frame.png --audio clip.wav --json

# Embed an MP4 video with timestamps and audio track enabled (or use --separate for 1 vec per input)
./target/release/lily-embed embed \
  --model /path/to/embeddinggemma-2-Q8_0.gguf \
  --video clip.mp4 --video-timestamps --video-include-audio --json

# Verify text and multimodal parity against llama.cpp / llama-server
./target/release/lily-embed compare --model /path/to/embeddinggemma-2-Q8_0.gguf
./target/release/lily-embed compare \
  --model /path/to/embeddinggemma-2-Q8_0.gguf \
  --llama-server http://127.0.0.1:8080 \
  --image frame.png --audio clip.wav --video clip.mp4 --video-timestamps --video-include-audio

# Benchmark steady-state latency across modalities (text, image, audio, video, mixed, all) or --matrix
./target/release/lily-embed bench --model /path/to/embeddinggemma-2-Q8_0.gguf --modality all
```

## OpenAI-Compatible Server (`lily`)

```sh
./target/release/lily --model /path/to/embeddinggemma-2-Q8_0.gguf --bind 127.0.0.1:8000 --stats-db off
```

`lily` auto-discovers a sibling `mmproj*.gguf` beside `--model` (override with `--mmproj <path>`, or disable multimodal loading with `--vision off`).

- `GET /health` reports `"modalities": ["text", "image", "audio", "video"]` when an `mmproj` is loaded.
- `GET /v1/models` advertises the loaded model.
- `POST /v1/embeddings` accepts:
  - `input` as a string, string array, token-id array, nested token-id arrays, a multimodal object (`{"content": [...]}`), or mixed arrays of strings, content-part arrays and `{"content": [...]}` objects.
  - Content parts: `{"type": "text", "text": "..."}`, `{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}`, `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`, and `{"type": "video_url", "video_url": {"url": "data:video/...;base64,..."}}`.
  - Optional request parameters: `dimensions` (`1..=768`), `normalize`, `encoding_format` (`"float"` or `"base64"`), `image_max_soft_tokens` and `video_max_soft_tokens` (`1..=1120`), `video_fps` (up to 60), `video_max_frames` (up to 128), `video_timestamps`, and `video_include_audio`.
  - Requests containing remote URLs (`http:`, `https:`, `file:`) return HTTP `400`; `POST /v1/chat/completions` returns HTTP `400` on embedding models.
- Limits: a sequence takes `--max-seq` tokens, at most 32,768; a request at most 131,072 total tokens across its items; a request's media at most 32,768 soft tokens (with a video, `video_max_frames * video_max_soft_tokens` too) and a 180 s media-decode budget across its parts; an `input` array at most 2,048 items, and a request at most 2,048 content parts of which 128 are images, audio or video; decoded video frames at most 1 GiB; audio at most 20 minutes; WAV sample rates 8 to 384 kHz (non-finite float samples are refused).
- `ffmpeg` and `ffprobe` must be on `PATH` for video and for audio and images other than WAV, PNG and JPEG. Client bytes are written to an owner-only file in the temporary directory and decoded with a fixed list of demuxers, so a manifest (DASH, HLS, concat) cannot name other files. Requests in the content-part forms are decoded and embedded one at a time.
- The embedding server ignores `--memory-limit-gb`, `--image-min-pixels` and `--image-max-pixels`; images are sized by their soft-token budget.
- "Matrix units" here means the 16x16 matrix products lily's kernels are written for. M1 to M4 offer 8x8 products only, which no kernel here uses, so they count as without. Such GPUs take sequences of at most 4,096 tokens and images or video frames of at most 560 soft tokens, one image per pass. They run the scalar attention and GEMM fallbacks, whose GEMMs multiply in f16, and are slower. That path has been run only on an M5 Pro with matrix units switched off, with text up to 3,000 tokens.
