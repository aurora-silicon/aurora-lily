# tools

Python and shell helpers for model conversion, reference parity, benchmarking,
and end-to-end checks. Python scripts run from the repo venv:

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python safetensors numpy torch torchvision pillow \
    "transformers @ git+https://github.com/huggingface/transformers"
```

(`torchvision` and `pillow` are for the vision reference, which matches
`Qwen2VLImageProcessorFast`; `convert_agnes3_flash.py` and the stdlib bench
unit tests need only `numpy` or stdlib Python.)

## convert/convert_qwen38_flash_next.py

Converts a raw Hugging Face BF16 `Qwen3.8-Flash-Next` checkpoint into lily's
`qwen4_exp-affine-v1` layout
([checkpoint format](../docs/qwen38-flash-next-checkpoint-format.md)).

```sh
.venv/bin/python tools/convert/convert_qwen38_flash_next.py \
    --src ~/models/Qwen3.8-Flash-Next \
    --dst ~/models/Qwen3.8-Flash-Next-lily-q4 \
    [--layers 4] [--dry-run] [--ngram-bits 4 --ngram-group 32] [--no-mtp] [--no-vision] \
    [--q4-xl] [--q8 attn,gdn,shared,head,embed] [--q8-dense] [--q8-embed] [--draft-q4]
```

`--q4-xl` writes the recommended `q4-xl` checkpoint (`--q8 attn,shared,head,embed
--draft-q4`). `--q8 GROUPS` quantizes a comma-separated subset of `attn`,
`gdn`, `shared`, `head`, and `embed` at Q8 instead of Q4; `--draft-q4` keeps
the MTP draft head Q4 (writing a Q4 `mtp.lm_head` copy alongside an 8-bit
trunk `lm_head`). `--mtp-only` and `--vision-only` append the draft head or
vision tower shards to an existing conversion. The policy unit tests run
without `mlx` or a checkpoint:

```sh
.venv/bin/python tools/convert/test_convert_qwen38_flash_next.py
```

Note: real non-`--dry-run` conversions invoke `mlx` to quantize tensors;
`--dry-run` never imports `mlx`.

## convert/convert_agnes3_flash.py

Converts Agnes 3.0 Flash (`Agnes-AI/Agnes-3.0-Flash`, BF16) into GGUF files of
`llama.cpp`'s `qwen35` architecture: the trunk and sibling `mtp-<name>.gguf`.
The converter drops the Preview checkpoint's untrained inert layers (20–23,
48–51) and inert parallel branches after checking their output projections are
below `1e-20` (`--keep-inert` retains all 72 layers). Needs only `numpy`.

```sh
.venv/bin/python tools/convert/convert_agnes3_flash.py \
    --src ~/models/Agnes-3.0-Flash --dst ~/models/Agnes-3.0-Flash-Q4_K \
    [--recipe q4_k|q8_0] [--layers 4] [--no-mtp] [--keep-inert] [--dry-run] [--jobs N]
```

Unit tests (no checkpoint or `llama.cpp` needed):

```sh
.venv/bin/python tools/convert/test_convert_agnes3_flash.py
```

## Generation CLI tools

`lily-probe` and `lily-bench` dispatch through `GraphModel`
(`src/registry.rs`), the same generation engine the `lily` server uses:

- `lily-probe`: records greedy or `--follow` teacher-forced top logits per
  step for comparison with `tools/reference/compare.py`.
- `lily-bench`: in-process production benchmark (greedy by default;
  `--prompt-text FILE`, `--warmup-text FILE`, `--sample --seed N`,
  `--drafts N`, `--dflash2 DIR`, `--batch-rows N`, `--no-park`,
  `--tail-len N`, `--gpu-timing`, `--kernel-profile`, `--memory-limit-gb G`,
  `--lora DIR`, `--auto-wire URL`). All JSON report modes (`--json-out`)
  record `meta.source_id` (from build-time `LILY_BENCH_SOURCE_ID`, or
  `"unknown"`) and `workload.prompt_kind` (`"u32_golden_ratio_hash_mod_vocab"`
  or `"text_file"`).
- `lily-qwen38`: teacher-forced NLL, greedy continuation, and ds4 quality
  fixture scoring for Qwen3.8-Flash-Next checkpoints.
- `lily-inkling2`: Inkling 2 Mini bring-up, fit, and benchmark CLI.
- `lily-embed` and `lily-mistral-embed`: CLI, parity, and benchmark tools for
  EmbeddingGemma 2 and Mistral-Multimodal-Embed-1B.
- `lily-ane-probe`: hardware probe and microbenchmark for zero-copy ANE
  `<->` Borealis Vulkan `dma-buf` / `SYNC_FILE` interop.
- `lily-cache-replay`, `lily-render-chat`, `lily-ssd-probe`: offline
  expert-cache policy replay and NVMe read-latency calibration tools.

## reference/glm53/, reference/deepseek4/, reference/gemma4/

- `reference/glm53/gguf_dump.py`: prints a GGUF's metadata and tensor table as
  JSON (`python3 -I tools/reference/glm53/gguf_dump.py FILE.gguf`).
- `reference/glm53/gguf_dequant_golden.c`,
  `reference/deepseek4/ops_golden.c`,
  `reference/gemma4/gguf_dequant_golden.c`, and
  `reference/gemma4/llama_score.c`: C golden generators built against `ds4` or
  `llama.cpp` to regenerate binary test fixtures in `tests/goldens/`.

## reference/hf_reference.py and reference/compare.py

`hf_reference.py` runs a truncated N-layer Qwen3.8-Flash-Next model on CPU
with `transformers` (either `--src` BF16 or `--lily` dequantized) and writes a
JSON golden (argmax and top-8 logits per step). `compare.py` compares a
`lily-probe` record against a golden (argmax agreement, top-8 overlap, logit
gaps, and KL when both carry `logsumexp`). `compare_runs.py` compares two
teacher-forced `lily-probe --follow` records (median and tail per-position KL).

```sh
cargo run --release --bin lily-probe -- --model <dir>-l4 \
    --prompt "The capital of Switzerland is" --out lily.json
.venv/bin/python tools/reference/compare.py lily.json golden.json
```

## reference/nemotron_h_reference.py

Compare the first four Nemotron-H speech decoder blocks with Hugging Face
Transformers on CPU. This uses the **same GGUF weights**, not the original
BF16 checkpoint. The two Mamba-2/MoE pairs exercise neither attention nor
audio. Use an isolated environment with CPU torch 2.16.0, transformers
5.27.1 and gguf 0.19.0. Allow roughly 16 GiB RAM and 3 GiB scratch space.

```sh
cargo build --release --locked --bin lily-probe
curl -fL https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/raw/c889ab03f31f12d73b74227bc56f3d3b22ac1fa6/config.json -o "$WORK/config.json"
HF_HUB_OFFLINE=1 .venv/bin/python tools/reference/nemotron_h_reference.py \
  --model "$DECODER" --config "$WORK/config.json" \
  --probe target/release/lily-probe --out "$WORK/nemotron-l4"
```

Set `DECODER` to the IQ4_NL file and `WORK` to an existing directory
outside the checkout. The output subdirectory must not exist. The script
compares 11 teacher-forced positions, reports margins for any argmax
disagreement and retains `follow.json`, `hf.json` and `lily.json` for inspection.
Repeat with a fresh output directory and `--long --require-int8` on M5
to check a 38-token prompt above the grouped INT8 threshold. The probe
reports the kernel routes it took; missing INT8 fails this second check.
The short model is a numerical test, not a transcription benchmark.

## reference/mlx_parity.sh

Shell driver for full-model logit parity between `lily-probe` and an external
MLX reference checkout on identical `qwen4_exp` weights (`prompts`, `lily`,
`mlx`, `compare`, `runs`). Output lands in gitignored `docs/bench/mlx-parity/`.

## reference/hf_vision_reference.py, compare_vision.py, make_images.py

Vision verification harness for Qwen3.8-Flash-Next ([VISION.md](reference/VISION.md),
[docs/architecture.md](../docs/architecture.md#how-the-tower-was-verified)):

- `make_images.py`: regenerates the four synthetic test images in
  `tools/reference/images/` (`333x777`, `640x480`, `1920x1080`, `3840x2160`).
- `hf_vision_reference.py`: produces goldens for preprocessing (`preprocess`),
  vision tower (`tower`), 3-axis M-RoPE positions (`positions`), 4-layer
  multimodal forward (`forward`), and tolerance floors (`measure-preprocess`,
  `measure-tower`).
- `compare_vision.py`: checks candidate records against the goldens using the
  tolerances documented in [VISION.md](reference/VISION.md).

Rust unit tests in `tests/unit/qwen4exp/image.rs` check preprocessing against
the committed goldens under `cargo test` without Python (optional exact Pillow
dumps via `LILY_PIL_RESIZE_DIR`).

## reference/mistral5_reference.py

NumPy reference for [Mistral 5 Nano](../docs/mistral5.md). Reads a native
checkpoint directory and verifies a `lily-probe` record step by step (or
prints a `--drafts 3` greedy MTP chain from a token list). Holds Lily's
instance lock while reading routed experts.

## reference/mistral_embed_reference.py

Generates PyTorch `bf16`/`f32` reference embeddings (text, images, 16-frame
video) for `Mistral-Multimodal-Embed-1B` so `lily-mistral-embed parity` can
check cosine similarity and tokenization
([docs/mistral-embed.md](../docs/mistral-embed.md)).

```sh
python3 tools/reference/mistral_embed_reference.py \
    --model ~/models/Mistral-Multimodal-Embed-1B \
    --image image_00.jpg --image image_01.jpg --video video_02.mp4 \
    --out pytorch_golden.json
```

## bench/nemotron_transcribe/bench.py

The [speech harness](bench/nemotron_transcribe/README.md) compares lily
with NeMo-Speech.cpp or human references. Use `--compare` for same-binary
alternating pairs with a discarded warmup, stage timings and output checks.

## bench/hillclimb.py

Correctness-gated GPU micro-kernel hill-climber and autotuning harness.
Searches over runtime dispatch parameters (`LILY_*` env vars), Vulkan shader
compile-time defines (`glslc` + `LILY_VK_SHADER_DIR`), or incremental builds
via coordinate ascent, exhaustive grid search, or evolutionary hill-climbing.

Every candidate must pass its CPU-reference / bit-exact unit test filter
(`passed > 0`, `failed == 0`) before acceptance, and timing uses balanced
interleaved A/B execution (`ABBA`) with median, IQR, and win-count reporting.
Reports default to `/tmp` (or `--out-json` / `--out-md`).

Built-in presets (`--preset quant|qwen-gguf|moe|norm|sample|all`) cover shared
decode, MoE, normalization, argmax, and sampling kernels. Runs locally against
a test binary or remotely over `hwlock ssh <token>`:

```sh
python3 tools/bench/hillclimb.py \
    --preset all --hwlock-token <token> \
    --binary /var/tmp/lily_unit --repeats 4 \
    --out-json /tmp/hillclimb.json --out-md /tmp/hillclimb.md

python3 tools/bench/hillclimb.py \
    --binary ./lily_unit \
    --probe-test kernels::norm::tests::norm_decode_hillclimb_timing \
    --verify-test kernels::norm::tests:: \
    --shader-src src/kernels/vulkan/norm.comp \
    --shader-kernel add_rmsnorm_bf16_vec4 \
    --shader-define MY_UNROLL=2,4:2
```

Host unit tests (stdlib Python):
`python3 -m unittest discover -s tools/bench -p 'test_hillclimb.py'`.

## bench/build_engine_tests.py

Packages prebuilt unit and conformance test executables (`lily-unit`,
`test_engine_conformance`) plus `lily-test-data` and the matrix runner for a
GPU host without a source checkout:

```sh
.venv/bin/python tools/bench/build_engine_tests.py --output engine-tests.tar.gz
```

For cross-compiling to `aarch64-unknown-linux-gnu` via `kb`:

```sh
kb run --get engine-tests.tar.gz -- env \
  CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
  AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar \
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
  CARGO_PROFILE_TEST_DEBUG=0 python3 tools/bench/build_engine_tests.py \
  --target aarch64-unknown-linux-gnu --output /work/engine-tests.tar.gz
```

Extract into an empty directory on the test host keeping `lily-test-data`
beside `lily-unit`. Disk-tier tests verify an 8 GiB free-space margin; point
`TMPDIR` at a volume with enough room when `/tmp` is small.

## bench/regressions.py

Select checks for **committed** revisions. The default head is HEAD.
For a branch with a moving base, pass the merge base. No lease, weights
or build is needed for selection.

```sh
.venv/bin/python tools/bench/regressions.py --base "$(git merge-base origin/main HEAD)"
```

The JSON lists matched rules per file, session test filters by board,
and [performance profiles](../docs/performance.md#regression-profiles).
The `test_tokenizer` and `test_speculative_flash` tags identify `lily-serve`
integration tests that compile documentation into their prompt fixtures.
Use the checkpoint specified in each test, including for documentation edits.
Renames include both paths. New runtime paths and shared infrastructure
select the whole matrix. Narrow rules cover exact executors and shared
gated attention. These are minimums. Check indirect consumers and add
unrepresented paths (e.g. embeddings, HTTP, vision and ANE). The full
matrix includes generation models only. Run each listed session with
the checkpoint environment in [CONTRIBUTING](../CONTRIBUTING.md#engine-conformance).
Run speculation only with a capable drafter. For packed Qwen4 replay use
`qwen4_packed_draft_replay` with `LILY_BATCH_DFLASH2=1`,
`LILY_DFLASH2_HYBRID=0` and both values of `LILY_DRAFT_GATE`.

To generate fresh-process plans install Aurora Bench and supply a private
JSON object mapping each selected profile's checkpoint and assistant keys
to absolute paths on the target. For example, a J313 with only the Inkling
case selected needs `{"inkling-iq2":"/models/Inkling-2-Mini-UD-IQ2_XXS.gguf"}`.
Use a new private output directory outside the checkout.

```sh
.venv/bin/python tools/bench/regressions.py --base "$BASE" --head "$HEAD" \
  --board j313 --machine "$MACHINE" --models "$MODELS_JSON" \
  --prepare "$LOCAL_STAGE" --remote "$REMOTE_STAGE"
```

Build each printed revision with `kb run -p lily-m5 --ref REV -- --bin lily-bench`.
Stage the resulting `lily-control` and `lily-candidate` beside the generated
manifest and inputs at the remote path. Verify their hashes before running.
Under a quiet benchmark lease run each case serially with
`hwlock run "$TOKEN" -- aurora-bench mac lily "$REMOTE_STAGE/$CASE/plan.json" --workdir "$REMOTE_STAGE/$CASE"`.
The selector never acquires hardware or declares a pass. Preserve the manifest,
binary hashes, results and thermal observations privately. Compare against
the [performance gates](../docs/performance.md#regression-profiles).

Test selection and profile generation with
`.venv/bin/python -m unittest discover -s tools/bench -p 'test_*.py'`.

## bench/engine_matrix.py

Runs prebuilt release conformance and interleaved A/B benchmark binaries on a
target machine. Discovers backends from `test_engine_conformance` and reads
each backend's [checkpoint variable](../CONTRIBUTING.md#engine-conformance):

```sh
.venv/bin/python tools/bench/engine_matrix.py \
  --backend qwen36 --backend gemma4 --speculation \
  --conformance ./test_engine_conformance --bench ./lily-bench \
  --baseline ./previous-lily-bench --prompt-text prompt.txt \
  --repeats 4 --max-regression 5 --output matrix.json
```

`--before-run` accepts a local hook (for example, maxing fans on `ewb-m5`)
before every test or benchmark. `--prompt-text` forwards a real text file to
`lily-bench` instead of the synthetic sequence. Baseline and candidate
alternate order across an even repeat count.

Each run writes `--tokens-out` inside a temporary directory and checks exact
`.u32` byte length (`(prompt_len + 1 + decode_steps) * 4`), trace metadata,
`model_id`, `decode_mode`, `decode_steps`, `token_digest`, throughput, and
(when speculating) `results.decode.tokens`, `drafted`, and `accepted`
(`accepted <= drafted`), recomputing the decode digest from the trace and
matching the plain run's required `first_token_id` against the prefill draw. Full `.u32` bytes (prompt, prefill draw, and decoded tokens),
`token_digest`, `model_id`, `decode_mode`, and speculative counts must agree
across repeats and binaries. Both binaries must support `--tokens-out`.
Reports include aggregate `counts`, `range_tok_s`, `paired` wins/ties/losses
and change ranges, and `prompt_kind`, while
keeping token IDs, digests, traces, and prompt path/text private. Host tests:
`.venv/bin/python tools/bench/test_engine_matrix.py`.

## bench/timeline.sh, bench/summarize.py, and bench/http_bench.py

- `bench/timeline.sh` + `bench/summarize.py`: runs an interleaved `lily-bench`
  matrix (1K / 8K / 32K prompts, 0 and 2 drafts, 3 repeats) across one or more
  commits, writing raw records under gitignored `docs/bench/<date>-<sha>/` and
  summarizing them into gitignored `docs/performance-timeline.md`.
- `bench/http_bench.py`: drives a running `lily` server (started with
  `--stats-db off`) over HTTP with fresh real-text prompts (`matrix`, `report`,
  `cache`) using `tools/bench/corpus.py`.

## bench/agent_bench.py

Runs SWE-bench Verified and Terminal-Bench 2.0 presets against a running `lily`
server via Harbor, logging per-request `timings` through a local passthrough
proxy alongside pass/fail results. Defaults to daemonless `--env podman`.
Unit tests (stdlib Python):
`python3 -m unittest discover -s tools/bench -p 'test_agent_bench.py'`.

## bench/expert_predictor.py

Offline PyTorch research script that trains and evaluates a whole-token
hidden-state expert predictor for `lily-cache-replay --prefetch`
([docs/low-ram-experts.md](../docs/low-ram-experts.md#a-whole-token-predictor-from-the-hidden-state)).
Keep traces, hidden states, and outputs outside the repository.

## e2e/

`speech.py --port PORT [--api-key-file FILE] /path/to/jfk.wav` checks a
running [speech server](../docs/speech-server.md) on loopback. Use the WAV
from NeMo-Speech.cpp's `test_files/asr/wav/test/` and start the server with
`--stats-db off`. The test exercises the multipart routes and compares chat
streaming with the complete response. It needs Python 3 and no extra packages.

End-to-end server test scripts (`e2e.sh`, `disk.py`, `durable.py`,
`longctx.py`, `vision.py`) exercising HTTP chat/completions, session
persistence, durable preambles, long context, and image inputs against a
`lily --stats-db off` instance.

## opencode-plugin-timings/

TUI status-row plugin for `opencode` 2 reading `GET /v1/timings`; see
[opencode-plugin-timings/README.md](opencode-plugin-timings/README.md).
