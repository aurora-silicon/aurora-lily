# tools

Python helpers around the Qwen3.8-Flash-Next port. They run from the project
venv (`uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python
mlx safetensors numpy torch torchvision pillow "transformers @ git+https://github.com/huggingface/transformers"`;
`torchvision` and `pillow` are for the vision reference: the checkpoint's image
processor is the torchvision-backed `Qwen2VLImageProcessorFast`).

## convert/convert_qwen38_flash_next.py

Converts the raw Hugging Face BF16 checkpoint into lily's
`qwen4_exp-affine-v1` layout (`docs/qwen38-flash-next-checkpoint-format.md`).

```sh
.venv/bin/python tools/convert/convert_qwen38_flash_next.py \
    --src ~/models/Qwen3.8-Flash-Next \
    --dst ~/models/Qwen3.8-Flash-Next-lily-q4 \
    [--layers 4] [--dry-run] [--ngram-bits 4 --ngram-group 32] [--no-mtp] [--no-vision] \
    [--q4-xl] [--q8 attn,gdn,shared,head,embed] [--q8-dense] [--q8-embed] [--draft-q4]
```

`--q4-xl` writes the q4-xl checkpoint (the README's "The model"):
it is `--q8 attn,shared,head,embed --draft-q4`. `--q8 GROUPS` stores a
comma-separated subset of the groups
`attn` (attention q/k/v/o), `gdn` (GDN projections), `shared` (shared expert),
`head` (`lm_head`) and `embed` (`embed_tokens`) at Q8 instead of Q4;
`--q8-dense` is an alias of `attn,gdn,shared,head` and `--q8-embed` of `embed`
(policy, sizes and per-token read cost in
`docs/qwen38-flash-next-checkpoint-format.md`). `--draft-q4` keeps the draft
head's path Q4 under an 8-bit `attn`, `shared` or `head`: its own attention
and shared expert stay Q4, and an 8-bit `lm_head` gets a Q4 copy,
`mtp.lm_head`, for the head's logits (+0.36 GB; the trunk keeps its 8-bit
head), so speculative decoding's draft steps read what they read on the
all-Q4 checkpoint. An appended `--mtp-only` run takes the policy the trunk
was converted with, `--draft-q4` included. The policy's unit tests run
without mlx or a checkpoint:
`.venv/bin/python tools/convert/test_convert_qwen38_flash_next.py`.

`mlx` needs a Metal device even for CPU arrays, so a real conversion cannot run
in a GPU-less sandbox; `--dry-run` never imports it. Measured on the M5 Max:

| run                    | output    | time |
|------------------------|-----------|------|
| full (48 layers)       | 103.1 GB  | 57 s |
| `--layers 4` (tests)   | 38.6 GB   | 20 s |
| `--layers 1` (smoke)   | 2.2 GB    | 2 s  |

Output categories for the full model: experts 67.95 GB, n-gram table 32.00 GB,
dense 2.45 GB, embeddings + LM head 0.72 GB, plus the draft head 1.48 GB and
the vision tower 0.90 GB (105.49 GB with both; the table above predates them).

Two optional parts can be appended to a finished conversion instead of being
written with it, each as its own shard family merged into the index and
`config.json`: `--mtp-only` for the draft head (`mtp-*.safetensors`, quantized
like the trunk) and `--vision-only` for the vision tower (`vision-*.safetensors`,
333 bf16 tensors copied byte for byte, 0.90 GB, in under a second). Both refuse
to run twice. `--no-mtp` and `--no-vision` drop the part from a full conversion,
and `config.json` then loses `vision_config` and the vision token ids so that it
matches the weights (`docs/qwen38-flash-next-checkpoint-format.md`).

```sh
.venv/bin/python tools/convert/convert_qwen38_flash_next.py \
    --src ~/models/Qwen3.8-Flash-Next --dst ~/models/Qwen3.8-Flash-Next-lily-q4 --vision-only
```

## convert/convert_agnes3_flash.py

Converts Agnes 3.0 Flash (`Agnes-AI/Agnes-3.0-Flash`, the open-weight Preview
checkpoint, BF16) into GGUF files of llama.cpp's `qwen35` architecture: the
trunk and `mtp-<name>.gguf` (the MTP block) beside it, as Qwen3.6's GGUFs come.
Agnes is Qwen3.5's dense decoder plus a second, 2048-wide SwiGLU in every
layer's MLP, so the file is an ordinary `qwen35` model that llama.cpp runs as
a reference. The module docstring lists every transform (norms stored as
`1 + w`, `-exp(A_log)`, value heads to ggml's tiled order, the MTP block's
naming). The vision tower is not converted.

```sh
.venv/bin/python tools/convert/convert_agnes3_flash.py \
    --src ~/models/Agnes-3.0-Flash --dst ~/models/Agnes-3.0-Flash-Q4_K \
    [--recipe q4_k|q8_0] [--layers 4] [--no-mtp] [--keep-inert] [--dry-run] [--jobs N]
```

Part of the Preview is untrained: layers 20-23 and 48-51 and every layer's
parallel branch hold initial values, with output projections near 1e-30
(found 2026-11-17). They add nothing to the residual stream, and the
converter leaves them out after checking that every output projection of the
part is below 1e-20 (`find_inert`): the file is a 64-layer model with a
17 408-wide MLP, Qwen3.5-27B's shape. A live branch would be folded into the
main MLP (two SwiGLUs on one input are one of the summed width, as Agnes's
SGLang patch does); `--keep-inert` converts everything (72 layers, 19 456 wide,
18.86 GB at `q4_k`). Use one output directory a conversion: lily takes the
first `mtp-*.gguf` beside a model, and the converter refuses a directory that
holds another conversion's.

Measured 2026-11-17 on x86-64 (32 cores, `--jobs 32`), sampling the total RSS
of the converter and its workers:

| recipe          | trunk    | MTP file | time  | peak RSS | types                                  |
|-----------------|----------|----------|-------|----------|----------------------------------------|
| `q4_k` (default)| 15.87 GB | 2.32 GB  | 322 s | 7.3 GiB  | Q4_K; `attn_k`, `attn_v`, `output` Q8_0 |
| `q8_0`          | 28.60 GB | 3.16 GB  | 136 s | 7.1 GiB  | Q8_0                                   |
| `q4_k --layers 4` | 2.94 GB | 2.32 GB | 63 s  | 7.2 GiB  | as `q4_k`                              |

The peak is the largest tensor in f32 (the embedding, 5.1 GB) plus bounded
work, whatever the core count, so a 36 GB machine converts too. Vectors,
norms and the conv kernel stay f32. The MTP file repeats the embedding, output
norm and LM head (llama.cpp's `--mtp-only` layout; lily maps only its
`blk.<n>` tensors). The worst relative RMS quantization errors are 7.7 %
(Q4_K) and 0.8 % (Q8_0), the GDN's small `ssm_alpha`/`ssm_beta`; the report at
the end lists them.

The quantizers are numpy ports of ggml's `quantize_row_q8_0_ref` and
`quantize_row_q4_K_ref`, the functions `llama-quantize` runs without an
importance matrix; on x86-64 their output was byte-identical to that C
compiled with `-ffp-contract=off` on random, heavy-tailed, sparse, constant
and zero blocks (2026-11-17). Workers quantize 2^16 values at a time: Q4_K's
search makes some 300 passes over its temporaries, and larger chunks fall out
of cache (2^22 values a chunk ran 8 M values a second over 14 workers, 2^16
94 M). The output is the same for any `--jobs`. gguf-py reads the files and
decodes every tensor of a converted layer to exactly the converter's values.
Only numpy is needed.

The tests need neither a checkpoint nor llama.cpp:
`.venv/bin/python tools/convert/test_convert_agnes3_flash.py`. They check the
quantizers against a scalar transliteration of the C, convert synthetic
4-layer checkpoints end to end (live and inert parts), and run a Gated
DeltaNet layer and the MLP in Hugging Face's convention on the source weights
against llama.cpp's on the converted ones (exact on an f32 conversion).

## reference/glm53/

For GLM 5.3 Flash ([docs/glm53.md](../docs/glm53.md)): `gguf_dump.py` prints a
GGUF's metadata and tensor table as JSON (`python3 -I gguf_dump.py FILE.gguf
[tokenizer.json]`, header only), and `gguf_dequant_golden.c` writes
`tests/goldens/gguf_dequant.bin`, the block decoders' golden values computed
with ds4's quantizer and formulas (build it against ds4's `gguf-tools/quants.c`;
the command is in the file's header). The model's own tool is the
`lily-glm53` binary (`compare`, `score`, `bench`, `spec`, `chat`).

## reference/hf_reference.py

Runs the model truncated to N layers on the CPU with transformers, either on
the raw BF16 weights (`--src`) or on lily's checkpoint dequantized back to bf16
(`--lily`), and writes a JSON golden: argmax at every position, top-8 logits
for the last positions. The n-gram table is gathered lazily from the shards.

```sh
.venv/bin/python tools/reference/hf_reference.py --lily <dir>-l4 --layers 4 \
    --tokens tools/reference/goldens/l4_capital_tokens.json --out golden.json
```

## Generation tools

`lily-probe` and `lily-bench` select the same generation backend as the
server for a checkpoint. The probe records greedy logits and can replay
a token sequence with `--follow`. The benchmark is greedy by default.
`--sample --seed N` uses the server's checkpoint defaults, including
`generation_config.json` when present. Warmup and measurement start with
separate penalty histories. `--batch-rows` measures a shared GPU decode
step and requires that capability on the loaded model.

## reference/compare.py

Compares a `lily-probe` record with a golden on the same token sequence
(teacher forcing): argmax agreement, top-8 overlap, logit gap on shared ids.

```sh
cargo run --release --bin lily-probe -- --model <dir>-l4 \
    --prompt "The capital of Switzerland is" --out lily.json
.venv/bin/python tools/reference/compare.py lily.json golden.json
```

Result on the 4-layer model, prompt "The capital of Switzerland is", 8 greedy
steps: against the dequantized weights lily agrees at 9/9 positions with a
worst shared-id logit gap of 0.26; against the raw bf16 weights 7/9, the rest
being quantization error.

When both records carry a full-vocabulary `logsumexp` (as `lily-probe` and the
MLX golden below do), it also reports KL(lily || golden), the log-probability
gap on lily's chosen token, and lily's top-1/top-2 margin, which shows whether
a flipped argmax was a near-tie.

## reference/mlx_parity.sh

Full-model parity against the MLX runtime in
`models/qwen38-flash-next-mlx/` on `Qwen3.8-Flash-Next-mlx-4bit-g3264`, whose
tensors are byte-identical to lily's checkpoint except the norms (MLX stores
`bf16(1 + w)`, lily `w`). lily runs first; the MLX side
(`tools/mlx_reference.py` there) replays lily's prompt as a prefill and lily's
chosen tokens through its decode path, so both engines take the same path over
the same tokens. One model at a time: each phase is its own invocation and
refuses to start while another engine runs. Records go to
`docs/bench/mlx-parity/`.

```sh
tools/reference/mlx_parity.sh prompts   # once, CPU only
tools/reference/mlx_parity.sh lily
tools/reference/mlx_parity.sh mlx
tools/reference/mlx_parity.sh compare
```

Noise floors and interventions replay the base lily record (`lily-probe
--follow`, teacher forcing on both the embedded and the hashed token) and are
set against each other with `reference/compare_runs.py`, which reports the
median and tail of the per-position KL, since a few near-tie positions carry
most of a mean:

```sh
FOLLOW=1 LILY_TAG=_c2048 LILY_PREFILL_CHUNK=2048 tools/reference/mlx_parity.sh lily
MLX_TAG=_p1024 MLX_PREFILL=1024 tools/reference/mlx_parity.sh mlx
PAIRS="base:mlx mlx:mlx_p1024 base:lily_c2048" tools/reference/mlx_parity.sh runs
```

`MLX_INTERNALS=1` also records, on every decode step, each attention layer's
selected blocks, each MoE layer's routed experts with the router's margin, and
layer 47's block scores (the layer whose scores `lily-probe` dumps).

Result (2026-09-29, nested prefixes of one text at 1K to 32K, 128 steps): lily
and MLX differ by a mean KL of about 2.2e-3 at every length, the same as MLX
against itself with a different prefill chunk; lily is bit-identical across
prefill chunk sizes. The spread comes from near-tie discrete decisions: two
MLX runs pick different top-10 experts in 20 % of layer-steps (router margins
around 0.01) and dispute up to 42 of 512 sparse blocks at layer 47, exactly as
many as lily and MLX do.

## reference/hf_vision_reference.py, compare_vision.py, make_images.py

The vision counterpart (docs/architecture.md, "How the tower was verified"). `make_images.py`
writes the four synthetic test images in `reference/images/` (333 x 777,
640 x 480, 1920 x 1080, 3840 x 2160; `images.json` has their sha256).
`hf_vision_reference.py` produces one golden per comparison in the plan from
`Qwen4ExpForConditionalGeneration` and its parts: `preprocess` (pixel_values,
image_grid_thw), `tower` (`Qwen4ExpVisionModel` in float32 on the CPU),
`positions` (expanded input_ids, 3-axis position_ids, rope_deltas) and
`forward` (4-layer logits with the image, or the text-only control), plus
`measure-preprocess` and `measure-tower`, which write the tolerance floors to
`goldens/vision_tolerance_floors.json`. Every golden records the pixel cap it
was made with; the default is lily's server-side cap, `--image-max-pixels
2097152` (2 048 tokens) and `--image-min-pixels 65536`. Full tensors go to
`goldens/large/` (not tracked); the JSON keeps shape, sha256, statistics and a
seeded 4 096-element sample.

`lily-vision-probe` is the Rust side of comparisons 1 and 2. With `--model`
it loads only the tower from a converted checkpoint, runs it over a golden's
`pixel_values` (the matching
`goldens/large/preprocess_<img>_cap<max>.pixel_values.npy`, or `--pixels`),
and writes the merged and pre-merger outputs as `.npy` plus a candidate JSON in
the golden format, carrying the golden's own sample indices. `--repeat` times
the runs, `--kernel-profile` prints GPU ms per kernel, `--blocks N` stops after
N transformer blocks for block-by-block comparisons.

With `--image <png or jpeg>` it runs lily's own preprocessing
(`src/qwen4exp/image.rs`) under `--max-pixels` (default 2 097 152) and
`--min-pixels` (default 65 536), writes a `preprocess` record plus
`<out>.pixel_values.npy` for comparison 1, and reports the time it took. The
record takes its sample indices from `--preprocess-golden`, or from the
`hf_vision_preprocess_<img>_cap<max>.json` next to `--golden` when that is
given; without either the sample is an even stride and the comparison needs
the `.npy` files. With `--model` as well, the tower then runs on lily's own
pixel rows (the grid must match the tower golden's, so use the golden's cap)
and the preprocess record goes to `<out stem>.preprocess.json` next to the
tower record (`--preprocess-out` overrides). No GPU is touched without
`--model`.

```sh
# comparison 2 on the reference's pixel_values
cargo run --release --bin lily-vision-probe -- --model <dir>-l4 \
    --golden tools/reference/goldens/hf_vision_tower_333x777_cap2097152.json --out lily_tower.json
.venv/bin/python tools/reference/compare_vision.py lily_tower.json tools/reference/goldens/hf_vision_tower_333x777_cap2097152.json

# comparison 1 alone, no GPU
cargo run --release --bin lily-vision-probe -- --image tools/reference/images/333x777.png \
    --preprocess-golden tools/reference/goldens/hf_vision_preprocess_333x777_cap2097152.json --out lily_pre.json
.venv/bin/python tools/reference/compare_vision.py lily_pre.json tools/reference/goldens/hf_vision_preprocess_333x777_cap2097152.json

# comparisons 1 and 2 end to end: the tower on lily's own pixel rows
cargo run --release --bin lily-vision-probe -- --model <dir>-l4 --image tools/reference/images/333x777.png \
    --golden tools/reference/goldens/hf_vision_tower_333x777_cap2097152.json --out lily_tower.json
.venv/bin/python tools/reference/compare_vision.py lily_tower.preprocess.json tools/reference/goldens/hf_vision_preprocess_333x777_cap2097152.json
.venv/bin/python tools/reference/compare_vision.py lily_tower.json tools/reference/goldens/hf_vision_tower_333x777_cap2097152.json
```

The Rust unit tests in `tests/unit/qwen4exp/image.rs` run comparison 1 on
the five committed preprocess goldens from `cargo test` without Python; the
exact check against Pillow's own `Image.resize` output reads raw dumps from
`LILY_PIL_RESIZE_DIR` when set (`pil_<stem>_<w>x<h>.rgb`, with `<stem>.png`
beside them or a test image of that name).

```sh
.venv/bin/python tools/reference/hf_vision_reference.py preprocess --src ~/models/Qwen3.8-Flash-Next \
    --image tools/reference/images/333x777.png
.venv/bin/python tools/reference/hf_vision_reference.py tower      --src ... --image ...
.venv/bin/python tools/reference/hf_vision_reference.py positions  --src ... --image ...
.venv/bin/python tools/reference/hf_vision_reference.py forward    --src ... --lily <dir>-l4 --image ... --greedy 4
.venv/bin/python tools/reference/compare_vision.py lily_record.json tools/reference/goldens/hf_vision_tower_333x777_cap2097152.json
```

`compare_vision.py` judges a candidate in the same JSON format: comparisons 1
and 2 within tolerance (max abs and rel error, cosine, relative L2, fraction
within tolerance), comparison 3 exactly, comparison 4 through `compare.py`.
The facts lily's implementation has to reproduce, with the tolerances and the
numbers behind them, are in `reference/VISION.md`.

## reference/mistral5_reference.py

Linux NumPy reference for [Mistral 5 Nano](../docs/mistral5.md). Takes
a native checkpoint directory and a JSON list of token IDs or a
`lily-probe` record. With a record it checks the GPU's top logits at each
step, feeding the probe's chosen token. The CPU reads just the routed
experts and holds Lily's instance lock. With a token list, add
`--drafts 3` to print the greedy chain from the original BF16 MTP head.
Keep the prompt short. To check the original float path on a resident
Nano checkpoint, run `lily-probe` with `LILY_NANO_MATRIX=0` and
`LILY_ANE_PREFILL=0`. See [matrix prefill](../docs/mistral5.md#matrix-prefill)
for the default path and the full checkpoint comparison.

## reference/mistral_embed_reference.py

Generates PyTorch `bf16` and `f32` reference embeddings (text, images, and
16-frame video) for `Mistral-Multimodal-Embed-1B` so `lily-mistral-embed parity` can
check cosine similarity and exact tokenization (`docs/mistral-embed.md`).

```sh
python3 tools/reference/mistral_embed_reference.py \
    --model ~/models/Mistral-Multimodal-Embed-1B \
    --image image_00.jpg --image image_01.jpg --video video_02.mp4 \
    --out pytorch_golden.json
```

## bench/timeline.sh and bench/summarize.py

The performance timeline. `timeline.sh` runs
the fixed `lily-bench` matrix (1K / 8K / 32K prompts, 0 and 2 drafts, 96
tokens, 3 repeats; synthetic tokens, or the first tokens of a text file with
`--prompt-text FILE`, which is how the matrix is run now) at one or more
commits (`--commit <rev>`, older commits are
built in worktrees under `target/timeline/`, `HEAD` is the working tree),
writes every run's JSON, a `.env.txt` snapshot (swap, paging, thermal level)
and a `run.json` into `docs/bench/<date>-<sha>/`, and calls `summarize.py` to
regenerate the tables in `docs/performance-timeline.md`. Both the records and
that document are local measurement output: they are not tracked, and
`summarize.py` creates the document when it is missing. The published
numbers and the method behind them are in `docs/performance.md`.
Several commits are interleaved per repeat so drift
affects them equally; `--cooldown SEC` idles between runs. Run it by hand on
mains power; it refuses to start on battery unless told `--allow-battery`, and
nothing runs it automatically. About 10 minutes per commit. `summarize.py`
needs only the system `python3`; both work with macOS bash 3.2.

```sh
tools/bench/timeline.sh --note "what changed"                        # working tree
tools/bench/timeline.sh --commit f5b3317 --commit HEAD --cooldown 20  # compare two commits
tools/bench/timeline.sh --commit 37cc34c --commit HEAD --prompt-text docs/bench/prompts/p0.txt  # on real text
tools/bench/timeline.sh --dry-run --commit HEAD                       # print the commands only
```

## bench/expert_predictor.py

Trains and evaluates a whole-token expert predictor for the expert cache,
leave one session out: position p's final hidden state predicts position
p+1's routing at every layer. It reads recorded sessions as
`lily-trace-routing --hidden` writes them and writes predictions that
`lily-cache-replay --prefetch 0:TOP --pred-width 40` replays; method and results in
`docs/low-ram-experts.md`, "A whole-token predictor from the hidden state".
Runs on the GPU through PyTorch's MPS backend, about 2.5 minutes per held-out
session of about 450 000 training positions. The hidden states are as
sensitive as the sessions they come from (they can largely be inverted back
to tokens): keep the traces, the hidden states and the output directory
outside the repository.

```sh
.venv/bin/python tools/bench/expert_predictor.py <traces> <hidden> <out> \
    --usage tools/bench/expert-usage-qwen38-flash-next.json \
    --sessions t04,t05,t12 [--ids] [--cold 8] [--epochs 2] [--only t04]
```

## bench/agent_bench.py

Runs SWE-bench Verified and Terminal-Bench 2.0 presets against a running lily
(or OpenAI-compatible) server via Harbor (`harbor` or `uvx --from harbor harbor`),
forwarding requests through a local passthrough proxy so lily's per-request
`timings` (decode/prefill tok/s, KV cache hit rate, speculative draft acceptance)
are logged alongside Harbor's pass/fail results. Defaults to `--env podman`
(daemonless) when available and supports cloud sandboxes (`--env modal`,
`--env daytona`) so no Docker daemon is required. Presets: `swe-mini` (35 SWE-bench
Verified tasks), `tb2-mini` (25 TB 2.0 tasks), `tb2-full` (all 89 TB 2.0 tasks),
`fast` (25 SWE + 15 TB 2.0, ~1.5–2.5 h), and `full` (50 SWE + 89 TB 2.0, overnight).
Unit tests need only stdlib Python:
`python3 -m unittest discover -s tools/bench -p 'test_agent_bench.py'`.

```sh
python3 tools/bench/agent_bench.py fetch-swe-mini
python3 tools/bench/agent_bench.py run --preset fast --env podman --url http://127.0.0.1:8000 --label qwen38-q4xl
python3 tools/bench/agent_bench.py report docs/bench/2026-*-qwen38-q4xl-*
```

## bench/build_engine_tests.py

Package a test build for a GPU host with no source checkout. The script
reads Cargo's artifact messages to select the library and conformance
executables from the current build. It includes the matrix runner and
tracked test fixtures. Checkpoints and optional local reference dumps
stay outside the archive.

```sh
.venv/bin/python tools/bench/build_engine_tests.py --output engine-tests.tar.gz
```

For an AArch64 Linux target, use a cross compiler and Cargo's
`aarch64-unknown-linux-gnu` target. For example, on the build farm run

```sh
kb run --get engine-tests.tar.gz -- env \
  CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
  AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar \
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
  CARGO_PROFILE_TEST_DEBUG=0 python3 tools/bench/build_engine_tests.py \
  --target aarch64-unknown-linux-gnu --output /work/engine-tests.tar.gz
```

Extract the archive into an empty directory on the test host. Keep
`lily-test-data` beside `lily-unit`. Use the default build for focused
checks such as `./lily-unit --test-threads=1 dflash2::`. For a full
`./lily-unit --test-threads=1` run, prefer `--release` at build time.
Some CPU references are slow in debug builds. Disk tests exercise the real
8 GiB free-space margin. If the host's temporary filesystem is smaller,
use a private directory on a volume with more space.

```sh
scratch=$(mktemp -d /var/tmp/lily-tests.XXXXXXXX) || exit 1
trap 'rm -rf -- "$scratch"' EXIT
TMPDIR="$scratch" ./lily-unit --test-threads=1
```

Run `./test_engine_conformance --exact generation_backends --nocapture`
to list checkpoint variables before running the matrix. For performance
comparisons use the release bundle, which also contains `lily`,
`lily-bench` and `lily-probe` from the same Cargo invocation.

## bench/engine_matrix.py

Run prebuilt release binaries on the target machine. Set each selected
[checkpoint variable](../CONTRIBUTING.md#engine-conformance). The matrix
discovers the backends from the conformance executable. Rebuild an older
executable if it lacks the `generation_backends` test. Without `--backend`
the matrix requires every backend compiled for that platform.

```sh
.venv/bin/python tools/bench/engine_matrix.py \
  --backend qwen36 --backend gemma4 --speculation \
  --conformance ./test_engine_conformance --bench ./lily-bench \
  --baseline ./previous-lily-bench --repeats 4 --max-regression 5 \
  --output matrix.json
```

Omit `--speculation` for base checkpoints. Omit both benchmark executables
to run only conformance. Each case runs serially and requires exactly
one passing test. `--before-run` accepts a local executable for thermal
controls before every test or benchmark. Discovery skips this hook.
Baseline runs alternate order with the candidate. Require an even repeat
count for balanced comparisons.
A missing checkpoint, failed test, changed greedy digest, invalid speed
or median throughput loss beyond the percentage threshold fails the run.

The JSON records workload sizes, pass status, checkpoint capabilities
when available, prefill and decode samples and medians. The script uses
synthetic prompts and discards the temporary raw benchmark reports.
Run the host tests with `.venv/bin/python tools/bench/test_engine_matrix.py`.

## bench/hillclimb.py

Correctness-gated GPU micro-kernel hill-climber and autotuning harness
(`mlx.fast` / `dwijen.com` style). Searches over runtime dispatch parameters
(`LILY_*` env vars, zero rebuild per candidate), Vulkan shader compile-time
defines (`glslc` + `LILY_VK_SHADER_DIR`), or full `kb` incremental rebuilds
via coordinate ascent, exhaustive grid search, or evolutionary hill-climbing.

Every candidate must pass its CPU-reference / bit-exact unit test filter
(`passed > 0`, `failed == 0`) before being accepted, and timing always uses
balanced interleaved A/B execution (`ABBA`) with median, IQR, and win-count
reporting to reject thermal and DVFS drift. Reports default to `/tmp` (or
`--out-json` / `--out-md`) so the repository stays clean.

Built-in presets (`--preset quant|qwen-gguf|moe|norm|sample|all`) cover the
shared decode, MoE, normalization, argmax, and sampling kernels. Runs locally
against `lily_unit` or remotely over `hwlock ssh <token>`:

```sh
# Sweep all shared-kernel presets on a leased Mac
python3 tools/bench/hillclimb.py \
    --preset all --hwlock-token <token> \
    --binary /var/tmp/lily_unit --repeats 4 \
    --out-json /tmp/hillclimb.json --out-md /tmp/hillclimb.md

# Custom shader compile-constant sweep (recompiles only the target .comp)
python3 tools/bench/hillclimb.py \
    --binary ./lily_unit \
    --probe-test kernels::norm::tests::norm_decode_hillclimb_timing \
    --verify-test kernels::norm::tests:: \
    --shader-src src/kernels/vulkan/norm.comp \
    --shader-kernel add_rmsnorm_bf16_vec4 \
    --shader-define MY_UNROLL=2,4:2
```

Host unit tests need only stdlib Python:
`python3 -m unittest discover -s tools/bench -p 'test_hillclimb.py'`.
