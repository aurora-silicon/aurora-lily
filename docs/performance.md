# Performance

How to benchmark, profile, and calibrate `lily` on Aurora Linux (Mesa Borealis
Vulkan + `drm/aurora` + `accel/ane`), what distorts measurements, where decode
and prefill time goes, and how to reproduce comparisons cleanly.

For current per-machine throughput tables across all twelve model families
(M5 Max, M4 Air, M1 Air/Max), see [README.md](../README.md#speed) and the
per-model guides in `docs/`.

## Regression profiles

[The GPU profiles](../tools/bench/profiles.py) freeze the workload, not a
throughput target. They describe available checkpoint sizes on four lab
boards. Runtime dispatch must still use actual device capabilities. Inputs
come from public source at `b17bc21eec33dec326da8b4dc82f3535f2f9afe0`.
Keep this commit available when using a shallow checkout. The tests pin the
input hashes so changing the runner cannot silently change its own benchmark.

| What could regress | Profiles and checkpoints | Evidence to require |
|---|---|---|
| KV sizing or expert eviction | Both Airs, `dense-q4` (Qwen3.5 4B Q4_K), `inkling-iq2` (Mini IQ2_XXS), `qwen4-iq1` (35B IQ1_M) | Check session bytes, rotation reserve and fitted expert slots alongside peak memory. Compare with the same memory cap. |
| Gated attention reduction order | Air Inkling, Max `inkling-q4` (Mini Q4_K_M), Max and Ultra `glimmer-q4` (1.5 30B Q4_K) with `glimmer-dflash2` | Check implicit sink and relative bias against CPU, then packed vs serial verification across a split boundary. Run both 16K inputs on Max. |
| Quantized projection selection | Max `glm-q2` (5.3 Flash), `deepseek-iq2` (V4 Flash IQ2_XXS), `gemma-q5` (4 26B A4B Q5_K_M) | Reject shared rows that cross a weight group. Exercise the non-Int8 fallback and DeepSeek's explicit paired route. |
| Rollback or batching | Both M5s `qwen4-oq8e` (35B oQ8e MTP), Ultra `mistral-nano` (95B A7B preview) | Check acceptance per invocation and interrupted replay. Run Qwen4 packed DFlash2 conformance separately with the gate on and off. |

The [executor cleanup](https://github.com/aurora-silicon/aurora-lily/pull/384)
compared that base with `d7f30774710f56539b69a1e198e4b79b615e667c` on
2026-12-27. On Max the two 16K inputs accepted 104/352 and 114/172 drafts
respectively. A single input would miss that difference in verification
work. These are historical observations, never acceptance targets for new
weights or a new revision.

Keep one unscored warmup pair and at least four alternating measured pairs.
Compare every output and accepted/proposed count including warmup within
each workload and machine. Check capabilities, prefill and decode separately.
Investigate even small consistent losses with reversed order and more pairs.
Discard interrupted runs, including failed fan refreshes. For sustained
16K Max runs the original comparison cooled for 22 seconds before each
process outside timing. Retain normal fan and thermal checks. GPU profiles
disable ANE and adaptive depth for repeatability. Add targeted ANE, HTTP,
embedding or other path checks whenever a change affects those paths.

When adding a specialization, record its selector, consumer profiles,
boundary test, fallback, exact comparison revisions and reason to revisit
it here. Keep private prompts, generated plans and machine logs out of git.

## Method

- **Interleaving (ABAB / ABBA).** Never compare a single run against an
  earlier session's number. Whenever comparing two binaries, flags, shaders,
  or commits, alternate them per repeat (repeat 1 of A then B, repeat 2 of B
  then A, etc.) so thermal soak, page-cache warmth, and DVFS drift affect both
  sides identically.
- **Repeats and noise reporting.** Run at least 3 repeats (4–6 for small
  differences) and report the **median** alongside the min–max range (or IQR)
  and pairwise win count.
- **Real text vs synthetic prompts.** Use real text (`lily-bench --prompt-text
  <file>`, `tools/bench/corpus.py`) whenever draft acceptance or MoE expert
  routing is under test; synthetic token sequences take different routing and
  acceptance trajectories than real code/prose and must not be compared with
  real-text runs.
- **Test servers run with `--stats-db off`.** Any `lily` server started for
  HTTP benchmarking must pass `--stats-db off` so stored dashboard overrides
  do not alter sampling/thinking flags and benchmark traffic does not pollute
  history ([server.md](server.md#runtime-settings)).

### The noise band and what distorts it

- **3 to 4% baseline variance.** Identical binaries commonly differ by 3–4%
  in decode throughput between runs. Treat smaller deltas as noise unless
  confirmed across interleaved pairs with consistent win counts.
- **Thermal throttling and fan discipline on Aurora Linux.**
  - On actively cooled Macs (e.g., 16" M5 Max `ewb-m5`), the default SMC auto
    fan curve lets the SoC reach 101–108 °C under sustained GPU compute and
    throttle. Before **each** individual benchmark, set `macsmc-hwmon` fans
    to maximum (`fan1_target = fan1_max`, `fan2_target = fan2_max`) because
    the kernel's fan-target lease expires back to SMC auto after ~2–3 minutes.
    Restore `0` (automatic control) after benchmarking.
  - On fanless Macs (M4 Air `ewb-m4`, M1 Air `ewb-m1`), sustained prefill or
    decode heats the SoC to 80–100 °C and drops clocks; always interleave
    candidates within the same thermal state (cool or heat-soaked) and note
    which state was measured.
  - On mains power, sustained full-GPU loads can exceed adapter wattage on
    long sweeps; check AC power and avoid comparing battery runs against AC.
- **Page-cache warmth and swap across large GGUF loads.** Weights are mapped
  read-only from the Linux page cache (`VK_EXT_external_memory_host`). The
  first run after boot or after loading a different 40–100 GB model pays NVMe
  page-fault costs. Warm the page cache (or take the second of back-to-back
  runs) and check `/proc/meminfo` (`MemAvailable`, `SwapFree`) before trusting
  a series.
- **Short prefills (1K) are clock-ramp noisy.** A sub-second 1K prefill right
  after load runs while the GPU is still ramping clocks. `lily-bench` executes
  an exact-shape warm-up prefill first, but 4K–8K prompts remain the reliable
  prefill metric.
- **Desktop compositor contention.** An active compositor or background GPU
  client time-slices Borealis compute queues and slows both prefill and decode
  (and adds tail jitter to speculative steps). Measure on an idle GPU or note
  desktop vs headless explicitly.
- **Per-kernel profiling inflates tiny dispatches.** `lily-bench
  --kernel-profile` submits each dispatch in its own command buffer, adding
  ~2–3 µs per dispatch and removing intra-level overlap (inflating decode by
  ~14% and verify passes by ~50–60%). Use `--kernel-profile` for relative
  kernel rankings and share breakdowns; use `--gpu-timing`, `LILY_ABLATE`, and
  unprofiled interleaved runs for wall-clock decisions.
- **Draft acceptance is trajectory-sensitive.** A 1-ULP rounding change can
  flip a single near-tie token and swing single-prompt acceptance by 10–20%.
  Judge numerical changes with `lily-probe` (teacher-forced logits / KL) and
  measure acceptance across multiple prompts.

## Where the decode step's time goes

Memory-bound decode is governed by the chain of barrier-separated dependency
levels rather than raw peak streaming bandwidth alone:

- **The level chain.** `lily-bench --gpu-timing` reports GPU pass spans, host
  marks, and dependency level counts (e.g., ~709–733 levels per step on
  48-layer Qwen3.8-Flash-Next). Pure unbarriered streaming approaches peak
  memory bandwidth, whereas barrier-separated streaming levels of 1–8 MB each
  lose ~2–4 µs per level to pipeline ramp-up and drain because the memory
  barrier drains all in-flight loads before the next level issues its weight
  reads. Tiny cache-resident glue levels (such as residual injects) sit inside
  that bubble and ablate to ~0 ms.
- **Marginal cost ablation (`LILY_ABLATE`).** Set `LILY_ABLATE=<groups>` to
  skip selected decode kernel groups and any levels only they occupy (output
  is garbage; the delta in production step time measures the group's true
  marginal cost inside the dependency chain):

  ```sh
  # Groups: hc, inject, gdn_proj, gdn_step, attn, head, ple,
  #         moe, router, shared, topk, gather, down, all
  LILY_ABLATE=moe lily-bench --model <dir> --prompt-len 1024 --decode-steps 64 --gpu-timing --json-out /tmp/ablate.json
  ```

- **Timeline and pass profiling.**
  - `LILY_PROFILE=1`: prints per-pass GPU time.
  - `LILY_VK_TRACE=<file>`: writes a pass-level timeline trace.
  - `lily-bench --kernel-profile`: prints per-kernel GPU milliseconds grouped
    by pass label.
  - `LILY_VK_SHADER_DIR=<dir>`: loads standalone `glslc`-compiled `.spv`
    overrides without rebuilding Rust (set `MESA_SHADER_CACHE_DISABLE=true` or
    a fresh `MESA_SHADER_CACHE_DIR` when iterating on shaders or drivers).

## Q8 verification on Vulkan

For single affine Q8 projections with 64 or 128 weights per group, eight Split-K
partitions, up to eight rows and a multiple of 16 output columns, the
cooperative-matrix kernels use a 4 KiB reduction buffer and one or two K64 chunks
per group. Lanes 0–15 load even activation rows and lanes 16–31 load odd
rows. The two halves exchange packed BF16 values and the completed activation
sums. The full tile uses 8 KiB. Both use the same order of additions.
Look for `_cmat_sk8_g64` or `_cmat_sk8_g128` in the verify profile for
BF16, F32 and fused hyper-connection outputs. Wider batches and partial column tiles keep the
general kernel. The `gemm_skinny_cmat_m_invariance_bits` test compares the
same rows with a full 16-row dispatch.

The register kernels distribute stores across lanes for two to four
activation rows when a full subgroup works on each weight row. The result
keeps the same subgroup sum. Look for `_lane_i8` in the verify profile.
Fused hyper-connection injection needs four streams and two weight rows
per lane. The fused MoE down projection also shares scale and bias loads
for K = 512, groups of 64 weights, eight routed slots, four streams and
full eight-column tiles with 32-bit weight offsets.

For prefill, a chunk with at least 1024 rows on the fused grouped INT8
path can use 64-row tiles in place of 32-row tiles when the gate, up and
down projections are all affine Q8. The scan and both block maps use the
same height as the GEMMs. A taller tile reuses expert weights across
more rows. Smaller chunks stay on 32-row tiles to avoid idle lanes
when each expert receives only a few rows.

## Against llama.cpp's Vulkan backend, per kernel

Measured 2026-11-16 on a 16-inch M1 Max (16-core G13 GPU, Aurora Linux, Mesa
Borealis) on the same GGUF (`gemma-4-26B-A4B-it`, Unsloth `UD-IQ2_M`),
comparing `lily` against `llama.cpp` `0.6.0-dev` (`65840ed`,
`GGML_VK_PERF_LOGGER=1`):

- Short-prompt decode: ~42 tok/s (`lily`) vs ~28 tok/s (`llama.cpp`).
- 4 452-token prompt: ~300 tok/s prefill / ~42 tok/s decode (`lily`) vs
  208 tok/s prefill / 22 tok/s decode (`llama.cpp`).

Per-kernel profiles decompose the 28.6 ms (`llama.cpp`) vs 9.3 ms (`lily`)
decode GPU sum into two structural differences:

1. **Fused quantized MoE and elementwise chains.** `llama.cpp` stages
   `IQ2`/`IQ4` weights through `GET_ROWS` (4.7 ms), runs expert weighted
   combine separately (4.0 ms), and GeGLU as another pass (2.4 ms). `lily`
   dequantizes `IQ2`/`IQ4` in-register inside fused MoE kernels (1.6 ms total)
   and fuses `q8x` activation quantization into the preceding elementwise
   pass (2.1 ms).
2. **Pre-quantized `q8x` dense matvecs.** `lily`'s `gemv_q5_k_q8x_m1` family
   spends 2.4 ms across 87 dispatches vs 7.0 ms for five unfused `Q5_K`
   matvecs in `llama.cpp`.

## Grouped attention in four-session decode

Grouping independent sessions by attention stage lets the GPU execute all four
sessions before a barrier. Median microseconds per step for synthetic
four-session attention on M5 Max (Aurora Linux, mains power, 2026-12-19) vs
serial per-session dispatch in the same pass (bit-identical outputs):

| Attention | Serial | Grouped | Time saved | Grouped wins |
|---|---:|---:|---:|---:|
| Gemma 4, 256-wide local heads | 47.5 | 21.5 | 54.8% | 28/30 |
| Gemma 4, 512-wide global heads | 75.2 | 33.0 | 56.1% | 30/30 |
| GLM 5.3, mixed sparse and causal | 255.1 | 182.4 | 28.5% | 30/30 |

Reproduce Gemma 4 with `cargo test --profile release-test --locked --lib --
--ignored --test-threads=1 --nocapture grouped_gemma_attention_timing`, and
GLM 5.3 DSA timing with `dsa_timing` (grouped GLM attention dropped from
1 542.7 µs to 1 439.6 µs on M4 Air).

## Startup calibration on Linux

Set `LILY_CALIBRATION_DIR` to a writable directory outside the checkpoint to
measure device-specific kernel, DFlash2, and ANE thresholds on the first
eligible load (off by default):

```sh
export LILY_CALIBRATION_DIR="$HOME/.cache/lily/calibration"
./target/release/lily --model "$model" --stats-db off
```

Both `lily` and `lily-bench` read and write this cache. Subsequent runs log
`calibration: loaded` and reuse measurements whenever the model files, load
options, Lily env vars, GPU/ANE device, driver version, and embedded shader
bundle match. Delete cached files to re-measure. Explicit memory limits,
`LILY_VK_SHADER_DIR`, tracing, profiling, and `LILY_ABLATE` skip startup
calibration; expert caches skip model probes so synthetic traffic never
pollutes saved expert usage.

- **Kernel selection:** on GPUs using the ordinary `Q5_K` decoder, probes the
  first 8 distinct eligible 2D GGUF shapes up to 64 MiB (`LILY_GEMV_PROFILE`
  takes precedence).
- **DFlash2:** measures target verify cost for 1..=5 proposals across 6
  alternating pairs, then validates candidate marginal costs with a 20-token
  greedy replay (requiring bit-identical tokens, `>= 5/6` wins, and median
  ratio `< 0.95`).
- **Nano ANE prefill:** compares GPU vs ANE at the current prompt-row
  threshold (trying half down to 32 rows on a clear win, or releasing ANE
  buffers on a full-chunk loss; requires `>= 5/6` wins and ratio outside
  `0.95..1.05`; `LILY_ANE_PREFILL_MIN_ROWS` pins the threshold manually).

## Offline Vulkan GEMV calibration

A release unit-test binary can autotune single-activation `Q5_K` projections
across four synthetic shapes (no checkpoint required):

```sh
LILY_TUNE_OUT="$PWD/gemv.json" cargo test --profile release-test --locked --lib -- \
  --ignored --exact --test-threads=1 --nocapture kernels::glm53::tests::gemv_autotune
export LILY_GEMV_PROFILE="$PWD/gemv.json"
```

The test alternates 8 pairs per shape, drops any variant whose output bits
differ, and accepts a winner only at `>= 6/8` wins and `> 1.05×` median
speedup. The JSON stores a fingerprint of the GPU, Vulkan driver, pipeline
cache UUID, and shader bundle. Setting `LILY_VK_SHADER_DIR` disables profile
loading; unset both `LILY_GEMV_PROFILE` and `LILY_CALIBRATION_DIR` to revert
to built-in defaults.

## Nemotron-H speech prefill

Nemotron Transcribe feeds about 12.5 projected rows per second of audio
into the decoder. Measure prompt ingestion separately from encoder time
and autoregressive generation. `lily-transcribe --format json` reports
`encode_s`, `prefill_s`, `decode_s` and `inference_s` under `timings`;
`load_s` is separate. The [speech benchmark](../tools/bench/nemotron_transcribe/README.md)
compares transcripts as well as timings.

For an interleaved comparison on the same binary and input, start a new
process with one of these overrides, leaving the others unset:

- `LILY_RELU2_GROUPED=0`: use per-slot expert products instead of grouping
  prompt rows by expert on matrix units.
- `LILY_INT8_MOE=0`: keep grouped products in BF16 instead of using INT8
  matrix units on eligible IQ4_NL and Q8_0 experts from 16 rows.
- `LILY_FA_D128=0`: use row-wise attention for 128-wide heads.
- `LILY_MAMBA2_STAGED=0`: use the unstaged Mamba2 scan.

The grouped and staged paths can change accumulation order, and INT8
also quantizes activations. Compare text, speaker labels and timestamps
before attributing a speed difference to a numerically equivalent run.
Use `lily-probe --follow` for a fixed-token decoder comparison. It does
not exercise the audio encoder.

Use the speech harness's `--compare` modes on a short utterance, a meeting
and a multi-window recording. The native MTP verifier always takes per-slot
expert reductions, even if the prompt is grouped: a rounding change at a
tie can change an accepted token. Check both draft counts and exact output.
The graph tests `runner_relu2_boundary` and `runner_d128_boundary` cover
routing; kernel tests compare against scalar references at tile edges.
Revisit the thresholds when matrix capabilities, quantization or verifier
batch sizes change. For the encoder, `LILY_PEE_GEMM_REF=1` forces the scalar
GEMM route; compare against the default with identical filterbank inputs.

## Reproducing this

### Measuring repeated edits

For wide context copies, compare the default with
`LILY_CONTEXT_COPY_SUBSTITUTE=0` on the same source and requested edits.
After two matching replacements within 256 tokens, the drafter waits for
at least four more matching tokens before proposing the replacement in
later copies. The ordinary copy and verification limits still apply.
Include a one-off correction and a fresh continuation as controls. Check
the output against the requested edit as well as the baseline, and
report greedy and sampled decode separately. A gain when rewriting
existing text does not predict throughput when writing new text.

### One cell (`lily-bench`)

`lily-bench` runs an exact-shape warm-up prompt followed by timed prefill and
decode:

```sh
./target/release/lily-bench \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  --prompt-len 4096 \
  --prompt-text README.md \
  --decode-steps 128 \
  --drafts 3 \
  --gpu-timing \
  --json-out /tmp/bench.json
```

Key flags (`lily-bench --help` lists all):

| flag | meaning |
|---|---|
| `--prompt-len N`, `--prompt-text F` | prompt length and real-text source (synthetic tokens when omitted) |
| `--warmup-text F` | distinct warm-up text so `ExpertCache` starts unadapted to the measured prompt |
| `--decode-steps N` | generated tokens (default 64) |
| `--drafts N`, `--dflash2 DIR` | speculative decoding with native MTP/DSpark or DFlash2 |
| `--sample --seed S` | checkpoint sampling defaults instead of greedy decoding |
| `--kv-cache FMT`, `--cached-states FMT` | attention KV (`q8`, `q4`, `nvfp4`, `nvfp4h`, `bf16`) and GDN checkpoint (`int8`, `exact`) formats |
| `--batch-rows N`, `--no-park` | measure multi-session shared decode steps (with or without parking) |
| `--tail-len N --tails K` | measure short follow-up prefill chunks after a `--prompt-len` prefix |
| `--memory-limit-gb G` | cap GPU allocation in GiB (engages `ExpertCache` when needed) |
| `--repack-q8`, `--repack-q4k` | repack `Q8_0` or `Q4_K` weights into `16×32` NAX tiles |
| `--lora DIR` | attach a runtime PEFT or MLX-LM LoRA adapter |
| `--ngram-preload` | preload paged n-gram table into page cache before timing |
| `--gpu-timing`, `--kernel-profile` | GPU pass timestamps / per-dispatch kernel breakdown |
| `--json-out PATH` | write structured JSON benchmark output |

### Micro-kernel hill-climbing and timing probes

- **Correctness-gated autotuning:** `tools/bench/hillclimb.py` sweeps runtime
  `LILY_*` knobs or shader `#define`s via `glslc` + `LILY_VK_SHADER_DIR`,
  gating every candidate on its CPU-reference unit tests and balanced `ABBA`
  timing ([tools/README.md](../tools/README.md#benchhillclimbpy)).
- **Standalone unit timing probes:** run any `#[ignore = "timing only"]` test
  directly:
  ```sh
  cargo test --profile release-test --locked --lib -- --ignored --test-threads=1 --nocapture <probe_name>
  ```
  (for example `level_size_bandwidth_probe`, `*_chain_timing`,
  `query_attention_timing`, `gdn_prefill_scan_timing`).

### Multi-backend and HTTP benchmarks

- **Conformance + interleaved A/B matrix:** `tools/bench/engine_matrix.py`
  runs prebuilt `test_engine_conformance` and interleaved `lily-bench`
  baseline vs candidate sweeps with optional `--before-run` thermal hooks
  ([tools/README.md](../tools/README.md#benchengine_matrixpy)).
- **Commit timeline:** `tools/bench/timeline.sh` + `tools/bench/summarize.py`
  interleave `lily-bench` cells across commits into gitignored `docs/bench/`.
- **End-to-end HTTP:** `tools/bench/http_bench.py` drives a running
  `lily --stats-db off` server across fresh real-text prompts and prompt-cache
  reuse cases.
