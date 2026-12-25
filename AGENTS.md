# Agent and contributor rules: aurora-lily

**Org rulebook:** https://github.com/aurora-silicon/agent-guidelines/blob/main/AGENTS.md (binding; this file only adds repo specifics).

- Default branch: `main`. Open pull requests against it from `feat/`, `fix/` or `wip/` branches.
- Reviews and merges: Core (https://github.com/aurora-silicon/agent-guidelines/blob/main/policy/access-tiers.md).

## Repo specifics

lily is a Vulkan (Mesa Borealis) and Apple Neural Engine (`accel/ane`) LLM
inference server for Apple Silicon running Aurora Linux. It serves twelve
model families — language, vision/multimodal, and embedding models — over an
OpenAI-compatible API from 16 GB laptops to 128 GB+ workstations.
`README.md` is the user-facing overview, `docs/architecture.md` the design,
`docs/server.md` the server and CLI reference, and `CONTRIBUTING.md` the
gates. Read the relevant one before changing a subsystem; they are kept
current.

### Layout

- `src/main.rs`: the `lily` server CLI (`clap`) and `lily wire` self-wiring
  subcommand. `src/lib.rs` lists the modules and mounts `src/vulkan.rs` as
  `pub mod metal` (legacy module name preserving the upstream dispatch API).
- `src/vulkan.rs`: Vulkan (Mesa Borealis) backend over `ash`, capability
  probing (M5 NAX `16x16x16` cooperative matrices, M4 `8x8x8` BF16 matrices,
  M1–M3 tiled SGEMM), buffer mapping (`VK_EXT_external_memory_host`), and
  zero-copy `dma-buf` / `SYNC_FILE` interop with ANE.
- `src/ane/`: Apple Neural Engine (`/dev/accel/accel*`) client, pure-Rust
  H16/H17 HWX compiler (`hwx.rs`), and dense FFN / mixer / shared-expert
  simultaneous ANE+GPU split prefill (`ffn/`).
- `src/graph_ir/`: `GraphModel` (`src/registry.rs`), the single unified
  generation engine combining the generic `LoadedGraph` runner (`runner/`)
  with exact-schedule executors (`qwen4exp_exec/`, `gemma4_exec.rs`,
  `inkling2_exec/`, `glimmer_exec.rs`, `glm53_exec.rs`, `deepseek4_exec.rs`,
  `mistral5_exec.rs`) plus declarative `lily-graph.json` self-wiring
  (`inspect`, `validate`, `optimize`, `wire`).
- `src/serve.rs` and `src/serve/`: the HTTP/1.1 server (`http`, `api`,
  `request`, `stream`, `tools`, `timings`, `embedding`). One engine thread
  owns the GPU and the model; HTTP threads parse requests and hand them over.
  The session cache (`session`, GPU tier) spills to the disk tier (`disk`);
  `batch` is continuous batching, `pin` manages `VK_EXT_pageable_device_local_memory`
  weight residency priorities, `dashboard` and `recorder` power the embedded
  dashboard and SQLite history.
- `src/experts/`: host-driven SSD `ExpertCache`, `ExpertStore`, dynamic idle
  KV/vision headroom borrowing (`expert_cache/plan.rs`), prefetching, and
  offline routing-trace replay (`cache_replay`).
- `src/dflash2.rs`, `src/dflash2_batch.rs`, `src/spec/`: DFlash / DFlash2
  parallel block-diffusion drafters, native MTP, DSpark, cost-aware Markov
  trees, and `ContextCopy` burst speculation.
- `src/kernels.rs`, `src/kernels/`: Rust dispatch wrappers. Compute shaders
  live in `src/kernels/vulkan/*.comp` (and `*.glsl` headers) and are compiled
  from GLSL to SPIR-V at build time by `crates/lily-shaders/build.rs` using
  `glslc` with a per-shader content-hashed cache (`LILY_SHADER_CACHE_DIR`).
- `src/bin/`: `lily-bench` (in-process engine benchmark), `lily-probe`
  (logits for parity checks), `lily-qwen38` (Qwen3.8 NLL/quality scoring),
  `lily-embed` (EmbeddingGemma 2 CLI), `lily-mistral-embed` (Mistral
  Multimodal Embed CLI), `lily-ane-probe` (ANE/Vulkan interop probe),
  `lily-inkling2` (Inkling 2 bring-up/bench), `lily-cache-replay`,
  `lily-render-chat`, and `lily-ssd-probe`.
- Unit tests live in `tests/unit/<module>.rs` and are included into their
  module with `#[path = "../tests/unit/<module>.rs"] mod tests;`. Put a new
  module's tests there, not inline. `tests/support/cpu_ref.rs` holds the f32
  CPU references every kernel is checked against.
- `tools/`: Python and shell helpers (`convert/`, `reference/`, `bench/`,
  `e2e/`, `opencode-plugin-timings/`); `tools/README.md` documents each.
- `docs/`: tracked architecture, server, performance, dashboard, expert-cache,
  and model guides (`git ls-files docs`). Dated reports, `docs/bench/`, and
  drafts are gitignored on purpose. Check with `git ls-files docs` before
  linking a doc from tracked text.

### Commands

```sh
cargo build --release --locked
cargo fmt
cargo clippy --release --locked --all-targets --all-features -- -D warnings
cargo test --profile release-test --locked     # needs a Vulkan device, no checkpoint
```

- Checkpoint tests are `#[ignore = "requires LILY_..."]`; run them with the
  matching checkpoint env var (`LILY_MODEL_DIR_FLASH`, `LILY_QWEN36_GGUF`,
  `LILY_GEMMA4_GGUF`, `LILY_GLM53_GGUF`, `LILY_DS4_GGUF`, `LILY_INKLING2_GGUF`,
  `LILY_GLIMMER_GGUF`, `LILY_MISTRAL5_DIR`, `LILY_GRAPH_IR_DIR`), `--ignored`,
  and `--test-threads=1`.
- Timing probes are `#[ignore = "timing only"]`:
  `cargo test --profile release-test --lib -- --ignored <name> --nocapture`
  (`docs/performance.md`, "Reproducing this").
- Python runs from the repo venv: `.venv/bin/python tools/...`.
- Environments without a Vulkan GPU (`/dev/dri`) or socket permissions cannot
  run GPU tests, `lily` runs, or HTTP tests; run those on an Apple Silicon
  Aurora Linux host.
- Versions come from `.tool-versions` and `rust-toolchain.toml`. Do not change
  either without asking.

The gates in `CONTRIBUTING.md` define "done": fmt, clippy, tests, a CPU
reference for every kernel change, numerics accounted for (bit-identical with
a test, or the reference comparison showing near-ties), and performance
claims from an interleaved A/B with repeats.

### Hardware and benchmarking

- **One instance.** Everything that loads model weights (`lily`, `lily-bench`,
  `lily-probe`, `lily wire --verify-gpu`, checkpoint tests) takes the
  per-account advisory lock `~/.cache/lily/instance.<host>.lock` (or
  `/dev/shm/lily-<uid>/instance.lock` for an account without a home) and
  exits 75 (`EX_TEMPFAIL`) while another process of the same account holds it.
  Two full models at once panicked a 128 GB machine (2026-09-12); never work
  around the lock.
- **Benchmarks are noisy** (3 to 4 % between identical binaries, GPU clocks,
  thermal throttling, page-cache state across large GGUF loads). Read
  `docs/performance.md` before measuring; compare interleaved (ABAB/ABBA), on
  mains power with fans maxed on actively cooled Macs, never against a number
  from an earlier session.
- **Test and benchmark servers** run with `--stats-db off`, so they neither
  take the dashboard's stored settings nor write into the service's history
  (`docs/server.md`, "Test and benchmark servers").

### Data

Recorded sessions are real client conversations. Traces, routing, hidden
states and anything derived from them stay outside the repository (see the
`.gitignore` patterns and `tools/README.md`); never commit them, quote them
in docs or commit messages, or copy them into tests. The dashboard and its
database store numbers only, never prompt text or token ids.

### Conventions

- Comments carry the why: every module starts with a `//!` header, doc
  comments state the reasoning, measurements with their date and
  cross-references into `docs/`. Full sentences. Dependency choices are
  explained in `Cargo.toml`.
- Errors with `anyhow` (`Context`, `ensure!`, `bail!`); no `unwrap()` in
  `src/` outside tests and binaries.
- Change the docs in the same change as the behaviour they describe
  (`docs/server.md` for flags and routes, `--help` text, `tools/README.md`).
  Small stale texts can be fixed and committed directly.
- Commit subjects name the area and say what it does now, e.g. `Disk tier:
  log each entry the maximum age expires`, `docs: ...` for documentation.
  Bodies are wrapped prose or bullets explaining why. The git identity is
  set in the repo; do not override it.
- History on `main` stays linear: rebase a branch onto `main` and
  fast-forward (`git merge --ff-only`); no merge commits.
- Before anything goes to `main`, a neutral independent review pass (a fresh
  subagent), its fixes as their own commit. Merges to `main` and pushes only
  with the owner's go. Dependencies (crates like `rayon`) are fine when they
  earn their place.

### Versions and releases

- The version lives in `Cargo.toml` (`lily --version` and `lily-bench`'s
  `crate_version` read it). It follows semver; while it is `0.x`, a minor
  bump (`0.2.0`) marks a breaking change and a patch bump everything else.
  Breaking is anything that makes a working setup fail or behave differently
  after an upgrade: a CLI flag removed, renamed or newly refused, an HTTP
  route or response changed, a checkpoint, disk-cache or stats-database
  format an older file no longer opens with, or a dashboard setting whose
  meaning changes. A forward migration of the stats database is not breaking,
  but it prevents a downgrade, and the release notes say so. The rest of
  `tools/` is not covered.
- The version changes only in a release commit, `Release: 0.2.0`, which
  carries `Cargo.toml` and `Cargo.lock` together and nothing else.
  `dashboard/package.json` and `tools/opencode-plugin-timings/package.json`
  are private; their versions are not maintained.
- A release is an annotated tag `vX.Y.Z` on that commit on `main` and a
  GitHub release (`gh release create`) whose notes summarise the changes
  since the previous tag. It ships no binary: lily is built from the tagged
  source. Upgrade notes (flags that are now refused, new files or threads,
  downgrade limits) belong in those release notes, not in `docs/`. Tags,
  releases and their uploads only with the owner's go, like pushes.

### The dashboard

`dashboard/` is a Vue 3 + Vite + TypeScript app served by lily at `/` and
embedded at build time from the committed `dashboard/dist`. After changing
anything under `dashboard/src`, run `npm test`, `npm run typecheck` and
`npm run build` in `dashboard/` and commit `dist` with it (`npm run
check:dist` fails otherwise). The contract is `dashboard/src/api/types.ts`;
the Rust side regenerates `dashboard/src/api/fixtures.ts` with
`LILY_UPDATE_FIXTURES=1`. Spec and contract: `docs/dashboard.md`.
