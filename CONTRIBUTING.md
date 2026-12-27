# Contributing

## Building

```sh
cargo build --release --locked
cargo fmt --all -- --check
cargo clippy --release --locked --all-targets --all-features -- -D warnings
```

`rust-toolchain.toml` pins the compiler. Compute shaders in
`src/kernels/vulkan/*.comp` are compiled from GLSL to SPIR-V at build time by
`crates/lily-shaders/build.rs` with `glslc`. Formatting is `rustfmt.toml`:
88 columns, edition-2024 style.

## Tests

Check shader compilation on a build host with `glslc`. The `lily-shaders`
build script compiles the production and test kernels to SPIR-V. It can
omit optional kernels that require unsupported compiler extensions.

```sh
cargo check --locked -p lily-shaders
```

Run the library tests on a Vulkan device (Mesa Borealis on Aurora Linux).
These exercise pipeline creation and dispatch for the paths the device
supports. Run one test at a time to keep GPU work from overlapping.

```sh
cargo test --profile release-test --locked -p lily --lib -- --test-threads=1
cargo test --profile release-test --locked -p lily-serve --lib -- --test-threads=1
```

The disk-cache tests exercise the production 8 GiB free-space margin.
Check `df -h "${TMPDIR:-/tmp}"` before running them. On a 16 GB Air the
default tmpfs can be smaller than the entire margin. Set `TMPDIR` to a
private directory on a volume with more than 8 GiB free for both builds.

The checkpoint-backed tokenizer and model tests read `LILY_MODEL_DIR_FLASH`
or backend-specific checkpoint variables. See the engine conformance
example below.

Two things to know before trusting a green run:

- **A skipped test reports `ok`.** libtest captures the stdout of passing
  tests, so a target that found no checkpoint and returned early looks exactly
  like one that ran. The duration is the tell: `0.00s` means it did nothing.
- **The tests share one GPU.** Pass `--test-threads=1` for anything that loads
  a model.

### Engine conformance

Run one backend at a time on a machine that can load its checkpoint.
The session case exercises interrupted prefill, growth, forks, decode
and disk restore where available. For rotation-capable loads it also
checks two interleaved sampled streams against serial runs. The
[engine matrix](tools/README.md#benchengine_matrixpy) can drive both
cases and interleaved performance comparisons. The speculation case needs a
drafter supporting at least two proposals. It checks rollback at each
acceptance boundary and seeded replay. An explicitly selected case fails
if the checkpoint or required capability is missing.

```sh
LILY_QWEN36_GGUF=/path/to/model.gguf cargo test --release --locked \
  --test test_engine_conformance -- --ignored --test-threads=1 qwen36::session
```

Use the module prefix alone (for example `qwen36::`) to run both cases.

The [generation registry](src/registry.rs) supplies the test names and
checkpoint variables. To list the backends built for this platform, run
`cargo test --locked --test test_engine_conformance -- --exact generation_backends --nocapture`.
This listing needs neither a GPU nor weights. For example, on Linux set
`LILY_GLIMMER_GGUF` to the Glimmer target file and `LILY_DFLASH2` to its
assistant directory for `glimmer::speculation`.

The [model port guide](docs/adding-a-model.md) walks through a generic
preset and an exact executor. Check registration with the checkpoint's
original architecture, then exercise the capabilities of each loaded
configuration. A successful load alone cannot verify session restore,
rollback or parked batches.

## Adding a kernel

Every kernel is checked against a plain-Rust f32 reference in
`tests/support/cpu_ref.rs`, not against a previous version of itself. A new
kernel needs its reference in the same change.

If a kernel has a shape-dependent route, the route needs a boundary test: the
predicate at each edge, and numeric agreement on both sides of it. A route that
silently falls back is worse than one that errors, because a benchmark of the
fallback reads as a benchmark of the kernel.

A pass holds its buffers by GPU address only, with no reference back to them,
so every buffer a pass reads must outlive the pass's completion. Production
code binds scratch and state tensors, which live as long as the session; a
test has to keep its inputs in locals, or the temporary is freed before the
GPU runs.

## The gates

Use the [change selector](tools/README.md#benchregressionspy) to plan the
minimum hardware matrix and generate interleaved GPU comparisons.

A change is ready when all of these hold.

1. `cargo fmt` leaves no diff.
2. `cargo clippy --release --locked --all-targets --all-features -- -D warnings`
   is clean.
3. Shader compilation and `cargo test --locked` pass. Run the Vulkan tests
   on hardware as described above.
4. Every new or changed kernel has a CPU reference test, and every
   shape-dependent route has a boundary test.
5. The numerics are accounted for. Either the change is bit-identical to what
   it replaces, and a test asserts that, or it is not, and then it carries its
   evidence: the 4-layer Hugging Face comparison in `tools/reference/`
   (argmax agreement and the worst shared-id logit gap), and, where outputs
   move, the demonstration that the divergences are near-ties rather than
   errors. "The digest changed" is not a finding on its own; which token
   changed and by what logit margin is.
6. Performance claims come from an interleaved A/B with repeats, not from a
   single run against an earlier number. See [docs/performance.md](docs/performance.md)
   for the noise band and what distorts a measurement.
