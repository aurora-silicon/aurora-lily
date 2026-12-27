//! Check the production generation interface on real weights. Run one backend
//! with e.g. `cargo test --release --locked --test test_engine_conformance --
//! --ignored --test-threads=1 qwen4exp::`. Set that module's checkpoint variable
//! first. Select just `qwen4exp::session` for a checkpoint without a drafter.
//!
//! Backends come from the production registry. A missing file, the wrong
//! architecture or a missing requested head must fail an explicitly run test.

use std::cell::Cell;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use lily::engine::{
    DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi, SnapshotApi,
    VisionMode,
};
use lily::kernels::sample::SamplingParams;
use lily::metal::MetalContext;

macro_rules! backend {
    ($name:ident, $model:ty, $var:literal, $disk:literal) => {
        mod $name {
            #[test]
            #[ignore = $var]
            fn session() -> anyhow::Result<()> {
                super::checkpoint::<$model>($var, false, $disk)
            }

            #[test]
            #[ignore = $var]
            fn speculation() -> anyhow::Result<()> {
                super::checkpoint::<$model>($var, true, false)
            }
        }
    };
}

macro_rules! cases {
    (@rows [] $($(#[$attr:meta])* $name:ident, $model:ty, $var:literal,
        $disk:literal, $pat:pat,)*) => {
        $(
            $(#[$attr])*
            backend!($name, $model, $var, $disk);
        )*

        // All built-in generation families share a GraphModel. Match the
        // checkpoint itself, before that distinction is erased by dispatch.
        fn check_family(var: &str, arch: &str) -> Result<()> {
            match var {
                $($(#[$attr])*
                    $var => ensure!(
                        matches!(arch, $pat),
                        "{var} points to {arch}, expected {}",
                        stringify!($name)
                    ),)*
                _ => anyhow::bail!("unknown checkpoint variable {var}"),
            }
            Ok(())
        }

        // Let the matrix discover the exact set compiled into this binary,
        // including platform-specific backends, without a GPU or weights.
        #[test]
        fn generation_backends() {
            let rows = [
                $($(#[$attr])* (stringify!($name), $var),)*
            ];
            assert!(!rows.is_empty());
            println!("LILY_BACKENDS={}", serde_json::to_string(&rows).unwrap());
        }
    };
}

lily::generation_backends!([cases]);

fn checkpoint<Expected: LanguageModel>(
    var: &str,
    speculative: bool,
    disk: bool,
) -> Result<()> {
    let path = std::env::var_os(var).with_context(|| format!("set {var}"))?;
    let path = Path::new(&path);
    let arch = lily::registry::checkpoint_architecture(path)?;
    check_family(var, &arch)?;
    run::<Expected>(path, speculative, disk)
}

#[test]
fn conformance_distinguishes_families_using_the_same_engine() {
    let families = [
        ("LILY_MODEL_DIR_FLASH", &["qwen4_exp", "qwen4_moe"][..]),
        (
            "LILY_QWEN36_GGUF",
            &["qwen35", "qwen35moe", "qwen3_5", "qwen3_5_text", "qwen3_5_moe"],
        ),
        ("LILY_GRAPH_IR_DIR", &["graph_ir"]),
        ("LILY_GEMMA4_GGUF", &["gemma4", "gemma4_text"]),
        ("LILY_GLM53_GGUF", &["glm5-next", "glm5_next"]),
        ("LILY_DS4_GGUF", &["deepseek4", "deepseek_v4"]),
        ("LILY_INKLING2_GGUF", &["inkling2", "inkling2_loop"]),
        ("LILY_GLIMMER_GGUF", &["muse-glimmer"]),
        #[cfg(target_os = "linux")]
        ("LILY_MISTRAL5_DIR", &["mistral5_nano"]),
    ];
    for (expected, aliases) in families {
        for alias in aliases {
            for (var, _) in families {
                assert_eq!(
                    check_family(var, alias).is_ok(),
                    var == expected,
                    "{var} with {alias}"
                );
            }
        }
    }
}

// The machine-wide lock is per process. Also serialize test threads if a
// caller omits --test-threads=1, including tests of different architectures.
static GPU: Mutex<()> = Mutex::new(());
const DRAFTS: usize = 2;
const SAMPLED: SamplingParams = SamplingParams {
    temperature: 0.8,
    top_k: 8,
    seed: 42,
    frequency_penalty: 0.25,
    ..SamplingParams::greedy()
};

fn run<M: LanguageModel>(path: &Path, speculative: bool, disk: bool) -> Result<()> {
    let _guard = GPU.lock().unwrap_or_else(|err| err.into_inner());
    lily::instance::acquire()?;
    let ctx = MetalContext::new()?;
    let options = LoadOptions {
        mtp_drafts: if speculative { DRAFTS } else { 0 },
        // Restore comparisons below require bitwise identical logits. The
        // default INT8 snapshot intentionally rounds recurrent state. Leave
        // LILY_CACHED_STATES unset or set it to exact for this suite.
        cached_states: lily::kernels::state_codec::CachedStates::Exact,
        vision: VisionMode::Off,
        ..Default::default()
    };
    let model = M::load(&ctx, path, &options)?;
    let capabilities = lily::engine::Capabilities::of(&model, 128, 0);
    if speculative {
        ensure!(capabilities.draft_tokens >= DRAFTS, "requires a two-token drafter");
    }
    if disk {
        ensure!(capabilities.disk, "missing disk support");
    }
    let chunk = capabilities.prefill_chunk.context("missing prefill chunk size")?;
    ensure!(chunk > 0, "zero prefill chunk size");
    let scratch = model.new_scratch_with_capacity(&ctx, chunk + 128)?;
    let mut engine = Engine { ctx: &ctx, model: &model, scratch };
    engine.interrupt(chunk, speculative)?;
    if speculative {
        engine.rollback()?;
    }
    engine.session()?;
    if !speculative && capabilities.rotation_bytes.is_some() {
        engine.rotation()?;
    }
    Ok(())
}

// Keep test data independent of tokenizer files and recorded conversations.
fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| 1000 + ((i * 7919) % 16_384) as u32).collect()
}

struct Engine<'a, M: LanguageModel> {
    ctx: &'a MetalContext,
    model: &'a M,
    scratch: M::Scratch,
}

struct Output {
    token: u32,
    logits: Vec<f32>,
}

impl Output {
    // Compare only identical execution shapes. In particular, a verify pass
    // and a single-row decode need not have bit-identical matrix reductions.
    fn check(&self, other: &Self, case: &str) {
        assert_eq!(self.token, other.token, "{case}");
        assert_eq!(self.logits.len(), other.logits.len(), "{case}");
        for (i, (&a, &b)) in self.logits.iter().zip(&other.logits).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{case}, logit {i}: {a} vs {b}");
        }
    }
}

impl<M: LanguageModel> Engine<'_, M> {
    fn draw(&mut self, state: &mut M::State, tokens: &[u32]) -> Result<Output> {
        let pos = state.pos();
        let draw = Draw { params: &SamplingParams::greedy(), step: 0 };
        self.scratch.begin_request();
        self.model.prefill(self.ctx, state, &mut self.scratch, tokens, Some(draw))?;
        assert_eq!(state.pos(), pos + tokens.len());
        self.output(0)
    }

    fn output(&self, slot: usize) -> Result<Output> {
        let token = self.scratch.next_token().to_u32()?[slot];
        let logits = self.scratch.logits().to_f32()?;
        assert_eq!(logits.len(), self.model.vocab_size());
        let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(best.is_finite() && logits.iter().all(|x| !x.is_nan()));
        assert!(logits.iter().any(|&x| x < best), "flat logits");
        assert_eq!(logits[token as usize], best, "greedy draw");
        Ok(Output { token, logits })
    }

    fn interrupt(&mut self, chunk: usize, speculative: bool) -> Result<()> {
        let tokens = prompt(chunk + 7);
        let mut run = |cancel| -> Result<_> {
            let mut state = self.model.new_state(self.ctx, tokens.len() + 32)?;
            if cancel {
                let mut feed =
                    |state: &mut M::State, part: &[u32], stop: &dyn Fn() -> bool| {
                        self.model.prefill_until(
                            self.ctx,
                            state,
                            &mut self.scratch,
                            part,
                            None,
                            stop,
                        )
                    };
                assert_eq!(feed(&mut state, &tokens, &|| true)?, 0);
                assert_eq!(state.pos(), 0);
                let started = Cell::new(false);
                let fed = feed(&mut state, &tokens, &|| started.replace(true))?;
                assert_eq!(state.pos(), fed);
                assert_eq!(fed, chunk, "stopped before the second chunk");
                let tail = &tokens[fed..];
                assert_eq!(feed(&mut state, tail, &|| false)?, tail.len());
            } else {
                self.model.prefill(
                    self.ctx,
                    &mut state,
                    &mut self.scratch,
                    &tokens,
                    None,
                )?;
            }
            assert_eq!(state.pos(), tokens.len());
            let output = self.draw(&mut state, &[963])?;
            let sampled = if speculative {
                self.model.reset_draft_rng(&mut state);
                let drafts = self.model.draft_initial(
                    self.ctx,
                    &mut state,
                    &mut self.scratch,
                    output.token,
                    DRAFTS,
                    &SAMPLED,
                    1,
                )?;
                // Confidence gates may decline proposals. The forced greedy
                // checks below always verify a full two-draft block.
                let draws =
                    self.verify(&mut state, output.token, &drafts, 0, &SAMPLED)?;
                Some((drafts, draws))
            } else {
                None
            };
            Ok((output, sampled))
        };
        let (original, before) = run(false)?;
        let (resumed, after) = run(true)?;
        original.check(&resumed, "resumed prefill");
        assert_eq!(before, after, "sampled proposals and draws after cancellation");
        Ok(())
    }

    fn continuation(&mut self, state: &mut M::State) -> Result<Output> {
        let input = self.draw(state, &[427, 1953])?.token;
        let pos = state.pos();
        state.ensure_capacity(self.ctx, pos + 1)?;
        let draw = Draw { params: &SamplingParams::greedy(), step: 1 };
        lily::engine::submit_decode(
            self.model,
            self.ctx,
            state,
            &self.scratch,
            0,
            input,
            draw,
        )?
        .wait()?;
        assert_eq!(state.pos(), pos + 1);
        self.output(1)
    }

    /// Force two sessions to yield after every sampled draw. Require the
    /// same seeded token stream as uninterrupted decoding for each prompt.
    fn rotation(&mut self) -> Result<()> {
        use lily::engine::CountsSlot::{Batch, Engine};
        let model = self.model;
        let ctx = self.ctx;
        model.resize_session_slots(ctx, &mut self.scratch, 2)?;
        let mut run = |interleave: bool| -> Result<[Vec<u32>; 2]> {
            let mut states = [model.new_state(ctx, 64)?, model.new_state(ctx, 64)?];
            let mut tokens = [Vec::new(), Vec::new()];
            for index in 0..16 {
                let (id, step) = if interleave {
                    (index % 2, index / 2)
                } else {
                    (index / 8, index % 8)
                };
                let state = &mut states[id];
                let draw = Draw { params: &SAMPLED, step };
                if step == 0 {
                    self.scratch.begin_request();
                    model.prefill(
                        ctx,
                        state,
                        &mut self.scratch,
                        &prompt(12 + id * 7),
                        Some(draw),
                    )?;
                } else {
                    if interleave {
                        model.move_sampler_counts(
                            ctx,
                            &mut self.scratch,
                            Batch(id),
                            Engine,
                        )?;
                    }
                    // Generator::resume stages the pending draw in slot zero.
                    // The previous step (or another session) left its own
                    // inputs here. GPU embedding lookups read this slot.
                    self.scratch
                        .next_token()
                        .view(0, &[1])?
                        .write_bytes(bytemuck::cast_slice(&[tokens[id][step - 1]]))?;
                    lily::engine::submit_decode(
                        model,
                        ctx,
                        state,
                        &self.scratch,
                        0,
                        tokens[id][step - 1],
                        draw,
                    )?
                    .wait()?;
                }
                tokens[id]
                    .push(self.scratch.next_token().to_u32()?[usize::from(step > 0)]);
                if interleave {
                    model.move_sampler_counts(
                        ctx,
                        &mut self.scratch,
                        Engine,
                        Batch(id),
                    )?;
                }
            }
            Ok(tokens)
        };
        assert_eq!(run(false)?, run(true)?, "sampling changed across turns");
        model.resize_session_slots(ctx, &mut self.scratch, 0)
    }

    fn session(&mut self) -> Result<()> {
        let ctx = self.ctx;
        let model = self.model;
        let prefix = prompt(61);
        let mut state = model.new_state(ctx, 64)?;
        model.prefill(ctx, &mut state, &mut self.scratch, &prefix, None)?;
        let snapshot = state.snapshot(ctx)?;
        assert_eq!(snapshot.pos(), prefix.len());
        let expected = self.continuation(&mut state)?;

        state.restore(ctx, &snapshot)?;
        assert_eq!(state.pos(), prefix.len());
        let capacity = state.capacity();
        state.ensure_capacity(ctx, capacity + 1)?;
        assert!(state.capacity() > capacity);
        assert_eq!(state.pos(), prefix.len());
        expected.check(&self.continuation(&mut state)?, "restored after growth");

        // Copy from a longer live session, then overwrite the source's suffix
        // before using the fork. Neither branch may inherit the other's tail.
        let mut fork = model.new_state(ctx, 4)?;
        fork.copy_prefix_from(ctx, &state, prefix.len())?;
        fork.restore(ctx, &snapshot)?;
        assert_eq!(fork.pos(), prefix.len());
        state.restore(ctx, &snapshot)?;
        model.prefill(ctx, &mut state, &mut self.scratch, &[514; 9], None)?;
        expected.check(&self.continuation(&mut fork)?, "fork");
        drop(fork);

        if let Some(format) = model.persistence_format() {
            ensure!(!format.is_empty(), "empty persistence tag");
            let mut saved = Vec::new();
            snapshot.write_to(&mut saved)?;
            let mut reader = saved.as_slice();
            let restored = model.read_snapshot(ctx, &mut reader)?;
            assert!(reader.is_empty());
            assert_eq!(restored.pos(), prefix.len());
            let mut exact = Vec::new();
            state.write_prefix(prefix.len(), &mut exact)?;
            let mut longer = Vec::new();
            state.write_prefix(state.pos(), &mut longer)?;
            assert!(longer.len() > exact.len());
            for (written, bytes) in [(prefix.len(), &exact), (state.pos(), &longer)] {
                let mut reader = bytes.as_slice();
                let mut disk = model.new_state(ctx, 4)?;
                if written > prefix.len() {
                    // Even a discarded tail must be present in full. Reuse
                    // the small destination for the subsequent valid read.
                    let mut truncated = &bytes[..bytes.len() - 1];
                    assert!(
                        disk.read_prefix(ctx, written, prefix.len(), &mut truncated)
                            .is_err(),
                        "accepted truncated {written}-token layout"
                    );
                }
                disk.read_prefix(ctx, written, prefix.len(), &mut reader)?;
                assert!(reader.is_empty(), "unread tail of {written}-token layout");
                disk.restore(ctx, &restored)?;
                assert_eq!(disk.pos(), prefix.len());
                let mut actual = Vec::new();
                disk.write_prefix(prefix.len(), &mut actual)?;
                assert!(actual == exact, "cache bytes from {written}-token entry");
                expected.check(&self.continuation(&mut disk)?, "disk restore");
            }
        }
        Ok(())
    }

    fn rollback(&mut self) -> Result<()> {
        let ctx = self.ctx;
        let model = self.model;
        let mut state = model.new_state(ctx, 128)?;
        let pending = self.draw(&mut state, &prompt(61))?.token;
        let snap = state.snapshot(ctx)?;
        let params = SamplingParams::greedy();

        // Find a fully confirmed chain with the verifier itself. Keep the
        // width fixed, so the test never assumes a particular draft hit rate
        // or that a near tie breaks the same way in a single-row pass.
        let mut drafts = [0; DRAFTS];
        for i in 0..DRAFTS {
            state.restore(ctx, &snap)?;
            let draws = self.verify(&mut state, pending, &drafts, 0, &params)?;
            drafts[i] = draws[i];
        }
        for accepted in 0..=DRAFTS {
            state.restore(ctx, &snap)?;
            let draws = self.verify(&mut state, pending, &drafts, accepted, &params)?;
            assert_eq!(&draws[..DRAFTS], &drafts);
            let next = draws[accepted];
            let cut = self.draw(&mut state, &[next])?;
            if accepted < DRAFTS {
                // A stop at a confirmed token and a rejection at exactly that
                // boundary must leave the same state, even after another step.
                let mut miss = drafts;
                miss[accepted] = (next + 1) % model.vocab_size() as u32;
                state.restore(ctx, &snap)?;
                let rejected =
                    self.verify(&mut state, pending, &miss, accepted, &params)?;
                assert_eq!(&rejected[..=accepted], &draws[..=accepted]);
                cut.check(&self.draw(&mut state, &[next])?, "rejected suffix");
            }
        }
        if model.supports_sampled_copy() {
            // External proposals use point masses in place of neural draft
            // distributions. Wide suffix bursts are greedy-only. Match the
            // sampled limit used in generate::speculate_checkpointed.
            let copy = prompt(model.max_copy_drafts().min(lily::spec::MAX_COPY));
            ensure!(!copy.is_empty(), "sampled copy advertised with no verify rows");
            let mut replay = || {
                state.restore(ctx, &snap)?;
                self.scratch.begin_request();
                model.reset_draft_rng(&mut state);
                model.set_copy_draft_dists(&mut self.scratch, &copy)?;
                self.verify(&mut state, pending, &copy, 0, &SAMPLED)
            };
            assert_eq!(replay()?, replay()?, "sampled copy replay");
        }
        Ok(())
    }

    fn verify(
        &mut self,
        state: &mut M::State,
        pending: u32,
        drafts: &[u32],
        accepted: usize,
        params: &SamplingParams,
    ) -> Result<Vec<u32>> {
        let pos = state.pos();
        let (draws, pass) = self.model.verify(
            self.ctx,
            state,
            &mut self.scratch,
            pending,
            drafts,
            params,
            1,
            DRAFTS,
        )?;
        let proposals = self.model.finish_speculation(
            self.ctx,
            state,
            &mut self.scratch,
            accepted,
            false,
            pass,
        )?;
        assert!(proposals.is_empty());
        assert_eq!(state.pos(), pos + 1 + accepted);
        assert_eq!(draws.len(), drafts.len() + 1);
        assert!(draws.iter().all(|&t| (t as usize) < self.model.vocab_size()));
        assert_eq!(&draws[..accepted], &drafts[..accepted]);
        Ok(draws)
    }
}
