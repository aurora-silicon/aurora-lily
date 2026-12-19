//! Bind the text graph to the server, benchmark, and parity probe.

use super::cache::{PER_TOKEN, State};
use super::graph::Scratch;
use super::*;
use crate::engine::{BatchRow, RowsInFlight, RowsStepTiming, prefill, rows};
use crate::engine::{
    CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions, MemoryPolicy,
    ModelState, Prefill, Scheduling, ScratchApi, scheduling,
};
use crate::experts::expert_cache::plan;
use crate::gguf::Mapped;
use crate::kernels::sample::{SamplerScratch, sample_f32};
use crate::metal::{EncodedPass, MetalContext};
use std::path::Path;

impl ModelState for Glimmer {
    type State = State;
    type Scratch = Scratch;
}

impl LanguageModel for Glimmer {
    const MODEL_ID: &'static str = "muse-glimmer-1.5-30b";

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        validate(g)?;
        Ok(Some(STOPS.to_vec()))
    }

    const KERNEL_CONTEXT: usize = CONTEXT;

    fn load(ctx: &MetalContext, path: &Path, opts: &LoadOptions) -> Result<Self> {
        crate::instance::acquire()?;
        ensure!(opts.mmproj.is_none(), "Glimmer currently supports text only");
        let g = Gguf::open(path)?;
        validate(&g)?;
        let limit = plan::memory_limit(ctx, path, opts.memory_limit, None);
        ensure!(
            limit.is_none_or(|n| n >= g.file_len),
            "Glimmer weights alone exceed memory limit"
        );
        let mapped = Mapped::map(ctx, &g)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let q = |name: &str| mapped.q(&format!("blk.{i}.{name}.weight"));
            let f = |name: &str| mapped.f32(&format!("blk.{i}.{name}.weight"));
            layers.push(Layer {
                q: q("attn_q")?,
                k: q("attn_k")?,
                v: q("attn_v")?,
                gate: q("attn_gate")?,
                o: q("attn_output")?,
                up: q("ffn_up")?,
                ff_gate: q("ffn_gate")?,
                down: q("ffn_down")?,
                pre_attn: f("attn_norm")?,
                post_attn: f("post_attention_norm")?,
                q_norm: f("attn_q_norm")?,
                k_norm: f("attn_k_norm")?,
                pre_ff: f("ffn_norm")?,
                post_ff: f("post_ffw_norm")?,
            });
        }
        let draft = if opts.mtp_drafts > 0 {
            opts.dflash2
                .clone()
                .or_else(crate::dflash2::dflash2_dir_from_env)
                .map(|path| super::spec::load(ctx, &path))
                .transpose()?
        } else {
            None
        };
        let mut model = Self {
            layers,
            embed: mapped.q("token_embd.weight")?,
            output: mapped.q("output.weight")?,
            norm: mapped.f32("output_norm.weight")?,
            buffers: mapped.buffers(),
            draft,
            draft_gate: crate::dflash2::draft_gate_env(),
            queue_draft: std::env::var("LILY_GLIMMER_QUEUE_DRAFT").as_deref()
                == Ok("1"),
            context: CONTEXT,
            limit,
            reserve: None,
        };
        if let Some(limit) = limit {
            let checkpoints = opts.session_checkpoints.unwrap_or(
                crate::serve::CHECKPOINTS_PER_SESSION
                    + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
            );
            let before = ctx.current_allocated();
            let scratch =
                plan::scratch_bytes(ctx, before, || Scratch::new(ctx, &model))?;
            let fixed =
                before as u64 + scratch + model.session_cost(0, checkpoints * WINDOW);
            // Grow one global K/V pair at a time. Reserve its old allocation
            // until the copy finishes as well as the verifier's lookahead.
            let peak = (PER_TOKEN + 4 * KV) as u64;
            let capacity = (limit.saturating_sub(fixed) / peak) as usize;
            model.context = capacity.saturating_sub(VERIFY).min(CONTEXT);
            ensure!(
                model.context >= 512,
                "Glimmer weights, scratch and one session exceed the memory limit"
            );
            model.reserve = Some(
                model.session_cost(0, checkpoints * WINDOW)
                    + (model.context + VERIFY).min(CONTEXT) as u64 * peak,
            );
        }
        Ok(model)
    }
    fn max_position_embeddings(&self) -> usize {
        self.context
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn eos_token_ids(&self) -> Vec<u32> {
        STOPS.to_vec()
    }
    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<State> {
        self.state(ctx, capacity)
    }
    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _capacity: usize,
    ) -> Result<Scratch> {
        Scratch::new(ctx, self)
    }
    fn prepare_step_inputs(
        &self,
        _state: &mut State,
        _scratch: &Scratch,
        token: u32,
    ) -> Result<()> {
        ensure!((token as usize) < VOCAB, "invalid Glimmer token {token}");
        Ok(())
    }
    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &State,
        sc: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        let p = ctx.begin_concurrent()?;
        p.set_short();
        self.forward(ctx, &p, state, sc, &sc.next.view(slot_in, &[1])?, 1, 1)?;
        sample_f32(
            ctx,
            &p,
            sc.logits(),
            &sc.sampler,
            draw.params,
            draw.step,
            &sc.next.view(slot_out, &[1])?,
        )?;
        p.end()
    }
}

impl MemoryPolicy for Glimmer {
    fn weight_buffers(&self) -> Vec<Buffer> {
        let mut out = self.buffers.clone();
        if let Some(d) = &self.draft {
            out.extend_from_slice(&d.buffers);
        }
        out
    }
    fn bytes_per_token(&self) -> usize {
        PER_TOKEN
    }
    fn kv_format_name(&self) -> &'static str {
        "f16"
    }
    fn memory_limit(&self) -> Option<u64> {
        self.limit
    }
    fn acquire_reserve(&self) -> Option<u64> {
        self.reserve
    }
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        Some(self.session_cost(capacity, checkpoints * capacity.min(WINDOW)))
    }
    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(PREFILL)
    }
}

impl rows::BatchScratch for Scratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.tokens,
            logits: &self.verify_logits,
            draws: &self.draws,
        }
    }
    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.sessions.get(slot)
    }
}

impl Scheduling for Glimmer {
    fn max_batch_rows(&self) -> usize {
        // The assistant stores auxiliary context in a single sequence.
        // A fitted load has reserved just one live session.
        if self.draft.is_some() || self.limit.is_some() || self.reserve.is_some() {
            0
        } else {
            VERIFY.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    fn commit_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &mut Scratch,
        rows: &mut [BatchRow<'_, State>],
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        rows::commit(self, ctx, scratch, rows, timed, |sc, layout| {
            let pass = ctx.begin_concurrent()?;
            pass.set_short();
            pass.set_label("decode rows");
            self.encode_rows(ctx, &pass, &layout, sc, &sc.tokens, layout.len())?;
            Ok(pass)
        })
    }

    fn finish_rows(
        &self,
        scratch: &Scratch,
        step: RowsInFlight<'_>,
    ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
        rows::finish(scratch, step)
    }

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if self.draft.is_some() || self.limit.is_some() {
            return None;
        }
        let cap = ((max_seq + VERIFY) * 2).min(CONTEXT);
        Some(self.session_cost(cap, checkpoints * WINDOW) as usize + cap * 4 * KV)
    }
    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        n: usize,
    ) -> Result<()> {
        scheduling::resize_slots(&mut sc.sessions, n, || {
            SamplerScratch::new(ctx, VOCAB)
        })
    }
    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, sc, to)?;
        scheduling::swap_session_sampler(&mut sc.sampler, &mut sc.sessions, from, to)
    }
}

impl Glimmer {
    fn chunks(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &Scratch,
        ids: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!ids.is_empty(), "empty Glimmer prefill");
        s.ensure_capacity(ctx, s.pos + ids.len())?;
        prefill::chunks(ids, PREFILL, stop, |part, last| {
            sc.stage(part)?;
            let p = ctx.begin_concurrent()?;
            self.forward(ctx, &p, s, sc, &sc.tokens, part.len(), usize::from(last))?;
            if last && let Some(d) = draw {
                sample_f32(
                    ctx,
                    &p,
                    sc.logits(),
                    &sc.sampler,
                    d.params,
                    d.step,
                    &sc.next.view(0, &[1])?,
                )?;
            }
            p.commit_wait()?;
            s.pos += part.len();
            Ok(())
        })
    }
}
impl Prefill for Glimmer {
    fn prefill(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        ids: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.chunks(ctx, s, sc, ids, draw, &|| false).map(|_| ())
    }
    fn prefill_until(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        ids: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "Glimmer currently supports text only");
        self.chunks(ctx, s, sc, ids, None, stop)
    }
}
