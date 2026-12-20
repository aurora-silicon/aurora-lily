//! DeepSeek V4 Flash schedules DSpark blocks when the support file is loaded.
//! Resident base loads batch decode and verification runs with one sampler per session.

use std::path::Path;

use anyhow::{Result, ensure};

use super::model::{
    CompState, Ds4Model, Ds4State, Enc, Logits, PREFILL_ROWS, Scratch, verify_rows_for,
    wide_verify_ok,
};
use crate::engine::cache::{Ring, clone_tensor, host_copy};
use crate::engine::{
    BatchRow, PrefixVisitor, RowsInFlight, RowsStepTiming, Segment, VerifyBlock,
    checkpoint, prefill, rows, scheduling,
};
use crate::engine::{
    CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi,
    SnapshotApi,
};
use crate::kernels::sample::{
    SamplingParams, VerifyBarriers, VerifySampling, sample_f32, samples,
};
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

/// When to draft (ds4's DSpark scheduler, count-only): after a block with no
/// draft (the confidence head kept none) the next [`NO_DRAFT_SKIP`] steps
/// draft nothing, and when the last [`WINDOW`] blocks kept fewer than
/// [`MIN_KEPT`] tokens on average the next [`SLOW_SKIP`]. A step without a
/// block is a one-row verify pass; the drafter's support rows are seeded
/// all the same.
#[derive(Default, Clone)]
pub struct Schedule {
    skip: usize,
    kept: Vec<usize>,
}

const NO_DRAFT_SKIP: usize = 3;
const WINDOW: usize = 4;
const MIN_KEPT: f32 = 1.5;
const SLOW_SKIP: usize = 8;

impl Schedule {
    /// Whether this step drafts (counting down a pause).
    fn draft_now(&mut self) -> bool {
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        true
    }

    /// A block was drafted: `drafts` proposed.
    fn drafted(&mut self, drafts: usize) {
        if drafts == 0 {
            self.skip = NO_DRAFT_SKIP;
        }
    }

    /// A verify pass of a block kept `kept` of its drafts.
    fn verified(&mut self, kept: usize) {
        self.kept.push(kept);
        if self.kept.len() >= WINDOW {
            let mean = self.kept.iter().sum::<usize>() as f32 / self.kept.len() as f32;
            if mean < MIN_KEPT {
                self.skip = SLOW_SKIP;
            }
            self.kept.clear();
        }
    }
}

impl Ds4Model {
    /// A block for the next verify pass, as the schedule allows.
    fn scheduled_block(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4State,
        scratch: &Scratch,
        t: u32,
        limit: usize,
    ) -> Result<Vec<u32>> {
        if limit == 0 || !state.sched.draft_now() {
            return Ok(Vec::new());
        }
        let block = self.propose(ctx, state, scratch, t, limit)?;
        state.sched.drafted(block.len());
        Ok(block)
    }
}

/// The part of a state that is not append-only: each layer's raw window
/// ring and compressor rings.
pub struct Ds4Snapshot {
    pos: usize,
    tensors: Vec<Tensor>,
}

/// The raw attention window followed by the KV and score ring of each compressor.
fn ring_shapes(
    cfg: &super::Config,
) -> impl Iterator<Item = (usize, usize, DType)> + '_ {
    use crate::kernels::deepseek4 as d;
    (0..cfg.n_layer).flat_map(|il| {
        let lanes = cfg.compress_lanes(il);
        let rows = lanes * cfg.ratio(il);
        std::iter::once((d::WINDOW, d::KV_DIM, DType::F16)).chain(
            compressors(cfg, il)
                .flat_map(move |width| [(rows, lanes * width, DType::F32); 2]),
        )
    })
}

fn compressors(cfg: &super::Config, il: usize) -> impl Iterator<Item = usize> {
    (cfg.ratio(il) != 0)
        .then_some(cfg.head_dim)
        .into_iter()
        .chain(cfg.has_indexer(il).then_some(cfg.indexer_dim))
}

fn ring_layout<'a>(
    pos: usize,
    tensors: impl IntoIterator<Item = &'a Tensor>,
) -> Vec<Segment> {
    let mut out = checkpoint::layout(pos, []);
    for t in tensors {
        let slots = t.shape()[0];
        checkpoint::push_ring(&mut out, t, pos, Ring { slots, window: slots });
    }
    out
}

fn read_rings(
    cfg: &super::Config,
    ctx: &MetalContext,
    r: &mut dyn std::io::Read,
) -> Result<Ds4Snapshot> {
    let pos = checkpoint::read_position(r, cfg.context_length)?;
    let tensors = ring_shapes(cfg)
        .map(|(slots, width, dtype)| {
            checkpoint::read_ring(
                ctx,
                r,
                pos,
                Ring { slots, window: slots },
                width,
                dtype,
            )
        })
        .collect::<Result<_>>()?;
    crate::engine::expect_layout_end(r, "DeepSeek snapshot")?;
    Ok(Ds4Snapshot { pos, tensors })
}

fn session_size(
    cfg: &super::Config,
    capacity: usize,
    checkpoints: usize,
    support: usize,
) -> Option<u64> {
    let c = capacity.max(4) as u128;
    let rings: usize =
        ring_shapes(cfg).map(|(rows, width, dtype)| rows * width * dtype.size()).sum();
    let mut bytes = (checkpoints as u128 + 1) * rings as u128 + support as u128;
    bytes += 4 * (PREFILL_ROWS as u128 * (c / 4 + 1) + 2 * c * cfg.n_rot as u128);
    for il in 0..cfg.n_layer {
        for dim in compressors(cfg, il) {
            bytes += 2 * (c / cfg.ratio(il) as u128 + 1) * dim as u128;
        }
    }
    u64::try_from(bytes).ok()
}

impl SnapshotApi for Ds4Snapshot {
    fn layout(&self) -> Result<Vec<Segment>> {
        Ok(ring_layout(self.pos, &self.tensors))
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum()
    }
}

/// The tensors a snapshot holds, in a fixed order.
fn rings(st: &Ds4State) -> Vec<&Tensor> {
    st.layers
        .iter()
        .flat_map(|l| {
            std::iter::once(&l.ring).chain(
                l.comp
                    .iter()
                    .chain(l.index.iter())
                    .flat_map(|c| [&c.ring_kv, &c.ring_sc]),
            )
        })
        .collect()
}

/// The compressed caches (append-only, `rows(pos)` rows valid) with each
/// one's ratio and row width.
fn caches<'s>(
    st: &'s mut Ds4State,
    cfg: &super::Config,
) -> Vec<(&'s mut CompState, usize, usize)> {
    st.layers
        .iter_mut()
        .enumerate()
        .flat_map(|(il, l)| {
            let r = cfg.ratio(il);
            let mut v = Vec::new();
            if let Some(c) = l.comp.as_mut() {
                v.push((c, r, cfg.head_dim));
            }
            if let Some(c) = l.index.as_mut() {
                v.push((c, r, cfg.indexer_dim));
            }
            v
        })
        .collect()
}

impl DecodeStateApi for Ds4State {
    type Snapshot = Ds4Snapshot;

    fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(ring_layout(self.pos, rings(self)))
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        for (il, l) in self.layers.iter().enumerate() {
            let r = self.cfg.ratio(il);
            for c in l.comp.iter().chain(l.index.iter()) {
                let width = c.cache.numel() / (self.capacity / r + 1);
                visitor.rows(
                    &c.cache,
                    0,
                    tokens / r,
                    written / r - tokens / r,
                    width,
                )?;
            }
        }
        Ok(())
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        // A decode step seeds its row's DSpark support rows as it runs.
        if let Some(ds) = self.ds.as_mut() {
            ds.note(self.pos, n);
        }
        self.pos += n;
    }

    fn reset(&mut self) -> Result<()> {
        Ds4State::reset(self);
        Ok(())
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_capacity,
            "session exceeds fitted capacity {}",
            self.max_capacity
        );
        let capacity =
            tokens.max(self.capacity.saturating_mul(2)).min(self.max_capacity);
        let cfg = self.cfg.clone();
        let pos = self.pos;
        for (c, r, dim) in caches(self, &cfg) {
            let grown = Tensor::zeros(ctx, &[(capacity / r + 1) * dim], DType::F16)?;
            host_copy(&c.cache, &grown, (pos / r) * dim * 2);
            c.cache = grown;
        }
        self.score_cap = capacity / 4 + 1;
        self.scores = Tensor::zeros(ctx, &[PREFILL_ROWS * self.score_cap], DType::F32)?;
        let (plain, yarn) = super::model::rope_tables(ctx, &cfg, capacity)?;
        self.rope_plain = plain;
        self.rope_yarn = yarn;
        self.capacity = capacity;
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.ring.byte_len()
                    + l.comp
                        .iter()
                        .chain(l.index.iter())
                        .map(|c| {
                            c.cache.byte_len()
                                + c.ring_kv.byte_len()
                                + c.ring_sc.byte_len()
                        })
                        .sum::<usize>()
            })
            .sum::<usize>()
            + self.scores.byte_len()
            + self.rope_plain.byte_len()
            + self.rope_yarn.byte_len()
            + self.ds.as_ref().map_or(0, |ds| ds.bytes())
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Ds4Snapshot> {
        let tensors = rings(self)
            .into_iter()
            .map(|t| clone_tensor(ctx, t))
            .collect::<Result<_>>()?;
        Ok(Ds4Snapshot { pos: self.pos, tensors })
    }

    fn restore(&mut self, _ctx: &MetalContext, snapshot: &Ds4Snapshot) -> Result<()> {
        ensure!(snapshot.pos <= self.capacity, "snapshot past the state's capacity");
        for (dst, src) in rings(self).into_iter().zip(&snapshot.tensors) {
            host_copy(src, dst, src.byte_len());
        }
        self.pos = snapshot.pos;
        self.spec = None;
        // The drafter's support rows are not in the snapshot: reseeded as
        // the session goes on.
        if let Some(ds) = self.ds.as_mut() {
            ds.invalidate();
        }
        Ok(())
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        let cfg = self.cfg.clone();
        let mut from_caches: Vec<&Tensor> = Vec::new();
        for l in &from.layers {
            for c in l.comp.iter().chain(l.index.iter()) {
                from_caches.push(&c.cache);
            }
        }
        for ((c, r, dim), src) in caches(self, &cfg).into_iter().zip(from_caches) {
            host_copy(src, &c.cache, (tokens / r) * dim * 2);
        }
        Ok(())
    }
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn logits(&self) -> &Tensor {
        &self.logits_last
    }

    fn begin_request(&self) {
        self.sampler.reset_counts();
    }
}

impl Ds4Model {
    /// Feeds `tokens` in runs of [`PREFILL_ROWS`], drawing after the last
    /// when `draw`; before each run, stops if `stop` says so (the state then
    /// sits at a run boundary). Returns the tokens fed.
    fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prefill");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        prefill::chunks(tokens, PREFILL_ROWS, stop, |chunk, last| {
            let logits =
                if last && draw.is_some() { Logits::Last } else { Logits::None };
            self.run(ctx, state, scratch, chunk, logits, None)?;
            if let (true, Some(d)) = (last, draw) {
                let pass = ctx.begin()?;
                let out = scratch.next_token.view(0, &[1])?;
                sample_f32(
                    ctx,
                    &pass,
                    &scratch.logits_last,
                    &scratch.sampler,
                    d.params,
                    d.step,
                    &out,
                )?;
                pass.commit_wait()?;
            }
            Ok(())
        })
    }
}

impl crate::engine::ModelState for Ds4Model {
    type State = Ds4State;
    type Scratch = Scratch;
}

impl crate::engine::MemoryPolicy for Ds4Model {
    fn memory_limit(&self) -> Option<u64> {
        self.fit.map(|fit| fit.limit)
    }
    fn acquire_reserve(&self) -> Option<u64> {
        self.fit.map(|fit| fit.reserve)
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        session_size(
            &self.cfg,
            capacity,
            checkpoints,
            self.dspark.as_ref().map_or(0, |ds| ds.state_bytes()),
        )
    }

    fn bytes_per_token(&self) -> usize {
        // The f16 compressed rows a token adds: attention rows of 512 per
        // ratio, the ratio-4 layers' indexer rows of 128 per 4.
        (0..self.cfg.n_layer)
            .map(|il| match self.cfg.ratio(il) {
                0 => 0,
                r => {
                    self.cfg.head_dim * 2 / r
                        + if self.cfg.has_indexer(il) {
                            self.cfg.indexer_dim * 2 / r
                        } else {
                            0
                        }
                }
            })
            .sum()
    }

    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        Ds4Model::weight_buffers(self)
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(PREFILL_ROWS)
    }
}

impl crate::engine::Persistence for Ds4Model {
    fn persistence_format(&self) -> Option<String> {
        self.dspark.is_none().then(|| {
            checkpoint::tag(
                "deepseek4",
                &self.checkpoint_id,
                (PREFILL_ROWS, self.verify_max_rows),
            )
        })
    }
    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn std::io::Read,
    ) -> Result<Ds4Snapshot> {
        read_rings(&self.cfg, ctx, r)
    }
}

impl crate::engine::Prefill for Ds4Model {
    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(ctx, state, scratch, tokens, draw, &|| false).map(drop)
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4State,
        scratch: &mut Scratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "DeepSeek V4 Flash has no vision path here");
        self.prefill_chunks(ctx, state, scratch, tokens, None, stop)
    }
}

impl rows::BatchScratch for Scratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers { tokens: &self.tokens, logits: &self.logits, draws: &self.draws }
    }

    fn sampler_at(
        &self,
        slot: usize,
    ) -> Option<&crate::kernels::sample::SamplerScratch> {
        self.session_samplers.get(slot)
    }
}

impl rows::DeviceGraph for Ds4Model {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &Scratch,
        layout: rows::Layout<'_, Self::State>,
        ids: &Tensor,
    ) -> Result<crate::metal::ComputePass<'c>> {
        let pass = ctx.begin_concurrent()?;
        pass.set_label("decode rows");
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            sc,
            ids,
            0..self.cfg.n_layer,
            Enc {
                logits: Logits::All,
                defer: matches!(layout, rows::Layout::Blocks(_)),
                capture: false,
            },
        )?;
        Ok(pass)
    }
}

impl crate::engine::Scheduling for Ds4Model {
    fn max_batch_rows(&self) -> usize {
        // Fitted loads reserve one live session. Drafts own shared scratch.
        if self.fit.is_some() || self.dspark.is_some() {
            0
        } else {
            self.verify_max_rows.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    fn max_verify_batch_rows(&self, sc: &Scratch) -> usize {
        // The wide indexer splits a single sequence from row zero.
        // Keep each packed batch within the exact, run-relative path.
        if self.max_batch_rows() == 0 {
            0
        } else {
            sc.verify_rows().min(super::model::EXACT_ROWS)
        }
    }

    fn verify_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        blocks: &mut [VerifyBlock<'_, Self::State>],
    ) -> Result<Vec<u32>> {
        ensure!(
            blocks.iter().all(|b| b.row.state.spec.is_none()),
            "a verify pass is already pending"
        );
        rows::verify(self, ctx, sc, blocks)
    }

    fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        block: &mut VerifyBlock<'_, Self::State>,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        let pos0 = block.row.state.pos;
        rows::finish_block(sc, block, draws, kept)?;
        // Compressed caches append by position. The raw and compressor
        // rings cannot overwrite history until the accepted prefix is known.
        self.commit_rows(ctx, block.row.state, sc, pos0, offset, kept)
    }

    rows::device_batch!();

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if self.max_batch_rows() == 0 {
            return None;
        }
        let capacity = max_seq.max(64).checked_next_multiple_of(4)?.checked_mul(2)?;
        usize::try_from(crate::engine::memory::compressed_peak(
            self,
            capacity,
            checkpoints,
            PREFILL_ROWS,
        )?)
        .ok()
    }

    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        slots: usize,
    ) -> Result<()> {
        crate::engine::scheduling::resize_slots(
            &mut scratch.session_samplers,
            slots,
            || crate::kernels::sample::SamplerScratch::new(ctx, self.cfg.vocab),
        )
    }

    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, scratch, to)?;
        crate::engine::scheduling::swap_session_sampler(
            &mut scratch.sampler,
            &mut scratch.session_samplers,
            from,
            to,
        )
    }
}

impl crate::engine::Speculation for Ds4Model {
    /// DSpark's block (five drafts) when its support file is loaded.
    fn max_drafts(&self) -> usize {
        self.dspark_block()
    }

    /// Maximum draft tokens a single `verify` call accepts for `ContextCopy`
    /// bursts (15 on full-resident `>= 48 GiB` devices, 7 on narrow-RAM
    /// configs, 0 when DSpark is not loaded).
    fn max_copy_drafts(&self) -> usize {
        if self.dspark.is_some() { self.verify_max_rows.saturating_sub(1) } else { 0 }
    }

    fn supports_sampled_copy(&self) -> bool {
        self.dspark.is_some()
    }

    fn set_copy_draft_dists(
        &self,
        scratch: &mut Scratch,
        drafts: &[u32],
    ) -> Result<()> {
        let dists = scratch.draft_dists.as_ref().ok_or_else(|| {
            anyhow::anyhow!("set_copy_draft_dists without draft distributions")
        })?;
        let limit = self.verify_max_rows.min(scratch.verify_rows()).saturating_sub(1);
        ensure!(
            drafts.len() <= limit,
            "{} copy drafts exceed verify window {limit}",
            drafts.len()
        );
        dists.write_point_mass(drafts)?;
        scratch.copy_drafts.clear();
        scratch.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4State,
        scratch: &mut Scratch,
        first: u32,
        drafts: usize,
        _params: &SamplingParams,
        _step0: usize,
    ) -> Result<Vec<u32>> {
        scratch.copy_drafts.clear();
        state.ensure_capacity(ctx, state.pos + self.dspark_block() + 1)?;
        self.scheduled_block(ctx, state, scratch, first, drafts)
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Ds4State,
        scratch: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let copy_drafts = std::mem::take(&mut scratch.copy_drafts);
        let rows = 1 + drafts.len();
        let max_rows = self.verify_max_rows.min(scratch.verify_rows());
        ensure!(rows <= max_rows, "a verify pass of {rows} rows exceeds {max_rows}");
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        // Room for this pass and the block drafted after it.
        state.ensure_capacity(ctx, state.pos + rows + self.dspark_block() + 1)?;
        let tokens: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        let vocab = self.cfg.vocab;
        for &t in &tokens {
            ensure!((t as usize) < vocab, "token {t} outside the vocabulary");
        }
        crate::glm53::model::write_words(&scratch.spec_tokens, &tokens)?;
        let use_spec = samples(params)
            && scratch.draft_dists.is_some()
            && !drafts.is_empty()
            && drafts == copy_drafts.as_slice();
        let sc: &Scratch = scratch;
        let pass = ctx.begin_concurrent()?;
        // A pass of one row has nothing to roll back: it writes its rings
        // as a decode step does.
        let enc = Enc {
            logits: Logits::All,
            defer: rows > 1,
            capture: self.dspark.is_some(),
        };
        let n = self.cfg.n_layer;
        self.encode_layers(ctx, &pass, state, sc, &sc.spec_tokens, rows, 0..n, enc)?;
        VerifySampling {
            logits: &sc.logits,
            tokens: &sc.spec_tokens,
            draws: &sc.draws,
            sampler: &sc.sampler,
            params,
            step0,
            rows,
            use_spec,
            barriers: VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, &pass, |r| {
            sc.draft_dists.as_ref().expect("draft_dists checked above").slot(r)
        })?;
        pass.commit_wait()?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &scratch.draws, rows)?;
        state.spec = Some((state.pos, rows, draws.clone()));
        state.spec_k = next_drafts;
        state.pos += rows;
        // The rings and the next block wait for the kept count.
        Ok((draws, done))
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4State,
        scratch: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        scratch.copy_drafts.clear();
        let (pos0, rows, draws) = state
            .spec
            .take()
            .ok_or_else(|| anyhow::anyhow!("no verify pass pending"))?;
        let kept = crate::spec_control::kept_rows(accepted, rows)?;
        if rows > 1 {
            self.commit_rows(ctx, state, scratch, pos0, 0, kept)?;
        } else if let Some(ds) = state.ds.as_mut() {
            ds.note(pos0, 1);
        }
        state.pos = pos0 + kept;
        scratch.sampler.uncount_rejected(&draws, kept);
        if rows > 1 {
            state.sched.verified(accepted);
        }
        if !propose {
            return Ok(Vec::new());
        }
        let k = state.spec_k;
        self.scheduled_block(ctx, state, scratch, draws[accepted], k)
    }
}

impl LanguageModel for Ds4Model {
    const MODEL_ID: &'static str = "deepseek-v4-flash";

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        super::tokenizer::stop_ids(g).map(Some)
    }

    fn load(ctx: &MetalContext, path: &Path, options: &LoadOptions) -> Result<Self> {
        let mut model = Ds4Model::load(ctx, path)?;
        if options.mtp_drafts > 0
            && (!path.is_dir() || std::env::var_os("LILY_DS4_DSPARK").is_some())
        {
            let support = dspark_path(path)?;
            model.load_dspark(ctx, &support)?;
            let wide_ok = wide_verify_ok(
                options.memory_limit,
                ctx.recommended_working_set() as u64,
            );
            model.verify_max_rows = verify_rows_for(wide_ok);
            eprintln!("DSpark drafter: {}", support.display());
        }
        model.fit = crate::engine::memory::SessionFit::for_compressed(
            ctx,
            &model,
            options,
            PREFILL_ROWS,
            model.verify_max_rows,
        )?;
        Ok(model)
    }

    fn max_position_embeddings(&self) -> usize {
        self.fit.map_or(self.cfg.context_length, |fit| fit.context)
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        if let Some(ids) = &self.stop_ids {
            return ids.clone();
        }
        crate::deepseek4::tokenizer::stop_ids(&self.gguf)
            .unwrap_or_else(|_| vec![self.cfg.eos])
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Ds4State> {
        Ds4Model::new_state(self, ctx, capacity.max(4))
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _capacity_tokens: usize,
    ) -> Result<Scratch> {
        self.new_scratch(ctx)
    }

    fn prepare_step_inputs(
        &self,
        _state: &mut Ds4State,
        _scratch: &Scratch,
        _token: u32,
    ) -> Result<()> {
        Ok(())
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Ds4State,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(state.pos < state.capacity, "decode step past the state's capacity");
        let pass = ctx.begin_concurrent()?;
        let token = scratch.next_token.view(slot_in, &[1])?;
        let enc =
            Enc { logits: Logits::Last, defer: false, capture: self.dspark.is_some() };
        self.encode_layers(
            ctx,
            &pass,
            state,
            scratch,
            &token,
            1,
            0..self.cfg.n_layer,
            enc,
        )?;
        let out = scratch.next_token.view(slot_out, &[1])?;
        sample_f32(
            ctx,
            &pass,
            &scratch.logits_last,
            &scratch.sampler,
            draw.params,
            draw.step,
            &out,
        )?;
        pass.end()
    }
}

/// The DSpark support file for the model at `model`: `LILY_DS4_DSPARK`, or
/// the one `*DSpark*.gguf` file beside it.
fn dspark_path(model: &Path) -> Result<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("LILY_DS4_DSPARK") {
        return Ok(p.into());
    }
    let dir = model.parent().unwrap_or(Path::new("."));
    let found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| e == "gguf")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains("DSpark"))
        })
        .collect();
    ensure!(
        found.len() == 1,
        "speculation needs DeepSeek V4 Flash's DSpark support file beside the model \
         (found {}); set LILY_DS4_DSPARK",
        found.len()
    );
    Ok(found[0].clone())
}

#[cfg(test)]
#[path = "../../tests/unit/deepseek4/engine.rs"]
mod tests;
