//! Gemma 4 behind the engine's [`LanguageModel`] interface: what the
//! server and the bench drive, including optional draft verification.
//!
//! A state's per-token caches are the global layers' K/V (copied by
//! prefix); its "recurrent" part, what a snapshot holds, is the
//! sliding-window layers' rings, which a later position overwrites.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::model::{
    Gemma4Model, Gemma4State, LOOKAHEAD, LayerCache, Logits, MAX_ROWS, MAX_SEQ,
    PREFILL_ROWS, Scratch, WIDE_VERIFY_ROWS, capacity_cap, capacity_cap_for,
    check_tokens, wide_verify_ok,
};
use crate::engine::cache::{Ring, host_copy, host_copy_at};
use crate::engine::{
    BatchRow, PrefixVisitor, RowsInFlight, RowsStepTiming, Segment, VerifyBlock,
    checkpoint, prefill, rows, scheduling,
};
use crate::engine::{
    CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi,
    SnapshotApi, VisionMode, VisionTower,
};
use crate::experts::expert_cache::plan::{self, PrefillPolicy, SlabPlan};
use crate::experts::expert_cache::{ExpertCache, ExpertCacheBuilder, ExpertCacheStats};
use crate::kernels::sample::{
    SamplingParams, VerifyBarriers, VerifySampling, sample_f32, samples,
};
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

/// The sliding-window rings at one position: each ring's last `window`
/// positions (fewer at the start) in position order, in a window-sized
/// buffer; and the draft model's input there.
pub struct Gemma4Snapshot {
    window: usize,
    pos: usize,
    tensors: Vec<Tensor>,
    h_last: Tensor,
}

impl SnapshotApi for Gemma4Snapshot {
    fn layout(&self) -> Result<Vec<Segment>> {
        let mut out = checkpoint::layout(self.pos, []);
        for t in &self.tensors {
            let bytes = self.pos.min(self.window) * (t.byte_len() / self.window);
            out.push(Segment::host(&t.contents()[..bytes]));
        }
        out.push(Segment::tensor(&self.h_last));
        Ok(out)
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum::<usize>()
            + self.h_last.byte_len()
    }
}

/// Each ring tensor with its slots and bytes per slot.
fn rings(st: &Gemma4State) -> impl Iterator<Item = (&Tensor, usize, usize)> {
    st.layers
        .iter()
        .filter(|l| l.swa)
        .flat_map(|l| [&l.k, &l.v].map(|t| (t, l.slots, t.byte_len() / l.slots)))
}

impl Gemma4State {
    /// A verifier wrote the entire run into the rings and left its final
    /// hidden vector in this session. Preserve the extent of the writes for
    /// snapshot_at, but restart the assistant at the last kept row.
    fn keep_verified(
        &mut self,
        scratch: &mut Scratch,
        pos0: usize,
        offset: usize,
        rows: usize,
        kept: usize,
    ) -> Result<()> {
        if kept < rows {
            let h = scratch.h_row(offset + kept - 1, self.h_last.numel())?;
            host_copy(&h, &self.h_last, self.h_last.byte_len());
        }
        self.verified_end = self.verified_end.max(pos0 + rows);
        self.last_drafts.clear();
        scratch.copy_drafts.clear();
        Ok(())
    }

    /// The rings' `window` positions below `pos` (fewer at the start) in a
    /// snapshot, `h_last` as it is now; the caller checked the rings hold
    /// them ([`Ring::holds`]).
    fn ring_snapshot(&self, ctx: &MetalContext, pos: usize) -> Result<Gemma4Snapshot> {
        let mut tensors = Vec::new();
        for (ring, slots, per_slot) in rings(self) {
            // A fixed size (the window's), whatever the position: the
            // server sizes checkpoints from the shapes.
            let t = Tensor::zeros(ctx, &[self.window * per_slot / 2], DType::F16)?;
            let plan = Ring { window: self.window, slots };
            for (live, packed, bytes) in plan.transfers(pos, per_slot) {
                host_copy_at(ring, live, &t, packed, bytes);
            }
            tensors.push(t);
        }
        let h_last = Tensor::zeros(ctx, &[self.h_last.numel()], DType::F32)?;
        host_copy(&self.h_last, &h_last, h_last.byte_len());
        Ok(Gemma4Snapshot { window: self.window, pos, tensors, h_last })
    }
}

impl DecodeStateApi for Gemma4State {
    type Snapshot = Gemma4Snapshot;

    fn live_layout(&self) -> Result<Vec<Segment>> {
        let mut out = checkpoint::layout(self.pos, []);
        for (t, slots, _) in rings(self) {
            checkpoint::push_ring(
                &mut out,
                t,
                self.pos,
                Ring { window: self.window, slots },
            );
        }
        out.push(Segment::tensor(&self.h_last));
        Ok(out)
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        for l in self.layers.iter().filter(|l| !l.swa) {
            for t in [&l.k, &l.v] {
                visitor.rows(t, 0, tokens, written - tokens, t.numel() / l.slots)?;
            }
        }
        Ok(())
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    fn reset(&mut self) -> Result<()> {
        // Stale cache rows are never read: attention reads positions below
        // the state's, which a later feed writes first.
        self.pos = 0;
        self.verified_end = 0;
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
            "a session of {tokens} tokens exceeds the {} rows this model serves",
            self.max_capacity
        );
        let capacity =
            tokens.max(self.capacity.saturating_mul(2)).min(self.max_capacity);
        for l in &mut self.layers {
            if l.swa {
                continue;
            }
            let grow = |t: &Tensor| -> Result<Tensor> {
                let per_tok = t.numel() / l.slots;
                let n = Tensor::zeros(ctx, &[capacity * per_tok], DType::F16)?;
                host_copy(t, &n, self.pos * per_tok * 2);
                Ok(n)
            };
            *l = LayerCache {
                k: grow(&l.k)?,
                v: grow(&l.v)?,
                slots: capacity,
                swa: false,
            };
        }
        self.capacity = capacity;
        Ok(())
    }

    fn bytes(&self) -> usize {
        Gemma4State::bytes(self)
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Gemma4Snapshot> {
        self.ring_snapshot(ctx, self.pos)
    }

    /// The rings keep `slots - window` positions beyond the window (at
    /// least [`ATTN_ROWS`](super::model::ATTN_ROWS), more where a prefill
    /// runs longer chunks or non-causal vision), so a
    /// position that many tokens back still has its whole window in them,
    /// provided this state wrote it: a restore brings back only the window
    /// below the position it restores to, so the slots below that hold
    /// another lineage's rows ([`Ring::holds`]).
    ///
    /// `h_last` is the current one, not the one at `pos`, which no pass
    /// kept. Nothing reads it there: a resumed prompt feeds at least its
    /// last token, and every pass rewrites `h_last` before a draft reads it.
    /// A caller that drafted straight after a restore here would get other
    /// drafts, never other verified tokens.
    fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Gemma4Snapshot>> {
        let held = rings(self).all(|(_, slots, _)| {
            Ring { window: self.window, slots }.holds(
                self.pos,
                fed_from,
                pos,
                self.verified_end.saturating_sub(self.pos),
            )
        });
        if !held {
            return Ok(None);
        }
        self.ring_snapshot(ctx, pos).map(Some)
    }

    fn can_snapshot_at(&self) -> bool {
        true
    }

    fn restore(
        &mut self,
        _ctx: &MetalContext,
        snapshot: &Gemma4Snapshot,
    ) -> Result<()> {
        ensure!(snapshot.pos <= self.capacity, "snapshot past the state's capacity");
        for ((ring, slots, per_slot), src) in rings(self).zip(&snapshot.tensors) {
            let plan = Ring { window: self.window, slots };
            for (live, packed, bytes) in plan.transfers(snapshot.pos, per_slot) {
                host_copy_at(src, packed, ring, live, bytes);
            }
        }
        host_copy(&snapshot.h_last, &self.h_last, self.h_last.byte_len());
        self.pos = snapshot.pos;
        self.verified_end = snapshot.pos;
        self.last_drafts.clear();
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
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            if src.swa {
                continue;
            }
            host_copy(&src.k, &dst.k, tokens * (src.k.numel() / src.slots) * 2);
            host_copy(&src.v, &dst.v, tokens * (src.v.numel() / src.slots) * 2);
        }
        Ok(())
    }
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    // The step's last row's logits, which is what the trait means.
    #[allow(clippy::misnamed_getters)]
    fn logits(&self) -> &Tensor {
        &self.logits_last
    }

    fn begin_request(&self) {
        self.sampler().reset_counts();
    }
}

impl Gemma4Model {
    /// Feeds `tokens` in runs of `prefill_rows`, drawing after the last
    /// when `draw`; before committing each run, stops if `stop` says so
    /// (the state then sits at a run boundary). Returns the tokens fed.
    fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prefill");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        prefill::chunks(tokens, self.prefill_rows, stop, |chunk, last| {
            scratch.stage_tokens(chunk)?;
            let logits =
                if last && draw.is_some() { Logits::Last } else { Logits::None };
            let sc: &Scratch = scratch;
            self.run_rows(ctx, state, sc, chunk.len(), logits, |pass| {
                if let (true, Some(d)) = (last, draw) {
                    let out = sc.next_token.view(0, &[1])?;
                    sample_f32(
                        ctx,
                        pass,
                        &sc.logits_last,
                        sc.sampler(),
                        d.params,
                        d.step,
                        &out,
                    )?;
                }
                Ok(())
            })?;
            state.pos += chunk.len();
            Ok(())
        })
    }
}

/// What the passes the server keeps in flight allocate for their arguments
/// (the backend's recycled 1 MiB arenas, one a pass; a Gemma step's take
/// well under one), counted by the memory-limit fit.
const PASS_ARENAS: usize = 4 << 20;

/// A draft is proposed only when the draft model's probability of it is
/// at least this; the chain stops at the first that is not.
const DRAFT_MIN_PROB: f32 = 0.3;

/// Drafts a verify pass from position `pos` may carry within
/// `max_capacity` rows: it feeds the pending token and the drafts.
pub(crate) fn drafts_fit(pos: usize, max_capacity: usize, n: usize) -> usize {
    n.min(max_capacity.saturating_sub(pos + 1))
}

impl Gemma4Model {
    /// Up to `n` drafts following `token` (at the state's position), from the
    /// state's last hidden (`h_last`); under greedy decoding truncates before
    /// the first draft below the probability gate, and under stochastic
    /// sampling keeps the full chain for Leviathan-Chen verification. Waits.
    #[allow(clippy::too_many_arguments)]
    fn propose(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4State,
        scratch: &Scratch,
        token: u32,
        n: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        state.last_drafts.clear();
        let Some(draft) = &self.draft else { return Ok(Vec::new()) };
        check_tokens(&[token], self.cfg.vocab)?;
        let n = drafts_fit(state.pos, state.max_capacity, n.min(self.drafts));
        if n == 0 {
            return Ok(Vec::new());
        }
        draft.stage_token(token)?;
        let pass = self.begin(ctx)?;
        draft.encode_with_params(
            ctx,
            &pass,
            self,
            state,
            scratch,
            &state.h_last,
            n,
            params,
            step0,
        )?;
        pass.commit_wait()?;
        let (tokens, probs) = draft.read(n)?;
        let keep = if samples(params) {
            n
        } else {
            probs.iter().take_while(|&&p| p >= self.draft_min_prob).count()
        };
        let out = tokens[..keep].to_vec();
        state.last_drafts.extend_from_slice(&out);
        Ok(out)
    }
}

impl Gemma4Model {
    /// Bytes of the scratch's attention partials per token of context.
    /// The most GPU memory one session holds on its way to `capacity` rows
    /// with `checkpoints` snapshots: its caches at that capacity plus the
    /// one global layer's K and V that `ensure_capacity` holds twice while
    /// it replaces them (the old ones are freed layer by layer).
    pub fn session_peak(&self, capacity: usize, checkpoints: usize) -> u64 {
        super::model::session_peak_with_ring(
            &self.cfg,
            capacity,
            checkpoints,
            self.swa_ring_slots,
        )
    }

    /// The longest context (a multiple of 256 tokens) whose session's peak
    /// ([`Self::session_peak`], with the verify lookahead and `checkpoints`
    /// snapshots) and the scratch's growth fit `limit` bytes next to
    /// `allocated` bytes (the weights and the scratch); `context_cap`
    /// becomes it, so the server caps --max-seq there, and the session
    /// store keeps that peak free for the request's session.
    pub fn fit_context(
        &mut self,
        limit: u64,
        allocated: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let room = limit.saturating_sub(allocated);
        let context =
            fit_tokens_with_ring(&self.cfg, room, checkpoints, self.swa_ring_slots);
        ensure!(
            context >= 4096,
            "--memory-limit-gb {:.1} leaves {:.2} GB after {:.1} GB of weights and scratch: a context \
             of {context} tokens (lily wants at least 4096)",
            limit as f64 / (1u64 << 30) as f64,
            room as f64 / 1e9,
            allocated as f64 / 1e9
        );
        self.context_cap = context;
        self.acquire_reserve =
            Some(self.session_peak(capacity_cap(context), checkpoints));
        Ok(context)
    }
}

/// GPU bytes a token of context adds to the scratch: the decode attention's
/// partials (MAX_ROWS rows, a chunk of ATTN_CHUNK keys).
pub(crate) fn partial_bytes_per_token(cfg: &super::config::Config) -> u64 {
    let d = cfg.head_dim.max(cfg.head_dim_swa);
    (4 * crate::kernels::gemma4::attn_partial_len(MAX_ROWS, cfg.n_head, d, 1)
        / crate::kernels::gemma4::ATTN_CHUNK) as u64
        + 1
}

/// The longest context (a multiple of 256 tokens, at most the model's and
/// MAX_SEQ) whose session at its peak (`session_peak` at `capacity_cap` of
/// it, with `checkpoints` snapshots) and attention partials fit `room`
/// bytes.
#[cfg(test)]
pub(crate) fn fit_tokens(
    cfg: &super::config::Config,
    room: u64,
    checkpoints: usize,
) -> usize {
    fit_tokens_with_ring(cfg, room, checkpoints, super::model::ring_slots(cfg))
}

pub(crate) fn fit_tokens_with_ring(
    cfg: &super::config::Config,
    room: u64,
    checkpoints: usize,
    swa_ring_slots: usize,
) -> usize {
    let peak = |c: usize| {
        super::model::session_peak_with_ring(cfg, c, checkpoints, swa_ring_slots)
    };
    let per_token = (peak(256) - peak(0)) / 256 + partial_bytes_per_token(cfg);
    let rows = room.saturating_sub(peak(0)) / per_token.max(1);
    let context = (rows as usize).saturating_sub(LOOKAHEAD) / 256 * 256;
    context.min(cfg.context_length).min(MAX_SEQ)
}

/// On a 16 GB tier 512-row runs prefill a 4K prompt 22% faster than
/// 256-row ones for ~3.6K tokens of its 25K context (UD-IQ2_M, 2026-11-15).
/// Preserve 16K tokens, or the shortest run's context when that is less.
const PROMPT_RUN_POLICY: PrefillPolicy = PrefillPolicy::KeepContext(16384);

/// Returns `(max_external_drafts, verify_max_rows)` for Gemma 4 given whether
/// the device qualifies for wide verify windows (`>= 48 GiB`, no memory limit).
pub(crate) fn draft_caps(wide_ok: bool) -> (usize, usize) {
    if wide_ok {
        (super::draft::MTP_MAX_DRAFTS, WIDE_VERIFY_ROWS)
    } else {
        (super::draft::MAX_DRAFTS, MAX_ROWS)
    }
}

/// The served id of a Gemma 4 file from its `general.name`, per-layer
/// embedding width and layer count. The PLE models are told apart by their
/// layer count, as llama.cpp does (35 layers E2B, 42 E4B); any other count
/// keeps the E4B id it had before E2B loaded. MedGemma 2 has one PLE model
/// (E4B), so its name alone decides.
pub(crate) fn served_id_of(name: &str, ple_dim: u64, block_count: u64) -> &'static str {
    let is_med = name.to_ascii_lowercase().contains("medgemma");
    if ple_dim > 0 {
        if is_med {
            "medgemma-2-e4b-it"
        } else if block_count == 35 {
            "gemma-4-e2b"
        } else {
            "gemma-4-e4b"
        }
    } else if is_med {
        "medgemma-2-26b-a4b-it"
    } else {
        <Gemma4Model as LanguageModel>::MODEL_ID
    }
}

impl crate::engine::ModelState for Gemma4Model {
    type State = Gemma4State;
    type Scratch = Scratch;
}

impl crate::engine::MemoryPolicy for Gemma4Model {
    fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_ref().map(|cache| cache.link().stats())
    }

    fn expert_cache_slots(&self) -> Option<usize> {
        self.expert_cache.as_ref().map(ExpertCache::n_slots)
    }

    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }

    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    /// The global layers' f16 K and V per token (the sliding-window rings
    /// are a fixed size).
    fn bytes_per_token(&self) -> usize {
        (0..self.cfg.n_kv_layers())
            .filter(|&il| !self.cfg.swa[il])
            .map(|il| 2 * (self.cfg.k_cache_width(il) + self.cfg.kv_width(il)))
            .sum()
    }

    /// One session's sliding-window rings: the tiers' budgets are well
    /// below the server's Qwen-sized floor.
    fn cache_budget_floor(&self) -> Option<usize> {
        let slots = self.swa_ring_slots;
        Some(
            (0..self.cfg.n_kv_layers())
                .filter(|&il| self.cfg.swa[il])
                .map(|il| {
                    2 * slots * (self.cfg.k_cache_width(il) + self.cfg.kv_width(il))
                })
                .sum(),
        )
    }

    /// The global layers' caches for `capacity` tokens, the rings, and
    /// `checkpoints` snapshots of the rings' windows.
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        Some(super::model::session_bytes_with_ring(
            &self.cfg,
            capacity,
            checkpoints,
            self.swa_ring_slots,
        ))
    }

    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        Gemma4Model::weight_buffers(self)
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_rows)
    }
}

fn read_rings(
    cfg: &super::Config,
    ctx: &MetalContext,
    r: &mut dyn std::io::Read,
) -> Result<Gemma4Snapshot> {
    let pos = checkpoint::read_position(r, cfg.context_length)?;
    let window = cfg.window;
    let mut tensors = Vec::new();
    for il in (0..cfg.n_kv_layers()).filter(|&il| cfg.swa[il]) {
        for width in [cfg.k_cache_width(il), cfg.kv_width(il)] {
            let t = Tensor::zeros(ctx, &[window * width], DType::F16)?;
            t.view(0, &[pos.min(window) * width])?.fill_from(r)?;
            tensors.push(t);
        }
    }
    let h_last = checkpoint::read_tensor(ctx, r, cfg.hidden, DType::F32)?;
    crate::engine::expect_layout_end(r, "Gemma snapshot")?;
    Ok(Gemma4Snapshot { pos, window, tensors, h_last })
}

impl crate::engine::Persistence for Gemma4Model {
    fn persistence_format(&self) -> Option<String> {
        #[cfg(target_os = "linux")]
        if self.ane.is_some() {
            return None;
        }
        (self.mmproj.is_none() && self.draft.is_none()).then(|| {
            checkpoint::tag(
                "gemma4",
                &self.checkpoint_id,
                (self.prefill_rows, self.swa_ring_slots, self.expert_cache.is_some()),
            )
        })
    }
    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn std::io::Read,
    ) -> Result<Gemma4Snapshot> {
        read_rings(&self.cfg, ctx, r)
    }
}

impl crate::engine::Prefill for Gemma4Model {
    fn vision_tower(&self) -> Option<VisionTower> {
        let mm = self.mmproj.as_ref()?;
        let vcfg = mm.cfg.vision.as_ref()?;
        let bytes = mm.weight_buffers().iter().map(|b| b.length()).sum();
        Some(VisionTower::Loaded { bytes, blocks: vcfg.n_layer })
    }

    fn audio_tower(&self) -> Option<VisionTower> {
        let mm = self.mmproj.as_ref()?;
        let acfg = mm.cfg.audio.as_ref()?;
        let bytes = if mm.cfg.vision.is_some() {
            0
        } else {
            mm.weight_buffers().iter().map(|b| b.length()).sum()
        };
        Some(VisionTower::Loaded { bytes, blocks: acfg.n_layer })
    }

    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(ctx, state, scratch, tokens, draw, &|| false).map(drop)
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4State,
        scratch: &mut Scratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "Qwen4 vision input is not valid for Gemma 4");
        self.prefill_chunks(ctx, state, scratch, tokens, None, stop)
    }

    fn encode_media(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        media: &[crate::serve::api::PreparedGemma4Media],
        reused: usize,
    ) -> Result<Vec<(super::model::MediaSpan, Vec<f32>)>> {
        use crate::serve::api::Gemma4MediaPayload;
        let h = self.cfg.hidden;
        let mut out: Vec<(super::model::MediaSpan, Vec<f32>)> = Vec::new();
        let mut img_indices: Vec<usize> = Vec::new();
        let mut img_refs: Vec<&crate::embeddinggemma2::media::VisionInput> = Vec::new();
        for (idx, item) in media.iter().enumerate() {
            if !item.spans.iter().any(|s| s.end() > reused) {
                continue;
            }
            if let Gemma4MediaPayload::Image(v) = &item.payload {
                img_indices.push(idx);
                img_refs.push(v);
            }
        }
        if !img_refs.is_empty() {
            let all_embs = self.encode_vision(ctx, scratch, &img_refs)?;
            let mut off = 0usize;
            for idx in img_indices {
                let span = media[idx].spans[0];
                let len = span.len * h;
                ensure!(
                    off + len <= all_embs.len(),
                    "vision encoder output truncated ({} + {} > {})",
                    off,
                    len,
                    all_embs.len()
                );
                out.push((span, all_embs[off..off + len].to_vec()));
                off += len;
            }
        }
        for item in media {
            if !item.spans.iter().any(|s| s.end() > reused) {
                continue;
            }
            if let Gemma4MediaPayload::Audio(chunks) = &item.payload {
                for (chunk, &span) in chunks.iter().zip(&item.spans) {
                    if span.end() <= reused {
                        continue;
                    }
                    let emb =
                        self.encode_audio(ctx, scratch, std::slice::from_ref(chunk))?;
                    ensure!(
                        emb.len() == span.len * h,
                        "audio encoder output len {} != {} * {}",
                        emb.len(),
                        span.len,
                        h
                    );
                    out.push((span, emb));
                }
            }
        }
        out.sort_by_key(|(sp, _)| sp.start);
        Ok(out)
    }

    fn prefill_until_media(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4State,
        scratch: &mut Scratch,
        tokens: &[u32],
        media: &[(super::model::MediaSpan, &[f32])],
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prefill");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        self.prefill_with_media(ctx, state, scratch, tokens, media, false, None, stop)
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

impl rows::DeviceGraph for Gemma4Model {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &Scratch,
        layout: rows::Layout<'_, Self::State>,
        ids: &Tensor,
    ) -> Result<crate::metal::ComputePass<'c>> {
        let pass = self.begin(ctx)?;
        pass.set_label("decode rows");
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            sc,
            ids,
            None,
            None,
            Logits::All,
            0..self.cfg.n_layer,
            0,
        )?;
        Ok(pass)
    }
}

impl crate::engine::Scheduling for Gemma4Model {
    fn max_batch_rows(&self) -> usize {
        // The expert cache and fitted loads reserve one live session.
        if self.memory_limit.is_some() || self.expert_cache.is_some() {
            0
        } else {
            self.verify_max_rows.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    rows::device_batch!();

    fn max_verify_batch_rows(&self, sc: &Scratch) -> usize {
        if self.max_batch_rows() == 0 {
            return 0;
        }
        sc.draws.numel()
    }

    fn verify_rows_at(&self, sc: &Scratch, end: usize) -> usize {
        self.max_verify_batch_rows(sc).min(sc.packed_rows_at(&self.cfg, end))
    }

    fn max_verify_block_drafts(&self) -> usize {
        // Per-session lookahead still follows the solo verifier.
        self.verify_max_rows - 1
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
        // The assistant shares its distribution buffers across requests.
        // Packed verification samples only from each slot's target logits.
        let end = blocks
            .iter()
            .map(|b| b.row.state.pos.saturating_add(1 + b.drafts.len()))
            .max()
            .unwrap_or(0);
        let width = self.verify_rows_at(sc, end);
        ensure!(
            rows::Layout::Blocks(blocks).len() <= width,
            "packed Gemma attention exceeds available scratch"
        );
        // A prompt tail of the same length must continue through its normal
        // prefill path. Restore the cutoff on both success and failure.
        let solo = std::mem::replace(&mut sc.verify_rows, width);
        let result = rows::verify(self, ctx, sc, blocks);
        sc.verify_rows = solo;
        result
    }

    fn finish_verify_block(
        &self,
        _ctx: &MetalContext,
        sc: &mut Scratch,
        block: &mut VerifyBlock<'_, Self::State>,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        let pos0 = block.row.state.pos;
        rows::finish_block(sc, block, draws, kept)?;
        block.row.state.keep_verified(sc, pos0, offset, draws.len(), kept)
    }

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if self.max_batch_rows() == 0 {
            return None;
        }
        let capacity = capacity_cap(max_seq)
            .saturating_mul(2)
            .max(64)
            .min(capacity_cap_for(self.context_cap, self.verify_max_rows));
        usize::try_from(self.session_peak(capacity, checkpoints)).ok()
    }

    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        slots: usize,
    ) -> Result<()> {
        if slots > 1 && self.max_batch_rows() > 1 {
            scratch.reserve_packed_rows(ctx)?;
        }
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

impl crate::engine::Speculation for Gemma4Model {
    fn max_drafts(&self) -> usize {
        if self.draft.is_some() { self.drafts } else { 0 }
    }

    fn max_copy_drafts(&self) -> usize {
        if self.draft.is_some() { self.verify_max_rows.saturating_sub(1) } else { 0 }
    }

    fn supports_sampled_copy(&self) -> bool {
        self.draft.is_some()
    }

    fn set_copy_draft_dists(
        &self,
        scratch: &mut Scratch,
        drafts: &[u32],
    ) -> Result<()> {
        let draft = self.draft.as_ref().ok_or_else(|| {
            anyhow::anyhow!("set_copy_draft_dists without a draft model")
        })?;
        let limit = self.verify_max_rows.min(scratch.verify_rows()).saturating_sub(1);
        ensure!(
            drafts.len() <= limit,
            "{} copy drafts exceed verify window {limit}",
            drafts.len()
        );
        draft.write_point_mass_dists(drafts)?;
        scratch.copy_drafts.clear();
        scratch.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4State,
        scratch: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        scratch.copy_drafts.clear();
        self.propose(ctx, state, scratch, first, drafts, params, step0)
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Gemma4State,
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
        ensure!(rows <= max_rows, "verify of {rows} rows exceeds {max_rows}");
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        state.ensure_capacity(ctx, state.pos + rows)?;
        check_tokens(&[pending], self.cfg.vocab)?;
        check_tokens(drafts, self.cfg.vocab)?;
        let tokens: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        scratch.stage_tokens(&tokens)?;
        let copy_matches = !drafts.is_empty() && drafts == copy_drafts.as_slice();
        let neural_matches = !drafts.is_empty()
            && drafts.len() <= state.last_drafts.len()
            && drafts == &state.last_drafts[..drafts.len()];
        let use_spec =
            samples(params) && self.draft.is_some() && (copy_matches || neural_matches);
        let sc: &Scratch = scratch;
        self.run_rows(ctx, state, sc, rows, Logits::All, |pass| {
            VerifySampling {
                logits: &sc.logits,
                tokens: &sc.tokens,
                draws: &sc.draws,
                sampler: sc.sampler(),
                params,
                step0,
                rows,
                use_spec,
                barriers: VerifyBarriers::AfterEachRow,
            }
            .encode(ctx, pass, |r| {
                self.draft.as_ref().expect("draft checked above").draft_dist(r)
            })
        })?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &scratch.draws, rows)?;
        state.spec =
            Some((state.pos, rows, draws.clone(), next_drafts, *params, step0));
        state.pos += rows;
        // The next drafts are drawn in finish_speculation, once the kept
        // count is known.
        Ok((draws, done))
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4State,
        scratch: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let (pos0, rows, draws, next_drafts, params, step0) = state
            .spec
            .take()
            .ok_or_else(|| anyhow::anyhow!("no verify pass pending"))?;
        let kept = crate::spec_control::kept_rows(accepted, rows)?;
        state.keep_verified(scratch, pos0, 0, rows, kept)?;
        state.pos = pos0 + kept;
        if params.uses_penalties() {
            scratch.sampler().uncount_rejected(&draws, kept);
        }
        if !propose {
            return Ok(Vec::new());
        }
        self.propose(
            ctx,
            state,
            scratch,
            draws[accepted],
            next_drafts,
            &params,
            step0 + kept,
        )
    }
}

impl LanguageModel for Gemma4Model {
    const MODEL_ID: &'static str = "gemma-4-26b-a4b";

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        super::tokenizer::stop_ids(g).map(Some)
    }

    fn served_id(path: &Path) -> &'static str {
        if path.is_dir() {
            let Ok(hf) = super::mlx::parse_hf_dir(path) else {
                return Self::MODEL_ID;
            };
            return served_id_of("", hf.cfg.ple_dim as u64, hf.cfg.n_layer as u64);
        }
        let Ok(g) = crate::gguf::Gguf::open(path) else {
            return Self::MODEL_ID;
        };
        served_id_of(
            g.str("general.name").unwrap_or(""),
            g.u64("gemma4.embedding_length_per_layer_input").unwrap_or(0),
            g.u64("gemma4.block_count").unwrap_or(0),
        )
    }

    fn load(ctx: &MetalContext, path: &Path, options: &LoadOptions) -> Result<Self> {
        ensure!(
            options.mmproj.is_none() || options.vision != VisionMode::Off,
            "--mmproj cannot be combined with --vision off"
        );
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
        );
        if path.is_dir() {
            ensure!(
                options.mmproj.is_none(),
                "--mmproj is not supported for native MLX Gemma 4 directories"
            );
            let mut model = Gemma4Model::load(ctx, path)?;
            model.memory_limit = options.memory_limit;
            if options.mtp_drafts > 0 {
                eprintln!(
                    "draft model: GGUF gemma4-assistant drafting is not wired for native MLX directories yet; running without speculative decoding"
                );
            }
            if let Some(limit) = model.memory_limit {
                let before = ctx.current_allocated();
                let resident = (before + PASS_ARENAS) as u64;
                let shortest = PREFILL_ROWS / 4;
                let fit = PROMPT_RUN_POLICY
                    .select([PREFILL_ROWS, PREFILL_ROWS / 2, shortest], |rows| {
                        model.prefill_rows = rows;
                        let scratch = plan::scratch_bytes(ctx, before, || {
                            model.new_scratch(ctx, 1)
                        })?;
                        let allocated = resident + scratch;
                        match model.fit_context(limit, allocated, checkpoints) {
                            Ok(context) => Ok(Some((allocated, context))),
                            Err(e) if rows == shortest => Err(e),
                            Err(_) => Ok(None),
                        }
                    })?
                    .context("no Gemma prompt width fits")?;
                model.prefill_rows = fit.rows;
                let context = model.fit_context(limit, fit.allocated, checkpoints)?;
                eprintln!(
                    "gemma4 mlx: --memory-limit-gb {:.1} ({:.1} GB) leaves {:.2} GB after {:.1} GB of weights and \
                     scratch: contexts of up to {context} tokens, prompt runs of {} rows; --max-seq is capped there",
                    limit as f64 / (1u64 << 30) as f64,
                    limit as f64 / 1e9,
                    limit.saturating_sub(fit.allocated) as f64 / 1e9,
                    fit.allocated as f64 / 1e9,
                    fit.rows,
                );
            }
            return Ok(model);
        }
        let explicit_slots = plan::explicit_slots(options);

        let mut effective_limit = plan::memory_limit(
            ctx,
            path,
            options.memory_limit,
            options.mmproj.as_deref(),
        );

        // Decide before mapping whether a MoE checkpoint needs SSD expert
        // streaming (`--expert-slots` / `LILY_EXPERT_SLOTS`, or an explicit or
        // auto-derived memory limit too tight to hold all routed experts
        // resident alongside non-expert weights, scratch, and a minimum
        // 4096-token session). Dense checkpoints cannot stream experts, so an
        // auto-derived limit is dropped for them (explicit `--memory-limit-gb`
        // still applies). Skip the extra GGUF open on unconstrained runs.
        let stream_store = if explicit_slots.is_some() || effective_limit.is_some() {
            let probe_gguf = crate::gguf::Gguf::open(path)?;
            let probe_cfg = super::config::Config::from_gguf(&probe_gguf)?;
            if probe_cfg.is_moe() {
                let store =
                    crate::experts::expert_store::GgufExpertStore::open_fused_gate_up(
                        &probe_gguf,
                        probe_cfg.n_layer,
                        probe_cfg.n_expert,
                        probe_cfg.ff_expert,
                        probe_cfg.hidden,
                    )?;
                let non_expert_bytes: u64 = probe_gguf
                    .tensors
                    .iter()
                    .filter(|t| !super::model::is_routed_expert_tensor(&t.name))
                    .map(|t| t.bytes)
                    .sum();
                let swa_est = super::model::ring_slots(&probe_cfg);
                let min_session = super::model::session_peak_with_ring(
                    &probe_cfg,
                    capacity_cap(4096),
                    checkpoints,
                    swa_est,
                )
                .saturating_add(
                    4096u64.saturating_mul(partial_bytes_per_token(&probe_cfg)),
                );
                let min_scratch = (256u64 << 20).saturating_add(PASS_ARENAS as u64);
                let need_streaming = explicit_slots.is_some()
                    || effective_limit.is_some_and(|limit| {
                        non_expert_bytes
                            .saturating_add(store.total_expert_bytes())
                            .saturating_add(min_scratch)
                            .saturating_add(min_session)
                            > limit
                    });
                if need_streaming { Some(store) } else { None }
            } else {
                if options.memory_limit.is_none() {
                    effective_limit = None;
                }
                None
            }
        } else {
            None
        };
        if options.memory_limit.is_none()
            && let Some(limit) = effective_limit
        {
            eprintln!(
                "gemma4: auto memory limit {:.1} GiB ({:.1} GB) from available RAM / GPU working set",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
            );
        }

        let mut model = if stream_store.is_some() {
            let mut m = Gemma4Model::load_locked_with_mapped(
                ctx,
                path,
                crate::instance::acquire,
                true,
            )?;
            if options.vision != VisionMode::Off {
                let mp = match options.mmproj.as_deref() {
                    Some(p) => Some(p.to_path_buf()),
                    None => crate::embeddinggemma2::mmproj::find_mmproj_beside(
                        path,
                        m.cfg.hidden,
                    )?,
                };
                if let Some(mp) = mp {
                    let mm = crate::embeddinggemma2::multimodal::MmProj::load(
                        ctx,
                        &mp,
                        m.cfg.hidden,
                    )
                    .with_context(|| format!("loading mmproj {}", mp.display()))?;
                    mm.prewarm(ctx)?;
                    m.mmproj = Some(mm);
                    m.swa_ring_slots =
                        super::model::ring_slots_for(&m.cfg, m.has_non_causal_vision());
                }
            }
            m
        } else {
            Gemma4Model::load_with_mmproj(
                ctx,
                path,
                options.mmproj.as_deref(),
                options.vision != VisionMode::Off,
            )?
        };
        model.memory_limit = effective_limit;
        if options.mtp_drafts > 0 {
            let wide_ok = stream_store.is_none()
                && wide_verify_ok(
                    model.memory_limit,
                    ctx.recommended_working_set() as u64,
                );
            let (draft_cap, verify_rows) = draft_caps(wide_ok);
            match super::draft::find_beside(path, model.cfg.hidden)? {
                Some(dp) => {
                    let max_drafts = options.mtp_drafts.min(draft_cap);
                    let verify_max_drafts = verify_rows - 1;
                    let d = super::draft::Gemma4Draft::load_with_capacity(
                        ctx,
                        &dp,
                        &model.cfg,
                        max_drafts,
                        verify_max_drafts,
                    )?;
                    eprintln!(
                        "draft model: {} ({:.2} GB)",
                        dp.display(),
                        d.bytes() as f64 / 1e9
                    );
                    model.draft = Some(d);
                    model.drafts = max_drafts;
                    model.verify_max_rows = verify_rows;
                    model.draft_min_prob = DRAFT_MIN_PROB;
                }
                None => eprintln!(
                    "draft model: none beside {} (a gemma4-assistant GGUF); no speculative decoding",
                    path.display()
                ),
            }
        }
        // Load optional H16/H17 ANE prefill accelerator before sizing the SSD
        // expert slab so total ANE resident RAM (Vulkan surfaces + non-Vulkan
        // kernel HWX/snapshot memory) is accounted cleanly against
        // `--memory-limit-gb`.
        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        {
            let skip_auto_ane = ane_auto
                && stream_store.as_ref().is_some_and(|store| {
                    let Some(limit) = model.memory_limit else {
                        return false;
                    };
                    let used = ctx.current_allocated() as u64;
                    let min_session = model
                        .session_peak(capacity_cap(4096), checkpoints)
                        .saturating_add(
                            4096u64.saturating_mul(partial_bytes_per_token(&model.cfg)),
                        );
                    let min_scratch = (384u64 << 20).saturating_add(PASS_ARENAS as u64);
                    let avail = limit.saturating_sub(
                        used.saturating_add(min_scratch).saturating_add(min_session),
                    );
                    // Under tight SSD expert streaming (< 75% of routed experts
                    // fit resident), stealing RAM from the GPU expert slab for
                    // ANE increases SSD misses on both prefill and decode while
                    // Borealis already hides the dense GeGLU MLP behind SSD
                    // expert reads. Keep the full headroom for resident experts
                    // unless the user explicitly sets `LILY_ANE_PREFILL`.
                    avail.saturating_mul(4)
                        < store.total_expert_bytes().saturating_mul(3)
                });
            if skip_auto_ane {
                eprintln!(
                    "gemma4 ane: skipped under tight SSD expert streaming (<75% resident); set LILY_ANE_PREFILL to force"
                );
            } else {
                let max_ane_bytes = model.memory_limit.map(|limit| {
                    let used = ctx.current_allocated() as u64;
                    let min_session = model
                        .session_peak(capacity_cap(4096), checkpoints)
                        .saturating_add(
                            4096u64.saturating_mul(partial_bytes_per_token(&model.cfg)),
                        );
                    let min_scratch = (384u64 << 20).saturating_add(PASS_ARENAS as u64);
                    let min_slab =
                        stream_store.as_ref().map_or(0u64, |s| s.min_slab_bytes());
                    let spare = limit.saturating_sub(
                        used.saturating_add(min_scratch)
                            .saturating_add(min_session)
                            .saturating_add(min_slab),
                    );
                    if stream_store.is_some() {
                        // Streaming experts with explicit ANE or high residency:
                        // cap ANE at 1/3 of spare headroom (up to 1.5 GiB).
                        (spare / 3).min(1536 << 20)
                    } else {
                        (spare / 2).min(2560 << 20)
                    }
                });
                model.ane = match super::ane_prefill::Gemma4AnePrefill::maybe_load(
                    ctx,
                    &model.cfg,
                    &model.layers,
                    max_ane_bytes,
                ) {
                    Ok(a) => a,
                    Err(e) => {
                        eprintln!(
                            "gemma4 ane: initialization failed ({e:#}); falling back to GPU prefill"
                        );
                        None
                    }
                };
            }
        }

        if let Some(store) = stream_store {
            let resident =
                (ctx.current_allocated() + model.ane_non_vulkan_bytes()) as u64;
            // On M4 Air (2026-12-09), 1024 rows cut SSD sweeps per 1.6K
            // prompt by 33-50% for ~180 MiB of extra scratch. Prefer that
            // width while the minimum slab still fits.
            let slab = SlabPlan {
                explicit_slots,
                limit: model.memory_limit,
                resident: resident.saturating_add(PASS_ARENAS as u64),
                full_rows: PREFILL_ROWS,
                max_seq: options.session_context.map(|s| s.max_seq),
            };
            let slots = slab.slots(
                &store,
                &mut model,
                |m, rows| {
                    m.prefill_rows = rows;
                    let scratch =
                        plan::scratch_bytes(ctx, ctx.current_allocated(), || {
                            m.new_scratch(ctx, 1)
                        });
                    m.prefill_rows = PREFILL_ROWS;
                    scratch
                },
                |m, tokens| {
                    m.session_peak(capacity_cap(tokens), checkpoints).saturating_add(
                        (tokens as u64).saturating_mul(partial_bytes_per_token(&m.cfg)),
                    )
                },
            )?;
            let cache = ExpertCacheBuilder::from_options(path, options).build_fused(
                ctx,
                store,
                model.memory_limit,
                model.cfg.n_expert_used,
                &slots,
                "gemma4",
            )?;
            model.attach_expert_cache(cache)?;
        }
        if let Some(limit) = model.memory_limit {
            // The weights, a scratch as the server allocates it (made here
            // once to measure it; its attention partials grow with the
            // context, which fit_context counts per token), any non-Vulkan ANE
            // kernel memory, and the passes' argument arenas, then the longest
            // context whose session fits the rest: the server caps --max-seq
            // there.
            let fit_for_model = |m: &mut Gemma4Model| -> Result<(usize, u64, usize)> {
                let before = ctx.current_allocated();
                let resident = (before + PASS_ARENAS + m.ane_non_vulkan_bytes()) as u64;
                let shortest = PREFILL_ROWS / 4;
                let fit = PROMPT_RUN_POLICY
                    .select([PREFILL_ROWS, PREFILL_ROWS / 2, shortest], |rows| {
                        m.prefill_rows = rows;
                        let scratch =
                            plan::scratch_bytes(ctx, before, || m.new_scratch(ctx, 1))?;
                        let allocated = resident + scratch;
                        match m.fit_context(limit, allocated, checkpoints) {
                            Ok(context) => Ok(Some((allocated, context))),
                            Err(e) if rows == shortest => Err(e),
                            Err(_) => Ok(None),
                        }
                    })?
                    .context("no Gemma prompt width fits")?;
                // fit_context also installs the session reserve. Restore the
                // selected width's reserve after probing the narrower runs.
                m.prefill_rows = fit.rows;
                let context = m.fit_context(limit, fit.allocated, checkpoints)?;
                Ok((fit.rows, fit.allocated, context))
            };
            let (rows, allocated, context) = match fit_for_model(&mut model) {
                Ok(fit) => fit,
                #[cfg(target_os = "linux")]
                Err(e) if ane_auto && model.ane.is_some() => {
                    eprintln!(
                        "gemma4 ane: dropping auto-enabled ANE programs ({e:#}) and retrying fit on GPU"
                    );
                    model.ane = None;
                    fit_for_model(&mut model)?
                }
                Err(e) => return Err(e),
            };
            let ane = model.ane_non_vulkan_bytes();
            let ane_note = if ane > 0 {
                format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
            } else {
                String::new()
            };
            eprintln!(
                "gemma4: --memory-limit-gb {:.1} ({:.1} GB) leaves {:.2} GB after {:.1} GB of weights and \
                 scratch{ane_note}: contexts of up to {context} tokens (one session of at most {:.2} GB with \
                 {checkpoints} snapshots), prompt runs of {rows} rows; --max-seq is capped there",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                limit.saturating_sub(allocated) as f64 / 1e9,
                allocated as f64 / 1e9,
                model.session_peak(capacity_cap(context), checkpoints) as f64 / 1e9,
            );
        }
        Ok(model)
    }

    fn max_position_embeddings(&self) -> usize {
        self.context_cap
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        if !self.stop_ids.is_empty() {
            return self.stop_ids.clone();
        }
        self.gguf
            .as_ref()
            .and_then(|g| super::tokenizer::stop_ids(g).ok())
            .unwrap_or_else(|| vec![self.cfg.eos])
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Gemma4State> {
        Gemma4Model::new_state(self, ctx, capacity.max(1))
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<Scratch> {
        // States of a `capacity_tokens` context grow `verify_max_rows` rows past it.
        self.new_scratch(
            ctx,
            capacity_cap_for(capacity_tokens.max(1), self.verify_max_rows),
        )
    }

    fn prepare_step_inputs(
        &self,
        _state: &mut Gemma4State,
        _scratch: &Scratch,
        token: u32,
    ) -> Result<()> {
        check_tokens(&[token], self.cfg.vocab)?;
        Ok(())
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Gemma4State,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(state.pos < state.capacity, "decode step past the state's capacity");
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(Some(state.pos));
        }
        let pass = self.begin(ctx)?;
        let token = scratch.next_token.view(slot_in, &[1])?;
        let res = (|| -> Result<EncodedPass<'a>> {
            self.encode_layers(
                ctx,
                &pass,
                state,
                scratch,
                &token,
                1,
                Logits::Last,
                0..self.cfg.n_layer,
            )?;
            let out = scratch.next_token.view(slot_out, &[1])?;
            sample_f32(
                ctx,
                &pass,
                &scratch.logits_last,
                scratch.sampler(),
                draw.params,
                draw.step,
                &out,
            )?;
            pass.end()
        })();
        res
    }
}

#[cfg(test)]
#[path = "../../tests/unit/gemma4/engine.rs"]
mod tests;
