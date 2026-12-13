//! Gemma 4 behind the engine's [`LanguageModel`] interface: what the
//! server and the bench drive. One session at a time, no draft head yet,
//! no batching across sessions.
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
use crate::engine::{
    DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi, SnapshotApi,
    VisionMode, VisionTower,
};
use crate::kernels::sample::{SamplingParams, sample_f32, sample_spec_f32, samples};
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

/// Copies `src`'s first `bytes` into `dst` through host memory (both
/// shared-storage, the GPU idle on them).
fn host_copy(src: &Tensor, dst: &Tensor, bytes: usize) {
    assert!(bytes <= src.byte_len() && bytes <= dst.byte_len());
    // SAFETY: both buffers are host-visible and hold at least `bytes`; the
    // GPU is idle on them by the callers' contracts.
    unsafe {
        core::ptr::copy_nonoverlapping(src.contents_ptr(), dst.contents_ptr(), bytes);
    }
}

/// Copies `bytes` from `src` at byte `from` to `dst` at byte `to` through
/// host memory (both shared-storage, the GPU idle on them).
fn host_copy_at(src: &Tensor, from: usize, dst: &Tensor, to: usize, bytes: usize) {
    assert!(from + bytes <= src.byte_len() && to + bytes <= dst.byte_len());
    // SAFETY: both ranges lie inside host-visible buffers (asserted); the
    // GPU is idle on them by the callers' contracts.
    unsafe {
        core::ptr::copy_nonoverlapping(
            src.contents_ptr().add(from),
            dst.contents_ptr().add(to),
            bytes,
        );
    }
}

/// The sliding-window rings at one position: each ring's last `window`
/// positions (fewer at the start) in position order, in a window-sized
/// buffer; and the draft model's input there.
pub struct Gemma4Snapshot {
    pos: usize,
    tensors: Vec<Tensor>,
    h_last: Tensor,
}

impl SnapshotApi for Gemma4Snapshot {
    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum::<usize>()
            + self.h_last.byte_len()
    }
}

/// Each ring tensor with its slots and bytes per slot.
fn rings(st: &Gemma4State) -> Vec<(&Tensor, usize, usize)> {
    st.layers
        .iter()
        .filter(|l| l.swa)
        .flat_map(|l| {
            let per_slot = l.k.byte_len() / l.slots;
            [(&l.k, l.slots, per_slot), (&l.v, l.slots, per_slot)]
        })
        .collect()
}

/// The slot ranges (start slot, count) that hold positions `lo..pos` of a
/// ring of `slots`, in position order: one range, or two across the wrap.
fn ring_ranges(lo: usize, pos: usize, slots: usize) -> Vec<(usize, usize)> {
    let n = pos - lo;
    let start = lo % slots;
    if start + n <= slots {
        vec![(start, n)]
    } else {
        vec![(start, slots - start), (0, n - (slots - start))]
    }
}

/// Whether a ring of `slots` in a state at `cur`, fed by this state from
/// `fed_from` on, still holds the `window` positions below `pos`: the
/// latest `slots` positions are in the ring, and those this state wrote are
/// from `fed_from - window` on (a restore at `fed_from` wrote that window,
/// the feeds since the rest).
pub(crate) fn ring_holds(
    cur: usize,
    fed_from: usize,
    pos: usize,
    window: usize,
    slots: usize,
) -> bool {
    let lo = pos.saturating_sub(window);
    fed_from <= pos && pos <= cur && cur - lo <= slots
}

impl Gemma4State {
    /// The rings' `window` positions below `pos` (fewer at the start) in a
    /// snapshot, `h_last` as it is now; the caller checked the rings hold
    /// them ([`ring_holds`]).
    fn ring_snapshot(&self, ctx: &MetalContext, pos: usize) -> Result<Gemma4Snapshot> {
        let lo = pos.saturating_sub(self.window);
        let mut tensors = Vec::new();
        for (ring, slots, per_slot) in rings(self) {
            // A fixed size (the window's), whatever the position: the
            // server sizes checkpoints from the shapes.
            let t = Tensor::zeros(ctx, &[self.window * per_slot / 2], DType::F16)?;
            let mut at = 0;
            for (start, count) in ring_ranges(lo, pos, slots) {
                host_copy_at(ring, start * per_slot, &t, at, count * per_slot);
                at += count * per_slot;
            }
            tensors.push(t);
        }
        let h_last = Tensor::zeros(ctx, &[self.h_last.numel()], DType::F32)?;
        host_copy(&self.h_last, &h_last, h_last.byte_len());
        Ok(Gemma4Snapshot { pos, tensors, h_last })
    }
}

impl DecodeStateApi for Gemma4State {
    type Snapshot = Gemma4Snapshot;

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
    /// another lineage's rows ([`ring_holds`]).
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
        let held = rings(self).iter().all(|&(_, slots, _)| {
            ring_holds(self.pos, fed_from, pos, self.window, slots)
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
        let lo = snapshot.pos.saturating_sub(self.window);
        for ((ring, slots, per_slot), src) in
            rings(self).into_iter().zip(&snapshot.tensors)
        {
            let mut at = 0;
            for (start, count) in ring_ranges(lo, snapshot.pos, slots) {
                host_copy_at(src, at, ring, start * per_slot, count * per_slot);
                at += count * per_slot;
            }
        }
        host_copy(&snapshot.h_last, &self.h_last, self.h_last.byte_len());
        self.pos = snapshot.pos;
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
        let chunks: Vec<&[u32]> = tokens.chunks(self.prefill_rows).collect();
        let mut fed = 0;
        for (i, chunk) in chunks.iter().enumerate() {
            if stop() {
                return Ok(fed);
            }
            let last = i + 1 == chunks.len();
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
            fed += chunk.len();
        }
        Ok(fed)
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

/// The context a longer prompt run must keep to be taken.
pub(crate) const PROMPT_RUN_CONTEXT_FLOOR: usize = 16384;

/// The prompt run a memory limit takes, from each run's fitted context
/// (`(rows, context)`, longest run first and 256 rows last; `None` where
/// less than 4096 tokens fit): the longest run that keeps a context of
/// [`PROMPT_RUN_CONTEXT_FLOOR`] tokens, or that of the last run when that
/// is less. On a 16 GB tier 512-row runs prefill a 4K prompt 22% faster
/// than 256-row ones for ~3.6K tokens of its 25K context (UD-IQ2_M,
/// 2026-11-15). `None` when nothing fits.
pub(crate) fn choose_prompt_run(fits: &[(usize, Option<usize>)]) -> Option<usize> {
    let floor = fits.last()?.1?.min(PROMPT_RUN_CONTEXT_FLOOR);
    fits.iter().position(|f| f.1.is_some_and(|c| c >= floor))
}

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

impl LanguageModel for Gemma4Model {
    type State = Gemma4State;
    type Scratch = Scratch;

    const MODEL_ID: &'static str = "gemma-4-26b-a4b";

    fn served_id(path: &Path) -> &'static str {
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
        let explicit_slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .or(options.expert_slots);

        // Derive an automatic memory limit when `--memory-limit-gb` is omitted
        // and the GGUF file won't fit comfortably in live available RAM / GPU
        // working set (matching `qwen4exp`), and cap explicit limits on Linux
        // to the GPU heap working set.
        let mut effective_limit = {
            let working_set = ctx.recommended_working_set() as u64;
            options
                .memory_limit
                .map(|requested| {
                    #[cfg(target_os = "linux")]
                    {
                        crate::qwen4exp::model::cap_limit_to_working_set(
                            requested,
                            working_set,
                        )
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        requested
                    }
                })
                .or_else(|| {
                    let mut file_bytes = std::fs::metadata(path).ok()?.len();
                    if let Some(mp) = options.mmproj.as_deref()
                        && let Ok(meta) = std::fs::metadata(mp)
                    {
                        file_bytes = file_bytes.saturating_add(meta.len());
                    }
                    crate::qwen4exp::model::auto_gguf_memory_limit(
                        file_bytes,
                        crate::qwen4exp::weights::physical_memory(),
                        crate::qwen4exp::weights::available_memory(),
                        working_set,
                        crate::qwen4exp::weights::aurora_gpu_budget(ctx),
                        false,
                    )
                })
        };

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
                    crate::qwen4exp::expert_store::GgufExpertStore::open_fused_gate_up(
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
                .saturating_add(4096u64.saturating_mul(partial_bytes_per_token(&probe_cfg)));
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
                    m.swa_ring_slots = super::model::ring_slots_for(
                        &m.cfg,
                        m.has_non_causal_vision(),
                    );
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
                    avail.saturating_mul(4) < store.total_expert_bytes().saturating_mul(3)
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
                    let min_slab = stream_store
                        .as_ref()
                        .map_or(0u64, |s| s.min_slab_bytes());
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
            if crate::qwen4exp::expert_store::GgufExpertStore::resolve_nocache(
                model.memory_limit,
            ) {
                store.set_nocache(true)?;
            }
            let bucket_slots = if let Some(n) = explicit_slots {
                store.split_slots_for_total(n)?
            } else {
                let limit = model
                    .memory_limit
                    .context("streaming without --expert-slots requires a memory limit")?;
                let used = (ctx.current_allocated() + model.ane_non_vulkan_bytes()) as u64;
                // Measure 1024-row and 512-row scratch footprints before sizing
                // the GPU expert slab. On M4 Air (2026-12-09), 1024-row prefill
                // chunks cut SSD expert sweeps per 1.6K prompt by 33-50% (+30%
                // prefill tok/s) for ~180 MiB of extra scratch (~90 slots), so
                // prefer 1024 rows whenever `budget_full >= store.min_slab_bytes()`.
                let probe_scratch = |m: &mut Gemma4Model, rows: usize| -> Result<u64> {
                    let before_sc = ctx.current_allocated();
                    m.prefill_rows = rows;
                    let probe_sc = m.new_scratch(ctx, 1)?;
                    let est = ctx.current_allocated().saturating_sub(before_sc) as u64;
                    drop(probe_sc);
                    m.prefill_rows = PREFILL_ROWS;
                    Ok(est)
                };
                let scratch_full = probe_scratch(&mut model, PREFILL_ROWS)?;
                let scratch_half = probe_scratch(&mut model, PREFILL_ROWS / 2)?;

                let target_ctx = options
                    .session_context
                    .map_or(8192, |s| s.max_seq)
                    .clamp(4096, 16384);
                let session_for = |ctx_len: usize| -> u64 {
                    model
                        .session_peak(capacity_cap(ctx_len), checkpoints)
                        .saturating_add(
                            (ctx_len as u64)
                                .saturating_mul(partial_bytes_per_token(&model.cfg)),
                        )
                };
                let fixed_for = |scratch_est: u64, ctx_len: usize| -> u64 {
                    used.saturating_add(scratch_est)
                        .saturating_add(PASS_ARENAS as u64)
                        .saturating_add(session_for(ctx_len))
                };
                let budget_full = limit.saturating_sub(fixed_for(scratch_full, target_ctx));
                let budget_half = limit.saturating_sub(fixed_for(scratch_half, target_ctx));
                let slab_budget = if budget_full >= store.min_slab_bytes() {
                    budget_full
                } else if budget_half >= store.min_slab_bytes() {
                    budget_half
                } else {
                    limit.saturating_sub(fixed_for(scratch_half, 4096))
                };
                store.split_slots_for_budget(slab_budget)?
            };
            let slab_bytes: u64 = bucket_slots
                .iter()
                .zip(store.buckets())
                .map(|(&s, b)| s as u64 * b.slice_bytes() as u64)
                .sum();
            let total_slots: usize = bucket_slots.iter().sum();
            let total_exps = store.layers() * store.experts();
            let usage_out = std::env::var_os("LILY_EXPERT_USAGE_OUT")
                .map(std::path::PathBuf::from)
                .or_else(|| options.expert_usage_out.clone());
            let usage_env =
                std::env::var_os("LILY_EXPERT_USAGE").map(std::path::PathBuf::from);
            let (usage_path, usage_explicit) = match usage_env
                .or_else(|| options.expert_usage.clone())
            {
                Some(p) => (Some(p), true),
                None => (
                    usage_out.clone().filter(|p| p.exists()).or_else(|| {
                        let next_to_it = path.parent()?.join("expert-usage.json");
                        next_to_it.exists().then_some(next_to_it)
                    }),
                    false,
                ),
            };
            let ranking = match &usage_path {
                Some(p) => {
                    let loaded = crate::qwen4exp::expert_store::UsageRanking::load(p)?;
                    if loaded.layers == model.cfg.n_layer
                        && loaded.experts == model.cfg.n_expert
                    {
                        loaded
                    } else if usage_explicit {
                        anyhow::bail!(
                            "expert usage {} ({} layers, {} experts) does not match gemma4 ({} layers, {} experts)",
                            p.display(),
                            loaded.layers,
                            loaded.experts,
                            model.cfg.n_layer,
                            model.cfg.n_expert
                        );
                    } else {
                        crate::qwen4exp::expert_store::UsageRanking::uniform(
                            model.cfg.n_layer,
                            model.cfg.n_expert,
                        )
                    }
                }
                None => crate::qwen4exp::expert_store::UsageRanking::uniform(
                    model.cfg.n_layer,
                    model.cfg.n_expert,
                ),
            };
            let adapt = std::env::var("LILY_EXPERT_ADAPT").map_or(true, |v| v != "0");
            let half_life = std::env::var("LILY_EXPERT_HALF_LIFE")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(crate::qwen4exp::expert_store::LiveUsage::HALF_LIFE_TOKENS);
            let lru_share = std::env::var("LILY_EXPERT_LRU_SHARE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok());
            let mut cache =
                crate::qwen4exp::expert_cache::ExpertCache::new_gguf(
                    ctx,
                    &store,
                    &bucket_slots,
                )?;
            cache.fill_and_serve_gguf(
                store,
                &ranking,
                model.cfg.n_expert_used,
                lru_share,
                half_life,
                adapt,
                usage_out,
            )?;
            eprintln!(
                "gemma4 expert cache: {total_slots}/{total_exps} slots ({:.1}% resident, {:.2} GiB slab)",
                100.0 * total_slots as f64 / total_exps.max(1) as f64,
                slab_bytes as f64 / (1u64 << 30) as f64,
            );
            model.attach_expert_cache(cache)?;
        }
        if let Some(limit) = model.memory_limit {
            // The weights, a scratch as the server allocates it (made here
            // once to measure it; its attention partials grow with the
            // context, which fit_context counts per token), any non-Vulkan ANE
            // kernel memory, and the passes' argument arenas, then the longest
            // context whose session fits the rest: the server caps --max-seq
            // there.
            let fit_for_model = |m: &mut Gemma4Model| -> Result<(usize, usize, usize)> {
                let before = ctx.current_allocated();
                let ane = m.ane_non_vulkan_bytes();
                let mut fits = Vec::new();
                for rows in [PREFILL_ROWS, PREFILL_ROWS / 2, PREFILL_ROWS / 4] {
                    m.prefill_rows = rows;
                    let probe = m.new_scratch(ctx, 1)?;
                    let scratch = ctx.current_allocated().saturating_sub(before);
                    drop(probe);
                    let allocated = before + scratch + PASS_ARENAS + ane;
                    let context =
                        m.fit_context(limit, allocated as u64, checkpoints).ok();
                    fits.push((rows, allocated, context));
                }
                let contexts: Vec<(usize, Option<usize>)> =
                    fits.iter().map(|&(rows, _, c)| (rows, c)).collect();
                let pick = choose_prompt_run(&contexts).unwrap_or(fits.len() - 1);
                let (rows, allocated, _) = fits[pick];
                m.prefill_rows = rows;
                let context = m.fit_context(limit, allocated as u64, checkpoints)?;
                Ok((rows, allocated, context))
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
                limit.saturating_sub(allocated as u64) as f64 / 1e9,
                allocated as f64 / 1e9,
                model.session_peak(capacity_cap(context), checkpoints) as f64 / 1e9,
            );
        }
        Ok(model)
    }

    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }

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
        let vocab = self.cfg.vocab;
        let copy_matches = !drafts.is_empty() && drafts == copy_drafts.as_slice();
        let neural_matches = !drafts.is_empty()
            && drafts.len() <= state.last_drafts.len()
            && drafts == &state.last_drafts[..drafts.len()];
        let use_spec =
            samples(params) && self.draft.is_some() && (copy_matches || neural_matches);
        let sc: &Scratch = scratch;
        self.run_rows(ctx, state, sc, rows, Logits::All, |pass| {
            for r in 0..rows {
                let logits = sc.logits.view(r * vocab, &[vocab])?;
                let out = sc.draws.view(r, &[1])?;
                if use_spec && r < drafts.len() {
                    let dist = self
                        .draft
                        .as_ref()
                        .expect("draft checked above")
                        .draft_dist(r)?;
                    let draft_tok = sc.tokens.view(1 + r, &[1])?;
                    sample_spec_f32(
                        ctx,
                        pass,
                        &logits,
                        sc.sampler(),
                        params,
                        step0 + r,
                        &dist,
                        &draft_tok,
                        &out,
                    )?;
                } else {
                    sample_f32(
                        ctx,
                        pass,
                        &logits,
                        sc.sampler(),
                        params,
                        step0 + r,
                        &out,
                    )?;
                }
                pass.memory_barrier()?;
            }
            Ok(())
        })?;
        let draws = scratch.draws.to_u32()?[..rows].to_vec();
        state.spec =
            Some((state.pos, rows, draws.clone(), next_drafts, *params, step0));
        state.pos += rows;
        // The next drafts are drawn in finish_speculation, once the kept
        // count is known.
        Ok((draws, ctx.begin()?.commit()?))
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
        ensure!(accepted < rows, "{accepted} accepted of {} drafts", rows - 1);
        // Rows past the accepted ones wrote cache slots that later
        // positions overwrite before anything reads them.
        state.pos = pos0 + 1 + accepted;
        state.last_drafts.clear();
        scratch.copy_drafts.clear();
        // The pass left its last row's hidden in h_last; the draft model's
        // input is the last kept row's (the GPU is idle on both).
        if accepted + 1 < rows {
            let h = scratch.h_row(accepted, self.cfg.hidden)?;
            host_copy(&h, &state.h_last, state.h_last.byte_len());
        }
        for &token in &draws[accepted + 1..] {
            scratch.sampler().uncount(token);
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
            step0 + accepted + 1,
        )
    }

    fn max_position_embeddings(&self) -> usize {
        self.context_cap
    }

    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        super::tokenizer::stop_ids(&self.gguf).unwrap_or_else(|_| vec![self.cfg.eos])
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab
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

    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        Gemma4Model::weight_buffers(self)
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

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_rows)
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4State,
        scratch: &mut Scratch,
        tokens: &[u32],
        vision: Option<&crate::qwen4exp::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "Qwen4 vision input is not valid for Gemma 4");
        self.prefill_chunks(ctx, state, scratch, tokens, None, stop)
    }

    fn encode_gemma4_media(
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
