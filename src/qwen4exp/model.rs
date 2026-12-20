//! The Qwen3.8-Flash-Next model graph: single-token decode steps plus a
//! batched prefill path that processes `PREFILL_CHUNK` prompt tokens per
//! command buffer.
//!
//! Compared with the Qwen3.5 graph the residual is a `hc_count`-wide stream
//! read through a gated low-rank mixer before every block and written back
//! through per-stream scalar gates (hyper-connections); decoder layer 1 adds
//! the hashed n-gram embedding; and the full-attention layers run Qwen Sparse
//! Attention once the context exceeds the indexer budget.

use std::path::Path;

use anyhow::{Context as _, Result, ensure};

use crate::engine::batch::StepSync;
use std::rc::Rc;

use crate::engine::prefill;
use crate::engine::{
    BatchRow, CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions,
    PrefixVisitor, RowsInFlight, RowsStepTiming, ScratchApi, Segment, SnapshotApi,
    VisionMode, VisionTower,
};
use crate::kernels::attention::{
    Kv, KvCache, KvFormat, MAX_SEQ, k_norm_rope_scatter_decode, kv_dequant_nvfp4,
    kv_dequant_q8, q_norm_rope_split_decode, rope_neox, scatter_kv, sdpa_decode,
    sdpa_prefill, sdpa_split_scratch_splits, split_q_gate,
};
#[cfg(target_os = "linux")]
use crate::kernels::attention::{
    SDPA_ROWS_SPLIT_MAX_ROWS, k_norm_rope_scatter_rows, q_norm_rope_split_rows,
    sdpa_rows_split, sdpa_rows_split_nvfp4, sdpa_rows_split_q8,
    sdpa_rows_split_q8_scratch_numel, sdpa_rows_split_scratch_numel,
};
use crate::kernels::elementwise::{
    add_bf16, copy_words, gather_row_bf16, sigmoid_mul_bf16,
};
use crate::kernels::gdn::{
    GDN_HEAD_DIM, GDN_STATE_DTYPE, GdnChunkStaging, GdnGate, GdnRegscanStaging,
    conv1d_prefill, conv1d_step, gated_rmsnorm, gdn_chunk_staging_shapes,
    gdn_prefill_mid, gdn_step_gated_fused,
};
use crate::kernels::hc::{
    HC_FUSED_MAX_ROWS, fused_read_supported, hc_broadcast_bf16, hc_inject_bf16,
    hc_mix_bf16, hc_read_down_q8, hc_read_down_q8_rows, hc_read_up_mix_q8,
    hc_read_up_mix_q8_rows, rmsnorm_grouped_bf16, silu_scaled_bf16,
};
use crate::kernels::loop_sidecar::{loop_hc_syndrome, loop_select_rows};
use crate::kernels::moe::ROUTER_MAX_K;
use crate::kernels::norm::rmsnorm_bf16;
use crate::kernels::ple;
use crate::kernels::qsa::{self, INDEXER_D, SparseAttnRoute, SparseSplitScratch};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, VerifyBarriers, VerifySampling,
    sample_f32,
};
use crate::kernels::skinny;
use crate::kernels::spec::ctrl_words;
use crate::kernels::state_codec::{self, CachedStates, state_codec_layer_bytes};
use crate::kernels::{Arg, Pos, Rope};
use crate::metal::{
    BlitCopy, ComputePass, EncodedPass, MetalContext, PendingPass, SharedEvent,
};
use crate::moe_ffn::{
    DecodeMoeIo, MoeDims, MoeScratch, PrefillMoeIo, PrefillMoeScratch, decode_moe,
    embed_rows, linear_gemv, linear_gemv_sets, prefill_moe, prefix_rows, project_mat,
    project_stack_or_slices, route_decode, route_rows,
};
use crate::tensor::{DType, Tensor};

use super::expert_cache::ExpertCacheStats;
use super::vision::{self, VisionScratch};

use super::config::{GateAct, Qwen4ExpConfig};
use super::ngram::{NgramHasher, NgramStorage, NgramTable, StagedRows};
use super::weights::{
    self, AttnWeights, GdnWeights, HcWeights, LayerWeights, Mixer, ModelWeights,
    MtpWeights, PleWeights,
};

/// Every RMSNorm in this model is zero-centered: gain = 1 + weight. (The GDN
/// GatedNorm is the exception and uses a plain gain.)
pub(super) const NORM_WEIGHT_BIAS: f32 = 1.0;

/// Prompt tokens processed by one prefill command buffer.
const PREFILL_CHUNK: usize = 4096;

/// Queries per sparse-attention sub-batch: bounds the `[QB, blocks]` score
/// matrix and the split partials while keeping the GPU busy.
const QSA_QUERY_BATCH: usize = 256;

/// Per-token caches grow in steps of this many tokens (the trunk's K/V take
/// 192 MiB a step in bf16, 102 MiB in q8, plus the indexer keys), so a
/// session's footprint follows its length.
pub(crate) const CAPACITY_STEP: usize = 8192;

/// Most draft tokens a speculative step may verify at once (up to 16 rows
/// including the pending token, matching wide verbatim `ContextCopy` bursts;
/// the spec scratch is sized dynamically to [`Qwen4ExpModel::verify_max_drafts`]).
pub const MAX_DRAFTS: usize = 15;
/// Prefill passes of more rows than this are gated
/// ([`crate::metal::ComputePass::gate_host_waits`]); the others route as
/// few experts per layer as a small verify pass whose misses take well under
/// the queue wait's time limit even when every one misses
/// (`docs/low-ram-experts.md`, "Timed-out waits").
pub(super) const GATED_PREFILL_ROWS: usize = 4;

/// How the batched (multi-row) graph is encoded: the serial encoder orders
/// every dispatch implicitly; the concurrent one runs a dependency level's
/// dispatches together and relies on the explicit barriers in this file.
/// Both give bit-identical results. Measured on the M5 Max: the concurrent
/// encoder wins for a few rows (53 ms → 22 ms at one row, where 2 229
/// dispatches each waited for the previous one), the serial encoder for big
/// chunks (8 000 tokens: 1 366 against 882 tok/s, where the coarse
/// level barriers stall more than the driver's own hazard tracking).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoder {
    Serial,
    Concurrent,
}

/// Row count up to which the batched graph is encoded concurrently.
const CONCURRENT_ROWS_MAX: usize = 16;

fn encoder_for(rows: usize) -> Encoder {
    if let Some(forced) = std::env::var_os("LILY_BATCHED_ENCODER") {
        return if forced == "serial" { Encoder::Serial } else { Encoder::Concurrent };
    }
    if rows <= CONCURRENT_ROWS_MAX { Encoder::Concurrent } else { Encoder::Serial }
}

/// What a batched pass computes after its layers.
#[derive(Clone, Copy)]
pub(super) enum BatchMode<'p> {
    /// Prompt prefill: logits (and a draw) for the last row only, plus the
    /// draft head's catch-up over the chunk when the model has one. `vision`
    /// is set for a prompt with images: per-row rotary positions and the
    /// vision rows that replace the placeholders' embeddings.
    Prefill {
        draw: Option<Draw<'p>>,
        vision: Option<&'p PrefillVision<'p>>,
        /// Number of trailing rows of this chunk that still fall inside
        /// DFlash2's sliding window at the end of the `prefill()` call (0 on
        /// prefix chunks that will be evicted before generation begins).
        dflash2_tail: usize,
    },
    /// Speculative verification: a draw per row (`step0 + row` indexes the
    /// request's draws), recurrent states after each row recorded for
    /// rollback, no draft-head work (that follows once acceptance is known).
    /// Never parked: committed whole once its inputs are staged (`spec.rs`).
    Verify { params: &'p SamplingParams, step0: usize },
}

pub use crate::engine::media::{ImageEmbeds, VisionInput};

/// A prefill chunk's share of a [`VisionInput`]: the position rows its
/// kernels read (U32 `[rows, 3]`, row `i` for sequence index `base + i`) and
/// the images whose rows may fall into the chunk.
pub(super) struct PrefillVision<'p> {
    positions: Tensor,
    base: usize,
    images: &'p [ImageEmbeds<'p>],
}

impl PrefillVision<'_> {
    fn rope(&self) -> Rope<'_> {
        Rope::Rows { positions: &self.positions, base: self.base }
    }
}

/// Vision rows replacing the embedding rows of one batch: the batch row the
/// run starts at and a `[rows, hidden]` bf16 view of the merged rows.
pub(super) struct RowOverride {
    row: usize,
    rows: Tensor,
}

/// The overrides of a batch whose row `j` holds token `first + j`, `rows`
/// rows long: every image span overlapping that range, clipped to it. Empty
/// for a batch without placeholders.
fn row_overrides(
    images: &[ImageEmbeds<'_>],
    first: usize,
    rows: usize,
    h: usize,
) -> Result<Vec<RowOverride>> {
    let mut out = Vec::new();
    for image in images {
        let a = image.span.start.max(first);
        let b = image.span.end().min(first + rows);
        if a >= b {
            continue;
        }
        ensure!(
            image.rows.shape() == [image.span.len, h]
                && image.rows.dtype() == DType::BF16,
            "image rows are {:?} {:?}, the span at {} needs bf16 [{}, {h}]",
            image.rows.shape(),
            image.rows.dtype(),
            image.span.start,
            image.span.len
        );
        out.push(RowOverride {
            row: a - first,
            rows: image.rows.view((a - image.span.start) * h, &[b - a, h])?,
        });
    }
    Ok(out)
}

/// Writes `overrides` into `x` (`[rows, h]` bf16, the gathered embeddings).
/// The caller orders this after the gather and before the next reader.
fn override_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    overrides: &[RowOverride],
    h: usize,
) -> Result<()> {
    for o in overrides {
        copy_words(ctx, pass, &o.rows, &x.view(o.row * h, o.rows.shape())?)?;
    }
    Ok(())
}

fn moe_dims(cfg: &Qwen4ExpConfig) -> MoeDims {
    MoeDims {
        num_experts: cfg.num_experts,
        top_k: cfg.num_experts_per_tok,
        moe_intermediate: cfg.moe_intermediate_size,
        hidden: cfg.hidden_size,
        norm_topk_prob: cfg.norm_topk_prob,
        gguf_down_cols: cfg.gguf_down_cols,
    }
}

pub struct Qwen4ExpModel {
    pub config: Qwen4ExpConfig,
    pub(super) weights: ModelWeights,
    pub(super) attn_scale: f32,
    gdn_scale: f32,
    gdn_gate: GdnGate,
    pub(super) hasher: Option<NgramHasher>,
    /// Prompt tokens per batched prefill pass: `PREFILL_CHUNK`, or what
    /// `LILY_PREFILL_CHUNK` says (up to twice that; under an expert cache
    /// the larger chunk streams the cold experts half as often per token,
    /// see docs/low-ram-experts.md for why it is not the default; resident,
    /// 8 192 measured no faster for 2.4 GB more scratch, see
    /// docs/architecture.md, "Prefill").
    prefill_chunk: usize,
    /// Whether a multi-chunk prefill stages chunk k+1's n-gram rows while
    /// the GPU runs chunk k (paged table only; on by default, off for the
    /// bit-identity test of the staging pipeline).
    ngram_ahead: bool,
    /// The draft head's narrow LM head and the draft gate (`spec.rs`): on
    /// unless `LILY_DRAFT_HEAD=full` / `LILY_DRAFT_GATE=0`
    /// ([`Self::set_draft_policy`] for tests).
    pub(super) draft_narrow: bool,
    pub(super) draft_gate: bool,
    /// Server cap chosen after the weights and verify window are known.
    #[cfg(target_os = "linux")]
    default_drafts: usize,
    /// Maximum neural chain supported, independent of a lower request cap.
    pub(super) spec_max_drafts: usize,
    /// Maximum total draft tokens a single `verify` pass and `SpecScratch`
    /// support (`>= spec_max_drafts`; widens to [`MAX_DRAFTS`] = 15 on
    /// full-resident >=48 GiB machines so `ContextCopy` can verify 16-row
    /// verbatim windows without inflating 16 GB laptop scratch).
    pub(super) verify_max_drafts: usize,
    /// Whether this device's GGUF verify kernels (`m = 1..=4`) are bit-exact
    /// row-count invariant (non-matrix-unit G16 kernels), allowing the draft
    /// gate to trim low-confidence proposals without changing greedy outputs.
    pub(super) g16_row_invariant: bool,
    /// Whether native MTP may use the wide confidence gate. Matrix kernels
    /// opt in only for compatible resident layouts after loading.
    pub(super) mtp_wide_row_invariant: bool,
    /// Whether every trunk layer stays on exact-F32 `m = 1..=8` G16 verify
    /// kernels even on matrix-unit GPUs (M5 Max), allowing row-invariant
    /// DFlash2 confidence gating up to 7 drafts.
    pub(super) wide_row_invariant: bool,
    /// The attention K/V caches' element format (`--kv-cache`); states and
    /// scratch made after [`Self::set_kv_format`] follow it.
    kv_format: KvFormat,
    /// Storage format of cached GDN recurrent-state checkpoints (`--cached-states`).
    cached_states: CachedStates,
    /// Which checkpoint this is ([`super::config::checkpoint_identity`],
    /// [`super::gguf::gguf_identity`]), part of the disk tier's key.
    checkpoint_id: String,
    /// The longest request context served: the checkpoint's, less the
    /// speculative lookahead under the attention kernel's limit, or what
    /// `--memory-limit-gb` fits ([`Self::fit_context`]).
    context_cap: usize,
    /// Scratch with its full prefill chunk from the start (a fitted
    /// `--memory-limit-gb`, [`Self::fit_context`]).
    prefill_upfront: bool,
    /// What the session store keeps free for the session a request holds
    /// under a fitted `--memory-limit-gb`: [`session_peak`] at the fitted
    /// context ([`crate::engine::MemoryPolicy::acquire_reserve`]).
    acquire_reserve: Option<u64>,
}

/// Cache rows a session needs past its request's tokens: a verify pass of
/// `MAX_DRAFTS + 1` rows and the `MAX_DRAFTS` the speculative step reserves
/// beyond them (`spec.rs`).
pub const LOOKAHEAD: usize = 2 * MAX_DRAFTS + 2;

pub(super) enum LayerState {
    Gdn {
        /// Recurrent state, fp32 `[H, 128, 128]`.
        state: Tensor,
        /// Double-buffered conv window, bf16 `[C, KD-1]` each (see the
        /// Qwen3.5 graph for the buffering contract).
        conv_windows: [Tensor; 2],
    },
    Attn {
        /// `[KVH, max_seq, D]`, bf16 or q8 (`--kv-cache`).
        k_cache: KvCache,
        v_cache: KvCache,
        /// Raw indexer keys, bf16 `[max_seq, INDEXER_D]`.
        idx_keys: Tensor,
        /// Normed, roped block keys, bf16 `[max_seq / ratio, INDEXER_D]`.
        blk_keys: Tensor,
    },
}

/// Per-Layer Embedding recurrent state: the two-token hash history (host
/// side, since the host hashes) and the dilated conv window, double-buffered
/// like the GDN conv windows.
pub(super) struct PleState {
    pub(super) hist: [u32; 2],
    pub(super) conv_windows: [Tensor; 2],
    eos: u32,
}

/// The draft head's per-session state: its attention caches (positions
/// aligned with the trunk's) and the trunk's wide residual for the last fed
/// token, which pairs with the next token to form the head's next input.
pub(super) struct MtpState {
    pub(super) layer: LayerState,
    /// bf16 `[hc_count * h]`.
    pub(super) hidden: Tensor,
}

/// A verify pass whose acceptance is still pending: enough to roll the state
/// back to any accepted prefix of the verified tokens.
pub(super) struct SpecPending {
    pub(super) pos_before: usize,
    pub(super) hist_before: Option<[u32; 2]>,
    /// The verified tokens (pending token first, then the drafts).
    pub(super) tokens: Vec<u32>,
    /// The trunk's draw per row.
    pub(super) sampled: Vec<u32>,
    pub(super) uses_penalties: bool,
    /// Proposals the draft pass behind the verify pass chains.
    pub(super) chain: usize,
    /// Whether the proposals verified by this pass came from DFlash2 (as
    /// opposed to `blk.40` MTP).
    pub(super) verified_dflash2: bool,
    /// Whether the follow-up draft pass queued behind this verify pass ran
    /// DFlash2 (as opposed to `blk.40` MTP).
    pub(super) drafted_dflash2: bool,
    /// GPU end time of the verify pass (`LILY_PROFILE` only), for the gap to
    /// the draft pass.
    pub(super) verify_gpu_end: Option<f64>,
}

impl PleState {
    fn reset(&mut self) {
        self.hist = [self.eos, self.eos];
        for w in &self.conv_windows {
            w.zero_fill();
        }
    }
}

pub struct DecodeState {
    /// Unique monotonic allocation id for this `DecodeState` (never reused
    /// across freed GPU buffers, preventing ABA aliasing in batched rollback
    /// pointer caches).
    pub(super) id: u64,
    pub pos: usize,
    /// What every token fed from now on adds to its sequence index to get
    /// its rotary position on all three axes (VISION.md `rope_deltas`): 0
    /// for a text prompt, negative after an image. Set from the prompt's
    /// [`super::positions::Positions`] by [`Qwen4ExpModel::prefill_with_vision`] (the engine
    /// sets it when it acquires a session); a pure function of the prompt,
    /// so it is not part of a snapshot or the disk tier and a restore leaves
    /// it alone.
    pub rope_delta: i64,
    /// Tokens the per-token caches hold; grows in `CAPACITY_STEP`s.
    capacity: usize,
    pub(super) layers: Vec<LayerState>,
    /// Which double-buffered window slot is current (all recurrent layers
    /// advance in lockstep): prefill chunks read it, write the other, then
    /// flip; decode steps update it in place.
    pub(super) conv_slot: usize,
    pub(super) ple: Option<PleState>,
    pub(super) mtp: Option<MtpState>,
    pub(super) dflash2: Option<super::dflash2::DFlash2State>,
    /// Reactive drafter selector when both DFlash2 and full-context MTP
    /// (`blk.40`) are loaded in the same session.
    pub(super) hybrid: Option<super::dflash2::HybridDrafter>,
    /// Which drafter produced the currently pending proposals (`true` = DFlash2).
    pub(super) last_draft_dflash2: bool,
    /// Which drafter produced the proposals verified by the last completed step.
    pub(super) last_verified_dflash2: bool,
    pub(super) spec: Option<SpecPending>,
    /// The next verify pass encoded ahead and what it needs (`spec.rs`).
    #[cfg(target_os = "linux")]
    pub(super) ahead: super::spec::SpecAhead,
    /// Where the last token outside the draft head's narrow LM head was fed
    /// (`spec.rs`, [`super::spec::DraftVocab`]).
    pub(super) draft_vocab: super::spec::DraftVocab,
    kv_format: KvFormat,
    cached_states: CachedStates,
    kv_heads: usize,
    head_dim: usize,
    ratio: usize,
}

/// Cached GDN recurrent states inside a [`Snapshot`].
enum CachedGdnStates {
    /// Uncompressed FP32 tensors, one per GDN layer.
    Exact(Vec<Tensor>),
    /// Packed INT8 block-32 codes + BF16 scales across all GDN layers.
    Int8 { codes: Tensor, layers: usize, rows: usize, cols: usize },
}

impl CachedGdnStates {
    fn byte_len(&self) -> usize {
        match self {
            Self::Exact(ts) => ts.iter().map(Tensor::byte_len).sum(),
            Self::Int8 { codes, .. } => codes.byte_len(),
        }
    }
}

/// The recurrent part of a [`DecodeState`] at one position: GDN states and
/// conv windows, the PLE conv window and hash history, the draft head's
/// last hidden.
pub struct Snapshot {
    pos: usize,
    gdn_states: CachedGdnStates,
    /// Per GDN layer, in layer order: conv window BF16 `[C, KD-1]`.
    gdn_windows: Vec<Tensor>,
    ple: Option<([u32; 2], Tensor)>,
    mtp_hidden: Option<Tensor>,
    dflash2: Option<super::dflash2::DFlash2Snapshot>,
    /// Whether `blk.40` MTP caches were kept valid up to `pos` (false if a
    /// hybrid session ran plain decode `drafts = 0` before snapshotting).
    hybrid_mtp_valid: bool,
    /// Which LM head the draft head takes from here (not in the persisted
    /// layout: a disk read takes [`super::spec::DraftVocab::after_disk_restore`]).
    draft_vocab: super::spec::DraftVocab,
}

impl SnapshotApi for Snapshot {
    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        self.gdn_states.byte_len()
            + self.gdn_windows.iter().map(Tensor::byte_len).sum::<usize>()
            + self.ple.as_ref().map_or(0, |(_, w)| w.byte_len())
            + self.mtp_hidden.as_ref().map_or(0, Tensor::byte_len)
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
    }

    fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(
            self.dflash2.is_none(),
            "sessions with DFlash2 do not persist to the disk tier"
        );
        match &self.gdn_states {
            CachedGdnStates::Exact(states) => Ok(recurrent_layout(
                self.pos,
                states.iter().zip(&self.gdn_windows),
                self.ple.as_ref().map(|(hist, window)| (*hist, window)),
                self.mtp_hidden.as_ref(),
            )),
            CachedGdnStates::Int8 { codes, .. } => Ok(recurrent_layout_int8(
                self.pos,
                Segment::tensor(codes),
                self.gdn_windows.iter(),
                self.ple.as_ref().map(|(hist, window)| (*hist, window)),
                self.mtp_hidden.as_ref(),
            )),
        }
    }
}

/// Persisted recurrent state for `CachedStates::Int8`: position (u64 LE);
/// one contiguous block of encoded GDN states; per GDN layer the conv window;
/// PLE hash history and window; draft head's hidden.
fn recurrent_layout_int8<'t>(
    pos: usize,
    codes: Segment,
    windows: impl Iterator<Item = &'t Tensor>,
    ple: Option<([u32; 2], &'t Tensor)>,
    mtp_hidden: Option<&'t Tensor>,
) -> Vec<Segment> {
    let mut out = vec![Segment::Bytes((pos as u64).to_le_bytes().to_vec()), codes];
    for window in windows {
        out.push(Segment::tensor(window));
    }
    if let Some((hist, window)) = ple {
        let mut bytes = hist[0].to_le_bytes().to_vec();
        bytes.extend_from_slice(&hist[1].to_le_bytes());
        out.push(Segment::Bytes(bytes));
        out.push(Segment::tensor(window));
    }
    if let Some(hidden) = mtp_hidden {
        out.push(Segment::tensor(hidden));
    }
    out
}

/// The persisted recurrent state: position (u64 LE); per GDN layer the state
/// then the conv window; the PLE hash history (2 x u32 LE) and window; the
/// draft head's hidden. Shapes come from the model, so nothing else is
/// written. A [`Snapshot`] and a live [`DecodeState`] (its current conv
/// slot) lay out the same way, which is what lets a state at rest be written
/// without taking a snapshot first.
fn recurrent_layout<'t>(
    pos: usize,
    gdn: impl Iterator<Item = (&'t Tensor, &'t Tensor)>,
    ple: Option<([u32; 2], &'t Tensor)>,
    mtp_hidden: Option<&'t Tensor>,
) -> Vec<Segment> {
    let mut out = vec![Segment::Bytes((pos as u64).to_le_bytes().to_vec())];
    for (state, window) in gdn {
        out.push(Segment::tensor(state));
        out.push(Segment::tensor(window));
    }
    if let Some((hist, window)) = ple {
        let mut bytes = hist[0].to_le_bytes().to_vec();
        bytes.extend_from_slice(&hist[1].to_le_bytes());
        out.push(Segment::Bytes(bytes));
        out.push(Segment::tensor(window));
    }
    if let Some(hidden) = mtp_hidden {
        out.push(Segment::tensor(hidden));
    }
    out
}

/// Rows of an attention layer's block-key store for `capacity` tokens: one
/// per complete indexer block, at least one. Capacities are multiples of the
/// ratio (the config admits only 4), so this also covers the partial block a
/// prefix of up to `capacity` tokens starts ([`attn_prefix_plan`] checks).
fn block_key_rows(capacity: usize, ratio: usize) -> usize {
    (capacity / ratio).max(1)
}

/// Which of an attention layer's caches a [`PrefixRegion`] lies in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttnStore {
    K,
    V,
    /// A q8 cache's group scales, `[heads, capacity, D / 32]`.
    KScales,
    VScales,
    IdxKeys,
    BlkKeys,
}

/// One region of an attention layer's persisted cache prefix: `rows` rows
/// of `store` from row `first` (K and V are `[heads, capacity, d]`, so head
/// `h` starts at row `h * capacity`), followed in the layout by `skip` rows
/// of the same width that a reader of a shorter prefix passes over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefixRegion {
    store: AttnStore,
    first: usize,
    rows: usize,
    skip: usize,
}

/// The regions of a `tokens`-token prefix of one attention layer, in the
/// fixed persistence order: K per head, V per head, (a q8 cache's K scales
/// per head, V scales per head,) indexer keys, block keys of the blocks
/// those tokens start. `written` is how many tokens the
/// persisted layout was produced for (`>= tokens`; writers pass `tokens` and
/// skip nothing); `heads`, `capacity` and `block_rows` describe the state on
/// this side of the layout.
///
/// Every length that describes the layout (rows and skips) depends on
/// `tokens`, `written` and `ratio` alone; the state's geometry only places
/// the rows within its own buffers, and a prefix it cannot hold is an error
/// rather than a shorter read. A restore builds its state for the prompt,
/// not for the disk entry, so it can hold far fewer block-key rows than the
/// writer did: sizing the skip by them once read a checkpoint inside a
/// 32K-token entry into an 8K state with every later region at the wrong
/// offset, silently.
fn attn_prefix_plan(
    heads: usize,
    capacity: usize,
    q8: bool,
    block_rows: usize,
    ratio: usize,
    tokens: usize,
    written: usize,
) -> Result<Vec<PrefixRegion>> {
    ensure!(tokens <= written, "prefix of {tokens} tokens from a layout of {written}");
    ensure!(tokens <= capacity, "prefix of {tokens} exceeds capacity {capacity}");
    let (blocks, written_blocks) = (tokens.div_ceil(ratio), written.div_ceil(ratio));
    ensure!(
        blocks <= block_rows,
        "prefix of {tokens} tokens needs {blocks} block keys, the state holds {block_rows}"
    );
    let per_token = |store, first| PrefixRegion {
        store,
        first,
        rows: tokens,
        skip: written - tokens,
    };
    let mut out = Vec::with_capacity(4 * heads + 2);
    let per_head: &[AttnStore] = if q8 {
        &[AttnStore::K, AttnStore::V, AttnStore::KScales, AttnStore::VScales]
    } else {
        &[AttnStore::K, AttnStore::V]
    };
    for &store in per_head {
        out.extend((0..heads).map(|h| per_token(store, h * capacity)));
    }
    out.push(per_token(AttnStore::IdxKeys, 0));
    out.push(PrefixRegion {
        store: AttnStore::BlkKeys,
        first: 0,
        rows: blocks,
        skip: written_blocks - blocks,
    });
    Ok(out)
}

/// The plan fixes the file order and the indexer's block rounding. The
/// visitor handles byte lengths and the tails of partially restored regions.
fn attn_prefix_regions(
    lstate: &LayerState,
    tokens: usize,
    written: usize,
    ratio: usize,
    visitor: &mut PrefixVisitor<'_>,
) -> Result<()> {
    let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate else {
        return Ok(());
    };
    let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    let (heads, capacity, _) = k_cache.kv().shape();
    ensure!(idx_keys.shape()[0] == capacity, "attention caches of mismatched capacity");
    let plan = attn_prefix_plan(
        heads,
        capacity,
        format != KvFormat::Bf16,
        blk_keys.shape()[0],
        ratio,
        tokens,
        written,
    )?;
    let scales = |c: &'_ KvCache| -> Result<Tensor> {
        c.scales.clone().ok_or_else(|| anyhow::anyhow!("q8 region of a bf16 cache"))
    };
    for region in plan {
        let owned;
        let store = match region.store {
            AttnStore::K => &k_cache.values,
            AttnStore::V => &v_cache.values,
            AttnStore::KScales => {
                owned = scales(k_cache)?;
                &owned
            }
            AttnStore::VScales => {
                owned = scales(v_cache)?;
                &owned
            }
            AttnStore::IdxKeys => idx_keys,
            AttnStore::BlkKeys => blk_keys,
        };
        let width = store.shape()[store.shape().len() - 1];
        visitor.rows(store, region.first, region.rows, region.skip, width)?;
    }
    Ok(())
}

/// Copies of `sources`, in order, made in one GPU pass and one wait. A
/// recurrent snapshot copies 74 tensors with the full model: a pass and a
/// wait per tensor took 17 ms in all, one pass for all of them takes 7.3 ms,
/// most of which is `Tensor::zeros`' allocation and first touch (about
/// 5 ms).
fn clone_tensors(ctx: &MetalContext, sources: &[&Tensor]) -> Result<Vec<Tensor>> {
    let copies = sources
        .iter()
        .map(|t| Tensor::zeros(ctx, t.shape(), t.dtype()))
        .collect::<Result<Vec<_>>>()?;
    crate::engine::cache::blit_tensors(ctx, sources.iter().copied().zip(&copies))?;
    Ok(copies)
}

/// Copies the first `rows` rows of every `[heads, cap, d]` head block from
/// `src` to `dst` (one dtype, possibly different capacities).
fn head_block_copies<'t>(
    src: &'t Tensor,
    dst: &'t Tensor,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    let (heads, src_cap, d) = (src.shape()[0], src.shape()[1], src.shape()[2]);
    let dst_cap = dst.shape()[1];
    ensure!(
        rows <= src_cap
            && rows <= dst_cap
            && dst.shape()[0] == heads
            && dst.shape()[2] == d,
        "cache copy shape mismatch"
    );
    ensure!(src.dtype() == dst.dtype(), "cache copy between dtypes");
    let row_bytes = d * src.dtype().size();
    for h in 0..heads {
        out.push(BlitCopy {
            src,
            src_offset: h * src_cap * row_bytes,
            dst,
            dst_offset: h * dst_cap * row_bytes,
            len: rows * row_bytes,
        });
    }
    Ok(())
}

/// [`head_block_copies`] of a K or V cache's values and, when q8, scales.
fn kv_copies<'t>(
    src: &'t KvCache,
    dst: &'t KvCache,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    ensure!(src.kv().format()? == dst.kv().format()?, "cache copy between K/V formats");
    head_block_copies(&src.values, &dst.values, rows, out)?;
    if let (Some(s), Some(d)) = (&src.scales, &dst.scales) {
        head_block_copies(s, d, rows, out)?;
    }
    Ok(())
}

/// Copies the first `rows` rows of a `[cap, d]` store (both bf16, possibly
/// different capacities). Rows either side lacks are an error, as in
/// [`head_block_copies`], not a shorter copy: a prefix cut short here would
/// leave the destination's tail rows stale without a word.
fn row_copy<'t>(
    src: &'t Tensor,
    dst: &'t Tensor,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    ensure!(
        rows <= src.shape()[0]
            && rows <= dst.shape()[0]
            && dst.shape()[1] == src.shape()[1],
        "row copy of {rows} rows between stores of {} and {}",
        src.shape()[0],
        dst.shape()[0]
    );
    let row_bytes = src.shape()[1] * src.dtype().size();
    out.push(BlitCopy {
        src,
        src_offset: 0,
        dst,
        dst_offset: 0,
        len: rows * row_bytes,
    });
    Ok(())
}

impl DecodeState {
    /// Returns the state to position zero. KV and indexer caches need no
    /// clearing: rows past `pos` are never read and get overwritten. The GPU
    /// must be idle on this state's buffers.
    /// Whether the active speculative drafter for this session is DFlash2
    /// (`false` when only `blk.40` MTP is loaded or when a hybrid session has
    /// switched to `blk.40` MTP).
    pub(super) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        self.hybrid
            .as_ref()
            .is_none_or(|h| h.active() == super::dflash2::DrafterKind::DFlash2)
    }

    pub fn reset(&mut self) -> Result<()> {
        for lstate in &self.layers {
            if let LayerState::Gdn { state, conv_windows } = lstate {
                state.zero_fill();
                conv_windows[0].zero_fill();
                conv_windows[1].zero_fill();
            }
        }
        if let Some(ple) = &mut self.ple {
            ple.reset();
        }
        if let Some(mtp) = &self.mtp {
            mtp.hidden.zero_fill();
        }
        if let Some(df) = &self.dflash2 {
            df.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.spec = None;
        self.draft_vocab = Default::default();
        self.pos = 0;
        self.rope_delta = 0;
        self.conv_slot = 0;
        Ok(())
    }

    fn attn_caches(
        ctx: &MetalContext,
        kv_format: KvFormat,
        kv_heads: usize,
        head_dim: usize,
        ratio: usize,
        capacity: usize,
    ) -> Result<LayerState> {
        Ok(LayerState::Attn {
            k_cache: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
            v_cache: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
            idx_keys: Tensor::zeros(ctx, &[capacity, INDEXER_D], DType::BF16)?,
            blk_keys: Tensor::zeros(
                ctx,
                &[block_key_rows(capacity, ratio), INDEXER_D],
                DType::BF16,
            )?,
        })
    }

    /// Per-token cache bytes for `capacity` tokens across all attention
    /// layers, the draft head's included.
    fn cache_bytes(&self, capacity: usize) -> usize {
        let attn_layers =
            self.layers.iter().filter(|l| matches!(l, LayerState::Attn { .. })).count()
                + usize::from(self.mtp.is_some());
        let per_token =
            2 * self.kv_heads * self.kv_format.row_bytes(self.head_dim) + INDEXER_D * 2;
        let blocks = block_key_rows(capacity, self.ratio) * INDEXER_D * 2;
        attn_layers * (capacity * per_token + blocks)
    }

    /// Replaces an attention layer's caches with ones of `capacity` tokens,
    /// copying the first `pos` entries. GPU idle.
    fn grow_attn(
        &self,
        ctx: &MetalContext,
        lstate: &mut LayerState,
        capacity: usize,
    ) -> Result<()> {
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate else {
            return Ok(());
        };
        let LayerState::Attn { k_cache: k2, v_cache: v2, idx_keys: i2, blk_keys: b2 } =
            DecodeState::attn_caches(
                ctx,
                self.kv_format,
                self.kv_heads,
                self.head_dim,
                self.ratio,
                capacity,
            )?
        else {
            unreachable!()
        };
        let mut copies = Vec::new();
        kv_copies(k_cache, &k2, self.pos, &mut copies)?;
        kv_copies(v_cache, &v2, self.pos, &mut copies)?;
        row_copy(idx_keys, &i2, self.pos, &mut copies)?;
        row_copy(blk_keys, &b2, self.pos.div_ceil(self.ratio), &mut copies)?;
        ctx.blit_copy(&copies)?;
        drop(copies);
        *k_cache = k2;
        *v_cache = v2;
        *idx_keys = i2;
        *blk_keys = b2;
        Ok(())
    }
}

/// Copies the first `tokens` entries of one attention layer's caches.
fn attn_prefix_copies<'t>(
    dst: &'t LayerState,
    src: &'t LayerState,
    tokens: usize,
    ratio: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    if let (
        LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
        LayerState::Attn { k_cache: k0, v_cache: v0, idx_keys: i0, blk_keys: b0 },
    ) = (dst, src)
    {
        kv_copies(k0, k_cache, tokens, out)?;
        kv_copies(v0, v_cache, tokens, out)?;
        row_copy(i0, idx_keys, tokens, out)?;
        row_copy(b0, blk_keys, tokens.div_ceil(ratio), out)?;
    }
    Ok(())
}

/// Sparse-attention scratch shared by decode (one query) and prefill
/// sub-batches (up to `QSA_QUERY_BATCH` queries), viewed per use.
struct QsaScratch {
    /// F32 `[QB, max_blocks]`.
    scores: Tensor,
    /// U32 `[QB, k_max]`.
    sel: Tensor,
    /// U32 `[QB]`.
    n_sel: Tensor,
    /// F32 `[slots * NQ, D]`, indexed `[QB*NQ, splits, D]` per dispatch
    /// (`qsa::split_scratch_slots`).
    partials: Tensor,
    /// F32 `[slots * NQ, 2]`.
    stats: Tensor,
    /// How sub-batches past the dense limit attend (`LILY_QSA_ROUTE`).
    route: SparseAttnRoute,
}

impl QsaScratch {
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        max_seq: usize,
        qb: usize,
    ) -> Result<Self> {
        let idx = &cfg.indexer;
        let max_blocks = (max_seq / idx.compress_ratio).max(1);
        let k_max = idx.block_topk();
        let slots = qsa::split_scratch_slots(qb, k_max, idx.compress_ratio);
        let nq = cfg.num_attention_heads;
        Ok(Self {
            scores: Tensor::zeros(ctx, &[qb, max_blocks], DType::F32)?,
            sel: Tensor::zeros(ctx, &[qb, k_max], DType::U32)?,
            n_sel: Tensor::zeros(ctx, &[qb], DType::U32)?,
            partials: Tensor::zeros(ctx, &[slots * nq, cfg.head_dim], DType::F32)?,
            stats: Tensor::zeros(ctx, &[slots * nq, 2], DType::F32)?,
            route: if ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx) {
                SparseAttnRoute::from_env()
            } else {
                SparseAttnRoute::Split
            },
        })
    }

    fn split_scratch(&self) -> SparseSplitScratch<'_> {
        SparseSplitScratch { partials: &self.partials, stats: &self.stats }
    }
}

/// Single-token PLE intermediates.
pub(super) struct PleScratch {
    /// U32 `[rows, heads]`: hashed row ids (resident table) or the
    /// sequential ids of the staged rows (paged table).
    ids: Tensor,
    /// Gathered rows for the paged table, at full capacity.
    stage: Option<Rc<StagedRows>>,
    /// A second staging buffer of the same size (prefill scratch only): a
    /// chunked prefill stages the next chunk's rows here while the GPU reads
    /// the current chunk's from `stage`, alternating per chunk.
    stage_alt: Option<Rc<StagedRows>>,
    emb: Tensor,
    key: Tensor,
    key_n: Tensor,
    query_n: Tensor,
    value: Tensor,
    gated: Tensor,
    gated_n: Tensor,
}

impl PleScratch {
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        rows: usize,
        table: &NgramTable,
        double_staging: bool,
    ) -> Result<Self> {
        let ple = cfg.ple.as_ref().expect("PLE scratch without PLE config");
        let (h, wide) = (cfg.hidden_size, cfg.hc_width());
        let bf = DType::BF16;
        let heads = ple.ngram_heads();
        let (ids, stage, stage_alt) = match table {
            NgramTable::Resident(_) => {
                (Tensor::zeros(ctx, &[rows, heads], DType::U32)?, None, None)
            }
            NgramTable::Paged(paged) => {
                // Staged rows are gathered with their own sequential ids.
                let seq: Vec<u32> = (0..(rows * heads) as u32).collect();
                let ids = Tensor::from_bytes(
                    ctx,
                    bytemuck::cast_slice(&seq),
                    &[rows, heads],
                    DType::U32,
                )?;
                let stage = |ctx| -> Result<Rc<StagedRows>> {
                    Ok(Rc::new(StagedRows::new(ctx, paged, rows * heads)?))
                };
                let alt = if double_staging { Some(stage(ctx)?) } else { None };
                (ids, Some(stage(ctx)?), alt)
            }
        };
        Ok(Self {
            ids,
            stage,
            stage_alt,
            emb: Tensor::zeros(ctx, &[rows, ple.embed_dim], bf)?,
            key: Tensor::zeros(ctx, &[rows, wide], bf)?,
            key_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
            query_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
            value: Tensor::zeros(ctx, &[rows, h], bf)?,
            gated: Tensor::zeros(ctx, &[rows, wide], bf)?,
            gated_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
        })
    }

    fn rows(&self, m: usize) -> Result<Self> {
        self.rows_on(m, 0)
    }

    /// [`Self::rows`] reading its staged rows from staging buffer `buffer`
    /// (0 is `stage`, 1 is `stage_alt`, which must exist for a paged table).
    /// The view's `stage` is that buffer and it has no second one.
    pub(super) fn rows_on(&self, m: usize, buffer: usize) -> Result<Self> {
        let stage = match buffer {
            0 => self.stage.clone(),
            1 => {
                ensure!(
                    self.stage_alt.is_some() || self.stage.is_none(),
                    "no second n-gram staging buffer"
                );
                self.stage_alt.clone()
            }
            _ => anyhow::bail!("n-gram staging buffer {buffer} of 2"),
        };
        Ok(Self {
            ids: prefix_rows(&self.ids, m)?,
            stage,
            stage_alt: None,
            emb: prefix_rows(&self.emb, m)?,
            key: prefix_rows(&self.key, m)?,
            key_n: prefix_rows(&self.key_n, m)?,
            query_n: prefix_rows(&self.query_n, m)?,
            value: prefix_rows(&self.value, m)?,
            gated: prefix_rows(&self.gated, m)?,
            gated_n: prefix_rows(&self.gated_n, m)?,
        })
    }
}

/// Hyper-connection read intermediates for `rows` tokens. The fused decode
/// read (`hc_read_decode`) only touches `down`, `inj`, `inv_rms` and
/// `mixed`. The fused small-batch read also writes `act`, including for
/// up to eight rows of compatible Vulkan verification. The unfused batched
/// read writes every buffer.
pub(super) struct HcScratch {
    /// `[rows, G*H]` normed streams.
    pub(super) hn: Tensor,
    /// `[rows, lowrank]` read-gate logits and activation.
    down: Tensor,
    act: Tensor,
    /// `[rows, G*H]` per-element gate logits.
    pub(super) up: Tensor,
    /// `[rows, H]` the block input.
    pub(super) mixed: Tensor,
    /// `[rows, G]` write-gate logits.
    inj: Tensor,
    /// `[rows, G]` F32 stream RMS reciprocals handed from the fused down
    /// kernel to the fused up kernel.
    inv_rms: Tensor,
}

impl HcScratch {
    fn new(ctx: &MetalContext, cfg: &Qwen4ExpConfig, rows: usize) -> Result<Self> {
        let (h, wide, g) = (cfg.hidden_size, cfg.hc_width(), cfg.hc_count);
        let bf = DType::BF16;
        Ok(Self {
            hn: Tensor::zeros(ctx, &[rows, wide], bf)?,
            down: Tensor::zeros(ctx, &[rows, cfg.hc_lowrank], bf)?,
            act: Tensor::zeros(ctx, &[rows, cfg.hc_lowrank], bf)?,
            up: Tensor::zeros(ctx, &[rows, wide], bf)?,
            mixed: Tensor::zeros(ctx, &[rows, h], bf)?,
            inj: Tensor::zeros(ctx, &[rows, g], bf)?,
            inv_rms: Tensor::zeros(ctx, &[rows, g], DType::F32)?,
        })
    }

    fn rows(&self, m: usize) -> Result<Self> {
        Ok(Self {
            hn: prefix_rows(&self.hn, m)?,
            down: prefix_rows(&self.down, m)?,
            act: prefix_rows(&self.act, m)?,
            up: prefix_rows(&self.up, m)?,
            mixed: prefix_rows(&self.mixed, m)?,
            inj: prefix_rows(&self.inj, m)?,
            inv_rms: prefix_rows(&self.inv_rms, m)?,
        })
    }
}

/// Per-step intermediates, allocated once. Projection outputs that share one
/// fused matvec (`gdn_in`, `attn_qkv`, `mlp_gu`) are single buffers whose
/// named segments are views.
pub struct Scratch {
    x: Tensor,
    /// `[G*H]` the hyper-connection residual stream.
    hyper: Tensor,
    hc: HcScratch,
    branch_out: Tensor,
    gdn_in: Tensor,
    attn_qkv: Tensor,
    mlp_gu: Tensor,
    mlp_gate: Tensor,
    mlp_up: Tensor,
    mlp_act: Tensor,
    qkv: Tensor,
    qkv_conv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    gdn_gated: Tensor,
    qg: Tensor,
    q: Tensor,
    gate: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    attn_o: Tensor,
    attn_gated: Tensor,
    /// `[(NH+1)*INDEXER_D]` indexer projection and its prepared queries.
    idx_qk: Tensor,
    idx_q: Tensor,
    qsa: QsaScratch,
    ple: Option<PleScratch>,
    logits: Tensor,
    sdpa_partials: Tensor,
    sdpa_stats: Tensor,
    pub(super) sampler: SamplerScratch,
    /// Tokens written by the in-graph sampler (`U32[2]`): two ping-pong
    /// slots so the pipelined loop can host-read step N's token while the
    /// in-flight step N+1 writes the other slot.
    pub next_token: Tensor,
    /// bf16 `[H]`: the decode step's token row from a paged embedding
    /// (`super::embed`), staged by [`Qwen4ExpModel::prepare_step_inputs`].
    embed_row: Option<Tensor>,
    /// Prefill staging for the largest quantized projection.
    pub(super) dequant: Tensor,
    moe: MoeScratch,
    /// Session-lived batched prefill intermediates, grown on demand and capped
    /// at `PREFILL_CHUNK` rows.
    pub(super) prefill: Option<PrefillScratch>,
    /// Minimal microbatch-`B` scratch for 2-microbatch GPU<->ANE prefill
    /// pipelining, allocated lazily alongside `prefill` only when pipelining
    /// is enabled.
    #[cfg(target_os = "linux")]
    pub(super) prefill_pipe: Option<PrefillPipelineScratch>,
    /// Speculative-decoding intermediates (models with a draft head).
    pub(super) spec: Option<SpecScratch>,
    /// DFlash2 parallel block-diffusion drafter scratch.
    pub(super) dflash2: Option<super::dflash2::DFlash2Scratch>,
    /// Adaptive-Looped-Qwen4 decode-side scratch (`m = 1`).
    pub(super) loop_decode: Option<super::loop_sidecar::LoopDecodeScratch>,
    /// Handshake for passes committed ahead of their host inputs.
    pub(super) sync: StepSync,
    /// The vision tower's intermediates, allocated by the first image and
    /// grown to the largest patch count seen; `None` until then.
    pub(super) vision: Option<VisionScratch>,
    /// Routing log for measurement (`Qwen4ExpModel::enable_expert_log`):
    /// `U32 [layers, capacity, top_k]`, the experts each prefilled position
    /// was routed to, per MoE layer.
    pub(super) expert_log: Option<Tensor>,
    /// Cross-layer routing prediction log for measurement
    /// (`Qwen4ExpModel::enable_expert_prediction`).
    pub(super) expert_pred: Option<ExpertPredLog>,
    /// Final hidden-state log for measurement, `BF16 [capacity, hidden]`
    /// (`Qwen4ExpModel::enable_hidden_log`).
    pub(super) hidden_log: Option<Tensor>,
    /// Mid-trunk read and router log for measurement
    /// (`Qwen4ExpModel::enable_trunk_log`).
    pub(super) trunk_log: Option<TrunkLog>,
    /// Batched decode across sessions (`batch`): per-slot samplers and
    /// per-row attention scratch, allocated by the first batched step.
    pub(super) batch: Option<batch::BatchScratch>,
}

impl Scratch {
    /// The arrival probe event (`LILY_PROBE_ARRIVAL`), for benchmarks.
    pub fn arrival_probe(&self) -> Option<&SharedEvent> {
        self.sync.arrival.as_ref()
    }

    /// The resumed probe event (`LILY_PROBE_ARRIVAL`), for benchmarks.
    pub fn resumed_probe(&self) -> Option<&SharedEvent> {
        self.sync.resumed.as_ref()
    }
}

/// Lookaheads the prediction log holds per variant: 0 (the plumbing check,
/// which must reproduce the logged routing exactly), 1 and 2.
pub const EXPERT_PRED_LOOKAHEADS: usize = 3;

/// Predictor variants in the prediction log. A: layer `l + d`'s router on
/// layer `l`'s gate input (the single-stream papers' form). B: layer
/// `l + d`'s own MoE read-in (hyper-connection read, its norm included) on
/// the four streams right after layer `l`'s MoE inject, then its router.
pub const EXPERT_PRED_VARIANTS: usize = 2;

/// Predicted experts the prediction log keeps per row, in units of the
/// model's top-k: the predicting router selects `EXPERT_PRED_WIDTH *
/// top_k` (the real routing stays top-k), so wider predicted sets and score
/// thresholds can be measured from one run.
pub const EXPERT_PRED_WIDTH: usize = 2;

/// The cross-layer prediction log and the scratch its predictions run in,
/// kept apart from the real layer's so a prediction never touches what the
/// layer itself consumes.
pub(super) struct ExpertPredLog {
    /// `U32 [EXPERT_PRED_VARIANTS, EXPERT_PRED_LOOKAHEADS, layers, capacity,
    /// w]` with `w = EXPERT_PRED_WIDTH * top_k`: entry `(v, d, l, p)` holds
    /// the top-`w` that variant `v` with lookahead `d` predicts for layer
    /// `l` at position `p`, from layer `l - d`, in the router kernel's
    /// selection order (score descending, ties to the lowest id; the host
    /// takes its top-k by score, `route_predict::top_by_score`). Entries
    /// with `l < d` are never written. Lookahead 0 is the check: A reruns
    /// layer `l`'s router on its own gate input, B reruns layer `l`'s
    /// read-in and router on the streams its real read consumed (before its
    /// MoE inject); the top-k of either must be the logged routing.
    log: Tensor,
    /// `F32`, the shape of `log`: each pick's router score as the top-k
    /// kernel writes it (with the model's renormalisation, over the `w`
    /// picks, so it ranks like the real router's but is not its value).
    scores: Tensor,
    /// Prefill rows (`rows` the prefill chunk at enable time): bf16
    /// `[rows, E]` logits, U32 `[rows, w]` indices, F32 `[rows, w]` scores,
    /// and a hyper-connection read's intermediates.
    rows_logits: Tensor,
    rows_indices: Tensor,
    rows_scores: Tensor,
    rows_hc: HcScratch,
    /// Decode: F32 `[E]` logits, U32 `[w]` indices, F32 `[w]` picked
    /// scores, one read's intermediates.
    logits: Tensor,
    indices: Tensor,
    picked_scores: Tensor,
    hc: HcScratch,
}

/// The mid-trunk log ([`Qwen4ExpModel::enable_trunk_log`]) and the
/// scratch it runs in, kept apart from the layer's own.
pub(super) struct TrunkLog {
    /// Layers after which the read is logged, ascending.
    cuts: Vec<usize>,
    /// Positions the log holds.
    capacity: usize,
    /// `BF16 [cuts, capacity, hidden]`: entry `(c, p)` is layer `cuts[c] +
    /// 1`'s MoE read-in (its norm included) over the streams of position
    /// `p` right after layer `cuts[c]`'s MoE inject. `None` without cuts.
    reads: Option<Tensor>,
    /// `U32 [layers, capacity, w]` and `F32` of the same shape: each
    /// layer's own router over its gate input, its top `w` picks in the
    /// router kernel's order and their scores (as the top-k kernel writes
    /// them: renormalised over the `w` picks when the model renormalises
    /// its top-k). `None` for `w = 0`.
    router: Option<(Tensor, Tensor)>,
    /// Prefill rows: a read's intermediates, and the router's bf16 `[rows,
    /// E]` logits, U32 `[rows, w]` picks and F32 `[rows, w]` scores.
    rows_hc: HcScratch,
    rows_logits: Tensor,
    rows_indices: Tensor,
    rows_scores: Tensor,
}

/// What a verify pass records so a draft pass can roll the recurrent state
/// back to the accepted prefix, plus the draft head's small buffers.
pub(super) struct SpecScratch {
    // The GGUF decode path projects both gates into F32. Preserve that
    // precision during verification without widening the prompt scratch.
    verify_gates: Option<(Tensor, Tensor)>,
    /// Per GDN layer: F32 `[MAX_DRAFTS, H, 128, 128]`, the state after each
    /// verified row but the last (empty on Linux when prefix replay is active).
    pub(super) mid: Vec<Tensor>,
    /// Per GDN layer (Linux replay mode): F32 `[H, 128, 128]` pre-verify state
    /// snapshot (`60 MiB` total instead of `max_drafts * 60 MiB`).
    #[cfg(target_os = "linux")]
    pub(super) state_before: Vec<Tensor>,
    /// Per GDN layer (Linux replay mode): F32 `[MAX_DRAFTS + 1, 2, H]` saved
    /// `(decay, beta)` gates for bit-exact prefix replay on partial acceptance.
    #[cfg(target_os = "linux")]
    pub(super) gdn_gates: Vec<Tensor>,
    /// Per GDN layer: bf16 `[MAX_DRAFTS + 1, C]`, the verified rows' conv inputs.
    pub(super) conv_in: Vec<Tensor>,
    /// bf16 `[MAX_DRAFTS + 1, G*H]`: the PLE conv inputs.
    pub(super) ple_conv_in: Option<Tensor>,
    /// F32 `[MAX_DRAFTS + 1, vocab]`.
    pub(super) logits: Tensor,
    /// F32 `[vocab]`: the draft head's logits from its narrow LM head
    /// (`spec.rs`, `DRAFT_LOW_ROWS`); the ids it leaves out stay -inf.
    pub(super) draft_logits: Option<Tensor>,
    /// F32 `[MAX_DRAFTS]`: each proposal's probability under the head (the
    /// draft gate's input), and the argmax's partial sums behind it.
    pub(super) draft_probs: Tensor,
    pub(super) prob_sums: Tensor,
    /// U32 `[MAX_DRAFTS + 1]`: the trunk's draw per verified row.
    pub(super) verify_tokens: Tensor,
    /// U32 `[MAX_DRAFTS]`: the draft head's proposals.
    pub(super) draft_tokens: Tensor,
    /// The distributions the proposals were drawn from under a sampling
    /// request (one slot per draft), for the verify pass's speculative draws.
    pub(super) dists: DraftDists,
    /// U32 `[MAX_DRAFTS + 1]`: host-written tokens for the head's catch-up rows.
    pub(super) mtp_ids: Tensor,
    /// U32 control block the GPU fills with the accepted count and what
    /// follows from it (`kernels::spec`), read by the draft pass's dispatches.
    pub(super) ctrl: Tensor,
    /// U32 `[MAX_DRAFTS * 3]`: indirect dispatch commands for gated draft
    /// chain LM-head projections (written on GPU when earlier proposals fell
    /// below the confidence gate).
    pub(super) draft_indirect: Tensor,
    /// Host-written grid specs and GPU-written indirect command tables for
    /// skipping entire dead speculative draft chain steps (`i >= 2`, up to
    /// `DRAFT_GATE_SLOTS` dispatches per step).
    #[cfg(target_os = "linux")]
    pub(super) draft_gate_specs: Tensor,
    #[cfg(target_os = "linux")]
    pub(super) draft_gate_ind: Tensor,
    /// Batched GDN rollback pointer tables (Linux): `(mid_addr, state_addr)`
    /// pairs (`4 * gdn_layers` U32s) for mid-state copy mode, per-`conv_slot`
    /// `(state_in, state_out, win_in, conv_in, conv_w, gates)` 6-tuples
    /// (`12 * gdn_layers` U32s) for replay mode, and per-`conv_slot`
    /// `(win_in, conv_in, win_out)` triplets (`6 * gdn_layers` U32s),
    /// populated lazily per state.
    #[cfg(target_os = "linux")]
    pub(super) rollback_copy_ptrs: Tensor,
    #[cfg(target_os = "linux")]
    pub(super) rollback_replay_ptrs: [Tensor; 2],
    #[cfg(target_os = "linux")]
    pub(super) rollback_conv_ptrs: [Tensor; 2],
    #[cfg(target_os = "linux")]
    pub(super) rollback_ptrs_tag: std::sync::atomic::AtomicU64,
    /// bf16 `[1, G*H]`: the head residual row the chain continues from.
    pub(super) chain_in: Tensor,
}

impl SpecScratch {
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        max_drafts: usize,
    ) -> Result<Self> {
        let max_drafts = max_drafts.clamp(1, MAX_DRAFTS);
        let heads = cfg.linear_num_value_heads;
        let c = cfg.gdn_conv_channels();
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, super::config::LayerType::LinearAttention))
            .count();
        let rows = max_drafts + 1;
        #[cfg(target_os = "linux")]
        let use_replay = gdn_layers > 0
            && crate::kernels::gdn::gdn_replay_enabled(ctx)
            && cfg.linear_conv_kernel_dim == 4
            && heads > 0
            && cfg.linear_num_key_heads > 0
            && heads.is_multiple_of(cfg.linear_num_key_heads);
        #[cfg(not(target_os = "linux"))]
        let use_replay = false;
        Ok(Self {
            verify_gates: if cfg!(target_os = "linux") && cfg.gguf_down_cols.is_some() {
                Some((
                    Tensor::zeros(ctx, &[rows, cfg.num_experts], DType::F32)?,
                    Tensor::zeros(ctx, &[rows], DType::F32)?,
                ))
            } else {
                None
            },
            mid: if use_replay {
                Vec::new()
            } else {
                (0..gdn_layers)
                    .map(|_| {
                        Tensor::zeros(
                            ctx,
                            &[max_drafts, heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                            GDN_STATE_DTYPE,
                        )
                    })
                    .collect::<Result<_>>()?
            },
            #[cfg(target_os = "linux")]
            state_before: if use_replay {
                (0..gdn_layers)
                    .map(|_| {
                        Tensor::zeros(
                            ctx,
                            &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                            GDN_STATE_DTYPE,
                        )
                    })
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            #[cfg(target_os = "linux")]
            gdn_gates: if use_replay {
                (0..gdn_layers)
                    .map(|_| Tensor::zeros(ctx, &[rows, 2, heads], DType::F32))
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            conv_in: (0..gdn_layers)
                .map(|_| Tensor::zeros(ctx, &[rows, c], DType::BF16))
                .collect::<Result<_>>()?,
            ple_conv_in: cfg
                .ple
                .as_ref()
                .map(|_| Tensor::zeros(ctx, &[rows, cfg.hc_width()], DType::BF16))
                .transpose()?,
            logits: Tensor::zeros(ctx, &[rows, cfg.vocab_size], DType::F32)?,
            draft_logits: super::spec::has_narrow_head(cfg)
                .then(|| {
                    Tensor::from_f32(
                        ctx,
                        &vec![f32::NEG_INFINITY; cfg.vocab_size],
                        &[cfg.vocab_size],
                    )
                })
                .transpose()?,
            draft_probs: Tensor::zeros(ctx, &[max_drafts], DType::F32)?,
            prob_sums: Tensor::zeros(
                ctx,
                &[crate::kernels::elementwise::ARGMAX_GROUPS],
                DType::F32,
            )?,
            verify_tokens: Tensor::zeros(ctx, &[rows], DType::U32)?,
            draft_tokens: Tensor::zeros(ctx, &[max_drafts], DType::U32)?,
            dists: DraftDists::new(ctx, max_drafts)?,
            mtp_ids: Tensor::zeros(ctx, &[rows], DType::U32)?,
            ctrl: Tensor::zeros(ctx, &[ctrl_words(max_drafts)], DType::U32)?,
            draft_indirect: Tensor::zeros(ctx, &[max_drafts * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            draft_gate_specs: Tensor::zeros(ctx, &[max_drafts * 96 * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            draft_gate_ind: Tensor::zeros(ctx, &[max_drafts * 96 * 3], DType::U32)?,
            #[cfg(target_os = "linux")]
            rollback_copy_ptrs: Tensor::zeros(
                ctx,
                &[(gdn_layers * 4).max(4)],
                DType::U32,
            )?,
            #[cfg(target_os = "linux")]
            rollback_replay_ptrs: [
                Tensor::zeros(ctx, &[(gdn_layers * 12).max(12)], DType::U32)?,
                Tensor::zeros(ctx, &[(gdn_layers * 12).max(12)], DType::U32)?,
            ],
            #[cfg(target_os = "linux")]
            rollback_conv_ptrs: [
                Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?,
                Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?,
            ],
            #[cfg(target_os = "linux")]
            rollback_ptrs_tag: std::sync::atomic::AtomicU64::new(0),
            chain_in: Tensor::zeros(ctx, &[1, cfg.hc_width()], DType::BF16)?,
        })
    }
}

/// Where a batched attention pass runs: the position of its first row and,
/// when the GPU supplies that position, the indexer block the pass completes
/// (block index and 0/1 count), written earlier in the same pass. A
/// GPU-supplied position is limited to single-row passes whose position range
/// spans less than one indexer block, so at most one block completes.
#[derive(Clone, Copy)]
pub(super) struct AttnPos<'t> {
    pub(super) pos: Pos<'t>,
    block: Option<(&'t Tensor, &'t Tensor)>,
}

impl<'t> AttnPos<'t> {
    pub(super) fn host(pos: usize) -> Self {
        Self { pos: Pos::host(pos), block: None }
    }

    /// `pos` (a U32 word in `min..=max`), `block` and `count`: the words a
    /// `kernels::spec::spec_accept` dispatch wrote for this row.
    pub(super) fn gpu(
        pos: &'t Tensor,
        min: usize,
        max: usize,
        block: &'t Tensor,
        count: &'t Tensor,
    ) -> Self {
        Self { pos: Pos::gpu(pos, min, max), block: Some((block, count)) }
    }
}

/// Batched prefill intermediates at a capacity that only grows; each chunk
/// uses exact row-prefix views.
pub(super) struct PrefillScratch {
    verify: bool,
    pub(super) m: usize,
    pub(super) ids: Tensor,
    x: Tensor,
    pub(super) hyper: Tensor,
    pub(super) hc: HcScratch,
    branch_out: Tensor,
    mlp_gate: Tensor,
    mlp_up: Tensor,
    mlp_act: Tensor,
    qkv: Tensor,
    qkv_conv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    gdn_out: Tensor,
    gdn_gated: Tensor,
    gdn_stage: GdnStageScratch,
    qg: Tensor,
    q: Tensor,
    gate: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    attn_o: Tensor,
    attn_gated: Tensor,
    idx_qk: Tensor,
    idx_q: Tensor,
    stack: Tensor,
    moe: PrefillMoeScratch,
    qsa: QsaScratch,
    pub(super) ple: Option<PleScratch>,
    /// Draft head: its residual stream and the trunk hiddens feeding it,
    /// bf16 `[m, G*H]` each (models with a draft head only).
    pub(super) mtp_hyper: Option<Tensor>,
    mtp_hidden_in: Option<Tensor>,
    /// U32 `[m + ratio, 3]`: the 3-axis rotary positions a chunk of a prompt
    /// with an image reads (its rows, the head's row before it and the first
    /// token of every block it completes, up to `ratio` rows earlier).
    positions: Tensor,
    /// q8 caches only: K and V of the dense window as bf16
    /// (`[KVH, dense_limit, D]` each), which the dense tensor-op prefill
    /// kernel reads; rows past the indexer's dense limit never go dense.
    kv_staging: Option<[Tensor; 2]>,
    /// F32: the split few-row attention's tiles (`sdpa_rows_split`), for
    /// chunks of at most `SDPA_ROWS_SPLIT_MAX_ROWS` rows over the dense
    /// window. Vulkan only.
    #[cfg(target_os = "linux")]
    attn_rows_split: Tensor,
    /// The paged token embedding (`super::embed`): [`Self::chunk`] stages a
    /// chunk's rows into `x` from it.
    embed: Option<std::sync::Arc<super::embed::PagedEmbed>>,
    /// Adaptive-Looped-Qwen4 prefill/verify scratch (`m <= prefill_chunk`).
    pub(super) loop_prefill: Option<super::loop_sidecar::LoopPrefillScratch>,
}

struct GdnStageScratch {
    qk_norm: Tensor,
    decay: Tensor,
    beta: Tensor,
    /// The chunked scan's per-chunk WY staging (`gdn_chunk_staging_shapes`),
    /// allocated only on GPUs with matrix units.
    chunk: Option<[Tensor; 4]>,
}

impl GdnStageScratch {
    fn new(ctx: &MetalContext, m: usize, hk: usize, heads: usize) -> Result<Self> {
        let chunk = if ctx.matrix_units() {
            let [w, u, p, g] = gdn_chunk_staging_shapes(m, heads);
            Some([
                Tensor::zeros(ctx, &w.0, w.1)?,
                Tensor::zeros(ctx, &u.0, u.1)?,
                Tensor::zeros(ctx, &p.0, p.1)?,
                Tensor::zeros(ctx, &g.0, g.1)?,
            ])
        } else {
            None
        };
        Ok(Self {
            qk_norm: Tensor::zeros(ctx, &[m, 2 * hk * GDN_HEAD_DIM], DType::BF16)?,
            decay: Tensor::zeros(ctx, &[m, heads], DType::F32)?,
            beta: Tensor::zeros(ctx, &[m, heads], DType::F32)?,
            chunk,
        })
    }

    fn prefix(&self, m: usize) -> Result<Self> {
        let chunk = match &self.chunk {
            Some([w, u, p, g]) => Some([
                prefix_rows(w, m)?,
                prefix_rows(u, m)?,
                prefix_rows(p, m)?,
                prefix_rows(g, m)?,
            ]),
            None => None,
        };
        Ok(Self {
            qk_norm: prefix_rows(&self.qk_norm, m)?,
            decay: prefix_rows(&self.decay, m)?,
            beta: prefix_rows(&self.beta, m)?,
            chunk,
        })
    }

    fn staging(&self) -> GdnRegscanStaging<'_> {
        GdnRegscanStaging {
            qk_norm: &self.qk_norm,
            decay: &self.decay,
            beta: &self.beta,
            chunk: self.chunk.as_ref().map(|[w, u, p, g]| GdnChunkStaging {
                w,
                u,
                p,
                g,
            }),
        }
    }
}

impl PrefillScratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        max_seq: usize,
        table: Option<&NgramTable>,
        with_mtp: bool,
        kv_format: KvFormat,
        embed: Option<std::sync::Arc<super::embed::PagedEmbed>>,
        loop_sidecar: Option<&super::loop_sidecar::LoopSidecarWeights>,
    ) -> Result<Self> {
        ensure!(capacity > 0, "prefill scratch capacity must be nonzero");
        let m = capacity;
        let h = cfg.hidden_size;
        let inter = cfg.shared_expert_intermediate_size;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let hk = cfg.linear_num_key_heads;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = cfg.indexer.n_heads;
        let bf = DType::BF16;
        Ok(Self {
            verify: false,
            m,
            ids: Tensor::zeros(ctx, &[m], DType::U32)?,
            x: Tensor::zeros(ctx, &[m, h], bf)?,
            hyper: Tensor::zeros(ctx, &[m, cfg.hc_width()], bf)?,
            hc: HcScratch::new(ctx, cfg, m)?,
            branch_out: Tensor::zeros(ctx, &[m, h], bf)?,
            mlp_gate: Tensor::zeros(ctx, &[m, inter], bf)?,
            mlp_up: Tensor::zeros(ctx, &[m, inter], bf)?,
            mlp_act: Tensor::zeros(ctx, &[m, inter], bf)?,
            qkv: Tensor::zeros(ctx, &[m, conv_c], bf)?,
            qkv_conv: Tensor::zeros(ctx, &[m, conv_c], bf)?,
            z: Tensor::zeros(ctx, &[m, dim_v], bf)?,
            a: Tensor::zeros(ctx, &[m, heads], bf)?,
            b: Tensor::zeros(ctx, &[m, heads], bf)?,
            gdn_out: Tensor::zeros(ctx, &[m, heads, GDN_HEAD_DIM], bf)?,
            gdn_gated: Tensor::zeros(ctx, &[m, dim_v], bf)?,
            gdn_stage: GdnStageScratch::new(ctx, m, hk, heads)?,
            qg: Tensor::zeros(ctx, &[m, nq * 2 * hd], bf)?,
            q: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            gate: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            k_new: Tensor::zeros(ctx, &[m, nkv, hd], bf)?,
            v_new: Tensor::zeros(ctx, &[m, nkv, hd], bf)?,
            attn_o: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            attn_gated: Tensor::zeros(ctx, &[m, nq * hd], bf)?,
            idx_qk: Tensor::zeros(ctx, &[m, (nh + 1) * INDEXER_D], bf)?,
            idx_q: Tensor::zeros(ctx, &[m, nh, INDEXER_D], bf)?,
            stack: {
                // Rows cap at the largest chunk eligible for fused projection.
                let rows = m.min(skinny::DENSE_SMALLM_THRESHOLD);
                let width = (conv_c + dim_v + 2 * heads)
                    .max((nq * 2 + 2 * nkv) * hd)
                    .max(2 * inter);
                Tensor::zeros(ctx, &[rows, width], bf)?
            },
            moe: PrefillMoeScratch::new(ctx, &moe_dims(cfg), m)?,
            qsa: QsaScratch::new(ctx, cfg, max_seq, QSA_QUERY_BATCH.min(m))?,
            ple: table.map(|t| PleScratch::new(ctx, cfg, m, t, true)).transpose()?,
            mtp_hyper: with_mtp
                .then(|| Tensor::zeros(ctx, &[m, cfg.hc_width()], bf))
                .transpose()?,
            mtp_hidden_in: with_mtp
                .then(|| Tensor::zeros(ctx, &[m, cfg.hc_width()], bf))
                .transpose()?,
            positions: Tensor::zeros(
                ctx,
                &[m + cfg.indexer.compress_ratio, 3],
                DType::U32,
            )?,
            #[cfg(target_os = "linux")]
            attn_rows_split: Tensor::zeros(
                ctx,
                &[if matches!(kv_format, KvFormat::Q8 | KvFormat::Nvfp4) {
                    // Quantized verification uses decode's 64-key splits, which
                    // also cover the prefill kernel's 128-key tiles.
                    sdpa_rows_split_q8_scratch_numel(
                        m.min(SDPA_ROWS_SPLIT_MAX_ROWS),
                        nq,
                        hd,
                        cfg.indexer.dense_limit() + SDPA_ROWS_SPLIT_MAX_ROWS,
                    )
                } else if ctx.matrix_units() {
                    sdpa_rows_split_scratch_numel(
                        m.min(SDPA_ROWS_SPLIT_MAX_ROWS),
                        nq,
                        hd,
                        cfg.indexer.dense_limit() + SDPA_ROWS_SPLIT_MAX_ROWS,
                    )
                } else {
                    1
                }],
                DType::F32,
            )?,
            kv_staging: match kv_format {
                KvFormat::Bf16 => None,
                KvFormat::Q8 | KvFormat::Nvfp4 => {
                    let cap = if cfg!(target_os = "linux")
                        && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                    {
                        max_seq.min(16384).max(cfg.indexer.dense_limit())
                    } else {
                        cfg.indexer.dense_limit()
                    };
                    let shape = [nkv, cap, hd];
                    Some([
                        Tensor::zeros(ctx, &shape, bf)?,
                        Tensor::zeros(ctx, &shape, bf)?,
                    ])
                }
            },
            embed,
            loop_prefill: loop_sidecar
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| {
                    super::loop_sidecar::LoopPrefillScratch::new(
                        ctx, cfg, sc, kv_format, m,
                    )
                })
                .transpose()?,
        })
    }

    /// Views of the capacity scratch for one chunk of `tokens`, uploading the
    /// token ids (the GPU is idle here: chunks are commit_wait-synchronized).
    pub(super) fn chunk(&self, tokens: &[u32]) -> Result<Self> {
        let chunk = self.rows(tokens.len())?;
        chunk.ids.write_bytes(bytemuck::cast_slice(tokens))?;
        // A paged embedding: the trunk's rows for these tokens, from the
        // file (the trunk's embedding level then reads `x` as staged).
        if let Some(e) = &self.embed {
            e.fill(tokens, &chunk.x)?;
        }
        Ok(chunk)
    }

    pub(super) fn for_verify(mut self, s: &Scratch) -> Result<Self> {
        self.verify = true;
        if let Some((router, gate)) =
            s.spec.as_ref().and_then(|sp| sp.verify_gates.as_ref())
        {
            self.moe.router_logits = prefix_rows(router, self.m)?;
            self.moe.shared_gate = prefix_rows(gate, self.m)?;
        }
        Ok(self)
    }

    /// Row-prefix views for `m` rows without touching the ids.
    pub(super) fn rows(&self, m: usize) -> Result<Self> {
        ensure!(m <= self.m, "chunk of {m} tokens exceeds scratch capacity {}", self.m);
        let ids = prefix_rows(&self.ids, m)?;
        Ok(Self {
            verify: false,
            m,
            ids,
            x: prefix_rows(&self.x, m)?,
            hyper: prefix_rows(&self.hyper, m)?,
            hc: self.hc.rows(m)?,
            branch_out: prefix_rows(&self.branch_out, m)?,
            mlp_gate: prefix_rows(&self.mlp_gate, m)?,
            mlp_up: prefix_rows(&self.mlp_up, m)?,
            mlp_act: prefix_rows(&self.mlp_act, m)?,
            qkv: prefix_rows(&self.qkv, m)?,
            qkv_conv: prefix_rows(&self.qkv_conv, m)?,
            z: prefix_rows(&self.z, m)?,
            a: prefix_rows(&self.a, m)?,
            b: prefix_rows(&self.b, m)?,
            gdn_out: prefix_rows(&self.gdn_out, m)?,
            gdn_gated: prefix_rows(&self.gdn_gated, m)?,
            gdn_stage: self.gdn_stage.prefix(m)?,
            qg: prefix_rows(&self.qg, m)?,
            q: prefix_rows(&self.q, m)?,
            gate: prefix_rows(&self.gate, m)?,
            k_new: prefix_rows(&self.k_new, m)?,
            v_new: prefix_rows(&self.v_new, m)?,
            attn_o: prefix_rows(&self.attn_o, m)?,
            attn_gated: prefix_rows(&self.attn_gated, m)?,
            idx_qk: prefix_rows(&self.idx_qk, m)?,
            idx_q: prefix_rows(&self.idx_q, m)?,
            // Kept at full extent: `project_stack_or_slices` views the exact
            // [m, n_total] prefix per level and never fuses past the threshold.
            stack: self.stack.view(0, self.stack.shape())?,
            moe: self.moe.chunk(m)?,
            // Sub-batch views are taken per use inside the attention branch.
            qsa: QsaScratch {
                scores: self.qsa.scores.view(0, self.qsa.scores.shape())?,
                sel: self.qsa.sel.view(0, self.qsa.sel.shape())?,
                n_sel: self.qsa.n_sel.view(0, self.qsa.n_sel.shape())?,
                partials: self.qsa.partials.view(0, self.qsa.partials.shape())?,
                stats: self.qsa.stats.view(0, self.qsa.stats.shape())?,
                route: self.qsa.route,
            },
            ple: self.ple.as_ref().map(|p| p.rows(m)).transpose()?,
            mtp_hyper: self
                .mtp_hyper
                .as_ref()
                .map(|t| prefix_rows(t, m))
                .transpose()?,
            mtp_hidden_in: self
                .mtp_hidden_in
                .as_ref()
                .map(|t| prefix_rows(t, m))
                .transpose()?,
            // Full extent: the chunk's slice is viewed at upload.
            positions: self.positions.view(0, self.positions.shape())?,
            #[cfg(target_os = "linux")]
            attn_rows_split: self
                .attn_rows_split
                .view(0, self.attn_rows_split.shape())?,
            kv_staging: self
                .kv_staging
                .as_ref()
                .map(|[k, v]| {
                    Ok::<_, anyhow::Error>([
                        k.view(0, k.shape())?,
                        v.view(0, v.shape())?,
                    ])
                })
                .transpose()?,
            embed: self.embed.clone(),
            loop_prefill: self
                .loop_prefill
                .as_ref()
                .map(|lp| lp.rows(m))
                .transpose()?,
        })
    }
}

/// Estimates the extra GPU memory footprint of [`PrefillPipelineScratch`]
/// (excluding optional [`super::loop_sidecar::LoopPipeScratch`]) for
/// `prefill_chunk` tokens so GGUF memory budgeting accounts for it before
/// sizing the expert cache slab.
pub(super) fn configured_prefill_chunk() -> usize {
    std::env::var("LILY_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|c| c.is_power_of_two() && (256..=PREFILL_CHUNK * 2).contains(c))
        .unwrap_or(PREFILL_CHUNK)
}

#[cfg(target_os = "linux")]
pub(super) fn prefill_pipeline_scratch_budget_bytes(
    cfg: &Qwen4ExpConfig,
    prefill_chunk: usize,
    embed_paged: bool,
) -> u64 {
    let m = prefill_chunk as u64;
    let h = cfg.hidden_size as u64;
    let g = cfg.hc_count as u64;
    let w = cfg.hc_width() as u64;
    let dim_v = (cfg.linear_num_value_heads * cfg.linear_value_head_dim) as u64;
    let attn_hq = (cfg.num_attention_heads * cfg.head_dim) as u64;
    let gated_w = dim_v.max(attn_hq);
    let conv_c = cfg.gdn_conv_channels() as u64;
    let kd_minus_1 = cfg.linear_conv_kernel_dim.saturating_sub(1) as u64;
    let bf16_b = DType::BF16.size() as u64;
    let u32_b = DType::U32.size() as u64;

    let ids = m.saturating_mul(u32_b);
    let x = if embed_paged { m.saturating_mul(h).saturating_mul(bf16_b) } else { 0 };
    let per_tok_bf16 =
        w.saturating_add(h).saturating_add(g).saturating_add(h).saturating_add(gated_w);
    let rows_bf16 = m.saturating_mul(per_tok_bf16).saturating_mul(bf16_b);
    let mid_conv = conv_c.saturating_mul(kd_minus_1).saturating_mul(bf16_b);
    let ple_extra = cfg.ple.as_ref().map_or(0u64, |p| {
        let conv = w.saturating_mul(p.conv_state_len() as u64).saturating_mul(bf16_b);
        let ple_ids = m.saturating_mul(p.ngram_heads() as u64).saturating_mul(u32_b);
        conv.saturating_add(ple_ids)
    });
    ids.saturating_add(x)
        .saturating_add(rows_bf16)
        .saturating_add(mid_conv)
        .saturating_add(ple_extra)
}

/// Minimal microbatch-`B` scratch for 2-microbatch GPU<->ANE prefill
/// pipelining.
///
/// Only tensors simultaneously live across microbatches `A` and `B` are
/// duplicated (`hyper`, `hc_mixed`, `hc_inj`, `branch_out`, `mixer_gated`,
/// `ids`, optional paged `x`, a 48 KiB `mid_conv_window`, optional resident
/// `ple_ids` / `mid_ple_conv_window`, and minimal looped per-token state); all
/// large mixer/MoE/PLE intermediates (`qkv`, `gdn_stage`, `qg`, `moe.ea`,
/// `moe.gguf`, `qsa`, `kv_staging`, `hc.hn/up`, `ple.emb/key/value/gated`) are
/// shared with microbatch `A`'s [`PrefillScratch`], and paged PLE tables reuse
/// `PleScratch::stage_alt`.
#[cfg(target_os = "linux")]
pub(super) struct PrefillPipelineScratch {
    pub(super) m: usize,
    pub(super) ids: Tensor,
    pub(super) x: Option<Tensor>,
    pub(super) hyper: Tensor,
    pub(super) hc_mixed: Tensor,
    pub(super) hc_inj: Tensor,
    pub(super) branch_out: Tensor,
    pub(super) mixer_gated: Tensor,
    /// Intermediate GDN conv window bridging microbatch `A` -> microbatch `B`
    /// so `conv_windows[conv_slot]` stays read-only across `commit_p1` passes
    /// and `conv_windows[1 - conv_slot]` holds the exact post-`(A+B)` window.
    pub(super) mid_conv_window: Tensor,
    /// Separate hashed n-gram ids for microbatch `B` when PLE uses a resident
    /// table (`None` for paged tables, which reuse `PleScratch::stage_alt`).
    pub(super) ple_ids: Option<Tensor>,
    /// Intermediate PLE conv window bridging microbatch `A` -> microbatch `B`
    /// so `pst.conv_windows[conv_slot]` stays read-only and
    /// `pst.conv_windows[1 - conv_slot]` holds the exact post-`(A+B)` window.
    pub(super) mid_ple_conv_window: Option<Tensor>,
    pub(super) loop_pipe: Option<super::loop_sidecar::LoopPipeScratch>,
}

#[cfg(target_os = "linux")]
impl PrefillPipelineScratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        kv_format: KvFormat,
        embed_paged: bool,
        ple_table: Option<&NgramTable>,
        loop_sidecar: Option<&super::loop_sidecar::LoopSidecarWeights>,
    ) -> Result<Self> {
        ensure!(capacity > 0, "prefill pipeline scratch capacity must be nonzero");
        let m = capacity;
        let h = cfg.hidden_size;
        let g = cfg.hc_count;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
        let gated_w = dim_v.max(attn_hq);
        let conv_c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let bf = DType::BF16;
        let ple_ids = match (&cfg.ple, ple_table) {
            (Some(ple), Some(NgramTable::Resident(_))) => {
                Some(Tensor::zeros(ctx, &[m, ple.ngram_heads()], DType::U32)?)
            }
            _ => None,
        };
        let mid_ple_conv_window = cfg
            .ple
            .as_ref()
            .map(|ple| Tensor::zeros(ctx, &[cfg.hc_width(), ple.conv_state_len()], bf))
            .transpose()?;
        Ok(Self {
            m,
            ids: Tensor::zeros(ctx, &[m], DType::U32)?,
            x: embed_paged.then(|| Tensor::zeros(ctx, &[m, h], bf)).transpose()?,
            hyper: Tensor::zeros(ctx, &[m, cfg.hc_width()], bf)?,
            hc_mixed: Tensor::zeros(ctx, &[m, h], bf)?,
            hc_inj: Tensor::zeros(ctx, &[m, g], bf)?,
            branch_out: Tensor::zeros(ctx, &[m, h], bf)?,
            mixer_gated: Tensor::zeros(ctx, &[m, gated_w], bf)?,
            mid_conv_window: Tensor::zeros(ctx, &[conv_c, kd - 1], bf)?,
            ple_ids,
            mid_ple_conv_window,
            loop_pipe: loop_sidecar
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| {
                    super::loop_sidecar::LoopPipeScratch::new(
                        ctx, cfg, sc, kv_format, m,
                    )
                })
                .transpose()?,
        })
    }

    /// Builds a `PrefillScratch` view for microbatch `B` (`tokens_b`) that
    /// uses this struct's microbatch-`B` buffers while sharing all non-overlapping
    /// mixer/MoE/QSA/PLE work scratch with `capacity`, and uploads `tokens_b`
    /// into `ids` (and paged embeddings into `x` if paged).
    fn microbatch_b_view(
        &self,
        cfg: &Qwen4ExpConfig,
        capacity: &PrefillScratch,
        tokens_b: &[u32],
    ) -> Result<PrefillScratch> {
        let m = tokens_b.len();
        ensure!(
            m <= self.m,
            "microbatch B rows {m} exceed pipeline scratch {}",
            self.m
        );
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
        let mut ps_b = capacity.rows(m)?;
        ps_b.ids = prefix_rows(&self.ids, m)?;
        ps_b.ids.write_bytes(bytemuck::cast_slice(tokens_b))?;
        if let Some(x_b) = &self.x {
            ps_b.x = prefix_rows(x_b, m)?;
            if let Some(e) = &capacity.embed {
                e.fill(tokens_b, &ps_b.x)?;
            }
        }
        ps_b.hyper = prefix_rows(&self.hyper, m)?;
        ps_b.hc.mixed = prefix_rows(&self.hc_mixed, m)?;
        ps_b.hc.inj = prefix_rows(&self.hc_inj, m)?;
        ps_b.branch_out = prefix_rows(&self.branch_out, m)?;
        ps_b.gdn_gated = self.mixer_gated.view(0, &[m, dim_v])?;
        ps_b.attn_gated = self.mixer_gated.view(0, &[m, attn_hq])?;
        if let Some(cap_ple) = &capacity.ple {
            ps_b.ple = Some(if cap_ple.stage_alt.is_some() {
                cap_ple.rows_on(m, 1)?
            } else {
                let mut ple_b = cap_ple.rows_on(m, 0)?;
                let ids_b = self.ple_ids.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("resident PLE pipeline ids missing")
                })?;
                ple_b.ids = prefix_rows(ids_b, m)?;
                ple_b
            });
        }
        ps_b.loop_prefill = None;
        Ok(ps_b)
    }
}

/// What a verify pass records per layer for rollback: either the GDN states
/// after each row but the last (`mid`) or the pre-verify state + scalar gates
/// (`state_before`, Linux replay mode), plus the rows' conv inputs (GDN and
/// PLE) so the conv windows can be rewound.
pub(super) struct Capture {
    pub(super) mid: Option<Tensor>,
    #[cfg(target_os = "linux")]
    pub(super) state_before: Option<(Tensor, Tensor)>,
    pub(super) conv_in: Tensor,
    pub(super) ple_conv_in: Option<Tensor>,
}

pub(crate) use crate::engine::memory::{
    auto_gguf_memory_limit, cap_limit_to_working_set,
};

impl Qwen4ExpModel {
    pub fn load(ctx: &MetalContext, dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_with(
            ctx,
            dir,
            NgramStorage::default(),
            true,
            VisionMode::Auto,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    /// Loads with the n-gram table `storage` of choice, the draft head when
    /// `with_mtp` and the checkpoint has one, and the vision tower when
    /// `vision` allows it and the checkpoint has one.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with(
        ctx: &MetalContext,
        dir: impl AsRef<Path>,
        storage: NgramStorage,
        with_mtp: bool,
        vision: VisionMode,
        expert_slots: Option<usize>,
        expert_usage: Option<std::path::PathBuf>,
        machine_memory: Option<u64>,
        memory_limit: Option<u64>,
        expert_usage_out: Option<std::path::PathBuf>,
        session_context: Option<weights::SessionContext>,
        ngram_checkpoint: Option<&Path>,
        mmproj: Option<&Path>,
        dflash2: Option<&Path>,
        loop_sidecar: Option<&super::loop_sidecar::LoopSidecarOptions>,
    ) -> Result<Self> {
        let gguf_file = super::gguf::is_qwen_gguf(dir.as_ref());
        // A GGUF's n-gram table and optional vision tower (`mmproj`) are
        // resolved before anything is mapped.
        let (mut config, checkpoint_id, ngram_dir, mmproj_path) = if gguf_file {
            let g = crate::gguf::Gguf::open(dir.as_ref())?;
            let mut config = super::gguf::config_from_gguf(&g)?;
            let ngram_dir = match config.ple {
                Some(_) => Some(super::gguf::resolve_ngram_source(
                    dir.as_ref(),
                    &g,
                    ngram_checkpoint,
                )?),
                None => None,
            };
            let mmproj_path = if vision == VisionMode::Off {
                ensure!(
                    mmproj.is_none(),
                    "--mmproj cannot be combined with --vision off"
                );
                None
            } else {
                super::gguf::resolve_mmproj(dir.as_ref(), config.hidden_size, mmproj)?
            };
            let mmproj_gguf = if let Some(ref mp) = mmproj_path {
                let mm = crate::gguf::Gguf::open(mp)
                    .with_context(|| format!("opening mmproj {}", mp.display()))?;
                config.vision = Some(super::gguf::vision_config_from_mmproj(
                    &mm,
                    &g,
                    config.hidden_size,
                )?);
                config.validate_vision()?;
                Some(mm)
            } else {
                None
            };
            let id = super::gguf::gguf_identity(
                &g,
                ngram_dir.as_deref(),
                mmproj_gguf.as_ref(),
            )?;
            (config, format!("gguf-{id}"), ngram_dir, mmproj_path)
        } else {
            let config = Qwen4ExpConfig::from_model_dir(&dir)?;
            (config, super::config::checkpoint_identity(dir.as_ref())?, None, None)
        };
        ensure!(
            config.linear_key_head_dim == GDN_HEAD_DIM
                && config.linear_value_head_dim == GDN_HEAD_DIM,
            "GDN head dim {} unsupported (kernel is compiled for {GDN_HEAD_DIM})",
            config.linear_key_head_dim,
        );
        ensure!(
            config.indexer.head_dim == INDEXER_D,
            "indexer head dim {} unsupported (kernels are compiled for {INDEXER_D})",
            config.indexer.head_dim
        );
        let dflash2_dir = if with_mtp {
            dflash2.map(Path::to_path_buf).or_else(super::dflash2::dflash2_dir_from_env)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            anyhow::bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }
        let effective_limit = if gguf_file {
            let working_set = ctx.recommended_working_set() as u64;
            memory_limit
                .map(|requested| {
                    #[cfg(target_os = "linux")]
                    {
                        cap_limit_to_working_set(requested, working_set)
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        requested
                    }
                })
                .or_else(|| {
                    let mut file_bytes = std::fs::metadata(dir.as_ref()).ok()?.len();
                    if let Some(mp) = mmproj_path.as_deref()
                        && let Ok(meta) = std::fs::metadata(mp)
                    {
                        file_bytes = file_bytes.saturating_add(meta.len());
                    }
                    let ram =
                        machine_memory.or_else(crate::engine::memory::physical_memory);
                    let avail = machine_memory
                        .is_none()
                        .then(crate::engine::memory::available_memory)
                        .flatten();
                    let aurora_cap = machine_memory
                        .is_none()
                        .then(|| crate::engine::memory::aurora_gpu_budget(ctx))
                        .flatten();
                    auto_gguf_memory_limit(
                        file_bytes,
                        ram,
                        avail,
                        working_set,
                        aurora_cap,
                        machine_memory.is_some(),
                    )
                })
        } else {
            memory_limit
        };
        let dflash2_pack = super::dflash2::resolve_dflash2_pack(
            effective_limit.is_some() && !ctx.matrix_units(),
        );
        let dflash2_budget = match &dflash2_dir {
            Some(df_dir) => {
                let df_cfg = super::dflash2::DFlash2Config::from_dir(df_dir, &config)?;
                let fixed = df_cfg.approx_fixed_bytes(dflash2_pack)?;
                let ring = df_cfg.ring_bytes()?;
                Some((fixed, ring))
            }
            None => None,
        };
        let loop_opts = match loop_sidecar {
            Some(o) => Some(o.clone()),
            None => super::loop_sidecar::LoopSidecarOptions::from_env()?,
        };
        let loop_core = match &loop_opts {
            Some(opts) => opts.peek_core_range(config.num_hidden_layers)?,
            None => None,
        };
        let hybrid_mtp = with_mtp
            && dflash2_dir.is_some()
            && config.mtp.is_some()
            && super::dflash2::dflash2_hybrid_env()
            && effective_limit.is_none();
        let load_mtp = with_mtp && (dflash2_dir.is_none() || hybrid_mtp);
        let mut weights = if gguf_file {
            super::gguf::load(
                ctx,
                dir.as_ref(),
                &config,
                load_mtp,
                ngram_dir.as_deref(),
                expert_slots,
                expert_usage,
                expert_usage_out,
                mmproj_path.as_deref(),
                effective_limit,
                session_context,
                dflash2_budget,
                loop_core,
            )?
        } else {
            weights::load(
                ctx,
                &dir,
                &mut config,
                storage,
                load_mtp,
                vision == VisionMode::Auto,
                expert_slots,
                expert_usage,
                machine_memory,
                memory_limit,
                expert_usage_out,
                session_context,
            )?
        };
        if let Some(df_dir) = dflash2_dir {
            let df = super::dflash2::DFlash2Weights::load_with_pack(
                ctx,
                &df_dir,
                &config,
                dflash2_pack,
            )?;
            let hybrid_note = if weights.mtp.is_some() {
                ", hybrid MTP fallback enabled"
            } else {
                ""
            };
            eprintln!(
                "qwen4 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                dflash2_pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            weights.buffers.extend(df.buffers.iter().cloned());
            weights.dflash2 = Some(Box::new(df));
        }
        let mut checkpoint_id = checkpoint_id;
        if let Some(ref opts) = loop_opts {
            let sc = super::loop_sidecar::LoopSidecarWeights::load(ctx, &config, opts)?;
            if sc.num_passes > 1 {
                ensure!(
                    weights.dflash2.is_none(),
                    "--loop-sidecar (num_passes > 1) cannot be combined with --dflash2 / LILY_DFLASH2"
                );
                ensure!(
                    !with_mtp,
                    "--loop-sidecar (num_passes > 1) cannot be combined with speculative decoding (--mtp-drafts > 0)"
                );
            }
            eprintln!(
                "qwen4 loop: loaded core [{}..{}) T={}, adaptive={}, tau=({:.3}, {:.3}), {:.1} MiB from {}",
                sc.config.core_start,
                sc.config.core_end,
                sc.num_passes,
                sc.adaptive,
                sc.tau_p1,
                sc.tau_p2,
                sc.bytes as f64 / (1024.0 * 1024.0),
                sc.path.display(),
            );
            checkpoint_id = format!("{checkpoint_id};loop={}", sc.identity);
            weights.buffers.extend(sc.buffers.iter().cloned());
            weights.loop_sidecar = Some(Box::new(sc));
        }
        let hasher = match &config.ple {
            Some(p) => Some(NgramHasher::new(
                &p.layer_multipliers,
                &p.head_vocab_sizes,
                &p.head_offsets,
                p.heads_per_ngram,
                p.eos_token_id,
            )?),
            None => None,
        };
        let gdn_gate = match config.gdn_gate {
            GateAct::Silu => GdnGate::Silu,
            GateAct::Sigmoid => GdnGate::Sigmoid,
        };
        let attn_scale = 1.0 / (config.head_dim as f32).sqrt();
        let gdn_scale = 1.0 / (config.linear_key_head_dim as f32).sqrt();
        // The served context: the checkpoint's, with the speculative
        // lookahead's rows under the attention kernel's limit.
        let context_cap = config.max_position_embeddings.min(MAX_SEQ - LOOKAHEAD);
        let prefill_chunk = configured_prefill_chunk();
        let g16_row_invariant = crate::kernels::qwen_gguf::use_g16_moe(ctx);
        let wide_ok = crate::kernels::qwen_gguf::g16_verify_enabled()
            && Self::trunk_wide_row_invariant(ctx, &config, &weights);
        let mtp_wide_row_invariant = g16_row_invariant && wide_ok;
        let spec_max_drafts = if let Some(df) = &weights.dflash2 {
            df.config.max_drafts().min(3)
        } else if weights.mtp.is_some() {
            3
        } else {
            0
        };
        #[cfg(target_os = "linux")]
        let default_drafts = if weights.loop_sidecar.is_some() { 0 } else { 2 };
        let verify_max_drafts = spec_max_drafts;
        Ok(Self {
            config,
            weights,
            attn_scale,
            gdn_scale,
            gdn_gate,
            hasher,
            prefill_chunk,
            ngram_ahead: true,
            draft_narrow: super::spec::narrow_head_env(),
            draft_gate: super::spec::draft_gate_env(),
            #[cfg(target_os = "linux")]
            default_drafts,
            spec_max_drafts,
            verify_max_drafts,
            g16_row_invariant,
            mtp_wide_row_invariant,
            wide_row_invariant: wide_ok,
            kv_format: kv_format_from_env()?.unwrap_or_default(),
            cached_states: CachedStates::from_env()?.unwrap_or_default(),
            checkpoint_id,
            context_cap,
            prefill_upfront: false,
            acquire_reserve: None,
        })
    }

    /// Resolve the server default once, after KV format and scratch sizing.
    /// The request still applies any explicit cap, including zero.
    #[cfg(target_os = "linux")]
    fn configure_draft_depth(&mut self, ctx: &MetalContext) {
        if self.weights.loop_sidecar.is_some() {
            self.default_drafts = 0;
            return;
        }
        let resident = ctx.matrix_units()
            && self.weights.mtp.is_some()
            && self.weights.expert_cache.is_none()
            && self.weights.memory_limit.is_none()
            && self.kv_format() == KvFormat::Q8
            && self.verify_max_drafts == MAX_DRAFTS;
        if !resident {
            return;
        }
        // The affine trunk needs the same Q8 read-gate reduction at every
        // verification width, including the final mixer. Prompt prefill
        // and draft-head catch-up keep their existing kernel selection.
        let affine_expert_ok = |a: &crate::weights::QuantWeights| {
            matches!(a.bits, 4 | 8) && a.group_size == 64
        };
        let affine = self.config.gguf_down_cols.is_none()
            && self.config.hc_count == 4
            && ((self.config.hidden_size == 2560 && self.weights.layers.len() == 48)
                || (self.config.hidden_size == 2048
                    && self.weights.layers.len() == 40))
            && self.draft_gate
            && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            && self.weights.layers.iter().all(|layer| {
                let f = &layer.ffn;
                [&f.expert_gate, &f.expert_up, &f.expert_down]
                    .iter()
                    .all(|w| w.affine().is_ok_and(affine_expert_ok))
            })
            && self
                .weights
                .layers
                .iter()
                .flat_map(|l| [&l.attn_hc, &l.mlp_hc])
                .chain([&self.weights.final_mixer])
                .all(|hc| {
                    hc.affine().is_some_and(|(d, u, i)| {
                        fused_read_supported(
                            d,
                            u,
                            i,
                            self.config.hidden_size,
                            self.config.hc_count,
                        ) && crate::kernels::hc::wide_up_weight_supported(
                            u,
                            self.config.hidden_size,
                        )
                    })
                });
        let resident_q8 = self.config.hidden_size == 2048
            && self.weights.layers.len() == 40
            && self.weights.layers.iter().all(|layer| {
                let f = &layer.ffn;
                [&f.expert_gate, &f.expert_up, &f.expert_down].iter().all(|w| {
                    w.gguf().is_some_and(|g| {
                        g.parts.len() == 1
                            && g.parts[0].ty == crate::gguf::GgmlType::Q8_0
                    })
                })
            });
        if !resident_q8 && !affine {
            return;
        }
        if resident_q8 && self.weights.dflash2.is_none() {
            self.default_drafts = 3;
        }
        if !(affine || self.wide_row_invariant)
            || !crate::spec_control::adaptive_depth_env()
        {
            return;
        }

        // The pending token occupies one row. The full verify window already
        // reserves scratch for longer ContextCopy spans, even if the loader
        // was given the conservative two-draft startup value.
        let wide = crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE - 1;
        self.default_drafts = match &self.weights.dflash2 {
            Some(df) if self.draft_gate => wide.min(df.config.max_drafts()),
            Some(_) => return,
            None => wide,
        };
        self.mtp_wide_row_invariant = true;
        self.spec_max_drafts = self.spec_max_drafts.max(self.default_drafts);
    }

    /// Whether every trunk layer's GGUF projections, hyper-connection reads,
    /// and routed experts stay on exact-F32 `m = 1..=8` kernels, keeping
    /// speculative verify bit-invariant across `m = 1..=GEMV_MAX_ROWS_WIDE`.
    fn trunk_wide_row_invariant(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        weights: &ModelWeights,
    ) -> bool {
        use crate::gguf::GgmlType;
        use crate::kernels::qwen_gguf::{
            GEMV_MAX_ROWS_WIDE, gemv_supports_wide, moe_verify_grouped_supports,
        };
        use crate::weights::LinearWeights;
        if !ctx.shader_int8()
            || cfg.hc_count > 4
            || std::env::var_os("LILY_QWEN_HC_UNFUSED").is_some()
        {
            return false;
        }
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let hc_ok = |hc: &HcWeights| -> bool {
            let Some((down, up, _)) = hc.gguf_parts() else {
                return false;
            };
            let up_align = match up.ty {
                GgmlType::Bf16 => 8,
                GgmlType::Q8_0 => 32,
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => 256,
                _ => return false,
            };
            down.ty == GgmlType::Q8_0
                && h.is_multiple_of(32)
                && down.rows.is_multiple_of(up_align)
        };
        let lin_ok = |w: &LinearWeights| -> bool {
            let Some(g) = w.gguf() else {
                return false;
            };
            g.parts.iter().all(|p| {
                gemv_supports_wide(ctx, p.ty, p.cols, p.rows, GEMV_MAX_ROWS_WIDE)
            })
        };
        fn expert_one(
            w: &LinearWeights,
        ) -> Option<&crate::kernels::qwen_gguf::QWeight> {
            match w.gguf() {
                Some(g) if g.parts.len() == 1 => Some(&g.parts[0]),
                _ => None,
            }
        }
        if !hc_ok(&weights.final_mixer) || !lin_ok(&weights.lm_head) {
            return false;
        }
        for layer in &weights.layers {
            if !hc_ok(&layer.attn_hc) || !hc_ok(&layer.mlp_hc) {
                return false;
            }
            if let Some(ple) = &layer.ple
                && (!lin_ok(&ple.key_proj) || !lin_ok(&ple.value_proj))
            {
                return false;
            }
            let mixer_ok = match &layer.mixer {
                Mixer::Gdn(g) => {
                    lin_ok(&g.in_proj_qkv)
                        && lin_ok(&g.in_proj_z)
                        && lin_ok(&g.in_proj_a)
                        && lin_ok(&g.in_proj_b)
                        && lin_ok(&g.out_proj)
                }
                Mixer::Attn(a) => {
                    lin_ok(&a.q_proj)
                        && lin_ok(&a.k_proj)
                        && lin_ok(&a.v_proj)
                        && lin_ok(&a.o_proj)
                        && lin_ok(&a.indexer.qk_proj)
                }
            };
            if !mixer_ok {
                return false;
            }
            let ffn = &layer.ffn;
            if !lin_ok(&ffn.gate)
                || !lin_ok(&ffn.shared_gate)
                || !lin_ok(&ffn.shared.gate_proj)
                || !lin_ok(&ffn.shared.up_proj)
                || !lin_ok(&ffn.shared.down_proj)
            {
                return false;
            }
            let (Some(eg), Some(eu), Some(ed)) = (
                expert_one(&ffn.expert_gate),
                expert_one(&ffn.expert_up),
                expert_one(&ffn.expert_down),
            ) else {
                return false;
            };
            if eg.ty != eu.ty {
                return false;
            }
            let moe_ok = (moe_verify_grouped_supports(eg.ty, ed.ty)
                && eg.cols.is_multiple_of(256)
                && inter.is_multiple_of(256)
                && ed.cols == inter)
                || (eg.ty == GgmlType::Q8_0 && ed.ty == GgmlType::Q8_0 && inter == 512);
            if !moe_ok {
                return false;
            }
        }
        true
    }

    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()`.
    pub fn ane_non_vulkan_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.weights
                .ane_prefill
                .as_ref()
                .map_or(0, |a| a.non_vulkan_resident_bytes())
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Under `--memory-limit-gb` (a GGUF load: there is no expert cache to
    /// plan): the longest context whose session, with the server's
    /// checkpoints, growth to its full capacity and the speculative
    /// lookahead, fits what `limit` leaves after the weights and a scratch
    /// as the server allocates it (made here to measure it, with a full
    /// prefill chunk's); [`LanguageModel::max_position_embeddings`] becomes
    /// it, so the server caps `--max-seq` there and refuses longer requests.
    pub fn fit_context(
        &mut self,
        ctx: &MetalContext,
        limit: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let mtp = self.weights.mtp.is_some();
        let df_ring_total = match &self.weights.dflash2 {
            Some(df) => {
                df.config.ring_bytes()?.checked_mul(1 + checkpoints as u64).ok_or_else(
                    || anyhow::anyhow!("DFlash2 session ring bytes overflow"),
                )?
            }
            None => 0,
        };
        let peak = |model: &Self, context: usize| -> Result<u64> {
            let capacity = (context + LOOKAHEAD).min(MAX_SEQ);
            Ok(session_peak(
                &model.config,
                mtp,
                model.kv_format,
                capacity,
                checkpoints,
            )?
            .saturating_add(df_ring_total))
        };
        let fits = |model: &Self, context: usize, allocated: u64| -> Result<bool> {
            Ok(allocated + peak(model, context)? <= limit)
        };
        self.prefill_upfront = true;
        let measure = |model: &Self, capacity: usize| -> Result<u64> {
            let before = ctx.current_allocated();
            let s = model.new_scratch_with_capacity(ctx, capacity)?;
            let scratch = ctx.current_allocated().saturating_sub(before);
            drop(s);
            let ane = model.ane_non_vulkan_bytes();
            Ok((before + scratch + ane) as u64)
        };
        let longest = |model: &Self, allocated: u64| -> Result<usize> {
            longest_context(
                &model.config,
                mtp,
                model.kv_format,
                model.context_cap,
                limit.saturating_sub(allocated).saturating_sub(df_ring_total),
                checkpoints,
            )
        };
        // The prefill chunk's scratch (about 0.55 GB per 1024 rows) against
        // the context: a smaller chunk where the full one leaves less than
        // 32K tokens (of capacity: the context and its lookahead), or fails to
        // allocate on a tight GPU heap.
        let (mut allocated, mut context);
        loop {
            match measure(self, self.context_cap.min(32768)) {
                Ok(a) => {
                    allocated = a;
                    context = longest(self, allocated)?;
                    if context + LOOKAHEAD >= 32768 || self.prefill_chunk <= 512 {
                        break;
                    }
                }
                Err(_) if self.prefill_chunk > 512 => {}
                Err(e) => return Err(e),
            }
            let smaller = self.prefill_chunk / 2;
            self.set_prefill_chunk(smaller)?;
        }
        // The scratch grows a little with the capacity: measured again at
        // the context found.
        if context > 32768 {
            allocated = measure(self, context)?;
            context = longest(self, allocated)?;
        }
        ensure!(
            context > 4096 || fits(self, context, allocated)?,
            "--memory-limit-gb {:.1} leaves {:.2} GB after {:.1} GB of weights and scratch: not \
             even a 4096-token session fits",
            limit as f64 / (1u64 << 30) as f64,
            limit.saturating_sub(allocated) as f64 / 1e9,
            allocated as f64 / 1e9
        );
        self.context_cap = context;
        self.acquire_reserve = Some(peak(self, context)?);
        Ok(context)
    }

    /// Runs the vision tower over one preprocessed image and returns its
    /// merged rows as an owned bf16 `[grid_h * grid_w / 4, hidden_size]`
    /// tensor (the tower's output lives in the scratch only until the next
    /// image, so the engine's copy is what a prompt with several images
    /// hands to [`Self::prefill_with_vision`]). Waits for the GPU.
    pub fn encode_image(
        &self,
        ctx: &MetalContext,
        s: &mut Scratch,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        let (Some(config), Some(weights)) = (&self.config.vision, &self.weights.vision)
        else {
            anyhow::bail!("the vision tower is not loaded");
        };
        let out = vision::forward_with(
            ctx,
            config,
            weights,
            &mut s.vision,
            pixels,
            grid_h,
            grid_w,
            config.depth,
        )?;
        let shape = [grid_h * grid_w / 4, self.config.hidden_size];
        ensure!(
            out.merged.shape() == shape,
            "the tower produced {:?} rows for a ({grid_h}, {grid_w}) grid, expected {shape:?}",
            out.merged.shape()
        );
        Tensor::from_bytes(ctx, out.merged.raw_bytes(), &shape, DType::BF16)
    }

    /// Whether the draft head is loaded.
    pub fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    /// Whether a DFlash2 drafter is loaded.
    pub fn has_dflash2(&self) -> bool {
        self.weights.dflash2.is_some()
    }

    /// Whether the vision tower is loaded.
    pub fn has_vision(&self) -> bool {
        self.weights.vision.is_some()
    }

    fn begin_batched<'a>(
        &self,
        ctx: &'a MetalContext,
        rows: usize,
    ) -> Result<ComputePass<'a>> {
        match encoder_for(rows) {
            Encoder::Serial => ctx.begin(),
            Encoder::Concurrent => ctx.begin_concurrent(),
        }
    }

    /// The n-gram table, when the checkpoint has a PLE layer.
    fn ple_table(&self) -> Option<&NgramTable> {
        self.weights.layers.iter().find_map(|l| l.ple.as_ref()).map(|p| &p.table)
    }

    /// Stages the n-gram rows for `tokens` following `hist` into `p`: hashed
    /// ids for a resident table, the rows themselves for a paged one. The GPU
    /// must not be reading `p`.
    pub(super) fn stage_ngram(
        &self,
        w: &PleWeights,
        p: &PleScratch,
        tokens: &[u32],
        hist: [u32; 2],
    ) -> Result<()> {
        let hasher = self.hasher.as_ref().expect("PLE weights without hasher");
        let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
        hasher.ids(tokens, hist, &mut ids);
        match &w.table {
            NgramTable::Resident(_) => p.ids.write_bytes(bytemuck::cast_slice(&ids)),
            NgramTable::Paged(table) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                stage.fill(table, &ids)
            }
        }
    }

    /// Encodes the table gather for `rows` tokens into `p.emb`.
    fn gather_ngram(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleWeights,
        p: &PleScratch,
        rows: usize,
    ) -> Result<()> {
        let heads = self.config.ple.as_ref().expect("PLE config").ngram_heads();
        match &w.table {
            NgramTable::Resident(table) => {
                ple::ple_gather_quant(ctx, pass, table, &p.ids, heads, &p.emb)
            }
            NgramTable::Paged(_) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                if stage.is_gguf() {
                    let q = stage.as_qweight(rows * heads)?;
                    crate::kernels::qwen_gguf::dequant_bf16(ctx, pass, &q, &p.emb)
                } else {
                    let staged = stage.as_table(rows * heads)?;
                    ple::ple_gather_quant(ctx, pass, &staged, &p.ids, heads, &p.emb)
                }
            }
        }
    }

    pub fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<DecodeState> {
        let capacity = round_capacity(capacity)?;
        let cfg = &self.config;
        let c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let heads = cfg.linear_num_value_heads;
        let ratio = cfg.indexer.compress_ratio;
        let layers = self
            .weights
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::Gdn(_) => Ok(LayerState::Gdn {
                    state: Tensor::zeros(
                        ctx,
                        &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                        GDN_STATE_DTYPE,
                    )?,
                    conv_windows: [
                        Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?,
                        Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?,
                    ],
                }),
                Mixer::Attn(_) => DecodeState::attn_caches(
                    ctx,
                    self.kv_format,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    ratio,
                    capacity,
                ),
            })
            .collect::<Result<Vec<_>>>()?;
        let ple = cfg
            .ple
            .as_ref()
            .map(|p| {
                let s = p.conv_state_len();
                Ok::<_, anyhow::Error>(PleState {
                    hist: [p.eos_token_id, p.eos_token_id],
                    conv_windows: [
                        Tensor::zeros(ctx, &[cfg.hc_width(), s], DType::BF16)?,
                        Tensor::zeros(ctx, &[cfg.hc_width(), s], DType::BF16)?,
                    ],
                    eos: p.eos_token_id,
                })
            })
            .transpose()?;
        let mtp = match &self.weights.mtp {
            Some(_) => Some(MtpState {
                layer: DecodeState::attn_caches(
                    ctx,
                    self.kv_format,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    ratio,
                    capacity,
                )?,
                hidden: Tensor::zeros(ctx, &[cfg.hc_width()], DType::BF16)?,
            }),
            None => None,
        };
        let dflash2 = self
            .weights
            .dflash2
            .as_ref()
            .map(|df| super::dflash2::DFlash2State::new(ctx, &df.config))
            .transpose()?;
        let hybrid = match (&self.weights.dflash2, &self.weights.mtp) {
            (Some(df), Some(_)) => {
                Some(super::dflash2::HybridDrafter::new(df.config.sliding_window))
            }
            _ => None,
        };
        let starts_dflash2 = dflash2.is_some();
        static NEXT_STATE_ID: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(1);
        let id = NEXT_STATE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(DecodeState {
            id,
            pos: 0,
            rope_delta: 0,
            capacity,
            layers,
            conv_slot: 0,
            ple,
            mtp,
            dflash2,
            hybrid,
            last_draft_dflash2: starts_dflash2,
            last_verified_dflash2: starts_dflash2,
            spec: None,
            #[cfg(target_os = "linux")]
            ahead: Default::default(),
            draft_vocab: Default::default(),
            kv_format: self.kv_format,
            cached_states: self.cached_states,
            kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            ratio,
        })
    }

    /// Records which experts every position of every MoE layer was routed
    /// to, into `U32 [layers, capacity, top_k]` scratch (measurement: expert
    /// usage skew for weight offloading), from the batched passes (prefill,
    /// verify) and the plain single-token decode step, each position at its
    /// sequence index. The log covers positions below `capacity`; the draft
    /// head's own routing and batched decode across sessions are not logged.
    pub fn enable_expert_log(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        capacity: usize,
    ) -> Result<()> {
        let layers = self.weights.layers.len();
        let top_k = self.config.num_experts_per_tok;
        scratch.expert_log =
            Some(Tensor::zeros(ctx, &[layers, capacity, top_k], DType::U32)?);
        Ok(())
    }

    /// The routing log enabled by [`Self::enable_expert_log`].
    pub fn expert_log<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.expert_log.as_ref()
    }

    /// [`Self::enable_expert_log`] plus the cross-layer prediction log
    /// (measurement: can expert loads be issued a layer or two ahead?).
    /// After each MoE layer `l` the two variants (`EXPERT_PRED_VARIANTS`)
    /// predict layers `l + 1` and `l + 2` through the real router's kernels
    /// (`moe_ffn::route_rows` in the batched passes, `route_decode` in the
    /// decode step) and the real read-in's (`hc_read_rows`, `hc_read_one`),
    /// and log their top `EXPERT_PRED_WIDTH * top_k` with scores at the
    /// layer they predict ([`Self::expert_pred_log`],
    /// [`Self::expert_pred_scores`]). Batched passes may not exceed the
    /// prefill chunk set at this call. Off by default; disabled, no pass
    /// encodes anything for it.
    pub fn enable_expert_prediction(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        capacity: usize,
    ) -> Result<()> {
        self.enable_expert_log(ctx, scratch, capacity)?;
        let cfg = &self.config;
        let layers = self.weights.layers.len();
        let (e, w) = (cfg.num_experts, EXPERT_PRED_WIDTH * cfg.num_experts_per_tok);
        ensure!(w <= e, "a prediction of {w} picks from {e} experts");
        let rows = self.prefill_chunk;
        let shape = [EXPERT_PRED_VARIANTS, EXPERT_PRED_LOOKAHEADS, layers, capacity, w];
        scratch.expert_pred = Some(ExpertPredLog {
            log: Tensor::zeros(ctx, &shape, DType::U32)?,
            scores: Tensor::zeros(ctx, &shape, DType::F32)?,
            rows_logits: Tensor::zeros(ctx, &[rows, e], DType::BF16)?,
            rows_indices: Tensor::zeros(ctx, &[rows, w], DType::U32)?,
            rows_scores: Tensor::zeros(ctx, &[rows, w], DType::F32)?,
            rows_hc: HcScratch::new(ctx, cfg, rows)?,
            logits: Tensor::zeros(ctx, &[e], DType::F32)?,
            indices: Tensor::zeros(ctx, &[w], DType::U32)?,
            picked_scores: Tensor::zeros(ctx, &[w], DType::F32)?,
            hc: HcScratch::new(ctx, cfg, 1)?,
        });
        Ok(())
    }

    /// Records every prefilled position's final hidden state (the LM head's
    /// input: the final hyper-connection read, its norm included) into
    /// `BF16 [capacity, hidden]` scratch, for measurement (the input of a
    /// whole-token expert predictor trained offline): prefill passes then
    /// run the final read over all their rows, where normally only the last
    /// row's feeds the head. Off by default; disabled, no pass encodes
    /// anything for it.
    pub fn enable_hidden_log(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        capacity: usize,
    ) -> Result<()> {
        scratch.hidden_log = Some(Tensor::zeros(
            ctx,
            &[capacity, self.config.hidden_size],
            DType::BF16,
        )?);
        Ok(())
    }

    /// The log enabled by [`Self::enable_hidden_log`].
    pub fn hidden_log<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.hidden_log.as_ref()
    }

    /// Measurement only (no-op unless [`Self::enable_hidden_log`]), after a
    /// prefill chunk's last layer: the final read over its rows into the
    /// chunk's own read scratch (free by then, as in a verify pass; what
    /// follows reads only the streams), copied into the hidden log at
    /// positions `pos..pos + ps.m`. Ends ordered.
    fn encode_hidden_log(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        ps: &PrefillScratch,
        pos: usize,
    ) -> Result<()> {
        let Some(log) = &s.hidden_log else { return Ok(()) };
        let (h, m) = (self.config.hidden_size, ps.m);
        let capacity = log.shape()[0];
        ensure!(pos + m <= capacity, "hidden log holds {capacity} positions");
        // Ends with a barrier on the mixed rows.
        self.hc_read_batched(ctx, pass, &self.weights.final_mixer, &ps.hyper, s, ps)?;
        copy_words(
            ctx,
            pass,
            &ps.hc.mixed.view(0, &[m * h])?,
            &log.view(pos * h, &[m * h])?,
        )?;
        pass.level_barrier(&[log])
    }

    /// Records, for measurement (the input and soft targets of an expert
    /// predictor trained offline), every position's read after each layer
    /// in `cuts` and, for `router_width > 0`, every layer's top
    /// `router_width` router picks with their scores ([`TrunkLog`]).
    /// Batched passes only (a prefill, or a verify pass, as the routing log
    /// records them), of at most the prefill chunk set at this call. Off by default; disabled, no pass encodes anything for
    /// it.
    pub fn enable_trunk_log(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        capacity: usize,
        cuts: &[usize],
        router_width: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let (layers, e, h) =
            (self.weights.layers.len(), cfg.num_experts, cfg.hidden_size);
        ensure!(
            cuts.windows(2).all(|w| w[0] < w[1])
                && cuts.iter().all(|&c| c + 1 < layers),
            "cuts {cuts:?}: ascending, each before the last of {layers} layers"
        );
        ensure!(
            router_width <= e.min(ROUTER_MAX_K),
            "a router log of {router_width} picks: at most {} (of {e} experts)",
            ROUTER_MAX_K
        );
        let rows = self.prefill_chunk;
        let w = router_width.max(1);
        let router = if router_width > 0 {
            let shape = [layers, capacity, router_width];
            Some((
                Tensor::zeros(ctx, &shape, DType::U32)?,
                Tensor::zeros(ctx, &shape, DType::F32)?,
            ))
        } else {
            None
        };
        scratch.trunk_log = Some(TrunkLog {
            cuts: cuts.to_vec(),
            capacity,
            reads: if cuts.is_empty() {
                None
            } else {
                Some(Tensor::zeros(ctx, &[cuts.len(), capacity, h], DType::BF16)?)
            },
            router,
            rows_hc: HcScratch::new(ctx, cfg, rows)?,
            rows_logits: Tensor::zeros(ctx, &[rows, e], DType::BF16)?,
            rows_indices: Tensor::zeros(ctx, &[rows, w], DType::U32)?,
            rows_scores: Tensor::zeros(ctx, &[rows, w], DType::F32)?,
        });
        Ok(())
    }

    /// The reads of [`Self::enable_trunk_log`], `BF16 [cuts, capacity,
    /// hidden]`.
    pub fn trunk_reads<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.trunk_log.as_ref().and_then(|t| t.reads.as_ref())
    }

    /// The router picks and scores of [`Self::enable_trunk_log`], `U32` and
    /// `F32 [layers, capacity, w]`.
    pub fn trunk_router<'s>(
        &self,
        scratch: &'s Scratch,
    ) -> Option<(&'s Tensor, &'s Tensor)> {
        scratch.trunk_log.as_ref()?.router.as_ref().map(|(i, s)| (i, s))
    }

    /// Measurement only (no-op unless [`Self::enable_trunk_log`]), after
    /// layer `layer`'s MoE inject in a batched pass of `ps.m` rows at
    /// positions `pos..`: the layer's router over its gate input
    /// (`ps.hc.mixed`, as the routing log reads it) and, at a cut, the next
    /// layer's MoE read-in over the streams, each into the log's own
    /// scratch and copied out. Must come before the next layer overwrites
    /// the gate input; ends ordered.
    fn encode_trunk_log(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        ps: &PrefillScratch,
        layer: usize,
        pos: usize,
    ) -> Result<()> {
        let Some(t) = &s.trunk_log else { return Ok(()) };
        let m = ps.m;
        let rows = t.rows_logits.shape()[0];
        ensure!(
            m <= rows,
            "trunk log scratch holds {rows} rows (enable after set_prefill_chunk)"
        );
        let capacity = t.capacity;
        ensure!(pos + m <= capacity, "trunk log holds {capacity} positions");
        if let Some((ids, scores)) = &t.router {
            let dims = moe_dims(&self.config);
            let (e, w) = (dims.num_experts, ids.shape()[2]);
            let picked = t.rows_indices.view(0, &[m, w])?;
            let picked_scores = t.rows_scores.view(0, &[m, w])?;
            route_rows(
                ctx,
                pass,
                &dims,
                &self.weights.layers[layer].ffn.gate,
                &ps.hc.mixed,
                &t.rows_logits.view(0, &[m, e])?,
                &picked,
                &picked_scores,
                &s.dequant,
            )?;
            pass.level_barrier(&[&picked, &picked_scores])?;
            let at = (layer * capacity + pos) * w;
            copy_words(
                ctx,
                pass,
                &picked.view(0, &[m * w])?,
                &ids.view(at, &[m * w])?,
            )?;
            copy_words(
                ctx,
                pass,
                &picked_scores.view(0, &[m * w])?,
                &scores.view(at, &[m * w])?,
            )?;
            pass.level_barrier(&[ids, scores])?;
        }
        if let (Some(c), Some(reads)) =
            (t.cuts.iter().position(|&k| k == layer), &t.reads)
        {
            let h = self.config.hidden_size;
            let out = t.rows_hc.rows(m)?;
            let hc = &self.weights.layers[layer + 1].mlp_hc;
            self.hc_read_rows(ctx, pass, hc, &ps.hyper, &out, m, &s.dequant)?;
            copy_words(
                ctx,
                pass,
                &out.mixed.view(0, &[m * h])?,
                &reads.view((c * capacity + pos) * h, &[m * h])?,
            )?;
            pass.level_barrier(&[reads])?;
        }
        Ok(())
    }

    /// The prediction log enabled by [`Self::enable_expert_prediction`]:
    /// the predicted ids, `U32 [EXPERT_PRED_VARIANTS,
    /// EXPERT_PRED_LOOKAHEADS, layers, capacity, EXPERT_PRED_WIDTH *
    /// top_k]`.
    pub fn expert_pred_log<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.expert_pred.as_ref().map(|p| &p.log)
    }

    /// The router scores of [`Self::expert_pred_log`]'s picks, `F32` of
    /// the same shape.
    pub fn expert_pred_scores<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.expert_pred.as_ref().map(|p| &p.scores)
    }

    /// Routes `x` (`m` rows at positions `pos..pos + m`) through layer
    /// `target`'s router on the route the layer itself takes for `m` rows
    /// (`decode`: the single-token GEMV, f32 logits; else the chunk's GEMM,
    /// bf16 logits) and logs the picks and their scores at `(variant,
    /// lookahead, target)`. Ends ordered.
    #[allow(clippy::too_many_arguments)]
    fn log_prediction(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        pred: &ExpertPredLog,
        (variant, lookahead): (usize, usize),
        target: usize,
        x: &Tensor,
        pos: usize,
        m: usize,
        decode: bool,
    ) -> Result<()> {
        let dims = moe_dims(&self.config);
        let e = dims.num_experts;
        let layers = self.weights.layers.len();
        let (capacity, w) = (pred.log.shape()[3], pred.log.shape()[4]);
        ensure!(pos + m <= capacity, "prediction log holds {capacity} positions");
        let gate = &self.weights.layers[target].ffn.gate;
        let (picked, scores) = if decode {
            route_decode(
                ctx,
                pass,
                &dims,
                gate,
                x,
                &pred.logits,
                &pred.indices,
                &pred.picked_scores,
            )?;
            (pred.indices.view(0, &[w])?, pred.picked_scores.view(0, &[w])?)
        } else {
            let rows = pred.rows_indices.shape()[0];
            ensure!(
                m <= rows,
                "prediction scratch holds {rows} rows (enable after set_prefill_chunk)"
            );
            let picked = pred.rows_indices.view(0, &[m, w])?;
            let scores = pred.rows_scores.view(0, &[m, w])?;
            route_rows(
                ctx,
                pass,
                &dims,
                gate,
                x,
                &pred.rows_logits.view(0, &[m, e])?,
                &picked,
                &scores,
                &s.dequant,
            )?;
            (picked, scores)
        };
        pass.level_barrier(&[&picked, &scores])?;
        let plane = (variant * EXPERT_PRED_LOOKAHEADS + lookahead) * layers + target;
        let at = (plane * capacity + pos) * w;
        copy_words(
            ctx,
            pass,
            &picked.view(0, &[m * w])?,
            &pred.log.view(at, &[m * w])?,
        )?;
        copy_words(
            ctx,
            pass,
            &scores.view(0, &[m * w])?,
            &pred.scores.view(at, &[m * w])?,
        )?;
        // The next prediction's router rewrites the scratch the copies read.
        pass.level_barrier(&[&pred.log, &pred.scores])
    }

    /// Variant B's input: layer `target`'s MoE read-in over the streams
    /// `hyper` (`m` rows) into the prediction's own read scratch, on the
    /// route the real read takes for `m` rows. Returns the mixed view,
    /// ordered.
    #[allow(clippy::too_many_arguments)]
    fn prediction_read(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        pred: &ExpertPredLog,
        target: usize,
        hyper: &Tensor,
        m: usize,
        decode: bool,
    ) -> Result<Tensor> {
        let hc = &self.weights.layers[target].mlp_hc;
        if decode {
            self.hc_read_one(ctx, pass, hc, hyper, &pred.hc)?;
            return pred.hc.mixed.view(0, pred.hc.mixed.shape());
        }
        let rows = pred.rows_indices.shape()[0];
        ensure!(
            m <= rows,
            "prediction scratch holds {rows} rows (enable after set_prefill_chunk)"
        );
        let out = pred.rows_hc.rows(m)?;
        self.hc_read_rows(ctx, pass, hc, hyper, &out, m, &s.dequant)?;
        Ok(out.mixed)
    }

    /// Measurement, before layer `layer`'s MoE inject (no-op unless
    /// [`Self::enable_expert_prediction`]): variant B's lookahead-0 check,
    /// the layer's own read-in and router rerun on the streams `hyper` its
    /// real read consumed. Ends ordered.
    #[allow(clippy::too_many_arguments)]
    fn encode_read_check(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        layer: usize,
        hyper: &Tensor,
        pos: usize,
        m: usize,
        decode: bool,
    ) -> Result<()> {
        let Some(pred) = &s.expert_pred else { return Ok(()) };
        let x = self.prediction_read(ctx, pass, s, pred, layer, hyper, m, decode)?;
        self.log_prediction(ctx, pass, s, pred, (1, 0), layer, &x, pos, m, decode)
    }

    /// Measurement only (no-op unless [`Self::enable_expert_log`]), after
    /// layer `layer`'s MoE inject: copies the layer's routed ids
    /// (`indices`, `m` rows at positions `pos..pos + m`) into the routing
    /// log; with the prediction log enabled, logs variant A (lookaheads 0
    /// to 2: routers on the layer's gate input `x`) and variant B
    /// (lookaheads 1 and 2: the later layers' read-ins on the streams
    /// `hyper`, then their routers). `decode` selects the single-token
    /// kernels, as the layer itself ran. Must come before the next layer
    /// overwrites `x` and `indices`; ends ordered.
    #[allow(clippy::too_many_arguments)]
    fn encode_routing_log(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        layer: usize,
        x: &Tensor,
        hyper: &Tensor,
        indices: &Tensor,
        pos: usize,
        m: usize,
        decode: bool,
    ) -> Result<()> {
        let Some(log) = &s.expert_log else { return Ok(()) };
        let k = self.config.num_experts_per_tok;
        let capacity = log.shape()[1];
        ensure!(pos + m <= capacity, "expert log holds {capacity} positions");
        copy_words(
            ctx,
            pass,
            &indices.view(0, &[m * k])?,
            &log.view((layer * capacity + pos) * k, &[m * k])?,
        )?;
        pass.level_barrier(&[log])?;
        let Some(pred) = &s.expert_pred else { return Ok(()) };
        let layers = self.weights.layers.len();
        for d in 0..EXPERT_PRED_LOOKAHEADS {
            let target = layer + d;
            if target >= layers {
                break;
            }
            self.log_prediction(ctx, pass, s, pred, (0, d), target, x, pos, m, decode)?;
        }
        for d in 1..EXPERT_PRED_LOOKAHEADS {
            let target = layer + d;
            if target >= layers {
                break;
            }
            let read =
                self.prediction_read(ctx, pass, s, pred, target, hyper, m, decode)?;
            self.log_prediction(
                ctx,
                pass,
                s,
                pred,
                (1, d),
                target,
                &read,
                pos,
                m,
                decode,
            )?;
        }
        Ok(())
    }

    /// Prompt tokens per batched prefill pass (see `prefill_chunk`).
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// Sets the prompt tokens per batched prefill pass (a power of two up
    /// to twice `PREFILL_CHUNK`; for measurement and tests).
    pub fn set_prefill_chunk(&mut self, chunk: usize) -> Result<()> {
        ensure!(
            chunk.is_power_of_two() && (256..=PREFILL_CHUNK * 2).contains(&chunk),
            "prefill chunk {chunk}: a power of two from 256 to {}",
            PREFILL_CHUNK * 2
        );
        self.prefill_chunk = chunk;
        Ok(())
    }

    /// The expert cache's counters so far (`None` without a cache).
    pub fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.weights.expert_cache.as_ref().map(|c| c.link().stats())
    }

    /// Tells the expert cache, if any, where the pass about to be encoded
    /// starts (`ExpertCacheLink::set_position`): a decode or verify pass's
    /// first row, `None` for prefill.
    pub(super) fn set_cache_position(&self, pos: Option<usize>) {
        if let Some(cache) = &self.weights.expert_cache {
            cache.link().set_position(pos);
        }
    }

    /// Experts and top-k of the routed FFN (for reading the log).
    pub fn moe_shape(&self) -> (usize, usize, usize) {
        (
            self.weights.layers.len(),
            self.config.num_experts,
            self.config.num_experts_per_tok,
        )
    }

    /// Scratch whose split-decode and sparse-attention buffers are sized for
    /// `capacity_tokens` of context rather than the engine's ceiling.
    pub fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<Scratch> {
        let cfg = &self.config;
        // Dense decode only ever runs up to the indexer's dense limit.
        let splits = crate::kernels::attention::sdpa_split64_scratch_splits(
            capacity_tokens.min(cfg.indexer.dense_limit()),
        );
        let h = cfg.hidden_size;
        let wide = cfg.hc_width();
        let inter = cfg.shared_expert_intermediate_size;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = cfg.indexer.n_heads;
        let bf = DType::BF16;
        let gdn_in = Tensor::zeros(ctx, &[conv_c + dim_v + 2 * heads], bf)?;
        let attn_qkv = Tensor::zeros(ctx, &[(nq * 2 + 2 * nkv) * hd], bf)?;
        let mlp_gu = Tensor::zeros(ctx, &[2 * inter], bf)?;
        // Largest dense projection the batched fallback may stage. Expert
        // stacks use native grouped Q4 kernels and never dequant in full;
        // non-matrix-unit GGUF loads use fused sgemm and never stage either.
        let ple_embed = cfg.ple.as_ref().map_or(0, |p| p.embed_dim);
        let dflash2_fc = self.weights.dflash2.as_ref().map_or(0, |df| {
            df.config.hidden_size
                * df.config.target_layer_ids.len()
                * df.config.hidden_size
        });
        let dequant_numel = if self.weights.lm_head.gguf().is_some()
            && crate::kernels::qwen_gguf::use_g16_kernels(ctx)
        {
            1
        } else {
            [
                conv_c * h,
                dim_v * h,
                heads * h,
                h * dim_v,
                nq * 2 * hd * h,
                nkv * hd * h,
                h * nq * hd,
                cfg.num_experts * h,
                cfg.moe_intermediate_size * h,
                h * cfg.moe_intermediate_size,
                inter * h,
                h * inter,
                cfg.hc_lowrank * wide,
                cfg.hc_count * wide,
                (nh + 1) * INDEXER_D * h,
                wide * ple_embed,
                h * ple_embed,
                dflash2_fc,
            ]
            .into_iter()
            .max()
            .unwrap_or(0)
        };
        let mut scratch = Scratch {
            sync: StepSync::new(ctx)?,
            x: Tensor::zeros(ctx, &[h], bf)?,
            hyper: Tensor::zeros(ctx, &[wide], bf)?,
            hc: HcScratch::new(ctx, cfg, 1)?,
            branch_out: Tensor::zeros(ctx, &[h], bf)?,
            mlp_gate: mlp_gu.view(0, &[inter])?,
            mlp_up: mlp_gu.view(inter, &[inter])?,
            mlp_act: Tensor::zeros(ctx, &[inter], bf)?,
            qkv: gdn_in.view(0, &[conv_c])?,
            qkv_conv: Tensor::zeros(ctx, &[conv_c], bf)?,
            z: gdn_in.view(conv_c, &[dim_v])?,
            a: gdn_in.view(conv_c + dim_v, &[heads])?,
            b: gdn_in.view(conv_c + dim_v + heads, &[heads])?,
            gdn_gated: Tensor::zeros(ctx, &[dim_v], bf)?,
            qg: attn_qkv.view(0, &[nq, 2 * hd])?,
            q: Tensor::zeros(ctx, &[nq, hd], bf)?,
            gate: Tensor::zeros(ctx, &[nq, hd], bf)?,
            k_new: attn_qkv.view(nq * 2 * hd, &[nkv, hd])?,
            v_new: attn_qkv.view((nq * 2 + nkv) * hd, &[nkv, hd])?,
            attn_o: Tensor::zeros(ctx, &[nq, hd], bf)?,
            attn_gated: Tensor::zeros(ctx, &[nq * hd], bf)?,
            idx_qk: Tensor::zeros(ctx, &[(nh + 1) * INDEXER_D], bf)?,
            idx_q: Tensor::zeros(ctx, &[nh, INDEXER_D], bf)?,
            qsa: QsaScratch::new(ctx, cfg, capacity_tokens, 1)?,
            ple: self
                .ple_table()
                .map(|t| PleScratch::new(ctx, cfg, 1, t, false))
                .transpose()?,
            gdn_in,
            attn_qkv,
            mlp_gu,
            logits: Tensor::zeros(ctx, &[cfg.vocab_size], DType::F32)?,
            sdpa_partials: Tensor::zeros(ctx, &[nq, splits, hd], DType::F32)?,
            sdpa_stats: Tensor::zeros(ctx, &[nq, splits, 2], DType::F32)?,
            sampler: SamplerScratch::new(ctx, cfg.vocab_size)?,
            next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
            embed_row: self
                .weights
                .embed_paged
                .as_ref()
                .map(|_| Tensor::zeros(ctx, &[h], bf))
                .transpose()?,
            dequant: Tensor::zeros(ctx, &[dequant_numel], bf)?,
            moe: MoeScratch::new(ctx, &moe_dims(cfg))?,
            prefill: None,
            #[cfg(target_os = "linux")]
            prefill_pipe: None,
            vision: None,
            expert_log: None,
            expert_pred: None,
            hidden_log: None,
            trunk_log: None,
            batch: None,
            spec: (self.weights.mtp.is_some() || self.weights.dflash2.is_some())
                .then(|| SpecScratch::new(ctx, cfg, self.verify_max_drafts))
                .transpose()?,
            dflash2: self
                .weights
                .dflash2
                .as_ref()
                .map(|df| {
                    let narrow = (df.config.vocab_size == super::spec::QWEN38_VOCAB)
                        .then_some((
                            super::spec::DRAFT_LOW_ROWS,
                            super::spec::DRAFT_SPECIAL_FROM,
                        ));
                    super::dflash2::DFlash2Scratch::new(
                        ctx,
                        &df.config,
                        self.verify_max_drafts + 1,
                        narrow,
                    )
                })
                .transpose()?,
            loop_decode: self
                .weights
                .loop_sidecar
                .as_deref()
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| {
                    super::loop_sidecar::LoopDecodeScratch::new(
                        ctx,
                        cfg,
                        sc,
                        self.kv_format,
                    )
                })
                .transpose()?,
        };
        // Under a memory limit the prefill scratch is there from the start,
        // at its full chunk, so what the server sees allocated after its
        // warm-up is the footprint a long prompt reaches.
        if self.prefill_upfront {
            self.ensure_prefill_scratch(ctx, &mut scratch, self.prefill_chunk)?;
        }
        Ok(scratch)
    }

    /// Makes sure `s.prefill` can hold chunks of `needed` rows.
    pub(super) fn ensure_prefill_scratch(
        &self,
        ctx: &MetalContext,
        s: &mut Scratch,
        needed: usize,
    ) -> Result<()> {
        let needed = needed.min(self.prefill_chunk);
        let have = s.prefill.as_ref().map_or(0, |p| p.m);
        if have < needed {
            let target = needed.next_power_of_two().min(self.prefill_chunk);
            s.prefill = None;
            s.prefill = Some(PrefillScratch::new(
                ctx,
                &self.config,
                target,
                MAX_SEQ,
                self.ple_table(),
                self.weights.mtp.is_some(),
                self.kv_format,
                self.weights.embed_paged.clone(),
                self.weights.loop_sidecar.as_deref(),
            )?);
            #[cfg(target_os = "linux")]
            if self.weights.ane_prefill.as_ref().is_some_and(|a| {
                a.pipeline_enabled
                    && a.dmabuf_sync
                    && self.prefill_chunk >= a.pipeline_min_mb
            }) {
                s.prefill_pipe = None;
                s.prefill_pipe = Some(PrefillPipelineScratch::new(
                    ctx,
                    &self.config,
                    target,
                    self.kv_format,
                    self.weights.embed_paged.is_some(),
                    self.ple_table(),
                    self.weights.loop_sidecar.as_deref(),
                )?);
            }
        }
        #[cfg(target_os = "linux")]
        if self.weights.ane_prefill.as_ref().is_some_and(|a| {
            a.pipeline_enabled
                && a.dmabuf_sync
                && self.prefill_chunk >= a.pipeline_min_mb
        }) {
            let cap_m = s.prefill.as_ref().map_or(0, |p| p.m);
            let have_pipe = s.prefill_pipe.as_ref().map_or(0, |p| p.m);
            if have_pipe < cap_m {
                s.prefill_pipe = None;
                s.prefill_pipe = Some(PrefillPipelineScratch::new(
                    ctx,
                    &self.config,
                    cap_m,
                    self.kv_format,
                    self.weights.embed_paged.is_some(),
                    self.ple_table(),
                    self.weights.loop_sidecar.as_deref(),
                )?);
            }
        }
        Ok(())
    }

    /// Encodes one decode step reading `next_token[slot_in]` and drawing
    /// into `next_token[slot_out]`, without committing. Without `park` the
    /// caller stages the token's n-gram rows first, then commits and advances
    /// `pos`. With `park` (a value from [`StepSync::arm`]) the pass waits on
    /// the step sync right before the n-gram gather, so it can be committed
    /// at once and released after staging.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
        park: Option<u64>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(state.spec.is_none(), "decode step during a pending speculative step");
        let pass = ctx.begin_concurrent()?;
        pass.set_label("decode");
        self.encode_decode_graph(ctx, &pass, state, s, slot_in, slot_out, draw, park)?;
        pass.end()
    }

    /// The draft head's embedding of `ids` (GPU-written token ids) into
    /// `out`: the table, or with a paged embedding its resident narrow rows,
    /// which embed an id outside the draft head's narrow LM head as zeros
    /// (`super::embed`; the trunk never reads these).
    pub(super) fn embed_draft_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        ids: &Tensor,
        out: &Tensor,
    ) -> Result<()> {
        if self.weights.embed_paged.is_none() {
            return embed_rows(ctx, pass, &self.weights.embed_tokens, ids, out);
        }
        crate::kernels::qwen_gguf::embed_narrow_bf16(
            ctx,
            pass,
            self.narrow_embed()?,
            super::spec::DRAFT_LOW_ROWS,
            super::spec::DRAFT_SPECIAL_FROM,
            ids,
            out,
            ids.numel(),
        )
    }

    /// With a paged embedding, the draft pass's embedding of a verify pass's
    /// `draws` into `ps.x`, which holds the rows of the pass's `inputs`: a
    /// draw equal to the next input (an accepted draft) takes that input's
    /// exact row, any other its narrow row. Uses `ps.branch_out`; `ps.x` is
    /// ordered by the head's input.
    pub(super) fn embed_draws_staged(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        draws: &Tensor,
        inputs: &Tensor,
        ps: &PrefillScratch,
    ) -> Result<()> {
        crate::kernels::qwen_gguf::embed_draws_bf16(
            ctx,
            pass,
            self.narrow_embed()?,
            super::spec::DRAFT_LOW_ROWS,
            super::spec::DRAFT_SPECIAL_FROM,
            draws,
            inputs,
            &ps.x,
            &ps.branch_out,
            ps.m,
        )?;
        pass.level_barrier(&[&ps.branch_out])?;
        copy_words(ctx, pass, &ps.branch_out, &ps.x)
    }

    /// With a paged embedding, writes the rows of `ids` into the prefill
    /// scratch's x for a host-driven draft pass's catch-up over them. The
    /// GPU must not be using the prefill scratch.
    pub(super) fn stage_draft_rows(&self, s: &Scratch, ids: &[u32]) -> Result<()> {
        if let (Some(e), Some(ps)) = (&self.weights.embed_paged, &s.prefill) {
            e.fill(ids, &ps.x)?;
        }
        Ok(())
    }

    /// The draft head's resident narrow rows of a paged embedding.
    fn narrow_embed(&self) -> Result<&crate::kernels::qwen_gguf::QWeight> {
        self.weights
            .embed_tokens
            .gguf()
            .and_then(|g| g.parts.first())
            .ok_or_else(|| anyhow::anyhow!("a paged embedding without its narrow rows"))
    }

    /// Host work for the step consuming `token`: stage its n-gram rows and
    /// advance the hash history.
    pub fn prepare_step_inputs(
        &self,
        state: &mut DecodeState,
        s: &Scratch,
        token: u32,
    ) -> Result<()> {
        ensure!(
            (token as usize) < self.config.vocab_size,
            "token id {token} is outside the vocabulary of {}",
            self.config.vocab_size
        );
        if let (Some(pst), Some(p)) = (&mut state.ple, &s.ple) {
            let w = self
                .weights
                .layers
                .iter()
                .find_map(|l| l.ple.as_deref())
                .expect("PLE state without weights");
            self.stage_ngram(w, p, &[token], pst.hist)?;
            pst.hist = NgramHasher::advance(pst.hist, &[token]);
        }
        if let (Some(e), Some(row)) = (&self.weights.embed_paged, &s.embed_row) {
            e.fill(&[token], row)?;
        }
        Ok(())
    }

    /// Runs the prompt in batches of `PREFILL_CHUNK` tokens, one command
    /// buffer per chunk. With `draw`, the final token's logits are sampled
    /// into `next_token[0]`. Text only: the rotary position of every row is
    /// its sequence index plus the state's `rope_delta`.
    pub fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_with_vision(ctx, state, s, tokens, draw, None)
    }

    /// [`Self::prefill`] for a prompt that may carry images: `tokens` are fed
    /// at `state.pos` as sequence indices into `vision.positions`, every
    /// row takes its own 3-axis rotary position, the placeholders' embedding
    /// rows are replaced by the images' merged rows (in the trunk and in the
    /// draft head's catch-up), and the state's `rope_delta` becomes the
    /// prompt's. Without `vision` this is the text path, untouched.
    pub fn prefill_with_vision(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(ctx, state, s, tokens, draw, vision, None).map(drop)
    }

    /// [`Self::prefill_with_vision`] without a draw that stops before the
    /// first chunk at which `stop` returns true (checked before every chunk,
    /// the first included). Returns the tokens fed, a whole number of chunks
    /// unless all of them. The state is then at rest at that position, as
    /// after a prefill of exactly those tokens: positions, n-gram history
    /// and convolution slot advance per completed chunk, and a staged-ahead
    /// next chunk only wrote scratch.
    pub fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        tokens: &[u32],
        vision: Option<&VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        self.prefill_chunks(ctx, state, s, tokens, None, vision, Some(stop))
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
        stop: Option<&dyn Fn() -> bool>,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prompt");
        ensure!(state.spec.is_none(), "prefill during a pending speculative step");
        // The embedding gathers index the table by id: none past it.
        let vocab = self.config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
            anyhow::bail!("token id {bad} is outside the vocabulary of {vocab}");
        }
        state.draft_vocab.note(state.pos, tokens);
        let h = self.config.hidden_size;
        if let Some(v) = vision {
            let n = v.positions.len();
            ensure!(
                state.pos + tokens.len() <= n,
                "the prompt's positions cover {n} tokens, the prefill feeds {}..{}",
                state.pos,
                state.pos + tokens.len()
            );
            for image in v.images {
                ensure!(
                    image.span.end() <= n,
                    "image span {}..{} exceeds the prompt of {n} tokens",
                    image.span.start,
                    image.span.end()
                );
                ensure!(
                    image.rows.shape() == [image.span.len, h]
                        && image.rows.dtype() == DType::BF16,
                    "image rows are {:?} {:?}, the span at {} needs bf16 [{}, {h}]",
                    image.rows.shape(),
                    image.rows.dtype(),
                    image.span.start,
                    image.span.len
                );
            }
            state.rope_delta = v.positions.rope_delta;
        }
        let alloc_started = std::time::Instant::now();
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        self.ensure_prefill_scratch(ctx, s, tokens.len())?;
        let alloc_secs = alloc_started.elapsed().as_secs_f64();
        crate::stats::record(|c| c.prefill.alloc_secs += alloc_secs);
        let s = &*s;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing after growth"))?;
        let ple_w = self.weights.layers.iter().find_map(|l| l.ple.as_deref());
        let ratio = self.config.indexer.compress_ratio;
        let mut remaining = tokens.len();
        let profile = std::env::var_os("LILY_PROFILE").is_some();
        #[cfg(target_os = "linux")]
        if let Some(ane) = self.weights.ane_prefill.as_ref().filter(|a| {
            a.pipeline_enabled
                && a.dmabuf_sync
                && a.has_any_healthy_mixer()
                && tokens.len() >= a.pipeline_min_mb.saturating_mul(2)
        }) && vision.is_none()
            && self.weights.dflash2.is_none()
            && s.expert_log.is_none()
            && s.expert_pred.is_none()
            && s.trunk_log.is_none()
            && s.hidden_log.is_none()
            && let Some(pipe) = s.prefill_pipe.as_ref()
        {
            let mut offset = 0usize;
            let mut fed = 0usize;
            while offset < tokens.len() {
                if stop.is_some_and(|stop| stop()) {
                    return Ok(fed);
                }
                let rem = tokens.len() - offset;
                match super::ane_prefill::plan_ane_pipeline_step(
                    rem,
                    self.prefill_chunk,
                    ane.pipeline_min_mb,
                ) {
                    super::ane_prefill::PrefillStepPlan::Pipelined { m_a, m_b } => {
                        let step_len = m_a + m_b;
                        let chunk_a = &tokens[offset..offset + m_a];
                        let chunk_b = &tokens[offset + m_a..offset + step_len];
                        let is_last = offset + step_len == tokens.len();
                        let embed_started = std::time::Instant::now();
                        let ps_a = capacity.chunk(chunk_a)?;
                        let ps_b =
                            pipe.microbatch_b_view(&self.config, capacity, chunk_b)?;
                        let embed_secs = embed_started.elapsed().as_secs_f64();
                        let staged = std::time::Instant::now();
                        if let (Some(w), Some(p_a), Some(p_b), Some(pst)) =
                            (ple_w, &ps_a.ple, &ps_b.ple, &state.ple)
                        {
                            self.stage_ngram(w, p_a, chunk_a, pst.hist)?;
                            let hist_mid = NgramHasher::advance(pst.hist, chunk_a);
                            self.stage_ngram(w, p_b, chunk_b, hist_mid)?;
                        }
                        let ngram_secs = staged.elapsed().as_secs_f64();
                        let started = std::time::Instant::now();
                        self.run_prefill_ane_pipelined(
                            ctx,
                            state,
                            s,
                            &ps_a,
                            &ps_b,
                            pipe,
                            if is_last { draw } else { None },
                            ane,
                        )?;
                        let total_secs = started.elapsed().as_secs_f64();
                        crate::stats::record(|c| {
                            c.prefill.chunks += 2;
                            c.prefill.ngram_secs += ngram_secs + embed_secs;
                            c.prefill.gpu_secs += total_secs;
                        });
                        if profile {
                            eprintln!(
                                "profile prefill (ANE pipeline) m={m_a}+{m_b}: total {:.2} ms, ngram {:.2} ms, ids/embedding {:.2} ms",
                                total_secs * 1e3,
                                ngram_secs * 1e3,
                                embed_secs * 1e3,
                            );
                        }
                        state.pos += step_len;
                        fed += step_len;
                        offset += step_len;
                        if let Some(pst) = &mut state.ple {
                            pst.hist = NgramHasher::advance(
                                NgramHasher::advance(pst.hist, chunk_a),
                                chunk_b,
                            );
                        }
                        state.conv_slot = 1 - state.conv_slot;
                    }
                    super::ane_prefill::PrefillStepPlan::Single(m) => {
                        let chunk = &tokens[offset..offset + m];
                        let is_last = offset + m == tokens.len();
                        let embed_started = std::time::Instant::now();
                        let ps = capacity.chunk(chunk)?;
                        let embed_secs = embed_started.elapsed().as_secs_f64();
                        let staged = std::time::Instant::now();
                        if let (Some(w), Some(p), Some(pst)) =
                            (ple_w, &ps.ple, &state.ple)
                        {
                            self.stage_ngram(w, p, chunk, pst.hist)?;
                        }
                        let ngram_secs = staged.elapsed().as_secs_f64();
                        let mode = BatchMode::Prefill {
                            draw: if is_last { draw } else { None },
                            vision: None,
                            dflash2_tail: 0,
                        };
                        let started = std::time::Instant::now();
                        if m >= ane.min_rows {
                            self.run_prefill_ane(ctx, state, s, &ps, mode, ane)?;
                            let total_secs = started.elapsed().as_secs_f64();
                            crate::stats::record(|c| {
                                c.prefill.chunks += 1;
                                c.prefill.ngram_secs += ngram_secs + embed_secs;
                                c.prefill.gpu_secs += total_secs;
                            });
                            if profile {
                                eprintln!(
                                    "profile prefill (ANE) m={m}: total {:.2} ms, ngram {:.2} ms, ids/embedding {:.2} ms",
                                    total_secs * 1e3,
                                    ngram_secs * 1e3,
                                    embed_secs * 1e3,
                                );
                            }
                        } else {
                            let encoded =
                                self.encode_batch(ctx, state, s, &ps, mode)?;
                            let encoded_at = std::time::Instant::now();
                            let completed = encoded.commit()?.wait_retain()?;
                            let timing = completed.timing().ok();
                            let gpu_secs = timing
                                .map_or(0.0, |t| t.gpu_end_secs - t.gpu_start_secs);
                            let submitted_secs = encoded_at.elapsed().as_secs_f64();
                            let encode_secs = (encoded_at - started).as_secs_f64();
                            crate::stats::record(|c| {
                                c.prefill.chunks += 1;
                                c.prefill.ngram_secs += ngram_secs + embed_secs;
                                c.prefill.encode_secs += encode_secs;
                                c.prefill.gpu_secs += gpu_secs;
                                c.prefill.wait_secs +=
                                    (submitted_secs - gpu_secs).max(0.0);
                            });
                        }
                        state.pos += m;
                        fed += m;
                        offset += m;
                        if let Some(pst) = &mut state.ple {
                            pst.hist = NgramHasher::advance(pst.hist, chunk);
                        }
                        state.conv_slot = 1 - state.conv_slot;
                    }
                }
            }
            return Ok(fed);
        }
        #[cfg(target_os = "linux")]
        let use_ane_any = self
            .weights
            .ane_prefill
            .as_ref()
            .is_some_and(|a| tokens.len().min(self.prefill_chunk) >= a.min_rows);
        #[cfg(not(target_os = "linux"))]
        let use_ane_any = false;
        // Staging ahead: while the GPU runs chunk k from one staging buffer,
        // the host stages chunk k+1's rows into the other (a paged table's
        // cold rows are SSD reads, and a chunk's gather is a tenth of its
        // GPU time). Buffer k % 2 serves chunk k; chunk k+1's buffer was
        // last read by chunk k-1, which completed before chunk k was
        // committed. The rows are the same ones the unpipelined loop
        // gathers: chunk k+1's ids follow the history advanced over chunk k.
        let ahead = !use_ane_any
            && self.ngram_ahead
            && tokens.len() > self.prefill_chunk
            && ple_w.is_some_and(|w| w.table.is_paged())
            && capacity.ple.as_ref().is_some_and(|p| p.stage_alt.is_some());
        let buffer = |k: usize| if ahead { k % 2 } else { 0 };
        let mut staged_ahead = false;
        let cancelled = || stop.is_some_and(|stop| stop());
        let feed = |k: usize, chunk: &[u32], next: Option<&[u32]>| {
            // The ids, and with a paged embedding the chunk's rows from the
            // file (on the critical path: counted with the staging).
            let embed_started = std::time::Instant::now();
            let mut ps = capacity.chunk(chunk)?;
            let embed_secs = embed_started.elapsed().as_secs_f64();
            ps.ple = capacity
                .ple
                .as_ref()
                .map(|p| p.rows_on(chunk.len(), buffer(k)))
                .transpose()?;
            let staged = std::time::Instant::now();
            if !staged_ahead
                && let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple)
            {
                self.stage_ngram(w, p, chunk, pst.hist)?;
            }
            let ngram_secs = staged.elapsed().as_secs_f64();
            remaining -= chunk.len();
            let chunk_vision = match vision {
                Some(v) => {
                    // The rows this chunk's kernels rope: its own, the head's
                    // catch-up row one before it, and the first token of
                    // every block the chunk or the head completes, which lies
                    // at most `ratio - 1` before that row.
                    let pos = state.pos;
                    let lo = pos.saturating_sub(1) / ratio * ratio;
                    let hi = pos + chunk.len();
                    let positions = ps.positions.view(0, &[hi - lo, 3])?;
                    positions
                        .write_bytes(bytemuck::cast_slice(&v.positions.flat(lo..hi)))?;
                    Some(PrefillVision { positions, base: lo, images: v.images })
                }
                None => None,
            };
            // Interruptible prefills (e.g. live server) may cancel at any chunk
            // boundary and publish that prefix as a resumable session, so keep
            // the trailing sliding window materialized at every chunk when
            // `stop` is present. Non-interruptible prefills can skip prefix
            // chunks that will be evicted before generation begins.
            let dflash2_tail = self.weights.dflash2.as_ref().map_or(0, |df| {
                if stop.is_some() {
                    chunk.len().min(df.config.sliding_window)
                } else {
                    df.config.sliding_window.saturating_sub(remaining).min(chunk.len())
                }
            });
            let mode = BatchMode::Prefill {
                draw: if remaining == 0 { draw } else { None },
                vision: chunk_vision.as_ref(),
                dflash2_tail,
            };
            let started = std::time::Instant::now();
            #[cfg(target_os = "linux")]
            let ran_ane = if let Some(ane) =
                self.weights.ane_prefill.as_ref().filter(|a| chunk.len() >= a.min_rows)
            {
                self.run_prefill_ane(ctx, state, s, &ps, mode, ane)?;
                let total_secs = started.elapsed().as_secs_f64();
                crate::stats::record(|c| {
                    c.prefill.chunks += 1;
                    c.prefill.ngram_secs += ngram_secs + embed_secs;
                    c.prefill.gpu_secs += total_secs;
                });
                if profile {
                    eprintln!(
                        "profile prefill (ANE) m={}: total {:.2} ms, ngram {:.2} ms, ids/embedding {:.2} ms",
                        chunk.len(),
                        total_secs * 1e3,
                        ngram_secs * 1e3,
                        embed_secs * 1e3
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let ran_ane = false;
            if !ran_ane {
                let encoded = self.encode_batch(ctx, state, s, &ps, mode)?;
                let encoded_at = std::time::Instant::now();
                let pending = encoded.commit()?;
                // The next chunk's rows, while this one runs.
                let next = next.filter(|_| ahead);
                staged_ahead = false;
                let mut ahead_span = None;
                if let (Some(next), Some(w), Some(cap), Some(pst)) =
                    (next, ple_w, &capacity.ple, &state.ple)
                {
                    let from = crate::metal::host_secs();
                    let p = cap.rows_on(next.len(), buffer(k + 1))?;
                    self.stage_ngram(
                        w,
                        &p,
                        next,
                        NgramHasher::advance(pst.hist, chunk),
                    )?;
                    ahead_span = Some((from, crate::metal::host_secs()));
                    staged_ahead = true;
                }
                let completed = pending.wait_retain()?;
                // The span from the commit feedback, which arrives a few tens of
                // microseconds after completion; the request's timings split the
                // chunk's wall time into host, GPU and waiting with it.
                let timing = completed.timing().ok();
                let gpu_secs =
                    timing.map_or(0.0, |t| t.gpu_end_secs - t.gpu_start_secs);
                // What of the staging ahead outlasted the chunk kept the GPU
                // idle: exposed, and not waiting. Without GPU timestamps the
                // whole of it counts as exposed.
                let (ahead_exposed, ahead_hidden) = match ahead_span {
                    Some((from, to)) => {
                        let exposed = match timing {
                            Some(t) => {
                                (to - t.gpu_end_secs.max(from)).clamp(0.0, to - from)
                            }
                            None => to - from,
                        };
                        (exposed, to - from - exposed)
                    }
                    None => (0.0, 0.0),
                };
                let submitted_secs = encoded_at.elapsed().as_secs_f64();
                let encode_secs = (encoded_at - started).as_secs_f64();
                crate::stats::record(|c| {
                    c.prefill.chunks += 1;
                    c.prefill.ngram_secs += ngram_secs + ahead_exposed + embed_secs;
                    c.gather.hidden_secs += ahead_hidden;
                    c.prefill.encode_secs += encode_secs;
                    c.prefill.gpu_secs += gpu_secs;
                    c.prefill.wait_secs +=
                        (submitted_secs - gpu_secs - ahead_exposed).max(0.0);
                });
                if profile {
                    eprintln!(
                        "profile prefill m={}: encode {:.2} ms, gpu {:.2} ms, total {:.2} ms, ngram {:.2} ms exposed, {:.2} ms ahead, ids/embedding {:.2} ms",
                        chunk.len(),
                        encode_secs * 1e3,
                        gpu_secs * 1e3,
                        started.elapsed().as_secs_f64() * 1e3,
                        (ngram_secs + ahead_exposed) * 1e3,
                        ahead_hidden * 1e3,
                        embed_secs * 1e3
                    );
                }
            }
            state.pos += chunk.len();
            if let Some(pst) = &mut state.ple {
                pst.hist = NgramHasher::advance(pst.hist, chunk);
            }
            // The chunk's recurrent kernels wrote the other window buffers.
            state.conv_slot = 1 - state.conv_slot;
            Ok(())
        };
        prefill::with_lookahead(tokens, self.prefill_chunk, &cancelled, feed)
    }

    /// Whether a multi-chunk prefill stages the next chunk's n-gram rows
    /// while the GPU runs the current one (the default). Off, every chunk
    /// stages its rows before its commit, as before the pipeline; the
    /// gathered rows are the same either way (for tests and measurement).
    /// The format of the attention K/V caches of the states and scratch
    /// made from now on (states and scratch made before keep theirs, and
    /// the kernels refuse to mix them).
    pub fn set_kv_format(&mut self, format: KvFormat) {
        self.kv_format = format;
    }

    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    pub fn set_ngram_ahead(&mut self, on: bool) {
        self.ngram_ahead = on;
    }

    // --- prefill ------------------------------------------------------------

    /// Encodes the batched graph for the chunk `ps` at `state.pos` without
    /// committing: every layer over all rows, then the head according to
    /// `mode`. Barriers mark every inter-level data edge so the same code runs
    /// on the serial and the concurrent encoder.
    pub(super) fn encode_batch<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        ps: &PrefillScratch,
        mode: BatchMode<'_>,
    ) -> Result<EncodedPass<'a>> {
        let m = ps.m;
        let pass = self.begin_batched(ctx, m)?;
        ensure!(state.pos + m <= state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pos = state.pos;
        let conv_slot = state.conv_slot;
        let verify = matches!(mode, BatchMode::Verify { .. });
        pass.set_label(if verify { "verify" } else { "prefill" });
        self.set_cache_position(verify.then_some(pos));
        if !verify && m > GATED_PREFILL_ROWS {
            // Under the expert cache every MoE layer waits for its misses,
            // and a long prefill's waits add up to seconds (5.6 s for 4 096
            // rows at 40 GB), past the 4 s after which Metal releases a
            // queue wait and the pass runs on with experts not loaded. Gated,
            // the pass is submitted layer by layer as the misses are read,
            // so the queue never waits. Without the cache there are no
            // waits and nothing changes.
            pass.gate_host_waits();
        }
        if verify {
            ensure!(
                m <= self.verify_max_drafts() + 1,
                "verify batch of {m} rows exceeds {}",
                self.verify_max_drafts() + 1
            );
            #[cfg(target_os = "linux")]
            pass.set_short();
        }
        let spec = if verify { s.spec.as_ref() } else { None };
        let vision = match mode {
            BatchMode::Prefill { vision, .. } => vision,
            BatchMode::Verify { .. } => None,
        };
        // Rotary positions: each row's own 3-axis position for a chunk of a
        // prompt with an image, otherwise the sequence index plus the
        // state's delta (0 for text).
        let rope = match vision {
            Some(v) => v.rope(),
            None => Rope::Delta(state.rope_delta),
        };

        // A paged embedding's rows were staged into `x` with the ids
        // (`PrefillScratch::chunk`).
        if self.weights.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.weights.embed_tokens, &ps.ids, &ps.x)?;
        }
        if let Some(v) = vision {
            // The images' merged rows replace the placeholders' embeddings
            // before the streams are initialised from them (the reference's
            // `masked_scatter` on `inputs_embeds`).
            let overrides = row_overrides(v.images, pos, m, h)?;
            if !overrides.is_empty() {
                pass.level_barrier(&[&ps.x])?;
                override_rows(ctx, &pass, &ps.x, &overrides, h)?;
            }
        }
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let mut gdn_index = 0usize;
        let mut gdn_idx_of = Vec::with_capacity(self.weights.layers.len());
        for lstate in &state.layers {
            if matches!(lstate, LayerState::Gdn { .. }) {
                gdn_idx_of.push(Some(gdn_index));
                gdn_index += 1;
            } else {
                gdn_idx_of.push(None);
            }
        }
        let dflash2_aux = match (&self.weights.dflash2, &s.dflash2, mode) {
            (Some(_), Some(dsc), BatchMode::Verify { .. }) => {
                Some((&dsc.aux_verify, 0usize, m))
            }
            (Some(_), Some(dsc), BatchMode::Prefill { dflash2_tail, .. })
                if dflash2_tail > 0 =>
            {
                Some((&dsc.aux_prefill, m - dflash2_tail, dflash2_tail))
            }
            _ => None,
        };
        let run_batch_layer = |layer_index: usize,
                               capture_gdn: Option<usize>,
                               record_capture: bool,
                               pending_inject: bool,
                               allow_defer_next: bool|
         -> Result<bool> {
            let layer = &self.weights.layers[layer_index];
            let lstate = &state.layers[layer_index];
            let ple = match (&layer.ple, &ps.ple, &state.ple) {
                (Some(w), Some(p), Some(pst)) => Some((w.as_ref(), p, pst)),
                _ => None,
            };
            let capture = if record_capture {
                match (spec, lstate, capture_gdn) {
                    (Some(sp), LayerState::Gdn { .. }, Some(gi)) => {
                        #[cfg(target_os = "linux")]
                        let replay_mode = !sp.state_before.is_empty();
                        #[cfg(not(target_os = "linux"))]
                        let replay_mode = false;
                        let mid = (m > 1 && !replay_mode)
                            .then(|| {
                                sp.mid[gi].view(
                                    0,
                                    &[
                                        m - 1,
                                        cfg.linear_num_value_heads,
                                        GDN_HEAD_DIM,
                                        GDN_HEAD_DIM,
                                    ],
                                )
                            })
                            .transpose()?;
                        #[cfg(target_os = "linux")]
                        let state_before = (m > 1 && replay_mode)
                            .then(|| {
                                Ok::<_, anyhow::Error>((
                                    sp.state_before[gi].clone(),
                                    sp.gdn_gates[gi]
                                        .view(0, &[m, 2, cfg.linear_num_value_heads])?,
                                ))
                            })
                            .transpose()?;
                        Some(Capture {
                            mid,
                            #[cfg(target_os = "linux")]
                            state_before,
                            conv_in: prefix_rows(&sp.conv_in[gi], m)?,
                            ple_conv_in: sp
                                .ple_conv_in
                                .as_ref()
                                .map(|t| prefix_rows(t, m))
                                .transpose()?,
                        })
                    }
                    (Some(sp), LayerState::Attn { .. }, _) => Some(Capture {
                        mid: None,
                        #[cfg(target_os = "linux")]
                        state_before: None,
                        conv_in: prefix_rows(&sp.conv_in[0], 0)?,
                        ple_conv_in: sp
                            .ple_conv_in
                            .as_ref()
                            .map(|t| prefix_rows(t, m))
                            .transpose()?,
                    }),
                    _ => None,
                }
            } else {
                None
            };
            let is_hc_mean_tap = dflash2_aux.is_some()
                && self.weights.dflash2.as_ref().is_some_and(|df| {
                    df.config.tap_index_at_layer_exit(layer_index).is_some()
                });
            let defer_inject = allow_defer_next
                && layer_index + 1 < self.weights.layers.len()
                && self.weights.layers[layer_index + 1].ple.is_none()
                && s.expert_log.is_none()
                && s.trunk_log.is_none()
                && !is_hc_mean_tap;
            let next_pending = self.block_batched(
                ctx,
                &pass,
                layer_index,
                layer,
                lstate,
                &ps.hyper,
                pos,
                conv_slot,
                s,
                ps,
                ple,
                capture.as_ref(),
                rope,
                pending_inject,
                defer_inject,
                dflash2_aux,
            )?;
            if !defer_inject {
                // Keep this layer's routing (and, enabled, the predictions from
                // its gate input) before the next layer overwrites both.
                self.encode_routing_log(
                    ctx,
                    &pass,
                    s,
                    layer_index,
                    &ps.hc.mixed,
                    &ps.hyper,
                    &ps.moe.indices,
                    pos,
                    m,
                    false,
                )?;
                self.encode_trunk_log(ctx, &pass, s, ps, layer_index, pos)?;
            }
            Ok(next_pending)
        };

        let mut pending_inject = false;
        let num_layers = self.weights.layers.len();
        if let Some(sidecar) =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let lp = ps.loop_prefill.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_prefill scratch missing for looped batch")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;
            // Pre-core [0..cs)
            for (lid, &gdn_i) in gdn_idx_of[..cs].iter().enumerate() {
                pending_inject =
                    run_batch_layer(lid, gdn_i, true, pending_inject, lid + 1 < cs)?;
            }
            copy_words(ctx, &pass, &ps.hyper, &lp.anchor_h)?;
            pass.level_barrier(&[&lp.anchor_h, &ps.hyper])?;
            sidecar.snapshot_pre_prefill(ctx, &pass, &state.layers, lp)?;

            // Core Pass 0 (commit_p1 permanent KV / GDN state)
            for (off, &gdn_i) in gdn_idx_of[cs..ce].iter().enumerate() {
                let lid = cs + off;
                pending_inject =
                    run_batch_layer(lid, gdn_i, true, pending_inject, lid + 1 < ce)?;
            }
            sidecar.barrier_core_state(&pass, &state.layers, 1 - conv_slot, true)?;
            sidecar.snapshot_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos,
                m,
                ratio,
                lp,
            )?;
            copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
            if sidecar.adaptive {
                copy_words(ctx, &pass, &ps.hyper, &lp.out_h)?;
                loop_hc_syndrome(ctx, &pass, &ps.hyper, &lp.syn1, m, h, g)?;
                pass.level_barrier(&[&lp.s_prev, &lp.out_h, &lp.syn1, &ps.hyper])?;
            } else {
                pass.level_barrier(&[&lp.s_prev, &ps.hyper])?;
            }

            // Extra core passes p = 1..T
            let extra = sidecar.num_passes - 1;
            let work = lp.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_prefill(ctx, &pass, &state.layers, lp)?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &lp.anchor_h,
                    &lp.s_prev,
                    &ps.hyper,
                    &work,
                    m,
                    true,
                )?;
                for lid in cs..ce {
                    if sidecar.has_mixer(lid) {
                        sidecar.apply_mixer(
                            ctx, &pass, pass_idx, lid, &ps.hyper, &lp.s_prev, &work, m,
                            true,
                        )?;
                    }
                    let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                    pending_inject =
                        run_batch_layer(lid, None, false, pending_inject, allow_defer)?;
                }
                sidecar.barrier_core_state(
                    &pass,
                    &state.layers,
                    1 - conv_slot,
                    true,
                )?;
                if sidecar.adaptive {
                    if pass_idx == 0 {
                        copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
                        loop_hc_syndrome(ctx, &pass, &ps.hyper, &lp.syn2, m, h, g)?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &lp.out_h,
                            &ps.hyper,
                            &lp.syn1,
                            &lp.syn1,
                            m,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &lp.s_prev, &lp.syn2, &lp.out_h, &ps.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ps.hyper,
                            &lp.out_h,
                            &lp.syn1,
                            &lp.syn2,
                            m,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[&ps.hyper, &lp.out_h])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
                    pass.level_barrier(&[&lp.s_prev, &ps.hyper])?;
                }
            }
            sidecar.restore_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos,
                m,
                ratio,
                lp,
            )?;

            // Coda [ce..num_layers)
            for (off, &gdn_i) in gdn_idx_of[ce..num_layers].iter().enumerate() {
                let lid = ce + off;
                pending_inject = run_batch_layer(
                    lid,
                    gdn_i,
                    true,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        } else {
            for (lid, &gdn_i) in gdn_idx_of[..num_layers].iter().enumerate() {
                pending_inject = run_batch_layer(
                    lid,
                    gdn_i,
                    true,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        }

        match mode {
            BatchMode::Prefill { draw, vision, dflash2_tail } => {
                self.encode_hidden_log(ctx, &pass, s, ps, pos)?;
                if let Some(draw) = draw {
                    // Only the last prompt token feeds decoding: pull its stream
                    // row into the single-token scratch and reuse the decode
                    // head path.
                    gather_row_bf16(ctx, &pass, &ps.hyper, &s.hyper, m - 1)?;
                    pass.level_barrier(&[&s.hyper])?;
                    self.hc_read_decode(ctx, &pass, &self.weights.final_mixer, s)?;
                    linear_gemv(
                        ctx,
                        &pass,
                        &self.weights.lm_head,
                        &s.hc.mixed,
                        &s.logits,
                    )?;
                    pass.level_barrier(&[&s.logits])?;
                    // Slot 0 by convention: the pipelined loop's first decode step
                    // consumes the prefill token from this slot.
                    let out = s.next_token.view(0, &[1])?;
                    sample_f32(
                        ctx,
                        &pass,
                        &s.logits,
                        &s.sampler,
                        draw.params,
                        draw.step,
                        &out,
                    )?;
                    pass.level_barrier(&[&s.next_token])?;
                }
                if let (Some(mtp), Some(mst)) = (&self.weights.mtp, &state.mtp) {
                    let images = vision.map_or(&[][..], |v| v.images);
                    self.mtp_catch_up(ctx, &pass, mtp, mst, pos, s, ps, rope, images)?;
                }
                if dflash2_tail > 0
                    && let (Some(df), Some(dst), Some(dsc)) =
                        (&self.weights.dflash2, &state.dflash2, &s.dflash2)
                {
                    let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                    pass.level_barrier(&[&dsc.aux_prefill, &s.dequant])?;
                    df.materialize_ctx(
                        ctx,
                        &pass,
                        dst,
                        dsc,
                        &dsc.aux_prefill,
                        tail,
                        Arg::Const(tail),
                        pos + m - tail,
                        0,
                        &s.dequant,
                    )?;
                }
            }
            BatchMode::Verify { params, step0 } => {
                let sp = s.spec.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("verify pass without spec scratch")
                })?;
                self.hc_read_batched(
                    ctx,
                    &pass,
                    &self.weights.final_mixer,
                    &ps.hyper,
                    s,
                    ps,
                )?;
                let logits = prefix_rows(&sp.logits, m)?;
                project_mat(
                    ctx,
                    &pass,
                    &ps.hc.mixed,
                    &self.weights.lm_head,
                    &logits,
                    &s.dequant,
                )?;
                pass.level_barrier(&[&logits])?;
                VerifySampling {
                    logits: &logits,
                    tokens: &ps.ids,
                    draws: &sp.verify_tokens,
                    sampler: &s.sampler,
                    params,
                    step0,
                    rows: m,
                    use_spec: true,
                    barriers: VerifyBarriers::AfterEachLevel,
                }
                .encode(ctx, &pass, |j| sp.dists.slot(j))?;
            }
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    /// Prefill chunk execution offloading GDN/Attention dense projections and
    /// shared-expert SwiGLU FFNs onto Linux `accel/ane`, chaining Borealis <->
    /// ANE in-kernel via `dma-buf` + `SYNC_FD` fences through `PendingRing`.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        ps: &PrefillScratch,
        mode: BatchMode<'_>,
        ane: &super::ane_prefill::Qwen4AnePrefill,
    ) -> Result<()> {
        let m = ps.m;
        ensure!(state.pos + m <= state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pos = state.pos;
        let conv_slot = state.conv_slot;
        let (draw, vision, dflash2_tail) = match mode {
            BatchMode::Prefill { draw, vision, dflash2_tail } => {
                (draw, vision, dflash2_tail)
            }
            BatchMode::Verify { .. } => {
                anyhow::bail!("run_prefill_ane called with BatchMode::Verify")
            }
        };
        let rope = match vision {
            Some(v) => v.rope(),
            None => Rope::Delta(state.rope_delta),
        };
        self.set_cache_position(None);

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = self.begin_batched(ctx, m)?;
        pass.set_label("prefill");

        if self.weights.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.weights.embed_tokens, &ps.ids, &ps.x)?;
        }
        if let Some(v) = vision {
            let overrides = row_overrides(v.images, pos, m, h)?;
            if !overrides.is_empty() {
                pass.level_barrier(&[&ps.x])?;
                override_rows(ctx, &pass, &ps.x, &overrides, h)?;
            }
        }
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let run_ane_layer = |mut pass: ComputePass<'a>,
                             ring: &mut crate::ane_ffn::PendingRing<'a>,
                             layer_index: usize,
                             mut pending_inject: bool,
                             allow_defer_next: bool|
         -> Result<(ComputePass<'a>, bool)> {
            let layer = &self.weights.layers[layer_index];
            let lstate = &state.layers[layer_index];
            let ple = match (&layer.ple, &ps.ple, &state.ple) {
                (Some(w), Some(p), Some(pst)) => Some((w.as_ref(), p, pst)),
                _ => None,
            };
            if let Some((w, p, pst)) = ple {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                }
                self.ple_batched(
                    ctx, &pass, w, p, pst, conv_slot, &ps.hyper, s, ps, None,
                )?;
            }

            self.hc_read_batched_after(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                s,
                ps,
                pending_inject,
            )?;
            if dflash2_tail > 0
                && let (Some(df), Some(dsc)) = (&self.weights.dflash2, &s.dflash2)
                && let Some(tap) = df.config.tap_index_at_layer_entry(layer_index)
            {
                let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                let skip = m - tail;
                crate::kernels::dflash2::pack_aux_bf16(
                    ctx,
                    &pass,
                    &ps.hc.mixed,
                    &dsc.aux_prefill,
                    h,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    tail,
                )?;
            }
            match (&layer.mixer, lstate) {
                (Mixer::Gdn(w), LayerState::Gdn { state: gdn_st, conv_windows }) => {
                    if ane.has_mixer_in(layer_index) {
                        let qkv_w = cfg.gdn_conv_channels();
                        let z_w =
                            cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                        let h = cfg.hidden_size;
                        pass = ane.run_mixer_in(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.hc.mixed,
                            m,
                            &[(&ps.qkv, 0, qkv_w), (&ps.z, qkv_w, z_w)],
                            |p| {
                                project_mat(
                                    ctx,
                                    p,
                                    &ps.hc.mixed,
                                    &w.in_proj_a,
                                    &ps.a,
                                    &s.dequant,
                                )?;
                                project_mat(
                                    ctx,
                                    p,
                                    &ps.hc.mixed,
                                    &w.in_proj_b,
                                    &ps.b,
                                    &s.dequant,
                                )
                            },
                            |p, row_start, row_count| {
                                let x_sl =
                                    ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                                let qkv_sl = ps
                                    .qkv
                                    .view(row_start * qkv_w, &[row_count, qkv_w])?;
                                let z_sl =
                                    ps.z.view(row_start * z_w, &[row_count, z_w])?;
                                project_mat(
                                    ctx,
                                    p,
                                    &x_sl,
                                    &w.in_proj_qkv,
                                    &qkv_sl,
                                    &s.dequant,
                                )?;
                                project_mat(
                                    ctx,
                                    p,
                                    &x_sl,
                                    &w.in_proj_z,
                                    &z_sl,
                                    &s.dequant,
                                )
                            },
                        )?;
                    } else {
                        project_stack_or_slices(
                            ctx,
                            &pass,
                            &ps.hc.mixed,
                            &w.in_proj,
                            &ps.stack,
                            [
                                (&w.in_proj_qkv, &ps.qkv),
                                (&w.in_proj_z, &ps.z),
                                (&w.in_proj_a, &ps.a),
                                (&w.in_proj_b, &ps.b),
                            ],
                            &s.dequant,
                        )?;
                        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;
                    }
                    self.gdn_batched_core(
                        ctx,
                        &pass,
                        w,
                        ps,
                        gdn_st,
                        conv_windows,
                        conv_slot,
                        None,
                    )?;
                    if ane.has_mixer_out(layer_index) {
                        let gdn_inner =
                            cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                        let h = cfg.hidden_size;
                        pass = ane.run_mixer_out(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.gdn_gated,
                            &ps.branch_out,
                            m,
                            |p, row_start, row_count| {
                                let x_sl = ps.gdn_gated.view(
                                    row_start * gdn_inner,
                                    &[row_count, gdn_inner],
                                )?;
                                let out_sl = ps
                                    .branch_out
                                    .view(row_start * h, &[row_count, h])?;
                                project_mat(
                                    ctx,
                                    p,
                                    &x_sl,
                                    &w.out_proj,
                                    &out_sl,
                                    &s.dequant,
                                )
                            },
                        )?;
                    } else {
                        project_mat(
                            ctx,
                            &pass,
                            &ps.gdn_gated,
                            &w.out_proj,
                            &ps.branch_out,
                            &s.dequant,
                        )?;
                        pass.level_barrier(&[&ps.branch_out])?;
                    }
                }
                (
                    Mixer::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    if ane.has_mixer_in(layer_index) {
                        let qg_w = 2 * cfg.num_attention_heads * cfg.head_dim;
                        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
                        let h = cfg.hidden_size;
                        pass = ane.run_mixer_in(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.hc.mixed,
                            m,
                            &[
                                (&ps.qg, 0, qg_w),
                                (&ps.k_new, qg_w, kv_w),
                                (&ps.v_new, qg_w + kv_w, kv_w),
                            ],
                            |p| {
                                project_mat(
                                    ctx,
                                    p,
                                    &ps.hc.mixed,
                                    &w.indexer.qk_proj,
                                    &ps.idx_qk,
                                    &s.dequant,
                                )
                            },
                            |p, row_start, row_count| {
                                let x_sl =
                                    ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                                let qg_sl =
                                    ps.qg.view(row_start * qg_w, &[row_count, qg_w])?;
                                let k_sl = ps
                                    .k_new
                                    .view(row_start * kv_w, &[row_count, kv_w])?;
                                let v_sl = ps
                                    .v_new
                                    .view(row_start * kv_w, &[row_count, kv_w])?;
                                project_mat(
                                    ctx, p, &x_sl, &w.q_proj, &qg_sl, &s.dequant,
                                )?;
                                project_mat(
                                    ctx, p, &x_sl, &w.k_proj, &k_sl, &s.dequant,
                                )?;
                                project_mat(ctx, p, &x_sl, &w.v_proj, &v_sl, &s.dequant)
                            },
                        )?;
                    } else {
                        let grouped = crate::moe_ffn::gguf_project_sets(
                            ctx,
                            &pass,
                            &ps.hc.mixed,
                            &[
                                (&w.q_proj, &ps.qg),
                                (&w.k_proj, &ps.k_new),
                                (&w.v_proj, &ps.v_new),
                                (&w.indexer.qk_proj, &ps.idx_qk),
                            ],
                        )?;
                        if !grouped {
                            project_stack_or_slices(
                                ctx,
                                &pass,
                                &ps.hc.mixed,
                                &w.qkv_proj,
                                &ps.stack,
                                [
                                    (&w.q_proj, &ps.qg),
                                    (&w.k_proj, &ps.k_new),
                                    (&w.v_proj, &ps.v_new),
                                ],
                                &s.dequant,
                            )?;
                            project_mat(
                                ctx,
                                &pass,
                                &ps.hc.mixed,
                                &w.indexer.qk_proj,
                                &ps.idx_qk,
                                &s.dequant,
                            )?;
                        }
                        pass.level_barrier(&[
                            &ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk,
                        ])?;
                    }
                    self.attn_batched_core(
                        ctx,
                        &pass,
                        w,
                        ps,
                        k_cache,
                        v_cache,
                        idx_keys,
                        blk_keys,
                        AttnPos::host(pos),
                        cfg.rope_parameters.rope_theta,
                        rope,
                    )?;
                    if ane.has_mixer_out(layer_index) {
                        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
                        let h = cfg.hidden_size;
                        pass = ane.run_mixer_out(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.attn_gated,
                            &ps.branch_out,
                            m,
                            |p, row_start, row_count| {
                                let x_sl = ps
                                    .attn_gated
                                    .view(row_start * attn_hq, &[row_count, attn_hq])?;
                                let out_sl = ps
                                    .branch_out
                                    .view(row_start * h, &[row_count, h])?;
                                project_mat(
                                    ctx, p, &x_sl, &w.o_proj, &out_sl, &s.dequant,
                                )
                            },
                        )?;
                    } else {
                        project_mat(
                            ctx,
                            &pass,
                            &ps.attn_gated,
                            &w.o_proj,
                            &ps.branch_out,
                            &s.dequant,
                        )?;
                        pass.level_barrier(&[&ps.branch_out])?;
                    }
                }
                _ => anyhow::bail!("layer/state kind mismatch"),
            }
            self.hc_read_batched_after(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                s,
                ps,
                true,
            )?;
            let moe_io = PrefillMoeIo {
                x: &ps.hc.mixed,
                out: &ps.branch_out,
                stack: &ps.stack,
                mlp_gate: &ps.mlp_gate,
                mlp_up: &ps.mlp_up,
                mlp_act: &ps.mlp_act,
                dequant: &s.dequant,
                hc_inject: None,
            };
            if ane.has_shared_ffn(layer_index) && layer.ffn.expert_gate.gguf().is_some()
            {
                let (next_pass, shared_state) = ane.kick_shared_ffn(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m),
                    layer_index,
                    &ps.hc.mixed,
                    m,
                )?;
                let shared_state_cell = std::cell::RefCell::new(shared_state);
                let ring_cell = std::cell::RefCell::new(ring);
                pass = crate::moe_ffn::prefill_moe_ane_shared(
                    ctx,
                    next_pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io,
                    &ps.moe,
                    |p, shared_out| {
                        ane.advance_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.hc.mixed,
                            shared_out,
                            m,
                            &mut shared_state_cell.borrow_mut(),
                        )
                    },
                    |p, shared_out| {
                        ane.finish_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.hc.mixed,
                            shared_out,
                            m,
                            &mut shared_state_cell.borrow_mut(),
                        )
                    },
                )?;
            } else {
                prefill_moe(ctx, &pass, &moe_dims(cfg), &layer.ffn, &moe_io, &ps.moe)?;
            }
            pass.level_barrier(&[&ps.branch_out])?;
            self.encode_read_check(
                ctx,
                &pass,
                s,
                layer_index,
                &ps.hyper,
                pos,
                ps.m,
                false,
            )?;
            let hc_mean_tap = (dflash2_tail > 0)
                .then(|| {
                    self.weights
                        .dflash2
                        .as_ref()
                        .and_then(|df| df.config.tap_index_at_layer_exit(layer_index))
                })
                .flatten();
            let defer_inject = allow_defer_next
                && layer_index + 1 < self.weights.layers.len()
                && self.weights.layers[layer_index + 1].ple.is_none()
                && s.expert_log.is_none()
                && s.trunk_log.is_none()
                && hc_mean_tap.is_none();
            if defer_inject {
                Ok((pass, true))
            } else {
                hc_inject_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &ps.branch_out,
                    &ps.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&ps.hyper])?;
                if let (Some(tap), Some(df), Some(dsc)) =
                    (hc_mean_tap, &self.weights.dflash2, &s.dflash2)
                {
                    let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                    let skip = m - tail;
                    crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                        ctx,
                        &pass,
                        &ps.hyper,
                        &dsc.aux_prefill,
                        h,
                        g,
                        df.config.target_layer_ids.len(),
                        tap,
                        skip,
                        tail,
                    )?;
                    pass.level_barrier(&[&dsc.aux_prefill])?;
                }
                self.encode_routing_log(
                    ctx,
                    &pass,
                    s,
                    layer_index,
                    &ps.hc.mixed,
                    &ps.hyper,
                    &ps.moe.indices,
                    pos,
                    m,
                    false,
                )?;
                self.encode_trunk_log(ctx, &pass, s, ps, layer_index, pos)?;
                Ok((pass, false))
            }
        };

        let mut pending_inject = false;
        let num_layers = self.weights.layers.len();
        if let Some(sidecar) =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let lp = ps.loop_prefill.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_prefill scratch missing for looped ANE prefill")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;
            // Pre-core [0..cs)
            for lid in 0..cs {
                (pass, pending_inject) =
                    run_ane_layer(pass, &mut ring, lid, pending_inject, lid + 1 < cs)?;
            }
            copy_words(ctx, &pass, &ps.hyper, &lp.anchor_h)?;
            pass.level_barrier(&[&lp.anchor_h, &ps.hyper])?;
            sidecar.snapshot_pre_prefill(ctx, &pass, &state.layers, lp)?;

            // Core Pass 0 (commit_p1 permanent KV / GDN state)
            for lid in cs..ce {
                (pass, pending_inject) =
                    run_ane_layer(pass, &mut ring, lid, pending_inject, lid + 1 < ce)?;
            }
            sidecar.barrier_core_state(&pass, &state.layers, 1 - conv_slot, true)?;
            sidecar.snapshot_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos,
                m,
                ratio,
                lp,
            )?;
            copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
            if sidecar.adaptive {
                copy_words(ctx, &pass, &ps.hyper, &lp.out_h)?;
                loop_hc_syndrome(ctx, &pass, &ps.hyper, &lp.syn1, m, h, g)?;
                pass.level_barrier(&[&lp.s_prev, &lp.out_h, &lp.syn1, &ps.hyper])?;
            } else {
                pass.level_barrier(&[&lp.s_prev, &ps.hyper])?;
            }

            // Extra core passes p = 1..T
            let extra = sidecar.num_passes - 1;
            let work = lp.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_prefill(ctx, &pass, &state.layers, lp)?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &lp.anchor_h,
                    &lp.s_prev,
                    &ps.hyper,
                    &work,
                    m,
                    true,
                )?;
                for lid in cs..ce {
                    if sidecar.has_mixer(lid) {
                        sidecar.apply_mixer(
                            ctx, &pass, pass_idx, lid, &ps.hyper, &lp.s_prev, &work, m,
                            true,
                        )?;
                    }
                    let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                    (pass, pending_inject) = run_ane_layer(
                        pass,
                        &mut ring,
                        lid,
                        pending_inject,
                        allow_defer,
                    )?;
                }
                sidecar.barrier_core_state(
                    &pass,
                    &state.layers,
                    1 - conv_slot,
                    true,
                )?;
                if sidecar.adaptive {
                    if pass_idx == 0 {
                        copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
                        loop_hc_syndrome(ctx, &pass, &ps.hyper, &lp.syn2, m, h, g)?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &lp.out_h,
                            &ps.hyper,
                            &lp.syn1,
                            &lp.syn1,
                            m,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &lp.s_prev, &lp.syn2, &lp.out_h, &ps.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ps.hyper,
                            &lp.out_h,
                            &lp.syn1,
                            &lp.syn2,
                            m,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[&ps.hyper, &lp.out_h])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
                    pass.level_barrier(&[&lp.s_prev, &ps.hyper])?;
                }
            }
            sidecar.restore_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos,
                m,
                ratio,
                lp,
            )?;

            // Coda [ce..num_layers)
            for lid in ce..num_layers {
                (pass, pending_inject) = run_ane_layer(
                    pass,
                    &mut ring,
                    lid,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        } else {
            for lid in 0..num_layers {
                (pass, pending_inject) = run_ane_layer(
                    pass,
                    &mut ring,
                    lid,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        }

        self.encode_hidden_log(ctx, &pass, s, ps, pos)?;
        if let Some(draw) = draw {
            gather_row_bf16(ctx, &pass, &ps.hyper, &s.hyper, m - 1)?;
            pass.level_barrier(&[&s.hyper])?;
            self.hc_read_decode(ctx, &pass, &self.weights.final_mixer, s)?;
            linear_gemv(ctx, &pass, &self.weights.lm_head, &s.hc.mixed, &s.logits)?;
            pass.level_barrier(&[&s.logits])?;
            let out = s.next_token.view(0, &[1])?;
            sample_f32(
                ctx,
                &pass,
                &s.logits,
                &s.sampler,
                draw.params,
                draw.step,
                &out,
            )?;
            pass.level_barrier(&[&s.next_token])?;
        }
        if let (Some(mtp), Some(mst)) = (&self.weights.mtp, &state.mtp) {
            let images = vision.map_or(&[][..], |v| v.images);
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos, s, ps, rope, images)?;
        }
        if dflash2_tail > 0
            && let (Some(df), Some(dst), Some(dsc)) =
                (&self.weights.dflash2, &state.dflash2, &s.dflash2)
        {
            let tail = dflash2_tail.min(df.config.sliding_window).min(m);
            pass.level_barrier(&[&dsc.aux_prefill, &s.dequant])?;
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                &dsc.aux_prefill,
                tail,
                Arg::Const(tail),
                pos + m - tail,
                0,
                &s.dequant,
            )?;
        }
        // Confirm all in-flight ANE completion fences before submitting the
        // final pass that depends on the last layer's ANE output semaphore so
        // an ANE timeout cannot fault the Vulkan queue watcher.
        ring.drain()?;
        s.sync.signal_done(&pass)?;
        pass.commit_wait()?;
        Ok(())
    }

    /// 2-microbatch (`A`/`B`) GPU<->ANE pipelined prefill path (disable via
    /// `LILY_ANE_PIPELINE=0`): drives microbatch `A` (`pos..pos+m_a`) and
    /// microbatch `B` (`pos+m_a..pos+m_a+m_b`) through each layer in causal
    /// order so ANE dense projections (`mixer_in`, `mixer_out`, `shared_ffn`)
    /// overlap GPU GDN/Attention and routed MoE across all four stages:
    ///
    /// - Stage 1: GPU `GDN/Attn_core(A)` overlaps ANE `mixer_in(B)`
    /// - Stage 2: GPU `GDN/Attn_core(B)` overlaps ANE `mixer_out(A)`
    /// - Stage 3: GPU `MoE(A)` overlaps ANE `mixer_out(B)` + `shared_ffn(A)`
    /// - Stage 4: GPU `MoE(B)` overlaps ANE `shared_ffn(B)` + next-layer
    ///   `mixer_in(A)`
    ///
    /// GDN conv windows bridge `A -> B` through `pipe.mid_conv_window` so
    /// `conv_windows[conv_slot]` stays read-only across looped `commit_p1`
    /// passes and `conv_windows[1 - conv_slot]` holds the exact post-`(A+B)`
    /// window.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_ane_pipelined<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        ps_a: &PrefillScratch,
        ps_b: &PrefillScratch,
        pipe: &PrefillPipelineScratch,
        draw: Option<Draw<'_>>,
        ane: &super::ane_prefill::Qwen4AnePrefill,
    ) -> Result<()> {
        let (m_a, m_b) = (ps_a.m, ps_b.m);
        let m_max = m_a.max(m_b);
        let m_total = m_a + m_b;
        ensure!(
            state.pos + m_total <= state.capacity,
            "sequence full ({})",
            state.capacity
        );
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let qkv_w = cfg.gdn_conv_channels();
        let gdn_inner = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let qg_w = 2 * cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
        let pos_a = state.pos;
        let pos_b = state.pos + m_a;
        let conv_slot = state.conv_slot;
        let rope = Rope::Delta(state.rope_delta);
        let mid_conv = &pipe.mid_conv_window;
        let total_moe_stages: usize =
            if crate::kernels::qwen_gguf::use_g16_kernels(ctx) { 3 } else { 2 };
        self.set_cache_position(None);

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = self.begin_batched(ctx, m_max)?;
        pass.set_label("prefill_ane_pipe");

        // Embedding + 4-stream HC broadcast for A then B (sharing `ps.x` when
        // embeddings are resident in GPU weights).
        if self.weights.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.weights.embed_tokens, &ps_a.ids, &ps_a.x)?;
            pass.level_barrier(&[&ps_a.x])?;
        }
        hc_broadcast_bf16(ctx, &pass, &ps_a.x, &ps_a.hyper, h, g)?;
        pass.level_barrier(&[&ps_a.hyper, &ps_a.x])?;
        if self.weights.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.weights.embed_tokens, &ps_b.ids, &ps_b.x)?;
            pass.level_barrier(&[&ps_b.x])?;
        }
        hc_broadcast_bf16(ctx, &pass, &ps_b.x, &ps_b.hyper, h, g)?;
        pass.level_barrier(&[&ps_b.hyper])?;

        struct PipeCarry {
            pending_inject_a: bool,
            pending_inject_b: bool,
            prefetched_mixer_in_a: Option<(usize, super::ane_prefill::AneProjState)>,
        }

        let sidecar_opt =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1);
        let lp_a_opt = ps_a.loop_prefill.as_ref();
        let lp_b_opt = pipe.loop_pipe.as_ref().map(|lp| lp.rows(m_b)).transpose()?;

        let run_gpu_mixer_in = |pass: &ComputePass<'a>,
                                layer: &LayerWeights,
                                ps: &PrefillScratch|
         -> Result<()> {
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    project_stack_or_slices(
                        ctx,
                        pass,
                        &ps.hc.mixed,
                        &w.in_proj,
                        &ps.stack,
                        [
                            (&w.in_proj_qkv, &ps.qkv),
                            (&w.in_proj_z, &ps.z),
                            (&w.in_proj_a, &ps.a),
                            (&w.in_proj_b, &ps.b),
                        ],
                        &s.dequant,
                    )?;
                    pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])
                }
                Mixer::Attn(w) => {
                    let grouped = crate::moe_ffn::gguf_project_sets(
                        ctx,
                        pass,
                        &ps.hc.mixed,
                        &[
                            (&w.q_proj, &ps.qg),
                            (&w.k_proj, &ps.k_new),
                            (&w.v_proj, &ps.v_new),
                            (&w.indexer.qk_proj, &ps.idx_qk),
                        ],
                    )?;
                    if !grouped {
                        project_stack_or_slices(
                            ctx,
                            pass,
                            &ps.hc.mixed,
                            &w.qkv_proj,
                            &ps.stack,
                            [
                                (&w.q_proj, &ps.qg),
                                (&w.k_proj, &ps.k_new),
                                (&w.v_proj, &ps.v_new),
                            ],
                            &s.dequant,
                        )?;
                        project_mat(
                            ctx,
                            pass,
                            &ps.hc.mixed,
                            &w.indexer.qk_proj,
                            &ps.idx_qk,
                            &s.dequant,
                        )?;
                    }
                    pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])
                }
            }
        };

        let run_gpu_mixer_out = |pass: &ComputePass<'a>,
                                 layer: &LayerWeights,
                                 ps: &PrefillScratch|
         -> Result<()> {
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    project_mat(
                        ctx,
                        pass,
                        &ps.gdn_gated,
                        &w.out_proj,
                        &ps.branch_out,
                        &s.dequant,
                    )?;
                }
                Mixer::Attn(w) => {
                    project_mat(
                        ctx,
                        pass,
                        &ps.attn_gated,
                        &w.o_proj,
                        &ps.branch_out,
                        &s.dequant,
                    )?;
                }
            }
            pass.level_barrier(&[&ps.branch_out])
        };

        let prep_attn_read = |pass: &ComputePass<'a>,
                              lid: usize,
                              ps: &PrefillScratch,
                              mut pending_inject: bool,
                              mixer_pass_idx: Option<usize>,
                              is_b: bool|
         -> Result<()> {
            let layer = &self.weights.layers[lid];
            if let (Some(sc), Some(pi)) = (sidecar_opt, mixer_pass_idx)
                && sc.has_mixer(lid)
            {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                }
                let lp_a = lp_a_opt.ok_or_else(|| {
                    anyhow::anyhow!("loop_prefill scratch missing for CrossPassMixer")
                })?;
                let s_prev = if is_b {
                    &lp_b_opt
                        .as_ref()
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "loop_pipe scratch missing for CrossPassMixer"
                            )
                        })?
                        .s_prev
                } else {
                    &lp_a.s_prev
                };
                let work = lp_a.work_bufs();
                sc.apply_mixer(
                    ctx, pass, pi, lid, &ps.hyper, s_prev, &work, ps.m, true,
                )?;
            }
            if let (Some(w), Some(p), Some(pst)) = (&layer.ple, &ps.ple, &state.ple) {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                }
                let mid_ple = pipe.mid_ple_conv_window.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("mid_ple_conv_window missing for pipelined PLE")
                })?;
                let (ple_in, ple_out) = if is_b {
                    (mid_ple, &pst.conv_windows[1 - conv_slot])
                } else {
                    (&pst.conv_windows[conv_slot], mid_ple)
                };
                self.ple_batched_with_conv(
                    ctx, pass, w, p, ple_in, ple_out, &ps.hyper, s, ps, None,
                )?;
            }
            self.hc_read_batched_after(
                ctx,
                pass,
                &layer.attn_hc,
                &ps.hyper,
                s,
                ps,
                pending_inject,
            )?;
            Ok(())
        };

        let finish_mixer_in_mb = |pass: ComputePass<'a>,
                                  ring: &mut crate::ane_ffn::PendingRing<'a>,
                                  lid: usize,
                                  ps: &PrefillScratch,
                                  st: &mut super::ane_prefill::AneProjState|
         -> Result<ComputePass<'a>> {
            let layer = &self.weights.layers[lid];
            match &layer.mixer {
                Mixer::Gdn(w) => ane.finish_mixer_in_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    lid,
                    &ps.hc.mixed,
                    ps.m,
                    &[(&ps.qkv, 0, qkv_w), (&ps.z, qkv_w, gdn_inner)],
                    st,
                    |p| {
                        project_mat(
                            ctx,
                            p,
                            &ps.hc.mixed,
                            &w.in_proj_a,
                            &ps.a,
                            &s.dequant,
                        )?;
                        project_mat(
                            ctx,
                            p,
                            &ps.hc.mixed,
                            &w.in_proj_b,
                            &ps.b,
                            &s.dequant,
                        )
                    },
                    |p, row_start, row_count| {
                        let x_sl = ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                        let qkv_sl =
                            ps.qkv.view(row_start * qkv_w, &[row_count, qkv_w])?;
                        let z_sl =
                            ps.z.view(row_start * gdn_inner, &[row_count, gdn_inner])?;
                        project_mat(
                            ctx,
                            p,
                            &x_sl,
                            &w.in_proj_qkv,
                            &qkv_sl,
                            &s.dequant,
                        )?;
                        project_mat(ctx, p, &x_sl, &w.in_proj_z, &z_sl, &s.dequant)
                    },
                ),
                Mixer::Attn(w) => ane.finish_mixer_in_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    lid,
                    &ps.hc.mixed,
                    ps.m,
                    &[
                        (&ps.qg, 0, qg_w),
                        (&ps.k_new, qg_w, kv_w),
                        (&ps.v_new, qg_w + kv_w, kv_w),
                    ],
                    st,
                    |p| {
                        project_mat(
                            ctx,
                            p,
                            &ps.hc.mixed,
                            &w.indexer.qk_proj,
                            &ps.idx_qk,
                            &s.dequant,
                        )
                    },
                    |p, row_start, row_count| {
                        let x_sl = ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                        let qg_sl = ps.qg.view(row_start * qg_w, &[row_count, qg_w])?;
                        let k_sl =
                            ps.k_new.view(row_start * kv_w, &[row_count, kv_w])?;
                        let v_sl =
                            ps.v_new.view(row_start * kv_w, &[row_count, kv_w])?;
                        project_mat(ctx, p, &x_sl, &w.q_proj, &qg_sl, &s.dequant)?;
                        project_mat(ctx, p, &x_sl, &w.k_proj, &k_sl, &s.dequant)?;
                        project_mat(ctx, p, &x_sl, &w.v_proj, &v_sl, &s.dequant)
                    },
                ),
            }
        };

        let advance_mixer_in_a = |pass: ComputePass<'a>,
                                  ring: &mut crate::ane_ffn::PendingRing<'a>,
                                  lid: usize,
                                  st: &mut super::ane_prefill::AneProjState|
         -> Result<ComputePass<'a>> {
            match &self.weights.layers[lid].mixer {
                Mixer::Gdn(_) => ane.advance_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    lid,
                    &ps_a.hc.mixed,
                    m_a,
                    &[(&ps_a.qkv, 0, qkv_w), (&ps_a.z, qkv_w, gdn_inner)],
                    st,
                ),
                Mixer::Attn(_) => ane.advance_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    lid,
                    &ps_a.hc.mixed,
                    m_a,
                    &[
                        (&ps_a.qg, 0, qg_w),
                        (&ps_a.k_new, qg_w, kv_w),
                        (&ps_a.v_new, qg_w + kv_w, kv_w),
                    ],
                    st,
                ),
            }
        };

        let finish_mixer_out_mb = |pass: ComputePass<'a>,
                                   ring: &mut crate::ane_ffn::PendingRing<'a>,
                                   lid: usize,
                                   ps: &PrefillScratch,
                                   st: &mut super::ane_prefill::AneProjState|
         -> Result<ComputePass<'a>> {
            let layer = &self.weights.layers[lid];
            match &layer.mixer {
                Mixer::Gdn(w) => ane.finish_mixer_out_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    lid,
                    &ps.gdn_gated,
                    &ps.branch_out,
                    ps.m,
                    st,
                    |p, row_start, row_count| {
                        let x_sl = ps
                            .gdn_gated
                            .view(row_start * gdn_inner, &[row_count, gdn_inner])?;
                        let out_sl =
                            ps.branch_out.view(row_start * h, &[row_count, h])?;
                        project_mat(ctx, p, &x_sl, &w.out_proj, &out_sl, &s.dequant)
                    },
                ),
                Mixer::Attn(w) => ane.finish_mixer_out_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    lid,
                    &ps.attn_gated,
                    &ps.branch_out,
                    ps.m,
                    st,
                    |p, row_start, row_count| {
                        let x_sl = ps
                            .attn_gated
                            .view(row_start * attn_hq, &[row_count, attn_hq])?;
                        let out_sl =
                            ps.branch_out.view(row_start * h, &[row_count, h])?;
                        project_mat(ctx, p, &x_sl, &w.o_proj, &out_sl, &s.dequant)
                    },
                ),
            }
        };

        let run_pipelined_layer = |mut pass: ComputePass<'a>,
                                   ring: &mut crate::ane_ffn::PendingRing<'a>,
                                   carry: &mut PipeCarry,
                                   layer_index: usize,
                                   next_lid: Option<usize>,
                                   mixer_pass_idx: Option<usize>|
         -> Result<ComputePass<'a>> {
            let layer = &self.weights.layers[layer_index];
            let lstate = &state.layers[layer_index];
            let has_min = ane.has_mixer_in(layer_index);
            let has_mout = ane.has_mixer_out(layer_index);
            let has_shared = ane.has_shared_ffn(layer_index)
                && layer.ffn.expert_gate.gguf().is_some();
            let prefetch_nlid = next_lid.filter(|&nlid| ane.has_mixer_in(nlid));

            // Fast GPU-only layer path (e.g. pre-core / coda when only core
            // layers are loaded on ANE): runs A then B in one GPU pass, with
            // an early prefetch of `L[next_lid].mixer_in(A)` before running B
            // when entering an ANE layer.
            if !has_min && !has_mout && !has_shared {
                ensure!(
                    carry.prefetched_mixer_in_a.is_none(),
                    "unexpected prefetched mixer_in on GPU-only layer {layer_index}"
                );
                // Microbatch A
                prep_attn_read(
                    &pass,
                    layer_index,
                    ps_a,
                    carry.pending_inject_a,
                    mixer_pass_idx,
                    false,
                )?;
                carry.pending_inject_a = false;
                run_gpu_mixer_in(&pass, layer, ps_a)?;
                match (&layer.mixer, lstate) {
                    (
                        Mixer::Gdn(w),
                        LayerState::Gdn { state: gdn_st, conv_windows },
                    ) => {
                        self.gdn_batched_core_with_conv(
                            ctx,
                            &pass,
                            w,
                            ps_a,
                            gdn_st,
                            &conv_windows[conv_slot],
                            mid_conv,
                            None,
                        )?;
                    }
                    (
                        Mixer::Attn(w),
                        LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                    ) => {
                        self.attn_batched_core(
                            ctx,
                            &pass,
                            w,
                            ps_a,
                            k_cache,
                            v_cache,
                            idx_keys,
                            blk_keys,
                            AttnPos::host(pos_a),
                            cfg.rope_parameters.rope_theta,
                            rope,
                        )?;
                    }
                    _ => anyhow::bail!("layer/state kind mismatch"),
                }
                run_gpu_mixer_out(&pass, layer, ps_a)?;
                self.hc_read_batched_after(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_a.hyper,
                    s,
                    ps_a,
                    true,
                )?;
                let moe_io_a = PrefillMoeIo {
                    x: &ps_a.hc.mixed,
                    out: &ps_a.branch_out,
                    stack: &ps_a.stack,
                    mlp_gate: &ps_a.mlp_gate,
                    mlp_up: &ps_a.mlp_up,
                    mlp_act: &ps_a.mlp_act,
                    dequant: &s.dequant,
                    hc_inject: None,
                };
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_a,
                    &ps_a.moe,
                )?;
                pass.level_barrier(&[&ps_a.branch_out])?;
                carry.pending_inject_a = true;

                // Prefetch next ANE layer's mixer_in(A) sub-chunk 0 while B
                // executes this GPU-only layer (does not unpack into shared
                // mixer scratch until next_lid starts).
                if let Some(nlid) = prefetch_nlid {
                    prep_attn_read(
                        &pass,
                        nlid,
                        ps_a,
                        carry.pending_inject_a,
                        mixer_pass_idx,
                        false,
                    )?;
                    carry.pending_inject_a = false;
                    let (next_pass, st) = ane.kick_mixer_in(
                        ctx,
                        pass,
                        ring,
                        |c| self.begin_batched(c, m_max),
                        nlid,
                        &ps_a.hc.mixed,
                        m_a,
                    )?;
                    pass = next_pass;
                    carry.prefetched_mixer_in_a = Some((nlid, st));
                }

                // Microbatch B
                prep_attn_read(
                    &pass,
                    layer_index,
                    ps_b,
                    carry.pending_inject_b,
                    mixer_pass_idx,
                    true,
                )?;
                carry.pending_inject_b = false;
                run_gpu_mixer_in(&pass, layer, ps_b)?;
                match (&layer.mixer, lstate) {
                    (
                        Mixer::Gdn(w),
                        LayerState::Gdn { state: gdn_st, conv_windows },
                    ) => {
                        self.gdn_batched_core_with_conv(
                            ctx,
                            &pass,
                            w,
                            ps_b,
                            gdn_st,
                            mid_conv,
                            &conv_windows[1 - conv_slot],
                            None,
                        )?;
                    }
                    (
                        Mixer::Attn(w),
                        LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                    ) => {
                        self.attn_batched_core(
                            ctx,
                            &pass,
                            w,
                            ps_b,
                            k_cache,
                            v_cache,
                            idx_keys,
                            blk_keys,
                            AttnPos::host(pos_b),
                            cfg.rope_parameters.rope_theta,
                            rope,
                        )?;
                    }
                    _ => anyhow::bail!("layer/state kind mismatch"),
                }
                run_gpu_mixer_out(&pass, layer, ps_b)?;
                self.hc_read_batched_after(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_b.hyper,
                    s,
                    ps_b,
                    true,
                )?;
                let moe_io_b = PrefillMoeIo {
                    x: &ps_b.hc.mixed,
                    out: &ps_b.branch_out,
                    stack: &ps_b.stack,
                    mlp_gate: &ps_b.mlp_gate,
                    mlp_up: &ps_b.mlp_up,
                    mlp_act: &ps_b.mlp_act,
                    dequant: &s.dequant,
                    hc_inject: None,
                };
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_b,
                    &ps_b.moe,
                )?;
                pass.level_barrier(&[&ps_b.branch_out])?;
                carry.pending_inject_b = true;

                if next_lid.is_none() {
                    if carry.pending_inject_a {
                        hc_inject_bf16(
                            ctx,
                            &pass,
                            &ps_a.hyper,
                            &ps_a.branch_out,
                            &ps_a.hc.inj,
                            h,
                            g,
                        )?;
                        pass.level_barrier(&[&ps_a.hyper])?;
                        carry.pending_inject_a = false;
                    }
                    if carry.pending_inject_b {
                        hc_inject_bf16(
                            ctx,
                            &pass,
                            &ps_b.hyper,
                            &ps_b.branch_out,
                            &ps_b.hc.inj,
                            h,
                            g,
                        )?;
                        pass.level_barrier(&[&ps_b.hyper])?;
                        carry.pending_inject_b = false;
                    }
                }
                return Ok(pass);
            }

            // ---- Stage 1: mixer_in(A) -> kick mixer_in(B) -> GDN/Attn(A) ----
            let mut mixer_in_a_state = match carry.prefetched_mixer_in_a.take() {
                Some((plid, st)) => {
                    ensure!(
                        plid == layer_index,
                        "prefetched mixer_in layer {plid} != current layer {layer_index}"
                    );
                    Some(st)
                }
                None => {
                    prep_attn_read(
                        &pass,
                        layer_index,
                        ps_a,
                        carry.pending_inject_a,
                        mixer_pass_idx,
                        false,
                    )?;
                    carry.pending_inject_a = false;
                    if has_min {
                        let (next_pass, st) = ane.kick_mixer_in(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m_max),
                            layer_index,
                            &ps_a.hc.mixed,
                            m_a,
                        )?;
                        pass = next_pass;
                        Some(st)
                    } else {
                        None
                    }
                }
            };

            // Prep B's attn HC read while mixer_in(A) finishes on ANE.
            prep_attn_read(
                &pass,
                layer_index,
                ps_b,
                carry.pending_inject_b,
                mixer_pass_idx,
                true,
            )?;
            carry.pending_inject_b = false;

            if let Some(mut st_a) = mixer_in_a_state.take() {
                pass = finish_mixer_in_mb(pass, ring, layer_index, ps_a, &mut st_a)?;
            } else {
                run_gpu_mixer_in(&pass, layer, ps_a)?;
            }

            // `L[l].mixer_in` is now idle: kick mixer_in(B) on ANE before
            // running GDN/Attn_core(A) on GPU so they execute concurrently.
            let mut mixer_in_b_state = if has_min {
                let (next_pass, st_b) = ane.kick_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    &ps_b.hc.mixed,
                    m_b,
                )?;
                pass = next_pass;
                Some(st_b)
            } else {
                None
            };

            match (&layer.mixer, lstate) {
                (Mixer::Gdn(w), LayerState::Gdn { state: gdn_st, conv_windows }) => {
                    self.gdn_batched_core_with_conv(
                        ctx,
                        &pass,
                        w,
                        ps_a,
                        gdn_st,
                        &conv_windows[conv_slot],
                        mid_conv,
                        None,
                    )?;
                }
                (
                    Mixer::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    self.attn_batched_core(
                        ctx,
                        &pass,
                        w,
                        ps_a,
                        k_cache,
                        v_cache,
                        idx_keys,
                        blk_keys,
                        AttnPos::host(pos_a),
                        cfg.rope_parameters.rope_theta,
                        rope,
                    )?;
                }
                _ => anyhow::bail!("layer/state kind mismatch"),
            }

            // ---- Stage 2: finish mixer_in(B) -> kick mixer_out(A) -> GDN/Attn(B) ----
            if let Some(mut st_b) = mixer_in_b_state.take() {
                pass = finish_mixer_in_mb(pass, ring, layer_index, ps_b, &mut st_b)?;
            } else {
                run_gpu_mixer_in(&pass, layer, ps_b)?;
            }

            let mixer_gated_a = match &layer.mixer {
                Mixer::Gdn(_) => &ps_a.gdn_gated,
                Mixer::Attn(_) => &ps_a.attn_gated,
            };
            let mixer_gated_b = match &layer.mixer {
                Mixer::Gdn(_) => &ps_b.gdn_gated,
                Mixer::Attn(_) => &ps_b.attn_gated,
            };

            let mut mixer_out_a_state = if has_mout {
                let (next_pass, st_a) = ane.kick_mixer_out(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    mixer_gated_a,
                    m_a,
                )?;
                pass = next_pass;
                Some(st_a)
            } else {
                None
            };

            match (&layer.mixer, lstate) {
                (Mixer::Gdn(w), LayerState::Gdn { state: gdn_st, conv_windows }) => {
                    if let Some(st_a) = mixer_out_a_state.as_mut() {
                        pass = self.gdn_batched_core_with_mid_step(
                            ctx,
                            pass,
                            w,
                            ps_b,
                            gdn_st,
                            mid_conv,
                            &conv_windows[1 - conv_slot],
                            |p| {
                                if st_a.remaining_kicks() > 0 {
                                    ane.advance_mixer_out(
                                        ctx,
                                        p,
                                        ring,
                                        |c| self.begin_batched(c, m_max),
                                        layer_index,
                                        mixer_gated_a,
                                        &ps_a.branch_out,
                                        m_a,
                                        st_a,
                                    )
                                } else {
                                    Ok(p)
                                }
                            },
                        )?;
                    } else {
                        self.gdn_batched_core_with_conv(
                            ctx,
                            &pass,
                            w,
                            ps_b,
                            gdn_st,
                            mid_conv,
                            &conv_windows[1 - conv_slot],
                            None,
                        )?;
                    }
                }
                (
                    Mixer::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    self.attn_batched_core(
                        ctx,
                        &pass,
                        w,
                        ps_b,
                        k_cache,
                        v_cache,
                        idx_keys,
                        blk_keys,
                        AttnPos::host(pos_b),
                        cfg.rope_parameters.rope_theta,
                        rope,
                    )?;
                }
                _ => anyhow::bail!("layer/state kind mismatch"),
            }

            // ---- Stage 3: finish mixer_out(A) -> kick mixer_out(B) -> MoE(A) ----
            if let Some(mut st_a) = mixer_out_a_state.take() {
                pass = finish_mixer_out_mb(pass, ring, layer_index, ps_a, &mut st_a)?;
            } else {
                run_gpu_mixer_out(&pass, layer, ps_a)?;
            }

            // `L[l].mixer_out` is now idle: kick mixer_out(B) before hc_read_mlp(A)
            // and MoE(A) so it overlaps both on ANE.
            let mut mixer_out_b_state = if has_mout {
                let (next_pass, st_b) = ane.kick_mixer_out(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    mixer_gated_b,
                    m_b,
                )?;
                pass = next_pass;
                Some(st_b)
            } else {
                None
            };

            self.hc_read_batched_after(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps_a.hyper,
                s,
                ps_a,
                true,
            )?;
            let moe_io_a = PrefillMoeIo {
                x: &ps_a.hc.mixed,
                out: &ps_a.branch_out,
                stack: &ps_a.stack,
                mlp_gate: &ps_a.mlp_gate,
                mlp_up: &ps_a.mlp_up,
                mlp_act: &ps_a.mlp_act,
                dequant: &s.dequant,
                hc_inject: None,
            };
            if has_shared {
                let (next_pass, shared_a_state) = ane.kick_shared_ffn(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    &ps_a.hc.mixed,
                    m_a,
                )?;
                let shared_a_cell = std::cell::RefCell::new(shared_a_state);
                let mout_b_cell = std::cell::RefCell::new(mixer_out_b_state);
                let ring_cell = std::cell::RefCell::new(&mut *ring);
                let stage_cell = std::cell::Cell::new(0usize);
                pass = crate::moe_ffn::prefill_moe_ane_shared(
                    ctx,
                    next_pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_a,
                    &ps_a.moe,
                    |mut p, shared_out| {
                        let st_idx = stage_cell.get();
                        stage_cell.set(st_idx + 1);
                        let rem_stages = total_moe_stages.saturating_sub(st_idx).max(1);
                        let mut ring_ref = ring_cell.borrow_mut();
                        if let Some(st_b) = mout_b_cell.borrow_mut().as_mut()
                            && st_b.should_advance_at_stage(rem_stages)
                        {
                            p = ane.advance_mixer_out(
                                ctx,
                                p,
                                *ring_ref,
                                |c| self.begin_batched(c, m_max),
                                layer_index,
                                mixer_gated_b,
                                &ps_b.branch_out,
                                m_b,
                                st_b,
                            )?;
                        }
                        let mut sh_a = shared_a_cell.borrow_mut();
                        if sh_a.should_advance_at_stage(
                            m_a,
                            ane.shared_chunk_m,
                            rem_stages,
                        ) {
                            p = ane.advance_shared_ffn(
                                ctx,
                                p,
                                *ring_ref,
                                |c| self.begin_batched(c, m_max),
                                layer_index,
                                &ps_a.hc.mixed,
                                shared_out,
                                m_a,
                                &mut sh_a,
                            )?;
                        }
                        Ok(p)
                    },
                    |p, shared_out| {
                        ane.finish_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| self.begin_batched(c, m_max),
                            layer_index,
                            &ps_a.hc.mixed,
                            shared_out,
                            m_a,
                            &mut shared_a_cell.borrow_mut(),
                        )
                    },
                )?;
                mixer_out_b_state = mout_b_cell.into_inner();
            } else {
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_a,
                    &ps_a.moe,
                )?;
            }
            pass.level_barrier(&[&ps_a.branch_out])?;
            carry.pending_inject_a = true;

            if let Some(mut st_b) = mixer_out_b_state.take() {
                pass = finish_mixer_out_mb(pass, ring, layer_index, ps_b, &mut st_b)?;
            } else {
                run_gpu_mixer_out(&pass, layer, ps_b)?;
            }

            // ---- Stage 4: hc_read_mlp(B) -> shared_ffn(B) + prefetch next mixer_in(A) -> MoE(B) ----
            self.hc_read_batched_after(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps_b.hyper,
                s,
                ps_b,
                true,
            )?;
            let mut shared_b_state = if has_shared {
                let (next_pass, sh_b) = ane.kick_shared_ffn(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    &ps_b.hc.mixed,
                    m_b,
                )?;
                pass = next_pass;
                Some(sh_b)
            } else {
                None
            };

            let mut next_mixer_in_a = if let Some(nlid) = prefetch_nlid {
                prep_attn_read(
                    &pass,
                    nlid,
                    ps_a,
                    carry.pending_inject_a,
                    mixer_pass_idx,
                    false,
                )?;
                carry.pending_inject_a = false;
                let (next_pass, st) = ane.kick_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    nlid,
                    &ps_a.hc.mixed,
                    m_a,
                )?;
                pass = next_pass;
                Some((nlid, st))
            } else {
                None
            };

            let moe_io_b = PrefillMoeIo {
                x: &ps_b.hc.mixed,
                out: &ps_b.branch_out,
                stack: &ps_b.stack,
                mlp_gate: &ps_b.mlp_gate,
                mlp_up: &ps_b.mlp_up,
                mlp_act: &ps_b.mlp_act,
                dequant: &s.dequant,
                hc_inject: None,
            };
            if let Some(sh_b) = shared_b_state.take() {
                let shared_b_cell = std::cell::RefCell::new(sh_b);
                let next_in_cell = std::cell::RefCell::new(next_mixer_in_a);
                let ring_cell = std::cell::RefCell::new(&mut *ring);
                let stage_cell = std::cell::Cell::new(0usize);
                pass = crate::moe_ffn::prefill_moe_ane_shared(
                    ctx,
                    pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_b,
                    &ps_b.moe,
                    |mut p, shared_out| {
                        let st_idx = stage_cell.get();
                        stage_cell.set(st_idx + 1);
                        let rem_stages = total_moe_stages.saturating_sub(st_idx).max(1);
                        let mut ring_ref = ring_cell.borrow_mut();
                        let mut sh_b_ref = shared_b_cell.borrow_mut();
                        if sh_b_ref.should_advance_at_stage(
                            m_b,
                            ane.shared_chunk_m,
                            rem_stages,
                        ) {
                            p = ane.advance_shared_ffn(
                                ctx,
                                p,
                                *ring_ref,
                                |c| self.begin_batched(c, m_max),
                                layer_index,
                                &ps_b.hc.mixed,
                                shared_out,
                                m_b,
                                &mut sh_b_ref,
                            )?;
                        }
                        if let Some((nlid, st_next)) =
                            next_in_cell.borrow_mut().as_mut()
                            && st_next.should_advance_at_stage(rem_stages)
                        {
                            p = advance_mixer_in_a(p, *ring_ref, *nlid, st_next)?;
                        }
                        Ok(p)
                    },
                    |p, shared_out| {
                        ane.finish_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| self.begin_batched(c, m_max),
                            layer_index,
                            &ps_b.hc.mixed,
                            shared_out,
                            m_b,
                            &mut shared_b_cell.borrow_mut(),
                        )
                    },
                )?;
                next_mixer_in_a = next_in_cell.into_inner();
            } else {
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_b,
                    &ps_b.moe,
                )?;
            }
            pass.level_barrier(&[&ps_b.branch_out])?;
            carry.pending_inject_b = true;
            carry.prefetched_mixer_in_a = next_mixer_in_a;

            if next_lid.is_none() {
                ensure!(
                    carry.prefetched_mixer_in_a.is_none(),
                    "unexpected prefetched mixer_in at end of block (layer {layer_index})"
                );
                if carry.pending_inject_a {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &ps_a.hyper,
                        &ps_a.branch_out,
                        &ps_a.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps_a.hyper])?;
                    carry.pending_inject_a = false;
                }
                if carry.pending_inject_b {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &ps_b.hyper,
                        &ps_b.branch_out,
                        &ps_b.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps_b.hyper])?;
                    carry.pending_inject_b = false;
                }
            }
            Ok(pass)
        };

        let mut carry = PipeCarry {
            pending_inject_a: false,
            pending_inject_b: false,
            prefetched_mixer_in_a: None,
        };
        let num_layers = self.weights.layers.len();
        if let Some(sidecar) = sidecar_opt {
            let lp_a = lp_a_opt.ok_or_else(|| {
                anyhow::anyhow!(
                    "loop_prefill scratch missing for pipelined looped ANE prefill"
                )
            })?;
            let lp_b = lp_b_opt.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "loop_pipe scratch missing for pipelined looped ANE prefill"
                )
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;

            // Pre-core [0..cs)
            for lid in 0..cs {
                let next_lid = (lid + 1 < cs).then_some(lid + 1);
                pass = run_pipelined_layer(
                    pass, &mut ring, &mut carry, lid, next_lid, None,
                )?;
            }
            copy_words(ctx, &pass, &ps_a.hyper, &lp_a.anchor_h)?;
            copy_words(ctx, &pass, &ps_b.hyper, &lp_b.anchor_h)?;
            pass.level_barrier(&[
                &lp_a.anchor_h,
                &lp_b.anchor_h,
                &ps_a.hyper,
                &ps_b.hyper,
            ])?;
            sidecar.snapshot_pre_prefill(ctx, &pass, &state.layers, lp_a)?;

            // Core Pass 0 (commit_p1 permanent KV / GDN state)
            for lid in cs..ce {
                let next_lid = (lid + 1 < ce).then_some(lid + 1);
                pass = run_pipelined_layer(
                    pass, &mut ring, &mut carry, lid, next_lid, None,
                )?;
            }
            sidecar.barrier_core_state(&pass, &state.layers, 1 - conv_slot, true)?;
            sidecar.snapshot_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos_a,
                m_a,
                ratio,
                lp_a,
            )?;
            sidecar.snapshot_p1_qsa_prefill(
                ctx,
                &pass,
                &state.layers,
                pos_b,
                m_b,
                ratio,
                lp_b,
            )?;
            copy_words(ctx, &pass, &ps_a.hyper, &lp_a.s_prev)?;
            copy_words(ctx, &pass, &ps_b.hyper, &lp_b.s_prev)?;
            if sidecar.adaptive {
                let out_h_b = lp_b
                    .out_h
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("loop_pipe out_h missing"))?;
                let syn1_b = lp_b
                    .syn1
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("loop_pipe syn1 missing"))?;
                copy_words(ctx, &pass, &ps_a.hyper, &lp_a.out_h)?;
                copy_words(ctx, &pass, &ps_b.hyper, out_h_b)?;
                loop_hc_syndrome(ctx, &pass, &ps_a.hyper, &lp_a.syn1, m_a, h, g)?;
                loop_hc_syndrome(ctx, &pass, &ps_b.hyper, syn1_b, m_b, h, g)?;
                pass.level_barrier(&[
                    &lp_a.s_prev,
                    &lp_b.s_prev,
                    &lp_a.out_h,
                    out_h_b,
                    &lp_a.syn1,
                    syn1_b,
                    &ps_a.hyper,
                    &ps_b.hyper,
                ])?;
            } else {
                pass.level_barrier(&[
                    &lp_a.s_prev,
                    &lp_b.s_prev,
                    &ps_a.hyper,
                    &ps_b.hyper,
                ])?;
            }

            // Extra core passes p = 1..T
            let extra = sidecar.num_passes - 1;
            let work = lp_a.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_prefill(ctx, &pass, &state.layers, lp_a)?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &lp_a.anchor_h,
                    &lp_a.s_prev,
                    &ps_a.hyper,
                    &work,
                    m_a,
                    true,
                )?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &lp_b.anchor_h,
                    &lp_b.s_prev,
                    &ps_b.hyper,
                    &work,
                    m_b,
                    true,
                )?;
                for lid in cs..ce {
                    let next_lid = (lid + 1 < ce).then_some(lid + 1);
                    pass = run_pipelined_layer(
                        pass,
                        &mut ring,
                        &mut carry,
                        lid,
                        next_lid,
                        Some(pass_idx),
                    )?;
                }
                sidecar.barrier_core_state(
                    &pass,
                    &state.layers,
                    1 - conv_slot,
                    true,
                )?;
                if sidecar.adaptive {
                    let out_h_b = lp_b
                        .out_h
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("loop_pipe out_h missing"))?;
                    let syn1_b = lp_b
                        .syn1
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("loop_pipe syn1 missing"))?;
                    let syn2_b = lp_b
                        .syn2
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("loop_pipe syn2 missing"))?;
                    if pass_idx == 0 {
                        copy_words(ctx, &pass, &ps_a.hyper, &lp_a.s_prev)?;
                        copy_words(ctx, &pass, &ps_b.hyper, &lp_b.s_prev)?;
                        loop_hc_syndrome(
                            ctx,
                            &pass,
                            &ps_a.hyper,
                            &lp_a.syn2,
                            m_a,
                            h,
                            g,
                        )?;
                        loop_hc_syndrome(ctx, &pass, &ps_b.hyper, syn2_b, m_b, h, g)?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &lp_a.out_h,
                            &ps_a.hyper,
                            &lp_a.syn1,
                            &lp_a.syn1,
                            m_a,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            out_h_b,
                            &ps_b.hyper,
                            syn1_b,
                            syn1_b,
                            m_b,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &lp_a.s_prev,
                            &lp_b.s_prev,
                            &lp_a.syn2,
                            syn2_b,
                            &lp_a.out_h,
                            out_h_b,
                            &ps_a.hyper,
                            &ps_b.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ps_a.hyper,
                            &lp_a.out_h,
                            &lp_a.syn1,
                            &lp_a.syn2,
                            m_a,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ps_b.hyper,
                            out_h_b,
                            syn1_b,
                            syn2_b,
                            m_b,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[
                            &ps_a.hyper,
                            &ps_b.hyper,
                            &lp_a.out_h,
                            out_h_b,
                        ])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, &pass, &ps_a.hyper, &lp_a.s_prev)?;
                    copy_words(ctx, &pass, &ps_b.hyper, &lp_b.s_prev)?;
                    pass.level_barrier(&[
                        &lp_a.s_prev,
                        &lp_b.s_prev,
                        &ps_a.hyper,
                        &ps_b.hyper,
                    ])?;
                }
            }
            sidecar.restore_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos_a,
                m_a,
                ratio,
                lp_a,
            )?;
            sidecar.restore_p1_qsa_prefill(
                ctx,
                &pass,
                &state.layers,
                pos_b,
                m_b,
                ratio,
                lp_b,
            )?;

            // Coda [ce..num_layers)
            for lid in ce..num_layers {
                let next_lid = (lid + 1 < num_layers).then_some(lid + 1);
                pass = run_pipelined_layer(
                    pass, &mut ring, &mut carry, lid, next_lid, None,
                )?;
            }
        } else {
            for lid in 0..num_layers {
                let next_lid = (lid + 1 < num_layers).then_some(lid + 1);
                pass = run_pipelined_layer(
                    pass, &mut ring, &mut carry, lid, next_lid, None,
                )?;
            }
        }

        if let Some(draw) = draw {
            gather_row_bf16(ctx, &pass, &ps_b.hyper, &s.hyper, m_b - 1)?;
            pass.level_barrier(&[&s.hyper])?;
            self.hc_read_decode(ctx, &pass, &self.weights.final_mixer, s)?;
            linear_gemv(ctx, &pass, &self.weights.lm_head, &s.hc.mixed, &s.logits)?;
            pass.level_barrier(&[&s.logits])?;
            let out = s.next_token.view(0, &[1])?;
            sample_f32(
                ctx,
                &pass,
                &s.logits,
                &s.sampler,
                draw.params,
                draw.step,
                &out,
            )?;
            pass.level_barrier(&[&s.next_token])?;
        }
        if let (Some(mtp), Some(mst)) = (&self.weights.mtp, &state.mtp) {
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos_a, s, ps_a, rope, &[])?;
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos_b, s, ps_b, rope, &[])?;
        }
        ring.drain()?;
        s.sync.signal_done(&pass)?;
        pass.commit_wait()?;
        Ok(())
    }

    /// One decoder block over the rows of `ps` on the residual `hyper`
    /// (`[m, G*H]`): the optional PLE, the mixer branch, the MoE, each read
    /// and written through its hyper-connection. `capture` (verify passes)
    /// records what a rollback needs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn block_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layer_index: usize,
        layer: &LayerWeights,
        lstate: &LayerState,
        hyper: &Tensor,
        pos: usize,
        conv_slot: usize,
        s: &Scratch,
        ps: &PrefillScratch,
        ple: Option<(&PleWeights, &PleScratch, &PleState)>,
        capture: Option<&Capture>,
        rope: Rope<'_>,
        mut pending_inject: bool,
        defer_inject: bool,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<bool> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let fuse_epilogue = ps.m <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE
            && !crate::ablate::on(crate::ablate::Group::Inject);
        if let Some((w, p, pst)) = ple {
            if pending_inject {
                hc_inject_bf16(ctx, pass, hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
                pending_inject = false;
            }
            self.ple_batched(
                ctx,
                pass,
                w,
                p,
                pst,
                conv_slot,
                hyper,
                s,
                ps,
                capture.and_then(|c| c.ple_conv_in.as_ref()),
            )?;
        }

        self.hc_read_batched_after(
            ctx,
            pass,
            &layer.attn_hc,
            hyper,
            s,
            ps,
            pending_inject,
        )?;
        if let (Some(df), Some((dst_aux, skip, count))) =
            (&self.weights.dflash2, dflash2_aux)
            && let Some(tap) = df.config.tap_index_at_layer_entry(layer_index)
        {
            crate::kernels::dflash2::pack_aux_bf16(
                ctx,
                pass,
                &ps.hc.mixed,
                dst_aux,
                h,
                df.config.target_layer_ids.len(),
                tap,
                skip,
                count,
            )?;
        }
        let mixer_hc =
            fuse_epilogue.then_some(crate::kernels::qwen_gguf::HcInjectTarget {
                hyper,
                inj: &ps.hc.inj,
                g,
            });
        let mixer_injected = match (&layer.mixer, lstate) {
            (Mixer::Gdn(w), LayerState::Gdn { state, conv_windows }) => self
                .gdn_batched(
                    ctx,
                    pass,
                    w,
                    s,
                    ps,
                    state,
                    conv_windows,
                    conv_slot,
                    capture,
                    mixer_hc,
                )?,
            (
                Mixer::Attn(w),
                LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
            ) => self.attn_batched(
                ctx, pass, w, s, ps, k_cache, v_cache, idx_keys, blk_keys, pos, rope,
                mixer_hc,
            )?,
            _ => anyhow::bail!("layer/state kind mismatch"),
        };
        if mixer_injected {
            pass.level_barrier(&[hyper])?;
            self.hc_read_batched_after(ctx, pass, &layer.mlp_hc, hyper, s, ps, false)?;
        } else {
            pass.level_barrier(&[&ps.branch_out])?;
            self.hc_read_batched_after(ctx, pass, &layer.mlp_hc, hyper, s, ps, true)?;
        }
        let moe_hc = (fuse_epilogue && s.expert_pred.is_none()).then_some(
            crate::kernels::qwen_gguf::HcInjectTarget { hyper, inj: &ps.hc.inj, g },
        );
        let moe_injected = prefill_moe(
            ctx,
            pass,
            &moe_dims(cfg),
            &layer.ffn,
            &PrefillMoeIo {
                x: &ps.hc.mixed,
                out: &ps.branch_out,
                stack: &ps.stack,
                mlp_gate: &ps.mlp_gate,
                mlp_up: &ps.mlp_up,
                mlp_act: &ps.mlp_act,
                dequant: &s.dequant,
                hc_inject: moe_hc,
            },
            &ps.moe,
        )?;
        let hc_mean_tap = dflash2_aux.and_then(|aux| {
            self.weights.dflash2.as_ref().and_then(|df| {
                df.config.tap_index_at_layer_exit(layer_index).map(|tap| (df, aux, tap))
            })
        });
        if moe_injected {
            pass.level_barrier(&[hyper])?;
            if let Some((df, (dst_aux, skip, count), tap)) = hc_mean_tap {
                crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                    ctx,
                    pass,
                    hyper,
                    dst_aux,
                    h,
                    g,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                pass.level_barrier(&[dst_aux])?;
            }
            return Ok(false);
        }
        pass.level_barrier(&[&ps.branch_out])?;
        self.encode_read_check(ctx, pass, s, layer_index, hyper, pos, ps.m, false)?;
        if !defer_inject {
            hc_inject_bf16(ctx, pass, hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
            pass.level_barrier(&[hyper])?;
            if let Some((df, (dst_aux, skip, count), tap)) = hc_mean_tap {
                crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                    ctx,
                    pass,
                    hyper,
                    dst_aux,
                    h,
                    g,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                pass.level_barrier(&[dst_aux])?;
            }
        }
        Ok(defer_inject)
    }

    /// `hyper` `[m, G*H]` → `ps.hc.mixed` `[m, H]` (and the write-gate logits
    /// when the block has an inject weight). The fused affine read supports
    /// up to `HC_FUSED_MAX_ROWS` rows, or eight for compatible Vulkan
    /// verification. Larger affine batches use the skinny/GEMM chain.
    /// Leaves `mixed`/`inj` ordered.
    pub(super) fn hc_read_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        s: &Scratch,
        ps: &PrefillScratch,
    ) -> Result<()> {
        self.hc_read_batched_after(ctx, pass, hc, hyper, s, ps, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read_batched_after(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        s: &Scratch,
        ps: &PrefillScratch,
        inject_branch: bool,
    ) -> Result<()> {
        let prev = if inject_branch { Some(&ps.branch_out) } else { None };
        self.hc_read_rows_with_inject(
            ctx, pass, hc, hyper, &ps.hc, ps.m, &s.dequant, prev, ps.verify,
        )
    }

    /// [`Self::hc_read_batched`] into any `m`-row hyper-connection scratch
    /// (the prediction log runs a later layer's read into its own).
    #[allow(clippy::too_many_arguments)]
    fn hc_read_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        out: &HcScratch,
        m: usize,
        dequant: &Tensor,
    ) -> Result<()> {
        self.hc_read_rows_with_inject(
            ctx, pass, hc, hyper, out, m, dequant, None, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read_rows_with_inject(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        out: &HcScratch,
        m: usize,
        dequant: &Tensor,
        prev_branch: Option<&Tensor>,
        verify: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        // GGUF F16/BF16/Q8_0 down + F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K up mixers:
        // fast 3-dispatch Q8_0 path (parallel inject+RMSNorm -> fused down/silu
        // -> fused up/mix over pre-normalized `out.hn`) when supported, else
        // fused 2-dispatch read.
        #[cfg(target_os = "linux")]
        if let Some((down, up, inject)) = hc.gguf_parts()
            && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            && crate::kernels::qwen_gguf::hc_read_fast_supports(
                ctx, down, up, inject, h, g,
            )
            && (1..=crate::kernels::qwen_gguf::hc_read_fast_max_rows(
                ctx, down, up, inject, &out.hn, &out.act, h, g,
            ))
                .contains(&m)
            && hyper.binding().1.is_multiple_of(16)
            && hc.norm.binding().1.is_multiple_of(16)
            && out.hn.binding().1.is_multiple_of(16)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16))
        {
            crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                ctx,
                pass,
                hyper,
                prev_branch,
                &hc.norm,
                down,
                inject,
                up,
                &out.hn,
                &out.act,
                &out.inj,
                &out.mixed,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        if let Some((down, up, inject)) = hc.gguf_parts()
            && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            && {
                use crate::gguf::GgmlType;
                let max_m = if down.ty == GgmlType::Q8_0
                    && matches!(
                        up.ty,
                        GgmlType::Bf16
                            | GgmlType::Q8_0
                            | GgmlType::Q4K
                            | GgmlType::Q5K
                            | GgmlType::Q6K
                    )
                    && ctx.shader_int8()
                {
                    crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE
                } else {
                    crate::kernels::qwen_gguf::GEMV_MAX_ROWS
                };
                let down_align = if down.ty == GgmlType::Q8_0 { 32 } else { 8 };
                let up_align = match up.ty {
                    GgmlType::F16 | GgmlType::Bf16 => 8,
                    GgmlType::Q8_0 => 32,
                    _ => 256,
                };
                m <= max_m
                    && g <= 4
                    && h.is_multiple_of(down_align)
                    && down.rows.is_multiple_of(up_align)
            }
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            crate::kernels::qwen_gguf::hc_read_gguf(
                ctx,
                pass,
                hyper,
                &hc.norm,
                down,
                inject,
                up,
                &out.down,
                &out.inj,
                &out.inv_rms,
                &out.mixed,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        // The wide fast-up shader reads act directly, so no additional
        // shared-memory staging is needed for verification rows 5..=8.
        let wide = cfg!(target_os = "linux")
            && verify
            && self.mtp_wide_row_invariant
            && m <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE;
        if let Some((down, up, inject)) = hc.affine()
            && (m <= HC_FUSED_MAX_ROWS || wide)
            && fused_read_supported(down, up, inject, h, g)
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            hc_read_down_q8_rows(
                ctx,
                pass,
                hyper,
                &hc.norm,
                down,
                inject,
                &out.down,
                &out.inj,
                &out.inv_rms,
                &out.act,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms, &out.act])?;
            #[cfg(target_os = "linux")]
            if (wide && m > HC_FUSED_MAX_ROWS)
                || std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                    && crate::kernels::hc::hc_read_up_mix_fast_supported(
                        up, &out.act, h, g, m,
                    )
            {
                crate::kernels::hc::hc_read_up_mix_fast_q8_g4(
                    ctx,
                    pass,
                    up,
                    &out.act,
                    hyper,
                    &hc.norm,
                    &out.inv_rms,
                    &out.mixed,
                    h,
                    m,
                    NORM_WEIGHT_BIAS,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            hc_read_up_mix_q8_rows(
                ctx,
                pass,
                up,
                &out.act,
                hyper,
                &hc.norm,
                &out.inv_rms,
                &out.mixed,
                h,
                g,
                NORM_WEIGHT_BIAS,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        let inv_g = 1.0 / g as f32;
        #[cfg(target_os = "linux")]
        let fused_inj_q8 = if m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS
            && ctx.max_workgroup_invocations() >= 256
            && std::env::var_os("LILY_HC_FUSE_INJ").is_none_or(|v| v != "0")
            && h <= 2048
            && h.is_multiple_of(32)
            && (1..=4).contains(&g)
            && hyper.binding().1.is_multiple_of(4)
            && hc.norm.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(4))
            && let Some((_, _, Some(inject))) = hc.gguf_parts()
            && inject.ty == crate::gguf::GgmlType::Q8_0
            && inject.rows == g
            && inject.cols == g * h
        {
            Some(inject)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        let fused_inj_q8: Option<&crate::kernels::qwen_gguf::QWeight> = None;

        #[cfg(target_os = "linux")]
        if let Some(inject) = fused_inj_q8 {
            if let Some(branch) = prev_branch {
                crate::kernels::qwen_gguf::hc_inject_rmsnorm_inj_q8_0(
                    ctx,
                    pass,
                    hyper,
                    branch,
                    &out.inj,
                    &hc.norm,
                    inject,
                    &out.hn,
                    &out.inj,
                    h,
                    g,
                    cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[hyper, &out.hn, &out.inj])?;
            } else {
                crate::kernels::qwen_gguf::rmsnorm_grouped_inj_q8_0(
                    ctx,
                    pass,
                    hyper,
                    &hc.norm,
                    inject,
                    &out.hn,
                    &out.inj,
                    h,
                    g,
                    cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[&out.hn, &out.inj])?;
            }
            if let Some((down, _, _)) = hc.gguf_parts()
                && m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS
                && !ctx.matrix_units()
                && ctx.matrix8_bf16()
                && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
                && matches!(
                    down.ty,
                    crate::gguf::GgmlType::Q8_0 | crate::gguf::GgmlType::Bf16
                )
                && down.cols.is_multiple_of(32)
                && out.hn.binding().1.is_multiple_of(4)
                && out.act.binding().1.is_multiple_of(4)
            {
                crate::kernels::qwen_gguf::hc_down_silu_prefill_m8(
                    ctx, pass, &out.hn, down, &out.act, m, inv_g,
                )?;
                pass.level_barrier(&[&out.act])?;
            } else {
                project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
                pass.level_barrier(&[&out.down])?;
                silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
                pass.level_barrier(&[&out.act])?;
            }
        } else {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            rmsnorm_grouped_bf16(
                ctx,
                pass,
                hyper,
                &hc.norm,
                &out.hn,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.hn])?;
            project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
            if let Some(inject) = &hc.inject {
                project_mat(ctx, pass, &out.hn, inject, &out.inj, dequant)?;
            }
            pass.level_barrier(&[&out.down, &out.inj])?;
            silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
            pass.level_barrier(&[&out.act])?;
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = fused_inj_q8;
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            rmsnorm_grouped_bf16(
                ctx,
                pass,
                hyper,
                &hc.norm,
                &out.hn,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.hn])?;
            project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
            if let Some(inject) = &hc.inject {
                project_mat(ctx, pass, &out.hn, inject, &out.inj, dequant)?;
            }
            pass.level_barrier(&[&out.down, &out.inj])?;
            silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
            pass.level_barrier(&[&out.act])?;
        }
        #[cfg(target_os = "linux")]
        if m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS
            && !ctx.matrix_units()
            && ctx.matrix8_bf16()
            && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
            && let Some((_, up, _)) = hc.gguf_parts()
            && matches!(
                up.ty,
                crate::gguf::GgmlType::Q8_0 | crate::gguf::GgmlType::Bf16
            )
            && g <= 4
            && h.is_multiple_of(32)
            && up.cols.is_multiple_of(32)
            && out.act.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && out.mixed.binding().1.is_multiple_of(4)
        {
            crate::kernels::qwen_gguf::hc_up_mix_prefill_m8(
                ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        #[cfg(target_os = "linux")]
        if m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS
            && ctx.matrix_units()
            && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
            && let Some((_, up, _)) = hc.gguf_parts()
            && g <= 4
            && h.is_multiple_of(64)
            && up.cols.is_multiple_of(16)
        {
            if up.ty == crate::gguf::GgmlType::Bf16 && up.row_bytes == up.cols * 2 {
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            let elems = up.rows.saturating_mul(up.cols);
            if dequant.dtype() == DType::BF16 && dequant.numel() >= elems {
                let staged = dequant.view(0, &[up.rows, up.cols])?;
                crate::kernels::qwen_gguf::dequant_bf16(ctx, pass, up, &staged)?;
                pass.level_barrier(&[&staged])?;
                let staged_w = crate::kernels::qwen_gguf::QWeight::new(
                    staged,
                    crate::gguf::GgmlType::Bf16,
                    up.cols,
                    up.rows,
                )?;
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, &staged_w, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
        }
        project_mat(ctx, pass, &out.act, &hc.up, &out.up, dequant)?;
        pass.level_barrier(&[&out.up])?;
        hc_mix_bf16(ctx, pass, &out.up, &out.hn, &out.mixed, h, g)?;
        pass.level_barrier(&[&out.mixed])
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleWeights,
        p: &PleScratch,
        pst: &PleState,
        conv_slot: usize,
        hyper: &Tensor,
        s: &Scratch,
        ps: &PrefillScratch,
        conv_capture: Option<&Tensor>,
    ) -> Result<()> {
        self.ple_batched_with_conv(
            ctx,
            pass,
            w,
            p,
            &pst.conv_windows[conv_slot],
            &pst.conv_windows[1 - conv_slot],
            hyper,
            s,
            ps,
            conv_capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_batched_with_conv(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleWeights,
        p: &PleScratch,
        conv_in: &Tensor,
        conv_out: &Tensor,
        hyper: &Tensor,
        s: &Scratch,
        ps: &PrefillScratch,
        conv_capture: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.config;
        let ple = cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, ps.m)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        project_mat(ctx, pass, &p.emb, &w.key_proj, &p.key, &s.dequant)?;
        project_mat(ctx, pass, &p.emb, &w.value_proj, &p.value, &s.dequant)?;
        pass.level_barrier(&[&p.key, &p.value])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.key_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.key_n])?;
        ple::ple_gate_value_bf16(
            ctx, pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
        )?;
        pass.level_barrier(&[&p.gated])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.gated,
            &w.norm_conv,
            &p.gated_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.gated_n])?;
        if let Some(keep) = conv_capture {
            copy_words(ctx, pass, &p.gated_n, keep)?;
        }
        ple::ple_conv1d_prefill(
            ctx,
            pass,
            conv_in,
            conv_out,
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            hyper,
            ple.ngram_size,
        )?;
        pass.level_barrier(&[hyper, conv_out])
    }

    #[allow(clippy::too_many_arguments)]
    fn project_branch_out(
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &crate::weights::LinearWeights,
        branch_out: &Tensor,
        dequant: Option<&Tensor>,
        m: usize,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        #[cfg(target_os = "linux")]
        if let Some(hc) = hc_inject {
            if let Some(g) = w.gguf()
                && g.parts.len() == 1
                && crate::kernels::qwen_gguf::gemv_q8_0_hc_inject_supported(
                    ctx,
                    &g.parts[0],
                    x,
                    m,
                    hc.g,
                )
            {
                crate::kernels::qwen_gguf::gemv_q8_0_hc_inject(
                    ctx,
                    pass,
                    x,
                    &g.parts[0],
                    hc,
                    m,
                )?;
                return Ok(true);
            }
            if std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                && let Ok(aw) = w.affine()
                && crate::kernels::skinny::gemm_skinny_quant_hc_inject_supported(
                    aw, x, m, hc.g,
                )
            {
                crate::kernels::skinny::gemm_skinny_quant_hc_inject(
                    ctx, pass, x, aw, hc.hyper, hc.inj, m, hc.g,
                )?;
                return Ok(true);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = hc_inject;
        match dequant {
            Some(dq) => project_mat(ctx, pass, x, w, branch_out, dq)?,
            None => linear_gemv(ctx, pass, w, x, branch_out)?,
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnWeights,
        s: &Scratch,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_windows: &[Tensor; 2],
        conv_slot: usize,
        capture: Option<&Capture>,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        project_stack_or_slices(
            ctx,
            pass,
            &ps.hc.mixed,
            &w.in_proj,
            &ps.stack,
            [
                (&w.in_proj_qkv, &ps.qkv),
                (&w.in_proj_z, &ps.z),
                (&w.in_proj_a, &ps.a),
                (&w.in_proj_b, &ps.b),
            ],
            &s.dequant,
        )?;
        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;
        self.gdn_batched_core(
            ctx,
            pass,
            w,
            ps,
            gdn_state,
            conv_windows,
            conv_slot,
            capture,
        )?;
        Self::project_branch_out(
            ctx,
            pass,
            &ps.gdn_gated,
            &w.out_proj,
            &ps.branch_out,
            Some(&s.dequant),
            ps.m,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_batched_core(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnWeights,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_windows: &[Tensor; 2],
        conv_slot: usize,
        capture: Option<&Capture>,
    ) -> Result<()> {
        self.gdn_batched_core_with_conv(
            ctx,
            pass,
            w,
            ps,
            gdn_state,
            &conv_windows[conv_slot],
            &conv_windows[1 - conv_slot],
            capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_batched_core_with_conv(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnWeights,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        capture: Option<&Capture>,
    ) -> Result<()> {
        let cfg = &self.config;
        #[cfg(target_os = "linux")]
        let rollback = match capture {
            Some(c) => {
                if let Some((sb, gates)) = c.state_before.as_ref() {
                    crate::kernels::gdn::GdnVerifyRollback::Replay {
                        state_before: sb,
                        gates_out: gates,
                    }
                } else if let Some(mid) = c.mid.as_ref() {
                    crate::kernels::gdn::GdnVerifyRollback::Mid(mid)
                } else {
                    crate::kernels::gdn::GdnVerifyRollback::None
                }
            }
            None => crate::kernels::gdn::GdnVerifyRollback::None,
        };
        #[cfg(target_os = "linux")]
        let did_fused_verify = crate::kernels::gdn::gdn_verify_conv_gated_fused(
            ctx,
            pass,
            &ps.qkv,
            conv_in,
            conv_out,
            &w.conv_w,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            gdn_state,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            self.gdn_scale,
            cfg.linear_num_key_heads,
            rollback,
            capture.map(|c| &c.conv_in),
            capture.is_some(),
            cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_verify = false;
        if did_fused_verify {
            return pass.level_barrier(&[&ps.gdn_gated, gdn_state, conv_out]);
        }
        #[cfg(target_os = "linux")]
        ensure!(
            capture.is_none_or(|c| c.state_before.is_none()),
            "GDN replay rollback capture requires fused verify kernel"
        );
        if let Some(c) = capture {
            copy_words(ctx, pass, &ps.qkv, &c.conv_in)?;
        }
        conv1d_prefill(ctx, pass, conv_in, conv_out, &ps.qkv, &w.conv_w, &ps.qkv_conv)?;
        pass.level_barrier(&[&ps.qkv_conv, conv_out])?;
        let staging = ps.gdn_stage.staging();
        gdn_prefill_mid(
            ctx,
            pass,
            &ps.qkv_conv,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            &staging,
            gdn_state,
            &ps.gdn_out,
            self.gdn_scale,
            cfg.linear_num_key_heads,
            capture.and_then(|c| c.mid.as_ref()),
        )?;
        pass.level_barrier(&[&ps.gdn_out, gdn_state])?;
        gated_rmsnorm(
            ctx,
            pass,
            &ps.gdn_out,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        pass.level_barrier(&[&ps.gdn_gated])
    }

    /// Pipelined GDN core that invokes `on_after_mid` right after
    /// `gdn_prefill_mid` (before `gated_rmsnorm`) so an in-flight ANE
    /// `mixer_out(A)` can unpack into `branch_out[A]` and launch its next
    /// sub-chunk concurrently with `gated_rmsnorm(B)`.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_batched_core_with_mid_step<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        w: &GdnWeights,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        on_after_mid: impl FnOnce(ComputePass<'a>) -> Result<ComputePass<'a>>,
    ) -> Result<ComputePass<'a>> {
        let cfg = &self.config;
        conv1d_prefill(
            ctx,
            &pass,
            conv_in,
            conv_out,
            &ps.qkv,
            &w.conv_w,
            &ps.qkv_conv,
        )?;
        pass.level_barrier(&[&ps.qkv_conv, conv_out])?;
        let staging = ps.gdn_stage.staging();
        gdn_prefill_mid(
            ctx,
            &pass,
            &ps.qkv_conv,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            &staging,
            gdn_state,
            &ps.gdn_out,
            self.gdn_scale,
            cfg.linear_num_key_heads,
            None,
        )?;
        pass.level_barrier(&[&ps.gdn_out, gdn_state])?;
        pass = on_after_mid(pass)?;
        gated_rmsnorm(
            ctx,
            &pass,
            &ps.gdn_out,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        pass.level_barrier(&[&ps.gdn_gated])?;
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        s: &Scratch,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        pos: usize,
        rope: Rope<'_>,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        self.attn_batched_theta(
            ctx,
            pass,
            w,
            s,
            ps,
            k_cache,
            v_cache,
            idx_keys,
            blk_keys,
            AttnPos::host(pos),
            self.config.rope_parameters.rope_theta,
            rope,
            hc_inject,
        )
    }

    /// The attention branch over `ps.hc.mixed` at sequence indices
    /// `pos..pos+m` against the given caches, with an explicit RoPE base (the
    /// draft head declares its own) and the rule turning an index into a
    /// rotary position (`rope`). Cache slots and indexer blocks always take
    /// the sequence index.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_batched_theta(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        s: &Scratch,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        // GGUF weights: the four projections in as few GEMVs as they allow.
        let grouped = crate::moe_ffn::gguf_project_sets(
            ctx,
            pass,
            &ps.hc.mixed,
            &[
                (&w.q_proj, &ps.qg),
                (&w.k_proj, &ps.k_new),
                (&w.v_proj, &ps.v_new),
                (&w.indexer.qk_proj, &ps.idx_qk),
            ],
        )?;
        if !grouped {
            project_stack_or_slices(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.qkv_proj,
                &ps.stack,
                [(&w.q_proj, &ps.qg), (&w.k_proj, &ps.k_new), (&w.v_proj, &ps.v_new)],
                &s.dequant,
            )?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                &s.dequant,
            )?;
        }
        pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;
        self.attn_batched_core(
            ctx, pass, w, ps, k_cache, v_cache, idx_keys, blk_keys, at, theta, rope,
        )?;
        Self::project_branch_out(
            ctx,
            pass,
            &ps.attn_gated,
            &w.o_proj,
            &ps.branch_out,
            Some(&s.dequant),
            ps.m,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_batched_core(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
    ) -> Result<()> {
        let cfg = &self.config;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let m = ps.m;
        let idx = &cfg.indexer;
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let pos = at.pos;
        let ratio = idx.compress_ratio;
        #[cfg(target_os = "linux")]
        let fused_qk = hd == 256
            && m <= 65535
            && ctx.max_workgroup_invocations() >= 256
            && matches!(rope, Rope::Delta(_))
            && std::env::var_os("LILY_FUSED_QK_ROWS").is_none_or(|v| v != "0");
        #[cfg(not(target_os = "linux"))]
        let fused_qk = false;
        if fused_qk {
            #[cfg(target_os = "linux")]
            let did_fused_all = if let Rope::Delta(delta) = rope {
                crate::kernels::attention::attn_qkv_qsa_prep_q8(
                    ctx,
                    pass,
                    &ps.qg,
                    &w.q_norm,
                    &ps.q,
                    &ps.gate,
                    &ps.k_new,
                    &w.k_norm,
                    k_cache,
                    &ps.v_new,
                    v_cache,
                    &ps.idx_qk,
                    &w.indexer.q_norm,
                    &ps.idx_q,
                    idx_keys,
                    nq,
                    idx.n_heads,
                    rot,
                    pos,
                    m,
                    theta,
                    eps,
                    delta,
                )?
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let did_fused_all = false;
            if !did_fused_all {
                #[cfg(target_os = "linux")]
                if let Rope::Delta(delta) = rope {
                    q_norm_rope_split_rows(
                        ctx, pass, &ps.qg, &w.q_norm, &ps.q, &ps.gate, rot, pos, theta,
                        eps, delta,
                    )?;
                    k_norm_rope_scatter_rows(
                        ctx, pass, &ps.k_new, &w.k_norm, k_cache, rot, pos, theta, eps,
                        delta,
                    )?;
                }
                scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
                qsa::qsa_prep_q(
                    ctx,
                    pass,
                    &ps.idx_qk,
                    &w.indexer.q_norm,
                    &ps.idx_q,
                    idx.n_heads,
                    rot,
                    pos,
                    theta,
                    eps,
                    rope,
                )?;
                qsa::qsa_scatter_keys(
                    ctx,
                    pass,
                    &ps.idx_qk,
                    idx_keys,
                    idx.n_heads,
                    pos,
                )?;
            }
            pass.level_barrier(&[
                &ps.q,
                &ps.gate,
                &k_cache.values,
                &v_cache.values,
                &ps.idx_q,
                idx_keys,
            ])?;
            let mut wrote_blocks = false;
            match (pos.arg, at.block) {
                (Arg::Const(p), _) => {
                    let first_block = p / ratio;
                    let complete = (p + m) / ratio;
                    if complete > first_block {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            first_block,
                            complete - first_block,
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                        wrote_blocks = true;
                    }
                }
                (Arg::Gpu(_), Some((block, count))) => {
                    ensure!(m == 1, "a GPU-supplied position needs a single row");
                    let first_min = pos.min / ratio;
                    let completed_end = (pos.max + 1) / ratio;
                    if completed_end > first_min {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            Pos::gpu(block, first_min, completed_end - 1),
                            Pos::gpu(count, 0, 1),
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                        wrote_blocks = true;
                    }
                }
                (Arg::Gpu(_), None) => {
                    anyhow::bail!("a GPU-supplied position needs its block words")
                }
            }
            if wrote_blocks {
                pass.level_barrier(&[blk_keys])?;
            }
        } else {
            split_q_gate(ctx, pass, &ps.qg, &ps.q, &ps.gate)?;
            rmsnorm_bf16(
                ctx,
                pass,
                &ps.k_new,
                &w.k_norm,
                &ps.k_new,
                eps,
                NORM_WEIGHT_BIAS,
            )?;
            // Indexer: queries for this chunk, raw keys into the cache.
            qsa::qsa_prep_q(
                ctx,
                pass,
                &ps.idx_qk,
                &w.indexer.q_norm,
                &ps.idx_q,
                idx.n_heads,
                rot,
                pos,
                theta,
                eps,
                rope,
            )?;
            qsa::qsa_scatter_keys(ctx, pass, &ps.idx_qk, idx_keys, idx.n_heads, pos)?;
            pass.level_barrier(&[&ps.q, &ps.gate, &ps.k_new, &ps.idx_q, idx_keys])?;
            rmsnorm_bf16(ctx, pass, &ps.q, &w.q_norm, &ps.q, eps, NORM_WEIGHT_BIAS)?;
            rope_neox(
                ctx,
                pass,
                &ps.k_new,
                cfg.num_key_value_heads,
                rot,
                pos,
                theta,
                rope,
            )?;
            // Block keys for every block this chunk completes.
            match (pos.arg, at.block) {
                (Arg::Const(p), _) => {
                    let first_block = p / ratio;
                    let complete = (p + m) / ratio;
                    if complete > first_block {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            first_block,
                            complete - first_block,
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                    }
                }
                (Arg::Gpu(_), Some((block, count))) => {
                    // The GPU decided whether this single row completes a block;
                    // regardless of how many blocks [pos.min, pos.max] spans (e.g.
                    // deeper speculative chains with drafts >= ratio), one row
                    // completes at most one block and the dispatch is gated by
                    // `count` (0 or 1).
                    ensure!(m == 1, "a GPU-supplied position needs a single row");
                    let first_min = pos.min / ratio;
                    let completed_end = (pos.max + 1) / ratio;
                    if completed_end > first_min {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            Pos::gpu(block, first_min, completed_end - 1),
                            Pos::gpu(count, 0, 1),
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                    }
                }
                (Arg::Gpu(_), None) => {
                    anyhow::bail!("a GPU-supplied position needs its block words")
                }
            }
            pass.level_barrier(&[&ps.q, &ps.k_new, blk_keys])?;
            rope_neox(ctx, pass, &ps.q, nq, rot, pos, theta, rope)?;
            scatter_kv(ctx, pass, k_cache, &ps.k_new, pos)?;
            scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
            pass.level_barrier(&[&ps.q, &k_cache.values, &v_cache.values])?;
        }
        // The caches the dense kernel reads for a window of `len` rows: the
        // bf16 caches themselves, or a q8 cache's window staged as bf16 (the
        // tensor-op kernel takes bf16 device tensors only).
        let dense_kv = |len: usize| -> Result<(&Tensor, &Tensor)> {
            match &ps.kv_staging {
                None => Ok((&k_cache.values, &v_cache.values)),
                Some([ks, vs]) => {
                    match k_cache.kv().format()? {
                        KvFormat::Q8 => {
                            kv_dequant_q8(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_q8(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Nvfp4 => {
                            kv_dequant_nvfp4(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_nvfp4(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Bf16 => unreachable!("bf16 has no kv_staging"),
                    }
                    pass.level_barrier(&[ks, vs])?;
                    Ok((ks, vs))
                }
            }
        };
        // Dense attention over that window: a few rows (the verify pass)
        // split the keys across threadgroups, a chunk walks them in the
        // prefill kernel.
        let dense_attn =
            |q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor| -> Result<()> {
                #[cfg(target_os = "linux")]
                if ctx.matrix_units()
                    && q.shape()[0] <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && ps.attn_rows_split.numel()
                        >= sdpa_rows_split_scratch_numel(
                            q.shape()[0],
                            nq,
                            hd,
                            pos.max + q.shape()[0],
                        )
                {
                    return sdpa_rows_split(
                        ctx,
                        pass,
                        q,
                        k,
                        v,
                        out,
                        pos,
                        self.attn_scale,
                        &ps.attn_rows_split,
                    );
                }
                sdpa_prefill(ctx, pass, q, k, v, out, pos, self.attn_scale)
            };

        let try_dense_split_q8 = |q: &Tensor, out: &Tensor| -> Result<bool> {
            #[cfg(target_os = "linux")]
            {
                let q_rows = q.shape()[0];
                if !ctx.matrix_units()
                    && m <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && k_cache.scales.is_some()
                    && q_rows <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && 32 * (nq / cfg.num_key_value_heads)
                        <= ctx.max_workgroup_invocations()
                    && ps.attn_rows_split.numel()
                        >= sdpa_rows_split_q8_scratch_numel(
                            q_rows,
                            nq,
                            hd,
                            pos.max + q_rows,
                        )
                {
                    match k_cache.kv().format()? {
                        KvFormat::Q8 => {
                            sdpa_rows_split_q8(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        KvFormat::Nvfp4 => {
                            sdpa_rows_split_nvfp4(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        KvFormat::Bf16 => {}
                    }
                }
            }
            let _ = (q, out);
            Ok(false)
        };

        // A verification pass may straddle the dense/sparse boundary.
        // Match the decode kernel for each prefix and gate each row once.
        // With a gated dense prefix, at most MAX_DRAFTS sparse rows
        // remain. They must use Split so they too are gated in place.
        const { assert!(MAX_DRAFTS < qsa::QSA_QUERY_MIN_ROWS) };
        let dense_rows = idx.dense_limit().saturating_sub(pos.max).min(m);
        #[cfg(target_os = "linux")]
        let dense_gated = if ps.verify
            && ctx.matrix_units()
            && dense_rows > 0
            && k_cache.scales.is_some()
            && hd == 256
            && ctx.max_workgroup_invocations() >= 256
            && pos.max + dense_rows < crate::kernels::attention::GQA_FOLD_MIN_CONTEXT
            && let Arg::Const(base) = pos.arg
        {
            crate::kernels::attention::sdpa_verify_q8_gated(
                ctx,
                pass,
                &prefix_rows(&ps.q, dense_rows)?,
                k_cache,
                v_cache,
                &prefix_rows(&ps.gate, dense_rows)?,
                &prefix_rows(&ps.attn_gated, dense_rows)?,
                base,
                self.attn_scale,
                &ps.attn_rows_split,
            )?;
            if dense_rows == m {
                return pass.level_barrier(&[&ps.attn_gated]);
            }
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let dense_gated = false;

        if pos.max + m <= idx.dense_limit() {
            // Every query sees at most the budget: the selection is the whole
            // causal window, so the dense kernel is exact.
            if !try_dense_split_q8(&ps.q, &ps.attn_o)? {
                let (k_dense, v_dense) = dense_kv(pos.max + m)?;
                dense_attn(&ps.q, k_dense, v_dense, &ps.attn_o)?;
            }
        } else {
            // Rows whose causal window still fits the budget select every
            // visible block, so the dense kernel is exact for them: the
            // chunk's prefix up to the dense limit (empty when the chunk
            // starts past it). The rest goes through the indexer.
            let sparse_rows = m.saturating_sub(dense_rows);
            let will_use_query = sparse_rows > 0
                && matches!(
                    ps.qsa.route.for_rows(sparse_rows.min(ps.qsa.n_sel.numel())),
                    SparseAttnRoute::Query
                );
            // On Linux matrix-unit GPUs, stage the Q8 KV cache into BF16 once
            // per layer when sparse attention will run the query kernel and the
            // cache fits in `kv_staging` (up to 16K tokens, 32 MB): `kv_dequant_q8`
            // takes ~0.05 ms/layer and lets both dense and sparse Flash Attention
            // read BF16 directly without inner-loop Q8 dequantization. Small
            // verify/draft batches (`SparseAttnRoute::Split`) read Q8 directly and
            // must not pay the staging cost.
            let stage_sparse_bf16 = cfg!(target_os = "linux")
                && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                && will_use_query
                && ps
                    .kv_staging
                    .as_ref()
                    .is_some_and(|[ks, _]| pos.max + m <= ks.shape()[1])
                && std::env::var_os("LILY_QSA_STAGE_BF16").is_none_or(|v| v != "0");
            let staged_kv: Option<(&Tensor, &Tensor)> =
                if stage_sparse_bf16 { Some(dense_kv(pos.max + m)?) } else { None };
            if dense_rows > 0 && !dense_gated {
                let q = ps.q.view(0, &[dense_rows, nq, hd])?;
                let out = ps.attn_o.view(0, &[dense_rows, nq, hd])?;
                if staged_kv.is_some() || !try_dense_split_q8(&q, &out)? {
                    let (k_dense, v_dense) = match staged_kv {
                        Some(kv) => kv,
                        None => dense_kv(pos.max + dense_rows)?,
                    };
                    dense_attn(&q, k_dense, v_dense, &out)?;
                }
            }
            let mut gated_in_place = false;
            let qb_cap = ps.qsa.n_sel.numel();
            for q0 in (dense_rows..m).step_by(qb_cap) {
                let qb = qb_cap.min(m - q0);
                let base = pos.offset(q0)?;
                let nb_max = qsa::visible_blocks(base.max + qb - 1, idx.compress_ratio);
                let idx_q = ps.idx_q.view(
                    q0 * idx.n_heads * INDEXER_D,
                    &[qb, idx.n_heads, INDEXER_D],
                )?;
                let q = ps.q.view(q0 * nq * hd, &[qb, nq, hd])?;
                let out = ps.attn_o.view(q0 * nq * hd, &[qb, nq, hd])?;
                qsa::qsa_scores(
                    ctx,
                    pass,
                    &idx_q,
                    blk_keys,
                    &ps.qsa.scores,
                    idx.n_heads,
                    nb_max,
                    base,
                    idx.compress_ratio,
                )?;
                pass.level_barrier(&[&ps.qsa.scores])?;
                qsa::qsa_select_blocks(
                    ctx,
                    pass,
                    &ps.qsa.scores,
                    &ps.qsa.sel,
                    &ps.qsa.n_sel,
                    qb,
                    nb_max,
                    base,
                    idx.compress_ratio,
                    idx.block_topk(),
                )?;
                pass.level_barrier(&[&ps.qsa.sel, &ps.qsa.n_sel])?;
                match ps.qsa.route.for_rows(qb) {
                    SparseAttnRoute::Split
                        if dense_gated || (dense_rows == 0 && qb == m) =>
                    {
                        qsa::qsa_attention_bf16_gated(
                            ctx,
                            pass,
                            &q,
                            k_cache,
                            v_cache,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &ps.gate.view(q0 * nq * hd, &[qb, nq, hd])?,
                            &ps.attn_gated.view(q0 * nq * hd, &[qb, nq, hd])?,
                            &out,
                            &ps.qsa.split_scratch(),
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?;
                        gated_in_place = true;
                    }
                    SparseAttnRoute::Split => qsa::qsa_attention(
                        ctx,
                        pass,
                        &q,
                        k_cache,
                        v_cache,
                        &ps.qsa.sel,
                        &ps.qsa.n_sel,
                        &out,
                        &ps.qsa.split_scratch(),
                        qb,
                        idx.block_topk(),
                        idx.compress_ratio,
                        base,
                        self.attn_scale,
                    )?,
                    SparseAttnRoute::Query => match staged_kv {
                        Some((ks, vs)) => qsa::qsa_attention_query(
                            ctx,
                            pass,
                            &q,
                            ks,
                            vs,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &out,
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?,
                        None if k_cache.kv().format()? == KvFormat::Nvfp4
                            || (!ctx.matrix_units()
                                && k_cache.scales.is_some()
                                && !ctx.shader_int8()) =>
                        {
                            qsa::qsa_attention(
                                ctx,
                                pass,
                                &q,
                                k_cache,
                                v_cache,
                                &ps.qsa.sel,
                                &ps.qsa.n_sel,
                                &out,
                                &ps.qsa.split_scratch(),
                                qb,
                                idx.block_topk(),
                                idx.compress_ratio,
                                base,
                                self.attn_scale,
                            )?
                        }
                        None => qsa::qsa_attention_query(
                            ctx,
                            pass,
                            &q,
                            k_cache,
                            v_cache,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &out,
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?,
                    },
                }
                // The next sub-batch reuses the score and selection scratch.
                if q0 + qb < m {
                    pass.level_barrier(&[&out])?;
                }
            }
            if gated_in_place {
                return pass.level_barrier(&[&ps.attn_gated]);
            }
        }
        pass.level_barrier(&[&ps.attn_o])?;
        sigmoid_mul_bf16(ctx, pass, &ps.gate, &ps.attn_o, &ps.attn_gated)?;
        pass.level_barrier(&[&ps.attn_gated])
    }

    // --- draft head -----------------------------------------------------------

    /// Runs the draft head over the chunk during prefill so its caches keep up
    /// with the trunk: row `j` pairs the trunk hidden of token `pos+j-1` with
    /// token `pos+j` (the previous chunk's last hidden comes from the state;
    /// at position 0 there is no earlier hidden, so that row is skipped).
    /// Afterwards the state's hidden holds the chunk's last row. Row `j`'s
    /// token is `pos+j`; when that is an image placeholder the head is fed
    /// the image's row instead of the placeholder's embedding (`images`), as
    /// the trunk was.
    ///
    /// Only the head's cache writes are ever read again: the state's hidden
    /// is overwritten with the trunk's right after, and the speculative
    /// step's head work runs its own full block. So the catch-up stops after
    /// them ([`Self::mtp_block_caches`]): no query, attention, output
    /// projection, injects or MoE. The caches come out bit-identical to the
    /// full block's (measured 2 to 4 % less prefill wall time, 2026-10).
    #[allow(clippy::too_many_arguments)]
    fn mtp_catch_up(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpWeights,
        mst: &MtpState,
        pos: usize,
        s: &Scratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        images: &[ImageEmbeds<'_>],
    ) -> Result<()> {
        let wide = self.config.hc_width();
        let m = ps.m;
        let hidden_in = ps
            .mtp_hidden_in
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft head without prefill scratch"))?;
        let (rows, pos0) = if pos > 0 { (m, pos - 1) } else { (m - 1, 0) };
        if rows > 0 {
            if pos > 0 {
                copy_words(ctx, pass, &mst.hidden, &hidden_in.view(0, &[wide])?)?;
                if m > 1 {
                    copy_words(
                        ctx,
                        pass,
                        &ps.hyper.view(0, &[m - 1, wide])?,
                        &hidden_in.view(wide, &[m - 1, wide])?,
                    )?;
                }
            } else {
                copy_words(
                    ctx,
                    pass,
                    &ps.hyper.view(0, &[m - 1, wide])?,
                    &hidden_in.view(0, &[m - 1, wide])?,
                )?;
            }
            let (ids, first_token) = if pos > 0 {
                (ps.ids.view(0, &[m])?, pos)
            } else {
                (ps.ids.view(1, &[m - 1])?, 1)
            };
            let overrides =
                row_overrides(images, first_token, rows, self.config.hidden_size)?;
            pass.level_barrier(&[hidden_in])?;
            let ps_rows = ps.rows(rows)?;
            let hidden = hidden_in.view(0, &[rows, wide])?;
            // With a paged embedding the chunk's x holds its own tokens'
            // rows (staged for the trunk, which read them at the pass's
            // start): they are the catch-up's ids, shifted by one in the
            // first chunk, so the draft head embeds them exactly instead of
            // from its narrow rows.
            let x_staged = self.weights.embed_paged.is_some();
            if x_staged && pos == 0 {
                let h = self.config.hidden_size;
                let shifted = ps.branch_out.view(0, &[rows, h])?;
                copy_words(ctx, pass, &ps.x.view(h, &[rows, h])?, &shifted)?;
                pass.level_barrier(&[&shifted])?;
                copy_words(ctx, pass, &shifted, &ps_rows.x)?;
            }
            self.mtp_block_caches(
                ctx, pass, mtp, mst, &hidden, &ids, pos0, s, &ps_rows, rope,
                &overrides, x_staged,
            )?;
        }
        // The chunk's last trunk hidden pairs with the next token, whenever
        // it arrives. (Ordered after the reads above by the block's barriers,
        // or trivially when no row ran.)
        copy_words(ctx, pass, &ps.hyper.view((m - 1) * wide, &[wide])?, &mst.hidden)?;
        pass.level_barrier(&[&mst.hidden])
    }

    /// The draft head's block over `rows` inputs: `hidden` (`[rows, G*H]`
    /// trunk or head residuals) and `ids` (`[rows]`, the tokens following
    /// them) become the head's residual in `ps.mtp_hyper`, and the block runs
    /// at head positions `pos0..pos0+rows` against the head's caches, roped
    /// by `rope`; `overrides` are the image rows standing in for placeholder
    /// ids among `ids`; with `x_staged`, `ps.x` already holds the ids' rows.
    /// Leaves `ps.mtp_hyper` ordered.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mtp_block(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpWeights,
        mst: &MtpState,
        hidden: &Tensor,
        ids: &Tensor,
        pos0: AttnPos<'_>,
        s: &Scratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let hyper =
            self.mtp_input(ctx, pass, mtp, hidden, ids, s, ps, overrides, x_staged)?;
        let theta = self.mtp_theta();

        // The block itself: a trunk-style attention layer with its own RoPE base.
        let Mixer::Attn(w) = &mtp.layer.mixer else {
            anyhow::bail!("draft head block is not attention")
        };
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = &mst.layer
        else {
            anyhow::bail!("draft head state is not attention")
        };
        self.hc_read_batched(ctx, pass, &mtp.layer.attn_hc, hyper, s, ps)?;
        let mtp_fuse = ps.m <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE;
        let mtp_hc = mtp_fuse.then_some(crate::kernels::qwen_gguf::HcInjectTarget {
            hyper,
            inj: &ps.hc.inj,
            g,
        });
        let attn_injected = self.attn_batched_theta(
            ctx, pass, w, s, ps, k_cache, v_cache, idx_keys, blk_keys, pos0, theta,
            rope, mtp_hc,
        )?;
        if attn_injected {
            pass.level_barrier(&[hyper])?;
            self.hc_read_batched_after(
                ctx,
                pass,
                &mtp.layer.mlp_hc,
                hyper,
                s,
                ps,
                false,
            )?;
        } else {
            pass.level_barrier(&[&ps.branch_out])?;
            self.hc_read_batched_after(
                ctx,
                pass,
                &mtp.layer.mlp_hc,
                hyper,
                s,
                ps,
                true,
            )?;
        }
        let moe_injected = prefill_moe(
            ctx,
            pass,
            &moe_dims(cfg),
            &mtp.layer.ffn,
            &PrefillMoeIo {
                x: &ps.hc.mixed,
                out: &ps.branch_out,
                stack: &ps.stack,
                mlp_gate: &ps.mlp_gate,
                mlp_up: &ps.mlp_up,
                mlp_act: &ps.mlp_act,
                dequant: &s.dequant,
                hc_inject: mtp_hc,
            },
            &ps.moe,
        )?;
        if moe_injected {
            pass.level_barrier(&[hyper])
        } else {
            pass.level_barrier(&[&ps.branch_out])?;
            hc_inject_bf16(ctx, pass, hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
            pass.level_barrier(&[hyper])
        }
    }

    /// The draft head's RoPE base (its own when the config declares one).
    pub(super) fn mtp_theta(&self) -> f32 {
        let cfg = &self.config;
        cfg.mtp.map_or(cfg.rope_parameters.rope_theta, |m| m.rope_theta)
    }

    /// The draft head's input over `ps.m` rows: `hidden` (`[rows, G*H]`)
    /// and `ids` become the residual (per stream `fc_hidden(norm(stream))`
    /// plus the broadcast `fc_embedding(norm(embed(id)))`) in
    /// `ps.mtp_hyper`, which is returned ordered. `overrides` replace
    /// placeholder rows' embeddings.
    #[allow(clippy::too_many_arguments)]
    fn mtp_input<'p>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpWeights,
        hidden: &Tensor,
        ids: &Tensor,
        s: &Scratch,
        ps: &'p PrefillScratch,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<&'p Tensor> {
        let cfg = &self.config;
        let (h, g, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        let rows = ps.m;
        ensure!(
            hidden.shape() == [rows, g * h] && ids.numel() == rows,
            "draft head input shape mismatch"
        );
        let hyper = ps
            .mtp_hyper
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft head without scratch"))?;

        // Per stream: fc_hidden(norm(stream)); shared: fc_embedding(norm(emb)).
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hidden,
            &mtp.norm_hidden,
            &ps.hc.hn,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        // `x_staged`: `ps.x` already holds these ids' rows (a paged
        // embedding's rows staged by the host or picked from them).
        if !x_staged {
            self.embed_draft_rows(ctx, pass, ids, &ps.x)?;
        }
        if !overrides.is_empty() {
            pass.level_barrier(&[&ps.x])?;
            override_rows(ctx, pass, &ps.x, overrides, h)?;
        }
        pass.level_barrier(&[&ps.hc.hn, &ps.x])?;
        let hn_streams = ps.hc.hn.view(0, &[rows * g, h])?;
        let hyper_streams = hyper.view(0, &[rows * g, h])?;
        project_mat(
            ctx,
            pass,
            &hn_streams,
            &mtp.fc_hidden,
            &hyper_streams,
            &s.dequant,
        )?;
        rmsnorm_bf16(
            ctx,
            pass,
            &ps.x,
            &mtp.norm_embedding,
            &ps.x,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[hyper, &ps.x])?;
        project_mat(ctx, pass, &ps.x, &mtp.fc_embedding, &ps.branch_out, &s.dequant)?;
        pass.level_barrier(&[&ps.branch_out])?;
        hc_broadcast_bf16(ctx, pass, &ps.branch_out, &ps.hc.up, h, g)?;
        pass.level_barrier(&[&ps.hc.up])?;
        add_bf16(ctx, pass, hyper, &ps.hc.up, hyper)?;
        pass.level_barrier(&[hyper])?;
        Ok(hyper)
    }

    /// The catch-up's block: what [`Self::mtp_block`]
    /// writes into the head's caches at sequence indices `pos0..pos0+ps.m`,
    /// and nothing else. The head's input and its attention read run as in
    /// the full block (they produce the attention layer's input), then
    /// [`Self::attn_cache_writes`]. The residual left in `ps.mtp_hyper` is
    /// the block's input, not its output, so only a catch-up, which never
    /// reads it, may call this.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mtp_block_caches(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpWeights,
        mst: &MtpState,
        hidden: &Tensor,
        ids: &Tensor,
        pos0: usize,
        s: &Scratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<()> {
        let hyper =
            self.mtp_input(ctx, pass, mtp, hidden, ids, s, ps, overrides, x_staged)?;
        let Mixer::Attn(w) = &mtp.layer.mixer else {
            anyhow::bail!("draft head block is not attention")
        };
        self.hc_read_batched(ctx, pass, &mtp.layer.attn_hc, hyper, s, ps)?;
        self.attn_cache_writes(ctx, pass, w, s, ps, &mst.layer, pos0, rope)
    }

    /// The cache writes of [`Self::attn_batched_theta`] over `ps.hc.mixed`
    /// at sequence indices `pos..pos+m` and the draft head's RoPE base, with
    /// the same kernels on the same inputs: K and V projected (their slices
    /// of `qkv_proj`; the fused stack is taken only when every slice picks
    /// the stack's skinny variant, so a slice alone reduces exactly as in
    /// the stack), K normed and roped, both scattered into the caches, the
    /// indexer's raw keys scattered and the block keys of every block the
    /// rows complete. No query, attention, output gate or output
    /// projection: `ps.branch_out` is not written. Leaves the caches
    /// ordered.
    #[allow(clippy::too_many_arguments)]
    fn attn_cache_writes(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        s: &Scratch,
        ps: &PrefillScratch,
        layer: &LayerState,
        pos: usize,
        rope: Rope<'_>,
    ) -> Result<()> {
        let cfg = &self.config;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let m = ps.m;
        let idx = &cfg.indexer;
        let theta = self.mtp_theta();
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = layer else {
            anyhow::bail!("draft head state is not attention")
        };

        let grouped = crate::moe_ffn::gguf_project_sets(
            ctx,
            pass,
            &ps.hc.mixed,
            &[
                (&w.k_proj, &ps.k_new),
                (&w.v_proj, &ps.v_new),
                (&w.indexer.qk_proj, &ps.idx_qk),
            ],
        )?;
        if !grouped {
            project_mat(ctx, pass, &ps.hc.mixed, &w.k_proj, &ps.k_new, &s.dequant)?;
            project_mat(ctx, pass, &ps.hc.mixed, &w.v_proj, &ps.v_new, &s.dequant)?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                &s.dequant,
            )?;
        }
        pass.level_barrier(&[&ps.k_new, &ps.v_new, &ps.idx_qk])?;
        rmsnorm_bf16(
            ctx,
            pass,
            &ps.k_new,
            &w.k_norm,
            &ps.k_new,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        qsa::qsa_scatter_keys(ctx, pass, &ps.idx_qk, idx_keys, idx.n_heads, pos)?;
        pass.level_barrier(&[&ps.k_new, idx_keys])?;
        rope_neox(
            ctx,
            pass,
            &ps.k_new,
            cfg.num_key_value_heads,
            rot,
            pos,
            theta,
            rope,
        )?;
        // Block keys for every block this chunk completes.
        let ratio = idx.compress_ratio;
        let first_block = pos / ratio;
        let complete = (pos + m) / ratio;
        if complete > first_block {
            qsa::qsa_block_keys(
                ctx,
                pass,
                idx_keys,
                &w.indexer.k_norm,
                blk_keys,
                ratio,
                first_block,
                complete - first_block,
                rot,
                theta,
                eps,
                rope,
            )?;
        }
        pass.level_barrier(&[&ps.k_new, blk_keys])?;
        scatter_kv(ctx, pass, k_cache, &ps.k_new, pos)?;
        scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
        pass.level_barrier(&[&k_cache.values, &v_cache.values])
    }

    // --- decode -------------------------------------------------------------

    /// Encodes one concurrent-dispatch decode graph at `state.pos`. The
    /// concurrent encoder has no implicit dispatch ordering: `level_barrier`
    /// marks every true inter-level data edge.
    /// Encodes one trunk decoder layer for single-token decode.
    #[allow(clippy::too_many_arguments)]
    fn encode_decode_layer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DecodeState,
        s: &Scratch,
        layer_index: usize,
        park: Option<u64>,
        mut pending_inject: bool,
        allow_defer_next: bool,
        record_logs: bool,
    ) -> Result<bool> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let conv_slot = state.conv_slot;
        let layer = &self.weights.layers[layer_index];
        let lstate = &state.layers[layer_index];

        if let (Some(ple_w), Some(ple_s), Some(pst)) = (&layer.ple, &s.ple, &state.ple)
        {
            if let Some(value) = park.filter(|_| s.embed_row.is_none()) {
                // First use of host-staged data: the n-gram rows. The
                // embedding and the layers above ran while the host
                // read the token and staged them.
                s.sync.encode_wait(pass, value)?;
            }
            if !crate::ablate::on(crate::ablate::Group::Ple) {
                self.ple_decode(ctx, pass, ple_w, ple_s, pst, conv_slot, s)?;
            }
        }

        self.hc_read_decode_after(ctx, pass, &layer.attn_hc, s, pending_inject)?;
        pending_inject = false;
        if record_logs
            && let (Some(df), Some(dsc)) = (&self.weights.dflash2, &s.dflash2)
            && let Some(tap) = df.config.tap_index_at_layer_entry(layer_index)
        {
            crate::kernels::dflash2::pack_aux_bf16(
                ctx,
                pass,
                &s.hc.mixed,
                &dsc.aux_verify,
                h,
                df.config.target_layer_ids.len(),
                tap,
                0,
                1,
            )?;
        }
        let decode_hc = (!crate::ablate::on(crate::ablate::Group::Inject)).then_some(
            crate::kernels::qwen_gguf::HcInjectTarget {
                hyper: &s.hyper,
                inj: &s.hc.inj,
                g,
            },
        );
        let mixer_injected = match (&layer.mixer, lstate) {
            (Mixer::Gdn(w), LayerState::Gdn { state, conv_windows }) => self
                .gdn_decode_branch(
                    ctx,
                    pass,
                    w,
                    s,
                    state,
                    &conv_windows[conv_slot],
                    decode_hc,
                )?,
            (
                Mixer::Attn(w),
                LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
            ) => self.attn_decode_branch(
                ctx,
                pass,
                w,
                s,
                k_cache,
                v_cache,
                idx_keys,
                blk_keys,
                state.pos,
                state.rope_delta,
                decode_hc,
            )?,
            _ => anyhow::bail!("layer/state kind mismatch"),
        };
        let defer_attn_inject = if mixer_injected {
            pass.level_barrier(&[&s.hyper])?;
            false
        } else {
            pass.level_barrier(&[&s.branch_out])?;
            let defer = !crate::ablate::on(crate::ablate::Group::Inject)
                && !crate::ablate::on(crate::ablate::Group::Hc)
                && self.hc_read_fast_supported(
                    ctx,
                    &layer.mlp_hc,
                    &s.hyper,
                    &s.hc,
                    Some(&s.branch_out),
                );
            if !defer && !crate::ablate::on(crate::ablate::Group::Inject) {
                hc_inject_bf16(ctx, pass, &s.hyper, &s.branch_out, &s.hc.inj, h, g)?;
                pass.level_barrier(&[&s.hyper])?;
            }
            defer
        };

        self.hc_read_decode_after(ctx, pass, &layer.mlp_hc, s, defer_attn_inject)?;
        let moe_hc = (!record_logs
            || (s.expert_pred.is_none()
                && s.expert_log.is_none()
                && s.trunk_log.is_none()))
        .then_some(decode_hc)
        .flatten();
        let moe_injected = decode_moe(
            ctx,
            pass,
            &moe_dims(cfg),
            &layer.ffn,
            &DecodeMoeIo {
                x: &s.hc.mixed,
                out: &s.branch_out,
                mlp_gu: &s.mlp_gu,
                mlp_gate: &s.mlp_gate,
                mlp_up: &s.mlp_up,
                mlp_act: &s.mlp_act,
                hc_inject: moe_hc,
            },
            &s.moe,
        )?;
        let hc_mean_tap = record_logs
            .then(|| {
                s.dflash2.as_ref().and_then(|dsc| {
                    self.weights.dflash2.as_ref().and_then(|df| {
                        df.config
                            .tap_index_at_layer_exit(layer_index)
                            .map(|tap| (df, dsc, tap))
                    })
                })
            })
            .flatten();
        if moe_injected {
            pass.level_barrier(&[&s.hyper])?;
            if let Some((df, dsc, tap)) = hc_mean_tap {
                crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                    ctx,
                    pass,
                    &s.hyper,
                    &dsc.aux_verify,
                    h,
                    g,
                    df.config.target_layer_ids.len(),
                    tap,
                    0,
                    1,
                )?;
                pass.level_barrier(&[&dsc.aux_verify])?;
            }
        } else {
            pass.level_barrier(&[&s.branch_out])?;
            if record_logs {
                self.encode_read_check(
                    ctx,
                    pass,
                    s,
                    layer_index,
                    &s.hyper,
                    state.pos,
                    1,
                    true,
                )?;
            }
            let next_hc = if layer_index + 1 < self.weights.layers.len() {
                self.weights.layers[layer_index + 1]
                    .ple
                    .is_none()
                    .then_some(&self.weights.layers[layer_index + 1].attn_hc)
            } else {
                Some(&self.weights.final_mixer)
            };
            let defer_mlp_inject = allow_defer_next
                && !crate::ablate::on(crate::ablate::Group::Inject)
                && !crate::ablate::on(crate::ablate::Group::Hc)
                && (!record_logs || (s.expert_log.is_none() && s.trunk_log.is_none()))
                && hc_mean_tap.is_none()
                && next_hc.is_some_and(|hc| {
                    self.hc_read_fast_supported(
                        ctx,
                        hc,
                        &s.hyper,
                        &s.hc,
                        Some(&s.branch_out),
                    )
                });
            if defer_mlp_inject {
                pending_inject = true;
            } else {
                if !crate::ablate::on(crate::ablate::Group::Inject) {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &s.hyper,
                        &s.branch_out,
                        &s.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&s.hyper])?;
                }
                if let Some((df, dsc, tap)) = hc_mean_tap {
                    crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                        ctx,
                        pass,
                        &s.hyper,
                        &dsc.aux_verify,
                        h,
                        g,
                        df.config.target_layer_ids.len(),
                        tap,
                        0,
                        1,
                    )?;
                    pass.level_barrier(&[&dsc.aux_verify])?;
                }
                if record_logs {
                    self.encode_routing_log(
                        ctx,
                        pass,
                        s,
                        layer_index,
                        &s.hc.mixed,
                        &s.hyper,
                        &s.moe.indices,
                        state.pos,
                        1,
                        true,
                    )?;
                }
            }
        }
        Ok(pending_inject)
    }

    /// Encodes the token embedding + 4-stream HC broadcast for one decode step.
    fn encode_decode_embed(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        slot_in: usize,
        park: Option<u64>,
    ) -> Result<()> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let ids = s.next_token.view(slot_in, &[1])?;
        match &s.embed_row {
            // A paged embedding: the host stages the token's row once it has
            // read the token, so a parked step waits for its release here,
            // before the first level, rather than before the n-gram gather.
            Some(row) => {
                if let Some(value) = park {
                    s.sync.encode_wait(pass, value)?;
                }
                copy_words(ctx, pass, row, &s.x)?;
            }
            None => embed_rows(ctx, pass, &self.weights.embed_tokens, &ids, &s.x)?,
        }
        pass.level_barrier(&[&s.x])?;
        hc_broadcast_bf16(ctx, pass, &s.x, &s.hyper, h, g)?;
        pass.level_barrier(&[&s.hyper])
    }

    /// Encodes the final mixer, LM head, sampling, and completion signal for
    /// one decode step.
    #[allow(clippy::too_many_arguments)]
    fn encode_decode_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DecodeState,
        s: &Scratch,
        slot_out: usize,
        draw: Draw<'_>,
        pending_inject: bool,
    ) -> Result<()> {
        self.hc_read_decode_after(
            ctx,
            pass,
            &self.weights.final_mixer,
            s,
            pending_inject,
        )?;
        if !crate::ablate::on(crate::ablate::Group::Head) {
            linear_gemv(ctx, pass, &self.weights.lm_head, &s.hc.mixed, &s.logits)?;
            pass.level_barrier(&[&s.logits])?;
        }
        let out = s.next_token.view(slot_out, &[1])?;
        sample_f32(ctx, pass, &s.logits, &s.sampler, draw.params, draw.step, &out)?;
        pass.level_barrier(&[&s.next_token])?;
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.weights.dflash2, &state.dflash2, &s.dflash2)
        {
            // Plain decode does not update `blk.40` MTP's caches, so disable
            // hybrid fallback to MTP on this state until reset/restored cleanly.
            if let Some(h) = &state.hybrid {
                h.invalidate_mtp();
            }
            pass.level_barrier(&[&dsc.aux_verify])?;
            df.materialize_ctx(
                ctx,
                pass,
                dst,
                dsc,
                &dsc.aux_verify,
                1,
                Arg::Const(1),
                state.pos,
                0,
                &s.dequant,
            )?;
        }
        s.sync.signal_done(pass)
    }

    /// Encodes the full single-token decode graph into one compute pass (used
    /// for unlooped decode, fixed-depth looped decode, warm-up, and probes).
    #[allow(clippy::too_many_arguments)]
    fn encode_decode_graph(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DecodeState,
        s: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
        park: Option<u64>,
    ) -> Result<()> {
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let conv_slot = state.conv_slot;
        self.set_cache_position(Some(state.pos));

        self.encode_decode_embed(ctx, pass, s, slot_in, park)?;

        let mut pending_inject = false;
        let num_layers = self.weights.layers.len();
        if let Some(sidecar) =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let ld = s.loop_decode.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_decode scratch missing for looped decode")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;
            for lid in 0..cs {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    pass,
                    state,
                    s,
                    lid,
                    park,
                    pending_inject,
                    lid + 1 < cs,
                    true,
                )?;
            }
            copy_words(ctx, pass, &s.hyper, &ld.anchor_h)?;
            pass.level_barrier(&[&ld.anchor_h, &s.hyper])?;
            sidecar.snapshot_pre_decode(ctx, pass, &state.layers, conv_slot, ld)?;

            for lid in cs..ce {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    pass,
                    state,
                    s,
                    lid,
                    None,
                    pending_inject,
                    lid + 1 < ce,
                    true,
                )?;
            }
            sidecar.barrier_core_state(pass, &state.layers, conv_slot, true)?;
            sidecar.snapshot_p1_decode(
                ctx,
                pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            copy_words(ctx, pass, &s.hyper, &ld.s_prev)?;
            if sidecar.adaptive {
                copy_words(ctx, pass, &s.hyper, &ld.out_h)?;
                loop_hc_syndrome(ctx, pass, &s.hyper, &ld.syn1, 1, h, g)?;
                pass.level_barrier(&[&ld.s_prev, &ld.out_h, &ld.syn1, &s.hyper])?;
            } else {
                pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
            }

            let extra = sidecar.num_passes - 1;
            let work = ld.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_decode(ctx, pass, &state.layers, conv_slot, ld)?;
                sidecar.apply_entry(
                    ctx,
                    pass,
                    pass_idx,
                    &ld.anchor_h,
                    &ld.s_prev,
                    &s.hyper,
                    &work,
                    1,
                    false,
                )?;
                for lid in cs..ce {
                    if sidecar.has_mixer(lid) {
                        sidecar.apply_mixer(
                            ctx, pass, pass_idx, lid, &s.hyper, &ld.s_prev, &work, 1,
                            false,
                        )?;
                    }
                    let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                    pending_inject = self.encode_decode_layer(
                        ctx,
                        pass,
                        state,
                        s,
                        lid,
                        None,
                        pending_inject,
                        allow_defer,
                        false,
                    )?;
                }
                sidecar.barrier_core_state(pass, &state.layers, conv_slot, true)?;
                if sidecar.adaptive {
                    if pass_idx == 0 {
                        copy_words(ctx, pass, &s.hyper, &ld.s_prev)?;
                        loop_hc_syndrome(ctx, pass, &s.hyper, &ld.syn2, 1, h, g)?;
                        loop_select_rows(
                            ctx,
                            pass,
                            &ld.out_h,
                            &s.hyper,
                            &ld.syn1,
                            &ld.syn1,
                            1,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &ld.s_prev, &ld.syn2, &ld.out_h, &s.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            pass,
                            &s.hyper,
                            &ld.out_h,
                            &ld.syn1,
                            &ld.syn2,
                            1,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[&s.hyper, &ld.out_h])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, pass, &s.hyper, &ld.s_prev)?;
                    pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
                }
            }
            sidecar.restore_p1_decode(
                ctx,
                pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            for lid in ce..num_layers {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    pass,
                    state,
                    s,
                    lid,
                    None,
                    pending_inject,
                    true,
                    true,
                )?;
            }
        } else {
            for lid in 0..num_layers {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    pass,
                    state,
                    s,
                    lid,
                    park,
                    pending_inject,
                    true,
                    true,
                )?;
            }
        }

        self.encode_decode_head(ctx, pass, state, s, slot_out, draw, pending_inject)
    }

    /// True early-exit adaptive decode step for `Adaptive-Looped-Qwen4`
    /// (`adaptive && T == 3`): stops after Pass 1 (`syn1 <= tau_p1`, skipping
    /// both extra passes and Pass-1 cache snapshots) or Pass 2 (`syn2 <= tau_p2`,
    /// skipping Pass 3).
    #[allow(clippy::too_many_arguments)]
    pub fn run_adaptive_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut DecodeState,
        s: &Scratch,
        slot_in: usize,
        slot_out: usize,
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        let Some(sidecar) =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.uses_adaptive_decode())
        else {
            return Ok(None);
        };
        ensure!(state.spec.is_none(), "decode step during a pending speculative step");
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        let ld = s.loop_decode.as_ref().ok_or_else(|| {
            anyhow::anyhow!("loop_decode scratch missing for adaptive decode")
        })?;

        self.prepare_step_inputs(state, s, token)?;
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
        let num_layers = self.weights.layers.len();
        let conv_slot = state.conv_slot;
        let ratio = cfg.indexer.compress_ratio;
        let work = ld.work_bufs();
        self.set_cache_position(Some(state.pos));

        // Pass A: embed + pre-core + core Pass 0 + syndrome 1.
        {
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-p1");
            self.encode_decode_embed(ctx, &pass, s, slot_in, None)?;
            let mut pending = false;
            for lid in 0..cs {
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    None,
                    pending,
                    lid + 1 < cs,
                    true,
                )?;
            }
            copy_words(ctx, &pass, &s.hyper, &ld.anchor_h)?;
            pass.level_barrier(&[&ld.anchor_h, &s.hyper])?;
            sidecar.snapshot_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
            for lid in cs..ce {
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    None,
                    pending,
                    lid + 1 < ce,
                    true,
                )?;
            }
            loop_hc_syndrome(ctx, &pass, &s.hyper, &ld.syn1, 1, h, g)?;
            pass.level_barrier(&[&ld.syn1, &s.hyper])?;
            pass.end()?.commit()?.wait_polled()?;
        }

        let syn1 = ld.syn1.to_f32()?[0];
        if syn1 <= sidecar.tau_p1 {
            sidecar.stats.record(1);
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-coda-p1");
            let mut pending = false;
            for lid in ce..num_layers {
                pending = self.encode_decode_layer(
                    ctx, &pass, state, s, lid, None, pending, true, true,
                )?;
            }
            self.encode_decode_head(ctx, &pass, state, s, slot_out, draw, pending)?;
            let committed = pass.end()?.commit()?;
            state.advance(1);
            return Ok(Some(committed));
        }

        // Pass B: snapshot commit_p1 + restore pre-core + Entry(0) + core Pass 1 + syndrome 2.
        {
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-p2");
            copy_words(ctx, &pass, &s.hyper, &ld.s_prev)?;
            pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
            sidecar.snapshot_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            sidecar.restore_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
            sidecar.apply_entry(
                ctx,
                &pass,
                0,
                &ld.anchor_h,
                &ld.s_prev,
                &s.hyper,
                &work,
                1,
                false,
            )?;
            let mut pending = false;
            for lid in cs..ce {
                if sidecar.has_mixer(lid) {
                    sidecar.apply_mixer(
                        ctx, &pass, 0, lid, &s.hyper, &ld.s_prev, &work, 1, false,
                    )?;
                }
                let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    None,
                    pending,
                    allow_defer,
                    false,
                )?;
            }
            loop_hc_syndrome(ctx, &pass, &s.hyper, &ld.syn2, 1, h, g)?;
            pass.level_barrier(&[&ld.syn2, &s.hyper])?;
            pass.end()?.commit()?.wait_polled()?;
        }

        let syn2 = ld.syn2.to_f32()?[0];
        if syn2 <= sidecar.tau_p2 {
            sidecar.stats.record(2);
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-coda-p2");
            sidecar.restore_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            let mut pending = false;
            for lid in ce..num_layers {
                pending = self.encode_decode_layer(
                    ctx, &pass, state, s, lid, None, pending, true, true,
                )?;
            }
            self.encode_decode_head(ctx, &pass, state, s, slot_out, draw, pending)?;
            let committed = pass.end()?.commit()?;
            state.advance(1);
            return Ok(Some(committed));
        }

        // Pass C + Coda: restore pre-core + Entry(1) + core Pass 2 + restore commit_p1 + coda.
        sidecar.stats.record(3);
        let pass = ctx.begin_concurrent()?;
        pass.set_label("decode-loop-p3-coda");
        copy_words(ctx, &pass, &s.hyper, &ld.s_prev)?;
        pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
        sidecar.restore_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
        sidecar.apply_entry(
            ctx,
            &pass,
            1,
            &ld.anchor_h,
            &ld.s_prev,
            &s.hyper,
            &work,
            1,
            false,
        )?;
        let mut pending = false;
        for lid in cs..ce {
            if sidecar.has_mixer(lid) {
                sidecar.apply_mixer(
                    ctx, &pass, 1, lid, &s.hyper, &ld.s_prev, &work, 1, false,
                )?;
            }
            let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
            pending = self.encode_decode_layer(
                ctx,
                &pass,
                state,
                s,
                lid,
                None,
                pending,
                allow_defer,
                false,
            )?;
        }
        sidecar.barrier_core_state(&pass, &state.layers, conv_slot, true)?;
        sidecar.restore_p1_decode(
            ctx,
            &pass,
            &state.layers,
            conv_slot,
            state.pos,
            ratio,
            ld,
        )?;
        for lid in ce..num_layers {
            pending = self.encode_decode_layer(
                ctx, &pass, state, s, lid, None, pending, true, true,
            )?;
        }
        self.encode_decode_head(ctx, &pass, state, s, slot_out, draw, pending)?;
        let committed = pass.end()?.commit()?;
        state.advance(1);
        Ok(Some(committed))
    }

    /// Single-row hyper-connection read: `s.hyper` → `s.hc.mixed` (+ `inj`).
    /// Two fused dispatches (norm + down/inject GEMV; SiLU + up GEMV + mix)
    /// standing in for the six-kernel batched read; the down half keeps the
    /// normalized stream in f32 where the batched path rounds it to bf16, so
    /// the two differ at bf16 rounding level. Leaves `mixed`/`inj` ordered
    /// for the caller.
    fn hc_read_fast_supported(
        &self,
        ctx: &MetalContext,
        hc: &HcWeights,
        hyper: &Tensor,
        out: &HcScratch,
        prev_branch: Option<&Tensor>,
    ) -> bool {
        #[cfg(target_os = "linux")]
        {
            let cfg = &self.config;
            let (h, g) = (cfg.hidden_size, cfg.hc_count);
            if let Some((down, up, inject)) = hc.gguf_parts()
                && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            {
                return crate::kernels::qwen_gguf::hc_read_fast_supports(
                    ctx, down, up, inject, h, g,
                ) && hyper.binding().1.is_multiple_of(16)
                    && hc.norm.binding().1.is_multiple_of(16)
                    && out.hn.binding().1.is_multiple_of(16)
                    && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16));
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (ctx, hc, hyper, out, prev_branch);
            false
        }
    }

    fn hc_read_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        s: &Scratch,
    ) -> Result<()> {
        self.hc_read_decode_after(ctx, pass, hc, s, false)
    }

    fn hc_read_decode_after(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        s: &Scratch,
        inject_branch: bool,
    ) -> Result<()> {
        if crate::ablate::on(crate::ablate::Group::Hc) {
            return Ok(());
        }
        let prev = if inject_branch { Some(&s.branch_out) } else { None };
        #[cfg(target_os = "linux")]
        if self.hc_read_fast_supported(ctx, hc, &s.hyper, &s.hc, prev) {
            let cfg = &self.config;
            let (down, up, inject) = hc.gguf_parts().unwrap();
            crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                ctx,
                pass,
                &s.hyper,
                prev,
                &hc.norm,
                down,
                inject,
                up,
                &s.hc.hn,
                &s.hc.act,
                &s.hc.inj,
                &s.hc.mixed,
                cfg.hidden_size,
                cfg.hc_count,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                1,
            )?;
            return pass.level_barrier(&[&s.hc.mixed]);
        }
        if let Some(branch) = prev {
            hc_inject_bf16(
                ctx,
                pass,
                &s.hyper,
                branch,
                &s.hc.inj,
                self.config.hidden_size,
                self.config.hc_count,
            )?;
            pass.level_barrier(&[&s.hyper])?;
        }
        self.hc_read_one(ctx, pass, hc, &s.hyper, &s.hc)
    }

    /// [`Self::hc_read_decode`] of the one-row `hyper` into `out` (the
    /// prediction log runs a later layer's read into its own scratch).
    fn hc_read_one(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        out: &HcScratch,
    ) -> Result<()> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let Some((down, up, inject)) = hc.affine() else {
            // GGUF F16/BF16/Q8_0 down + F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K up mixers:
            // fused read (LILY_QWEN_HC_UNFUSED=1: the unfused one, by the GEMVs).
            if let Some((down, up, inject)) = hc.gguf_parts()
                && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                && {
                    use crate::gguf::GgmlType;
                    let down_align = if down.ty == GgmlType::Q8_0 { 32 } else { 8 };
                    let up_align = match up.ty {
                        GgmlType::F16 | GgmlType::Bf16 => 8,
                        GgmlType::Q8_0 => 32,
                        _ => 256,
                    };
                    g <= 4
                        && h.is_multiple_of(down_align)
                        && down.rows.is_multiple_of(up_align)
                }
            {
                crate::kernels::qwen_gguf::hc_read_gguf(
                    ctx,
                    pass,
                    hyper,
                    &hc.norm,
                    down,
                    inject,
                    up,
                    &out.down,
                    &out.inj,
                    &out.inv_rms,
                    &out.mixed,
                    h,
                    g,
                    cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    1,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            return self.hc_read_rows(ctx, pass, hc, hyper, out, 1, hyper);
        };
        hc_read_down_q8(
            ctx,
            pass,
            hyper,
            &hc.norm,
            down,
            inject,
            &out.down,
            &out.inj,
            &out.inv_rms,
            h,
            g,
            cfg.rms_norm_eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms])?;
        hc_read_up_mix_q8(
            ctx,
            pass,
            up,
            &out.down,
            hyper,
            &hc.norm,
            &out.inv_rms,
            &out.mixed,
            h,
            g,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&out.mixed])
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleWeights,
        p: &PleScratch,
        pst: &PleState,
        conv_slot: usize,
        s: &Scratch,
    ) -> Result<()> {
        let cfg = &self.config;
        let ple = cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, 1)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &s.hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        linear_gemv_sets(
            ctx,
            pass,
            &p.emb,
            &[(&w.key_proj, &p.key), (&w.value_proj, &p.value)],
        )?;
        pass.level_barrier(&[&p.key, &p.value])?;
        if ple::ple_decode_fused_step(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.query_n,
            &p.value,
            &w.norm_conv,
            &pst.conv_windows[conv_slot],
            &w.conv_w,
            &s.hyper,
            h,
            g,
            ple.ngram_size,
            eps,
            NORM_WEIGHT_BIAS,
        )? {
            return pass.level_barrier(&[&s.hyper, &pst.conv_windows[conv_slot]]);
        }
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.key_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.key_n])?;
        ple::ple_gate_value_bf16(
            ctx, pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
        )?;
        pass.level_barrier(&[&p.gated])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.gated,
            &w.norm_conv,
            &p.gated_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.gated_n])?;
        ple::ple_conv1d_step(
            ctx,
            pass,
            &pst.conv_windows[conv_slot],
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            &s.hyper,
            ple.ngram_size,
        )?;
        pass.level_barrier(&[&s.hyper, &pst.conv_windows[conv_slot]])
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_decode_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnWeights,
        s: &Scratch,
        gdn_state: &Tensor,
        conv_window: &Tensor,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        if !crate::ablate::on(crate::ablate::Group::GdnProj) {
            linear_gemv(ctx, pass, &w.in_proj, &s.hc.mixed, &s.gdn_in)?;
            pass.level_barrier(&[&s.gdn_in])?;
        }
        if crate::ablate::on(crate::ablate::Group::GdnStep) {
            return Ok(false);
        }
        #[cfg(target_os = "linux")]
        let did_fused_step = crate::kernels::gdn::gdn_step_conv_gated_fused(
            ctx,
            pass,
            &s.qkv,
            conv_window,
            &w.conv_w,
            &s.a,
            &s.b,
            &w.a_log,
            &w.dt_bias,
            gdn_state,
            &s.z,
            &w.norm_w,
            &s.gdn_gated,
            self.gdn_scale,
            self.config.linear_num_key_heads,
            self.config.rms_norm_eps,
            self.gdn_gate,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_step = false;
        if did_fused_step {
            pass.level_barrier(&[&s.gdn_gated, gdn_state, conv_window])?;
        } else {
            conv1d_step(ctx, pass, conv_window, &s.qkv, &w.conv_w, &s.qkv_conv)?;
            pass.level_barrier(&[&s.qkv_conv, conv_window])?;
            gdn_step_gated_fused(
                ctx,
                pass,
                &s.qkv_conv,
                &s.a,
                &s.b,
                &w.a_log,
                &w.dt_bias,
                gdn_state,
                &s.z,
                &w.norm_w,
                &s.gdn_gated,
                self.gdn_scale,
                self.config.linear_num_key_heads,
                self.config.rms_norm_eps,
                self.gdn_gate,
            )?;
            pass.level_barrier(&[&s.gdn_gated, gdn_state])?;
        }
        if crate::ablate::on(crate::ablate::Group::GdnProj) {
            return Ok(false);
        }
        Self::project_branch_out(
            ctx,
            pass,
            &s.gdn_gated,
            &w.out_proj,
            &s.branch_out,
            None,
            1,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_decode_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        s: &Scratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        pos: usize,
        rope_delta: i64,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.config;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let idx = &cfg.indexer;
        let len = pos + 1;
        // The token sits at cache slot `pos` and rotates at `pos + delta`
        // (equal for text; VISION.md `rope_deltas` after an image).
        ensure!(
            pos as i64 + rope_delta >= 0,
            "rotary position {} + {rope_delta} is negative",
            pos
        );

        if crate::ablate::on(crate::ablate::Group::Attn) {
            return Ok(false);
        }
        linear_gemv_sets(
            ctx,
            pass,
            &s.hc.mixed,
            &[(&w.qkv_proj, &s.attn_qkv), (&w.indexer.qk_proj, &s.idx_qk)],
        )?;
        pass.level_barrier(&[&s.attn_qkv, &s.idx_qk])?;
        #[cfg(target_os = "linux")]
        let did_fused_prep = crate::kernels::attention::attn_qkv_qsa_prep_q8(
            ctx,
            pass,
            &s.qg,
            &w.q_norm,
            &s.q,
            &s.gate,
            &s.k_new,
            &w.k_norm,
            k_cache,
            &s.v_new,
            v_cache,
            &s.idx_qk,
            &w.indexer.q_norm,
            &s.idx_q,
            idx_keys,
            cfg.num_attention_heads,
            idx.n_heads,
            rot,
            pos,
            1,
            theta,
            eps,
            rope_delta,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_prep = false;
        if !did_fused_prep {
            q_norm_rope_split_decode(
                ctx, pass, &s.qg, &w.q_norm, &s.q, &s.gate, rot, pos, theta, eps,
                rope_delta,
            )?;
            k_norm_rope_scatter_decode(
                ctx, pass, &s.k_new, &w.k_norm, k_cache, rot, pos, theta, eps,
                rope_delta,
            )?;
            scatter_kv(ctx, pass, v_cache, &s.v_new, pos)?;
            qsa::qsa_prep_q(
                ctx,
                pass,
                &s.idx_qk,
                &w.indexer.q_norm,
                &s.idx_q,
                idx.n_heads,
                rot,
                pos,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )?;
            qsa::qsa_scatter_keys(ctx, pass, &s.idx_qk, idx_keys, idx.n_heads, pos)?;
        }
        pass.level_barrier(&[
            &s.q,
            &s.gate,
            &k_cache.values,
            &v_cache.values,
            &s.idx_q,
            idx_keys,
        ])?;
        if len.is_multiple_of(idx.compress_ratio) {
            // This token completes a block: its key becomes selectable from
            // the next position on (and this one, beyond the dense limit).
            let block = len / idx.compress_ratio - 1;
            qsa::qsa_block_keys(
                ctx,
                pass,
                idx_keys,
                &w.indexer.k_norm,
                blk_keys,
                idx.compress_ratio,
                block,
                1,
                rot,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )?;
            pass.level_barrier(&[blk_keys])?;
        }

        if len <= idx.dense_limit() {
            crate::kernels::attention::sdpa_decode_split64_bf16_gated(
                ctx,
                pass,
                &s.q,
                k_cache,
                v_cache,
                &s.gate,
                &s.attn_gated,
                &s.attn_o,
                len,
                self.attn_scale,
                (&s.sdpa_partials, &s.sdpa_stats),
            )?;
        } else {
            let nb = qsa::visible_blocks(pos, idx.compress_ratio);
            qsa::qsa_scores(
                ctx,
                pass,
                &s.idx_q,
                blk_keys,
                &s.qsa.scores,
                idx.n_heads,
                nb,
                pos,
                idx.compress_ratio,
            )?;
            pass.level_barrier(&[&s.qsa.scores])?;
            qsa::qsa_select_blocks(
                ctx,
                pass,
                &s.qsa.scores,
                &s.qsa.sel,
                &s.qsa.n_sel,
                1,
                nb,
                pos,
                idx.compress_ratio,
                idx.block_topk(),
            )?;
            pass.level_barrier(&[&s.qsa.sel, &s.qsa.n_sel])?;
            qsa::qsa_attention_bf16_gated(
                ctx,
                pass,
                &s.q,
                k_cache,
                v_cache,
                &s.qsa.sel,
                &s.qsa.n_sel,
                &s.gate,
                &s.attn_gated,
                &s.attn_o,
                &s.qsa.split_scratch(),
                1,
                idx.block_topk(),
                idx.compress_ratio,
                pos,
                self.attn_scale,
            )?;
        }
        pass.level_barrier(&[&s.attn_gated])?;
        Self::project_branch_out(
            ctx,
            pass,
            &s.attn_gated,
            &w.o_proj,
            &s.branch_out,
            None,
            1,
            hc_inject,
        )
    }
}

/// GPU bytes one session holds with caches for `capacity` tokens and
/// `checkpoints` recurrent snapshots, the draft head's cache and hidden
/// included when `mtp`: what `DecodeState::bytes` and `Snapshot::bytes` add
/// up to, from the config alone, so that the expert cache's plan can reserve
/// a session before any state exists. `warm_up` in the server compares it
/// with a real state and snapshot of the loaded model.
pub(crate) fn session_bytes(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    session_bytes_for(cfg, mtp, kv_format, CachedStates::Exact, capacity, checkpoints)
}

pub(crate) fn session_bytes_for(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cached_states: CachedStates,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    use super::config::LayerType;
    let capacity = round_capacity(capacity)?;
    let count =
        |kind: LayerType| cfg.layer_types.iter().filter(|t| **t == kind).count();
    // `DecodeState::cache_bytes`: every attention layer, the draft head's too.
    let attn_layers = count(LayerType::FullAttention) + usize::from(mtp);
    let caches = attn_layers * attn_layer_bytes(cfg, kv_format, capacity);
    // `Qwen4ExpModel::new_state`: per GDN layer the state and two conv
    // windows (a snapshot keeps one), the PLE's two windows (one), the draft
    // head's hidden.
    let state = cfg.linear_num_value_heads
        * GDN_HEAD_DIM
        * GDN_HEAD_DIM
        * GDN_STATE_DTYPE.size();
    let state_snap = match cached_states {
        CachedStates::Exact => state,
        CachedStates::Int8 => state_codec_layer_bytes(
            cfg.linear_num_value_heads * GDN_HEAD_DIM,
            GDN_HEAD_DIM,
        ),
    };
    let conv =
        cfg.gdn_conv_channels() * (cfg.linear_conv_kernel_dim - 1) * DType::BF16.size();
    let ple = cfg
        .ple
        .as_ref()
        .map_or(0, |p| cfg.hc_width() * p.conv_state_len() * DType::BF16.size());
    let hidden = if mtp { cfg.hc_width() * DType::BF16.size() } else { 0 };
    let gdn_layers = count(LayerType::LinearAttention);
    let live = caches + gdn_layers * (state + 2 * conv) + 2 * ple + hidden;
    let snapshot = gdn_layers * (state_snap + conv) + ple + hidden;
    Ok((live + checkpoints * snapshot) as u64)
}

/// The most GPU memory one session holds on its way to `capacity` tokens
/// with `checkpoints` snapshots: [`session_bytes`] at that capacity plus the
/// one attention layer's caches that `ensure_capacity` holds twice while it
/// replaces them (the old ones are freed layer by layer, after the copy).
pub(crate) fn session_peak(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    Ok(session_bytes(cfg, mtp, kv_format, capacity, checkpoints)?
        + attn_layer_bytes(cfg, kv_format, round_capacity(capacity)?) as u64)
}

/// The longest context, from `cap` down by capacity steps to 4096, whose
/// [`session_peak`] (growth to the context and the speculative lookahead,
/// `checkpoints` snapshots) fits `room` bytes; 4096 when none longer does
/// (the caller refuses that unless it fits).
pub(crate) fn longest_context(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cap: usize,
    room: u64,
    checkpoints: usize,
) -> Result<usize> {
    let peak = |context: usize| {
        session_peak(
            cfg,
            mtp,
            kv_format,
            (context + LOOKAHEAD).min(MAX_SEQ),
            checkpoints,
        )
    };
    let mut context = cap;
    while context > 4096 && peak(context)? > room {
        // The next smaller capacity step, less the lookahead.
        let capacity = round_capacity(context + LOOKAHEAD)?;
        context = capacity.saturating_sub(CAPACITY_STEP + LOOKAHEAD).max(4096);
    }
    Ok(context)
}

/// One attention layer's per-token caches for `capacity` tokens
/// (`DecodeState::cache_bytes` per layer).
pub(crate) fn attn_layer_bytes(
    cfg: &Qwen4ExpConfig,
    kv_format: KvFormat,
    capacity: usize,
) -> usize {
    let per_token =
        2 * cfg.num_key_value_heads * kv_format.row_bytes(cfg.head_dim) + INDEXER_D * 2;
    capacity * per_token
        + block_key_rows(capacity, cfg.indexer.compress_ratio) * INDEXER_D * 2
}

/// `LILY_KV_CACHE` (`bf16` or `q8`), which overrides the K/V format of
/// every load (`--kv-cache`, `LoadOptions::kv_format`, the inherent
/// loaders' default): measurement and tests run either format through the
/// same binaries.
fn kv_format_from_env() -> Result<Option<KvFormat>> {
    std::env::var("LILY_KV_CACHE").ok().map(|v| v.parse()).transpose()
}

/// Rounds a requested capacity up to the growth step, within the kernel limit.
fn round_capacity(tokens: usize) -> Result<usize> {
    ensure!(tokens <= MAX_SEQ, "capacity {tokens} exceeds kernel limit {MAX_SEQ}");
    Ok(tokens.max(1).div_ceil(CAPACITY_STEP).saturating_mul(CAPACITY_STEP).min(MAX_SEQ))
}

impl DecodeStateApi for DecodeState {
    fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        self.rope_delta = delta;
        Ok(())
    }

    type Snapshot = Snapshot;

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    fn reset(&mut self) -> Result<()> {
        DecodeState::reset(self)
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        let capacity = round_capacity(tokens)?;
        let mut layers = std::mem::take(&mut self.layers);
        for lstate in &mut layers {
            self.grow_attn(ctx, lstate, capacity)?;
        }
        self.layers = layers;
        if let Some(mut mtp) = self.mtp.take() {
            self.grow_attn(ctx, &mut mtp.layer, capacity)?;
            self.mtp = Some(mtp);
        }
        self.capacity = capacity;
        Ok(())
    }

    fn bytes(&self) -> usize {
        let recurrent: usize = self
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Gdn { state, conv_windows } => {
                    state.byte_len()
                        + conv_windows[0].byte_len()
                        + conv_windows[1].byte_len()
                }
                LayerState::Attn { .. } => 0,
            })
            .sum();
        let ple = self.ple.as_ref().map_or(0, |p| 2 * p.conv_windows[0].byte_len());
        let mtp = self.mtp.as_ref().map_or(0, |m| m.hidden.byte_len());
        let dflash2 = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        recurrent + ple + mtp + dflash2 + self.cache_bytes(self.capacity)
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Snapshot> {
        // Mid-step the recurrent state holds rows the draft pass may still
        // roll back, and the position counts them.
        ensure!(self.spec.is_none(), "snapshot while a speculative step is pending");
        let slot = self.conv_slot;
        let gdn_state_refs: Vec<&Tensor> = self
            .layers
            .iter()
            .filter_map(|lstate| match lstate {
                LayerState::Gdn { state, .. } => Some(state),
                LayerState::Attn { .. } => None,
            })
            .collect();
        let mut aux_sources = Vec::new();
        for lstate in &self.layers {
            if let LayerState::Gdn { conv_windows, .. } = lstate {
                aux_sources.push(&conv_windows[slot]);
            }
        }
        aux_sources.extend(self.ple.as_ref().map(|p| &p.conv_windows[slot]));
        aux_sources.extend(self.mtp.as_ref().map(|m| &m.hidden));

        let gdn_states = match self.cached_states {
            CachedStates::Exact => {
                CachedGdnStates::Exact(clone_tensors(ctx, &gdn_state_refs)?)
            }
            CachedStates::Int8 => {
                if let Some(first) = gdn_state_refs.first() {
                    let s = first.shape();
                    ensure!(s.len() == 3, "unexpected GDN state shape {s:?}");
                    let (rows, cols) = (s[0] * s[1], s[2]);
                    let layers = gdn_state_refs.len();
                    let total = layers * state_codec_layer_bytes(rows, cols);
                    let codes = Tensor::uninit(ctx, &[total], DType::I8)?;
                    state_codec::quantize_f32_ptrs(
                        ctx,
                        &gdn_state_refs,
                        &codes,
                        rows,
                        cols,
                    )?;
                    CachedGdnStates::Int8 { codes, layers, rows, cols }
                } else {
                    CachedGdnStates::Exact(Vec::new())
                }
            }
        };

        let mut copies = clone_tensors(ctx, &aux_sources)?.into_iter();
        let mut next = || copies.next().expect("one copy per source");
        let gdn_windows = self
            .layers
            .iter()
            .filter_map(|l| matches!(l, LayerState::Gdn { .. }).then(&mut next))
            .collect();
        let ple = self.ple.as_ref().map(|p| (p.hist, next()));
        let mtp_hidden = self.mtp.as_ref().map(|_| next());
        let dflash2 = self.dflash2.as_ref().map(|d| d.snapshot(ctx)).transpose()?;
        let hybrid_mtp_valid = self.hybrid.as_ref().is_none_or(|h| h.mtp_valid());
        Ok(Snapshot {
            pos: self.pos,
            gdn_states,
            gdn_windows,
            ple,
            mtp_hidden,
            dflash2,
            hybrid_mtp_valid,
            draft_vocab: self.draft_vocab.at(self.pos),
        })
    }

    fn restore(&mut self, ctx: &MetalContext, snapshot: &Snapshot) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot position {} exceeds capacity {}",
            snapshot.pos,
            self.capacity
        );
        let live_gdn: Vec<(&Tensor, &Tensor)> = self
            .layers
            .iter()
            .filter_map(|lstate| match lstate {
                LayerState::Gdn { state, conv_windows } => {
                    Some((state, &conv_windows[0]))
                }
                LayerState::Attn { .. } => None,
            })
            .collect();
        ensure!(
            live_gdn.len() == snapshot.gdn_windows.len(),
            "snapshot GDN window count mismatch"
        );
        let mut copies = Vec::new();
        match &snapshot.gdn_states {
            CachedGdnStates::Exact(states) => {
                ensure!(
                    live_gdn.len() == states.len(),
                    "snapshot GDN layer count mismatch"
                );
                for ((state, _), src) in live_gdn.iter().zip(states) {
                    copies.push(BlitCopy {
                        src,
                        src_offset: 0,
                        dst: state,
                        dst_offset: 0,
                        len: state.byte_len(),
                    });
                }
            }
            CachedGdnStates::Int8 { codes, layers, rows, cols } => {
                let state_refs: Vec<&Tensor> =
                    live_gdn.iter().map(|(s, _)| *s).collect();
                ensure!(
                    state_refs.len() == *layers,
                    "snapshot INT8 GDN layer count mismatch"
                );
                if *layers > 0 {
                    state_codec::dequantize_f32_ptrs(
                        ctx,
                        codes,
                        &state_refs,
                        *rows,
                        *cols,
                    )?;
                }
            }
        }
        for ((_, window), src_w) in live_gdn.iter().zip(&snapshot.gdn_windows) {
            copies.push(BlitCopy {
                src: src_w,
                src_offset: 0,
                dst: window,
                dst_offset: 0,
                len: src_w.byte_len(),
            });
        }
        match (&mut self.ple, &snapshot.ple) {
            (Some(p), Some((hist, w))) => {
                p.hist = *hist;
                copies.push(BlitCopy {
                    src: w,
                    src_offset: 0,
                    dst: &p.conv_windows[0],
                    dst_offset: 0,
                    len: w.byte_len(),
                });
            }
            (None, None) => {}
            _ => anyhow::bail!("snapshot PLE state mismatch"),
        }
        match (&self.mtp, &snapshot.mtp_hidden) {
            (Some(m), Some(h)) => {
                copies.push(BlitCopy {
                    src: h,
                    src_offset: 0,
                    dst: &m.hidden,
                    dst_offset: 0,
                    len: h.byte_len(),
                });
            }
            (None, None) => {}
            _ => anyhow::bail!("snapshot draft-head state mismatch"),
        }
        ctx.blit_copy(&copies)?;
        match (&mut self.dflash2, &snapshot.dflash2) {
            (Some(dst), Some(snap)) => dst.restore(ctx, snap)?,
            (None, None) => {}
            _ => anyhow::bail!("snapshot DFlash2 state mismatch"),
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
            h.set_mtp_valid(snapshot.hybrid_mtp_valid);
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.pos = snapshot.pos;
        self.conv_slot = 0;
        self.spec = None;
        self.draft_vocab = snapshot.draft_vocab;
        Ok(())
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(
            tokens <= from.pos,
            "source state has fed {} tokens, {tokens} requested",
            from.pos
        );
        self.ensure_capacity(ctx, tokens)?;
        let mut copies = Vec::new();
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            attn_prefix_copies(dst, src, tokens, self.ratio, &mut copies)?;
        }
        match (&self.mtp, &from.mtp) {
            (Some(dst), Some(src)) => attn_prefix_copies(
                &dst.layer,
                &src.layer,
                tokens,
                self.ratio,
                &mut copies,
            )?,
            (None, None) => {}
            _ => anyhow::bail!("draft-head state mismatch between sessions"),
        }
        // The fork restores the checkpoint's DFlash2 rings and hybrid
        // validity immediately afterwards. The source's live rings can
        // already be many tokens past that checkpoint.
        ensure!(
            self.dflash2.is_some() == from.dflash2.is_some(),
            "DFlash2 state mismatch between sessions"
        );
        ctx.blit_copy(&copies)
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(written <= MAX_SEQ, "invalid Qwen4 prefix length");
        for lstate in self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)) {
            attn_prefix_regions(lstate, tokens, written, self.ratio, visitor)?;
        }
        Ok(())
    }

    fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.spec.is_none(), "a speculative step is still pending");
        ensure!(
            self.dflash2.is_none(),
            "sessions with DFlash2 do not persist to the disk tier"
        );
        let slot = self.conv_slot;
        match self.cached_states {
            CachedStates::Exact => Ok(recurrent_layout(
                self.pos,
                self.layers.iter().filter_map(|l| match l {
                    LayerState::Gdn { state, conv_windows } => {
                        Some((state, &conv_windows[slot]))
                    }
                    LayerState::Attn { .. } => None,
                }),
                self.ple.as_ref().map(|p| (p.hist, &p.conv_windows[slot])),
                self.mtp.as_ref().map(|m| &m.hidden),
            )),
            CachedStates::Int8 => {
                let mut codes = Vec::new();
                let mut windows = Vec::new();
                for l in &self.layers {
                    if let LayerState::Gdn { state, conv_windows } = l {
                        let s = state.shape();
                        ensure!(s.len() == 3, "unexpected GDN state shape {s:?}");
                        let (rows, cols) = (s[0] * s[1], s[2]);
                        codes.extend_from_slice(
                            &state_codec::quantize_f32_bytes_to_codec_bytes(
                                state.raw_bytes(),
                                rows,
                                cols,
                            )?,
                        );
                        windows.push(&conv_windows[slot]);
                    }
                }
                Ok(recurrent_layout_int8(
                    self.pos,
                    Segment::Bytes(codes),
                    windows.into_iter(),
                    self.ple.as_ref().map(|p| (p.hist, &p.conv_windows[slot])),
                    self.mtp.as_ref().map(|m| &m.hidden),
                ))
            }
        }
    }
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn arrival_probe(&self) -> Option<&SharedEvent> {
        Scratch::arrival_probe(self)
    }

    fn resumed_probe(&self) -> Option<&SharedEvent> {
        Scratch::resumed_probe(self)
    }

    fn logits(&self) -> &Tensor {
        &self.logits
    }

    fn begin_request(&self) {
        self.sampler.reset_counts();
    }

    /// The block selection of the last sparse-attention decode step (query
    /// row 0): `null` until a step ran past the dense limit.
    fn debug_json(&self) -> Result<serde_json::Value> {
        let n = self.qsa.n_sel.to_u32()?[0] as usize;
        let k_max = self.qsa.sel.shape()[1];
        let sel = self.qsa.sel.to_u32()?;
        // The score row is valid up to the query's visible block count, which
        // the reader derives from the position; cap the dump for sanity.
        let scores = self.qsa.scores.to_f32()?;
        let dumped = scores.len().min(self.qsa.scores.shape()[1]).min(65536);
        Ok(serde_json::json!({
            "selected_blocks": &sel[..n.min(k_max)],
            "block_scores": &scores[..dumped],
        }))
    }
}

impl crate::engine::ModelState for Qwen4ExpModel {
    type State = DecodeState;
    type Scratch = Scratch;
}

impl crate::engine::MemoryPolicy for Qwen4ExpModel {
    fn uses_single_session_expert_plan(&self) -> bool {
        self.weights.expert_cache.is_some()
    }

    fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        Qwen4ExpModel::expert_cache_stats(self)
    }

    fn expert_cache_slots(&self) -> Option<usize> {
        self.weights.expert_cache.as_ref().map(|c| c.n_slots())
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_chunk)
    }

    fn ngram_table_bytes(&self) -> Option<u64> {
        Some(match self.ple_table()? {
            NgramTable::Paged(table) => table.bytes(),
            NgramTable::Resident(t) => {
                (t.codes.byte_len() + t.scales.byte_len() + t.biases.byte_len()) as u64
            }
        })
    }

    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        self.weights.buffers.clone()
    }

    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }

    fn planned_memory(&self) -> Option<u64> {
        self.weights.planned_memory
    }

    fn memory_limit(&self) -> Option<u64> {
        self.weights.memory_limit
    }

    fn session_reserve(&self) -> Option<u64> {
        self.weights.session_reserve
    }

    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        let base = session_bytes_for(
            &self.config,
            self.weights.mtp.is_some(),
            self.kv_format,
            self.cached_states,
            capacity,
            checkpoints,
        )
        .ok()?;
        let df_ring = match &self.weights.dflash2 {
            Some(df) => df.config.ring_bytes().ok()?,
            None => 0,
        };
        base.checked_add(df_ring.checked_mul(1 + checkpoints as u64)?)
    }

    fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    fn bytes_per_token(&self) -> usize {
        let cfg = &self.config;
        let attn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, super::config::LayerType::FullAttention))
            .count()
            + usize::from(self.weights.mtp.is_some());
        attn_layers
            * (2 * cfg.num_key_value_heads * self.kv_format.row_bytes(cfg.head_dim)
                + INDEXER_D * 2
                + INDEXER_D * 2 / cfg.indexer.compress_ratio)
    }

    fn warm_storage(&self, lock: bool) -> Result<u64> {
        match self.ple_table() {
            Some(NgramTable::Paged(table)) => Ok(table
                .preload(lock, &std::sync::atomic::AtomicBool::new(false))?
                .resident),
            _ => Ok(0),
        }
    }

    fn paged_table(&self) -> Option<std::sync::Arc<super::ngram::PagedTable>> {
        match self.ple_table() {
            Some(NgramTable::Paged(table)) => Some(table.clone()),
            _ => None,
        }
    }

    fn paged_storage_bytes(&self) -> usize {
        match self.ple_table() {
            Some(NgramTable::Paged(table)) => table.bytes() as usize,
            _ => 0,
        }
    }
}

impl crate::engine::Persistence for Qwen4ExpModel {
    fn persistence_format(&self) -> Option<String> {
        if self.weights.dflash2.is_some() {
            return None;
        }
        let cfg = &self.config;
        // A q8 cache persists another layout than bf16 (the key of bf16
        // has no format part); the checkpoint's identity keeps two
        // conversions of one architecture (q4, q4-xl) apart, whose sessions
        // hold different models' caches.
        let kv_format = match self.kv_format {
            KvFormat::Bf16 => String::new(),
            other => format!(";kv_format={}", other.name()),
        };
        let cached_states = match self.cached_states {
            CachedStates::Exact => String::new(),
            CachedStates::Int8 => ";states=int8".to_string(),
        };
        Some(format!(
            "{};layers={};kv={}x{};indexer={}/{};mtp={}{kv_format}{cached_states};checkpoint={}",
            super::config::FORMAT,
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            INDEXER_D,
            cfg.indexer.compress_ratio,
            self.weights.mtp.is_some(),
            self.checkpoint_id
        ))
    }

    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn std::io::Read,
    ) -> Result<Snapshot> {
        let cfg = &self.config;
        let mut pos = [0u8; 8];
        r.read_exact(&mut pos)?;
        let pos = usize::try_from(u64::from_le_bytes(pos))?;
        ensure!(pos <= MAX_SEQ, "invalid Qwen4 snapshot position");
        let heads = cfg.linear_num_value_heads;
        let c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, super::config::LayerType::LinearAttention))
            .count();
        let (gdn_states, gdn_windows) = match self.cached_states {
            CachedStates::Exact => {
                let mut states = Vec::with_capacity(gdn_layers);
                let mut windows = Vec::with_capacity(gdn_layers);
                for _ in 0..gdn_layers {
                    let state = Tensor::zeros(
                        ctx,
                        &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                        GDN_STATE_DTYPE,
                    )?;
                    state.fill_from(r)?;
                    let window = Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?;
                    window.fill_from(r)?;
                    states.push(state);
                    windows.push(window);
                }
                (CachedGdnStates::Exact(states), windows)
            }
            CachedStates::Int8 => {
                let rows = heads * GDN_HEAD_DIM;
                let cols = GDN_HEAD_DIM;
                let total = gdn_layers * state_codec_layer_bytes(rows, cols);
                let codes = Tensor::uninit(ctx, &[total], DType::I8)?;
                codes.fill_from(r)?;
                let mut windows = Vec::with_capacity(gdn_layers);
                for _ in 0..gdn_layers {
                    let window = Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?;
                    window.fill_from(r)?;
                    windows.push(window);
                }
                (
                    CachedGdnStates::Int8 { codes, layers: gdn_layers, rows, cols },
                    windows,
                )
            }
        };
        let ple = match &cfg.ple {
            Some(p) => {
                let mut hist = [0u8; 8];
                r.read_exact(&mut hist)?;
                let h = [
                    u32::from_le_bytes(hist[..4].try_into()?),
                    u32::from_le_bytes(hist[4..].try_into()?),
                ];
                let window = Tensor::zeros(
                    ctx,
                    &[cfg.hc_width(), p.conv_state_len()],
                    DType::BF16,
                )?;
                window.fill_from(r)?;
                Some((h, window))
            }
            None => None,
        };
        let mtp_hidden = match &self.weights.mtp {
            Some(_) => {
                let hidden = Tensor::zeros(ctx, &[cfg.hc_width()], DType::BF16)?;
                hidden.fill_from(r)?;
                Some(hidden)
            }
            None => None,
        };
        crate::engine::expect_layout_end(r, "snapshot")?;
        let draft_vocab = super::spec::DraftVocab::after_disk_restore(pos);
        Ok(Snapshot {
            pos,
            gdn_states,
            gdn_windows,
            ple,
            mtp_hidden,
            dflash2: None,
            hybrid_mtp_valid: true,
            draft_vocab,
        })
    }
}

impl crate::engine::Prefill for Qwen4ExpModel {
    fn vision_tower(&self) -> Option<VisionTower> {
        Some(match (&self.config.vision, &self.weights.vision) {
            (None, _) => VisionTower::Absent,
            (Some(_), None) => VisionTower::Off,
            (Some(v), Some(w)) => {
                VisionTower::Loaded { bytes: w.bytes(), blocks: v.depth }
            }
        })
    }

    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        Qwen4ExpModel::prefill(self, ctx, state, scratch, tokens, draw)
    }

    fn prefill_with_vision(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
    ) -> Result<()> {
        Qwen4ExpModel::prefill_with_vision(
            self, ctx, state, scratch, tokens, draw, vision,
        )
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        scratch: &mut Scratch,
        tokens: &[u32],
        vision: Option<&VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        Qwen4ExpModel::prefill_until(self, ctx, state, scratch, tokens, vision, stop)
    }

    fn encode_image(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        Qwen4ExpModel::encode_image(self, ctx, scratch, pixels, grid_h, grid_w)
    }
}

impl crate::engine::Scheduling for Qwen4ExpModel {
    fn supports_parking(&self) -> bool {
        !self.uses_adaptive_decode()
    }

    fn uses_adaptive_decode(&self) -> bool {
        self.weights
            .loop_sidecar
            .as_deref()
            .is_some_and(super::loop_sidecar::LoopSidecarWeights::uses_adaptive_decode)
    }

    fn run_adaptive_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut DecodeState,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        Qwen4ExpModel::run_adaptive_decode_step(
            self, ctx, state, scratch, slot_in, slot_out, token, draw,
        )
    }

    fn encode_parked_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        let value = scratch.sync.arm()?;
        match Qwen4ExpModel::encode_decode_step(
            self,
            ctx,
            state,
            scratch,
            slot_in,
            slot_out,
            draw,
            Some(value),
        ) {
            Ok(pass) => Ok(pass),
            Err(e) => {
                // Nothing was committed; free the claimed value.
                scratch.sync.release()?;
                Err(e)
            }
        }
    }

    fn max_batch_rows(&self) -> usize {
        self.batch_rows()
    }

    fn commit_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &mut Scratch,
        rows: &mut [BatchRow<'_, DecodeState>],
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        self.commit_session_rows(ctx, scratch, rows, timed)
    }

    fn finish_rows(
        &self,
        scratch: &Scratch,
        step: RowsInFlight<'_>,
    ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
        self.finish_session_rows(scratch, step)
    }

    fn supports_rows_parking(&self) -> bool {
        true
    }

    fn park_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &Scratch,
        rows: &mut [BatchRow<'_, DecodeState>],
        after: &RowsInFlight<'a>,
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        self.park_session_rows(ctx, scratch, rows, after, timed)
    }

    fn release_rows(
        &self,
        scratch: &Scratch,
        step: &mut RowsInFlight<'_>,
        rows: &mut [BatchRow<'_, DecodeState>],
    ) -> Result<()> {
        self.release_session_rows(scratch, step, rows)
    }

    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        self.move_counts(ctx, scratch, from, to)
    }

    fn release_parked(&self, scratch: &Scratch) -> Result<()> {
        scratch.sync.release()
    }
}

impl crate::engine::Speculation for Qwen4ExpModel {
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        // If even a two-proposal step cannot be trimmed, a measured
        // marginal cost cannot affect the verification width.
        if !self.draft_gated_for(2, true) {
            return None;
        }
        self.weights.dflash2.as_deref_mut()
    }

    #[cfg(target_os = "linux")]
    fn default_mtp_drafts(&self, _ctx: &MetalContext) -> usize {
        self.default_drafts
    }

    fn max_drafts(&self) -> usize {
        Qwen4ExpModel::max_drafts(self)
    }

    fn serial_draft_ramp(&self) -> bool {
        self.mtp_wide_row_invariant && self.config.gguf_down_cols.is_none()
    }

    fn max_copy_drafts(&self) -> usize {
        // Keep automatic copies inside the fused Q4 verification window.
        // When this equals the neural maximum, both follow the request cap.
        #[cfg(target_os = "linux")]
        if self.mtp_wide_row_invariant && self.config.gguf_down_cols.is_none() {
            return self.verify_max_drafts().min(crate::spec_control::NARROW_COPY);
        }
        Qwen4ExpModel::verify_max_drafts(self)
    }

    fn can_trim_drafts(&self, drafts: usize) -> bool {
        // One row is the pending token. Both heads keep their caches
        // current even when the next chain has no proposals.
        self.mtp_wide_row_invariant
            && drafts < crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE
    }

    fn supports_sampled_copy(&self) -> bool {
        self.weights.mtp.is_some() || self.weights.dflash2.is_some()
    }

    fn set_copy_draft_dists(
        &self,
        scratch: &mut Scratch,
        drafts: &[u32],
    ) -> Result<()> {
        let sp = scratch.spec.as_ref().ok_or_else(|| {
            anyhow::anyhow!("set_copy_draft_dists without spec scratch")
        })?;
        sp.dists.write_point_mass(drafts)
    }

    fn self_gating_drafts(&self, state: &DecodeState, drafts: usize) -> bool {
        state.use_dflash2() && self.draft_gated_for(drafts, true)
    }

    fn observe_spec_step(
        &self,
        state: &mut DecodeState,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        let verified = if state.last_verified_dflash2 {
            super::dflash2::DrafterKind::DFlash2
        } else {
            super::dflash2::DrafterKind::Mtp
        };
        let pos = state.pos;
        if let Some(hybrid) = &mut state.hybrid {
            hybrid.observe(
                pos, verified, max_drafts, proposed, accepted, step_ms, from_copy,
            );
        }
    }

    fn reset_draft_rng(&self, state: &mut DecodeState) {
        if let Some(dst) = &state.dflash2 {
            dst.reset_rng();
        }
        if let Some(h) = &mut state.hybrid {
            h.reset_for_generation();
        }
        state.last_draft_dflash2 = state.dflash2.is_some();
        state.last_verified_dflash2 = state.dflash2.is_some();
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        scratch: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        Qwen4ExpModel::draft_initial(
            self, ctx, state, scratch, first, drafts, params, step0,
        )
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut DecodeState,
        scratch: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        Qwen4ExpModel::verify(
            self,
            ctx,
            state,
            scratch,
            pending,
            drafts,
            params,
            step0,
            next_drafts,
        )
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        scratch: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        Qwen4ExpModel::finish_speculation(
            self, ctx, state, scratch, accepted, propose, draft,
        )
    }
}

impl LanguageModel for Qwen4ExpModel {
    const MODEL_ID: &'static str = "Qwen3.8-Flash-Next";

    fn served_id(path: &Path) -> &'static str {
        let Ok(g) = crate::gguf::Gguf::open(path) else {
            return Self::MODEL_ID;
        };
        if g.get("qwen4exp.embedding_length").and_then(crate::gguf::Value::as_u64)
            == Some(2048)
        {
            return "qwen4-35b-a3b";
        }
        Self::MODEL_ID
    }

    fn load(ctx: &MetalContext, dir: &Path, options: &LoadOptions) -> Result<Self> {
        // `LILY_EXPERT_SLOTS` overrides the option (measurement on machines
        // that fit the checkpoint).
        let expert_slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .or(options.expert_slots);
        let expert_usage = std::env::var_os("LILY_EXPERT_USAGE")
            .map(std::path::PathBuf::from)
            .or_else(|| options.expert_usage.clone());
        // `LILY_MEMORY_GB` plans as if the machine had that much memory
        // (trying the small-machine mode on a big one); `--memory-limit-gb`
        // is a separate cap on what lily itself uses.
        let machine_memory = std::env::var("LILY_MEMORY_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|gb| (gb * (1u64 << 30) as f64) as u64);
        let expert_usage_out = options.expert_usage_out.clone();
        // The plan's session follows the format in effect.
        let kv_format = kv_format_from_env()?.unwrap_or(options.kv_format);
        let session_context =
            options.session_context.map(|s| weights::SessionContext { kv_format, ..s });
        Qwen4ExpModel::load_with(
            ctx,
            dir,
            options.ngram_storage,
            options.mtp_drafts > 0,
            options.vision,
            expert_slots,
            expert_usage,
            machine_memory,
            options.memory_limit,
            expert_usage_out,
            session_context,
            options.ngram_checkpoint.as_deref(),
            options.mmproj.as_deref(),
            options.dflash2.as_deref(),
            options.loop_sidecar.as_ref(),
        )
        .and_then(|mut model| {
            model.set_kv_format(kv_format);
            model.cached_states =
                CachedStates::from_env()?.unwrap_or(options.cached_states);
            if let Some(df) = &model.weights.dflash2 {
                if options.mtp_drafts > 0 {
                    model.spec_max_drafts =
                        options.mtp_drafts.clamp(1, df.config.max_drafts());
                    let wide_ok = model.weights.expert_cache.is_none()
                        && crate::engine::calibration::wide_verify_ok(
                            model.weights.memory_limit,
                            ctx.recommended_working_set() as u64
                        );
                    model.verify_max_drafts = if wide_ok {
                        MAX_DRAFTS
                    } else {
                        model.spec_max_drafts
                    };
                }
            } else if model.weights.mtp.is_some() && options.mtp_drafts > 0 {
                model.spec_max_drafts = options.mtp_drafts.clamp(3, MAX_DRAFTS);
                let wide_ok = model.weights.expert_cache.is_none()
                    && crate::engine::calibration::wide_verify_ok(
                        model.weights.memory_limit,
                        ctx.recommended_working_set() as u64
                    );
                model.verify_max_drafts = if wide_ok {
                    MAX_DRAFTS
                } else {
                    model.spec_max_drafts
                };
            }
            #[cfg(target_os = "linux")]
            model.configure_draft_depth(ctx);
            // A GGUF load under an explicit or auto-derived memory limit fits
            // its context and prefill chunk to that budget (capped on Linux to
            // stay within Vulkan's GPU working set).
            if let (Some(requested), Some(_)) =
                (model.weights.memory_limit, model.config.gguf_down_cols)
            {
                let limit = {
                    #[cfg(target_os = "linux")]
                    {
                        let working_set = ctx.recommended_working_set() as u64;
                        let capped = cap_limit_to_working_set(requested, working_set);
                        if capped < requested && options.memory_limit.is_some() {
                            eprintln!(
                                "qwen3.8: lowering --memory-limit-gb {:.1} ({:.1} GB) to {:.1} \
                                 ({:.1} GB) to stay within the GPU's {:.1} GB working set",
                                requested as f64 / (1u64 << 30) as f64,
                                requested as f64 / 1e9,
                                capped as f64 / (1u64 << 30) as f64,
                                capped as f64 / 1e9,
                                working_set as f64 / 1e9,
                            );
                        }
                        capped
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        requested
                    }
                };
                model.weights.memory_limit = Some(limit);
                let checkpoints = options.session_checkpoints.unwrap_or(
                    crate::serve::CHECKPOINTS_PER_SESSION
                        + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
                );
                let context = model.fit_context(ctx, limit, checkpoints)?;
                let mtp = model.weights.mtp.is_some();
                let source = if options.memory_limit.is_some() {
                    "--memory-limit-gb"
                } else {
                    "auto memory limit"
                };
                eprintln!(
                    "qwen3.8: {source} {:.1} ({:.1} GB): contexts of up to {context} tokens \
                     (one session of at most {:.2} GB with {checkpoints} snapshots, kept free \
                     for each request; one request at a time), prefill chunks of {} rows; \
                     --max-seq is capped there",
                    limit as f64 / (1u64 << 30) as f64,
                    limit as f64 / 1e9,
                    session_peak(
                        &model.config,
                        mtp,
                        model.kv_format,
                        (context + LOOKAHEAD).min(MAX_SEQ),
                        checkpoints
                    )? as f64
                        / 1e9,
                    model.prefill_chunk
                );
            }
            Ok(model)
        })
    }

    fn max_position_embeddings(&self) -> usize {
        self.context_cap
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        self.config.eos_token_id.as_vec()
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<DecodeState> {
        Qwen4ExpModel::new_state(self, ctx, capacity)
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<Scratch> {
        Qwen4ExpModel::new_scratch_with_capacity(self, ctx, capacity_tokens)
    }

    fn prepare_step_inputs(
        &self,
        state: &mut DecodeState,
        scratch: &Scratch,
        token: u32,
    ) -> Result<()> {
        Qwen4ExpModel::prepare_step_inputs(self, state, scratch, token)
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        Qwen4ExpModel::encode_decode_step(
            self, ctx, state, scratch, slot_in, slot_out, draw, None,
        )
    }
}

// Batched decode across sessions; a child module for the graph's private
// helpers and scratch.
#[path = "batch.rs"]
mod batch;

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/qsa_routes.rs"]
mod qsa_route_tests;

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/prefill.rs"]
mod prefill_tests;

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/prefix.rs"]
mod prefix_tests;

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/expert_pred_log.rs"]
mod expert_pred_log_tests;

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/hidden_log.rs"]
mod hidden_log_tests;

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/trunk_log.rs"]
mod trunk_log_tests;
