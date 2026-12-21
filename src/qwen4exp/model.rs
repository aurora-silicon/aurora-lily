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
            false,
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
        repack_q8: bool,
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
                repack_q8,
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
            options.repack_q8,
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

#[path = "decode.rs"]
mod decode;
#[path = "layers.rs"]
mod layers;
#[path = "logging.rs"]
mod logging;
#[path = "prefill.rs"]
mod prefill_impl;
#[path = "scratch.rs"]
mod scratch;
#[path = "state.rs"]
mod state;

#[cfg(test)]
pub(in crate::qwen4exp) use state::{
    AttnStore, PrefixRegion, attn_layer_bytes, attn_prefix_plan, block_key_rows,
    round_capacity,
};
pub(in crate::qwen4exp) use state::{
    CachedGdnStates, LayerState, MtpState, PleState, SpecPending, kv_format_from_env,
};
pub use state::{DecodeState, LOOKAHEAD, Snapshot};
pub(crate) use state::{
    longest_context, session_bytes, session_bytes_for, session_peak,
};

pub(crate) use scratch::configured_prefill_chunk;
#[cfg(target_os = "linux")]
pub(crate) use scratch::prefill_pipeline_scratch_budget_bytes;
pub(in crate::qwen4exp) use scratch::{
    AttnPos, Capture, ExpertPredLog, HcScratch, PleScratch, PrefillPipelineScratch,
    PrefillScratch, QsaScratch, SpecScratch, TrunkLog,
};
pub use scratch::{
    EXPERT_PRED_LOOKAHEADS, EXPERT_PRED_VARIANTS, EXPERT_PRED_WIDTH, Scratch,
};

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
