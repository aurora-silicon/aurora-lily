//! Standalone Graph IR execution engine for Qwen3.8-Flash-Next (`qwen4_exp`)
//! and Qwen4-35B-A3B (`qwen4_moe`) checkpoints.
//!
//! This module drives Lily's native Qwen4 Vulkan kernels directly from a
//! validated [`ModelGraphSpec`] and [`Qwen4ExpConfig`] metadata, with zero
//! dependency on `crate::qwen4exp::Qwen4ExpModel` or
//! `crate::qwen4exp::weights`.
//!
//! All trunk fast paths from the dedicated Qwen4 backend are preserved:
//! - Both `qwen4_exp` (Qwen3.8-Flash-Next) and `qwen4_moe` (Qwen4-35B-A3B),
//!   honoring `cfg.gdn_gate` (`GdnGate::Silu` or `GdnGate::Sigmoid`).
//! - Both GGUF (`load_gguf_for_options`, zero-copy [`Mapped::map_only`],
//!   reversing llama.cpp's tiled GDN value-head layout, folded `1 + w` norms,
//!   `ssm_a` → `A_log`, channel-major → tap-major conv weights, and parallel
//!   K-quant `ssm_out` → `Q8_0` repacking) and safetensors directory checkpoints
//!   (`load_dir_for_options`, both Lily `qwen4_exp-affine-v1` and oMLX
//!   `qwen4_exp`/`qwen4_moe` affine `2/3/4/5/6/8`-bit with lossless Q6→Q8
//!   unless `LILY_NATIVE_Q6=1`, optional BF16 router, `switch_mlp` stacked
//!   experts, paged or resident n-gram table, MTP head, and DFlash2).
//! - M5 Max and M4 fast paths: 4-stream hyper-connections with fused
//!   `hc_read_fast_q8_0` / `hc_read_gguf` / affine `hc_read_*_q8`, prefill
//!   `hc_inject_rmsnorm_inj_q8_0` + `hc_down_silu_prefill_m8` /
//!   `hc_up_mix_prefill_m8` / `hc_up_mix_prefill_bf16`, deferred branch inject
//!   across layers, fused `ple_decode_fused_step`, fused
//!   `gdn_step_conv_gated_fused` / `gdn_verify_conv_gated_fused` / chunked WY
//!   GDN scan, fused `attn_qkv_qsa_prep_q8`, `sdpa_decode_split64_bf16_gated`,
//!   QSA sparse attention (`qsa_scores` / `qsa_select_blocks` /
//!   `qsa_attention_bf16_gated` / `qsa_attention_query`), and MoE via
//!   `crate::moe_ffn::{decode_moe, prefill_moe}` with fused HC inject
//!   epilogues.
//! - Continuous batching via [`crate::engine::rows::{BatchScratch, Layout}`],
//!   disk session persistence matching `Qwen4ExpModel`'s binary layout, and
//!   memory accounting helpers.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};

use crate::dflash2::{
    DFlash2Config, DFlash2Scratch, DFlash2Snapshot, DFlash2State, DFlash2Weights,
    DrafterKind, HybridDrafter, dflash2_dir_from_env, resolve_dflash2_pack,
};
use crate::engine::batch::StepSync;
use crate::engine::cache::blit_tensors;
use crate::engine::draft_vocab::{
    DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM, DraftVocab, QWEN38_VOCAB, in_narrow_head,
    narrow_head_env,
};
use crate::engine::media::{ImageEmbeds, VisionInput};
use crate::engine::memory::{
    auto_gguf_memory_limit, available_memory, cap_limit_to_working_set, physical_memory,
};
use crate::engine::ngram::{
    self, NgramHasher, NgramStorage, NgramTable, PagedTable, StagedRows,
};
use crate::engine::proposals::queue_draft;
use crate::engine::{
    BatchRow, Draw, LoadOptions, PrefixVisitor, Segment, VisionMode, VisionTower,
    checkpoint, rows, scheduling,
};
use crate::experts::expert_cache::lend::{ExpertLender, LendableMoe, lending_enabled};
use crate::experts::expert_cache::{ExpertCache, ExpertCacheBuilder};
use crate::experts::expert_prefetch::PrefetchSetup;
use crate::experts::expert_store::{
    ExpertStore, GGUF_REGION_NAMES, GgufExpertStore, LiveUsage, SlotPolicy,
    UsageRanking,
};
use crate::gguf::embed::PagedEmbed;
use crate::gguf::{GgmlType, Gguf, Mapped, TensorInfo};
use crate::graph_ir::engine::ExecutorMemory;
use crate::graph_ir::fit::fit_with_ane_fallback;
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::graph_ir::vision::{
    MultimodalTower, PrefillVision, RowOverride, override_rows, row_overrides,
};
#[cfg(target_os = "linux")]
use crate::kernels::attention::{
    GQA_FOLD_MIN_CONTEXT, SDPA_ROWS_SPLIT_MAX_ROWS, k_norm_rope_scatter_rows,
    q_norm_rope_split_rows, sdpa_rows_split, sdpa_rows_split_nvfp4, sdpa_rows_split_q4,
    sdpa_rows_split_q8, sdpa_rows_split_q8_scratch_numel,
    sdpa_rows_split_scratch_numel, sdpa_verify_q8_gated,
};
use crate::kernels::attention::{
    Kv, KvCache, KvFormat, k_norm_rope_scatter_decode, kv_dequant_nvfp4, kv_dequant_q4,
    kv_dequant_q8, q_norm_rope_split_decode, rope_neox, scatter_kv, sdpa_decode,
    sdpa_decode_split64_bf16_gated, sdpa_prefill, sdpa_split64_scratch_splits,
    split_q_gate,
};
use crate::kernels::dflash2::{
    fill_block_ids_u32, pack_aux_bf16, pack_aux_hc_mean_bf16,
};
use crate::kernels::elementwise::{
    ARGMAX_GROUPS, add_bf16, copy_words, gather_row_bf16, sigmoid_mul_bf16,
};
use crate::kernels::gdn::{
    GDN_HEAD_DIM, GDN_STATE_DTYPE, GdnChunkStaging, GdnGate, GdnRegscanStaging,
    conv_window_rollback, conv_window_rollback_if_lt, conv1d_prefill, conv1d_step,
    gated_rmsnorm, gdn_chunk_staging_shapes, gdn_prefill_mid, gdn_step_gated_fused,
};
use crate::kernels::hc::{
    HC_FUSED_MAX_ROWS, fused_read_supported, hc_broadcast_bf16, hc_inject_bf16,
    hc_mix_bf16, hc_read_down_q8, hc_read_down_q8_rows, hc_read_up_mix_q8,
    hc_read_up_mix_q8_rows, rmsnorm_grouped_bf16, silu_scaled_bf16,
};
use crate::kernels::kv_nvfp4h::kv_dequant_nvfp4h;
use crate::kernels::loop_sidecar::{loop_hc_syndrome, loop_select_rows};
use crate::kernels::norm::rmsnorm_bf16;
use crate::kernels::ple;
use crate::kernels::qsa::{self, INDEXER_D, SparseAttnRoute, SparseSplitScratch};
use crate::kernels::qwen_gguf::{
    GEMV_MAX_ROWS, GEMV_MAX_ROWS_WIDE, GemvReduction, HcInjectTarget, QWeight,
    cm8_reads_weight, dequant_bf16, g16_verify_enabled, gemv_supports_wide,
    hc_read_gguf, moe_verify_grouped_supports, trunk_gemv_reduction, use_g16_kernels,
    use_g16_moe,
};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, VerifyBarriers, VerifySampling,
    draft_params, draft_step, sample_draft_f32, sample_draft_prob_f32, sample_f32,
};
use crate::kernels::skinny;
use crate::kernels::spec::{
    SLOT_ACCEPTED, SLOT_KEEP, copy_row, ctrl_word, ctrl_words, slot_block, slot_count,
    slot_pos, spec_accept,
};
use crate::kernels::state_codec::{self, CachedStates, state_codec_layer_bytes};
use crate::kernels::vision::ATTN_D;
use crate::kernels::{Arg, Pos, Rope};
#[cfg(target_os = "linux")]
use crate::metal::DetachedPass;
use crate::metal::{
    BlitCopy, Buffer, ComputePass, EncodedPass, GpuBuffer, MetalContext, PendingPass,
};
use crate::moe_ffn::{
    DecodeMoeIo, MoeDims, MoeScratch, PrefillMoeIo, PrefillMoeScratch, decode_moe,
    embed_rows, gguf_gemv_sets, gguf_project_sets, linear_gemv, linear_gemv_sets,
    prefill_moe, prefix_rows, project_mat, project_stack_or_slices,
};
#[cfg(target_os = "linux")]
use crate::qwen4exp::ane_prefill::{
    AneProjState, PrefillStepPlan, Qwen4AnePrefill, pipeline_may_activate,
    plan_ane_pipeline_step,
};
use crate::qwen4exp::config::{
    CheckpointLayout, GateAct, LayerType, OMLX_VISION_PREFIX, PleConfig, Q8Group,
    Qwen4ExpConfig, StoragePolicy, VISION_PREFIX, checkpoint_identity,
};
use crate::qwen4exp::gguf::{
    ARCH as QWEN4EXP_GGUF_ARCH, config_from_gguf, gguf_identity, resolve_mmproj,
    resolve_ngram_source, validate_schema, vision_config_from_mmproj,
};
use crate::qwen4exp::loop_sidecar::{
    LoopDecodeScratch, LoopPrefillScratch, LoopSidecarOptions, LoopSidecarWeights,
    loop_sidecar_budget_bytes,
};
use crate::qwen4exp::vision_weights;
use crate::safetensors::Checkpoint;
use crate::spec::accept::RollbackState;
use crate::spec::control::{
    adaptive_depth_env, dflash2_hybrid_env, gate_mtp_proposals,
};
use crate::tensor::{DType, Tensor};
use crate::weights::{
    GgufLinear, LinearWeights, Loader, MlpWeights, MoeWeights, QuantMode, QuantWeights,
    expect_shape, infer_affine_bits,
};

pub(crate) mod batch_draft;
mod forward;
mod load;
mod prefill;
mod spec;
mod state;
#[cfg(target_os = "linux")]
mod tree;

use batch_draft::Qwen4BatchDraftScratch;

use load::{compute_session_bytes_for, compute_session_peak};
use state::{
    CachedGdnStates, MtpState, PleState, SpecScratch, alloc_attn_caches, read_drafter,
};
pub(crate) use state::{
    LayerState, Qwen4ExpGraphBatchScratch, Qwen4ExpGraphScratch, Qwen4ExpGraphSnapshot,
    Qwen4ExpGraphState,
};

/// Every RMSNorm in Qwen4 is zero-centered: gain = 1 + weight. (The GDN
/// GatedNorm is the exception and uses a plain gain.)
const NORM_WEIGHT_BIAS: f32 = 1.0;

/// Maximum sequence length served by Qwen4 attention kernels.
pub(crate) const MAX_SEQ: usize = crate::kernels::attention::MAX_SEQ;

/// Per-token caches grow in steps of this many tokens.
pub(crate) const CAPACITY_STEP: usize = 8192;

/// Default prompt tokens processed by one prefill command buffer.
pub(crate) const PREFILL_CHUNK: usize = 4096;

/// Queries per sparse-attention sub-batch during prefill.
pub(crate) const QSA_QUERY_BATCH: usize = 256;

/// Most draft tokens a neural speculative step may verify at once (up to 16
/// rows including the pending token). Neural drafters (`MTP`, `DFlash2`,
/// `DraftDists`) stay sized to this ceiling.
pub(crate) const MAX_DRAFTS: usize = 15;

/// Most draft tokens a wide verbatim `ContextCopy` burst may verify at once on
/// Linux Vulkan (`255` drafts = `256` rows, matching `GDN_VERIFY_MAX_ROWS`,
/// `QSA_QUERY_BATCH`, and DFlash2 `MAT_CHUNK_ROWS`).
pub(crate) const COPY_VERIFY_MAX: usize = 255;

/// Cache rows a session reserves past its context for speculative lookahead.
pub(crate) const LOOKAHEAD: usize = 2 * MAX_DRAFTS + 2;

/// Maximum rows computed per sub-batch when returning `Logits::All`.
const LOGITS_ALL_CHUNK: usize = 64;

/// Per-position minimum confidence for the MTP draft gate (mirrors
/// `src/qwen4exp/spec.rs`).
const DRAFT_MIN_PROB: [f32; MAX_DRAFTS] =
    [0.0, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3];

/// Row count up to which batched passes use the concurrent encoder.
const CONCURRENT_ROWS_MAX: usize = 16;

/// Canonical GGUF tensor name of the paged n-gram table (never mapped).
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// Prefills wider than this under an SSD expert cache gate host waits so
/// Metal does not time out waiting across many MoE layers.
const GATED_PREFILL_ROWS: usize = 4;

/// GGUF tensor suffixes read and rearranged into owned buffers instead of mapped.
const COPIED_SUFFIXES: &[&str] = &[
    "attn_qkv.weight",
    "attn_gate.weight",
    "attn_qkv_gate.weight",
    "ssm_out.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_beta_alpha.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
];

// --- small helpers ---------------------------------------------------------

/// Prompt tokens a layer-major prefill takes through the layers together,
/// with experts streamed from the SSD (`LILY_PREFILL_LAYER_GROUP`, 0 turns it
/// off). 16 KiB of streams per token; a prefill can be cancelled between
/// groups.
fn layer_group_rows() -> usize {
    std::env::var("LILY_PREFILL_LAYER_GROUP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8192)
}

/// Prefill scratch per row beyond the first 512, at a hidden size of 2048
/// (measured 2026-12-28: 475 MiB at 512 rows, 647 at 1024, 991 at 2048).
const LAYER_GROUP_ROW_BYTES: usize = 344 << 10;

/// The chunk a layer-major prefill makes room for at the expense of cached
/// experts: the 512 rows the fixed reserve covers, or what
/// `LILY_PREFILL_CHUNK` asks for when valid. More rows per expert fill the
/// matrix units' tiles (a 9.8K prompt at 13 GiB took 5.5 s with 512 rows, 4.4
/// with 2048), but they round differently, so the default keeps the output
/// unchanged.
fn layer_group_chunk() -> usize {
    parse_prefill_chunk(std::env::var("LILY_PREFILL_CHUNK").ok().as_deref())
        .unwrap_or(512)
}

fn parse_prefill_chunk(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|v| v.parse::<usize>().ok())
        .filter(|c| c.is_power_of_two() && (256..=PREFILL_CHUNK * 2).contains(c))
}

/// Rows of DFlash2 taps one prefill chunk can pack: its own, and of those only
/// the newest `window`, which is all the drafter's rings hold.
fn dflash2_tap_rows(window: usize, prefill_chunk: usize) -> usize {
    window.min(prefill_chunk)
}

fn configured_prefill_chunk() -> usize {
    parse_prefill_chunk(std::env::var("LILY_PREFILL_CHUNK").ok().as_deref())
        .unwrap_or(PREFILL_CHUNK)
}

/// Extra scratch bytes reserved for a layer-major prefill group of `group_rows`
/// tokens with `chunk_rows` per chunk (streams, chunk scratch above 512 rows,
/// and DFlash2 tap rows when present).
fn layer_group_reserve_bytes(
    group_rows: usize,
    chunk_rows: usize,
    hc_width: usize,
    hidden_size: usize,
    dflash2_aux: Option<(usize, usize)>,
) -> u64 {
    let streams =
        group_rows.saturating_mul(hc_width).saturating_mul(DType::BF16.size());
    let aux = dflash2_aux.map_or(0, |(window, target_layers)| {
        window
            .min(group_rows)
            .saturating_mul(target_layers)
            .saturating_mul(hidden_size)
            .saturating_mul(DType::BF16.size())
    });
    let extra_rows = chunk_rows.saturating_sub(512);
    let chunk_scratch =
        extra_rows.saturating_mul(LAYER_GROUP_ROW_BYTES).saturating_mul(hidden_size)
            / 2048;
    streams.saturating_add(aux).saturating_add(chunk_scratch) as u64
}

fn use_concurrent_encoder(rows: usize) -> bool {
    match crate::env_tuning::knobs().batched_encoder {
        crate::env_tuning::BatchedEncoderMode::Auto => rows <= CONCURRENT_ROWS_MAX,
        crate::env_tuning::BatchedEncoderMode::Serial => false,
        crate::env_tuning::BatchedEncoderMode::Concurrent => true,
    }
}

fn begin_batched<'c>(ctx: &'c MetalContext, rows: usize) -> Result<ComputePass<'c>> {
    if use_concurrent_encoder(rows) { ctx.begin_concurrent() } else { ctx.begin() }
}

fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

fn round_capacity(tokens: usize) -> Result<usize> {
    ensure!(tokens <= MAX_SEQ, "capacity {tokens} exceeds kernel limit {MAX_SEQ}");
    Ok(tokens.max(1).div_ceil(CAPACITY_STEP).saturating_mul(CAPACITY_STEP).min(MAX_SEQ))
}

fn block_key_rows(capacity: usize, ratio: usize) -> usize {
    (capacity / ratio).max(1)
}

fn raw_key_bytes(idx_rows: usize) -> usize {
    idx_rows * INDEXER_D * DType::BF16.size()
}

/// The stores of one attention layer that grow with the capacity: all but its
/// raw-key ring.
fn attn_layer_bytes(
    cfg: &Qwen4ExpConfig,
    kv_format: KvFormat,
    capacity: usize,
) -> usize {
    let (heads, ratio) = (cfg.num_key_value_heads, cfg.indexer.compress_ratio);
    kv_layer_bytes(kv_format, heads, cfg.head_dim, ratio, capacity)
}

/// [`attn_layer_bytes`] from the sizes a session state keeps.
fn kv_layer_bytes(
    kv_format: KvFormat,
    kv_heads: usize,
    head_dim: usize,
    ratio: usize,
    capacity: usize,
) -> usize {
    capacity * 2 * kv_heads * kv_format.row_bytes(head_dim)
        + block_key_rows(capacity, ratio) * INDEXER_D * 2
        + 2 * kv_format.fixed_bytes(kv_heads)
}

/// What growing `layers` attention layers from `now` to `then` bytes each
/// allocates before it frees: they grow one at a time, so what they gain and
/// one layer as it is now. Both without the raw-key ring, which stays.
fn kv_growth_bytes(layers: usize, now: usize, then: usize) -> usize {
    if layers == 0 || then <= now { 0 } else { layers * (then - now) + now }
}

/// Which rows' logits a forward step computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Logits {
    None,
    Last,
    All,
}

/// Which mode a batched pass runs after its decoder layers.
#[derive(Clone, Copy)]
enum BatchMode<'p> {
    Prefill {
        logits: Logits,
        draw: Option<Draw<'p>>,
        vision: Option<&'p PrefillVision<'p>>,
        dflash2_tail: usize,
    },
    Verify {
        params: &'p SamplingParams,
        step0: usize,
    },
}

/// Where a batched attention pass runs: host position, or a GPU-supplied
/// position word plus the `(block, count)` words written by `spec_accept`.
#[derive(Clone, Copy)]
struct AttnPos<'t> {
    pos: Pos<'t>,
    block: Option<(&'t Tensor, &'t Tensor)>,
}

impl<'t> AttnPos<'t> {
    fn host(pos: usize) -> Self {
        Self { pos: Pos::host(pos), block: None }
    }

    fn gpu(
        pos: &'t Tensor,
        min: usize,
        max: usize,
        block: &'t Tensor,
        count: &'t Tensor,
    ) -> Self {
        Self { pos: Pos::gpu(pos, min, max), block: Some((block, count)) }
    }
}

/// Pending deferred GDN verify rows awaiting replay into the live state.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug)]
pub(super) struct DeferredGdnPending {
    pub(super) m: usize,
    pub(super) keep: usize,
}

/// Per-layer verify rollback capture (mid-state copies, replay, or deferred mode).
struct Capture {
    mid: Option<Tensor>,
    #[cfg(target_os = "linux")]
    state_before: Option<(Tensor, Tensor)>,
    #[cfg(target_os = "linux")]
    deferred: Option<(Tensor, Tensor)>,
    conv_in: Tensor,
    ple_conv_in: Option<Tensor>,
}

#[cfg(target_os = "linux")]
struct VerifyAhead {
    pass: DetachedPass,
    pos: usize,
    conv_slot: usize,
    m: usize,
    params: SamplingParams,
    step0: usize,
    begun: u64,
    has_tree_commit: bool,
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct SpecAhead {
    drawn: Option<(SamplingParams, usize)>,
    verify: Vec<VerifyAhead>,
}

fn has_narrow_head(cfg: &Qwen4ExpConfig) -> bool {
    cfg.vocab_size == QWEN38_VOCAB
}

fn draft_gate_env() -> bool {
    cfg!(target_os = "linux") && crate::spec::control::draft_gate_env()
}

fn gate_proposals(tokens: Vec<u32>, probs: &[f32]) -> Vec<u32> {
    gate_mtp_proposals(tokens, probs, &DRAFT_MIN_PROB)
}

fn head_rows(w: &LinearWeights, start: usize, rows: usize) -> Result<LinearWeights> {
    Ok(match w {
        LinearWeights::Affine(q) => LinearWeights::Affine(q.view_rows(start, rows)?),
        LinearWeights::Gguf(g) => {
            ensure!(g.parts.len() == 1, "an LM head of {} parts", g.parts.len());
            let p = &g.parts[0];
            ensure!(start + rows <= p.rows, "rows past the LM head");
            let mut v = p.clone();
            v.t = p.t.view(start * p.row_bytes, &[rows * p.row_bytes])?;
            v.rows = rows;
            LinearWeights::Gguf(GgufLinear { parts: vec![v] })
        }
    })
}

/// GPU end time of the last speculative draft pass (`LILY_PROFILE` only).
static DRAFT_GPU_END: std::sync::Mutex<Option<f64>> = std::sync::Mutex::new(None);

#[allow(clippy::too_many_arguments)]
fn draft_draw(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    core: &UnifiedScratch,
    sp: &SpecScratch,
    params: &SamplingParams,
    step: usize,
    i: usize,
    gated: bool,
) -> Result<()> {
    let out = sp.draft_tokens.view(i, &[1])?;
    if !gated {
        let dist = sp.dists.slot(i)?;
        return sample_draft_f32(
            ctx,
            pass,
            logits,
            &core.sampler,
            params,
            step,
            &out,
            &dist,
        );
    }
    sample_draft_prob_f32(
        ctx,
        pass,
        logits,
        &core.sampler,
        params,
        step,
        &out,
        &sp.dists.slot(i)?,
        &sp.draft_probs.view(i, &[1])?,
        &sp.prob_sums,
    )
}

fn kv_format_from_env() -> Result<Option<KvFormat>> {
    std::env::var("LILY_KV_CACHE").ok().map(|v| v.parse()).transpose()
}

#[cfg(target_os = "linux")]
fn probe_ane_driver_key() -> Option<String> {
    let devs = crate::ane::probe_devices().ok()?;
    let dev = devs.into_iter().find(|d| {
        d.abi_version == crate::ane::DRM_ANE_ABI_V3
            && d.supports_h16_in_place()
            && d.wedged != Some(true)
            && crate::ane_hwx::AneTarget::from_chip_family(d.chip_family).is_ok()
    })?;
    Some(format!(
        "{}-{}-{}.{}-{}-{:x}",
        dev.driver_name,
        dev.chip_family,
        dev.drm_major,
        dev.drm_minor,
        dev.abi_version,
        dev.cap_flags,
    ))
}

/// Estimates the extra GPU memory footprint of [`PrefillPipelineScratch`] for
/// `prefill_chunk` tokens so GGUF memory budgeting accounts for it before
/// sizing the expert cache slab. Graph execution never pages embeddings, so the
/// paged embedding buffer term is omitted.
#[cfg(target_os = "linux")]
fn prefill_pipeline_scratch_budget_bytes(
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

fn block_index(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse::<usize>().ok()
}

fn resolve_optional_name(gguf: &Gguf, raw: &str) -> Option<String> {
    if gguf.tensor(raw).is_some() {
        return Some(raw.to_string());
    }
    let base = strip_weight_suffix(raw);
    if base != raw && gguf.tensor(base).is_some() {
        return Some(base.to_string());
    }
    let with_weight = format!("{base}.weight");
    if gguf.tensor(&with_weight).is_some() {
        return Some(with_weight);
    }
    None
}

fn resolve_name_or_default(gguf: &Gguf, spec_name: &str, canonical: &str) -> String {
    resolve_optional_name(gguf, spec_name)
        .or_else(|| resolve_optional_name(gguf, canonical))
        .unwrap_or_else(|| canonical.to_string())
}

// --- spec tensor-name resolution -------------------------------------------

struct LayerNames {
    attn_norm: String,
    q: String,
    k: String,
    v: String,
    o: String,
    q_norm: String,
    k_norm: String,
    ffn_norm: String,
    router: String,
    gate_exps: String,
    up_exps: String,
    down_exps: String,
}

fn extract_layer_names(spec: &ModelGraphSpec, il: usize) -> Result<LayerNames> {
    let tpl_name = spec
        .layer_schedule
        .get(il)
        .with_context(|| format!("spec.layer_schedule missing entry for layer {il}"))?;
    let ops = spec.layer_templates.get(tpl_name).with_context(|| {
        format!("spec.layer_templates missing template {tpl_name:?} for layer {il}")
    })?;
    let d = |suffix: &str| format!("blk.{il}.{suffix}");
    let mut names = LayerNames {
        attn_norm: d("hc_attn_norm.weight"),
        q: d("attn_q.weight"),
        k: d("attn_k.weight"),
        v: d("attn_v.weight"),
        o: d("attn_output.weight"),
        q_norm: d("attn_q_norm.weight"),
        k_norm: d("attn_k_norm.weight"),
        ffn_norm: d("hc_ffn_norm.weight"),
        router: d("ffn_gate_inp.weight"),
        gate_exps: d("ffn_gate_exps.weight"),
        up_exps: d("ffn_up_exps.weight"),
        down_exps: d("ffn_down_exps.weight"),
    };
    let exp = |s: &str| expand_layer_template(s, il);
    let mut seen_mixer = false;
    for op in ops {
        match op {
            GraphOp::RmsNorm { input, output, weight, .. } => {
                let w = exp(weight);
                if output == "h" && input == "x" {
                    if !seen_mixer {
                        names.attn_norm = w;
                    } else {
                        names.ffn_norm = w;
                    }
                }
            }
            GraphOp::Linear { input, output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "q" => names.q = w,
                    "k" => names.k = w,
                    "v" => names.v = w,
                    "o" => names.o = w,
                    _ if input == "attn" => names.o = w,
                    _ => {}
                }
            }
            GraphOp::QkNorm { q_weight, k_weight, .. } => {
                if !q_weight.is_empty() {
                    names.q_norm = exp(q_weight);
                }
                if !k_weight.is_empty() {
                    names.k_norm = exp(k_weight);
                }
            }
            GraphOp::GqaAttention { .. } => {
                seen_mixer = true;
            }
            GraphOp::MoeBlock {
                router_weight,
                gate_weight,
                up_weight,
                down_weight,
                ..
            } => {
                if !router_weight.is_empty() {
                    names.router = exp(router_weight);
                }
                if !gate_weight.is_empty() {
                    names.gate_exps = exp(gate_weight);
                }
                if !up_weight.is_empty() {
                    names.up_exps = exp(up_weight);
                }
                if !down_weight.is_empty() {
                    names.down_exps = exp(down_weight);
                }
            }
            _ => {}
        }
    }
    Ok(names)
}

// --- self-contained weight structs (no Qwen4ExpModel dependency) -----------

struct HcW {
    norm: Tensor,
    down: LinearWeights,
    up: LinearWeights,
    inject: Option<LinearWeights>,
}

impl HcW {
    fn gguf_parts(&self) -> Option<(&QWeight, &QWeight, Option<&QWeight>)> {
        fn one(w: &LinearWeights) -> Option<&QWeight> {
            match w.gguf() {
                Some(g) if g.parts.len() == 1 => Some(&g.parts[0]),
                _ => None,
            }
        }
        let down = one(&self.down)?;
        if !matches!(
            down.ty,
            GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0 | GgmlType::Q5K
        ) {
            return None;
        }
        let up = one(&self.up)?;
        if !matches!(
            up.ty,
            GgmlType::F16
                | GgmlType::Bf16
                | GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
        ) {
            return None;
        }
        let inject = match &self.inject {
            None => None,
            Some(w) => {
                let i = one(w)?;
                if i.ty != down.ty {
                    return None;
                }
                Some(i)
            }
        };
        Some((down, up, inject))
    }

    fn affine(&self) -> Option<(&QuantWeights, &QuantWeights, Option<&QuantWeights>)> {
        let (LinearWeights::Affine(d), LinearWeights::Affine(u)) =
            (&self.down, &self.up)
        else {
            return None;
        };
        match &self.inject {
            None => Some((d, u, None)),
            Some(LinearWeights::Affine(i)) => Some((d, u, Some(i))),
            Some(LinearWeights::Gguf(_)) => None,
        }
    }
}

struct PleW {
    table: NgramTable,
    key_proj: LinearWeights,
    value_proj: LinearWeights,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv_w: Tensor,
}

struct IndexerW {
    qk_proj: LinearWeights,
    q_norm: Tensor,
    k_norm: Tensor,
}

struct AttnW {
    qkv_proj: LinearWeights,
    q_proj: LinearWeights,
    k_proj: LinearWeights,
    v_proj: LinearWeights,
    q_norm: Tensor,
    k_norm: Tensor,
    o_proj: LinearWeights,
    indexer: IndexerW,
}

struct GdnW {
    in_proj: LinearWeights,
    in_proj_qkv: LinearWeights,
    in_proj_z: LinearWeights,
    in_proj_a: LinearWeights,
    in_proj_b: LinearWeights,
    conv_w: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm_w: Tensor,
    out_proj: LinearWeights,
}

enum MixerW {
    Gdn(Box<GdnW>),
    Attn(Box<AttnW>),
}

struct LayerW {
    ple: Option<Box<PleW>>,
    attn_hc: HcW,
    mixer: MixerW,
    mlp_hc: HcW,
    ffn: LendableMoe,
}

impl LayerW {
    /// The layer's weights that GEMVs project through. The hyper-connection
    /// reads and the routed experts have kernels of their own.
    fn gemv_weights_mut(&mut self) -> Vec<&mut LinearWeights> {
        let mut out = Vec::new();
        if let Some(ple) = &mut self.ple {
            out.extend([&mut ple.key_proj, &mut ple.value_proj]);
        }
        match &mut self.mixer {
            MixerW::Gdn(g) => out.extend([
                &mut g.in_proj,
                &mut g.in_proj_qkv,
                &mut g.in_proj_z,
                &mut g.in_proj_a,
                &mut g.in_proj_b,
                &mut g.out_proj,
            ]),
            MixerW::Attn(a) => out.extend([
                &mut a.qkv_proj,
                &mut a.q_proj,
                &mut a.k_proj,
                &mut a.v_proj,
                &mut a.o_proj,
                &mut a.indexer.qk_proj,
            ]),
        }
        let f = self.ffn.home_mut();
        out.extend([
            &mut f.gate,
            &mut f.shared_gate,
            &mut f.shared.gate_up_proj,
            &mut f.shared.gate_proj,
            &mut f.shared.up_proj,
            &mut f.shared.down_proj,
        ]);
        // The next layer's router shares a dispatch with this layer's.
        out.extend(f.ahead.as_mut().map(|(gate, _)| gate));
        out
    }
}

/// Gives the parts of `w` the `Cm8F32` kernels can read the reduction
/// `reduction`; the others have only one. Returns whether there were any.
fn set_reduction(w: &mut LinearWeights, reduction: GemvReduction) -> bool {
    let mut any = false;
    if let LinearWeights::Gguf(g) = w {
        for p in g.parts.iter_mut().filter(|p| cm8_reads_weight(p)) {
            p.reduction = reduction;
            any = true;
        }
    }
    any
}

struct MtpW {
    norm_embedding: Tensor,
    norm_hidden: Tensor,
    fc_embedding: LinearWeights,
    fc_hidden: LinearWeights,
    layer: LayerW,
    mixer: HcW,
    lm_head: Option<LinearWeights>,
    /// The narrow LM head on its own, packed to 4 bits: the ids below
    /// [`DRAFT_LOW_ROWS`], then those from [`DRAFT_SPECIAL_FROM`] on. Drafts
    /// that need the whole vocabulary take [`Self::head`].
    shortlist: Option<[LinearWeights; 2]>,
}

impl MtpW {
    fn head<'a>(&'a self, trunk: &'a LinearWeights) -> &'a LinearWeights {
        self.lm_head.as_ref().unwrap_or(trunk)
    }
}

// --- main executor ---------------------------------------------------------

#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Qwen4ExpGraphState,
    offset: usize,
    len: usize,
}

struct ExecLayout<'a> {
    runs: Vec<ExecRun<'a>>,
    total_len: usize,
}

impl<'a> ExecLayout<'a> {
    fn len(&self) -> usize {
        self.total_len
    }

    fn runs(&self) -> impl Iterator<Item = ExecRun<'a>> + Clone + '_ {
        self.runs.iter().copied()
    }
}

/// Standalone Qwen3.8-Flash-Next / Qwen4-35B-A3B execution engine driven by a
/// validated [`ModelGraphSpec`].
pub(crate) struct Qwen4ExpGraphExec {
    cfg: Qwen4ExpConfig,
    checkpoint_id: String,
    #[allow(dead_code)]
    mapped: Option<Mapped>,
    weight_buffers: Vec<Buffer>,
    embed_tokens: LinearWeights,
    embed_paged: Option<Arc<PagedEmbed>>,
    lm_head: LinearWeights,
    /// `lm_head` for the drafts, which keep [`GemvReduction::Standard`]: the
    /// same buffer, set only in a session whose trunk takes `Cm8F32`.
    draft_lm_head: Option<LinearWeights>,
    final_mixer: HcW,
    layers: Vec<LayerW>,
    mtp: Option<Box<MtpW>>,
    dflash2: Option<Box<DFlash2Weights>>,
    loop_sidecar: Option<Box<LoopSidecarWeights>>,
    expert_cache: Option<ExpertCache>,
    vision: MultimodalTower,
    #[cfg(target_os = "linux")]
    ane_prefill: Option<Qwen4AnePrefill>,
    #[cfg(target_os = "linux")]
    ane_driver_key: Option<String>,
    ane_cache_tag: String,
    hasher: Option<NgramHasher>,
    attn_scale: f32,
    gdn_scale: f32,
    gdn_gate: GdnGate,
    kv_format: KvFormat,
    cached_states: CachedStates,
    prefill_chunk: usize,
    /// Prompt tokens a layer-major prefill takes together, 0 without one. The
    /// loader sets it where its memory plan has room for the streams.
    layer_group: usize,
    prefill_upfront: bool,
    context_cap: usize,
    planned_memory: Option<u64>,
    memory_limit: Option<u64>,
    session_reserve: Option<u64>,
    acquire_reserve: Option<u64>,
    draft_narrow: bool,
    draft_gate: bool,
    #[cfg(target_os = "linux")]
    default_drafts: usize,
    spec_max_drafts: usize,
    verify_max_drafts: usize,
    copy_verify_max: usize,
    g16_row_invariant: bool,
    mtp_wide_row_invariant: bool,
    wide_row_invariant: bool,
    /// Whether the trunk verifies [`GEMV_MAX_ROWS_WIDE`] rows in one pass. It
    /// sizes batched drafts and, unlike `wide_row_invariant`, says nothing
    /// about bits.
    wide_verify: bool,
    /// Whether trunk weights take [`GemvReduction::Cm8F32`], so that a row's
    /// bits depend on the rows of its pass. The three `row_invariant` flags are
    /// then false, but the confidence gate may still cut a chain: the output
    /// depends on the row counts with or without it.
    hybrid_reduction: bool,
    hc_unfused: bool,
    hc_prefill_unfused: bool,
    hc_fuse_inj: bool,
    fused_qk_rows: bool,
    qsa_stage_bf16: bool,
    draft_gate_force: bool,
    profile: bool,
    #[cfg(target_os = "linux")]
    trace_spec: bool,
    #[cfg(target_os = "linux")]
    tree_policy: crate::spec::tree::TreePolicy,
    #[cfg(target_os = "linux")]
    tree_overhead: f32,
}

impl Qwen4ExpGraphExec {
    /// The trunk's LM head as the draft passes read it.
    fn draft_lm_head(&self) -> &LinearWeights {
        self.draft_lm_head.as_ref().unwrap_or(&self.lm_head)
    }

    pub(in crate::graph_ir) fn decode_limits(
        &self,
    ) -> crate::graph_ir::engine::DecodeLimits {
        crate::graph_ir::engine::DecodeLimits {
            max_seq: self.context_cap(),
            gpu_decode: !self.uses_adaptive_decode(),
        }
    }
}

impl ExecutorMemory for Qwen4ExpGraphExec {
    fn bytes_per_token(&self) -> usize {
        let cfg = &self.cfg;
        let attn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::FullAttention))
            .count()
            + usize::from(self.mtp.is_some());
        attn_layers
            * (2 * cfg.num_key_value_heads * self.kv_format.row_bytes(cfg.head_dim)
                + INDEXER_D * 2 / cfg.indexer.compress_ratio)
    }

    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    fn weight_buffer_handles(&self) -> Vec<Buffer> {
        self.weight_buffers.clone()
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> u64 {
        let base = compute_session_bytes_for(
            &self.cfg,
            self.mtp.is_some(),
            self.kv_format,
            self.cached_states,
            self.prefill_chunk,
            capacity,
            checkpoints,
        )
        .unwrap_or(u64::MAX);
        let df_ring = self.dflash2_ring_bytes();
        crate::engine::memory::with_snapshots(
            base.saturating_add(df_ring),
            df_ring,
            checkpoints,
        )
    }

    fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    fn kv_format_name(&self) -> &'static str {
        self.kv_format.name()
    }

    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    fn planned_memory(&self) -> Option<u64> {
        self.planned_memory
    }

    fn session_reserve(&self) -> Option<u64> {
        self.session_reserve
    }

    fn uses_single_session_expert_plan(&self) -> bool {
        self.expert_cache.is_some()
    }

    fn expert_cache(&self) -> Option<&ExpertCache> {
        self.expert_cache.as_ref()
    }

    fn ngram_table(&self) -> Option<&NgramTable> {
        self.ple_table()
    }

    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }
}

impl Qwen4ExpGraphExec {
    pub(crate) fn ane_non_vulkan_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.ane_prefill
                .as_ref()
                .map_or(0, Qwen4AnePrefill::non_vulkan_resident_bytes)
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    pub(crate) fn ane_window(&self) -> Option<(usize, usize, &str)> {
        #[cfg(target_os = "linux")]
        {
            let ane = self.ane_prefill.as_ref()?;
            let driver = self.ane_driver_key.as_deref().unwrap_or("accel/ane");
            Some((ane.min_rows, self.prefill_chunk, driver))
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    pub(crate) fn set_ane_min_rows(&mut self, rows: usize) {
        #[cfg(target_os = "linux")]
        if let Some(ane) = &mut self.ane_prefill {
            ane.min_rows = rows;
        }
        #[cfg(not(target_os = "linux"))]
        let _ = rows;
    }

    pub(crate) fn finish_ane_calibration(&mut self, rows: usize) {
        #[cfg(target_os = "linux")]
        if let Some(ane) = &mut self.ane_prefill
            && ane.min_rows != rows
        {
            self.ane_cache_tag.push_str(&format!("-min-{rows}"));
            if rows > self.prefill_chunk {
                self.ane_prefill = None;
            } else {
                ane.min_rows = rows;
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = rows;
    }

    #[allow(dead_code)]
    pub(crate) fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub(crate) fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    #[allow(dead_code)]
    pub(crate) fn has_loop_sidecar(&self) -> bool {
        self.loop_sidecar.is_some()
    }

    pub(crate) fn uses_adaptive_decode(&self) -> bool {
        self.loop_sidecar
            .as_deref()
            .is_some_and(LoopSidecarWeights::uses_adaptive_decode)
    }

    pub(crate) fn set_cache_position(&self, pos: Option<usize>) {
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(pos);
        }
    }

    pub(crate) fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    #[allow(dead_code)]
    pub(crate) fn max_seq(&self) -> usize {
        self.context_cap
    }

    pub(crate) fn context_cap(&self) -> usize {
        self.context_cap
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.cfg.eos_token_id.as_vec()
    }

    #[allow(dead_code)]
    pub(crate) fn set_kv_format(&mut self, format: KvFormat) {
        self.kv_format = format;
    }

    /// The size of a layer-major prefill's groups, when this model uses them.
    fn layer_group_rows(&self) -> Option<usize> {
        #[cfg(target_os = "linux")]
        if self.ane_prefill.is_some() {
            return None;
        }
        (self.expert_cache.is_some() && self.layer_group > self.prefill_chunk)
            .then_some(self.layer_group)
    }

    /// How many prompt tokens to feed at once when callers would feed
    /// `chunk`: a whole layer-major group, unless the chunk was made smaller
    /// to keep a prefill short.
    pub(crate) fn prefill_group(&self, chunk: usize) -> usize {
        match self.layer_group_rows() {
            Some(rows) if chunk >= self.prefill_chunk => rows,
            _ => chunk,
        }
    }

    pub(crate) fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    #[allow(dead_code)]
    pub(crate) fn set_prefill_chunk(&mut self, chunk: usize) -> Result<()> {
        ensure!(
            chunk.is_power_of_two() && (256..=PREFILL_CHUNK * 2).contains(&chunk),
            "prefill chunk {chunk}: must be a power of two in 256..={}",
            PREFILL_CHUNK * 2
        );
        self.prefill_chunk = chunk;
        self.copy_verify_max = self.copy_verify_max.min(chunk.saturating_sub(1));
        Ok(())
    }

    fn ple_table(&self) -> Option<&NgramTable> {
        self.layers.iter().find_map(|l| l.ple.as_ref()).map(|p| &p.table)
    }

    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.weight_buffers.iter().map(Rc::as_ref).collect()
    }

    fn dflash2_ring_slots(&self, df: &DFlash2Weights) -> usize {
        let slack = crate::dflash2::RING_SLACK_SLOTS
            .max(self.max_verify_drafts().saturating_add(32));
        df.config.sliding_window.saturating_add(slack).max(df.config.ring_slots)
    }

    fn dflash2_ring_bytes(&self) -> u64 {
        let Some(df) = &self.dflash2 else {
            return 0;
        };
        let slots = self.dflash2_ring_slots(df) as u64;
        (df.config.num_hidden_layers as u64)
            .saturating_mul(2)
            .saturating_mul(slots)
            .saturating_mul(df.config.num_key_value_heads as u64)
            .saturating_mul(df.config.head_dim as u64)
            .saturating_mul(2)
    }

    pub(crate) fn session_peak(&self, capacity: usize, checkpoints: usize) -> usize {
        let base = compute_session_peak(
            &self.cfg,
            self.mtp.is_some(),
            self.kv_format,
            self.cached_states,
            self.prefill_chunk,
            capacity,
            checkpoints,
        )
        .unwrap_or(u64::MAX);
        let df_ring = self.dflash2_ring_bytes();
        crate::engine::memory::with_snapshots(
            base.saturating_add(df_ring),
            df_ring,
            checkpoints,
        ) as usize
    }

    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        )
    }

    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        let capacity = max_seq.max(1).min(self.context_cap).min(MAX_SEQ);
        self.session_peak(capacity, checkpoints)
    }

    pub(crate) fn max_batch_rows(&self) -> usize {
        if self.acquire_reserve.is_some()
            || self.expert_cache.is_some()
            || self.loop_sidecar.is_some()
            || self.embed_paged.is_some()
        {
            0
        } else {
            HC_FUSED_MAX_ROWS.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    pub(crate) fn persistence_format(&self) -> String {
        let cfg = &self.cfg;
        let kv_format = match self.kv_format {
            KvFormat::Bf16 => String::new(),
            other => format!(";kv_format={}", other.name()),
        };
        let cached_states = match self.cached_states {
            CachedStates::Exact => String::new(),
            CachedStates::Int8 => ";states=int8".to_string(),
        };
        // The drafter section behind the target's state carries its own
        // identity, so DFlash2 alone shares entries with a plain load. Beside
        // it the MTP caches can be stale, which an MTP load could not tell.
        let hybrid = match (&self.dflash2, &self.mtp) {
            (Some(_), Some(_)) => ";hybrid",
            _ => "",
        };
        format!(
            "{};layers={};kv={}x{};indexer={}/{};idx=tail;mtp={}{hybrid}{kv_format}{cached_states}{};checkpoint={}",
            crate::qwen4exp::config::FORMAT,
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            INDEXER_D,
            cfg.indexer.compress_ratio,
            self.mtp.is_some(),
            self.ane_cache_tag,
            self.checkpoint_id
        )
    }

    /// GPU bytes of one checkpoint of a session.
    fn snapshot_bytes(&self) -> u64 {
        self.session_bytes(1, 1).saturating_sub(self.session_bytes(1, 0))
    }

    /// Has to come before every GPU allocation after the load that is no KV
    /// cache: the experts may hold the memory
    /// ([`ExpertLender::make_room_beside`]).
    pub(super) fn make_room(&self, ctx: &MetalContext, bytes: u64) -> Result<()> {
        match self.expert_cache.as_ref().and_then(ExpertCache::lender) {
            Some(lender) => lender.make_room_beside(ctx, bytes),
            None => Ok(()),
        }
    }

    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Qwen4ExpGraphSnapshot> {
        let cfg = &self.cfg;
        let pos = checkpoint::read_position(r, MAX_SEQ)?;
        self.make_room(ctx, self.snapshot_bytes())?;
        let heads = cfg.linear_num_value_heads;
        let c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::LinearAttention))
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
        let mtp_hidden = match &self.mtp {
            Some(_) => {
                let hidden = Tensor::zeros(ctx, &[cfg.hc_width()], DType::BF16)?;
                hidden.fill_from(r)?;
                Some(hidden)
            }
            None => None,
        };
        let attn_layers = cfg.layer_types.len() - gdn_layers;
        let idx_tail = Tensor::zeros(
            ctx,
            &[
                attn_layers + usize::from(self.mtp.is_some()),
                cfg.indexer.compress_ratio,
                INDEXER_D,
            ],
            DType::BF16,
        )?;
        idx_tail.fill_from(r)?;
        let draft =
            self.dflash2.as_ref().map(|df| (&df.config, self.dflash2_ring_slots(df)));
        let (dflash2, hybrid_mtp_valid) = read_drafter(ctx, draft, pos, r)?;
        Ok(Qwen4ExpGraphSnapshot {
            pos,
            gdn_states,
            gdn_windows,
            ple,
            mtp_hidden,
            idx_tail,
            dflash2,
            hybrid_mtp_valid,
            draft_vocab: DraftVocab::after_disk_restore(pos),
        })
    }

    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen4ExpGraphState> {
        let max_capacity = self.context_cap.min(MAX_SEQ);
        let capacity = round_capacity(capacity.max(1).min(max_capacity))?;
        let lender = self.expert_cache.as_ref().and_then(ExpertCache::lender);
        if let Some(lender) = lender {
            lender.make_room(ctx, self.session_bytes(capacity, 0))?;
        }
        let cfg = &self.cfg;
        let c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let heads = cfg.linear_num_value_heads;
        let ratio = cfg.indexer.compress_ratio;
        let key_rope = (cfg.rotary_dim(), cfg.rope_parameters.rope_theta);
        let idx_rows = qsa::raw_key_ring_rows(self.prefill_chunk);
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                MixerW::Gdn(_) => Ok(LayerState::Gdn {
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
                MixerW::Attn(_) => alloc_attn_caches(
                    ctx,
                    self.kv_format,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    key_rope,
                    ratio,
                    capacity,
                    idx_rows,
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
        let mtp = match &self.mtp {
            Some(_) => Some(MtpState {
                layer: alloc_attn_caches(
                    ctx,
                    self.kv_format,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    key_rope,
                    ratio,
                    capacity,
                    idx_rows,
                )?,
                hidden: Tensor::zeros(ctx, &[cfg.hc_width()], DType::BF16)?,
            }),
            None => None,
        };
        let dflash2 = self
            .dflash2
            .as_ref()
            .map(|df| {
                let slots = self.dflash2_ring_slots(df);
                DFlash2State::new_with_slots(ctx, &df.config, slots, slots)
            })
            .transpose()?;
        let dflash2_full_layers = self
            .dflash2
            .as_ref()
            .map(|df| {
                df.config
                    .layer_sliding_window
                    .iter()
                    .enumerate()
                    .filter_map(|(l, win)| win.is_none().then_some(l))
                    .collect()
            })
            .unwrap_or_default();
        let hybrid = match (&self.dflash2, &self.mtp) {
            (Some(df), Some(_)) => Some(HybridDrafter::new(df.config.sliding_window)),
            _ => None,
        };
        let starts_dflash2 = dflash2.is_some();
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Ok(Qwen4ExpGraphState {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            pos: 0,
            capacity,
            max_capacity,
            rope_delta: 0,
            layers,
            conv_slot: 0,
            ple,
            mtp,
            dflash2,
            dflash2_full_layers,
            hybrid,
            last_draft_dflash2: starts_dflash2,
            last_verified_dflash2: starts_dflash2,
            spec: None,
            #[cfg(target_os = "linux")]
            deferred_gdn: None,
            #[cfg(target_os = "linux")]
            tree: None,
            #[cfg(target_os = "linux")]
            ahead: Default::default(),
            draft_vocab: Default::default(),
            kv_format: self.kv_format,
            key_rope,
            cached_states: self.cached_states,
            kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            ratio,
            idx_rows,
            lender: lender.cloned(),
            snapshot_bytes: self.snapshot_bytes(),
        })
    }

    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen4ExpGraphScratch> {
        // The load planned one, allocated before anything is lent.
        self.make_room(ctx, u64::MAX)?;
        Qwen4ExpGraphScratch::new(ctx, self, capacity)
    }

    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen4ExpGraphBatchScratch> {
        self.make_room(ctx, u64::MAX)?;
        Qwen4ExpGraphBatchScratch::new(ctx, self, capacity)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/qwen4_burst_copy.rs"]
mod burst_copy_tests;

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/qwen4exp_layer_major.rs"]
mod layer_major_tests;

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/qwen4exp_last_layer.rs"]
mod last_layer_tests;

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/qwen4exp_trunk_reduction.rs"]
mod trunk_reduction_tests;

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/qwen4exp_lend.rs"]
mod lend_tests;
