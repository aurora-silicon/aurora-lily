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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;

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
    checkpoint, expect_layout_end, rows, scheduling,
};
use crate::experts::expert_cache::{
    ExpertCache, ExpertCacheBuilder, ExpertCacheStats,
};
use crate::experts::expert_prefetch::PrefetchSetup;
use crate::experts::expert_store::{
    ExpertStore, GGUF_REGION_NAMES, GgufExpertStore, LiveUsage, SlotPolicy,
    UsageRanking,
};
use crate::gguf::embed::PagedEmbed;
use crate::gguf::{GgmlType, Gguf, Mapped, TensorInfo};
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
    q_norm_rope_split_rows, sdpa_rows_split, sdpa_rows_split_nvfp4, sdpa_rows_split_q8,
    sdpa_rows_split_q8_scratch_numel, sdpa_rows_split_scratch_numel,
    sdpa_verify_q8_gated,
};
use crate::kernels::attention::{
    Kv, KvCache, KvFormat, k_norm_rope_scatter_decode, kv_dequant_nvfp4, kv_dequant_q8,
    q_norm_rope_split_decode, rope_neox, scatter_kv, sdpa_decode,
    sdpa_decode_split64_bf16_gated, sdpa_prefill, sdpa_split64_scratch_splits,
    split_q_gate,
};
use crate::kernels::dflash2::{
    fill_block_ids_u32, pack_aux_bf16, pack_aux_hc_mean_bf16,
};
use crate::kernels::elementwise::{
    ARGMAX_GROUPS, add_bf16, copy_words, gather_row_bf16, sigmoid_mul_bf16,
};
use crate::kernels::loop_sidecar::{loop_hc_syndrome, loop_select_rows};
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
use crate::kernels::norm::rmsnorm_bf16;
use crate::kernels::ple;
use crate::kernels::qsa::{self, INDEXER_D, SparseAttnRoute, SparseSplitScratch};
use crate::kernels::qwen_gguf::{
    GEMV_MAX_ROWS, GEMV_MAX_ROWS_WIDE, HcInjectTarget, QWeight, dequant_bf16,
    g16_verify_enabled, gemv_supports_wide, hc_read_gguf, moe_verify_grouped_supports,
    use_g16_kernels, use_g16_moe,
};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, VerifyBarriers, VerifySampling,
    draft_params, draft_step, sample_draft_f32, sample_draft_prob_f32, sample_f32,
};
use crate::kernels::state_codec::{self, CachedStates, state_codec_layer_bytes};
use crate::kernels::skinny;
use crate::kernels::spec::{
    SLOT_ACCEPTED, SLOT_KEEP, copy_row, ctrl_word, ctrl_words, slot_block, slot_count,
    slot_pos, spec_accept,
};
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
    NARROW_COPY, adaptive_depth_env, dflash2_hybrid_env, gate_mtp_proposals,
};
use crate::tensor::{DType, Tensor};
use crate::weights::{
    GgufLinear, LinearWeights, Loader, MlpWeights, MoeWeights, QuantMode, QuantWeights,
    expect_shape, infer_affine_bits,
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

/// Most draft tokens a speculative step may verify at once (up to 16 rows
/// including the pending token, matching wide verbatim `ContextCopy` bursts).
pub(crate) const MAX_DRAFTS: usize = 15;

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

fn configured_prefill_chunk() -> usize {
    std::env::var("LILY_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|c| c.is_power_of_two() && (256..=PREFILL_CHUNK * 2).contains(c))
        .unwrap_or(PREFILL_CHUNK)
}

fn use_concurrent_encoder(rows: usize) -> bool {
    if let Some(forced) = std::env::var_os("LILY_BATCHED_ENCODER") {
        return forced != "serial";
    }
    rows <= CONCURRENT_ROWS_MAX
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

fn attn_layer_bytes(
    cfg: &Qwen4ExpConfig,
    kv_format: KvFormat,
    capacity: usize,
) -> usize {
    let per_token =
        2 * cfg.num_key_value_heads * kv_format.row_bytes(cfg.head_dim) + INDEXER_D * 2;
    capacity * per_token
        + block_key_rows(capacity, cfg.indexer.compress_ratio) * INDEXER_D * 2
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

/// Per-layer verify rollback capture (mid-state copies or Linux replay mode).
struct Capture {
    mid: Option<Tensor>,
    #[cfg(target_os = "linux")]
    state_before: Option<(Tensor, Tensor)>,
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

fn memory_reserve(ram: u64) -> u64 {
    const GB: u64 = 1 << 30;
    (12 * GB).max(ram / 6)
}

fn footprint_target(ram: u64, limit: Option<u64>) -> u64 {
    let target = ram.saturating_sub(memory_reserve(ram));
    limit.map_or(target, |l| target.min(l))
}

fn gguf_scratch_reserve(config: &Qwen4ExpConfig, has_matrix_units: bool) -> u64 {
    if config.hidden_size <= 2048 {
        if has_matrix_units { 1 << 30 } else { 768 << 20 }
    } else {
        2 << 30
    }
}

const EMBED_TYPES: &[GgmlType] = &[
    GgmlType::Bf16,
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Iq4Nl,
];

fn gguf_resident_bytes(
    g: &Gguf,
    config: &Qwen4ExpConfig,
    first_unused: usize,
    embed_name: &str,
    paged_embed: bool,
    loads_draft_embed: bool,
) -> u64 {
    let trunk = config.num_hidden_layers;
    let dv = config.linear_value_head_dim;
    let mut bytes = 0u64;
    for t in &g.tensors {
        if t.name == NGRAM_TABLE {
            continue;
        }
        let blk = block_index(&t.name);
        if blk.is_some_and(|il| il >= first_unused) {
            continue;
        }
        if blk.is_some_and(|il| il < trunk)
            && GGUF_REGION_NAMES.iter().any(|s| t.name.ends_with(s))
        {
            continue;
        }
        if paged_embed && t.name == embed_name {
            if loads_draft_embed {
                let kept = DRAFT_LOW_ROWS
                    + config.vocab_size.saturating_sub(DRAFT_SPECIAL_FROM);
                bytes += (kept * t.row_bytes()) as u64;
            }
            continue;
        }
        if t.name.ends_with("ssm_out.weight") && !dv.is_multiple_of(t.ty.block_values())
        {
            let q8_rb = GgmlType::Q8_0.row_bytes(t.row_len()).unwrap_or(t.row_bytes());
            bytes += (t.rows() * q8_rb) as u64;
        } else {
            bytes += t.bytes;
        }
    }
    bytes
}

fn probe_gpu_headroom(ctx: &MetalContext, bytes: u64) -> Result<()> {
    const CHUNK: u64 = 512 << 20;
    let mut left = bytes;
    let mut held = Vec::new();
    while left > 0 {
        let n = left.min(CHUNK) as usize;
        held.push(Tensor::zeros(ctx, &[n], DType::I8)?);
        left -= n as u64;
    }
    drop(held);
    Ok(())
}

fn alloc_gguf_cache_dynamic(
    ctx: &MetalContext,
    store: &GgufExpertStore,
    initial_buckets: Vec<usize>,
    probe_bytes: u64,
    allow_shrink: bool,
) -> Result<(ExpertCache, Vec<usize>, bool)> {
    let try_alloc = |buckets: &[usize]| -> Result<ExpertCache> {
        let cache = ExpertCache::new_gguf(ctx, store, buckets)?;
        if probe_bytes > 0 {
            probe_gpu_headroom(ctx, probe_bytes)?;
        }
        Ok(cache)
    };
    let first_err = match try_alloc(&initial_buckets) {
        Ok(cache) => return Ok((cache, initial_buckets, false)),
        Err(e) if !allow_shrink => return Err(e),
        Err(e) => e,
    };
    let min_buckets: Vec<usize> = store
        .buckets()
        .iter()
        .map(|b| store.experts().min(b.layers.len() * store.experts()))
        .collect();
    let min_bytes = store.slab_bytes(&min_buckets);
    let mut hi = store.slab_bytes(&initial_buckets);
    let mut lo = min_bytes;
    if hi <= lo {
        return Err(first_err);
    }
    let mut best_buckets = min_buckets;
    let best_cache = try_alloc(&best_buckets).map_err(|_| first_err)?;
    drop(best_cache);
    const GRANULARITY: u64 = 128 << 20;
    while hi.saturating_sub(lo) > GRANULARITY {
        let mid = lo + (hi - lo) / 2;
        let cand = store.split_slots_for_budget(mid)?;
        match try_alloc(&cand) {
            Ok(c) => {
                drop(c);
                best_buckets = cand;
                lo = mid;
            }
            Err(_) => {
                hi = mid;
            }
        }
    }
    let mut final_budget = store.slab_bytes(&best_buckets);
    loop {
        match try_alloc(&best_buckets) {
            Ok(cache) => return Ok((cache, best_buckets, true)),
            Err(e) => {
                if final_budget <= min_bytes {
                    return Err(e);
                }
                final_budget = final_budget.saturating_sub(GRANULARITY).max(min_bytes);
                best_buckets = store.split_slots_for_budget(final_budget)?;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_gguf_expert_buckets(
    store: &GgufExpertStore,
    config: &Qwen4ExpConfig,
    resident_bytes: u64,
    memory_limit: Option<u64>,
    expert_slots: Option<usize>,
    scratch_reserve: u64,
    session_reserve: u64,
) -> Result<Option<Vec<usize>>> {
    let total_slices = config.num_hidden_layers * config.num_experts;
    if let Some(n) = expert_slots {
        return Ok(Some(store.split_slots_for_total(n)?));
    }
    let Some(limit) = memory_limit else {
        return Ok(None);
    };
    let trunk_exps = store.total_expert_bytes();
    let fixed =
        resident_bytes.saturating_add(scratch_reserve).saturating_add(session_reserve);
    if fixed.saturating_add(trunk_exps) <= limit {
        return Ok(None);
    }
    let slab_budget = limit.saturating_sub(fixed);
    let min_slab = store.min_slab_bytes();
    ensure!(
        slab_budget >= min_slab,
        "memory limit {:.2} GiB cannot hold {:.2} GiB resident weights + {:.2} GiB \
         scratch/session + {:.2} GiB minimum GGUF expert slab",
        limit as f64 / (1u64 << 30) as f64,
        resident_bytes as f64 / (1u64 << 30) as f64,
        scratch_reserve.saturating_add(session_reserve) as f64 / (1u64 << 30) as f64,
        min_slab as f64 / (1u64 << 30) as f64,
    );
    let buckets = store.split_slots_for_budget(slab_budget)?;
    let chosen: usize = buckets.iter().sum();
    if chosen >= total_slices {
        return Ok(None);
    }
    Ok(Some(buckets))
}

fn plan_expert_slots(
    target: u64,
    experts: u64,
    other: u64,
    slices: u64,
    num_experts: usize,
    session: u64,
    fit_session: u64,
) -> Option<usize> {
    const GB: u64 = 1 << 30;
    let scratch = 5 * GB;
    if experts + other + scratch + fit_session <= target {
        return None;
    }
    let slice = experts / slices.max(1);
    let budget = target.saturating_sub(other + scratch + session);
    Some(((budget / slice.max(1)) as usize).max(2 * num_experts).min(slices as usize))
}

#[cfg(target_os = "linux")]
fn native_footprint_limit(
    ram: Option<u64>,
    limit: Option<u64>,
    heap: u64,
) -> Option<u64> {
    let target = ram.map_or(limit, |r| Some(footprint_target(r, limit)));
    let cap = cap_limit_to_working_set(u64::MAX, heap);
    if cap < target.unwrap_or(u64::MAX) { Some(cap) } else { limit }
}

fn auto_expert_slots(
    ckpt: &Checkpoint,
    config: &Qwen4ExpConfig,
    storage: NgramStorage,
    ram: Option<u64>,
    limit: Option<u64>,
    session: u64,
    fit_session: u64,
) -> Option<usize> {
    const GB: u64 = 1 << 30;
    let target = match (ram, limit) {
        (Some(ram), limit) => footprint_target(ram, limit),
        (None, Some(limit)) => limit,
        (None, None) => return None,
    };
    let (mut experts, mut other) = (0u64, 0u64);
    for name in ckpt.names() {
        let bytes = ckpt.meta(name)?.byte_len() as u64;
        if (name.starts_with(DIR_PREFIX) || name.starts_with(DIR_OMLX_PREFIX))
            && (name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp."))
        {
            experts += bytes;
        } else if storage == NgramStorage::Paged
            && (name.contains("ngram_embedding.shard_")
                || name.contains("ngram_embedding.shards."))
        {
        } else {
            other += bytes;
        }
    }
    let slices = (config.num_hidden_layers * config.num_experts) as u64;
    let slice = experts / slices.max(1);
    let fit_session = if limit.is_some() { fit_session } else { 0 };
    let slots = plan_expert_slots(
        target,
        experts,
        other,
        slices,
        config.num_experts,
        session,
        fit_session,
    )?;
    eprintln!(
        "expert cache: a {:.1} GB footprint target ({}) holds {:.1} GB of resident weights, {:.1} GB for one full session and {} of {slices} experts ({:.1} of {:.1} GB); the rest is served from the checkpoint",
        target as f64 / GB as f64,
        match (ram, limit) {
            (Some(r), Some(l)) if l < footprint_target(r, None) =>
                format!("memory ceiling {:.1} GB", l as f64 / GB as f64),
            (Some(r), _) => format!(
                "{:.1} GB of memory less a {:.1} GB reserve",
                r as f64 / GB as f64,
                memory_reserve(r) as f64 / GB as f64
            ),
            (None, _) => "memory ceiling, the machine's memory unknown".into(),
        },
        other as f64 / GB as f64,
        session as f64 / GB as f64,
        slots,
        slots as f64 * slice as f64 / GB as f64,
        experts as f64 / GB as f64
    );
    if session > 0 {
        eprintln!(
            "expert cache: the session reserve costs {} slots ({:.1} GB); a shorter --max-seq keeps more experts resident",
            (session / slice.max(1)).min(slices),
            session as f64 / GB as f64
        );
    }
    Some(slots)
}

fn native_lru_share(
    requested: Option<f64>,
    uniform: bool,
    n_slots: usize,
    layers: usize,
    experts: usize,
) -> f64 {
    match requested {
        Some(req) => SlotPolicy::lru_share_for(req, experts, n_slots),
        None if uniform && n_slots < layers * experts => 1.0,
        None => SlotPolicy::lru_share_for(0.1, experts, n_slots),
    }
}

fn compute_session_bytes(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    compute_session_bytes_for(
        cfg,
        mtp,
        kv_format,
        CachedStates::Exact,
        capacity,
        checkpoints,
    )
}

fn compute_session_bytes_for(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cached_states: CachedStates,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    let capacity = round_capacity(capacity)?;
    let count =
        |kind: LayerType| cfg.layer_types.iter().filter(|t| **t == kind).count();
    let attn_layers = count(LayerType::FullAttention) + usize::from(mtp);
    let caches = attn_layers * attn_layer_bytes(cfg, kv_format, capacity);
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

fn compute_session_peak(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    Ok(compute_session_bytes(cfg, mtp, kv_format, capacity, checkpoints)?
        + attn_layer_bytes(cfg, kv_format, round_capacity(capacity)?) as u64)
}

fn compute_longest_context(
    cfg: &Qwen4ExpConfig,
    mtp: bool,
    kv_format: KvFormat,
    cap: usize,
    room: u64,
    checkpoints: usize,
) -> Result<usize> {
    let peak = |context: usize| {
        compute_session_peak(
            cfg,
            mtp,
            kv_format,
            (context + LOOKAHEAD).min(MAX_SEQ),
            checkpoints,
        )
    };
    let mut context = cap;
    while context > 4096 && peak(context)? > room {
        let capacity = round_capacity(context + LOOKAHEAD)?;
        context = capacity.saturating_sub(CAPACITY_STEP + LOOKAHEAD).max(4096);
    }
    Ok(context)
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
    ffn: Box<MoeWeights>,
}

struct MtpW {
    norm_embedding: Tensor,
    norm_hidden: Tensor,
    fc_embedding: LinearWeights,
    fc_hidden: LinearWeights,
    layer: LayerW,
    mixer: HcW,
    lm_head: Option<LinearWeights>,
}

impl MtpW {
    fn head<'a>(&'a self, trunk: &'a LinearWeights) -> &'a LinearWeights {
        self.lm_head.as_ref().unwrap_or(trunk)
    }
}

// --- GGUF loading helpers (reversing llama.cpp qwen4exp layout) ------------

fn f32s(g: &Gguf, name: &str) -> Result<(Vec<f32>, TensorInfo)> {
    let t = g.require(name)?.clone();
    ensure!(t.ty == GgmlType::F32, "{name} is {:?}, expected F32", t.ty);
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let vals = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((vals, t))
}

fn exact_bf16(
    ctx: &MetalContext,
    v: &[f32],
    shape: &[usize],
    name: &str,
) -> Result<Tensor> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    if let Some(i) = b.iter().zip(v).position(|(b, &x)| b.to_f32() != x) {
        bail!("{name}[{i}] = {} is not an exact bfloat16 value", v[i]);
    }
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&b), shape, DType::BF16)
}

fn exact_bf16_weight(
    ctx: &MetalContext,
    v: &[f32],
    cols: usize,
    rows: usize,
) -> Result<QWeight> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    if b.iter().zip(v).all(|(b, &x)| b.to_f32() == x) {
        QWeight::from_bytes(ctx, bytemuck::cast_slice(&b), GgmlType::Bf16, cols, rows)
    } else {
        QWeight::from_bytes(ctx, bytemuck::cast_slice(v), GgmlType::F32, cols, rows)
    }
}

fn small_weight(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<LinearWeights> {
    let (v, t) = f32s(g, name)?;
    Ok(LinearWeights::Gguf(GgufLinear {
        parts: vec![exact_bf16_weight(ctx, &v, t.row_len(), t.rows())?],
    }))
}

fn unfold_norm(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<Tensor> {
    let (v, _) = f32s(g, name)?;
    let w: Vec<f32> = v.iter().map(|&x| x - 1.0).collect();
    if let Some(i) = w.iter().zip(&v).position(|(&w, &x)| w + 1.0 != x) {
        bail!("{name}[{i}] does not unfold from 1 + w exactly");
    }
    exact_bf16(ctx, &w, &[w.len()], name)
}

fn tiled_of_grouped(h: usize, n_k: usize, r: usize) -> usize {
    (h % r) * n_k + h / r
}

fn regroup(src: &[u8], unit: usize, n_k: usize, r: usize, dst: &mut [u8]) {
    for h in 0..n_k * r {
        let s = tiled_of_grouped(h, n_k, r);
        dst[h * unit..(h + 1) * unit].copy_from_slice(&src[s * unit..(s + 1) * unit]);
    }
}

fn quantize_q8_0_row(src: &[f32], dst: &mut [u8]) {
    for (vals, blk) in src.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let amax = vals.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = f16::from_f32(amax / 127.0);
        let id = if d.to_f32() != 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for (i, &x) in vals.iter().enumerate() {
            blk[2 + i] = (x * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn regrouped(
    ctx: &MetalContext,
    g: &Gguf,
    name: &str,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    columns: bool,
) -> Result<QWeight> {
    let t = g.require(name)?.clone();
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let rb = t.row_bytes();
    if columns {
        let cols = t.row_len();
        ensure!(head_rows * n_k * r == cols, "{name}: rows are not {} heads", n_k * r);
        if head_rows.is_multiple_of(t.ty.block_values()) {
            let unit = t.ty.row_bytes(head_rows)?;
            let mut out = vec![0u8; raw.len()];
            for (s, d) in raw.chunks_exact(rb).zip(out.chunks_exact_mut(rb)) {
                regroup(s, unit, n_k, r, d);
            }
            let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
            return QWeight::new(buf, t.ty, cols, t.rows());
        }
        ensure!(
            cols.is_multiple_of(GgmlType::Q8_0.block_values()),
            "{name}: column count {cols} is not a multiple of 32"
        );
        let q8_rb = GgmlType::Q8_0.row_bytes(cols)?;
        let mut out = vec![0u8; t.rows() * q8_rb];
        out.par_chunks_exact_mut(q8_rb).zip(raw.par_chunks_exact(rb)).try_for_each(
            |(dst_row, src_row)| -> Result<()> {
                let mut f = vec![0f32; cols];
                crate::gguf::dequantize(t.ty, src_row, &mut f)?;
                let mut grouped = vec![0f32; cols];
                regroup(
                    bytemuck::cast_slice(&f),
                    4 * head_rows,
                    n_k,
                    r,
                    bytemuck::cast_slice_mut(&mut grouped),
                );
                quantize_q8_0_row(&grouped, dst_row);
                Ok(())
            },
        )?;
        let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
        return QWeight::new(buf, GgmlType::Q8_0, cols, t.rows());
    }
    let mut out = raw.clone();
    let at = first_v_row * rb;
    ensure!(
        t.rows() == first_v_row + n_k * r * head_rows,
        "{name}: {} rows are not {first_v_row} + {} heads",
        t.rows(),
        n_k * r
    );
    regroup(&raw[at..], head_rows * rb, n_k, r, &mut out[at..]);
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, t.ty, t.row_len(), t.rows())
}

#[allow(clippy::too_many_arguments)]
fn regrouped_raw(
    ctx: &MetalContext,
    raw: &[u8],
    ty: GgmlType,
    cols: usize,
    rows: usize,
    row_bytes: usize,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    name: &str,
) -> Result<QWeight> {
    ensure!(
        rows == first_v_row + n_k * r * head_rows,
        "{name}: {rows} rows are not {first_v_row} + {} heads",
        n_k * r
    );
    ensure!(raw.len() == rows * row_bytes, "{name}: byte length mismatch");
    let mut out = raw.to_vec();
    let at = first_v_row * row_bytes;
    regroup(&raw[at..], head_rows * row_bytes, n_k, r, &mut out[at..]);
    if ty == GgmlType::F32 {
        let vals: Vec<f32> = out
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        return exact_bf16_weight(ctx, &vals, cols, rows);
    }
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, ty, cols, rows)
}

fn regrouped_f32(
    g: &Gguf,
    name: &str,
    head: usize,
    n_k: usize,
    r: usize,
) -> Result<Vec<f32>> {
    let (v, _) = f32s(g, name)?;
    ensure!(v.len() == n_k * r * head, "{name} has {} values", v.len());
    let mut out = v.clone();
    regroup(
        bytemuck::cast_slice(&v),
        4 * head,
        n_k,
        r,
        bytemuck::cast_slice_mut(&mut out),
    );
    Ok(out)
}

fn conv_tap_major(
    ctx: &MetalContext,
    v: &[f32],
    channels: usize,
    taps: usize,
    name: &str,
    exact: bool,
) -> Result<Tensor> {
    ensure!(v.len() == channels * taps, "{name} has {} values", v.len());
    let mut t = vec![0f32; v.len()];
    for c in 0..channels {
        for k in 0..taps {
            t[k * channels + c] = v[c * taps + k];
        }
    }
    if exact {
        exact_bf16(ctx, &t, &[taps, channels], name)
    } else {
        let b: Vec<bf16> = t.iter().map(|&x| bf16::from_f32(x)).collect();
        Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&b),
            &[taps, channels],
            DType::BF16,
        )
    }
}

fn qweight_row_view(w: &QWeight, start_row: usize, rows: usize) -> Result<QWeight> {
    ensure!(
        start_row + rows <= w.rows,
        "row view {start_row}..{} past {}",
        start_row + rows,
        w.rows
    );
    let view = w.t.view(start_row * w.row_bytes, &[rows * w.row_bytes])?;
    QWeight::new(view, w.ty, w.cols, rows)
}

fn mapped_linear(m: &Mapped, names: &[&str]) -> Result<LinearWeights> {
    Ok(LinearWeights::Gguf(GgufLinear {
        parts: names.iter().map(|n| m.q(n)).collect::<Result<_>>()?,
    }))
}

fn open_ngram_table(source: &Path, ple: &PleConfig) -> Result<NgramTable> {
    if source.is_file() {
        let table = PagedTable::open_gguf(source, NGRAM_TABLE)?;
        ensure!(
            table.rows() >= ple.padded_vocab_size && table.width() == ple.head_dim(),
            "the n-gram table in {} is [{}, {}], expected [>={}, {}]",
            source.display(),
            table.rows(),
            table.width(),
            ple.padded_vocab_size,
            ple.head_dim()
        );
        return Ok(NgramTable::Paged(Arc::new(table)));
    }
    let theirs = Qwen4ExpConfig::from_model_dir(source)
        .with_context(|| format!("n-gram table checkpoint {}", source.display()))?;
    let t = theirs.ple.context("the n-gram table checkpoint has no PLE")?;
    ensure!(
        t.layer_multipliers == ple.layer_multipliers
            && t.head_vocab_sizes == ple.head_vocab_sizes
            && t.head_offsets == ple.head_offsets
            && t.padded_vocab_size == ple.padded_vocab_size
            && t.embed_dim == ple.embed_dim
            && t.heads_per_ngram == ple.heads_per_ngram,
        "the n-gram table at {} hashes differently from the GGUF",
        source.display()
    );
    ensure!(
        t.quantization.bits == PagedTable::BITS,
        "the n-gram table at {} is not {}-bit",
        source.display(),
        PagedTable::BITS
    );
    let ckpt = Checkpoint::open(source)?;
    let bases = ngram::shard_bases(
        &format!("model.language_model.layers.{}.ple.", t.layer),
        t.table_shards,
    );
    let table = PagedTable::open(&ckpt, &bases, t.quantization.group_size)?;
    ensure!(
        table.rows() == ple.padded_vocab_size && table.width() == ple.head_dim(),
        "the n-gram table is [{}, {}]",
        table.rows(),
        table.width()
    );
    Ok(NgramTable::Paged(Arc::new(table)))
}

/// Estimates extra GPU bytes allocated by load-time `Q8_0NaxTile16x32`
/// repacking of verified-safe dense projections (attention Q/K/V/O, indexer
/// Q/K, shared experts, PLE). Because the raw GGUF file stays mmapped, these
/// repacked copies add on top of the mapped file bytes.
fn gguf_repacked_q8_bytes(g: &Gguf, first_unused: usize) -> u64 {
    const REPACK_SUFFIXES: &[&str] = &[
        ".attn_q.weight",
        ".attn_k.weight",
        ".attn_v.weight",
        ".attn_output.weight",
        ".indexer.q_proj.weight",
        ".indexer.k_proj.weight",
        ".ffn_gate_shexp.weight",
        ".ffn_up_shexp.weight",
        ".ffn_down_shexp.weight",
        ".ple_key.weight",
        ".ple_value.weight",
    ];
    let mut bytes = 0u64;
    for t in &g.tensors {
        if t.ty != GgmlType::Q8_0 {
            continue;
        }
        if !block_index(&t.name).is_some_and(|il| il < first_unused) {
            continue;
        }
        if !REPACK_SUFFIXES.iter().any(|s| t.name.ends_with(s)) {
            continue;
        }
        let cols = t.row_len();
        let rows = t.rows();
        if cols < 32
            || !cols.is_multiple_of(32)
            || !crate::kernels::linear::repacked_q8_0_fits_i32(rows, cols)
        {
            continue;
        }
        if let Ok(n) = crate::kernels::glm53::repack_q8_0_nax_tile_bytes(cols, rows) {
            bytes = bytes.saturating_add(n as u64);
        }
    }
    bytes
}

struct GgufLoader<'a> {
    ctx: &'a MetalContext,
    g: &'a Gguf,
    m: &'a Mapped,
    cfg: &'a Qwen4ExpConfig,
    expert_cache: Option<&'a ExpertCache>,
    /// Repack verified-safe dense Q8_0 weights into `Q8_0NaxTile16x32`
    /// (`LILY_REPACK_Q8=1` / `--repack-q8`, Linux matrix-unit GPUs only).
    repack: bool,
}

impl GgufLoader<'_> {
    /// Repacks `w` into `Q8_0NaxTile16x32` when repacking is enabled and `w`
    /// is an eligible whole Q8_0 tensor; otherwise returns `w` unchanged.
    /// Only call for weights that only ever go through standard dense
    /// linear dispatch (`gemm_q8_0_i8_sets` / `gemv_sets`); never for HC,
    /// GDN, expert, embedding, or `lm_head` weights.
    fn repack_if_eligible(&self, w: QWeight) -> Result<QWeight> {
        use crate::kernels::glm53::QWeightLayout;
        if !self.repack
            || w.ty != GgmlType::Q8_0
            || w.layout != QWeightLayout::RowMajor
            || w.cols < 32
            || !w.cols.is_multiple_of(32)
            || (w.cols / 32).checked_mul(34) != Some(w.row_bytes)
            || !crate::kernels::linear::repacked_q8_0_fits_i32(w.rows, w.cols)
        {
            return Ok(w);
        }
        let p = self.ctx.begin_concurrent()?;
        let dst = crate::kernels::glm53::repack_q8_0_nax_tile(self.ctx, &p, &w)?;
        p.commit_wait()?;
        Ok(dst)
    }

    /// [`mapped_linear`] with each part repacked when eligible.
    fn lin_repack(&self, names: &[&str]) -> Result<LinearWeights> {
        Ok(LinearWeights::Gguf(GgufLinear {
            parts: names
                .iter()
                .map(|n| self.repack_if_eligible(self.m.q(n)?))
                .collect::<Result<_>>()?,
        }))
    }
}

impl GgufLoader<'_> {
    fn hc(&self, prefix: &str, side: &str, inject: bool) -> Result<HcW> {
        let merged = format!("{prefix}{side}_down_inject.weight");
        let (down, inj) = if inject && self.g.tensor(&merged).is_some() {
            let di = self.m.q(&merged)?;
            let lr = self.cfg.hc_lowrank;
            let g = self.cfg.hc_count;
            let d = LinearWeights::Gguf(GgufLinear {
                parts: vec![qweight_row_view(&di, 0, lr)?],
            });
            let i = LinearWeights::Gguf(GgufLinear {
                parts: vec![qweight_row_view(&di, lr, g)?],
            });
            (d, Some(i))
        } else {
            let d = mapped_linear(self.m, &[&format!("{prefix}{side}_down.weight")])?;
            let i = if inject {
                Some(mapped_linear(
                    self.m,
                    &[&format!("{prefix}{side}_inject.weight")],
                )?)
            } else {
                None
            };
            (d, i)
        };
        Ok(HcW {
            norm: unfold_norm(
                self.ctx,
                self.g,
                &format!("{prefix}{side}_norm.weight"),
            )?,
            down,
            up: mapped_linear(self.m, &[&format!("{prefix}{side}_up.weight")])?,
            inject: inj,
        })
    }

    fn hc_with_norm(
        &self,
        prefix: &str,
        side: &str,
        norm_name: &str,
        inject: bool,
    ) -> Result<HcW> {
        let mut hc = self.hc(prefix, side, inject)?;
        if norm_name != format!("{prefix}{side}_norm.weight")
            && self.g.tensor(norm_name).is_some()
        {
            hc.norm = unfold_norm(self.ctx, self.g, norm_name)?;
        }
        Ok(hc)
    }

    fn gdn(&self, b: &str) -> Result<GdnW> {
        let c = self.cfg;
        let (n_k, n_v) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let r = n_v / n_k;
        let dv = c.linear_value_head_dim;
        let qk = 2 * n_k * c.linear_key_head_dim;
        let conv_c = c.gdn_conv_channels();
        let merged_qkvz = format!("{b}attn_qkv_gate.weight");
        let (qkv, z) = if let Some(t) = self.g.tensor(&merged_qkvz).cloned() {
            let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
            let rb = t.row_bytes();
            let qkv_bytes = conv_c * rb;
            let qkv = regrouped_raw(
                self.ctx,
                &raw[..qkv_bytes],
                t.ty,
                t.row_len(),
                conv_c,
                rb,
                qk,
                dv,
                n_k,
                r,
                &merged_qkvz,
            )?;
            let z = regrouped_raw(
                self.ctx,
                &raw[qkv_bytes..],
                t.ty,
                t.row_len(),
                n_v * dv,
                rb,
                0,
                dv,
                n_k,
                r,
                &merged_qkvz,
            )?;
            (qkv, z)
        } else {
            let qkv = regrouped(
                self.ctx,
                self.g,
                &format!("{b}attn_qkv.weight"),
                qk,
                dv,
                n_k,
                r,
                false,
            )?;
            let z = regrouped(
                self.ctx,
                self.g,
                &format!("{b}attn_gate.weight"),
                0,
                dv,
                n_k,
                r,
                false,
            )?;
            (qkv, z)
        };
        let out = regrouped(
            self.ctx,
            self.g,
            &format!("{b}ssm_out.weight"),
            0,
            dv,
            n_k,
            r,
            true,
        )?;
        let merged_ba = format!("{b}ssm_beta_alpha.weight");
        let (alpha, beta) = if let Some(t) = self.g.tensor(&merged_ba).cloned() {
            let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
            let rb = t.row_bytes();
            let half = n_v * rb;
            let beta = regrouped_raw(
                self.ctx,
                &raw[..half],
                t.ty,
                t.row_len(),
                n_v,
                rb,
                0,
                1,
                n_k,
                r,
                &merged_ba,
            )?;
            let alpha = regrouped_raw(
                self.ctx,
                &raw[half..],
                t.ty,
                t.row_len(),
                n_v,
                rb,
                0,
                1,
                n_k,
                r,
                &merged_ba,
            )?;
            (alpha, beta)
        } else {
            let ab = |name: &str| -> Result<QWeight> {
                let full = format!("{b}{name}.weight");
                let t = self.g.require(&full)?.clone();
                let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
                regrouped_raw(
                    self.ctx,
                    &raw,
                    t.ty,
                    t.row_len(),
                    n_v,
                    t.row_bytes(),
                    0,
                    1,
                    n_k,
                    r,
                    &full,
                )
            };
            (ab("ssm_alpha")?, ab("ssm_beta")?)
        };
        let in_proj =
            LinearWeights::Gguf(GgufLinear { parts: vec![qkv, z, alpha, beta] });
        let (conv, _) = f32s(self.g, &format!("{b}ssm_conv1d.weight"))?;
        let taps = c.linear_conv_kernel_dim;
        let mut conv_g = conv.clone();
        regroup(
            bytemuck::cast_slice(&conv[qk * taps..]),
            4 * dv * taps,
            n_k,
            r,
            bytemuck::cast_slice_mut(&mut conv_g[qk * taps..]),
        );
        let a = regrouped_f32(self.g, &format!("{b}ssm_a"), 1, n_k, r)?;
        let a_log: Vec<f32> = a
            .iter()
            .map(|&a| {
                ensure!(a < 0.0, "{b}ssm_a holds {a}, not -exp(A_log)");
                Ok((-f64::from(a)).ln() as f32)
            })
            .collect::<Result<_>>()?;
        let dt = regrouped_f32(self.g, &format!("{b}ssm_dt.bias"), 1, n_k, r)?;
        let (norm_w, _) = f32s(self.g, &format!("{b}ssm_norm.weight"))?;
        Ok(GdnW {
            in_proj_qkv: in_proj.view_rows(0, conv_c)?,
            in_proj_z: in_proj.view_rows(conv_c, n_v * dv)?,
            in_proj_a: in_proj.view_rows(conv_c + n_v * dv, n_v)?,
            in_proj_b: in_proj.view_rows(conv_c + n_v * dv + n_v, n_v)?,
            in_proj,
            conv_w: conv_tap_major(
                self.ctx,
                &conv_g,
                conv_c,
                taps,
                "ssm_conv1d",
                true,
            )?,
            a_log: Tensor::from_f32(self.ctx, &a_log, &[n_v])?,
            dt_bias: exact_bf16(self.ctx, &dt, &[n_v], "ssm_dt.bias")?,
            norm_w: Tensor::from_f32(self.ctx, &norm_w, &[norm_w.len()])?,
            out_proj: LinearWeights::Gguf(GgufLinear { parts: vec![out] }),
        })
    }

    fn attn(&self, b: &str, names: &LayerNames) -> Result<AttnW> {
        let q_name =
            resolve_name_or_default(self.g, &names.q, &format!("{b}attn_q.weight"));
        let k_name =
            resolve_name_or_default(self.g, &names.k, &format!("{b}attn_k.weight"));
        let v_name =
            resolve_name_or_default(self.g, &names.v, &format!("{b}attn_v.weight"));
        let o_name = resolve_name_or_default(
            self.g,
            &names.o,
            &format!("{b}attn_output.weight"),
        );
        let qn_name = resolve_name_or_default(
            self.g,
            &names.q_norm,
            &format!("{b}attn_q_norm.weight"),
        );
        let kn_name = resolve_name_or_default(
            self.g,
            &names.k_norm,
            &format!("{b}attn_k_norm.weight"),
        );
        let qkv_proj = self.lin_repack(&[&q_name, &k_name, &v_name])?;
        let c = self.cfg;
        let q_rows = 2 * c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let iq_name = format!("{b}indexer.q_proj.weight");
        let ik_name = format!("{b}indexer.k_proj.weight");
        let tq = self.g.require(&iq_name)?;
        let tk = self.g.require(&ik_name)?;
        let qk_proj = if tq.ty == tk.ty && tq.row_len() == tk.row_len() {
            let mut raw = Vec::with_capacity(usize::try_from(tq.bytes + tk.bytes)?);
            raw.extend_from_slice(&self.g.read_bytes(tq.offset, tq.bytes as usize)?);
            raw.extend_from_slice(&self.g.read_bytes(tk.offset, tk.bytes as usize)?);
            LinearWeights::Gguf(GgufLinear {
                parts: vec![self.repack_if_eligible(QWeight::from_bytes(
                    self.ctx,
                    &raw,
                    tq.ty,
                    tq.row_len(),
                    tq.rows() + tk.rows(),
                )?)?],
            })
        } else {
            self.lin_repack(&[&iq_name, &ik_name])?
        };
        Ok(AttnW {
            q_proj: qkv_proj.view_rows(0, q_rows)?,
            k_proj: qkv_proj.view_rows(q_rows, kv)?,
            v_proj: qkv_proj.view_rows(q_rows + kv, kv)?,
            qkv_proj,
            q_norm: unfold_norm(self.ctx, self.g, &qn_name)?,
            k_norm: unfold_norm(self.ctx, self.g, &kn_name)?,
            o_proj: self.lin_repack(&[&o_name])?,
            indexer: IndexerW {
                qk_proj,
                q_norm: unfold_norm(
                    self.ctx,
                    self.g,
                    &format!("{b}indexer.q_norm.weight"),
                )?,
                k_norm: unfold_norm(
                    self.ctx,
                    self.g,
                    &format!("{b}indexer.k_norm.weight"),
                )?,
            },
        })
    }

    fn ffn(
        &self,
        b: &str,
        names: &LayerNames,
        cached_layer: Option<usize>,
    ) -> Result<Box<MoeWeights>> {
        let n = |s: &str| format!("{b}{s}.weight");
        let gate_up_proj =
            self.lin_repack(&[&n("ffn_gate_shexp"), &n("ffn_up_shexp")])?;
        let i = self.cfg.shared_expert_intermediate_size;
        let router_name =
            resolve_name_or_default(self.g, &names.router, &n("ffn_gate_inp"));
        let (expert_gate, expert_up, expert_down, slot_of, cache) =
            match (self.expert_cache, cached_layer) {
                (Some(cache), Some(layer)) => {
                    let (g, u, d, table) = cache.gguf_layer_weights(layer)?;
                    (
                        LinearWeights::Gguf(GgufLinear { parts: vec![g] }),
                        LinearWeights::Gguf(GgufLinear { parts: vec![u] }),
                        LinearWeights::Gguf(GgufLinear { parts: vec![d] }),
                        Some(table),
                        Some((cache.link(), layer)),
                    )
                }
                _ => {
                    let ge_name = resolve_name_or_default(
                        self.g,
                        &names.gate_exps,
                        &n("ffn_gate_exps"),
                    );
                    let ue_name = resolve_name_or_default(
                        self.g,
                        &names.up_exps,
                        &n("ffn_up_exps"),
                    );
                    let de_name = resolve_name_or_default(
                        self.g,
                        &names.down_exps,
                        &n("ffn_down_exps"),
                    );
                    (
                        mapped_linear(self.m, &[&ge_name])?,
                        mapped_linear(self.m, &[&ue_name])?,
                        mapped_linear(self.m, &[&de_name])?,
                        None,
                        None,
                    )
                }
            };
        let w = Box::new(MoeWeights {
            gate: small_weight(self.ctx, self.g, &router_name)?,
            expert_gate,
            expert_up,
            expert_down,
            slot_of,
            cache,
            shared: MlpWeights {
                gate_proj: gate_up_proj.view_rows(0, i)?,
                up_proj: gate_up_proj.view_rows(i, i)?,
                gate_up_proj,
                down_proj: self.lin_repack(&[&n("ffn_down_shexp")])?,
            },
            shared_gate: small_weight(self.ctx, self.g, &n("ffn_gate_inp_shexp"))?,
        });
        let (e, f, h) = (
            self.cfg.num_experts,
            self.cfg.moe_intermediate_size,
            self.cfg.hidden_size,
        );
        w.gate.expect_features(e, h, "router")?;
        if w.slot_of.is_some() {
            ensure!(
                w.expert_gate.in_features() == h
                    && w.expert_up.in_features() == h
                    && w.expert_gate.out_features().is_multiple_of(f)
                    && w.expert_up.out_features() == w.expert_gate.out_features()
                    && w.expert_down.out_features().is_multiple_of(h)
                    && w.expert_down.in_features() >= f
                    && w.expert_gate.out_features() / f
                        == w.expert_down.out_features() / h,
                "cached GGUF expert slab dimensions inconsistent"
            );
        } else {
            w.expert_gate.expect_features(e * f, h, "expert gate")?;
            w.expert_up.expect_features(e * f, h, "expert up")?;
            ensure!(
                w.expert_down.out_features() == e * h
                    && w.expert_down.in_features() >= f,
                "expert down is [{}, {}]",
                w.expert_down.out_features(),
                w.expert_down.in_features()
            );
        }
        w.shared_gate.expect_features(1, h, "shared expert gate")?;
        Ok(w)
    }

    fn ple(&self, b: &str, table: NgramTable) -> Result<PleW> {
        let n = |s: &str| format!("{b}{s}.weight");
        let conv_name = n("ple_conv1d");
        let conv_t = self.g.require(&conv_name)?.clone();
        let conv = self.g.read_rows_f32(&conv_t, 0..conv_t.rows())?;
        let ple = self.cfg.ple.as_ref().context("PLE layer without PLE config")?;
        Ok(PleW {
            table,
            key_proj: self.lin_repack(&[&n("ple_key")])?,
            value_proj: self.lin_repack(&[&n("ple_value")])?,
            norm_key: unfold_norm(self.ctx, self.g, &n("ple_norm_key"))?,
            norm_query: unfold_norm(self.ctx, self.g, &n("ple_norm_query"))?,
            norm_conv: unfold_norm(self.ctx, self.g, &n("ple_norm_conv"))?,
            conv_w: conv_tap_major(
                self.ctx,
                &conv,
                self.cfg.hc_width(),
                ple.conv_kernel_size,
                "ple_conv1d",
                conv_t.ty == GgmlType::F32,
            )?,
        })
    }

    fn mtp(&self, il: usize) -> Result<MtpW> {
        let b = format!("blk.{il}.");
        let h = self.cfg.hidden_size;
        let eh = self.m.q(&format!("{b}nextn.eh_proj.weight"))?;
        ensure!(
            eh.cols == 2 * h && eh.rows == h,
            "eh_proj is [{}, {}]",
            eh.rows,
            eh.cols
        );
        let half = eh.ty.row_bytes(h)?;
        let column_view = |at: usize| -> Result<LinearWeights> {
            Ok(LinearWeights::Gguf(GgufLinear {
                parts: vec![QWeight {
                    t: eh.t.view(at, &[eh.t.numel() - at])?,
                    ty: eh.ty,
                    cols: h,
                    rows: h,
                    row_bytes: eh.row_bytes,
                    layout: eh.layout,
                    mlx: None,
                }],
            }))
        };
        let d = |suffix: &str| format!("{b}{suffix}");
        let names = LayerNames {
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
        let layer = LayerW {
            ple: None,
            attn_hc: self.hc(&b, "hc_attn", true)?,
            mixer: MixerW::Attn(Box::new(self.attn(&b, &names)?)),
            mlp_hc: self.hc(&b, "hc_ffn", true)?,
            ffn: self.ffn(&b, &names, None)?,
        };
        Ok(MtpW {
            norm_embedding: unfold_norm(
                self.ctx,
                self.g,
                &format!("{b}nextn.enorm.weight"),
            )?,
            norm_hidden: unfold_norm(
                self.ctx,
                self.g,
                &format!("{b}nextn.hnorm.weight"),
            )?,
            fc_embedding: column_view(0)?,
            fc_hidden: column_view(half)?,
            layer,
            mixer: self.hc(&b, "nextn.hc_head", false)?,
            lm_head: None,
        })
    }
}

// --- safetensors directory loading (Lily affine-v1 & oMLX affine) ----------

const DIR_PREFIX: &str = "model.language_model.";
const DIR_OMLX_PREFIX: &str = "language_model.model.";
const DIR_OMLX_LM_HEAD: &str = "language_model.lm_head";
const DIR_MTP_PREFIX: &str = "mtp.";
const DIR_MTP_LM_HEAD: &str = "mtp.lm_head";
const DIR_SKIP_PREFIXES_LILY: &[&str] = &[VISION_PREFIX, DIR_MTP_PREFIX];
const DIR_SKIP_PREFIXES_LILY_WITH_VISION: &[&str] = &[DIR_MTP_PREFIX];
const DIR_SKIP_PREFIXES_OMLX: &[&str] = &[OMLX_VISION_PREFIX, DIR_MTP_PREFIX];

/// Expected affine bit width for Lily `qwen4_exp-affine-v1` projections
/// (mirrors `src/qwen4exp/weights.rs` with zero dependency on that module).
fn dir_expected_bits(storage: StoragePolicy, bases: &[&str]) -> usize {
    let fixed_q8 = bases.len() == 1 && {
        let b = bases[0];
        b.ends_with(".mlp.gate")
            || b.ends_with(".mlp.shared_expert_gate")
            || b.ends_with(".input_mix_weight_down")
            || b.ends_with(".input_mix_weight_up")
            || b.ends_with(".block_inject_weight")
            || b.ends_with(".ple.key_proj")
            || b.ends_with(".ple.value_proj")
            || b.ends_with(".indexer.index_qk_proj")
            || b == "mtp.fc_embedding"
            || b == "mtp.fc_hidden"
    };
    if fixed_q8 {
        return 8;
    }
    let first = bases.first().and_then(|b| dir_q8_group(b));
    match first {
        Some(g) if bases.iter().all(|b| dir_q8_group(b) == Some(g)) => {
            if bases.iter().all(|b| b.starts_with(DIR_MTP_PREFIX)) {
                storage.draft_bits(g)
            } else {
                storage.bits(g)
            }
        }
        _ => 4,
    }
}

fn dir_q8_group(base: &str) -> Option<Q8Group> {
    const SUFFIXES: &[(&str, Q8Group)] = &[
        (".self_attn.q_proj", Q8Group::Attn),
        (".self_attn.k_proj", Q8Group::Attn),
        (".self_attn.v_proj", Q8Group::Attn),
        (".self_attn.o_proj", Q8Group::Attn),
        (".linear_attn.in_proj_qkv", Q8Group::Gdn),
        (".linear_attn.in_proj_z", Q8Group::Gdn),
        (".linear_attn.in_proj_a", Q8Group::Gdn),
        (".linear_attn.in_proj_b", Q8Group::Gdn),
        (".linear_attn.out_proj", Q8Group::Gdn),
        (".mlp.shared_expert.gate_proj", Q8Group::Shared),
        (".mlp.shared_expert.up_proj", Q8Group::Shared),
        (".mlp.shared_expert.down_proj", Q8Group::Shared),
    ];
    if base == "lm_head" || base == DIR_MTP_LM_HEAD {
        return Some(Q8Group::Head);
    }
    if base.strip_prefix(DIR_PREFIX) == Some("embed_tokens") {
        return Some(Q8Group::Embed);
    }
    SUFFIXES.iter().find(|(s, _)| base.ends_with(s)).map(|&(_, g)| g)
}

fn dir_load_hc(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
    with_inject: bool,
) -> Result<HcW> {
    let wide = config.hc_width();
    let norm = loader.tensor(&format!("{p}hc_norm.weight"))?;
    expect_shape(&norm, &[wide], "hc_norm")?;
    let down = loader.linear(&[&format!("{p}input_mix_weight_down")], wide)?;
    down.expect_features(config.hc_lowrank, wide, "input_mix_weight_down")?;
    let up = loader.linear(&[&format!("{p}input_mix_weight_up")], config.hc_lowrank)?;
    up.expect_features(wide, config.hc_lowrank, "input_mix_weight_up")?;
    let inject = if with_inject {
        let w = loader.linear(&[&format!("{p}block_inject_weight")], wide)?;
        w.expect_features(config.hc_count, wide, "block_inject_weight")?;
        Some(w)
    } else {
        None
    };
    for (label, w) in [
        ("input_mix_weight_down", Some(&down)),
        ("input_mix_weight_up", Some(&up)),
        ("block_inject_weight", inject.as_ref()),
    ] {
        if let Some(Ok(a)) = w.map(LinearWeights::affine) {
            ensure!(
                a.mode() == QuantMode::Affine,
                "{label}: hyper-connection weights require affine quantization, got {:?}",
                a.mode()
            );
        }
    }
    Ok(HcW { norm, down, up, inject })
}

fn dir_load_mlp(
    loader: &Loader<'_>,
    prefix: &str,
    h: usize,
    i: usize,
) -> Result<MlpWeights> {
    let gate_up_proj = loader
        .linear(&[&format!("{prefix}gate_proj"), &format!("{prefix}up_proj")], h)?;
    gate_up_proj.expect_features(2 * i, h, "shared gate_up_proj")?;
    let gate_proj = gate_up_proj.view_rows(0, i)?;
    let up_proj = gate_up_proj.view_rows(i, i)?;
    let down_proj = loader.linear(&[&format!("{prefix}down_proj")], i)?;
    down_proj.expect_features(h, i, "shared down_proj")?;
    Ok(MlpWeights { gate_up_proj, gate_proj, up_proj, down_proj })
}

fn dir_load_ffn(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
    cache: Option<(&ExpertCache, usize)>,
) -> Result<Box<MoeWeights>> {
    let h = config.hidden_size;
    let (e, i) = (config.num_experts, config.moe_intermediate_size);
    let gate_base = format!("{p}mlp.gate");
    let gate = if config.checkpoint_layout == CheckpointLayout::Omlx
        && loader.checkpoint().meta(&format!("{gate_base}.scales")).is_none()
    {
        loader.linear_bf16(&gate_base, e, h)?
    } else {
        let gate = loader.linear(&[&gate_base], h)?;
        gate.expect_features(e, h, "router gate")?;
        gate
    };
    let experts_dir = if config.checkpoint_layout == CheckpointLayout::Omlx {
        "switch_mlp"
    } else {
        "experts"
    };
    let (expert_gate, expert_up, expert_down, slot_of, cache_link) = match cache {
        Some((cache, layer)) => {
            for name in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases"] {
                    loader.mark_consumed(&format!(
                        "{p}mlp.{experts_dir}.{name}.{suffix}"
                    ));
                }
            }
            let (g, u, d, t) = cache.layer_weights(layer)?;
            (
                LinearWeights::Affine(g),
                LinearWeights::Affine(u),
                LinearWeights::Affine(d),
                Some(t),
                Some((cache.link(), layer)),
            )
        }
        None => {
            let expert_gate =
                loader.linear(&[&format!("{p}mlp.{experts_dir}.gate_proj")], h)?;
            expert_gate.expect_features(e * i, h, "expert gate_proj")?;
            let expert_up =
                loader.linear(&[&format!("{p}mlp.{experts_dir}.up_proj")], h)?;
            expert_up.expect_features(e * i, h, "expert up_proj")?;
            let expert_down =
                loader.linear(&[&format!("{p}mlp.{experts_dir}.down_proj")], i)?;
            expert_down.expect_features(e * h, i, "expert down_proj")?;
            for (label, w) in [
                ("expert gate_proj", &expert_gate),
                ("expert up_proj", &expert_up),
                ("expert down_proj", &expert_down),
            ] {
                if let Ok(a) = w.affine() {
                    ensure!(
                        a.mode() == QuantMode::Affine,
                        "{label}: MoE experts require affine quantization, got {:?}",
                        a.mode()
                    );
                    #[cfg(not(target_os = "linux"))]
                    ensure!(
                        a.bits == 4,
                        "{label}: {}-bit affine experts are supported on Linux Vulkan only",
                        a.bits
                    );
                }
            }
            (expert_gate, expert_up, expert_down, None, None)
        }
    };
    let shared = dir_load_mlp(
        loader,
        &format!("{p}mlp.shared_expert."),
        h,
        config.shared_expert_intermediate_size,
    )?;
    let shared_gate = loader.linear(&[&format!("{p}mlp.shared_expert_gate")], h)?;
    shared_gate.expect_features(1, h, "shared_expert_gate")?;
    Ok(Box::new(MoeWeights {
        gate,
        expert_gate,
        expert_up,
        expert_down,
        slot_of,
        cache: cache_link,
        shared,
        shared_gate,
    }))
}

fn dir_load_gdn(loader: &Loader<'_>, p: &str, config: &Qwen4ExpConfig) -> Result<GdnW> {
    let h = config.hidden_size;
    let la = format!("{p}linear_attn.");
    let heads = config.linear_num_value_heads;
    let dim_v = heads * config.linear_value_head_dim;
    let conv_c = config.gdn_conv_channels();
    let in_proj = loader.linear(
        &[
            &format!("{la}in_proj_qkv"),
            &format!("{la}in_proj_z"),
            &format!("{la}in_proj_a"),
            &format!("{la}in_proj_b"),
        ],
        h,
    )?;
    in_proj.expect_features(conv_c + dim_v + 2 * heads, h, "in_proj")?;
    let in_proj_qkv = in_proj.view_rows(0, conv_c)?;
    let in_proj_z = in_proj.view_rows(conv_c, dim_v)?;
    let in_proj_a = in_proj.view_rows(conv_c + dim_v, heads)?;
    let in_proj_b = in_proj.view_rows(conv_c + dim_v + heads, heads)?;
    let conv_w = loader.conv_weight(&format!("{la}conv1d.weight"))?;
    let a_log = loader.tensor_f32(&format!("{la}A_log"))?;
    let dt_bias = loader.tensor(&format!("{la}dt_bias"))?;
    let norm_w = loader.tensor_f32(&format!("{la}norm.weight"))?;
    let out_proj = loader.linear(&[&format!("{la}out_proj")], dim_v)?;
    expect_shape(&conv_w, &[config.linear_conv_kernel_dim, conv_c], "conv_w")?;
    expect_shape(&a_log, &[heads], "A_log")?;
    expect_shape(&dt_bias, &[heads], "dt_bias")?;
    expect_shape(&norm_w, &[config.linear_value_head_dim], "gdn norm")?;
    out_proj.expect_features(h, dim_v, "out_proj")?;
    Ok(GdnW {
        in_proj,
        in_proj_qkv,
        in_proj_z,
        in_proj_a,
        in_proj_b,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out_proj,
    })
}

fn dir_load_attn(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
) -> Result<AttnW> {
    let h = config.hidden_size;
    let sa = format!("{p}self_attn.");
    let (hd, nq, nkv) =
        (config.head_dim, config.num_attention_heads, config.num_key_value_heads);
    let q_rows = 2 * nq * hd;
    let qkv_proj = loader.linear(
        &[&format!("{sa}q_proj"), &format!("{sa}k_proj"), &format!("{sa}v_proj")],
        h,
    )?;
    qkv_proj.expect_features(q_rows + 2 * nkv * hd, h, "qkv_proj")?;
    let q_proj = qkv_proj.view_rows(0, q_rows)?;
    let k_proj = qkv_proj.view_rows(q_rows, nkv * hd)?;
    let v_proj = qkv_proj.view_rows(q_rows + nkv * hd, nkv * hd)?;
    let q_norm = loader.tensor(&format!("{sa}q_norm.weight"))?;
    let k_norm = loader.tensor(&format!("{sa}k_norm.weight"))?;
    let o_proj = loader.linear(&[&format!("{sa}o_proj")], nq * hd)?;
    expect_shape(&q_norm, &[hd], "q_norm")?;
    expect_shape(&k_norm, &[hd], "k_norm")?;
    o_proj.expect_features(h, nq * hd, "o_proj")?;

    let ix = format!("{sa}indexer.");
    let idx = &config.indexer;
    let qk_proj = loader.linear(&[&format!("{ix}index_qk_proj")], h)?;
    qk_proj.expect_features((idx.n_heads + 1) * idx.head_dim, h, "index_qk_proj")?;
    let iq_norm = loader.tensor(&format!("{ix}q_layernorm.weight"))?;
    let ik_norm = loader.tensor(&format!("{ix}k_layernorm.weight"))?;
    expect_shape(&iq_norm, &[idx.head_dim], "indexer q_layernorm")?;
    expect_shape(&ik_norm, &[idx.head_dim], "indexer k_layernorm")?;
    Ok(AttnW {
        qkv_proj,
        q_proj,
        k_proj,
        v_proj,
        q_norm,
        k_norm,
        o_proj,
        indexer: IndexerW { qk_proj, q_norm: iq_norm, k_norm: ik_norm },
    })
}

fn dir_load_ple(
    loader: &Loader<'_>,
    p: &str,
    layout: CheckpointLayout,
    h: usize,
    wide: usize,
    ple: &mut PleConfig,
    storage: NgramStorage,
) -> Result<PleW> {
    let pp = format!("{p}ple.");
    let shard_names =
        ngram::detect_shard_bases(loader.checkpoint(), &pp, ple.table_shards);
    if layout == CheckpointLayout::Omlx {
        let multipliers = loader.read_i64_as_u64(
            &format!("{pp}ple_embedding.layer_multipliers"),
            ple.ngram_size,
        )?;
        let offsets = loader.read_i64_as_u64(
            &format!("{pp}ple_embedding.ngram_heads_offsets"),
            ple.ngram_heads(),
        )?;
        let vocab_sizes = loader.read_i64_as_u64(
            &format!("{pp}ple_embedding.ngram_heads_vocab_sizes"),
            ple.ngram_heads(),
        )?;
        loader.check_weight_scale_one(&format!(
            "{pp}ple_embedding.ngram_embedding.weight_scale"
        ))?;
        let head_dim = ple.head_dim();
        let mut total_rows = 0usize;
        let mut table_bits = None;
        let mut table_gs = None;
        for base in &shard_names {
            let wm = loader
                .checkpoint()
                .meta(&format!("{base}.weight"))
                .with_context(|| format!("{base}.weight missing"))?;
            let sm = loader
                .checkpoint()
                .meta(&format!("{base}.scales"))
                .with_context(|| format!("{base}.scales missing"))?;
            ensure!(
                wm.shape.len() == 2
                    && sm.shape.len() == 2
                    && wm.shape[0] == sm.shape[0],
                "{base}: unexpected n-gram shard shapes {:?} / {:?}",
                wm.shape,
                sm.shape
            );
            total_rows += wm.shape[0];
            let cols = wm.shape[1];
            let scols = sm.shape[1];
            let b = infer_affine_bits(cols, head_dim).with_context(|| {
                format!(
                    "{base}: cannot infer n-gram bit width from cols={cols}, head_dim={head_dim}"
                )
            })?;
            ensure!(
                scols > 0 && head_dim.is_multiple_of(scols),
                "{base}: cannot infer n-gram group size from scales cols={scols}, head_dim={head_dim}"
            );
            let gs = head_dim / scols;
            ensure!(
                gs.is_power_of_two() && gs >= 8,
                "{base}: n-gram group size {gs} must be a power of 2 >= 8"
            );
            ensure!(
                table_bits.is_none_or(|x| x == b) && table_gs.is_none_or(|x| x == gs),
                "{base}: n-gram shard quant ({b}b, gs={gs}) differs from earlier shard"
            );
            table_bits = Some(b);
            table_gs = Some(gs);
        }
        for (head_idx, (&off, &sz)) in
            offsets.iter().zip(vocab_sizes.iter()).enumerate()
        {
            ensure!(
                off.checked_add(sz).is_some_and(|end| end <= total_rows as u64),
                "PLE head {head_idx} range [{off}..+{sz}] exceeds n-gram table rows {total_rows}"
            );
        }
        ple.layer_multipliers = multipliers;
        ple.head_offsets = offsets;
        ple.head_vocab_sizes = vocab_sizes;
        ple.padded_vocab_size = total_rows;
        ple.quantization = crate::config::QuantizationConfig {
            group_size: table_gs.context("n-gram table has no shards")?,
            bits: table_bits.context("n-gram table has no shards")?,
        };
    }
    let table = match storage {
        NgramStorage::Resident => {
            let shard_refs: Vec<&str> =
                shard_names.iter().map(String::as_str).collect();
            let table = loader.linear_grouped_native(
                &shard_refs,
                ple.head_dim(),
                ple.quantization.group_size,
            )?;
            table.expect_features(
                ple.padded_vocab_size,
                ple.head_dim(),
                "ngram table",
            )?;
            let LinearWeights::Affine(table) = table else {
                bail!("the resident n-gram table is affine");
            };
            ensure!(
                table.bits == ple.quantization.bits,
                "ngram table bit width mismatch"
            );
            NgramTable::Resident(Box::new(table))
        }
        NgramStorage::Paged => {
            ensure!(
                matches!(ple.quantization.bits, 2 | 3 | 4 | 5 | 6 | 8),
                "paged n-gram table supports 2/3/4/5/6/8-bit tables only, got {}",
                ple.quantization.bits
            );
            for base in &shard_names {
                loader.mark_consumed(&format!("{base}.weight"));
                loader.mark_consumed(&format!("{base}.scales"));
                loader.mark_consumed(&format!("{base}.biases"));
            }
            let table = PagedTable::open(
                loader.checkpoint(),
                &shard_names,
                ple.quantization.group_size,
            )?;
            ensure!(
                table.affine_bits() == Some(ple.quantization.bits),
                "paged n-gram table bit width {:?} != expected {}",
                table.affine_bits(),
                ple.quantization.bits
            );
            ensure!(
                table.rows() == ple.padded_vocab_size
                    && table.width() == ple.head_dim(),
                "ngram table is [{}, {}], expected [{}, {}]",
                table.rows(),
                table.width(),
                ple.padded_vocab_size,
                ple.head_dim()
            );
            NgramTable::Paged(Arc::new(table))
        }
    };
    let key_proj = loader.linear(&[&format!("{pp}key_proj")], ple.embed_dim)?;
    key_proj.expect_features(wide, ple.embed_dim, "ple key_proj")?;
    let value_proj = loader.linear(&[&format!("{pp}value_proj")], ple.embed_dim)?;
    value_proj.expect_features(h, ple.embed_dim, "ple value_proj")?;
    let norm_key = loader.tensor(&format!("{pp}norm_key.weight"))?;
    let norm_query = loader.tensor(&format!("{pp}norm_query.weight"))?;
    let norm_conv = loader.tensor(&format!("{pp}norm_conv.weight"))?;
    for (name, t) in [
        ("norm_key", &norm_key),
        ("norm_query", &norm_query),
        ("norm_conv", &norm_conv),
    ] {
        expect_shape(t, &[wide], name)?;
    }
    let conv_w = loader.conv_weight(&format!("{pp}conv1d.weight"))?;
    expect_shape(&conv_w, &[ple.conv_kernel_size, wide], "ple conv_w")?;
    Ok(PleW { table, key_proj, value_proj, norm_key, norm_query, norm_conv, conv_w })
}

fn dir_load_mtp(loader: &Loader<'_>, config: &Qwen4ExpConfig) -> Result<MtpW> {
    let h = config.hidden_size;
    let wide = config.hc_width();
    let norm_embedding =
        loader.tensor(&format!("{DIR_MTP_PREFIX}pre_fc_norm_embedding.weight"))?;
    expect_shape(&norm_embedding, &[h], "mtp pre_fc_norm_embedding")?;
    let norm_hidden =
        loader.tensor(&format!("{DIR_MTP_PREFIX}pre_fc_norm_hidden.weight"))?;
    expect_shape(&norm_hidden, &[wide], "mtp pre_fc_norm_hidden")?;
    let fc_embedding = loader.linear(&[&format!("{DIR_MTP_PREFIX}fc_embedding")], h)?;
    fc_embedding.expect_features(h, h, "mtp fc_embedding")?;
    let fc_hidden = loader.linear(&[&format!("{DIR_MTP_PREFIX}fc_hidden")], h)?;
    fc_hidden.expect_features(h, h, "mtp fc_hidden")?;
    let p = format!("{DIR_MTP_PREFIX}layers.0.");
    let attn_hc =
        dir_load_hc(loader, &format!("{p}attn_hyper_connection."), config, true)?;
    let mixer_w = MixerW::Attn(Box::new(dir_load_attn(loader, &p, config)?));
    let mlp_hc =
        dir_load_hc(loader, &format!("{p}mlp_hyper_connection."), config, true)?;
    let ffn = dir_load_ffn(loader, &p, config, None)?;
    let mixer = dir_load_hc(
        loader,
        &format!("{DIR_MTP_PREFIX}hyper_connection_mixer."),
        config,
        false,
    )?;
    let lm_head = if config.storage.draft_head_copy() {
        let w = loader.linear(&[DIR_MTP_LM_HEAD], h)?;
        w.expect_features(config.vocab_size, h, "mtp lm_head")?;
        Some(w)
    } else {
        None
    };
    Ok(MtpW {
        norm_embedding,
        norm_hidden,
        fc_embedding,
        fc_hidden,
        layer: LayerW { ple: None, attn_hc, mixer: mixer_w, mlp_hc, ffn },
        mixer,
        lm_head,
    })
}

// --- session state & snapshots ---------------------------------------------

pub(crate) enum LayerState {
    Gdn { state: Tensor, conv_windows: [Tensor; 2] },
    Attn { k_cache: KvCache, v_cache: KvCache, idx_keys: Tensor, blk_keys: Tensor },
}

struct PleState {
    hist: [u32; 2],
    conv_windows: [Tensor; 2],
    eos: u32,
}

impl PleState {
    fn reset(&mut self) {
        self.hist = [self.eos, self.eos];
        for w in &self.conv_windows {
            w.zero_fill();
        }
    }
}

fn alloc_attn_caches(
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

fn clone_tensors(ctx: &MetalContext, sources: &[&Tensor]) -> Result<Vec<Tensor>> {
    let copies = sources
        .iter()
        .map(|t| Tensor::zeros(ctx, t.shape(), t.dtype()))
        .collect::<Result<Vec<_>>>()?;
    blit_tensors(ctx, sources.iter().copied().zip(&copies))?;
    Ok(copies)
}

struct MtpState {
    layer: LayerState,
    hidden: Tensor,
}

struct SpecPending {
    pos_before: usize,
    hist_before: Option<[u32; 2]>,
    tokens: Vec<u32>,
    sampled: Vec<u32>,
    uses_penalties: bool,
    chain: usize,
    verified_dflash2: bool,
    drafted_dflash2: bool,
    verify_gpu_end: Option<f64>,
}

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

/// Cached GDN recurrent states inside a [`Qwen4ExpGraphSnapshot`].
#[derive(Clone)]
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

/// Recurrent snapshot of a [`Qwen4ExpGraphState`]: GDN states, GDN conv
/// windows, optional PLE hash history + conv window, optional MTP hidden, and
/// optional DFlash2 sliding KV rings.
#[derive(Clone)]
pub(crate) struct Qwen4ExpGraphSnapshot {
    pos: usize,
    gdn_states: CachedGdnStates,
    gdn_windows: Vec<Tensor>,
    ple: Option<([u32; 2], Tensor)>,
    mtp_hidden: Option<Tensor>,
    dflash2: Option<DFlash2Snapshot>,
    hybrid_mtp_valid: bool,
    draft_vocab: DraftVocab,
}

impl Qwen4ExpGraphSnapshot {
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn bytes(&self) -> usize {
        self.gdn_states.byte_len()
            + self.gdn_windows.iter().map(Tensor::byte_len).sum::<usize>()
            + self.ple.as_ref().map_or(0, |(_, w)| w.byte_len())
            + self.mtp_hidden.as_ref().map_or(0, Tensor::byte_len)
            + self.dflash2.as_ref().map_or(0, DFlash2Snapshot::bytes)
    }

    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(
            self.dflash2.is_none(),
            "sessions with DFlash2 do not persist to the disk tier"
        );
        match &self.gdn_states {
            CachedGdnStates::Exact(states) => Ok(recurrent_layout(
                self.pos,
                states.iter().zip(&self.gdn_windows),
                self.ple.as_ref().map(|(h, w)| (*h, w)),
                self.mtp_hidden.as_ref(),
            )),
            CachedGdnStates::Int8 { codes, .. } => Ok(recurrent_layout_int8(
                self.pos,
                Segment::tensor(codes),
                self.gdn_windows.iter(),
                self.ple.as_ref().map(|(h, w)| (*h, w)),
                self.mtp_hidden.as_ref(),
            )),
        }
    }
}

/// Per-session KV caches, indexer keys, GDN recurrent states, PLE state, MTP
/// draft state, and DFlash2 sliding KV rings for [`Qwen4ExpGraphExec`].
pub(crate) struct Qwen4ExpGraphState {
    id: u64,
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    rope_delta: i64,
    layers: Vec<LayerState>,
    conv_slot: usize,
    ple: Option<PleState>,
    mtp: Option<MtpState>,
    dflash2: Option<DFlash2State>,
    hybrid: Option<HybridDrafter>,
    last_draft_dflash2: bool,
    last_verified_dflash2: bool,
    spec: Option<SpecPending>,
    #[cfg(target_os = "linux")]
    ahead: SpecAhead,
    draft_vocab: DraftVocab,
    kv_format: KvFormat,
    cached_states: CachedStates,
    kv_heads: usize,
    head_dim: usize,
    ratio: usize,
}

impl Qwen4ExpGraphState {
    fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        self.hybrid.as_ref().is_none_or(|h| h.active() == DrafterKind::DFlash2)
    }

    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    pub(crate) fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        self.rope_delta = delta;
        Ok(())
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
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
        #[cfg(target_os = "linux")]
        {
            self.ahead.drawn = None;
            self.ahead.verify.clear();
        }
        self.draft_vocab = Default::default();
        self.pos = 0;
        self.rope_delta = 0;
        self.conv_slot = 0;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        Ok(())
    }

    pub(crate) fn can_snapshot_at(&self) -> bool {
        false
    }

    pub(crate) fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        _pos: usize,
        _fed_from: usize,
    ) -> Result<Option<Qwen4ExpGraphSnapshot>> {
        Ok(None)
    }

    fn cache_bytes(&self, capacity: usize) -> usize {
        let attn_layers =
            self.layers.iter().filter(|l| matches!(l, LayerState::Attn { .. })).count()
                + usize::from(self.mtp.is_some());
        let per_token =
            2 * self.kv_heads * self.kv_format.row_bytes(self.head_dim) + INDEXER_D * 2;
        let blocks = block_key_rows(capacity, self.ratio) * INDEXER_D * 2;
        attn_layers * (capacity * per_token + blocks)
    }

    pub(crate) fn bytes(&self) -> usize {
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
        let dflash2 = self.dflash2.as_ref().map_or(0, DFlash2State::bytes);
        recurrent + ple + mtp + dflash2 + self.cache_bytes(self.capacity)
    }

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
            alloc_attn_caches(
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

    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_capacity,
            "a session of {tokens} tokens exceeds max_capacity {}",
            self.max_capacity
        );
        let capacity = round_capacity(tokens)?.min(self.max_capacity);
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

    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Qwen4ExpGraphSnapshot> {
        ensure!(self.spec.is_none(), "snapshot while a speculative step is pending");
        let slot = self.conv_slot;
        let gdn_state_refs: Vec<&Tensor> = self
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Gdn { state, .. } => Some(state),
                LayerState::Attn { .. } => None,
            })
            .collect();
        let mut aux_sources = Vec::new();
        for l in &self.layers {
            if let LayerState::Gdn { conv_windows, .. } = l {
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
        Ok(Qwen4ExpGraphSnapshot {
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

    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &Qwen4ExpGraphSnapshot,
    ) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot position {} exceeds capacity {}",
            snapshot.pos,
            self.capacity
        );
        let live_gdn: Vec<(&Tensor, &Tensor)> = self
            .layers
            .iter()
            .filter_map(|l| match l {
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
            _ => bail!("snapshot PLE state mismatch"),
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
            _ => bail!("snapshot draft-head state mismatch"),
        }
        ctx.blit_copy(&copies)?;
        match (&mut self.dflash2, &snapshot.dflash2) {
            (Some(dst), Some(snap)) => dst.restore(ctx, snap)?,
            (None, None) => {}
            _ => bail!("snapshot DFlash2 state mismatch"),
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
        #[cfg(target_os = "linux")]
        {
            self.ahead.drawn = None;
            self.ahead.verify.clear();
        }
        self.draft_vocab = snapshot.draft_vocab;
        Ok(())
    }

    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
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

    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        ensure!(written <= MAX_SEQ, "invalid Qwen4 prefix length {written}");
        for lstate in self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)) {
            let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate
            else {
                continue;
            };
            let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
            let (heads, capacity, _) = k_cache.kv().shape();
            ensure!(tokens <= capacity, "prefix {tokens} exceeds capacity {capacity}");
            ensure!(
                idx_keys.shape()[0] == capacity,
                "attention caches of mismatched capacity"
            );
            let (blocks, written_blocks) =
                (tokens.div_ceil(self.ratio), written.div_ceil(self.ratio));
            ensure!(
                blocks <= blk_keys.shape()[0],
                "prefix needs {blocks} block keys, state holds {}",
                blk_keys.shape()[0]
            );
            let skip = written - tokens;
            let k_w = k_cache.values.shape()[2];
            let v_w = v_cache.values.shape()[2];
            for h in 0..heads {
                visitor.rows(&k_cache.values, h * capacity, tokens, skip, k_w)?;
            }
            for h in 0..heads {
                visitor.rows(&v_cache.values, h * capacity, tokens, skip, v_w)?;
            }
            if format != KvFormat::Bf16 {
                let ks = k_cache.scales.as_ref().context("missing K scales")?;
                let vs = v_cache.scales.as_ref().context("missing V scales")?;
                for h in 0..heads {
                    visitor.rows(ks, h * capacity, tokens, skip, ks.shape()[2])?;
                }
                for h in 0..heads {
                    visitor.rows(vs, h * capacity, tokens, skip, vs.shape()[2])?;
                }
            }
            visitor.rows(idx_keys, 0, tokens, skip, idx_keys.shape()[1])?;
            visitor.rows(
                blk_keys,
                0,
                blocks,
                written_blocks - blocks,
                blk_keys.shape()[1],
            )?;
        }
        Ok(())
    }

    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        ensure!(
            self.dflash2.is_some() == from.dflash2.is_some(),
            "DFlash2 state mismatch between sessions"
        );
        self.ensure_capacity(ctx, tokens)?;
        let mut copies = Vec::new();
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            if let (
                LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                LayerState::Attn {
                    k_cache: k0,
                    v_cache: v0,
                    idx_keys: i0,
                    blk_keys: b0,
                },
            ) = (dst, src)
            {
                kv_copies(k0, k_cache, tokens, &mut copies)?;
                kv_copies(v0, v_cache, tokens, &mut copies)?;
                row_copy(i0, idx_keys, tokens, &mut copies)?;
                row_copy(b0, blk_keys, tokens.div_ceil(self.ratio), &mut copies)?;
            }
        }
        match (&self.mtp, &from.mtp) {
            (Some(dst), Some(src)) => {
                if let (
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                    LayerState::Attn {
                        k_cache: k0,
                        v_cache: v0,
                        idx_keys: i0,
                        blk_keys: b0,
                    },
                ) = (&dst.layer, &src.layer)
                {
                    kv_copies(k0, k_cache, tokens, &mut copies)?;
                    kv_copies(v0, v_cache, tokens, &mut copies)?;
                    row_copy(i0, idx_keys, tokens, &mut copies)?;
                    row_copy(b0, blk_keys, tokens.div_ceil(self.ratio), &mut copies)?;
                }
            }
            (None, None) => {}
            _ => bail!("draft-head state mismatch between sessions"),
        }
        ctx.blit_copy(&copies)
    }
}

// --- scratch structs -------------------------------------------------------

struct QsaScratch {
    scores: Tensor,
    sel: Tensor,
    n_sel: Tensor,
    partials: Tensor,
    stats: Tensor,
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

struct PleScratch {
    ids: Tensor,
    stage: Option<Rc<StagedRows>>,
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
                let seq: Vec<u32> = (0..(rows * heads) as u32).collect();
                let ids = Tensor::from_bytes(
                    ctx,
                    bytemuck::cast_slice(&seq),
                    &[rows, heads],
                    DType::U32,
                )?;
                let make = || -> Result<Rc<StagedRows>> {
                    Ok(Rc::new(StagedRows::new(ctx, paged, rows * heads)?))
                };
                let alt = if double_staging { Some(make()?) } else { None };
                (ids, Some(make()?), alt)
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

    fn rows_on(&self, m: usize, buffer: usize) -> Result<Self> {
        let stage = match buffer {
            0 => self.stage.clone(),
            1 => {
                ensure!(
                    self.stage_alt.is_some() || self.stage.is_none(),
                    "no second n-gram staging buffer"
                );
                self.stage_alt.clone()
            }
            _ => bail!("n-gram staging buffer {buffer} of 2"),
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

struct HcScratch {
    hn: Tensor,
    down: Tensor,
    act: Tensor,
    up: Tensor,
    mixed: Tensor,
    inj: Tensor,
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

struct GdnStageScratch {
    qk_norm: Tensor,
    decay: Tensor,
    beta: Tensor,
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

struct SpecScratch {
    verify_gates: Option<(Tensor, Tensor)>,
    mid: Vec<Tensor>,
    #[cfg(target_os = "linux")]
    state_before: Vec<Tensor>,
    #[cfg(target_os = "linux")]
    gdn_gates: Vec<Tensor>,
    conv_in: Vec<Tensor>,
    ple_conv_in: Option<Tensor>,
    logits: Tensor,
    draft_logits: Option<Tensor>,
    draft_probs: Tensor,
    prob_sums: Tensor,
    verify_tokens: Tensor,
    draft_tokens: Tensor,
    dists: DraftDists,
    mtp_ids: Tensor,
    ctrl: Tensor,
    draft_indirect: Tensor,
    #[cfg(target_os = "linux")]
    draft_gate_specs: Tensor,
    #[cfg(target_os = "linux")]
    draft_gate_ind: Tensor,
    #[cfg(target_os = "linux")]
    rollback_copy_ptrs: Tensor,
    #[cfg(target_os = "linux")]
    rollback_replay_ptrs: [Tensor; 2],
    #[cfg(target_os = "linux")]
    rollback_conv_ptrs: [Tensor; 2],
    #[cfg(target_os = "linux")]
    rollback_ptrs_tag: AtomicU64,
    chain_in: Tensor,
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
            .filter(|t| matches!(t, LayerType::LinearAttention))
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
            draft_logits: has_narrow_head(cfg)
                .then(|| {
                    Tensor::from_f32(
                        ctx,
                        &vec![f32::NEG_INFINITY; cfg.vocab_size],
                        &[cfg.vocab_size],
                    )
                })
                .transpose()?,
            draft_probs: Tensor::zeros(ctx, &[max_drafts], DType::F32)?,
            prob_sums: Tensor::zeros(ctx, &[ARGMAX_GROUPS], DType::F32)?,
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
            rollback_ptrs_tag: AtomicU64::new(0),
            chain_in: Tensor::zeros(ctx, &[1, cfg.hc_width()], DType::BF16)?,
        })
    }
}

#[cfg(target_os = "linux")]
struct PrefillPipelineScratch {
    m: usize,
    ids: Tensor,
    x: Option<Tensor>,
    hyper: Tensor,
    hc_mixed: Tensor,
    hc_inj: Tensor,
    branch_out: Tensor,
    mixer_gated: Tensor,
    mid_conv_window: Tensor,
    ple_ids: Option<Tensor>,
    mid_ple_conv_window: Option<Tensor>,
}

#[cfg(target_os = "linux")]
impl PrefillPipelineScratch {
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        embed_paged: bool,
        ple_table: Option<&NgramTable>,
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
        })
    }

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
                let ids_b = self
                    .ple_ids
                    .as_ref()
                    .context("resident PLE pipeline ids missing")?;
                ple_b.ids = prefix_rows(ids_b, m)?;
                ple_b
            });
        }
        Ok(ps_b)
    }
}

struct PrefillScratch {
    verify: bool,
    m: usize,
    ids: Tensor,
    x: Tensor,
    hyper: Tensor,
    hc: HcScratch,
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
    ple: Option<PleScratch>,
    mtp_hyper: Option<Tensor>,
    mtp_hidden_in: Option<Tensor>,
    kv_staging: Option<[Tensor; 2]>,
    #[cfg(target_os = "linux")]
    attn_rows_split: Tensor,
    embed: Option<Arc<PagedEmbed>>,
    loop_prefill: Option<LoopPrefillScratch>,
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
        double_staging: bool,
        embed: Option<Arc<PagedEmbed>>,
        loop_sidecar: Option<&LoopSidecarWeights>,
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
                let rows = m.min(skinny::DENSE_SMALLM_THRESHOLD);
                let width = (conv_c + dim_v + 2 * heads)
                    .max((nq * 2 + 2 * nkv) * hd)
                    .max(2 * inter);
                Tensor::zeros(ctx, &[rows, width], bf)?
            },
            moe: PrefillMoeScratch::new(ctx, &moe_dims(cfg), m)?,
            qsa: QsaScratch::new(ctx, cfg, max_seq, QSA_QUERY_BATCH.min(m))?,
            ple: table
                .map(|t| PleScratch::new(ctx, cfg, m, t, double_staging))
                .transpose()?,
            mtp_hyper: with_mtp
                .then(|| Tensor::zeros(ctx, &[m, cfg.hc_width()], bf))
                .transpose()?,
            mtp_hidden_in: with_mtp
                .then(|| Tensor::zeros(ctx, &[m, cfg.hc_width()], bf))
                .transpose()?,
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
            #[cfg(target_os = "linux")]
            attn_rows_split: Tensor::zeros(
                ctx,
                &[if matches!(kv_format, KvFormat::Q8 | KvFormat::Nvfp4) {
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
            embed,
            loop_prefill: loop_sidecar
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| LoopPrefillScratch::new(ctx, cfg, sc, kv_format, m))
                .transpose()?,
        })
    }

    fn for_verify(mut self, s: &Qwen4ExpGraphScratch) -> Result<Self> {
        self.verify = true;
        if let Some((router, gate)) =
            s.spec.as_ref().and_then(|sp| sp.verify_gates.as_ref())
        {
            self.moe.router_logits = prefix_rows(router, self.m)?;
            self.moe.shared_gate = prefix_rows(gate, self.m)?;
        }
        Ok(self)
    }

    fn rows(&self, m: usize) -> Result<Self> {
        ensure!(m <= self.m, "chunk of {m} tokens exceeds scratch capacity {}", self.m);
        Ok(Self {
            verify: false,
            m,
            ids: prefix_rows(&self.ids, m)?,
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
            stack: self.stack.view(0, self.stack.shape())?,
            moe: self.moe.chunk(m)?,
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
            #[cfg(target_os = "linux")]
            attn_rows_split: self
                .attn_rows_split
                .view(0, self.attn_rows_split.shape())?,
            embed: self.embed.clone(),
            loop_prefill: self
                .loop_prefill
                .as_ref()
                .map(|lp| lp.rows(m))
                .transpose()?,
        })
    }

    fn chunk(&self, tokens: &[u32]) -> Result<Self> {
        let view = self.rows(tokens.len())?;
        view.ids.write_bytes(bytemuck::cast_slice(tokens))?;
        if let Some(e) = &self.embed {
            e.fill(tokens, &view.x)?;
        }
        Ok(view)
    }
}

/// Reusable per-step decode and prefill intermediates for [`Qwen4ExpGraphExec`].
pub(crate) struct Qwen4ExpGraphScratch {
    pub(crate) sync: StepSync,
    embed_row: Option<Tensor>,
    x: Tensor,
    hyper: Tensor,
    hc: HcScratch,
    branch_out: Tensor,
    #[allow(dead_code)]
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
    idx_qk: Tensor,
    idx_q: Tensor,
    qsa: QsaScratch,
    ple: Option<PleScratch>,
    sdpa_partials: Tensor,
    sdpa_stats: Tensor,
    dequant: Tensor,
    moe: MoeScratch,
    prefill: Option<PrefillScratch>,
    #[cfg(target_os = "linux")]
    prefill_pipe: Option<PrefillPipelineScratch>,
    spec: Option<SpecScratch>,
    dflash2: Option<DFlash2Scratch>,
    loop_decode: Option<LoopDecodeScratch>,
    vision_positions: Option<Tensor>,
}

impl Qwen4ExpGraphScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let cfg = &exec.cfg;
        let capacity = capacity.max(1).min(MAX_SEQ);
        let splits =
            sdpa_split64_scratch_splits(capacity.min(cfg.indexer.dense_limit()));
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
        let ple_embed = cfg.ple.as_ref().map_or(0, |p| p.embed_dim);
        let dflash2_fc = exec.dflash2.as_ref().map_or(0, |df| {
            df.config.hidden_size
                * df.config.target_layer_ids.len()
                * df.config.hidden_size
        });
        let dequant_numel = if exec.lm_head.gguf().is_some() && use_g16_kernels(ctx) {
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
        let mut scratch = Self {
            sync: StepSync::new(ctx)?,
            embed_row: exec
                .embed_paged
                .as_ref()
                .map(|_| Tensor::zeros(ctx, &[h], bf))
                .transpose()?,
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
            qsa: QsaScratch::new(ctx, cfg, capacity, 1)?,
            ple: exec
                .ple_table()
                .map(|t| PleScratch::new(ctx, cfg, 1, t, false))
                .transpose()?,
            gdn_in,
            attn_qkv,
            mlp_gu,
            sdpa_partials: Tensor::zeros(ctx, &[nq, splits, hd], DType::F32)?,
            sdpa_stats: Tensor::zeros(ctx, &[nq, splits, 2], DType::F32)?,
            dequant: Tensor::zeros(ctx, &[dequant_numel], bf)?,
            moe: MoeScratch::new(ctx, &moe_dims(cfg))?,
            prefill: None,
            #[cfg(target_os = "linux")]
            prefill_pipe: None,
            spec: (exec.mtp.is_some() || exec.dflash2.is_some())
                .then(|| SpecScratch::new(ctx, cfg, exec.verify_max_drafts))
                .transpose()?,
            dflash2: exec
                .dflash2
                .as_ref()
                .map(|df| {
                    let narrow = (df.config.vocab_size == QWEN38_VOCAB)
                        .then_some((DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM));
                    DFlash2Scratch::new(
                        ctx,
                        &df.config,
                        exec.verify_max_drafts + 1,
                        narrow,
                    )
                })
                .transpose()?,
            loop_decode: exec
                .loop_sidecar
                .as_deref()
                .filter(|sc| sc.num_passes > 1)
                .map(|sc| LoopDecodeScratch::new(ctx, cfg, sc, exec.kv_format))
                .transpose()?,
            vision_positions: None,
        };
        if exec.prefill_upfront {
            scratch.ensure_prefill(ctx, exec, exec.prefill_chunk)?;
        }
        Ok(scratch)
    }

    fn ensure_prefill(
        &mut self,
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        needed: usize,
    ) -> Result<()> {
        let needed = needed.min(exec.prefill_chunk);
        let have = self.prefill.as_ref().map_or(0, |p| p.m);
        if have < needed {
            let target = needed.next_power_of_two().min(exec.prefill_chunk);
            self.prefill = None;
            self.prefill = Some(PrefillScratch::new(
                ctx,
                &exec.cfg,
                target,
                MAX_SEQ,
                exec.ple_table(),
                exec.mtp.is_some(),
                exec.kv_format,
                true,
                exec.embed_paged.clone(),
                exec.loop_sidecar.as_deref(),
            )?);
            #[cfg(target_os = "linux")]
            if exec.ane_prefill.as_ref().is_some_and(|a| {
                a.pipeline_enabled
                    && a.dmabuf_sync
                    && exec.prefill_chunk >= a.pipeline_min_mb
            }) {
                self.prefill_pipe = None;
                self.prefill_pipe = Some(PrefillPipelineScratch::new(
                    ctx,
                    &exec.cfg,
                    target,
                    exec.embed_paged.is_some(),
                    exec.ple_table(),
                )?);
            }
        }
        #[cfg(target_os = "linux")]
        if exec.ane_prefill.as_ref().is_some_and(|a| {
            a.pipeline_enabled
                && a.dmabuf_sync
                && exec.prefill_chunk >= a.pipeline_min_mb
        }) {
            let cap_m = self.prefill.as_ref().map_or(0, |p| p.m);
            let have_pipe = self.prefill_pipe.as_ref().map_or(0, |p| p.m);
            if have_pipe < cap_m {
                self.prefill_pipe = None;
                self.prefill_pipe = Some(PrefillPipelineScratch::new(
                    ctx,
                    &exec.cfg,
                    cap_m,
                    exec.embed_paged.is_some(),
                    exec.ple_table(),
                )?);
            }
        }
        Ok(())
    }

    fn ensure_vision_positions(
        &mut self,
        ctx: &MetalContext,
        needed: usize,
        max_rows: usize,
    ) -> Result<()> {
        let have = self.vision_positions.as_ref().map_or(0, |t| t.shape()[0]);
        if have < needed {
            let target = needed.max(256).next_power_of_two().min(max_rows.max(needed));
            self.vision_positions = None;
            self.vision_positions = Some(Tensor::zeros(ctx, &[target, 3], DType::U32)?);
        }
        Ok(())
    }
}

struct RowAttnScratch {
    qsa: QsaScratch,
    sdpa_partials: Tensor,
    sdpa_stats: Tensor,
}

/// Continuous-batching scratch implementing [`rows::BatchScratch`] for
/// [`Qwen4ExpGraphExec`]. Owns the shared [`UnifiedScratch`] substrate
/// (single- and batched-decode token/logit/draw buffers, sampler state, session
/// sampler slots, and lazy multimodal encoder workspace) alongside
/// Qwen4-specific prefill and per-row attention scratch. Pre-allocates the
/// small-batch `PrefillScratch` so [`Qwen4ExpGraphExec::encode_batch_layout`]
/// never allocates.
pub(crate) struct Qwen4ExpGraphBatchScratch {
    pub(crate) core: UnifiedScratch,
    pub(crate) scratch: Qwen4ExpGraphScratch,
    pub(crate) sync: StepSync,
    prefill: PrefillScratch,
    row_attn: Vec<RowAttnScratch>,
}

impl Qwen4ExpGraphBatchScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let cfg = &exec.cfg;
        let max_batch = exec.max_batch_rows();
        let slots = max_batch.max(1);
        let vocab = cfg.vocab_size;
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let splits = sdpa_split64_scratch_splits(cfg.indexer.dense_limit());
        let row_attn = (0..slots)
            .map(|_| {
                Ok(RowAttnScratch {
                    qsa: QsaScratch::new(ctx, cfg, MAX_SEQ, 1)?,
                    sdpa_partials: Tensor::zeros(ctx, &[nq, splits, hd], DType::F32)?,
                    sdpa_stats: Tensor::zeros(ctx, &[nq, splits, 2], DType::F32)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let prefill = PrefillScratch::new(
            ctx,
            cfg,
            slots,
            MAX_SEQ,
            exec.ple_table(),
            exec.mtp.is_some(),
            exec.kv_format,
            false,
            None,
            exec.loop_sidecar.as_deref(),
        )?;
        // Qwen4Exp ping-pongs between `next_token[0]` and `next_token[1]` during
        // pipelined GPU decode, so allocate two U32 slots instead of one.
        let next_token = Tensor::zeros(ctx, &[2], DType::U32)?;
        let batch_tokens = Tensor::zeros(ctx, &[slots], DType::U32)?;
        let batch_logits = Tensor::zeros(ctx, &[slots, vocab], DType::F32)?;
        let batch_draws = Tensor::zeros(ctx, &[slots], DType::U32)?;
        let logits = batch_logits.view(0, &[vocab])?;
        let sampler = SamplerScratch::new(ctx, vocab)?;
        let mut core = UnifiedScratch::from_parts(
            vocab,
            max_batch,
            next_token,
            logits,
            batch_tokens,
            batch_logits,
            batch_draws,
            sampler,
        );
        core.resize_session_slots(ctx, slots)?;
        Ok(Self {
            core,
            scratch: exec.new_scratch(ctx, capacity)?,
            sync: StepSync::new(ctx)?,
            prefill,
            row_attn,
        })
    }

    pub(crate) fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(&self.core)
    }

    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }
}

impl rows::BatchScratch for Qwen4ExpGraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(&self.core)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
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
    g16_row_invariant: bool,
    mtp_wide_row_invariant: bool,
    wide_row_invariant: bool,
    hc_unfused: bool,
    hc_prefill_unfused: bool,
    hc_fuse_inj: bool,
    fused_qk_rows: bool,
    qsa_stage_bf16: bool,
    draft_gate_force: bool,
    profile: bool,
}

impl Qwen4ExpGraphExec {
    /// Opens and zero-copy maps a Qwen4 GGUF (`qwen4exp` / `qwen4_exp` /
    /// `qwen4_moe`) using the validated [`ModelGraphSpec`].
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        let kv_format = kv_format_from_env()?.unwrap_or_default();
        let options = LoadOptions { kv_format, ..LoadOptions::default() };
        Self::load_gguf_for_options(ctx, gguf, spec, max_seq, &options)
    }

    /// [`Self::load_gguf`] with explicit K/V cache format and optional n-gram
    /// table checkpoint path.
    #[allow(dead_code)]
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        kv_format: KvFormat,
        ngram_checkpoint: Option<&Path>,
    ) -> Result<Self> {
        let options = LoadOptions {
            kv_format,
            ngram_checkpoint: ngram_checkpoint.map(Path::to_path_buf),
            ..LoadOptions::default()
        };
        Self::load_gguf_for_options(ctx, gguf, spec, max_seq, &options)
    }

    /// Opens and zero-copy maps a Qwen4 GGUF honoring [`LoadOptions`]
    /// (`kv_format`, `ngram_checkpoint`, `mtp_drafts`, `dflash2`,
    /// `memory_limit`, `session_checkpoints`, `repack_q8`), plus Linux ANE
    /// prefill when enabled and available.
    pub(crate) fn load_gguf_for_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            matches!(
                spec.arch_family.as_str(),
                QWEN4EXP_GGUF_ARCH | "qwen4_exp" | "qwen4_moe"
            ),
            "Qwen4ExpGraphExec expected arch_family qwen4exp/qwen4_exp/qwen4_moe, got {:?}",
            spec.arch_family
        );
        let mut cfg = config_from_gguf(gguf)?;
        ensure!(
            spec.dims.num_layers == cfg.num_hidden_layers
                && spec.layer_schedule.len() == cfg.num_hidden_layers,
            "spec layer count ({} / schedule {}) does not match GGUF block_count {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.num_hidden_layers
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden_size
                && spec.dims.vocab_size == cfg.vocab_size,
            "spec dims (hidden={}, vocab={}) do not match GGUF (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden_size,
            cfg.vocab_size
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.num_attention_heads,
            "spec num_attention_heads {} does not match GGUF {}",
            spec.dims.num_attention_heads,
            cfg.num_attention_heads
        );
        ensure!(
            cfg.linear_key_head_dim == GDN_HEAD_DIM
                && cfg.linear_value_head_dim == GDN_HEAD_DIM,
            "GDN head dim {} unsupported (kernel expects {GDN_HEAD_DIM})",
            cfg.linear_key_head_dim
        );
        ensure!(
            cfg.indexer.head_dim == INDEXER_D,
            "indexer head dim {} unsupported (kernel expects {INDEXER_D})",
            cfg.indexer.head_dim
        );

        let mmproj_path = if options.vision == VisionMode::Off {
            ensure!(
                options.mmproj.is_none(),
                "--mmproj cannot be combined with --vision off"
            );
            None
        } else {
            resolve_mmproj(&gguf.path, cfg.hidden_size, options.mmproj.as_deref())?
        };
        let mmproj_gguf = if let Some(ref mp) = mmproj_path {
            let mm = Gguf::open(mp)
                .with_context(|| format!("opening mmproj {}", mp.display()))?;
            cfg.vision = Some(vision_config_from_mmproj(&mm, gguf, cfg.hidden_size)?);
            cfg.validate_vision()?;
            Some(mm)
        } else {
            None
        };

        let kv_format = kv_format_from_env()?.unwrap_or(options.kv_format);
        let cached_states = CachedStates::from_env()?.unwrap_or(options.cached_states);
        let expert_slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .or(options.expert_slots);
        let expert_usage = std::env::var_os("LILY_EXPERT_USAGE")
            .map(PathBuf::from)
            .or_else(|| options.expert_usage.clone());
        let expert_usage_out = options.expert_usage_out.clone();
        let loop_opts = match &options.loop_sidecar {
            Some(o) => Some(o.clone()),
            None => LoopSidecarOptions::from_env()?,
        };
        let loop_core = match &loop_opts {
            Some(opts) => opts.peek_core_range(cfg.num_hidden_layers)?,
            None => None,
        };
        let with_mtp = options.mtp_drafts > 0;
        let dflash2_dir = if with_mtp {
            options.dflash2.clone().or_else(dflash2_dir_from_env)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }

        let repack = cfg!(target_os = "linux")
            && ctx.matrix_units()
            && crate::kernels::linear::repack_q8_enabled(options.repack_q8);
        let plan_first_unused =
            cfg.num_hidden_layers + usize::from(with_mtp && cfg.mtp.is_some());
        let repack_q8_bytes =
            if repack { gguf_repacked_q8_bytes(gguf, plan_first_unused) } else { 0 };

        let working_set = ctx.recommended_working_set() as u64;
        let machine_memory = std::env::var("LILY_MEMORY_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|gb| (gb * (1u64 << 30) as f64) as u64);
        let effective_limit = options
            .memory_limit
            .map(|requested| {
                #[cfg(target_os = "linux")]
                {
                    let capped = cap_limit_to_working_set(requested, working_set);
                    if capped < requested {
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
            })
            .or_else(|| {
                let mut file_bytes = std::fs::metadata(&gguf.path)
                    .ok()?
                    .len()
                    .saturating_add(repack_q8_bytes);
                if let Some(mp) = mmproj_path.as_deref()
                    && let Ok(meta) = std::fs::metadata(mp)
                {
                    file_bytes = file_bytes.saturating_add(meta.len());
                }
                let ram = machine_memory.or_else(physical_memory);
                let avail = machine_memory.is_none().then(available_memory).flatten();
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
            });

        let hybrid_mtp = with_mtp
            && dflash2_dir.is_some()
            && cfg.mtp.is_some()
            && dflash2_hybrid_env()
            && effective_limit.is_none();
        let load_mtp =
            with_mtp && cfg.mtp.is_some() && (dflash2_dir.is_none() || hybrid_mtp);
        validate_schema(gguf, &cfg, load_mtp)?;

        let generation = checkpoint::file_generation(&gguf.path)?;
        let ngram_path = match &cfg.ple {
            Some(_) => Some(resolve_ngram_source(
                &gguf.path,
                gguf,
                options.ngram_checkpoint.as_deref(),
            )?),
            None => None,
        };
        let table = match (&cfg.ple, ngram_path.as_deref()) {
            (Some(p), Some(src)) => Some(open_ngram_table(src, p)?),
            _ => None,
        };
        let id = gguf_identity(gguf, ngram_path.as_deref(), mmproj_gguf.as_ref())?;
        ensure!(
            checkpoint::file_generation(&gguf.path)? == generation,
            "checkpoint {} changed during load",
            gguf.path.display()
        );
        let checkpoint_id = format!("gguf-{id}-{generation}");

        let dflash2_pack =
            resolve_dflash2_pack(effective_limit.is_some() && !ctx.matrix_units());
        let dflash2_budget = match &dflash2_dir {
            Some(df_dir) => {
                let df_cfg = DFlash2Config::from_dir(df_dir, &cfg)?;
                Some((df_cfg.approx_fixed_bytes(dflash2_pack)?, df_cfg.ring_bytes()?))
            }
            None => None,
        };

        let trunk_layers = cfg.num_hidden_layers;
        let first_unused = if load_mtp { trunk_layers + 1 } else { trunk_layers };
        let prefill_chunk = configured_prefill_chunk();
        let context_cap = max_seq
            .max(1)
            .min(cfg.max_position_embeddings)
            .min(MAX_SEQ.saturating_sub(LOOKAHEAD));
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
        );
        let dflash2_fixed_bytes = dflash2_budget.map_or(0u64, |(f, _)| f);
        let dflash2_ring_bytes = dflash2_budget.map_or(0u64, |(_, r)| r);
        let default_session_ctx = 16384.min(cfg.max_position_embeddings);
        let default_session = compute_session_bytes_for(
            &cfg,
            load_mtp,
            kv_format,
            cached_states,
            default_session_ctx,
            checkpoints,
        )?
        .saturating_add(dflash2_ring_bytes.saturating_mul(1 + checkpoints as u64));
        let requested_session = match options.session_context {
            Some(sc) => Some(
                compute_session_bytes_for(
                    &cfg,
                    load_mtp,
                    sc.kv_format,
                    cached_states,
                    sc.max_seq,
                    sc.checkpoints,
                )?
                .saturating_add(
                    dflash2_ring_bytes.saturating_mul(1 + sc.checkpoints as u64),
                ),
            ),
            None => None,
        };
        #[cfg(target_os = "linux")]
        let requested_session_peak = match options.session_context {
            Some(sc) => Some(
                compute_session_peak(
                    &cfg,
                    load_mtp,
                    sc.kv_format,
                    sc.max_seq,
                    sc.checkpoints,
                )?
                .saturating_add(
                    dflash2_ring_bytes.saturating_mul(1 + sc.checkpoints as u64),
                ),
            ),
            None => None,
        };
        let plan_session = match requested_session {
            Some(req) => req.min(default_session.max(512 << 20)),
            None => default_session,
        };
        let vision_bytes: u64 = mmproj_gguf
            .as_ref()
            .map(|mm| {
                mm.tensors
                    .iter()
                    .map(|t| t.dims.iter().product::<u64>().saturating_mul(2))
                    .sum()
            })
            .unwrap_or(0);
        let embed_name = resolve_name_or_default(
            gguf,
            &spec.embeddings.embed_tokens,
            "token_embd.weight",
        );
        let head_spec = spec.embeddings.lm_head.as_deref().unwrap_or("output.weight");
        let head_name = resolve_name_or_default(gguf, head_spec, "output.weight");
        let loads_draft_embed = load_mtp || dflash2_budget.is_some();
        let paged = effective_limit.is_some()
            && cfg.vocab_size == QWEN38_VOCAB
            && std::env::var("LILY_EMBED_PAGED").map_or(true, |v| v != "0");

        let loop_kv_format = options.session_context.map_or(kv_format, |s| s.kv_format);
        let loop_sidecar_reserve =
            loop_sidecar_budget_bytes(&cfg, loop_core, 512, loop_kv_format);
        let base_scratch_reserve = gguf_scratch_reserve(&cfg, ctx.matrix_units())
            .saturating_add(loop_sidecar_reserve);
        let base_resident_bytes = gguf_resident_bytes(
            gguf,
            &cfg,
            first_unused,
            &embed_name,
            paged,
            loads_draft_embed,
        )
        .saturating_add(repack_q8_bytes)
        .saturating_add(vision_bytes)
        .saturating_add(dflash2_fixed_bytes);

        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var_os("LILY_ANE_PREFILL").is_none();
        #[cfg(target_os = "linux")]
        let ane_driver_key = probe_ane_driver_key();
        #[cfg(target_os = "linux")]
        let ane_prefill = if loop_core.is_some() {
            // Looped prefill (`num_passes > 1`) skips ANE prefill, so do not
            // load or reserve memory for unused ANE programs.
            None
        } else {
            let max_ane_bytes = if let Some(limit) = effective_limit {
                let store = GgufExpertStore::open(gguf, &cfg)?;
                let plan_pipe_reserve = if pipeline_may_activate(ctx) {
                    prefill_pipeline_scratch_budget_bytes(&cfg, 512, paged)
                } else {
                    0
                };
                let base_fixed = base_resident_bytes
                    .saturating_add(base_scratch_reserve)
                    .saturating_add(plan_pipe_reserve);
                let fixed = base_fixed.saturating_add(plan_session);
                let ane_fixed = if let Some(req_peak) = requested_session_peak {
                    let chunk_pipe_extra = if pipeline_may_activate(ctx) {
                        prefill_pipeline_scratch_budget_bytes(
                            &cfg,
                            prefill_chunk,
                            paged,
                        )
                        .saturating_sub(plan_pipe_reserve)
                    } else {
                        0
                    };
                    let chunk_loop_extra = loop_sidecar_budget_bytes(
                        &cfg,
                        loop_core,
                        prefill_chunk,
                        loop_kv_format,
                    )
                    .saturating_sub(loop_sidecar_reserve);
                    base_fixed
                        .saturating_add(chunk_pipe_extra)
                        .saturating_add(chunk_loop_extra)
                        .saturating_add(req_peak)
                } else {
                    base_fixed.saturating_add(plan_session)
                };
                if let Some(n) = expert_slots {
                    let req_buckets = store.split_slots_for_total(n)?;
                    let req_slab = store.slab_bytes(&req_buckets);
                    Some(
                        limit
                            .saturating_sub(ane_fixed.saturating_add(req_slab))
                            .min(4096 << 20),
                    )
                } else {
                    let all_experts = store.total_expert_bytes();
                    if fixed.saturating_add(all_experts) <= limit {
                        Some(
                            limit
                                .saturating_sub(ane_fixed.saturating_add(all_experts))
                                .min(4096 << 20),
                        )
                    } else {
                        let spare = limit.saturating_sub(
                            fixed.saturating_add(store.min_slab_bytes()),
                        );
                        Some((spare / 4).min(1536 << 20))
                    }
                }
            } else {
                None
            };
            match Qwen4AnePrefill::maybe_load(ctx, gguf, &cfg, max_ane_bytes, loop_core)
            {
                Ok(a) => a,
                Err(e) => {
                    eprintln!(
                        "qwen4 ane: initialization failed ({e:#}); falling back to GPU prefill"
                    );
                    None
                }
            }
        };
        #[cfg(target_os = "linux")]
        let ane_total_bytes =
            ane_prefill.as_ref().map_or(0u64, |a| a.total_resident_bytes);
        #[cfg(not(target_os = "linux"))]
        let ane_total_bytes = 0u64;
        #[cfg(target_os = "linux")]
        let ane_pipe_scratch_reserve =
            if ane_prefill.as_ref().is_some_and(|a| a.pipeline_enabled) {
                prefill_pipeline_scratch_budget_bytes(&cfg, 512, paged)
            } else {
                0u64
            };
        #[cfg(not(target_os = "linux"))]
        let ane_pipe_scratch_reserve = 0u64;
        let scratch_reserve =
            base_scratch_reserve.saturating_add(ane_pipe_scratch_reserve);
        #[cfg(target_os = "linux")]
        let mut allow_draft_head = if load_mtp
            && std::env::var_os("LILY_NO_DRAFT_HEAD").is_none_or(|v| v == "0")
            && let Ok(t) = gguf.require(&head_name)
            && matches!(
                t.ty,
                GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Bf16 | GgmlType::F16
            )
            && t.row_len().is_multiple_of(64)
            && (t.ty != GgmlType::Q6K || t.row_len().is_multiple_of(256))
        {
            if let Some(limit) = effective_limit {
                let store = GgufExpertStore::open(gguf, &cfg)?;
                let fixed = base_resident_bytes
                    .saturating_add(scratch_reserve)
                    .saturating_add(plan_session);
                let avail = limit.saturating_sub(fixed);
                // Under tight SSD expert streaming (< 70% experts resident), keep
                // the 4-bit draft head's ~270 MiB for extra resident experts.
                avail.saturating_mul(10) >= store.total_expert_bytes().saturating_mul(7)
            } else {
                true
            }
        } else {
            false
        };
        #[cfg(target_os = "linux")]
        let draft_head_bytes =
            if allow_draft_head && let Ok(t) = gguf.require(&head_name) {
                (t.rows() * (t.row_len() / 2) + t.rows() * (t.row_len() / 64) * 4)
                    as u64
            } else {
                0
            };
        #[cfg(not(target_os = "linux"))]
        let draft_head_bytes = 0u64;
        let base_resident_bytes = base_resident_bytes.saturating_add(draft_head_bytes);
        let resident_bytes = base_resident_bytes.saturating_add(ane_total_bytes);

        let plan_buckets = |res_bytes: u64,
                            scr_reserve: u64|
         -> Result<Option<(GgufExpertStore, Vec<usize>)>> {
            if expert_slots.is_some() || effective_limit.is_some() {
                let store = GgufExpertStore::open(gguf, &cfg)?;
                Ok(plan_gguf_expert_buckets(
                    &store,
                    &cfg,
                    res_bytes,
                    effective_limit,
                    expert_slots,
                    scr_reserve,
                    plan_session,
                )?
                .map(|buckets| (store, buckets)))
            } else {
                Ok(None)
            }
        };
        struct AneBudget {
            #[cfg(target_os = "linux")]
            ane_prefill: Option<Qwen4AnePrefill>,
            resident_bytes: u64,
            scratch_reserve: u64,
            #[cfg(target_os = "linux")]
            ane_pipe_scratch_reserve: u64,
            #[cfg(target_os = "linux")]
            base_resident_bytes: u64,
            #[cfg(target_os = "linux")]
            ane_auto: bool,
        }
        impl AneBudget {
            fn drop_auto_ane(&mut self) -> bool {
                #[cfg(target_os = "linux")]
                if self.ane_auto && self.ane_prefill.is_some() {
                    self.ane_prefill = None;
                    self.resident_bytes = self.base_resident_bytes;
                    self.scratch_reserve = self.scratch_reserve.saturating_sub(
                        std::mem::take(&mut self.ane_pipe_scratch_reserve),
                    );
                    return true;
                }
                false
            }
        }
        let mut ane_budget = AneBudget {
            #[cfg(target_os = "linux")]
            ane_prefill,
            resident_bytes,
            scratch_reserve,
            #[cfg(target_os = "linux")]
            ane_pipe_scratch_reserve,
            #[cfg(target_os = "linux")]
            base_resident_bytes,
            #[cfg(target_os = "linux")]
            ane_auto,
        };
        let mut planned = fit_with_ane_fallback(
            &mut ane_budget,
            "qwen4 ane",
            |b| plan_buckets(b.resident_bytes, b.scratch_reserve),
            |b, _| b.drop_auto_ane(),
        )?;

        let recording = ctx.record_buffers()?;
        let map_with_optional_headroom = |skip_trunk: Option<usize>,
                                          check_resident_headroom: bool,
                                          scr_reserve: u64|
         -> Result<(Mapped, MultimodalTower, u64)> {
            let before = ctx.current_allocated() as u64;
            let mapped = Mapped::map_only(ctx, gguf, |t| {
                t.name != NGRAM_TABLE
                    && !(paged && t.name == embed_name)
                    && !COPIED_SUFFIXES.iter().any(|c| t.name.ends_with(c))
                    && !block_index(&t.name).is_some_and(|il| il >= first_unused)
                    && !(skip_trunk.is_some_and(|trunk| {
                        block_index(&t.name).is_some_and(|il| il < trunk)
                            && GGUF_REGION_NAMES.iter().any(|s| t.name.ends_with(s))
                    }))
            })?;
            let vision = match (&cfg.vision, mmproj_gguf.as_ref()) {
                (Some(v), Some(mm)) => {
                    ensure!(
                        v.head_dim() == ATTN_D,
                        "vision head dim {} is not the compiled attention head dim {ATTN_D}",
                        v.head_dim()
                    );
                    MultimodalTower::Qwen4 {
                        cfg: v.clone(),
                        weights: Box::new(vision_weights::load_gguf(ctx, mm, v)?),
                    }
                }
                _ => MultimodalTower::None,
            };
            let used = (ctx.current_allocated() as u64).saturating_sub(before);
            if check_resident_headroom {
                let rem = base_resident_bytes.saturating_sub(used);
                let need = rem.saturating_add(scr_reserve).saturating_add(plan_session);
                if need > 0 {
                    probe_gpu_headroom(ctx, need)?;
                }
            }
            Ok((mapped, vision, used))
        };
        #[cfg(target_os = "linux")]
        let check_resident_headroom =
            planned.is_none() && ane_budget.ane_auto && ane_budget.ane_prefill.is_some();
        #[cfg(not(target_os = "linux"))]
        let check_resident_headroom = false;
        let mut map_state = (&mut ane_budget, &mut planned, check_resident_headroom, false);
        let (mapped, vision, mapped_bytes) = fit_with_ane_fallback(
            &mut map_state,
            "qwen4 ane",
            |(b, p, check_headroom, needs_replan)| {
                if *needs_replan {
                    **p = plan_buckets(b.resident_bytes, b.scratch_reserve)?;
                    *needs_replan = false;
                }
                let skip_trunk = p.as_ref().map(|_| trunk_layers);
                map_with_optional_headroom(skip_trunk, *check_headroom, b.scratch_reserve)
            },
            |(b, _, check_headroom, needs_replan), _| {
                if !b.drop_auto_ane() {
                    return false;
                }
                *check_headroom = false;
                *needs_replan = true;
                true
            },
        )?;
        let remaining_resident = base_resident_bytes.saturating_sub(mapped_bytes);

        let mut effective_limit = effective_limit;
        let expert_cache = match planned {
            Some((store, initial_buckets)) => {
                let allow_shrink = expert_slots.is_none();
                let mut slab_state = (&mut ane_budget, initial_buckets, false);
                let (cache, bucket_slots, backed_off) = fit_with_ane_fallback(
                    &mut slab_state,
                    "qwen4 ane",
                    |(b, buckets, needs_replan)| {
                        if *needs_replan {
                            *buckets = plan_gguf_expert_buckets(
                                &store,
                                &cfg,
                                b.resident_bytes,
                                effective_limit,
                                expert_slots,
                                b.scratch_reserve,
                                plan_session,
                            )?
                            .unwrap_or_else(|| {
                                store
                                    .buckets()
                                    .iter()
                                    .map(|bk| bk.layers.len() * store.experts())
                                    .collect()
                            });
                            *needs_replan = false;
                        }
                        let cur_probe_bytes = remaining_resident
                            .saturating_add(b.scratch_reserve)
                            .saturating_add(plan_session);
                        alloc_gguf_cache_dynamic(
                            ctx,
                            &store,
                            buckets.clone(),
                            cur_probe_bytes,
                            allow_shrink,
                        )
                    },
                    |(b, _, needs_replan), _| {
                        if !b.drop_auto_ane() {
                            return false;
                        }
                        *needs_replan = true;
                        true
                    },
                )?;
                let chosen: usize = bucket_slots.iter().sum();
                let total_slices = cfg.num_hidden_layers * cfg.num_experts;
                #[cfg(target_os = "linux")]
                {
                    allow_draft_head &=
                        chosen.saturating_mul(10) >= total_slices.saturating_mul(7);
                }
                let slab_bytes = store.slab_bytes(&bucket_slots);
                let trunk_exps = store.total_expert_bytes();
                let actual_target = ane_budget
                    .resident_bytes
                    .saturating_add(slab_bytes)
                    .saturating_add(ane_budget.scratch_reserve)
                    .saturating_add(plan_session);
                if backed_off {
                    effective_limit = Some(
                        effective_limit.map_or(actual_target, |l| l.min(actual_target)),
                    );
                }
                const GB: f64 = (1u64 << 30) as f64;
                eprintln!(
                    "expert cache (GGUF): a {:.1} GiB target{} holds {:.2} GiB of resident weights, {:.2} GiB scratch+session and {chosen} of {total_slices} experts ({:.2} of {:.2} GiB); the rest is streamed from disk",
                    effective_limit.unwrap_or(actual_target) as f64 / GB,
                    if backed_off { " (fitted to GPU allocation ceiling)" } else { "" },
                    ane_budget.resident_bytes as f64 / GB,
                    (ane_budget.scratch_reserve + plan_session) as f64 / GB,
                    slab_bytes as f64 / GB,
                    trunk_exps as f64 / GB,
                );
                let builder =
                    ExpertCacheBuilder::new(&gguf.path, expert_usage, expert_usage_out);
                let cache = builder.build(
                    store,
                    effective_limit,
                    cfg.num_experts_per_tok,
                    |_| Ok(cache),
                )?;
                Some(cache)
            }
            None => None,
        };

        let loader = GgufLoader {
            ctx,
            g: gguf,
            m: &mapped,
            cfg: &cfg,
            expert_cache: expert_cache.as_ref(),
            repack,
        };
        let (embed_tokens, embed_paged) = if paged {
            let t = gguf.require(&embed_name)?;
            ensure!(
                EMBED_TYPES.contains(&t.ty)
                    && t.rows() == cfg.vocab_size
                    && t.row_len() == cfg.hidden_size,
                "token_embd is {:?} {} x {}",
                t.ty,
                t.rows(),
                t.row_len()
            );
            let table = PagedEmbed::open_typed(
                &gguf.path,
                t.offset,
                t.rows(),
                cfg.hidden_size,
                t.ty,
            )?;
            let parts = if loads_draft_embed {
                let (low, spec) = (DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM);
                let mut rows = table.read_rows(0, low)?;
                rows.extend(table.read_rows(spec, cfg.vocab_size - spec)?);
                let n = low + cfg.vocab_size - spec;
                vec![QWeight::new(
                    Tensor::from_bytes(ctx, &rows, &[rows.len()], DType::I8)?,
                    t.ty,
                    cfg.hidden_size,
                    n,
                )?]
            } else {
                Vec::new()
            };
            (LinearWeights::Gguf(GgufLinear { parts }), Some(Arc::new(table)))
        } else {
            let e = mapped_linear(&mapped, &[&embed_name])?;
            e.expect_features(cfg.vocab_size, cfg.hidden_size, "token_embd")?;
            (e, None)
        };
        let lm_head = mapped_linear(&mapped, &[&head_name])?;
        lm_head.expect_features(cfg.vocab_size, cfg.hidden_size, "lm_head")?;
        let final_mixer = loader.hc_with_norm(
            "output_",
            "hc",
            &resolve_name_or_default(
                gguf,
                &spec.embeddings.final_norm,
                "output_hc_norm.weight",
            ),
            false,
        )?;

        let cached_trunk = expert_cache.is_some();
        let mut table_slot = table;
        let mut layers = Vec::with_capacity(trunk_layers);
        for (il, &kind) in cfg.layer_types.iter().enumerate() {
            let b = format!("blk.{il}.");
            let names = extract_layer_names(spec, il)?;
            let ple_tbl = if cfg.ple.as_ref().is_some_and(|p| p.layer == il) {
                table_slot.take()
            } else {
                None
            };
            let ple = ple_tbl.map(|t| loader.ple(&b, t).map(Box::new)).transpose()?;
            let attn_hc = loader.hc_with_norm(&b, "hc_attn", &names.attn_norm, true)?;
            let mixer = match kind {
                LayerType::LinearAttention => MixerW::Gdn(Box::new(loader.gdn(&b)?)),
                LayerType::FullAttention => {
                    MixerW::Attn(Box::new(loader.attn(&b, &names)?))
                }
            };
            let mlp_hc = loader.hc_with_norm(&b, "hc_ffn", &names.ffn_norm, true)?;
            let ffn = loader.ffn(&b, &names, cached_trunk.then_some(il))?;
            layers.push(LayerW { ple, attn_hc, mixer, mlp_hc, ffn });
        }
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut mtp =
            if load_mtp { Some(Box::new(loader.mtp(trunk_layers)?)) } else { None };
        #[cfg(target_os = "linux")]
        if allow_draft_head
            && let (Some(mtp), LinearWeights::Gguf(g)) = (mtp.as_mut(), &lm_head)
            && mtp.lm_head.is_none()
            && g.parts.len() == 1
        {
            let p = &g.parts[0];
            if matches!(
                p.ty,
                GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Bf16 | GgmlType::F16
            ) && p.cols.is_multiple_of(64)
                && (p.ty != GgmlType::Q6K || p.cols.is_multiple_of(256))
            {
                let draft_bytes =
                    (p.rows * (p.cols / 2) + p.rows * (p.cols / 64) * 4) as u64;
                let margin = if expert_cache.is_some() { 256 << 20 } else { 512 << 20 };
                if probe_gpu_headroom(ctx, draft_bytes + margin).is_ok() {
                    mtp.lm_head = Some(LinearWeights::Affine(
                        crate::kernels::qwen_gguf::quantize_affine_q4_g64(ctx, p)?,
                    ));
                }
            }
        }

        let slab_addrs =
            expert_cache.as_ref().map(ExpertCache::buffer_addresses).unwrap_or_default();
        let mut weight_buffers: Vec<Buffer> = mapped
            .buffers()
            .into_iter()
            .filter(|b| !slab_addrs.contains(&b.address()))
            .collect();
        for buf in recording.finish() {
            if !slab_addrs.contains(&buf.address())
                && !weight_buffers.iter().any(|existing| Rc::ptr_eq(existing, &buf))
            {
                weight_buffers.push(buf);
            }
        }

        let dflash2 = if let Some(df_dir) = dflash2_dir {
            let df = DFlash2Weights::load_with_pack(ctx, &df_dir, &cfg, dflash2_pack)?;
            let hybrid_note =
                if mtp.is_some() { ", hybrid MTP fallback enabled" } else { "" };
            eprintln!(
                "qwen4 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                dflash2_pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            weight_buffers.extend(df.buffers.iter().cloned());
            Some(Box::new(df))
        } else {
            None
        };

        let mut checkpoint_id = checkpoint_id;
        let loop_sidecar = if let Some(ref opts) = loop_opts {
            let sc = LoopSidecarWeights::load(ctx, &cfg, opts)?;
            if sc.num_passes > 1 {
                ensure!(
                    dflash2.is_none(),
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
            weight_buffers.extend(sc.buffers.iter().cloned());
            Some(Box::new(sc))
        } else {
            None
        };

        let hasher = match &cfg.ple {
            Some(p) => Some(NgramHasher::new(
                &p.layer_multipliers,
                &p.head_vocab_sizes,
                &p.head_offsets,
                p.heads_per_ngram,
                p.eos_token_id,
            )?),
            None => None,
        };
        let gdn_gate = match cfg.gdn_gate {
            GateAct::Silu => GdnGate::Silu,
            GateAct::Sigmoid => GdnGate::Sigmoid,
        };
        let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let gdn_scale = 1.0 / (cfg.linear_key_head_dim as f32).sqrt();
        let g16_row_invariant = use_g16_moe(ctx);
        let wide_ok = expert_cache.is_none()
            && g16_verify_enabled()
            && Self::trunk_wide_row_invariant(
                ctx,
                &cfg,
                &layers,
                &final_mixer,
                &lm_head,
            );
        let mtp_wide_row_invariant = g16_row_invariant && wide_ok;
        let has_drafter = mtp.is_some() || dflash2.is_some();
        let wide_verify_ok = expert_cache.is_none()
            && crate::engine::calibration::wide_verify_ok(effective_limit, working_set);
        let spec_max_drafts = if let Some(df) = &dflash2 {
            if with_mtp {
                options.mtp_drafts.clamp(1, df.config.max_drafts())
            } else {
                0
            }
        } else if mtp.is_some() && with_mtp {
            options.mtp_drafts.clamp(3, MAX_DRAFTS)
        } else {
            0
        };
        let verify_max_drafts = if !has_drafter {
            0
        } else if wide_verify_ok {
            MAX_DRAFTS
        } else {
            spec_max_drafts
        };
        let mut exec = Self {
            cfg,
            checkpoint_id,
            mapped: Some(mapped),
            weight_buffers,
            embed_tokens,
            embed_paged,
            lm_head,
            final_mixer,
            layers,
            mtp,
            dflash2,
            loop_sidecar,
            expert_cache,
            vision,
            #[cfg(target_os = "linux")]
            ane_prefill: ane_budget.ane_prefill,
            #[cfg(target_os = "linux")]
            ane_driver_key,
            ane_cache_tag: String::new(),
            hasher,
            attn_scale,
            gdn_scale,
            gdn_gate,
            kv_format,
            cached_states,
            prefill_chunk,
            prefill_upfront: false,
            context_cap,
            planned_memory: physical_memory(),
            memory_limit: effective_limit,
            session_reserve: None,
            acquire_reserve: None,
            draft_narrow: narrow_head_env(),
            draft_gate: draft_gate_env(),
            #[cfg(target_os = "linux")]
            default_drafts: if has_drafter { 2 } else { 0 },
            spec_max_drafts,
            verify_max_drafts,
            g16_row_invariant,
            mtp_wide_row_invariant,
            wide_row_invariant: wide_ok,
            hc_unfused: std::env::var_os("LILY_QWEN_HC_UNFUSED").is_some(),
            hc_prefill_unfused: std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED")
                .is_some(),
            hc_fuse_inj: std::env::var_os("LILY_HC_FUSE_INJ").is_none_or(|v| v != "0"),
            fused_qk_rows: std::env::var_os("LILY_FUSED_QK_ROWS")
                .is_none_or(|v| v != "0"),
            qsa_stage_bf16: std::env::var_os("LILY_QSA_STAGE_BF16")
                .is_none_or(|v| v != "0"),
            draft_gate_force: std::env::var("LILY_DRAFT_GATE")
                .is_ok_and(|v| v == "force"),
            profile: std::env::var_os("LILY_PROFILE").is_some(),
        };
        #[cfg(target_os = "linux")]
        exec.configure_draft_depth(ctx);
        if let (Some(limit), Some(_)) = (exec.memory_limit, exec.cfg.gguf_down_cols) {
            let context = exec.fit_context(ctx, limit, checkpoints)?;
            let source = if options.memory_limit.is_some() {
                "--memory-limit-gb"
            } else {
                "auto memory limit"
            };
            eprintln!(
                "qwen3.8: {source} {:.1} ({:.1} GB): contexts of up to {context} tokens \
                 (prefill chunks of {} rows)",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                exec.prefill_chunk,
            );
        }
        Ok(exec)
    }

    /// Loads a Lily `qwen4_exp-affine-v1` or oMLX `qwen4_exp`/`qwen4_moe`
    /// affine safetensors checkpoint directory honoring [`LoadOptions`]
    /// (`kv_format`, `ngram_storage`, `mtp_drafts`, `dflash2`, `memory_limit`,
    /// `session_checkpoints`), reusing [`Qwen4ExpConfig::from_model_dir`] and
    /// [`Loader`] with zero dependency on `Qwen4ExpModel` or
    /// `crate::qwen4exp::weights`.
    ///
    /// Note: Linux ANE prefill (`Qwen4AnePrefill::maybe_load`) currently
    /// accepts `&Gguf` only, so directory checkpoints keep `ane_prefill: None`
    /// until a safetensors ANE loader is added.
    pub(crate) fn load_dir_for_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            matches!(
                spec.arch_family.as_str(),
                QWEN4EXP_GGUF_ARCH | "qwen4_exp" | "qwen4_moe"
            ),
            "Qwen4ExpGraphExec expected arch_family qwen4exp/qwen4_exp/qwen4_moe, got {:?}",
            spec.arch_family
        );
        let mut cfg = Qwen4ExpConfig::from_model_dir(dir)?;
        ensure!(
            spec.dims.num_layers == cfg.num_hidden_layers
                && spec.layer_schedule.len() == cfg.num_hidden_layers,
            "spec layer count ({} / schedule {}) does not match checkpoint num_hidden_layers {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.num_hidden_layers
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden_size
                && spec.dims.vocab_size == cfg.vocab_size,
            "spec dims (hidden={}, vocab={}) do not match checkpoint (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden_size,
            cfg.vocab_size
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.num_attention_heads,
            "spec num_attention_heads {} does not match checkpoint {}",
            spec.dims.num_attention_heads,
            cfg.num_attention_heads
        );
        ensure!(
            cfg.linear_key_head_dim == GDN_HEAD_DIM
                && cfg.linear_value_head_dim == GDN_HEAD_DIM,
            "GDN head dim {} unsupported (kernel expects {GDN_HEAD_DIM})",
            cfg.linear_key_head_dim
        );
        ensure!(
            cfg.indexer.head_dim == INDEXER_D,
            "indexer head dim {} unsupported (kernel expects {INDEXER_D})",
            cfg.indexer.head_dim
        );

        let kv_format = kv_format_from_env()?.unwrap_or(options.kv_format);
        let cached_states = CachedStates::from_env()?.unwrap_or(options.cached_states);
        let expert_slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .or(options.expert_slots);
        let expert_usage = std::env::var_os("LILY_EXPERT_USAGE")
            .map(PathBuf::from)
            .or_else(|| options.expert_usage.clone());
        let expert_usage_out = options.expert_usage_out.clone();
        let loop_opts = match &options.loop_sidecar {
            Some(o) => Some(o.clone()),
            None => LoopSidecarOptions::from_env()?,
        };
        let loop_core = match &loop_opts {
            Some(opts) => opts.peek_core_range(cfg.num_hidden_layers)?,
            None => None,
        };
        let with_mtp = options.mtp_drafts > 0;
        let dflash2_dir = if with_mtp {
            options.dflash2.clone().or_else(dflash2_dir_from_env)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }

        let working_set = ctx.recommended_working_set() as u64;
        let effective_limit = options.memory_limit.map(|requested| {
            #[cfg(target_os = "linux")]
            {
                let capped = cap_limit_to_working_set(requested, working_set);
                if capped < requested {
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
        });

        let hybrid_mtp = with_mtp
            && dflash2_dir.is_some()
            && cfg.mtp.is_some()
            && dflash2_hybrid_env()
            && effective_limit.is_none();
        let load_mtp =
            with_mtp && cfg.mtp.is_some() && (dflash2_dir.is_none() || hybrid_mtp);
        let checkpoint_id = checkpoint_identity(dir)?;

        let dflash2_pack =
            resolve_dflash2_pack(effective_limit.is_some() && !ctx.matrix_units());

        if options.vision == VisionMode::Off {
            ensure!(
                options.mmproj.is_none(),
                "--mmproj cannot be combined with --vision off"
            );
        }
        let load_vision = options.vision == VisionMode::Auto && cfg.vision.is_some();
        let recording = ctx.record_buffers()?;
        let ckpt = Checkpoint::open(dir)?;
        let layout = cfg.checkpoint_layout;
        let (prefix, lm_head_name, skip) = match layout {
            CheckpointLayout::Lily => {
                ensure!(
                    ckpt.meta(&format!("{DIR_PREFIX}embed_tokens.weight")).is_some(),
                    "unsupported checkpoint layout; expected lily's qwen4_exp-affine-v1"
                );
                if cfg.vision.is_none() {
                    let stray =
                        ckpt.names().filter(|n| n.starts_with(VISION_PREFIX)).count();
                    ensure!(
                        stray == 0,
                        "checkpoint holds {stray} {VISION_PREFIX}* tensors but config.json declares no \
                         lily.vision block; re-run the converter's --vision-only or fix the config"
                    );
                }
                let skip = if load_vision {
                    DIR_SKIP_PREFIXES_LILY_WITH_VISION
                } else {
                    DIR_SKIP_PREFIXES_LILY
                };
                (DIR_PREFIX, "lm_head", skip)
            }
            CheckpointLayout::Omlx => {
                ensure!(
                    ckpt.meta(&format!("{DIR_OMLX_PREFIX}embed_tokens.weight"))
                        .is_some(),
                    "unsupported checkpoint layout; expected oMLX qwen4_moe ({DIR_OMLX_PREFIX}embed_tokens.weight missing)"
                );
                (DIR_OMLX_PREFIX, DIR_OMLX_LM_HEAD, DIR_SKIP_PREFIXES_OMLX)
            }
        };
        let policy = cfg.storage;
        let mut loader = Loader::new(
            ctx,
            ckpt,
            cfg.quantization,
            skip,
            Box::new(move |bases| dir_expected_bits(policy, bases)),
        );
        if layout == CheckpointLayout::Omlx {
            loader = loader.with_inferred_bits();
            #[cfg(target_os = "linux")]
            if std::env::var("LILY_NATIVE_Q6").ok().as_deref() == Some("1") {
                loader = loader.with_native_ext_bits();
            }
        }
        let h = cfg.hidden_size;
        let wide = cfg.hc_width();

        let embed_tokens = loader.linear(&[&format!("{prefix}embed_tokens")], h)?;
        embed_tokens.expect_features(cfg.vocab_size, h, "embed_tokens")?;
        let lm_head = loader.linear(&[lm_head_name], h)?;
        lm_head.expect_features(cfg.vocab_size, h, "lm_head")?;
        let _ = loop_core;
        let final_mixer = dir_load_hc(
            &loader,
            &format!("{prefix}hyper_connection_mixer."),
            &cfg,
            false,
        )?;

        let drafts_under_cache = load_mtp;
        let session = match options.session_context {
            Some(s) => compute_session_bytes_for(
                &cfg,
                drafts_under_cache,
                s.kv_format,
                cached_states,
                s.max_seq,
                s.checkpoints,
            )?,
            None => 0,
        };
        let fit_session = match options.session_context {
            Some(s) => {
                session.max(crate::engine::memory::budget_floor(s.kv_format) as u64)
            }
            None => 0,
        };
        let machine_memory = std::env::var("LILY_MEMORY_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|gb| (gb * (1u64 << 30) as f64) as u64)
            .or_else(physical_memory);
        let planned = expert_slots.is_none();
        let expert_slots = expert_slots.or_else(|| {
            #[cfg(target_os = "linux")]
            let memory_limit = native_footprint_limit(
                machine_memory,
                options.memory_limit,
                working_set,
            );
            #[cfg(not(target_os = "linux"))]
            let memory_limit = options.memory_limit;
            auto_expert_slots(
                loader.checkpoint(),
                &cfg,
                options.ngram_storage,
                machine_memory,
                memory_limit,
                session,
                fit_session,
            )
        });
        let session_reserve =
            (planned && expert_slots.is_some() && options.session_context.is_some())
                .then_some(session);
        let expert_cache = match expert_slots {
            Some(n_slots) => {
                ensure!(
                    layout == CheckpointLayout::Lily,
                    "expert cache is not yet supported for oMLX qwen4_moe checkpoints"
                );
                let (num_layers, e) = (cfg.num_hidden_layers, cfg.num_experts);
                let store = ExpertStore::open(loader.checkpoint(), &cfg)?;
                let nocache =
                    std::env::var("LILY_EXPERT_NOCACHE").is_ok_and(|v| v == "1");
                if nocache {
                    store.set_nocache(true)?;
                }
                let usage_out = std::env::var_os("LILY_EXPERT_USAGE_OUT")
                    .map(PathBuf::from)
                    .or(expert_usage_out);
                let usage = expert_usage
                    .or_else(|| usage_out.clone().filter(|p| p.exists()))
                    .or_else(|| {
                        let next_to_it = dir.join("expert-usage.json");
                        next_to_it.exists().then_some(next_to_it)
                    });
                let ranking = match &usage {
                    Some(path) => UsageRanking::load(path)
                        .with_context(|| format!("expert usage {}", path.display()))?,
                    None => UsageRanking::uniform(num_layers, e),
                };
                let adapt = std::env::var("LILY_EXPERT_ADAPT").map_or(true, |v| v != "0");
                let half_life = std::env::var("LILY_EXPERT_HALF_LIFE")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(LiveUsage::HALF_LIFE_TOKENS);
                let live =
                    LiveUsage::new(&ranking, n_slots, cfg.num_experts_per_tok)
                        .with_half_life(Some(half_life));
                ensure!(
                    n_slots >= 2 * e,
                    "an expert cache needs at least {} slots (two layers' worth), got {n_slots}",
                    2 * e
                );
                let lru_share_env = std::env::var("LILY_EXPERT_LRU_SHARE")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok());
                let lru_share = native_lru_share(
                    lru_share_env,
                    ranking.is_uniform(),
                    n_slots,
                    num_layers,
                    e,
                );
                let policy = SlotPolicy::new(n_slots, num_layers, e, &ranking, lru_share)?;
                let pinned_slots = policy.pinned();
                let mut cache = ExpertCache::new(
                    ctx,
                    n_slots,
                    num_layers,
                    e,
                    cfg.moe_intermediate_size,
                    h,
                    cfg.quantization,
                )?;
                eprintln!(
                    "expert cache: {n_slots} slots for {} experts, usage {}, live promotion {}, usage half-life {}, persisted to {}",
                    num_layers * e,
                    usage
                        .as_ref()
                        .map_or("uniform".to_string(), |p| p.display().to_string()),
                    if !adapt {
                        "off (LILY_EXPERT_ADAPT=0)"
                    } else if pinned_slots == 0 {
                        "off (no pinned slots)"
                    } else {
                        "on"
                    },
                    if half_life == 0 {
                        "off".to_string()
                    } else {
                        format!("{half_life} tokens")
                    },
                    usage_out
                        .as_ref()
                        .map_or("nowhere".to_string(), |p| p.display().to_string())
                );
                if nocache {
                    eprintln!(
                        "expert cache: expert reads bypass the page cache (LILY_EXPERT_NOCACHE)"
                    );
                }
                let prefetch = PrefetchSetup::from_env(num_layers, e)?;
                if let Some(p) = &prefetch {
                    eprintln!(
                        "expert cache: prefetch from a prediction file, {}",
                        p.describe()
                    );
                }
                cache.fill_and_serve(store, policy, live, adapt, usage_out, prefetch)?;
                Some(cache)
            }
            None => {
                if std::env::var_os("LILY_EXPERT_PREFETCH_FILE").is_some() {
                    eprintln!(
                        "expert cache: not engaged, so LILY_EXPERT_PREFETCH_FILE is ignored"
                    );
                }
                None
            }
        };

        let layer_types = cfg.layer_types.clone();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (idx, layer_type) in layer_types.iter().enumerate() {
            let p = format!("{prefix}layers.{idx}.");
            let ple = match &mut cfg.ple {
                Some(ple) if ple.layer == idx => Some(Box::new(dir_load_ple(
                    &loader,
                    &p,
                    layout,
                    h,
                    wide,
                    ple,
                    options.ngram_storage,
                )?)),
                _ => None,
            };
            let attn_hc = dir_load_hc(
                &loader,
                &format!("{p}attn_hyper_connection."),
                &cfg,
                true,
            )?;
            let mixer = match layer_type {
                LayerType::LinearAttention => {
                    MixerW::Gdn(Box::new(dir_load_gdn(&loader, &p, &cfg)?))
                }
                LayerType::FullAttention => {
                    MixerW::Attn(Box::new(dir_load_attn(&loader, &p, &cfg)?))
                }
            };
            let mlp_hc =
                dir_load_hc(&loader, &format!("{p}mlp_hyper_connection."), &cfg, true)?;
            let ffn = dir_load_ffn(
                &loader,
                &p,
                &cfg,
                expert_cache.as_ref().map(|c| (c, idx)),
            )?;
            layers.push(LayerW { ple, attn_hc, mixer, mlp_hc, ffn });
        }

        let mtp =
            if load_mtp { Some(Box::new(dir_load_mtp(&loader, &cfg)?)) } else { None };
        let vision = match (&cfg.vision, load_vision) {
            (Some(v), true) => {
                ensure!(
                    v.head_dim() == ATTN_D,
                    "vision head dim {} is not the compiled attention head dim {ATTN_D}",
                    v.head_dim()
                );
                MultimodalTower::Qwen4 {
                    cfg: v.clone(),
                    weights: Box::new(vision_weights::load(&loader, v)?),
                }
            }
            _ => MultimodalTower::None,
        };
        loader.finish()?;
        let slab_addrs =
            expert_cache.as_ref().map(ExpertCache::buffer_addresses).unwrap_or_default();
        let mut weight_buffers: Vec<Buffer> = recording
            .finish()
            .into_iter()
            .filter(|b| !slab_addrs.contains(&b.address()))
            .collect();

        let dflash2 = if let Some(df_dir) = dflash2_dir {
            let df = DFlash2Weights::load_with_pack(ctx, &df_dir, &cfg, dflash2_pack)?;
            let hybrid_note =
                if mtp.is_some() { ", hybrid MTP fallback enabled" } else { "" };
            eprintln!(
                "qwen4 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                dflash2_pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            weight_buffers.extend(df.buffers.iter().cloned());
            Some(Box::new(df))
        } else {
            None
        };

        let mut checkpoint_id = checkpoint_id;
        let loop_sidecar = if let Some(ref opts) = loop_opts {
            let sc = LoopSidecarWeights::load(ctx, &cfg, opts)?;
            if sc.num_passes > 1 {
                ensure!(
                    dflash2.is_none(),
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
            weight_buffers.extend(sc.buffers.iter().cloned());
            Some(Box::new(sc))
        } else {
            None
        };

        let prefill_chunk = configured_prefill_chunk();
        let context_cap = max_seq
            .max(1)
            .min(cfg.max_position_embeddings)
            .min(MAX_SEQ.saturating_sub(LOOKAHEAD));

        let hasher = match &cfg.ple {
            Some(p) => Some(NgramHasher::new(
                &p.layer_multipliers,
                &p.head_vocab_sizes,
                &p.head_offsets,
                p.heads_per_ngram,
                p.eos_token_id,
            )?),
            None => None,
        };
        let gdn_gate = match cfg.gdn_gate {
            GateAct::Silu => GdnGate::Silu,
            GateAct::Sigmoid => GdnGate::Sigmoid,
        };
        let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let gdn_scale = 1.0 / (cfg.linear_key_head_dim as f32).sqrt();
        let g16_row_invariant = use_g16_moe(ctx);
        let wide_ok = expert_cache.is_none()
            && g16_verify_enabled()
            && Self::trunk_wide_row_invariant(
                ctx,
                &cfg,
                &layers,
                &final_mixer,
                &lm_head,
            );
        let mtp_wide_row_invariant = g16_row_invariant && wide_ok;
        let has_drafter = mtp.is_some() || dflash2.is_some();
        let wide_verify_ok = expert_cache.is_none()
            && crate::engine::calibration::wide_verify_ok(effective_limit, working_set);
        let spec_max_drafts = if let Some(df) = &dflash2 {
            if with_mtp {
                options.mtp_drafts.clamp(1, df.config.max_drafts())
            } else {
                0
            }
        } else if mtp.is_some() && with_mtp {
            options.mtp_drafts.clamp(3, MAX_DRAFTS)
        } else {
            0
        };
        let verify_max_drafts = if !has_drafter {
            0
        } else if wide_verify_ok {
            MAX_DRAFTS
        } else {
            spec_max_drafts
        };
        let mut exec = Self {
            cfg,
            checkpoint_id,
            mapped: None,
            weight_buffers,
            embed_tokens,
            embed_paged: None,
            lm_head,
            final_mixer,
            layers,
            mtp,
            dflash2,
            loop_sidecar,
            expert_cache,
            vision,
            #[cfg(target_os = "linux")]
            ane_prefill: None,
            #[cfg(target_os = "linux")]
            ane_driver_key: None,
            ane_cache_tag: String::new(),
            hasher,
            attn_scale,
            gdn_scale,
            gdn_gate,
            kv_format,
            cached_states,
            prefill_chunk,
            prefill_upfront: false,
            context_cap,
            planned_memory: machine_memory,
            memory_limit: effective_limit.map(|l| match machine_memory {
                Some(ram) => footprint_target(ram, Some(l)),
                None => l,
            }),
            session_reserve,
            acquire_reserve: None,
            draft_narrow: narrow_head_env(),
            draft_gate: draft_gate_env(),
            #[cfg(target_os = "linux")]
            default_drafts: if has_drafter { 2 } else { 0 },
            spec_max_drafts,
            verify_max_drafts,
            g16_row_invariant,
            mtp_wide_row_invariant,
            wide_row_invariant: wide_ok,
            hc_unfused: std::env::var_os("LILY_QWEN_HC_UNFUSED").is_some(),
            hc_prefill_unfused: std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED")
                .is_some(),
            hc_fuse_inj: std::env::var_os("LILY_HC_FUSE_INJ").is_none_or(|v| v != "0"),
            fused_qk_rows: std::env::var_os("LILY_FUSED_QK_ROWS")
                .is_none_or(|v| v != "0"),
            qsa_stage_bf16: std::env::var_os("LILY_QSA_STAGE_BF16")
                .is_none_or(|v| v != "0"),
            draft_gate_force: std::env::var("LILY_DRAFT_GATE")
                .is_ok_and(|v| v == "force"),
            profile: std::env::var_os("LILY_PROFILE").is_some(),
        };
        #[cfg(target_os = "linux")]
        exec.configure_draft_depth(ctx);
        Ok(exec)
    }

    #[cfg(target_os = "linux")]
    fn configure_draft_depth(&mut self, ctx: &MetalContext) {
        if self.loop_sidecar.is_some() {
            self.default_drafts = 0;
            return;
        }
        let resident = ctx.matrix_units()
            && self.mtp.is_some()
            && self.expert_cache.is_none()
            && self.memory_limit.is_none()
            && self.kv_format() == KvFormat::Q8
            && self.verify_max_drafts == MAX_DRAFTS;
        if !resident {
            return;
        }
        let affine_expert_ok =
            |a: &QuantWeights| matches!(a.bits, 4 | 8) && a.group_size == 64;
        let affine = self.cfg.gguf_down_cols.is_none()
            && self.cfg.hc_count == 4
            && ((self.cfg.hidden_size == 2560 && self.layers.len() == 48)
                || (self.cfg.hidden_size == 2048 && self.layers.len() == 40))
            && self.draft_gate
            && !self.hc_unfused
            && self.layers.iter().all(|layer| {
                let f = &layer.ffn;
                [&f.expert_gate, &f.expert_up, &f.expert_down]
                    .iter()
                    .all(|w| w.affine().is_ok_and(affine_expert_ok))
            })
            && self
                .layers
                .iter()
                .flat_map(|l| [&l.attn_hc, &l.mlp_hc])
                .chain([&self.final_mixer])
                .all(|hc| {
                    hc.affine().is_some_and(|(d, u, i)| {
                        fused_read_supported(
                            d,
                            u,
                            i,
                            self.cfg.hidden_size,
                            self.cfg.hc_count,
                        ) && crate::kernels::hc::wide_up_weight_supported(
                            u,
                            self.cfg.hidden_size,
                        )
                    })
                });
        let resident_q8 = self.cfg.hidden_size == 2048
            && self.layers.len() == 40
            && self.layers.iter().all(|layer| {
                let f = &layer.ffn;
                [&f.expert_gate, &f.expert_up, &f.expert_down].iter().all(|w| {
                    w.gguf().is_some_and(|g| {
                        g.parts.len() == 1 && g.parts[0].ty == GgmlType::Q8_0
                    })
                })
            });
        if !resident_q8 && !affine {
            return;
        }
        if resident_q8 && self.dflash2.is_none() {
            self.default_drafts = 3;
        }
        if !(affine || self.wide_row_invariant) || !adaptive_depth_env() {
            return;
        }
        let wide = GEMV_MAX_ROWS_WIDE - 1;
        self.default_drafts = match &self.dflash2 {
            Some(df) if self.draft_gate => wide.min(df.config.max_drafts()),
            Some(_) => return,
            None => wide,
        };
        self.mtp_wide_row_invariant = true;
        self.spec_max_drafts = self.spec_max_drafts.max(self.default_drafts);
    }

    fn trunk_wide_row_invariant(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        layers: &[LayerW],
        final_mixer: &HcW,
        lm_head: &LinearWeights,
    ) -> bool {
        if !ctx.shader_int8()
            || cfg.hc_count > 4
            || std::env::var_os("LILY_QWEN_HC_UNFUSED").is_some()
        {
            return false;
        }
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let hc_ok = |hc: &HcW| -> bool {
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
        fn expert_one(w: &LinearWeights) -> Option<&QWeight> {
            match w.gguf() {
                Some(g) if g.parts.len() == 1 => Some(&g.parts[0]),
                _ => None,
            }
        }
        if !hc_ok(final_mixer) || !lin_ok(lm_head) {
            return false;
        }
        for layer in layers {
            if !hc_ok(&layer.attn_hc) || !hc_ok(&layer.mlp_hc) {
                return false;
            }
            if let Some(ple) = &layer.ple
                && (!lin_ok(&ple.key_proj) || !lin_ok(&ple.value_proj))
            {
                return false;
            }
            let mixer_ok = match &layer.mixer {
                MixerW::Gdn(g) => {
                    lin_ok(&g.in_proj_qkv)
                        && lin_ok(&g.in_proj_z)
                        && lin_ok(&g.in_proj_a)
                        && lin_ok(&g.in_proj_b)
                        && lin_ok(&g.out_proj)
                }
                MixerW::Attn(a) => {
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

    fn fit_context(
        &mut self,
        ctx: &MetalContext,
        limit: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let mtp = self.mtp.is_some();
        let df_ring_total = match &self.dflash2 {
            Some(df) => df
                .config
                .ring_bytes()?
                .checked_mul(1 + checkpoints as u64)
                .context("DFlash2 session ring bytes overflow")?,
            None => 0,
        };
        let peak = |exec: &Self, context: usize| -> Result<u64> {
            let capacity = (context + LOOKAHEAD).min(MAX_SEQ);
            Ok(compute_session_peak(
                &exec.cfg,
                mtp,
                exec.kv_format,
                capacity,
                checkpoints,
            )?
            .saturating_add(df_ring_total))
        };
        self.prefill_upfront = true;
        let measure = |exec: &Self, capacity: usize| -> Result<u64> {
            let before = ctx.current_allocated();
            let s = exec.new_scratch(ctx, capacity)?;
            let scratch = ctx.current_allocated().saturating_sub(before);
            drop(s);
            let ane = exec.ane_non_vulkan_bytes();
            Ok((before + scratch + ane) as u64)
        };
        let longest = |exec: &Self, allocated: u64| -> Result<usize> {
            compute_longest_context(
                &exec.cfg,
                mtp,
                exec.kv_format,
                exec.context_cap,
                limit.saturating_sub(allocated).saturating_sub(df_ring_total),
                checkpoints,
            )
        };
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
        if context > 32768 {
            allocated = measure(self, context)?;
            context = longest(self, allocated)?;
        }
        ensure!(
            context > 4096 || allocated + peak(self, context)? <= limit,
            "--memory-limit-gb {:.1} leaves {:.2} GB after {:.1} GB of weights and scratch: not even a 4096-token session fits",
            limit as f64 / (1u64 << 30) as f64,
            limit.saturating_sub(allocated) as f64 / 1e9,
            allocated as f64 / 1e9
        );
        self.context_cap = context;
        self.acquire_reserve = Some(peak(self, context)?);
        Ok(context)
    }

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

    pub(crate) fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_ref().map(|c| c.link().stats())
    }

    pub(crate) fn expert_cache_slots(&self) -> Option<usize> {
        self.expert_cache.as_ref().map(ExpertCache::n_slots)
    }

    #[allow(dead_code)]
    pub(crate) fn uses_single_session_expert_plan(&self) -> bool {
        self.expert_cache.is_some()
    }

    pub(crate) fn set_cache_position(&self, pos: Option<usize>) {
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(pos);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn planned_memory(&self) -> Option<u64> {
        self.planned_memory
    }

    #[allow(dead_code)]
    pub(crate) fn session_reserve(&self) -> Option<u64> {
        self.session_reserve
    }

    pub(crate) fn warm_storage(&self, lock: bool) -> Result<u64> {
        match self.ple_table() {
            Some(NgramTable::Paged(table)) => {
                Ok(table.preload(lock, &AtomicBool::new(false))?.resident)
            }
            _ => Ok(0),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    #[allow(dead_code)]
    pub(crate) fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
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

    pub(crate) fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    #[allow(dead_code)]
    pub(crate) fn set_kv_format(&mut self, format: KvFormat) {
        self.kv_format = format;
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
        Ok(())
    }

    fn ple_table(&self) -> Option<&NgramTable> {
        self.layers.iter().find_map(|l| l.ple.as_ref()).map(|p| &p.table)
    }

    #[allow(dead_code)]
    pub(crate) fn ngram_table_bytes(&self) -> Option<u64> {
        Some(match self.ple_table()? {
            NgramTable::Paged(table) => table.bytes(),
            NgramTable::Resident(t) => {
                (t.codes.byte_len() + t.scales.byte_len() + t.biases.byte_len()) as u64
            }
        })
    }

    #[allow(dead_code)]
    pub(crate) fn paged_table(&self) -> Option<Arc<PagedTable>> {
        match self.ple_table() {
            Some(NgramTable::Paged(table)) => Some(table.clone()),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn paged_storage_bytes(&self) -> usize {
        match self.ple_table() {
            Some(NgramTable::Paged(table)) => table.bytes() as usize,
            _ => 0,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.weight_buffers.iter().map(Rc::as_ref).collect()
    }

    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        self.weight_buffers.clone()
    }

    pub(crate) fn bytes_per_token(&self) -> usize {
        let cfg = &self.cfg;
        let attn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::FullAttention))
            .count()
            + usize::from(self.mtp.is_some());
        attn_layers
            * (2 * cfg.num_key_value_heads * self.kv_format.row_bytes(cfg.head_dim)
                + INDEXER_D * 2
                + INDEXER_D * 2 / cfg.indexer.compress_ratio)
    }

    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        let base = compute_session_bytes_for(
            &self.cfg,
            self.mtp.is_some(),
            self.kv_format,
            self.cached_states,
            capacity,
            checkpoints,
        )
        .unwrap_or(u64::MAX);
        let df_ring = self
            .dflash2
            .as_ref()
            .and_then(|df| df.config.ring_bytes().ok())
            .unwrap_or(0);
        base.saturating_add(df_ring.saturating_mul(1 + checkpoints as u64)) as usize
    }

    pub(crate) fn session_peak(&self, capacity: usize, checkpoints: usize) -> usize {
        let base = compute_session_peak(
            &self.cfg,
            self.mtp.is_some(),
            self.kv_format,
            capacity,
            checkpoints,
        )
        .unwrap_or(u64::MAX);
        let df_ring = self
            .dflash2
            .as_ref()
            .and_then(|df| df.config.ring_bytes().ok())
            .unwrap_or(0);
        base.saturating_add(df_ring.saturating_mul(1 + checkpoints as u64)) as usize
    }

    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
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
        if self.dflash2.is_some()
            || self.acquire_reserve.is_some()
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
        format!(
            "{};layers={};kv={}x{};indexer={}/{};mtp={}{kv_format}{cached_states}{};checkpoint={}",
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

    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Qwen4ExpGraphSnapshot> {
        let cfg = &self.cfg;
        let pos = checkpoint::read_position(r, MAX_SEQ)?;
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
        expect_layout_end(r, "Qwen4Exp graph snapshot")?;
        Ok(Qwen4ExpGraphSnapshot {
            pos,
            gdn_states,
            gdn_windows,
            ple,
            mtp_hidden,
            dflash2: None,
            hybrid_mtp_valid: true,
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
        let cfg = &self.cfg;
        let c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let heads = cfg.linear_num_value_heads;
        let ratio = cfg.indexer.compress_ratio;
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
        let mtp = match &self.mtp {
            Some(_) => Some(MtpState {
                layer: alloc_attn_caches(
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
            .dflash2
            .as_ref()
            .map(|df| DFlash2State::new(ctx, &df.config))
            .transpose()?;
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

    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen4ExpGraphScratch> {
        Qwen4ExpGraphScratch::new(ctx, self, capacity)
    }

    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen4ExpGraphBatchScratch> {
        Qwen4ExpGraphBatchScratch::new(ctx, self, capacity)
    }

    // --- n-gram staging / gather -------------------------------------------

    fn stage_ngram(
        &self,
        w: &PleW,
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

    fn stage_ngram_rows(
        &self,
        w: &PleW,
        p: &PleScratch,
        tokens: &[u32],
        hists: &[[u32; 2]],
    ) -> Result<()> {
        let hasher = self.hasher.as_ref().expect("PLE weights without hasher");
        let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
        for (&token, &hist) in tokens.iter().zip(hists) {
            hasher.ids(&[token], hist, &mut ids);
        }
        match &w.table {
            NgramTable::Resident(_) => p.ids.write_bytes(bytemuck::cast_slice(&ids)),
            NgramTable::Paged(table) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                stage.fill(table, &ids)
            }
        }
    }

    fn gather_ngram(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        rows: usize,
    ) -> Result<()> {
        let heads = self.cfg.ple.as_ref().expect("PLE config").ngram_heads();
        match &w.table {
            NgramTable::Resident(table) => {
                ple::ple_gather_quant(ctx, pass, table, &p.ids, heads, &p.emb)
            }
            NgramTable::Paged(_) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                if stage.is_gguf() {
                    let q = stage.as_qweight(rows * heads)?;
                    dequant_bf16(ctx, pass, &q, &p.emb)
                } else {
                    let staged = stage.as_table(rows * heads)?;
                    ple::ple_gather_quant(ctx, pass, &staged, &p.ids, heads, &p.emb)
                }
            }
        }
    }

    fn narrow_embed(&self) -> Result<&QWeight> {
        self.embed_tokens
            .gguf()
            .and_then(|g| g.parts.first())
            .ok_or_else(|| anyhow::anyhow!("a paged embedding without its narrow rows"))
    }

    fn embed_draft_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        ids: &Tensor,
        out: &Tensor,
    ) -> Result<()> {
        if self.embed_paged.is_none() {
            return embed_rows(ctx, pass, &self.embed_tokens, ids, out);
        }
        crate::kernels::qwen_gguf::embed_narrow_bf16(
            ctx,
            pass,
            self.narrow_embed()?,
            DRAFT_LOW_ROWS,
            DRAFT_SPECIAL_FROM,
            ids,
            out,
            ids.numel(),
        )
    }

    fn embed_draws_staged(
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
            DRAFT_LOW_ROWS,
            DRAFT_SPECIAL_FROM,
            draws,
            inputs,
            &ps.x,
            &ps.branch_out,
            ps.m,
        )?;
        pass.level_barrier(&[&ps.branch_out])?;
        copy_words(ctx, pass, &ps.branch_out, &ps.x)
    }

    fn stage_draft_rows(&self, s: &Qwen4ExpGraphScratch, ids: &[u32]) -> Result<()> {
        if let (Some(e), Some(ps)) = (&self.embed_paged, &s.prefill) {
            e.fill(ids, &ps.x)?;
        }
        Ok(())
    }

    /// Host-side preparation for the single-token decode step consuming
    /// `token` (stages PLE n-gram rows and advances the hash history, plus
    /// the token's row when the embedding table is paged).
    pub(crate) fn prepare_step_inputs(
        &self,
        state: &mut Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token: u32,
    ) -> Result<()> {
        check_tokens(&[token], self.cfg.vocab_size)?;
        if let (Some(pst), Some(p)) = (&mut state.ple, &scratch.ple) {
            let w = self
                .layers
                .iter()
                .find_map(|l| l.ple.as_deref())
                .expect("PLE state without weights");
            self.stage_ngram(w, p, &[token], pst.hist)?;
            pst.hist = NgramHasher::advance(pst.hist, &[token]);
        }
        if let (Some(e), Some(row)) = (&self.embed_paged, &scratch.embed_row) {
            e.fill(&[token], row)?;
        }
        Ok(())
    }

    /// Host-side PLE staging for a continuous batch of single-token rows.
    #[allow(dead_code)]
    pub(crate) fn stage_batch_inputs(
        &self,
        batch_scratch: &Qwen4ExpGraphBatchScratch,
        rows: &mut [BatchRow<'_, Qwen4ExpGraphState>],
    ) -> Result<()> {
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let (Some(w), Some(p)) = (ple_w, &batch_scratch.prefill.ple) {
            let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
            let hists = rows
                .iter()
                .map(|r| r.state.ple.as_ref().map(|pst| pst.hist))
                .collect::<Option<Vec<_>>>()
                .context("PLE weights without PLE state")?;
            let p_view = p.rows(rows.len())?;
            self.stage_ngram_rows(w, &p_view, &tokens, &hists)?;
        }
        for row in rows.iter_mut() {
            if let Some(pst) = &mut row.state.ple {
                pst.hist = NgramHasher::advance(pst.hist, &[row.token]);
            }
        }
        Ok(())
    }

    /// Host-side PLE staging for extracted `(state, token)` batch rows.
    pub(crate) fn stage_batch_runs(
        &self,
        batch_scratch: &Qwen4ExpGraphBatchScratch,
        rows: &mut [(&mut Qwen4ExpGraphState, u32)],
    ) -> Result<()> {
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let (Some(w), Some(p)) = (ple_w, &batch_scratch.prefill.ple) {
            let tokens: Vec<u32> = rows.iter().map(|&(_, tok)| tok).collect();
            let hists = rows
                .iter()
                .map(|(st, _)| st.ple.as_ref().map(|pst| pst.hist))
                .collect::<Option<Vec<_>>>()
                .context("PLE weights without PLE state")?;
            let p_view = p.rows(rows.len())?;
            self.stage_ngram_rows(w, &p_view, &tokens, &hists)?;
        }
        for (st, tok) in rows.iter_mut() {
            if let Some(pst) = &mut st.ple {
                pst.hist = NgramHasher::advance(pst.hist, &[*tok]);
            }
        }
        Ok(())
    }

    // --- HC helpers --------------------------------------------------------

    fn hc_read_fast_supported(
        &self,
        ctx: &MetalContext,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        prev_branch: Option<&Tensor>,
    ) -> bool {
        #[cfg(target_os = "linux")]
        {
            let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
            if let Some((down, up, inject)) = hc.gguf_parts()
                && !self.hc_unfused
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

    #[allow(clippy::too_many_arguments)]
    fn hc_read_decode_after(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        s: &Qwen4ExpGraphScratch,
        inject_branch: bool,
    ) -> Result<()> {
        let prev = if inject_branch { Some(&s.branch_out) } else { None };
        #[cfg(target_os = "linux")]
        if self.hc_read_fast_supported(ctx, hc, &s.hyper, &s.hc, prev)
            && let Some((down, up, inject)) = hc.gguf_parts()
        {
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
                self.cfg.hidden_size,
                self.cfg.hc_count,
                self.cfg.rms_norm_eps,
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
                self.cfg.hidden_size,
                self.cfg.hc_count,
            )?;
            pass.level_barrier(&[&s.hyper])?;
        }
        self.hc_read_one(ctx, pass, hc, &s.hyper, &s.hc, &s.dequant)
    }

    fn hc_read_one(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        dequant: &Tensor,
    ) -> Result<()> {
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let Some((down, up, inject)) =
            hc.affine().filter(|&(d, u, i)| fused_read_supported(d, u, i, h, g))
        else {
            if let Some((down, up, inject)) = hc.gguf_parts()
                && !self.hc_unfused
                && {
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
                hc_read_gguf(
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
                    self.cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    1,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            return self.hc_read_rows_with_inject(
                ctx, pass, hc, hyper, out, 1, dequant, None, false,
            );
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
            self.cfg.rms_norm_eps,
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
    fn hc_read_rows_with_inject(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        m: usize,
        dequant: &Tensor,
        prev_branch: Option<&Tensor>,
        verify: bool,
    ) -> Result<()> {
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        #[cfg(target_os = "linux")]
        if let Some((down, up, inject)) = hc.gguf_parts()
            && !self.hc_unfused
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
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        if let Some((down, up, inject)) = hc.gguf_parts()
            && !self.hc_unfused
            && {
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
                    GEMV_MAX_ROWS_WIDE
                } else {
                    GEMV_MAX_ROWS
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
            hc_read_gguf(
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
                self.cfg.rms_norm_eps,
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
            && m <= GEMV_MAX_ROWS_WIDE;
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
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms, &out.act])?;
            #[cfg(target_os = "linux")]
            if (wide && m > HC_FUSED_MAX_ROWS)
                || !self.hc_unfused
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
        let fused_inj_q8 = if m > GEMV_MAX_ROWS
            && ctx.max_workgroup_invocations() >= 256
            && self.hc_fuse_inj
            && h <= 2048
            && h.is_multiple_of(32)
            && (1..=4).contains(&g)
            && hyper.binding().1.is_multiple_of(4)
            && hc.norm.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(4))
            && let Some((_, _, Some(inject))) = hc.gguf_parts()
            && inject.ty == GgmlType::Q8_0
            && inject.rows == g
            && inject.cols == g * h
        {
            Some(inject)
        } else {
            None
        };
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
                    self.cfg.rms_norm_eps,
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
                    self.cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[&out.hn, &out.inj])?;
            }
            if let Some((down, _, _)) = hc.gguf_parts()
                && m > GEMV_MAX_ROWS
                && !ctx.matrix_units()
                && ctx.matrix8_bf16()
                && !self.hc_prefill_unfused
                && matches!(down.ty, GgmlType::Q8_0 | GgmlType::Bf16)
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
                self.cfg.rms_norm_eps,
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
                self.cfg.rms_norm_eps,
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
        if m > GEMV_MAX_ROWS
            && !ctx.matrix_units()
            && ctx.matrix8_bf16()
            && !self.hc_prefill_unfused
            && let Some((_, up, _)) = hc.gguf_parts()
            && matches!(up.ty, GgmlType::Q8_0 | GgmlType::Bf16)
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
        if m > GEMV_MAX_ROWS
            && ctx.matrix_units()
            && !self.hc_prefill_unfused
            && let Some((_, up, _)) = hc.gguf_parts()
            && g <= 4
            && h.is_multiple_of(64)
            && up.cols.is_multiple_of(16)
        {
            if up.ty == GgmlType::Bf16 && up.row_bytes == up.cols * 2 {
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            let elems = up.rows.saturating_mul(up.cols);
            if dequant.dtype() == DType::BF16 && dequant.numel() >= elems {
                let staged = dequant.view(0, &[up.rows, up.cols])?;
                dequant_bf16(ctx, pass, up, &staged)?;
                pass.level_barrier(&[&staged])?;
                let staged_w = QWeight::new(staged, GgmlType::Bf16, up.cols, up.rows)?;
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
    fn project_branch_out(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &LinearWeights,
        branch_out: &Tensor,
        dequant: Option<&Tensor>,
        m: usize,
        hc_inject: Option<HcInjectTarget<'_>>,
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
            if !self.hc_unfused
                && let Ok(aw) = w.affine()
                && skinny::gemm_skinny_quant_hc_inject_supported(aw, x, m, hc.g)
            {
                skinny::gemm_skinny_quant_hc_inject(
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

    // --- single-token decode -----------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn ple_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        pst: &PleState,
        conv_slot: usize,
        s: &Qwen4ExpGraphScratch,
    ) -> Result<()> {
        let ple = self.cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) =
            (self.cfg.hidden_size, self.cfg.hc_count, self.cfg.rms_norm_eps);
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
        w: &GdnW,
        s: &Qwen4ExpGraphScratch,
        gdn_state: &Tensor,
        conv_window: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        linear_gemv(ctx, pass, &w.in_proj, &s.hc.mixed, &s.gdn_in)?;
        pass.level_barrier(&[&s.gdn_in])?;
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
            self.cfg.linear_num_key_heads,
            self.cfg.rms_norm_eps,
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
                self.cfg.linear_num_key_heads,
                self.cfg.rms_norm_eps,
                self.gdn_gate,
            )?;
            pass.level_barrier(&[&s.gdn_gated, gdn_state])?;
        }
        self.project_branch_out(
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
        w: &AttnW,
        s: &Qwen4ExpGraphScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        pos: usize,
        rope_delta: i64,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let idx = &cfg.indexer;
        let len = pos + 1;
        ensure!(
            pos as i64 + rope_delta >= 0,
            "rotary position {pos} + {rope_delta} is negative"
        );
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
            sdpa_decode_split64_bf16_gated(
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
        self.project_branch_out(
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

    /// Encodes a single-token decode step reading the token id from GPU buffer
    /// `token_buf` and writing vocab-sized F32 logits into `out_logits`.
    /// Callers with a PLE layer must call [`Self::prepare_step_inputs`] first.
    /// Returns the open [`ComputePass`] so callers can append GPU sampling.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        self.encode_decode_pass_parked(ctx, state, scratch, token_buf, out_logits, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_decode_layer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        li: usize,
        park: &mut Option<u64>,
        mut pending_inject: bool,
        allow_defer_next: bool,
    ) -> Result<bool> {
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let conv_slot = state.conv_slot;
        let num_layers = self.layers.len();
        let layer = &self.layers[li];
        let lstate = &state.layers[li];

        if let (Some(ple_w), Some(ple_s), Some(pst)) =
            (&layer.ple, &scratch.ple, &state.ple)
        {
            if let Some(value) = park.take() {
                scratch.sync.encode_wait(pass, value)?;
            }
            if pending_inject {
                hc_inject_bf16(
                    ctx,
                    pass,
                    &scratch.hyper,
                    &scratch.branch_out,
                    &scratch.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&scratch.hyper])?;
                pending_inject = false;
            }
            self.ple_decode(ctx, pass, ple_w, ple_s, pst, conv_slot, scratch)?;
        }

        self.hc_read_decode_after(ctx, pass, &layer.attn_hc, scratch, pending_inject)?;
        pending_inject = false;
        let decode_hc =
            Some(HcInjectTarget { hyper: &scratch.hyper, inj: &scratch.hc.inj, g });
        let mixer_injected = match (&layer.mixer, lstate) {
            (MixerW::Gdn(w), LayerState::Gdn { state: gs, conv_windows }) => self
                .gdn_decode_branch(
                    ctx,
                    pass,
                    w,
                    scratch,
                    gs,
                    &conv_windows[conv_slot],
                    decode_hc,
                )?,
            (
                MixerW::Attn(w),
                LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
            ) => self.attn_decode_branch(
                ctx,
                pass,
                w,
                scratch,
                k_cache,
                v_cache,
                idx_keys,
                blk_keys,
                state.pos,
                state.rope_delta,
                decode_hc,
            )?,
            _ => bail!("layer/state kind mismatch at layer {li}"),
        };
        let defer_attn_inject = if mixer_injected {
            pass.level_barrier(&[&scratch.hyper])?;
            false
        } else {
            pass.level_barrier(&[&scratch.branch_out])?;
            let defer = self.hc_read_fast_supported(
                ctx,
                &layer.mlp_hc,
                &scratch.hyper,
                &scratch.hc,
                Some(&scratch.branch_out),
            );
            if !defer {
                hc_inject_bf16(
                    ctx,
                    pass,
                    &scratch.hyper,
                    &scratch.branch_out,
                    &scratch.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&scratch.hyper])?;
            }
            defer
        };

        self.hc_read_decode_after(
            ctx,
            pass,
            &layer.mlp_hc,
            scratch,
            defer_attn_inject,
        )?;
        let moe_injected = decode_moe(
            ctx,
            pass,
            &moe_dims(&self.cfg),
            &layer.ffn,
            &DecodeMoeIo {
                x: &scratch.hc.mixed,
                out: &scratch.branch_out,
                mlp_gu: &scratch.mlp_gu,
                mlp_gate: &scratch.mlp_gate,
                mlp_up: &scratch.mlp_up,
                mlp_act: &scratch.mlp_act,
                hc_inject: decode_hc,
            },
            &scratch.moe,
        )?;
        if moe_injected {
            pass.level_barrier(&[&scratch.hyper])?;
        } else {
            pass.level_barrier(&[&scratch.branch_out])?;
            let next_hc = if li + 1 < num_layers {
                self.layers[li + 1]
                    .ple
                    .is_none()
                    .then_some(&self.layers[li + 1].attn_hc)
            } else {
                Some(&self.final_mixer)
            };
            let defer_mlp = allow_defer_next
                && next_hc.is_some_and(|hc| {
                    self.hc_read_fast_supported(
                        ctx,
                        hc,
                        &scratch.hyper,
                        &scratch.hc,
                        Some(&scratch.branch_out),
                    )
                });
            if defer_mlp {
                pending_inject = true;
            } else {
                hc_inject_bf16(
                    ctx,
                    pass,
                    &scratch.hyper,
                    &scratch.branch_out,
                    &scratch.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&scratch.hyper])?;
            }
        }
        Ok(pending_inject)
    }

    /// [`Self::encode_decode_pass`] with optional parked-step [`StepSync`] wait
    /// encoded immediately before the first host-staged PLE n-gram gather.
    pub(crate) fn encode_decode_pass_parked<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
        mut park: Option<u64>,
    ) -> Result<ComputePass<'c>> {
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32
                && out_logits.numel() >= self.cfg.vocab_size,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab_size
        );
        self.set_cache_position(Some(state.pos));
        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph decode");
        #[cfg(target_os = "linux")]
        pass.set_short();
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let conv_slot = state.conv_slot;

        let ids = token_buf.view(0, &[1])?;
        match &scratch.embed_row {
            Some(row) => {
                if let Some(value) = park.take() {
                    scratch.sync.encode_wait(&pass, value)?;
                }
                copy_words(ctx, &pass, row, &scratch.x)?;
            }
            None => embed_rows(ctx, &pass, &self.embed_tokens, &ids, &scratch.x)?,
        }
        pass.level_barrier(&[&scratch.x])?;
        hc_broadcast_bf16(ctx, &pass, &scratch.x, &scratch.hyper, h, g)?;
        pass.level_barrier(&[&scratch.hyper])?;

        let mut pending_inject = false;
        let num_layers = self.layers.len();
        if let Some(sidecar) =
            self.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let ld = scratch.loop_decode.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_decode scratch missing for looped decode")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = self.cfg.indexer.compress_ratio;
            for lid in 0..cs {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    scratch,
                    lid,
                    &mut park,
                    pending_inject,
                    lid + 1 < cs,
                )?;
            }
            copy_words(ctx, &pass, &scratch.hyper, &ld.anchor_h)?;
            pass.level_barrier(&[&ld.anchor_h, &scratch.hyper])?;
            sidecar.snapshot_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;

            for lid in cs..ce {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    scratch,
                    lid,
                    &mut park,
                    pending_inject,
                    lid + 1 < ce,
                )?;
            }
            sidecar.barrier_core_state(&pass, &state.layers, conv_slot, true)?;
            sidecar.snapshot_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            copy_words(ctx, &pass, &scratch.hyper, &ld.s_prev)?;
            if sidecar.adaptive {
                copy_words(ctx, &pass, &scratch.hyper, &ld.out_h)?;
                loop_hc_syndrome(ctx, &pass, &scratch.hyper, &ld.syn1, 1, h, g)?;
                pass.level_barrier(&[&ld.s_prev, &ld.out_h, &ld.syn1, &scratch.hyper])?;
            } else {
                pass.level_barrier(&[&ld.s_prev, &scratch.hyper])?;
            }

            let extra = sidecar.num_passes - 1;
            let work = ld.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &ld.anchor_h,
                    &ld.s_prev,
                    &scratch.hyper,
                    &work,
                    1,
                    false,
                )?;
                for lid in cs..ce {
                    if sidecar.has_mixer(lid) {
                        sidecar.apply_mixer(
                            ctx,
                            &pass,
                            pass_idx,
                            lid,
                            &scratch.hyper,
                            &ld.s_prev,
                            &work,
                            1,
                            false,
                        )?;
                    }
                    let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                    pending_inject = self.encode_decode_layer(
                        ctx,
                        &pass,
                        state,
                        scratch,
                        lid,
                        &mut None,
                        pending_inject,
                        allow_defer,
                    )?;
                }
                sidecar.barrier_core_state(&pass, &state.layers, conv_slot, true)?;
                if sidecar.adaptive {
                    if pass_idx == 0 {
                        copy_words(ctx, &pass, &scratch.hyper, &ld.s_prev)?;
                        loop_hc_syndrome(ctx, &pass, &scratch.hyper, &ld.syn2, 1, h, g)?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ld.out_h,
                            &scratch.hyper,
                            &ld.syn1,
                            &ld.syn1,
                            1,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &ld.s_prev,
                            &ld.syn2,
                            &ld.out_h,
                            &scratch.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            &pass,
                            &scratch.hyper,
                            &ld.out_h,
                            &ld.syn1,
                            &ld.syn2,
                            1,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[&scratch.hyper, &ld.out_h])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, &pass, &scratch.hyper, &ld.s_prev)?;
                    pass.level_barrier(&[&ld.s_prev, &scratch.hyper])?;
                }
            }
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
                pending_inject = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    scratch,
                    lid,
                    &mut park,
                    pending_inject,
                    true,
                )?;
            }
        } else {
            for li in 0..num_layers {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    scratch,
                    li,
                    &mut park,
                    pending_inject,
                    true,
                )?;
            }
        }

        self.hc_read_decode_after(
            ctx,
            &pass,
            &self.final_mixer,
            scratch,
            pending_inject,
        )?;
        let out_view = out_logits.view(0, &[self.cfg.vocab_size])?;
        linear_gemv(ctx, &pass, &self.lm_head, &scratch.hc.mixed, &out_view)?;
        pass.level_barrier(&[out_logits])?;
        Ok(pass)
    }

    /// True early-exit adaptive decode step for `Adaptive-Looped-Qwen4`
    /// (`adaptive && T == 3`): stops after Pass 1 (`syn1 <= tau_p1`, skipping
    /// both extra passes and Pass-1 cache snapshots) or Pass 2 (`syn2 <= tau_p2`,
    /// skipping Pass 3).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_adaptive_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphBatchScratch,
        slot_in: usize,
        slot_out: usize,
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        let Some(sidecar) = self
            .loop_sidecar
            .as_deref()
            .filter(|sc| sc.uses_adaptive_decode())
        else {
            return Ok(None);
        };
        ensure!(state.spec.is_none(), "decode step during a pending speculative step");
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        let core = &scratch.core;
        let s = &scratch.scratch;
        let ld = s.loop_decode.as_ref().ok_or_else(|| {
            anyhow::anyhow!("loop_decode scratch missing for adaptive decode")
        })?;

        self.prepare_step_inputs(state, s, token)?;
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
        let num_layers = self.layers.len();
        let conv_slot = state.conv_slot;
        let ratio = cfg.indexer.compress_ratio;
        let work = ld.work_bufs();
        self.set_cache_position(Some(state.pos));

        let encode_head = |pass: &ComputePass<'_>, pending: bool| -> Result<()> {
            self.hc_read_decode_after(ctx, pass, &self.final_mixer, s, pending)?;
            linear_gemv(ctx, pass, &self.lm_head, &s.hc.mixed, &core.logits)?;
            pass.level_barrier(&[&core.logits])?;
            let out = core.next_token.view(slot_out, &[1])?;
            sample_f32(
                ctx,
                pass,
                &core.logits,
                &core.sampler,
                draw.params,
                draw.step,
                &out,
            )?;
            pass.level_barrier(&[&core.next_token])?;
            s.sync.signal_done(pass)
        };

        // Pass A: embed + pre-core + core Pass 0 + syndrome 1.
        {
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-p1");
            let ids = core.next_token.view(slot_in, &[1])?;
            match &s.embed_row {
                Some(row) => copy_words(ctx, &pass, row, &s.x)?,
                None => embed_rows(ctx, &pass, &self.embed_tokens, &ids, &s.x)?,
            }
            pass.level_barrier(&[&s.x])?;
            hc_broadcast_bf16(ctx, &pass, &s.x, &s.hyper, h, g)?;
            pass.level_barrier(&[&s.hyper])?;
            let mut pending = false;
            for lid in 0..cs {
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    &mut None,
                    pending,
                    lid + 1 < cs,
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
                    &mut None,
                    pending,
                    lid + 1 < ce,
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
                    ctx, &pass, state, s, lid, &mut None, pending, true,
                )?;
            }
            encode_head(&pass, pending)?;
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
                    &mut None,
                    pending,
                    allow_defer,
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
                    ctx, &pass, state, s, lid, &mut None, pending, true,
                )?;
            }
            encode_head(&pass, pending)?;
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
                &mut None,
                pending,
                allow_defer,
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
        let mut pending = false;
        for lid in ce..num_layers {
            pending = self.encode_decode_layer(
                ctx, &pass, state, s, lid, &mut None, pending, true,
            )?;
        }
        encode_head(&pass, pending)?;
        let committed = pass.end()?.commit()?;
        state.advance(1);
        Ok(Some(committed))
    }

    /// Encodes and commits a single-token decode step reading from `token_buf`
    /// and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, scratch, token_buf, out_logits)?.commit()
    }

    /// Synchronous single-token decode step for `token`, advancing `state.pos`
    /// and returning vocab-sized F32 logits.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        let core = &scratch.core;
        let scratch = &mut scratch.scratch;
        check_tokens(&[token], self.cfg.vocab_size)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        core.next_token
            .view(0, &[1])?
            .write_bytes(bytemuck::cast_slice(&[token]))?;
        self.prepare_step_inputs(state, scratch, token)?;
        let token_buf = core.next_token.view(0, &[1])?;
        let pending =
            self.encode_decode_step(ctx, state, scratch, &token_buf, &core.logits)?;
        pending.wait_polled()?;
        state.pos += 1;
        core.logits.to_f32()
    }

    // --- prefill -----------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn ple_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        conv_in: &Tensor,
        conv_out: &Tensor,
        hyper: &Tensor,
        dequant: &Tensor,
        m: usize,
        conv_capture: Option<&Tensor>,
    ) -> Result<()> {
        let ple = self.cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) =
            (self.cfg.hidden_size, self.cfg.hc_count, self.cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, m)?;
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
        project_mat(ctx, pass, &p.emb, &w.key_proj, &p.key, dequant)?;
        project_mat(ctx, pass, &p.emb, &w.value_proj, &p.value, dequant)?;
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
    fn gdn_batched_core(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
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
        w: &GdnW,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        capture: Option<&Capture>,
    ) -> Result<()> {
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
            self.cfg.linear_num_key_heads,
            rollback,
            capture.map(|c| &c.conv_in),
            capture.is_some(),
            self.cfg.rms_norm_eps,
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
            self.cfg.linear_num_key_heads,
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
            self.cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        pass.level_barrier(&[&ps.gdn_gated])
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_batched_core_with_mid_step<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        w: &GdnW,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        on_after_mid: impl FnOnce(ComputePass<'a>) -> Result<ComputePass<'a>>,
    ) -> Result<ComputePass<'a>> {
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
            self.cfg.linear_num_key_heads,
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
            self.cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        pass.level_barrier(&[&ps.gdn_gated])?;
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_prefill_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        ps: &PrefillScratch,
        dequant: &Tensor,
        gdn_state: &Tensor,
        conv_windows: &[Tensor; 2],
        conv_slot: usize,
        capture: Option<&Capture>,
        hc_inject: Option<HcInjectTarget<'_>>,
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
            dequant,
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
        self.project_branch_out(
            ctx,
            pass,
            &ps.gdn_gated,
            &w.out_proj,
            &ps.branch_out,
            Some(dequant),
            ps.m,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_batched_theta(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        dequant: &Tensor,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let grouped = gguf_project_sets(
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
                dequant,
            )?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                dequant,
            )?;
        }
        pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;
        self.attn_batched_core(
            ctx, pass, w, ps, k_cache, v_cache, idx_keys, blk_keys, at, theta, rope,
        )?;
        self.project_branch_out(
            ctx,
            pass,
            &ps.attn_gated,
            &w.o_proj,
            &ps.branch_out,
            Some(dequant),
            ps.m,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_batched_core(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
    ) -> Result<()> {
        let cfg = &self.cfg;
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
            && self.fused_qk_rows;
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
                    bail!("a GPU-supplied position needs its block words")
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
                    bail!("a GPU-supplied position needs its block words")
                }
            }
            pass.level_barrier(&[&ps.q, &ps.k_new, blk_keys])?;
            rope_neox(ctx, pass, &ps.q, nq, rot, pos, theta, rope)?;
            scatter_kv(ctx, pass, k_cache, &ps.k_new, pos)?;
            scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
            pass.level_barrier(&[&ps.q, &k_cache.values, &v_cache.values])?;
        }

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

        // With a gated dense prefix on a verify pass, at most MAX_DRAFTS sparse
        // rows remain and must use Split so they are gated in place too.
        const { assert!(MAX_DRAFTS < qsa::QSA_QUERY_MIN_ROWS) };
        let dense_rows = idx.dense_limit().saturating_sub(pos.max).min(m);
        #[cfg(target_os = "linux")]
        let dense_gated = if ps.verify
            && ctx.matrix_units()
            && dense_rows > 0
            && k_cache.scales.is_some()
            && hd == 256
            && ctx.max_workgroup_invocations() >= 256
            && pos.max + dense_rows < GQA_FOLD_MIN_CONTEXT
            && let Arg::Const(base) = pos.arg
        {
            sdpa_verify_q8_gated(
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
            if !try_dense_split_q8(&ps.q, &ps.attn_o)? {
                let (k_dense, v_dense) = dense_kv(pos.max + m)?;
                dense_attn(&ps.q, k_dense, v_dense, &ps.attn_o)?;
            }
        } else {
            let sparse_rows = m.saturating_sub(dense_rows);
            let will_use_query = sparse_rows > 0
                && matches!(
                    ps.qsa.route.for_rows(sparse_rows.min(ps.qsa.n_sel.numel())),
                    SparseAttnRoute::Query
                );
            let stage_sparse_bf16 = cfg!(target_os = "linux")
                && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                && will_use_query
                && ps
                    .kv_staging
                    .as_ref()
                    .is_some_and(|[ks, _]| pos.max + m <= ks.shape()[1])
                && self.qsa_stage_bf16;
            let staged_kv =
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

    // --- MTP draft head ----------------------------------------------------

    fn mtp_theta(&self) -> f32 {
        let cfg = &self.cfg;
        cfg.mtp.map_or(cfg.rope_parameters.rope_theta, |m| m.rope_theta)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_input<'p>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        hidden: &Tensor,
        ids: &Tensor,
        s: &Qwen4ExpGraphScratch,
        ps: &'p PrefillScratch,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<&'p Tensor> {
        let cfg = &self.cfg;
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

    #[allow(clippy::too_many_arguments)]
    fn mtp_block(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        mst: &MtpState,
        hidden: &Tensor,
        ids: &Tensor,
        pos0: AttnPos<'_>,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let hyper =
            self.mtp_input(ctx, pass, mtp, hidden, ids, s, ps, overrides, x_staged)?;
        let theta = self.mtp_theta();

        let MixerW::Attn(w) = &mtp.layer.mixer else {
            bail!("draft head block is not attention")
        };
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = &mst.layer
        else {
            bail!("draft head state is not attention")
        };
        self.hc_read_rows_with_inject(
            ctx,
            pass,
            &mtp.layer.attn_hc,
            hyper,
            &ps.hc,
            ps.m,
            &s.dequant,
            None,
            ps.verify,
        )?;
        let mtp_fuse = ps.m <= GEMV_MAX_ROWS_WIDE;
        let mtp_hc = mtp_fuse.then_some(HcInjectTarget { hyper, inj: &ps.hc.inj, g });
        let attn_injected = self.attn_batched_theta(
            ctx, pass, w, &s.dequant, ps, k_cache, v_cache, idx_keys, blk_keys, pos0,
            theta, rope, mtp_hc,
        )?;
        if attn_injected {
            pass.level_barrier(&[hyper])?;
            self.hc_read_rows_with_inject(
                ctx,
                pass,
                &mtp.layer.mlp_hc,
                hyper,
                &ps.hc,
                ps.m,
                &s.dequant,
                None,
                ps.verify,
            )?;
        } else {
            pass.level_barrier(&[&ps.branch_out])?;
            self.hc_read_rows_with_inject(
                ctx,
                pass,
                &mtp.layer.mlp_hc,
                hyper,
                &ps.hc,
                ps.m,
                &s.dequant,
                Some(&ps.branch_out),
                ps.verify,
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

    #[allow(clippy::too_many_arguments)]
    fn attn_cache_writes(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        layer: &LayerState,
        pos: usize,
        rope: Rope<'_>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let m = ps.m;
        let idx = &cfg.indexer;
        let theta = self.mtp_theta();
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = layer else {
            bail!("draft head state is not attention")
        };

        let grouped = gguf_project_sets(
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

    #[allow(clippy::too_many_arguments)]
    fn mtp_block_caches(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        mst: &MtpState,
        hidden: &Tensor,
        ids: &Tensor,
        pos0: usize,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<()> {
        let hyper =
            self.mtp_input(ctx, pass, mtp, hidden, ids, s, ps, overrides, x_staged)?;
        let MixerW::Attn(w) = &mtp.layer.mixer else {
            bail!("draft head block is not attention")
        };
        self.hc_read_rows_with_inject(
            ctx,
            pass,
            &mtp.layer.attn_hc,
            hyper,
            &ps.hc,
            ps.m,
            &s.dequant,
            None,
            ps.verify,
        )?;
        self.attn_cache_writes(ctx, pass, w, s, ps, &mst.layer, pos0, rope)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_catch_up(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        mst: &MtpState,
        pos: usize,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        images: &[ImageEmbeds<'_>],
    ) -> Result<()> {
        let wide = self.cfg.hc_width();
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
                row_overrides(images, first_token, rows, self.cfg.hidden_size)?;
            pass.level_barrier(&[hidden_in])?;
            let ps_rows = ps.rows(rows)?;
            let hidden = hidden_in.view(0, &[rows, wide])?;
            let x_staged = self.embed_paged.is_some();
            if x_staged && pos == 0 {
                let h = self.cfg.hidden_size;
                let shifted = ps.branch_out.view(0, &[rows, h])?;
                copy_words(ctx, pass, &ps.x.view(h, &[rows, h])?, &shifted)?;
                pass.level_barrier(&[&shifted])?;
                copy_words(ctx, pass, &shifted, &ps_rows.x)?;
            }
            self.mtp_block_caches(
                ctx,
                pass,
                mtp,
                mst,
                &hidden,
                &ids,
                pos0,
                s,
                &ps_rows,
                rope,
                &overrides,
                x_staged,
            )?;
        }
        copy_words(ctx, pass, &ps.hyper.view((m - 1) * wide, &[wide])?, &mst.hidden)?;
        pass.level_barrier(&[&mst.hidden])
    }

    /// Encodes a batched trunk pass (prefill or speculative verify) without
    /// committing. Returns the [`EncodedPass`] with `s.sync.signal_done`
    /// already recorded.
    fn encode_batch<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps: &PrefillScratch,
        mode: BatchMode<'_>,
    ) -> Result<EncodedPass<'a>> {
        let m = ps.m;
        let pass = begin_batched(ctx, m)?;
        ensure!(state.pos + m <= state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pos = state.pos;
        let conv_slot = state.conv_slot;
        let verify = matches!(mode, BatchMode::Verify { .. });
        pass.set_label(if verify { "verify" } else { "qwen4exp graph prefill" });
        self.set_cache_position(verify.then_some(pos));
        if !verify && m > GATED_PREFILL_ROWS && self.expert_cache.is_some() {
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
        let rope = match vision {
            Some(v) => v.rope(),
            None => Rope::Delta(state.rope_delta),
        };

        if self.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.embed_tokens, &ps.ids, &ps.x)?;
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

        let mut gdn_index = 0usize;
        let mut gdn_idx_of = Vec::with_capacity(self.layers.len());
        for lstate in &state.layers {
            if matches!(lstate, LayerState::Gdn { .. }) {
                gdn_idx_of.push(Some(gdn_index));
                gdn_index += 1;
            } else {
                gdn_idx_of.push(None);
            }
        }
        let dflash2_aux = match (&self.dflash2, &s.dflash2, mode) {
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

        let fuse_epilogue = m <= GEMV_MAX_ROWS_WIDE;
        let mut pending_inject = false;
        let num_layers = self.layers.len();
        let run_batch_layer = |li: usize,
                               capture_gdn: Option<usize>,
                               record_capture: bool,
                               mut pending_inject: bool,
                               allow_defer_next: bool|
         -> Result<bool> {
            let layer = &self.layers[li];
            let lstate = &state.layers[li];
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
                    (Some(sp), LayerState::Attn { .. }, _) => {
                        let conv_in = if !sp.conv_in.is_empty() {
                            prefix_rows(&sp.conv_in[0], 0)?
                        } else {
                            sp.ctrl.view(0, &[0])?
                        };
                        Some(Capture {
                            mid: None,
                            #[cfg(target_os = "linux")]
                            state_before: None,
                            conv_in,
                            ple_conv_in: sp
                                .ple_conv_in
                                .as_ref()
                                .map(|t| prefix_rows(t, m))
                                .transpose()?,
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };

            if let (Some(w), Some(p), Some(pst)) = (&layer.ple, &ps.ple, &state.ple) {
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
                    ctx,
                    &pass,
                    w,
                    p,
                    &pst.conv_windows[conv_slot],
                    &pst.conv_windows[1 - conv_slot],
                    &ps.hyper,
                    &s.dequant,
                    m,
                    capture.as_ref().and_then(|c| c.ple_conv_in.as_ref()),
                )?;
            }

            let prev = if pending_inject { Some(&ps.branch_out) } else { None };
            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                &s.dequant,
                prev,
                ps.verify,
            )?;
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) = df.config.tap_index_at_layer_entry(li)
            {
                pack_aux_bf16(
                    ctx,
                    &pass,
                    &ps.hc.mixed,
                    dst_aux,
                    h,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
            }

            let mixer_hc = fuse_epilogue.then_some(HcInjectTarget {
                hyper: &ps.hyper,
                inj: &ps.hc.inj,
                g,
            });
            let mixer_injected = match (&layer.mixer, lstate) {
                (MixerW::Gdn(w), LayerState::Gdn { state: gs, conv_windows }) => self
                    .gdn_prefill_branch(
                    ctx,
                    &pass,
                    w,
                    ps,
                    &s.dequant,
                    gs,
                    conv_windows,
                    conv_slot,
                    capture.as_ref(),
                    mixer_hc,
                )?,
                (
                    MixerW::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => self.attn_batched_theta(
                    ctx,
                    &pass,
                    w,
                    &s.dequant,
                    ps,
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    AttnPos::host(pos),
                    cfg.rope_parameters.rope_theta,
                    rope,
                    mixer_hc,
                )?,
                _ => bail!("layer/state kind mismatch at layer {li}"),
            };
            if mixer_injected {
                pass.level_barrier(&[&ps.hyper])?;
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &s.dequant,
                    None,
                    ps.verify,
                )?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &s.dequant,
                    Some(&ps.branch_out),
                    ps.verify,
                )?;
            }

            let moe_hc = fuse_epilogue.then_some(HcInjectTarget {
                hyper: &ps.hyper,
                inj: &ps.hc.inj,
                g,
            });
            let moe_injected = prefill_moe(
                ctx,
                &pass,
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
                self.dflash2.as_ref().and_then(|df| {
                    df.config.tap_index_at_layer_exit(li).map(|tap| (df, aux, tap))
                })
            });
            if moe_injected {
                pass.level_barrier(&[&ps.hyper])?;
                if let Some((df, (dst_aux, skip, count), tap)) = hc_mean_tap {
                    pack_aux_hc_mean_bf16(
                        ctx,
                        &pass,
                        &ps.hyper,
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
                pending_inject = false;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                let defer = allow_defer_next
                    && li + 1 < num_layers
                    && self.layers[li + 1].ple.is_none()
                    && hc_mean_tap.is_none();
                if !defer {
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
                    if let Some((df, (dst_aux, skip, count), tap)) = hc_mean_tap {
                        pack_aux_hc_mean_bf16(
                            ctx,
                            &pass,
                            &ps.hyper,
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
                pending_inject = defer;
            }
            Ok(pending_inject)
        };

        if let Some(sidecar) =
            self.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let lp = ps.loop_prefill.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_prefill scratch missing for looped batch")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;
            for (lid, &gdn_i) in gdn_idx_of[..cs].iter().enumerate() {
                pending_inject =
                    run_batch_layer(lid, gdn_i, true, pending_inject, lid + 1 < cs)?;
            }
            copy_words(ctx, &pass, &ps.hyper, &lp.anchor_h)?;
            pass.level_barrier(&[&lp.anchor_h, &ps.hyper])?;
            sidecar.snapshot_pre_prefill(ctx, &pass, &state.layers, lp)?;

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
            BatchMode::Prefill { logits, draw, vision, dflash2_tail } => {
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
                }
                if logits == Logits::Last || draw.is_some() {
                    gather_row_bf16(ctx, &pass, &ps.hyper, &s.hyper, m - 1)?;
                    pass.level_barrier(&[&s.hyper])?;
                    self.hc_read_decode_after(ctx, &pass, &self.final_mixer, s, false)?;
                    linear_gemv(ctx, &pass, &self.lm_head, &s.hc.mixed, &core.logits)?;
                    pass.level_barrier(&[&core.logits])?;
                    if let Some(draw) = draw {
                        let out = core.next_token.view(0, &[1])?;
                        sample_f32(
                            ctx,
                            &pass,
                            &core.logits,
                            &core.sampler,
                            draw.params,
                            draw.step,
                            &out,
                        )?;
                        pass.level_barrier(&[&core.next_token])?;
                    }
                }
                if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
                    let images = vision.map_or(&[][..], |v| v.images);
                    self.mtp_catch_up(ctx, &pass, mtp, mst, pos, s, ps, rope, images)?;
                }
                if dflash2_tail > 0
                    && let (Some(df), Some(dst), Some(dsc)) =
                        (&self.dflash2, &state.dflash2, &s.dflash2)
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
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &self.final_mixer,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &s.dequant,
                    None,
                    ps.verify,
                )?;
                let logits = prefix_rows(&sp.logits, m)?;
                project_mat(
                    ctx,
                    &pass,
                    &ps.hc.mixed,
                    &self.lm_head,
                    &logits,
                    &s.dequant,
                )?;
                pass.level_barrier(&[&logits])?;
                VerifySampling {
                    logits: &logits,
                    tokens: &ps.ids,
                    draws: &sp.verify_tokens,
                    sampler: &core.sampler,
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

    /// Projects every row of `ps.hyper` into vocab-sized F32 logits in chunks
    /// of `LOGITS_ALL_CHUNK`, appending them into `out`.
    fn project_all_logits(
        &self,
        ctx: &MetalContext,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        buf: &Tensor,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let vocab = self.cfg.vocab_size;
        let wide = self.cfg.hc_width();
        let m = ps.m;
        for r0 in (0..m).step_by(LOGITS_ALL_CHUNK) {
            let rc = LOGITS_ALL_CHUNK.min(m - r0);
            let pass = begin_batched(ctx, rc)?;
            pass.set_label("qwen4exp graph logits_all");
            let hyper_sl = ps.hyper.view(r0 * wide, &[rc, wide])?;
            let hc_sl = ps.hc.rows(rc)?;
            let out_sl = buf.view(0, &[rc, vocab])?;
            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &self.final_mixer,
                &hyper_sl,
                &hc_sl,
                rc,
                &s.dequant,
                None,
                false,
            )?;
            project_mat(ctx, &pass, &hc_sl.mixed, &self.lm_head, &out_sl, &s.dequant)?;
            pass.level_barrier(&[&out_sl])?;
            pass.end()?.commit()?.wait_polled()?;
            out.extend_from_slice(&out_sl.to_f32()?);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps: &PrefillScratch,
        logits: Logits,
        draw: Option<Draw<'_>>,
        vision: Option<&PrefillVision<'_>>,
        dflash2_tail: usize,
        ane: &Qwen4AnePrefill,
    ) -> Result<()> {
        let m = ps.m;
        ensure!(state.pos + m <= state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pos = state.pos;
        let conv_slot = state.conv_slot;
        let rope = match vision {
            Some(v) => v.rope(),
            None => Rope::Delta(state.rope_delta),
        };

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = begin_batched(ctx, m)?;
        pass.set_label("qwen4exp graph prefill ane");

        if self.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.embed_tokens, &ps.ids, &ps.x)?;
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

        let mut pending_inject = false;
        let num_layers = self.layers.len();
        for (li, (layer, lstate)) in self.layers.iter().zip(&state.layers).enumerate() {
            if let (Some(w), Some(p), Some(pst)) = (&layer.ple, &ps.ple, &state.ple) {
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
                    ctx,
                    &pass,
                    w,
                    p,
                    &pst.conv_windows[conv_slot],
                    &pst.conv_windows[1 - conv_slot],
                    &ps.hyper,
                    &s.dequant,
                    m,
                    None,
                )?;
            }

            let prev = if pending_inject { Some(&ps.branch_out) } else { None };
            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                &s.dequant,
                prev,
                false,
            )?;
            if dflash2_tail > 0
                && let (Some(df), Some(dsc)) = (&self.dflash2, &s.dflash2)
                && let Some(tap) = df.config.tap_index_at_layer_entry(li)
            {
                let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                let skip = m - tail;
                pack_aux_bf16(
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
                (MixerW::Gdn(w), LayerState::Gdn { state: gdn_st, conv_windows }) => {
                    if ane.has_mixer_in(li) {
                        let qkv_w = cfg.gdn_conv_channels();
                        let z_w =
                            cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                        pass = ane.run_mixer_in(
                            ctx,
                            pass,
                            &mut ring,
                            |c| begin_batched(c, m),
                            li,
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
                    if ane.has_mixer_out(li) {
                        let gdn_inner =
                            cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                        pass = ane.run_mixer_out(
                            ctx,
                            pass,
                            &mut ring,
                            |c| begin_batched(c, m),
                            li,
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
                    MixerW::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    if ane.has_mixer_in(li) {
                        let qg_w = 2 * cfg.num_attention_heads * cfg.head_dim;
                        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
                        pass = ane.run_mixer_in(
                            ctx,
                            pass,
                            &mut ring,
                            |c| begin_batched(c, m),
                            li,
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
                        let grouped = gguf_project_sets(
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
                    if ane.has_mixer_out(li) {
                        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
                        pass = ane.run_mixer_out(
                            ctx,
                            pass,
                            &mut ring,
                            |c| begin_batched(c, m),
                            li,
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
                _ => bail!("layer/state kind mismatch at layer {li}"),
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                &ps.hc,
                m,
                &s.dequant,
                Some(&ps.branch_out),
                false,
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
            if ane.has_shared_ffn(li) && layer.ffn.expert_gate.gguf().is_some() {
                let (next_pass, shared_state) = ane.kick_shared_ffn(
                    ctx,
                    pass,
                    &mut ring,
                    |c| begin_batched(c, m),
                    li,
                    &ps.hc.mixed,
                    m,
                )?;
                let shared_state_cell = std::cell::RefCell::new(shared_state);
                let ring_cell = std::cell::RefCell::new(&mut ring);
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
                            |c| begin_batched(c, m),
                            li,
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
                            |c| begin_batched(c, m),
                            li,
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

            let hc_mean_tap = (dflash2_tail > 0)
                .then(|| {
                    self.dflash2
                        .as_ref()
                        .and_then(|df| df.config.tap_index_at_layer_exit(li))
                })
                .flatten();
            let defer = li + 1 < num_layers
                && self.layers[li + 1].ple.is_none()
                && hc_mean_tap.is_none();
            if defer {
                pending_inject = true;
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
                    (hc_mean_tap, &self.dflash2, &s.dflash2)
                {
                    let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                    let skip = m - tail;
                    pack_aux_hc_mean_bf16(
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
                pending_inject = false;
            }
        }

        if pending_inject {
            hc_inject_bf16(ctx, &pass, &ps.hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
            pass.level_barrier(&[&ps.hyper])?;
        }
        if logits == Logits::Last || draw.is_some() {
            gather_row_bf16(ctx, &pass, &ps.hyper, &s.hyper, m - 1)?;
            pass.level_barrier(&[&s.hyper])?;
            self.hc_read_decode_after(ctx, &pass, &self.final_mixer, s, false)?;
            linear_gemv(ctx, &pass, &self.lm_head, &s.hc.mixed, &core.logits)?;
            pass.level_barrier(&[&core.logits])?;
            if let Some(draw) = draw {
                let out = core.next_token.view(0, &[1])?;
                sample_f32(
                    ctx,
                    &pass,
                    &core.logits,
                    &core.sampler,
                    draw.params,
                    draw.step,
                    &out,
                )?;
                pass.level_barrier(&[&core.next_token])?;
            }
        }
        if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
            let images = vision.map_or(&[][..], |v| v.images);
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos, s, ps, rope, images)?;
        }
        if dflash2_tail > 0
            && let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &s.dflash2)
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
        ring.drain()?;
        s.sync.signal_done(&pass)?;
        pass.commit_wait()?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_ane_pipelined<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps_a: &PrefillScratch,
        ps_b: &PrefillScratch,
        pipe: &PrefillPipelineScratch,
        logits_last: bool,
        ane: &Qwen4AnePrefill,
    ) -> Result<()> {
        let (m_a, m_b) = (ps_a.m, ps_b.m);
        let m_max = m_a.max(m_b);
        let m_total = m_a + m_b;
        ensure!(
            state.pos + m_total <= state.capacity,
            "sequence full ({})",
            state.capacity
        );
        let cfg = &self.cfg;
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
        let total_moe_stages: usize = if use_g16_kernels(ctx) { 3 } else { 2 };

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = begin_batched(ctx, m_max)?;
        pass.set_label("qwen4exp graph prefill ane_pipe");

        if self.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.embed_tokens, &ps_a.ids, &ps_a.x)?;
            pass.level_barrier(&[&ps_a.x])?;
        }
        hc_broadcast_bf16(ctx, &pass, &ps_a.x, &ps_a.hyper, h, g)?;
        pass.level_barrier(&[&ps_a.hyper, &ps_a.x])?;
        if self.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.embed_tokens, &ps_b.ids, &ps_b.x)?;
            pass.level_barrier(&[&ps_b.x])?;
        }
        hc_broadcast_bf16(ctx, &pass, &ps_b.x, &ps_b.hyper, h, g)?;
        pass.level_barrier(&[&ps_b.hyper])?;

        let run_gpu_mixer_in = |pass: &ComputePass<'a>,
                                layer: &LayerW,
                                ps: &PrefillScratch|
         -> Result<()> {
            match &layer.mixer {
                MixerW::Gdn(w) => {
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
                MixerW::Attn(w) => {
                    let grouped = gguf_project_sets(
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
                                 layer: &LayerW,
                                 ps: &PrefillScratch|
         -> Result<()> {
            match &layer.mixer {
                MixerW::Gdn(w) => project_mat(
                    ctx,
                    pass,
                    &ps.gdn_gated,
                    &w.out_proj,
                    &ps.branch_out,
                    &s.dequant,
                )?,
                MixerW::Attn(w) => project_mat(
                    ctx,
                    pass,
                    &ps.attn_gated,
                    &w.o_proj,
                    &ps.branch_out,
                    &s.dequant,
                )?,
            }
            pass.level_barrier(&[&ps.branch_out])
        };

        let prep_attn_read = |pass: &ComputePass<'a>,
                              lid: usize,
                              ps: &PrefillScratch,
                              mut pending_inject: bool,
                              is_b: bool|
         -> Result<()> {
            let layer = &self.layers[lid];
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
                self.ple_batched(
                    ctx, pass, w, p, ple_in, ple_out, &ps.hyper, &s.dequant, ps.m, None,
                )?;
            }
            let prev = if pending_inject { Some(&ps.branch_out) } else { None };
            self.hc_read_rows_with_inject(
                ctx,
                pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                ps.m,
                &s.dequant,
                prev,
                false,
            )
        };

        let finish_mixer_in_mb = |pass: ComputePass<'a>,
                                  ring: &mut crate::ane_ffn::PendingRing<'a>,
                                  lid: usize,
                                  ps: &PrefillScratch,
                                  st: &mut AneProjState|
         -> Result<ComputePass<'a>> {
            match &self.layers[lid].mixer {
                MixerW::Gdn(w) => ane.finish_mixer_in_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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
                MixerW::Attn(w) => ane.finish_mixer_in_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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
                                  st: &mut AneProjState|
         -> Result<ComputePass<'a>> {
            match &self.layers[lid].mixer {
                MixerW::Gdn(_) => ane.advance_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
                    lid,
                    &ps_a.hc.mixed,
                    m_a,
                    &[(&ps_a.qkv, 0, qkv_w), (&ps_a.z, qkv_w, gdn_inner)],
                    st,
                ),
                MixerW::Attn(_) => ane.advance_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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
                                   st: &mut AneProjState|
         -> Result<ComputePass<'a>> {
            match &self.layers[lid].mixer {
                MixerW::Gdn(w) => ane.finish_mixer_out_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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
                MixerW::Attn(w) => ane.finish_mixer_out_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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

        let mut pending_inject_a = false;
        let mut pending_inject_b = false;
        let mut prefetched_mixer_in_a: Option<(usize, AneProjState)> = None;
        let num_layers = self.layers.len();

        for li in 0..num_layers {
            let layer = &self.layers[li];
            let lstate = &state.layers[li];
            let next_lid = (li + 1 < num_layers).then_some(li + 1);
            let has_min = ane.has_mixer_in(li);
            let has_mout = ane.has_mixer_out(li);
            let has_shared =
                ane.has_shared_ffn(li) && layer.ffn.expert_gate.gguf().is_some();
            let prefetch_nlid = next_lid.filter(|&nlid| ane.has_mixer_in(nlid));

            if !has_min && !has_mout && !has_shared {
                ensure!(
                    prefetched_mixer_in_a.is_none(),
                    "unexpected prefetched mixer_in on GPU-only layer {li}"
                );
                prep_attn_read(&pass, li, ps_a, pending_inject_a, false)?;
                run_gpu_mixer_in(&pass, layer, ps_a)?;
                match (&layer.mixer, lstate) {
                    (
                        MixerW::Gdn(w),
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
                        MixerW::Attn(w),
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
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                }
                run_gpu_mixer_out(&pass, layer, ps_a)?;
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_a.hyper,
                    &ps_a.hc,
                    m_a,
                    &s.dequant,
                    Some(&ps_a.branch_out),
                    false,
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
                pending_inject_a = true;

                if let Some(nlid) = prefetch_nlid {
                    prep_attn_read(&pass, nlid, ps_a, pending_inject_a, false)?;
                    pending_inject_a = false;
                    let (next_pass, st) = ane.kick_mixer_in(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        nlid,
                        &ps_a.hc.mixed,
                        m_a,
                    )?;
                    pass = next_pass;
                    prefetched_mixer_in_a = Some((nlid, st));
                }

                prep_attn_read(&pass, li, ps_b, pending_inject_b, true)?;
                run_gpu_mixer_in(&pass, layer, ps_b)?;
                match (&layer.mixer, lstate) {
                    (
                        MixerW::Gdn(w),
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
                        MixerW::Attn(w),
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
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                }
                run_gpu_mixer_out(&pass, layer, ps_b)?;
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_b.hyper,
                    &ps_b.hc,
                    m_b,
                    &s.dequant,
                    Some(&ps_b.branch_out),
                    false,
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
                pending_inject_b = true;
            } else {
                // Stage 1: mixer_in(A) -> kick mixer_in(B) -> GDN/Attn(A)
                let mut mixer_in_a_state = match prefetched_mixer_in_a.take() {
                    Some((plid, st)) => {
                        ensure!(
                            plid == li,
                            "prefetched mixer_in layer {plid} != current layer {li}"
                        );
                        Some(st)
                    }
                    None => {
                        prep_attn_read(&pass, li, ps_a, pending_inject_a, false)?;
                        if has_min {
                            let (next_pass, st) = ane.kick_mixer_in(
                                ctx,
                                pass,
                                &mut ring,
                                |c| begin_batched(c, m_max),
                                li,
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
                prep_attn_read(&pass, li, ps_b, pending_inject_b, true)?;

                if let Some(mut st_a) = mixer_in_a_state.take() {
                    pass = finish_mixer_in_mb(pass, &mut ring, li, ps_a, &mut st_a)?;
                } else {
                    run_gpu_mixer_in(&pass, layer, ps_a)?;
                }
                let mut mixer_in_b_state = if has_min {
                    let (next_pass, st_b) = ane.kick_mixer_in(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        &ps_b.hc.mixed,
                        m_b,
                    )?;
                    pass = next_pass;
                    Some(st_b)
                } else {
                    None
                };

                match (&layer.mixer, lstate) {
                    (
                        MixerW::Gdn(w),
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
                        MixerW::Attn(w),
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
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                }

                // Stage 2: finish mixer_in(B) -> kick mixer_out(A) -> GDN/Attn(B)
                if let Some(mut st_b) = mixer_in_b_state.take() {
                    pass = finish_mixer_in_mb(pass, &mut ring, li, ps_b, &mut st_b)?;
                } else {
                    run_gpu_mixer_in(&pass, layer, ps_b)?;
                }
                let mixer_gated_a = match &layer.mixer {
                    MixerW::Gdn(_) => &ps_a.gdn_gated,
                    MixerW::Attn(_) => &ps_a.attn_gated,
                };
                let mixer_gated_b = match &layer.mixer {
                    MixerW::Gdn(_) => &ps_b.gdn_gated,
                    MixerW::Attn(_) => &ps_b.attn_gated,
                };
                let mut mixer_out_a_state = if has_mout {
                    let (next_pass, st_a) = ane.kick_mixer_out(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        mixer_gated_a,
                        m_a,
                    )?;
                    pass = next_pass;
                    Some(st_a)
                } else {
                    None
                };

                match (&layer.mixer, lstate) {
                    (
                        MixerW::Gdn(w),
                        LayerState::Gdn { state: gdn_st, conv_windows },
                    ) => {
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
                                            &mut ring,
                                            |c| begin_batched(c, m_max),
                                            li,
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
                        MixerW::Attn(w),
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
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                }

                // Stage 3: finish mixer_out(A) -> kick mixer_out(B) -> MoE(A)
                if let Some(mut st_a) = mixer_out_a_state.take() {
                    pass = finish_mixer_out_mb(pass, &mut ring, li, ps_a, &mut st_a)?;
                } else {
                    run_gpu_mixer_out(&pass, layer, ps_a)?;
                }
                let mut mixer_out_b_state = if has_mout {
                    let (next_pass, st_b) = ane.kick_mixer_out(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        mixer_gated_b,
                        m_b,
                    )?;
                    pass = next_pass;
                    Some(st_b)
                } else {
                    None
                };

                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_a.hyper,
                    &ps_a.hc,
                    m_a,
                    &s.dequant,
                    Some(&ps_a.branch_out),
                    false,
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
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        &ps_a.hc.mixed,
                        m_a,
                    )?;
                    let shared_a_cell = std::cell::RefCell::new(shared_a_state);
                    let mout_b_cell = std::cell::RefCell::new(mixer_out_b_state);
                    let ring_cell = std::cell::RefCell::new(&mut ring);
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
                            let rem_stages =
                                total_moe_stages.saturating_sub(st_idx).max(1);
                            let mut ring_ref = ring_cell.borrow_mut();
                            if let Some(st_b) = mout_b_cell.borrow_mut().as_mut()
                                && st_b.should_advance_at_stage(rem_stages)
                            {
                                p = ane.advance_mixer_out(
                                    ctx,
                                    p,
                                    *ring_ref,
                                    |c| begin_batched(c, m_max),
                                    li,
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
                                    |c| begin_batched(c, m_max),
                                    li,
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
                                |c| begin_batched(c, m_max),
                                li,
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
                pending_inject_a = true;

                if let Some(mut st_b) = mixer_out_b_state.take() {
                    pass = finish_mixer_out_mb(pass, &mut ring, li, ps_b, &mut st_b)?;
                } else {
                    run_gpu_mixer_out(&pass, layer, ps_b)?;
                }

                // Stage 4: hc_read_mlp(B) -> shared_ffn(B) + prefetch next mixer_in(A) -> MoE(B)
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_b.hyper,
                    &ps_b.hc,
                    m_b,
                    &s.dequant,
                    Some(&ps_b.branch_out),
                    false,
                )?;
                let mut shared_b_state = if has_shared {
                    let (next_pass, sh_b) = ane.kick_shared_ffn(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        &ps_b.hc.mixed,
                        m_b,
                    )?;
                    pass = next_pass;
                    Some(sh_b)
                } else {
                    None
                };
                let mut next_mixer_in_a = if let Some(nlid) = prefetch_nlid {
                    prep_attn_read(&pass, nlid, ps_a, pending_inject_a, false)?;
                    pending_inject_a = false;
                    let (next_pass, st) = ane.kick_mixer_in(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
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
                    let ring_cell = std::cell::RefCell::new(&mut ring);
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
                            let rem_stages =
                                total_moe_stages.saturating_sub(st_idx).max(1);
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
                                    |c| begin_batched(c, m_max),
                                    li,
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
                                |c| begin_batched(c, m_max),
                                li,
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
                pending_inject_b = true;
                prefetched_mixer_in_a = next_mixer_in_a;
            }
        }

        ensure!(
            prefetched_mixer_in_a.is_none(),
            "unexpected prefetched mixer_in at end of pipelined ANE prefill"
        );
        if pending_inject_a {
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
        }
        if pending_inject_b {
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
        }
        if logits_last {
            gather_row_bf16(ctx, &pass, &ps_b.hyper, &s.hyper, m_b - 1)?;
            pass.level_barrier(&[&s.hyper])?;
            self.hc_read_decode_after(ctx, &pass, &self.final_mixer, s, false)?;
            linear_gemv(ctx, &pass, &self.lm_head, &s.hc.mixed, &core.logits)?;
            pass.level_barrier(&[&core.logits])?;
        }
        if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos_a, s, ps_a, rope, &[])?;
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos_b, s, ps_b, rope, &[])?;
        }
        ring.drain()?;
        s.sync.signal_done(&pass)?;
        pass.commit_wait()?;
        Ok(())
    }

    /// Reports whether the checkpoint carries a vision tower and whether it is
    /// resident on the GPU.
    pub(crate) fn vision_tower(&self) -> Option<VisionTower> {
        self.vision.vision_tower().or(Some(match &self.cfg.vision {
            None => VisionTower::Absent,
            Some(_) => VisionTower::Off,
        }))
    }

    /// Runs the vision tower over raw preprocessed patch rows (`[grid_h * grid_w,
    /// patch_dim]` f32) and returns an owned bf16 `[grid_h * grid_w / 4,
    /// hidden_size]` tensor without copying the pixel buffer.
    pub(crate) fn encode_image_raw(
        &self,
        ctx: &MetalContext,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        self.vision.encode_image(ctx, &mut scratch.core.vision, pixels, grid_h, grid_w)
    }

    /// Feeds prompt `tokens` for a request that may carry images: every row
    /// takes its 3-axis rotary position from `vision.positions`, placeholder
    /// embeddings are replaced by merged vision rows in both the trunk and the
    /// draft head catch-up, and `state.rope_delta` is updated to the prompt's
    /// delta. With `draw`, the final token is sampled into `next_token[0]`.
    pub(crate) fn prefill_with_vision(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(
            ctx,
            state,
            scratch,
            tokens,
            Logits::None,
            draw,
            vision,
            None,
        )
        .map(drop)
    }

    /// Interruptible variant of [`Self::prefill_with_vision`] without a draw:
    /// checks `stop` before every chunk (including the first) and returns the
    /// number of tokens fed.
    pub(crate) fn prefill_until_vision(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        vision: Option<&VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        self.prefill_chunks(
            ctx,
            state,
            scratch,
            tokens,
            Logits::None,
            None,
            vision,
            Some(stop),
        )
        .map(|(fed, _)| fed)
    }

    /// Feeds prompt `tokens` in chunks of up to `prefill_chunk`. When `logits`
    /// is true, returns the final row's vocab-sized F32 logits.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let want = if logits { Logits::Last } else { Logits::None };
        self.prefill_logits(ctx, state, scratch, tokens, want)
    }

    /// Feeds prompt `tokens` in chunks, returning `None`, the final row's
    /// logits, or all rows' logits according to `want`.
    pub(crate) fn prefill_logits(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        want: Logits,
    ) -> Result<Option<Vec<f32>>> {
        self.prefill_chunks(ctx, state, scratch, tokens, want, None, None, None)
            .map(|(_, out)| out)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        want: Logits,
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
        stop: Option<&dyn Fn() -> bool>,
    ) -> Result<(usize, Option<Vec<f32>>)> {
        let core = &scratch.core;
        let scratch = &mut scratch.scratch;
        ensure!(!tokens.is_empty(), "empty Qwen4Exp graph prefill");
        ensure!(state.spec.is_none(), "prefill during a pending speculative step");
        check_tokens(tokens, self.cfg.vocab_size)?;
        state.draft_vocab.note(state.pos, tokens);
        let h = self.cfg.hidden_size;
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
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        scratch.ensure_prefill(ctx, self, tokens.len())?;
        let ratio = self.cfg.indexer.compress_ratio;
        if vision.is_some() {
            let max_chunk = tokens.len().min(self.prefill_chunk);
            scratch.ensure_vision_positions(
                ctx,
                max_chunk + ratio,
                self.prefill_chunk + ratio,
            )?;
        }

        let s = &*scratch;
        let cap = s.prefill.as_ref().context("prefill scratch missing after growth")?;
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        let vocab = self.cfg.vocab_size;
        let all_buf = (want == Logits::All)
            .then(|| {
                let rows = tokens.len().min(LOGITS_ALL_CHUNK);
                Tensor::zeros(ctx, &[rows, vocab], DType::F32)
            })
            .transpose()?;
        let mut all_logits =
            (want == Logits::All).then(|| Vec::with_capacity(tokens.len() * vocab));
        let mut fed = 0usize;

        let looped =
            self.loop_sidecar.as_deref().is_some_and(|sc| sc.num_passes > 1);
        #[cfg(target_os = "linux")]
        if !looped
            && want != Logits::All
            && draw.is_none()
            && vision.is_none()
            && stop.is_none()
            && self.dflash2.is_none()
            && let Some(ane) = self.ane_prefill.as_ref().filter(|a| {
                a.pipeline_enabled
                    && a.dmabuf_sync
                    && a.has_any_healthy_mixer()
                    && tokens.len() >= a.pipeline_min_mb.saturating_mul(2)
            })
            && let Some(pipe) = s.prefill_pipe.as_ref()
        {
            let mut offset = 0usize;
            while offset < tokens.len() {
                let rem = tokens.len() - offset;
                match plan_ane_pipeline_step(
                    rem,
                    self.prefill_chunk,
                    ane.pipeline_min_mb,
                ) {
                    PrefillStepPlan::Pipelined { m_a, m_b } => {
                        let step_len = m_a + m_b;
                        let chunk_a = &tokens[offset..offset + m_a];
                        let chunk_b = &tokens[offset + m_a..offset + step_len];
                        let is_last = offset + step_len == tokens.len();
                        let ps_a = cap.chunk(chunk_a)?;
                        let ps_b = pipe.microbatch_b_view(&self.cfg, cap, chunk_b)?;
                        if let (Some(w), Some(p_a), Some(p_b), Some(pst)) =
                            (ple_w, &ps_a.ple, &ps_b.ple, &state.ple)
                        {
                            self.stage_ngram(w, p_a, chunk_a, pst.hist)?;
                            let hist_mid = NgramHasher::advance(pst.hist, chunk_a);
                            self.stage_ngram(w, p_b, chunk_b, hist_mid)?;
                        }
                        self.run_prefill_ane_pipelined(
                            ctx,
                            state,
                            s,
                            core,
                            &ps_a,
                            &ps_b,
                            pipe,
                            want == Logits::Last && is_last,
                            ane,
                        )?;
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
                    PrefillStepPlan::Single(m) => {
                        let chunk = &tokens[offset..offset + m];
                        let is_last = offset + m == tokens.len();
                        let ps = cap.chunk(chunk)?;
                        if let (Some(w), Some(p), Some(pst)) =
                            (ple_w, &ps.ple, &state.ple)
                        {
                            self.stage_ngram(w, p, chunk, pst.hist)?;
                        }
                        let chunk_want = if is_last { want } else { Logits::None };
                        if m >= ane.min_rows {
                            self.run_prefill_ane(
                                ctx, state, s, core, &ps, chunk_want, None, None, 0, ane,
                            )?;
                        } else {
                            let mode = BatchMode::Prefill {
                                logits: chunk_want,
                                draw: None,
                                vision: None,
                                dflash2_tail: 0,
                            };
                            self.encode_batch(ctx, state, s, core, &ps, mode)?
                                .commit()?
                                .wait_polled()?;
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
            return Ok((
                fed,
                match want {
                    Logits::None => None,
                    Logits::Last => Some(core.logits.to_f32()?),
                    Logits::All => unreachable!(),
                },
            ));
        }

        #[cfg(target_os = "linux")]
        let use_ane_any = !looped
            && self
                .ane_prefill
                .as_ref()
                .is_some_and(|a| tokens.len().min(self.prefill_chunk) >= a.min_rows);
        #[cfg(not(target_os = "linux"))]
        let use_ane_any = false;
        let ahead = !use_ane_any
            && tokens.len() > self.prefill_chunk
            && ple_w.is_some_and(|w| w.table.is_paged())
            && cap.ple.as_ref().is_some_and(|p| p.stage_alt.is_some());
        let buffer = |k: usize| if ahead { k % 2 } else { 0 };
        let mut staged_ahead = false;
        let mut remaining = tokens.len();
        let chunks: Vec<&[u32]> = tokens.chunks(self.prefill_chunk).collect();

        for (ci, &chunk) in chunks.iter().enumerate() {
            if stop.is_some_and(|f| f()) {
                return Ok((fed, all_logits));
            }
            remaining -= chunk.len();
            let is_last = remaining == 0;
            let mut ps = cap.chunk(chunk)?;
            ps.ple = cap
                .ple
                .as_ref()
                .map(|p| p.rows_on(chunk.len(), buffer(ci)))
                .transpose()?;
            if !staged_ahead
                && let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple)
            {
                self.stage_ngram(w, p, chunk, pst.hist)?;
            }
            let chunk_vision = match vision {
                Some(v) => {
                    let pos = state.pos;
                    let lo = pos.saturating_sub(1) / ratio * ratio;
                    let hi = pos + chunk.len();
                    let pos_buf = s
                        .vision_positions
                        .as_ref()
                        .context("vision positions scratch missing after growth")?;
                    let positions = pos_buf.view(0, &[hi - lo, 3])?;
                    positions
                        .write_bytes(bytemuck::cast_slice(&v.positions.flat(lo..hi)))?;
                    Some(PrefillVision { positions, base: lo, images: v.images })
                }
                None => None,
            };
            let dflash2_tail = self.dflash2.as_ref().map_or(0, |df| {
                if stop.is_some() {
                    chunk.len().min(df.config.sliding_window)
                } else {
                    df.config.sliding_window.saturating_sub(remaining).min(chunk.len())
                }
            });
            let chunk_want = match want {
                Logits::All => Logits::All,
                Logits::Last if is_last => Logits::Last,
                _ => Logits::None,
            };
            let chunk_draw = if is_last { draw } else { None };
            #[cfg(target_os = "linux")]
            let ran_ane = if !looped
                && let Some(ane) =
                    self.ane_prefill.as_ref().filter(|a| chunk.len() >= a.min_rows)
            {
                self.run_prefill_ane(
                    ctx,
                    state,
                    s,
                    core,
                    &ps,
                    chunk_want,
                    chunk_draw,
                    chunk_vision.as_ref(),
                    dflash2_tail,
                    ane,
                )?;
                true
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let ran_ane = false;
            if !ran_ane {
                let mode = BatchMode::Prefill {
                    logits: chunk_want,
                    draw: chunk_draw,
                    vision: chunk_vision.as_ref(),
                    dflash2_tail,
                };
                let pending =
                    self.encode_batch(ctx, state, s, core, &ps, mode)?.commit()?;
                staged_ahead = false;
                if ahead
                    && let Some(&next) = chunks.get(ci + 1)
                    && let (Some(w), Some(ple_cap), Some(pst)) =
                        (ple_w, &cap.ple, &state.ple)
                {
                    let hist_next = NgramHasher::advance(pst.hist, chunk);
                    let next_view = ple_cap.rows_on(next.len(), buffer(ci + 1))?;
                    self.stage_ngram(w, &next_view, next, hist_next)?;
                    staged_ahead = true;
                }
                pending.wait_polled()?;
            }
            if let (Some(buf), Some(out)) = (all_buf.as_ref(), all_logits.as_mut()) {
                self.project_all_logits(ctx, s, &ps, buf, out)?;
            }
            state.pos += chunk.len();
            fed += chunk.len();
            if let Some(pst) = &mut state.ple {
                pst.hist = NgramHasher::advance(pst.hist, chunk);
            }
            state.conv_slot = 1 - state.conv_slot;
        }

        Ok((
            fed,
            match want {
                Logits::None => None,
                Logits::Last => Some(core.logits.to_f32()?),
                Logits::All => all_logits,
            },
        ))
    }

    // --- speculation (MTP blk.{n_layer}, DFlash2, HybridDrafter, ContextCopy) ---

    fn draft_gated_for(&self, drafts: usize, use_dflash2: bool) -> bool {
        if self.draft_gate_force {
            return cfg!(target_os = "linux");
        }
        let wide = if use_dflash2 {
            self.wide_row_invariant || self.cfg.gguf_down_cols.is_none()
        } else {
            self.mtp_wide_row_invariant
        };
        if wide {
            return self.draft_gate && drafts < GEMV_MAX_ROWS_WIDE;
        }
        self.draft_gate
            && drafts < CONCURRENT_ROWS_MAX
            && (self.cfg.gguf_down_cols.is_none() || self.g16_row_invariant)
    }

    fn has_drafter(&self) -> bool {
        self.mtp.is_some() || self.dflash2.is_some()
    }

    fn draft_wide(&self, state: &Qwen4ExpGraphState) -> bool {
        !self.draft_narrow || state.draft_vocab.wide(state.pos)
    }

    fn ensure_room(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphScratch,
        m: usize,
    ) -> Result<()> {
        state.ensure_capacity(ctx, state.pos + m + self.verify_max_drafts())?;
        s.ensure_prefill(ctx, self, m)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn calibration_head(&mut self) -> Option<&mut DFlash2Weights> {
        if !self.draft_gated_for(2, true) {
            return None;
        }
        self.dflash2.as_deref_mut()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn default_mtp_drafts(&self, _ctx: &MetalContext) -> usize {
        self.default_drafts
    }

    #[allow(dead_code)]
    pub(crate) fn set_draft_policy(&mut self, narrow: bool, gate: bool) {
        self.draft_narrow = narrow;
        self.draft_gate = gate && cfg!(target_os = "linux");
    }

    pub(crate) fn max_drafts(&self) -> usize {
        if self.has_drafter() { self.spec_max_drafts } else { 0 }
    }

    pub(crate) fn verify_max_drafts(&self) -> usize {
        if self.has_drafter() { self.verify_max_drafts } else { 0 }
    }

    pub(crate) fn serial_draft_ramp(&self) -> bool {
        self.mtp_wide_row_invariant && self.cfg.gguf_down_cols.is_none()
    }

    pub(crate) fn max_copy_drafts(&self) -> usize {
        #[cfg(target_os = "linux")]
        if self.mtp_wide_row_invariant && self.cfg.gguf_down_cols.is_none() {
            return self.verify_max_drafts().min(NARROW_COPY);
        }
        self.verify_max_drafts()
    }

    pub(crate) fn can_trim_drafts(&self, drafts: usize) -> bool {
        self.mtp_wide_row_invariant && drafts < GEMV_MAX_ROWS_WIDE
    }

    pub(crate) fn supports_sampled_copy(&self) -> bool {
        self.has_drafter()
    }

    pub(crate) fn set_copy_draft_dists(
        &self,
        scratch: &mut Qwen4ExpGraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        let sp = scratch.spec.as_ref().ok_or_else(|| {
            anyhow::anyhow!("set_copy_draft_dists without spec scratch")
        })?;
        sp.dists.write_point_mass(drafts)
    }

    pub(crate) fn self_gating_drafts(
        &self,
        state: &Qwen4ExpGraphState,
        drafts: usize,
    ) -> bool {
        state.use_dflash2() && self.draft_gated_for(drafts, true)
    }

    pub(crate) fn observe_spec_step(
        &self,
        state: &mut Qwen4ExpGraphState,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        let verified = if state.last_verified_dflash2 {
            DrafterKind::DFlash2
        } else {
            DrafterKind::Mtp
        };
        let pos = state.pos;
        if let Some(hybrid) = &mut state.hybrid {
            hybrid.observe(
                pos, verified, max_drafts, proposed, accepted, step_ms, from_copy,
            );
        }
    }

    pub(crate) fn reset_draft_rng(&self, state: &mut Qwen4ExpGraphState) {
        if let Some(dst) = &state.dflash2 {
            dst.reset_rng();
        }
        if let Some(h) = &mut state.hybrid {
            h.reset_for_generation();
        }
        state.last_draft_dflash2 = state.dflash2.is_some();
        state.last_verified_dflash2 = state.dflash2.is_some();
    }

    #[cfg(target_os = "linux")]
    fn take_verify_ahead<'a>(
        ctx: &'a MetalContext,
        state: &mut Qwen4ExpGraphState,
        m: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Option<EncodedPass<'a>>> {
        state.ahead.drawn = Some((*params, step0));
        let cached = std::mem::take(&mut state.ahead.verify);
        let begun_now = ctx.passes_begun();
        for ahead in cached {
            let same = ahead.pos == state.pos
                && ahead.conv_slot == state.conv_slot
                && ahead.m == m
                && ahead.params == *params
                && ahead.step0 == step0
                && ahead.begun == begun_now;
            if same {
                return ahead.pass.attach(ctx).map(Some);
            }
        }
        Ok(None)
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn encode_verify_ahead(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        chain: usize,
        fed: usize,
        prev_m: usize,
        drafted_dflash2: bool,
        draft: &PendingPass<'_>,
    ) -> Result<()> {
        state.ahead.verify.clear();
        let Some((params, step0)) = state.ahead.drawn.take() else { return Ok(()) };
        if ctx.profiling() {
            return Ok(());
        }
        let max_m = 1 + chain;
        let Some(capacity) = s.prefill.as_ref() else { return Ok(()) };
        if capacity.m < max_m
            || state.pos + max_m + self.verify_max_drafts() > state.capacity()
        {
            return Ok(());
        }
        let step0 = step0 + fed;
        let gated = self.draft_gated_for(chain, drafted_dflash2);
        let mut order = [0usize; MAX_DRAFTS];
        let mut n_order = 0usize;
        if gated {
            let preferred = prev_m.clamp(2, max_m);
            order[n_order] = preferred;
            n_order += 1;
            if max_m != preferred {
                order[n_order] = max_m;
                n_order += 1;
            }
            for m in (2..max_m).rev() {
                if m != preferred {
                    order[n_order] = m;
                    n_order += 1;
                }
            }
        } else {
            order[n_order] = max_m;
            n_order += 1;
        }
        let mut encoded_list = Vec::with_capacity(n_order);
        for (idx, &m) in order[..n_order].iter().enumerate() {
            if idx > 0 && draft.is_done() {
                break;
            }
            let ps = capacity.rows(m)?.for_verify(s)?;
            let pass = self
                .encode_batch(
                    ctx,
                    state,
                    s,
                    core,
                    &ps,
                    BatchMode::Verify { params: &params, step0 },
                )?
                .detach();
            encoded_list.push((m, pass));
        }
        let begun = ctx.passes_begun();
        for (m, pass) in encoded_list {
            state.ahead.verify.push(VerifyAhead {
                pass,
                pos: state.pos,
                conv_slot: state.conv_slot,
                m,
                params,
                step0,
                begun,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_head_logits(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        x: &Tensor,
        sp: &SpecScratch,
        s: &Qwen4ExpGraphScratch,
        wide: bool,
        gate_step: Option<usize>,
    ) -> Result<Tensor> {
        let vocab = self.cfg.vocab_size;
        let head = mtp.head(&self.lm_head);
        let narrow = sp.draft_logits.as_ref().filter(|_| !wide);
        let Some(out) = narrow else {
            let logits = sp.logits.view(0, &[1, vocab])?;
            #[cfg(target_os = "linux")]
            if let Some(step) = gate_step {
                let ind = sp.draft_indirect.view(step * 3, &[3])?;
                let x1 = x.view(0, &[x.numel()])?;
                let out1 = logits.view(0, &[vocab])?;
                match head {
                    LinearWeights::Affine(q) => {
                        let fast_q4 = q.bits == 4
                            && q.group_size == 64
                            && q.in_features().is_multiple_of(64)
                            && x1.binding().1.is_multiple_of(16);
                        let gx = if fast_q4 {
                            crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets_groups_x(
                                &[(q, &out1)],
                            )
                        } else {
                            crate::kernels::quant::gemv_quant_groups_x(q)?
                        };
                        crate::kernels::spec::spec_draft_gate_indirect(
                            ctx,
                            pass,
                            &sp.draft_probs,
                            step,
                            gx,
                            DRAFT_MIN_PROB[1],
                            DRAFT_MIN_PROB[2],
                            &ind,
                        )?;
                        pass.level_barrier(&[&sp.draft_indirect])?;
                        if fast_q4 {
                            crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets_indirect(
                                ctx,
                                pass,
                                &x1,
                                &[(q, &out1)],
                                &ind,
                            )?;
                        } else {
                            crate::kernels::quant::gemv_quant_indirect(
                                ctx, pass, q, &x1, &out1, &ind,
                            )?;
                        }
                        pass.level_barrier(&[&logits])?;
                        return logits.view(0, &[vocab]);
                    }
                    LinearWeights::Gguf(g) if g.parts.len() == 1 => {
                        let p = &g.parts[0];
                        let gx = crate::kernels::qwen_gguf::gemv_sets_groups_x(
                            ctx,
                            x,
                            &[(p, &logits)],
                            1,
                            p.cols,
                        )?;
                        crate::kernels::spec::spec_draft_gate_indirect(
                            ctx,
                            pass,
                            &sp.draft_probs,
                            step,
                            gx,
                            DRAFT_MIN_PROB[1],
                            DRAFT_MIN_PROB[2],
                            &ind,
                        )?;
                        pass.level_barrier(&[&sp.draft_indirect])?;
                        crate::kernels::qwen_gguf::gemv_sets_indirect(
                            ctx,
                            pass,
                            x,
                            &[(p, &logits)],
                            1,
                            p.cols,
                            None,
                            &ind,
                        )?;
                        pass.level_barrier(&[&logits])?;
                        return logits.view(0, &[vocab]);
                    }
                    _ => {}
                }
            }
            let _ = gate_step;
            if let LinearWeights::Affine(q) = head {
                let x1 = x.view(0, &[x.numel()])?;
                let out1 = logits.view(0, &[vocab])?;
                #[cfg(target_os = "linux")]
                if q.bits == 4
                    && q.group_size == 64
                    && q.in_features().is_multiple_of(64)
                    && x1.binding().1.is_multiple_of(16)
                {
                    crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets(
                        ctx,
                        pass,
                        &x1,
                        &[(q, &out1)],
                    )?;
                } else {
                    crate::kernels::quant::gemv_quant(ctx, pass, q, &x1, &out1)?;
                }
                #[cfg(not(target_os = "linux"))]
                crate::kernels::quant::gemv_quant(ctx, pass, q, &x1, &out1)?;
            } else {
                project_mat(ctx, pass, x, head, &logits, &s.dequant)?;
            }
            pass.level_barrier(&[&logits])?;
            return logits.view(0, &[vocab]);
        };
        let low = head_rows(head, 0, DRAFT_LOW_ROWS)?;
        let special = head_rows(head, DRAFT_SPECIAL_FROM, vocab - DRAFT_SPECIAL_FROM)?;
        let low_out = out.view(0, &[1, DRAFT_LOW_ROWS])?;
        let special_out =
            out.view(DRAFT_SPECIAL_FROM, &[1, vocab - DRAFT_SPECIAL_FROM])?;
        match (&low, &special) {
            (LinearWeights::Affine(l), LinearWeights::Affine(h)) => {
                let x1 = x.view(0, &[x.numel()])?;
                let low1 = out.view(0, &[DRAFT_LOW_ROWS])?;
                let spec1 =
                    out.view(DRAFT_SPECIAL_FROM, &[vocab - DRAFT_SPECIAL_FROM])?;
                let pairs = [(l, &low1), (h, &spec1)];
                #[cfg(target_os = "linux")]
                {
                    let fast_q4 = l.bits == 4
                        && l.group_size == 64
                        && h.bits == 4
                        && h.group_size == 64
                        && l.in_features().is_multiple_of(64)
                        && x1.binding().1.is_multiple_of(16);
                    if let Some(step) = gate_step {
                        let ind = sp.draft_indirect.view(step * 3, &[3])?;
                        let gx = if fast_q4 {
                            crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets_groups_x(
                                &pairs,
                            )
                        } else {
                            crate::kernels::quant::gemv_quant_sets_groups_x(
                                &x1, &pairs,
                            )?
                        };
                        crate::kernels::spec::spec_draft_gate_indirect(
                            ctx,
                            pass,
                            &sp.draft_probs,
                            step,
                            gx,
                            DRAFT_MIN_PROB[1],
                            DRAFT_MIN_PROB[2],
                            &ind,
                        )?;
                        pass.level_barrier(&[&sp.draft_indirect])?;
                        if fast_q4 {
                            crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets_indirect(
                                ctx, pass, &x1, &pairs, &ind,
                            )?;
                        } else {
                            crate::kernels::quant::gemv_quant_sets_indirect(
                                ctx, pass, &x1, &pairs, &ind,
                            )?;
                        }
                    } else if fast_q4 {
                        crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets(
                            ctx, pass, &x1, &pairs,
                        )?;
                    } else {
                        crate::kernels::quant::gemv_quant_sets(ctx, pass, &x1, &pairs)?;
                    }
                }
                #[cfg(not(target_os = "linux"))]
                crate::kernels::quant::gemv_quant_sets(ctx, pass, &x1, &pairs)?;
            }
            (LinearWeights::Gguf(l), LinearWeights::Gguf(h)) => {
                #[cfg(target_os = "linux")]
                if let Some(step) = gate_step
                    && l.parts.len() == 1
                    && h.parts.len() == 1
                {
                    let ind = sp.draft_indirect.view(step * 3, &[3])?;
                    let pairs = [(&l.parts[0], &low_out), (&h.parts[0], &special_out)];
                    let gx = crate::kernels::qwen_gguf::gemv_sets_groups_x(
                        ctx,
                        x,
                        &pairs,
                        1,
                        l.parts[0].cols,
                    )?;
                    crate::kernels::spec::spec_draft_gate_indirect(
                        ctx,
                        pass,
                        &sp.draft_probs,
                        step,
                        gx,
                        DRAFT_MIN_PROB[1],
                        DRAFT_MIN_PROB[2],
                        &ind,
                    )?;
                    pass.level_barrier(&[&sp.draft_indirect])?;
                    crate::kernels::qwen_gguf::gemv_sets_indirect(
                        ctx,
                        pass,
                        x,
                        &pairs,
                        1,
                        l.parts[0].cols,
                        None,
                        &ind,
                    )?;
                } else {
                    gguf_gemv_sets(
                        ctx,
                        pass,
                        x,
                        &[(l, &low_out), (h, &special_out)],
                        1,
                    )?;
                }
                #[cfg(not(target_os = "linux"))]
                gguf_gemv_sets(ctx, pass, x, &[(l, &low_out), (h, &special_out)], 1)?;
            }
            _ => {
                project_mat(ctx, pass, x, &special, &special_out, &s.dequant)?;
                project_mat(ctx, pass, x, &low, &low_out, &s.dequant)?;
            }
        }
        pass.level_barrier(&[out])?;
        Ok(out.clone())
    }

    fn collect_dflash2_proposals(
        &self,
        sp: &SpecScratch,
        drafts: usize,
    ) -> Result<Vec<u32>> {
        use crate::dflash2::{Proposals, VerifyCost};

        let cost = if self.cfg.num_experts >= 512 {
            VerifyCost::LARGE_MOE
        } else {
            VerifyCost::DEFAULT
        };
        let gate =
            cost.gate(self.draft_gated_for(drafts, true), self.dflash2.as_deref());
        Proposals::new(&sp.draft_tokens, &sp.draft_probs).read(drafts, gate)
    }

    fn collect_drafts(
        &self,
        s: &Qwen4ExpGraphScratch,
        committed: PendingPass<'_>,
        drafts: usize,
        pending: &SpecPending,
    ) -> Result<Vec<u32>> {
        let done = committed.wait_retain_polled()?;
        if self.profile {
            let t = done.timing()?;
            if let Ok(mut g) = DRAFT_GPU_END.lock() {
                *g = Some(t.gpu_end_secs);
            }
            let gap = pending
                .verify_gpu_end
                .map_or(f64::NAN, |end| (t.gpu_start_secs - end) * 1e3);
            eprintln!(
                "profile draft m={} chain={}: gpu {:.2} ms, started {gap:.3} ms after verify ended",
                pending.tokens.len(),
                pending.chain,
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
        }
        if drafts == 0 {
            return Ok(Vec::new());
        }
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        if pending.drafted_dflash2 {
            return self.collect_dflash2_proposals(sp, drafts);
        }
        let tokens = sp.draft_tokens.to_u32()?[..drafts].to_vec();
        if !self.draft_gated_for(drafts, false) {
            return Ok(tokens);
        }
        let probs = sp.draft_probs.to_f32()?;
        Ok(gate_proposals(tokens, &probs[..drafts]))
    }

    #[cfg(target_os = "linux")]
    fn populate_replay_rollback_ptrs(
        &self,
        state: &Qwen4ExpGraphState,
        sp: &SpecScratch,
    ) -> Result<(usize, bool)> {
        let cfg = &self.cfg;
        let gdn_count = sp.state_before.len();
        if gdn_count == 0 {
            return Ok((0, false));
        }
        let conv_c = cfg.gdn_conv_channels();
        let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
        let (sb0_buf, sb0_off) = sp.state_before[0].binding();
        let raw_tag = state.id ^ (sb0_buf.address() + sb0_off as u64).rotate_left(17);
        let tag = if raw_tag == 0 { 1 } else { raw_tag };
        let mut conv_ok = conv_c.is_multiple_of(4);
        if conv_ok {
            for (idx, lstate) in state
                .layers
                .iter()
                .filter(|l| matches!(l, LayerState::Gdn { .. }))
                .enumerate()
            {
                if let LayerState::Gdn { conv_windows, .. } = lstate {
                    let (_, xo) = sp.conv_in[idx].binding();
                    let (_, w0o) = conv_windows[0].binding();
                    let (_, w1o) = conv_windows[1].binding();
                    if !xo.is_multiple_of(4)
                        || !w0o.is_multiple_of(4)
                        || !w1o.is_multiple_of(4)
                        || conv_windows[0].shape() != [conv_c, conv_s]
                    {
                        conv_ok = false;
                        break;
                    }
                }
            }
        }
        if sp.rollback_ptrs_tag.load(Ordering::Relaxed) != tag {
            let mut replay_addrs =
                [Vec::with_capacity(gdn_count * 6), Vec::with_capacity(gdn_count * 6)];
            let mut conv_addrs =
                [Vec::with_capacity(gdn_count * 3), Vec::with_capacity(gdn_count * 3)];
            let mut gi = 0usize;
            for (layer, lstate) in self.layers.iter().zip(&state.layers) {
                if let (MixerW::Gdn(w), LayerState::Gdn { state: st, conv_windows }) =
                    (&layer.mixer, lstate)
                {
                    let (sbb, sbo) = sp.state_before[gi].binding();
                    let (stb, sto) = st.binding();
                    let (xb, xo) = sp.conv_in[gi].binding();
                    let (cwb, cwo) = w.conv_w.binding();
                    let (gb, go) = sp.gdn_gates[gi].binding();
                    let (w0b, w0o) = conv_windows[0].binding();
                    let (w1b, w1o) = conv_windows[1].binding();
                    let sb_addr = sbb.address() + sbo as u64;
                    let st_addr = stb.address() + sto as u64;
                    let x_addr = xb.address() + xo as u64;
                    let cw_addr = cwb.address() + cwo as u64;
                    let g_addr = gb.address() + go as u64;
                    let w0_addr = w0b.address() + w0o as u64;
                    let w1_addr = w1b.address() + w1o as u64;
                    replay_addrs[0].extend_from_slice(&[
                        sb_addr, st_addr, w1_addr, x_addr, cw_addr, g_addr,
                    ]);
                    conv_addrs[0].extend_from_slice(&[w1_addr, x_addr, w0_addr]);
                    replay_addrs[1].extend_from_slice(&[
                        sb_addr, st_addr, w0_addr, x_addr, cw_addr, g_addr,
                    ]);
                    conv_addrs[1].extend_from_slice(&[w0_addr, x_addr, w1_addr]);
                    gi += 1;
                }
            }
            ensure!(gi == gdn_count, "GDN layer count mismatch in rollback table");
            sp.rollback_replay_ptrs[0]
                .write_bytes(bytemuck::cast_slice(&replay_addrs[0]))?;
            sp.rollback_replay_ptrs[1]
                .write_bytes(bytemuck::cast_slice(&replay_addrs[1]))?;
            sp.rollback_conv_ptrs[0]
                .write_bytes(bytemuck::cast_slice(&conv_addrs[0]))?;
            sp.rollback_conv_ptrs[1]
                .write_bytes(bytemuck::cast_slice(&conv_addrs[1]))?;
            sp.rollback_ptrs_tag.store(tag, Ordering::Relaxed);
        }
        Ok((gdn_count, conv_ok))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_rollback_selected(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        sp: &SpecScratch,
        m: usize,
        accepted: &Tensor,
        keep_rows: &Tensor,
    ) -> Result<()> {
        if m <= 1 {
            return Ok(());
        }
        let cfg = &self.cfg;
        let heads = cfg.linear_num_value_heads;
        let per_state = heads * GDN_HEAD_DIM * GDN_HEAD_DIM;
        #[cfg(target_os = "linux")]
        let replay_done = if !sp.state_before.is_empty() {
            let (gdn_count, conv_ok) = self.populate_replay_rollback_ptrs(state, sp)?;
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            crate::kernels::gdn::gdn_rollback_replay_batched(
                ctx,
                pass,
                &sp.rollback_replay_ptrs[state.conv_slot],
                gdn_count,
                m,
                heads,
                cfg.linear_num_key_heads,
                Pos::gpu(keep_rows, 1, m),
                true,
            )?;
            if conv_ok {
                crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                    ctx,
                    pass,
                    &sp.rollback_conv_ptrs[state.conv_slot],
                    gdn_count,
                    conv_c,
                    conv_s,
                    Pos::gpu(keep_rows, 1, m),
                    m,
                )?;
            } else {
                let mut gdn_index = 0usize;
                for lstate in &state.layers {
                    if let LayerState::Gdn { conv_windows, .. } = lstate {
                        let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                        conv_window_rollback_if_lt(
                            ctx,
                            pass,
                            &conv_windows[1 - state.conv_slot],
                            &x,
                            &conv_windows[state.conv_slot],
                            Pos::gpu(keep_rows, 1, m),
                            m,
                        )?;
                        gdn_index += 1;
                    }
                }
            }
            true
        } else {
            false
        };
        #[cfg(target_os = "linux")]
        let batched_done = if replay_done {
            true
        } else {
            let gdn_count = sp.mid.len();
            let words = state
                .layers
                .iter()
                .find_map(|l| match l {
                    LayerState::Gdn { state: st, .. } => Some(st.byte_len() / 4),
                    _ => None,
                })
                .unwrap_or(0);
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            if gdn_count > 0 && words.is_multiple_of(4) && conv_c.is_multiple_of(4) {
                let mut tag = 0u64;
                let mut align_ok = true;
                for (idx, lstate) in state
                    .layers
                    .iter()
                    .filter(|l| matches!(l, LayerState::Gdn { .. }))
                    .enumerate()
                {
                    if let LayerState::Gdn { state: st, conv_windows } = lstate {
                        let (mb, mo) = sp.mid[idx].binding();
                        let (_, so) = st.binding();
                        let (_, xo) = sp.conv_in[idx].binding();
                        let (_, w0o) = conv_windows[0].binding();
                        let (_, w1o) = conv_windows[1].binding();
                        if idx == 0 {
                            let raw =
                                state.id ^ (mb.address() + mo as u64).rotate_left(17);
                            tag = if raw == 0 { 1 } else { raw };
                        }
                        if !mo.is_multiple_of(16)
                            || !so.is_multiple_of(16)
                            || !xo.is_multiple_of(4)
                            || !w0o.is_multiple_of(4)
                            || !w1o.is_multiple_of(4)
                            || conv_windows[0].shape() != [conv_c, conv_s]
                        {
                            align_ok = false;
                            break;
                        }
                    }
                }
                if align_ok {
                    if sp.rollback_ptrs_tag.load(Ordering::Relaxed) != tag {
                        let mut copy_addrs = Vec::with_capacity(gdn_count * 2);
                        let mut conv_addrs = [
                            Vec::with_capacity(gdn_count * 3),
                            Vec::with_capacity(gdn_count * 3),
                        ];
                        let mut gi = 0usize;
                        for lstate in &state.layers {
                            if let LayerState::Gdn { state: st, conv_windows } = lstate
                            {
                                let (mb, mo) = sp.mid[gi].binding();
                                let (sb, so) = st.binding();
                                copy_addrs.push(mb.address() + mo as u64);
                                copy_addrs.push(sb.address() + so as u64);
                                let (xb, xo) = sp.conv_in[gi].binding();
                                let x_addr = xb.address() + xo as u64;
                                let (w0b, w0o) = conv_windows[0].binding();
                                let (w1b, w1o) = conv_windows[1].binding();
                                let w0_addr = w0b.address() + w0o as u64;
                                let w1_addr = w1b.address() + w1o as u64;
                                conv_addrs[0]
                                    .extend_from_slice(&[w1_addr, x_addr, w0_addr]);
                                conv_addrs[1]
                                    .extend_from_slice(&[w0_addr, x_addr, w1_addr]);
                                gi += 1;
                            }
                        }
                        sp.rollback_copy_ptrs
                            .write_bytes(bytemuck::cast_slice(&copy_addrs))?;
                        sp.rollback_conv_ptrs[0]
                            .write_bytes(bytemuck::cast_slice(&conv_addrs[0]))?;
                        sp.rollback_conv_ptrs[1]
                            .write_bytes(bytemuck::cast_slice(&conv_addrs[1]))?;
                        sp.rollback_ptrs_tag.store(tag, Ordering::Relaxed);
                    }
                    crate::kernels::spec::copy_row_batched(
                        ctx,
                        pass,
                        &sp.rollback_copy_ptrs,
                        gdn_count,
                        words,
                        m - 1,
                        Arg::Gpu(accepted),
                    )?;
                    crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                        ctx,
                        pass,
                        &sp.rollback_conv_ptrs[state.conv_slot],
                        gdn_count,
                        conv_c,
                        conv_s,
                        Pos::gpu(keep_rows, 1, m),
                        m,
                    )?;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        #[cfg(not(target_os = "linux"))]
        let batched_done = false;
        if !batched_done {
            let mut gdn_index = 0usize;
            for lstate in &state.layers {
                if let LayerState::Gdn { state: st, conv_windows } = lstate {
                    let mid = sp.mid[gdn_index].view(0, &[m - 1, per_state])?;
                    copy_row(ctx, pass, &mid, Arg::Gpu(accepted), st)?;
                    let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                    conv_window_rollback_if_lt(
                        ctx,
                        pass,
                        &conv_windows[1 - state.conv_slot],
                        &x,
                        &conv_windows[state.conv_slot],
                        Pos::gpu(keep_rows, 1, m),
                        m,
                    )?;
                    gdn_index += 1;
                }
            }
        }
        if let (Some(pst), Some(x)) = (&state.ple, &sp.ple_conv_in) {
            let x = prefix_rows(x, m)?;
            conv_window_rollback_if_lt(
                ctx,
                pass,
                &pst.conv_windows[1 - state.conv_slot],
                &x,
                &pst.conv_windows[state.conv_slot],
                Pos::gpu(keep_rows, 1, m),
                m,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_rollback_host(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        sp: &SpecScratch,
        accepted: usize,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let heads = cfg.linear_num_value_heads;
        let per_state = heads * GDN_HEAD_DIM * GDN_HEAD_DIM;
        #[cfg(target_os = "linux")]
        let replay_done = if !sp.state_before.is_empty() {
            let (gdn_count, conv_ok) = self.populate_replay_rollback_ptrs(state, sp)?;
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            crate::kernels::gdn::gdn_rollback_replay_batched(
                ctx,
                pass,
                &sp.rollback_replay_ptrs[state.conv_slot],
                gdn_count,
                m,
                heads,
                cfg.linear_num_key_heads,
                Pos::host(accepted + 1),
                true,
            )?;
            if conv_ok {
                crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                    ctx,
                    pass,
                    &sp.rollback_conv_ptrs[state.conv_slot],
                    gdn_count,
                    conv_c,
                    conv_s,
                    Pos::host(accepted + 1),
                    m,
                )?;
            } else {
                let mut gdn_index = 0usize;
                for lstate in &state.layers {
                    if let LayerState::Gdn { conv_windows, .. } = lstate {
                        let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                        conv_window_rollback(
                            ctx,
                            pass,
                            &conv_windows[1 - state.conv_slot],
                            &x,
                            &conv_windows[state.conv_slot],
                            accepted + 1,
                        )?;
                        gdn_index += 1;
                    }
                }
            }
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let replay_done = false;
        if !replay_done {
            let mut gdn_index = 0usize;
            for lstate in &state.layers {
                if let LayerState::Gdn { state: st, conv_windows } = lstate {
                    let mid = sp.mid[gdn_index].view(
                        accepted * per_state,
                        &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                    )?;
                    copy_words(ctx, pass, &mid, st)?;
                    let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                    conv_window_rollback(
                        ctx,
                        pass,
                        &conv_windows[1 - state.conv_slot],
                        &x,
                        &conv_windows[state.conv_slot],
                        accepted + 1,
                    )?;
                    gdn_index += 1;
                }
            }
        }
        if let (Some(pst), Some(x)) = (&state.ple, &sp.ple_conv_in) {
            let x = prefix_rows(x, m)?;
            conv_window_rollback(
                ctx,
                pass,
                &pst.conv_windows[1 - state.conv_slot],
                &x,
                &pst.conv_windows[state.conv_slot],
                accepted + 1,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft_selected<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        pos0: usize,
        pending: u32,
        m: usize,
        chain: usize,
        params: &SamplingParams,
        draw0: usize,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.cfg;
        let wide = cfg.hc_width();
        let ratio = cfg.indexer.compress_ratio;
        let mtp = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head"))?;
        let mst =
            state.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head state"))?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
        let verify_limit = self.verify_max_drafts();
        let chain_limit = self.max_drafts();
        ensure!(
            (1..=verify_limit + 1).contains(&m) && chain <= chain_limit,
            "draft pass for {m} rows and {chain} proposals"
        );
        ensure!(
            pos0 + m + chain <= state.capacity(),
            "no room for the draft head's chain"
        );
        let ctrl = &sp.ctrl;
        let accepted = ctrl_word(ctrl, SLOT_ACCEPTED)?;
        let keep_rows = ctrl_word(ctrl, SLOT_KEEP)?;
        let chain_words: Vec<(Tensor, Tensor, Tensor)> = (0..chain)
            .map(|i| {
                Ok((
                    ctrl_word(ctrl, slot_pos(i))?,
                    ctrl_word(ctrl, slot_block(i))?,
                    ctrl_word(ctrl, slot_count(i))?,
                ))
            })
            .collect::<Result<_>>()?;

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph draft");
        #[cfg(target_os = "linux")]
        pass.set_short();
        let draws = sp.verify_tokens.view(0, &[m])?;
        spec_accept(
            ctx,
            &pass,
            &draws,
            &capacity.ids.view(0, &[m])?,
            ctrl,
            pos0,
            ratio,
            chain,
        )?;
        pass.level_barrier(&[ctrl])?;

        if m > 1 {
            self.encode_trunk_rollback_selected(
                ctx, &pass, state, sp, m, &accepted, &keep_rows,
            )?;
        }
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &state.dflash2, &s.dflash2)
        {
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                &dsc.aux_verify,
                m,
                Arg::Gpu(&keep_rows),
                pos0,
                0,
                &s.dequant,
            )?;
            pass.level_barrier(&[&s.dequant])?;
        }

        let rope = Rope::Delta(state.rope_delta);
        let x_staged = self.embed_paged.is_some();
        if x_staged && !in_narrow_head(pending) {
            ensure!(pos0 > 0, "a verify pass at position 0");
            self.mtp_block_caches(
                ctx,
                &pass,
                mtp,
                mst,
                &mst.hidden.view(0, &[1, wide])?,
                &capacity.ids.view(0, &[1])?,
                pos0 - 1,
                s,
                &capacity.rows(1)?,
                rope,
                &[],
                true,
            )?;
            pass.level_barrier(&[])?;
        }
        let hidden = capacity.hyper.view(0, &[m, wide])?;
        copy_row(ctx, &pass, &hidden, Arg::Gpu(&accepted), &mst.hidden)?;
        let ps = capacity.rows(m)?;
        if x_staged {
            self.embed_draws_staged(
                ctx,
                &pass,
                &draws,
                &capacity.ids.view(0, &[m])?,
                &ps,
            )?;
        }
        self.mtp_block(
            ctx,
            &pass,
            mtp,
            mst,
            &hidden,
            &draws,
            AttnPos::host(pos0),
            s,
            &ps,
            rope,
            &[],
            x_staged,
        )?;
        if chain > 0 {
            let hyper = ps
                .mtp_hyper
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("draft head without scratch"))?;
            copy_row(
                ctx,
                &pass,
                &hyper.view(0, &[m, wide])?,
                Arg::Gpu(&accepted),
                &sp.chain_in,
            )?;
            pass.level_barrier(&[&sp.chain_in])?;
            let ps1 = capacity.rows(1)?;
            let head_params = draft_params(params);
            let gated = self.draft_gated_for(chain, false);
            let mut last = sp.chain_in.view(0, &[1, wide])?;
            #[cfg(target_os = "linux")]
            let full_step_gate = gated && chain >= 3;
            #[cfg(not(target_os = "linux"))]
            let full_step_gate = false;
            if full_step_gate {
                #[cfg(target_os = "linux")]
                {
                    const GATE_SLOTS: usize = 96;
                    self.hc_read_rows_with_inject(
                        ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant, None,
                        false,
                    )?;
                    let logits0 = self.draft_head_logits(
                        ctx,
                        &pass,
                        mtp,
                        &ps1.hc.mixed,
                        sp,
                        s,
                        self.draft_wide(state),
                        None,
                    )?;
                    let out0 = sp.draft_tokens.view(0, &[1])?;
                    draft_draw(
                        ctx,
                        &pass,
                        &logits0,
                        core,
                        sp,
                        &head_params,
                        draft_step(draw0),
                        0,
                        true,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens])?;
                    let (pos0_w, blk0_w, cnt0_w) = &chain_words[0];
                    let at0 = AttnPos::gpu(pos0_w, pos0 + 1, pos0 + m, blk0_w, cnt0_w);
                    self.mtp_block(
                        ctx,
                        &pass,
                        mtp,
                        mst,
                        &last,
                        &out0,
                        at0,
                        s,
                        &ps1,
                        rope,
                        &[],
                        false,
                    )?;
                    last = hyper.view(0, &[1, wide])?;

                    self.hc_read_rows_with_inject(
                        ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant, None,
                        false,
                    )?;
                    let logits1 = self.draft_head_logits(
                        ctx,
                        &pass,
                        mtp,
                        &ps1.hc.mixed,
                        sp,
                        s,
                        self.draft_wide(state),
                        None,
                    )?;
                    let out1 = sp.draft_tokens.view(1, &[1])?;
                    draft_draw(
                        ctx,
                        &pass,
                        &logits1,
                        core,
                        sp,
                        &head_params,
                        draft_step(draw0 + 1),
                        1,
                        true,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens, &sp.draft_probs])?;

                    let mut prev_out = out1;
                    for i in 2..chain {
                        let spec_slice = sp
                            .draft_gate_specs
                            .view(i * GATE_SLOTS * 3, &[GATE_SLOTS * 3])?;
                        let ind_slice = sp
                            .draft_gate_ind
                            .view(i * GATE_SLOTS * 3, &[GATE_SLOTS * 3])?;
                        crate::kernels::spec::spec_draft_gate_many(
                            ctx,
                            &pass,
                            &sp.draft_probs,
                            &spec_slice,
                            &ind_slice,
                            i,
                            GATE_SLOTS,
                            DRAFT_MIN_PROB[1],
                            DRAFT_MIN_PROB[2],
                        )?;
                        pass.memory_barrier_indirect()?;
                        pass.begin_indirect_gate(ind_slice.binding(), GATE_SLOTS)?;

                        let (p_pos, p_blk, p_cnt) = &chain_words[i - 1];
                        let at = AttnPos::gpu(
                            p_pos,
                            pos0 + i,
                            pos0 + m + (i - 1),
                            p_blk,
                            p_cnt,
                        );
                        self.mtp_block(
                            ctx,
                            &pass,
                            mtp,
                            mst,
                            &last,
                            &prev_out,
                            at,
                            s,
                            &ps1,
                            rope,
                            &[],
                            false,
                        )?;
                        last = hyper.view(0, &[1, wide])?;
                        self.hc_read_rows_with_inject(
                            ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant,
                            None, false,
                        )?;
                        let logits = self.draft_head_logits(
                            ctx,
                            &pass,
                            mtp,
                            &ps1.hc.mixed,
                            sp,
                            s,
                            self.draft_wide(state),
                            None,
                        )?;
                        let out = sp.draft_tokens.view(i, &[1])?;
                        draft_draw(
                            ctx,
                            &pass,
                            &logits,
                            core,
                            sp,
                            &head_params,
                            draft_step(draw0 + i),
                            i,
                            true,
                        )?;
                        pass.level_barrier(&[&sp.draft_tokens, &sp.draft_probs])?;

                        let recorded = pass.end_indirect_gate();
                        ensure!(
                            recorded.len() <= GATE_SLOTS,
                            "draft chain step {i} used {} dispatches (max {GATE_SLOTS})",
                            recorded.len()
                        );
                        let mut padded = [[0u32, 1u32, 1u32]; GATE_SLOTS];
                        padded[..recorded.len()].copy_from_slice(&recorded);
                        spec_slice.write_bytes(bytemuck::cast_slice(&padded))?;
                        prev_out = out;
                    }
                }
            } else {
                for (i, (pos, block, count)) in chain_words.iter().enumerate() {
                    self.hc_read_rows_with_inject(
                        ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant, None,
                        false,
                    )?;
                    let logits = self.draft_head_logits(
                        ctx,
                        &pass,
                        mtp,
                        &ps1.hc.mixed,
                        sp,
                        s,
                        self.draft_wide(state),
                        (gated && i >= 2).then_some(i),
                    )?;
                    let out = sp.draft_tokens.view(i, &[1])?;
                    draft_draw(
                        ctx,
                        &pass,
                        &logits,
                        core,
                        sp,
                        &head_params,
                        draft_step(draw0 + i),
                        i,
                        gated,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens])?;
                    if i + 1 < chain {
                        let at =
                            AttnPos::gpu(pos, pos0 + 1 + i, pos0 + m + i, block, count);
                        self.mtp_block(
                            ctx,
                            &pass,
                            mtp,
                            mst,
                            &last,
                            &out,
                            at,
                            s,
                            &ps1,
                            rope,
                            &[],
                            false,
                        )?;
                        last = hyper.view(0, &[1, wide])?;
                    }
                }
            }
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        hidden: &Tensor,
        rows: usize,
        chain_row: usize,
        pos0: usize,
        keep: Option<&Tensor>,
        rollback: Option<(usize, usize)>,
        drafts: usize,
        params: &SamplingParams,
        draw0: usize,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.cfg;
        let wide = cfg.hc_width();
        let mtp = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head"))?;
        let mst =
            state.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head state"))?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
        let head_params = draft_params(params);
        ensure!(rows <= self.verify_max_drafts() + 1, "too many catch-up rows");
        ensure!(
            drafts == 0 || chain_row < rows,
            "drafts need a catch-up row to follow"
        );

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph draft");
        #[cfg(target_os = "linux")]
        pass.set_short();
        if let Some((accepted, m)) = rollback {
            self.encode_trunk_rollback_host(ctx, &pass, state, sp, accepted, m)?;
            pass.level_barrier(&[])?;
        }
        if let Some(keep) = keep {
            copy_words(ctx, &pass, keep, &mst.hidden)?;
        }
        if rows > 0 {
            let rope = Rope::Delta(state.rope_delta);
            let ps = capacity.rows(rows)?;
            let ids = sp.mtp_ids.view(0, &[rows])?;
            self.mtp_block(
                ctx,
                &pass,
                mtp,
                mst,
                hidden,
                &ids,
                AttnPos::host(pos0),
                s,
                &ps,
                rope,
                &[],
                self.embed_paged.is_some(),
            )?;
            if drafts > 0 {
                let hyper = ps.mtp_hyper.as_ref().expect("draft head scratch");
                let ps1 = capacity.rows(1)?;
                let mut last = hyper.view(chain_row * wide, &[1, wide])?;
                let gated = self.draft_gated_for(drafts, false);
                for i in 0..drafts {
                    self.hc_read_rows_with_inject(
                        ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant, None,
                        false,
                    )?;
                    let logits = self.draft_head_logits(
                        ctx,
                        &pass,
                        mtp,
                        &ps1.hc.mixed,
                        sp,
                        s,
                        self.draft_wide(state),
                        (gated && i >= 2).then_some(i),
                    )?;
                    let out = sp.draft_tokens.view(i, &[1])?;
                    draft_draw(
                        ctx,
                        &pass,
                        &logits,
                        core,
                        sp,
                        &head_params,
                        draft_step(draw0 + i),
                        i,
                        gated,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens])?;
                    if i + 1 < drafts {
                        self.mtp_block(
                            ctx,
                            &pass,
                            mtp,
                            mst,
                            &last,
                            &out,
                            AttnPos::host(pos0 + chain_row + 1 + i),
                            s,
                            &ps1,
                            rope,
                            &[],
                            false,
                        )?;
                        last = hyper.view(0, &[1, wide])?;
                    }
                }
            }
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_initial_dflash2(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
    ) -> Result<Vec<u32>> {
        let drafts = drafts.min(self.max_drafts());
        let hybrid = self.mtp.is_some() && state.mtp.is_some();
        if drafts == 0 && !hybrid {
            return Ok(Vec::new());
        }
        self.ensure_room(ctx, state, s, 1 + drafts)?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        if hybrid {
            sp.mtp_ids.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[first]))?;
            self.stage_draft_rows(s, &[first])?;
        }

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph dflash2_initial");
        #[cfg(target_os = "linux")]
        pass.set_short();
        if drafts > 0 {
            let df =
                self.dflash2.as_ref().ok_or_else(|| anyhow::anyhow!("no DFlash2"))?;
            let dst = state
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 state"))?;
            let dsc = s
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
            let h = self.cfg.hidden_size;
            let block_len = df.config.attn_block_len(drafts);
            let mut block_ids_host = vec![df.config.mask_token_id; block_len];
            block_ids_host[0] = first;
            dsc.block_ids
                .view(0, &[block_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids_host))?;
            if let Some(paged) = &self.embed_paged {
                paged.fill(&block_ids_host, &dsc.x.view(0, &[block_len, h])?)?;
            } else {
                self.embed_draft_rows(
                    ctx,
                    &pass,
                    &dsc.block_ids.view(0, &[block_len])?,
                    &dsc.x.view(0, &[block_len, h])?,
                )?;
                pass.level_barrier(&[&dsc.x])?;
            }
            let rng_step = dst.next_rng_step(drafts);
            df.encode_draft_block(
                ctx,
                &pass,
                dst,
                dsc,
                &self.lm_head,
                self.draft_wide(state),
                &dsc.block_ids,
                Pos::host(state.pos),
                0,
                drafts,
                params,
                rng_step,
                &sp.draft_tokens,
                &sp.draft_probs,
                &sp.dists,
                &s.dequant,
            )?;
            if hybrid {
                pass.level_barrier(&[&s.dequant])?;
            }
        }
        if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
            let capacity = s
                .prefill
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
            let wide = self.cfg.hc_width();
            self.mtp_block_caches(
                ctx,
                &pass,
                mtp,
                mst,
                &mst.hidden.view(0, &[1, wide])?,
                &sp.mtp_ids.view(0, &[1])?,
                state.pos - 1,
                s,
                &capacity.rows(1)?,
                Rope::Delta(state.rope_delta),
                &[],
                self.embed_paged.is_some(),
            )?;
        }
        s.sync.signal_done(&pass)?;
        let done = pass.end()?.commit()?.wait_retain_polled()?;
        if self.profile {
            let t = done.timing()?;
            eprintln!(
                "profile dflash2 initial drafts={drafts}: gpu {:.2} ms",
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
            if let Ok(mut g) = DRAFT_GPU_END.lock() {
                *g = Some(t.gpu_end_secs);
            }
        }
        self.collect_dflash2_proposals(sp, drafts)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash2_selected<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        pos0: usize,
        pending: u32,
        m: usize,
        chain: usize,
        params: &SamplingParams,
        x_pre_staged: bool,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let ratio = cfg.indexer.compress_ratio;
        let df = self.dflash2.as_ref().ok_or_else(|| anyhow::anyhow!("no DFlash2"))?;
        let dst = state
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no DFlash2 state"))?;
        let dsc =
            s.dflash2.as_ref().ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
        let verify_limit = self.verify_max_drafts();
        let chain_limit = self.max_drafts();
        ensure!(
            (1..=verify_limit + 1).contains(&m) && chain <= chain_limit,
            "dflash2 pass for {m} rows and {chain} proposals"
        );
        ensure!(
            pos0 + m + chain <= state.capacity(),
            "no room for the DFlash2 draft block"
        );
        let ctrl = &sp.ctrl;
        let accepted = ctrl_word(ctrl, SLOT_ACCEPTED)?;
        let keep_rows = ctrl_word(ctrl, SLOT_KEEP)?;
        let slot0_pos =
            if chain > 0 { Some(ctrl_word(ctrl, slot_pos(0))?) } else { None };

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph dflash2_draft");
        #[cfg(target_os = "linux")]
        pass.set_short();
        let draws = sp.verify_tokens.view(0, &[m])?;
        spec_accept(
            ctx,
            &pass,
            &draws,
            &capacity.ids.view(0, &[m])?,
            ctrl,
            pos0,
            ratio,
            chain,
        )?;
        pass.level_barrier(&[ctrl])?;

        self.encode_trunk_rollback_selected(
            ctx, &pass, state, sp, m, &accepted, &keep_rows,
        )?;
        df.materialize_ctx(
            ctx,
            &pass,
            dst,
            dsc,
            &dsc.aux_verify,
            m,
            Arg::Gpu(&keep_rows),
            pos0,
            0,
            &s.dequant,
        )?;

        if let Some(pos_word) = slot0_pos {
            let block_len = df.config.attn_block_len(chain);
            if !x_pre_staged {
                fill_block_ids_u32(
                    ctx,
                    &pass,
                    Some(&draws),
                    &dsc.block_ids,
                    Arg::Gpu(&accepted),
                    df.config.mask_token_id,
                    block_len,
                )?;
                pass.level_barrier(&[&dsc.block_ids])?;
                self.embed_draft_rows(
                    ctx,
                    &pass,
                    &dsc.block_ids.view(0, &[block_len])?,
                    &dsc.x.view(0, &[block_len, h])?,
                )?;
                pass.level_barrier(&[&dsc.x])?;
            }
            let base_pos = Pos::gpu(&pos_word, pos0 + 1, pos0 + m);
            let rng_step = dst.next_rng_step(chain);
            df.encode_draft_block(
                ctx,
                &pass,
                dst,
                dsc,
                &self.lm_head,
                self.draft_wide(state),
                &dsc.block_ids,
                base_pos,
                0,
                chain,
                params,
                rng_step,
                &sp.draft_tokens,
                &sp.draft_probs,
                &sp.dists,
                &s.dequant,
            )?;
        }
        if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
            let wide = cfg.hc_width();
            let rope = Rope::Delta(state.rope_delta);
            let x_staged = self.embed_paged.is_some();
            pass.level_barrier(&[&s.dequant])?;
            if x_staged && !in_narrow_head(pending) {
                ensure!(pos0 > 0, "a verify pass at position 0");
                self.mtp_block_caches(
                    ctx,
                    &pass,
                    mtp,
                    mst,
                    &mst.hidden.view(0, &[1, wide])?,
                    &capacity.ids.view(0, &[1])?,
                    pos0 - 1,
                    s,
                    &capacity.rows(1)?,
                    rope,
                    &[],
                    true,
                )?;
                pass.level_barrier(&[])?;
            }
            let hidden = capacity.hyper.view(0, &[m, wide])?;
            copy_row(ctx, &pass, &hidden, Arg::Gpu(&accepted), &mst.hidden)?;
            let ps = capacity.rows(m)?;
            if x_staged {
                self.embed_draws_staged(
                    ctx,
                    &pass,
                    &draws,
                    &capacity.ids.view(0, &[m])?,
                    &ps,
                )?;
            }
            self.mtp_block_caches(
                ctx,
                &pass,
                mtp,
                mst,
                &hidden,
                &draws,
                pos0,
                s,
                &ps,
                rope,
                &[],
                x_staged,
            )?;
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    fn encode_trunk_rollback_only<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        accepted: usize,
        m: usize,
    ) -> Result<EncodedPass<'a>> {
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph dflash2_rollback");
        #[cfg(target_os = "linux")]
        pass.set_short();
        self.encode_trunk_rollback_host(ctx, &pass, state, sp, accepted, m)?;
        if let Some(mst) = &state.mtp {
            let capacity = s
                .prefill
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
            let wide = self.cfg.hc_width();
            let keep = capacity.hyper.view(accepted * wide, &[wide])?;
            copy_words(ctx, &pass, &keep, &mst.hidden)?;
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        let core = &s.core;
        let s = &mut s.scratch;
        ensure!(
            state.spec.is_none(),
            "draft_initial during a pending speculative step"
        );
        ensure!(state.pos > 0, "draft_initial before any token was fed");
        state.draft_vocab.note(state.pos, &[first]);
        let use_dflash2 = state.use_dflash2();
        state.last_draft_dflash2 = use_dflash2;
        if use_dflash2 {
            return self.draft_initial_dflash2(ctx, state, s, first, drafts, params);
        }
        let wide = self.cfg.hc_width();
        let drafts = drafts.min(self.max_drafts());
        self.ensure_room(ctx, state, s, 1 + drafts)?;
        let hidden = state
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no draft head state"))?
            .hidden
            .view(0, &[1, wide])?;
        let mtp_draw0 = match &state.hybrid {
            Some(h) => h.next_mtp_rng_step(drafts),
            None => step0,
        };
        let encoded = self.encode_draft(
            ctx,
            state,
            s,
            core,
            &hidden,
            1,
            0,
            state.pos - 1,
            None,
            None,
            drafts,
            params,
            mtp_draw0,
        )?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        sp.mtp_ids.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[first]))?;
        self.stage_draft_rows(s, &[first])?;
        let done = encoded.commit()?.wait_retain_polled()?;
        if self.profile {
            let t = done.timing()?;
            eprintln!(
                "profile draft initial drafts={drafts}: gpu {:.2} ms",
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
            if let Ok(mut g) = DRAFT_GPU_END.lock() {
                *g = Some(t.gpu_end_secs);
            }
        }
        if drafts == 0 {
            return Ok(Vec::new());
        }
        let tokens = sp.draft_tokens.to_u32()?[..drafts].to_vec();
        if !self.draft_gated_for(drafts, false) {
            return Ok(tokens);
        }
        Ok(gate_proposals(tokens, &sp.draft_probs.to_f32()?[..drafts]))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphBatchScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let core = &s.core;
        let s = &mut s.scratch;
        ensure!(state.spec.is_none(), "verify while a speculative step is pending");
        let verify_limit = self.verify_max_drafts();
        ensure!(
            drafts.len() <= verify_limit,
            "{} drafts exceed {verify_limit}",
            drafts.len()
        );
        ensure!(s.spec.is_some() && self.has_drafter(), "verify without a draft head");
        let mut tokens = Vec::with_capacity(drafts.len() + 1);
        tokens.push(pending);
        tokens.extend_from_slice(drafts);
        let m = tokens.len();
        let chain = next_drafts.min(self.max_drafts());
        self.ensure_room(ctx, state, s, m)?;
        let s = &*s;
        let capacity = s.prefill.as_ref().expect("prefill scratch just ensured");
        let ps = capacity.chunk(&tokens)?.for_verify(s)?;
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple) {
            self.stage_ngram(w, p, &tokens, pst.hist)?;
        }
        let pos_before = state.pos;
        let hist_before = state.ple.as_ref().map(|p| p.hist);
        #[cfg(target_os = "linux")]
        let ahead = Self::take_verify_ahead(ctx, state, m, params, step0)?;
        #[cfg(not(target_os = "linux"))]
        let ahead: Option<EncodedPass<'a>> = None;
        let encoded = match ahead {
            Some(encoded) => encoded,
            None => self.encode_batch(
                ctx,
                state,
                s,
                core,
                &ps,
                BatchMode::Verify { params, step0 },
            )?,
        };
        let committed = encoded.commit()?;
        state.pos += m;
        if let Some(pst) = &mut state.ple {
            pst.hist = NgramHasher::advance(pst.hist, &tokens);
        }
        state.conv_slot = 1 - state.conv_slot;

        let verified_dflash2 = state.last_draft_dflash2;
        let drafted_dflash2 = state.use_dflash2();
        let (done, sampled, draft) = if drafted_dflash2
            && let (Some(df), Some(paged)) = (&self.dflash2, &self.embed_paged)
            && state.draft_vocab.wide(pos_before)
        {
            let done = committed.wait_retain_polled()?;
            let sampled =
                s.spec.as_ref().expect("spec scratch").verify_tokens.to_u32()?[..m]
                    .to_vec();
            if chain > 0 {
                let gpu_accepted = sampled
                    .iter()
                    .zip(&tokens[1..])
                    .take_while(|(draw, draft)| draw == draft)
                    .count();
                let dsc = s
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
                let block_len = df.config.attn_block_len(chain);
                let mut block_ids_host = vec![df.config.mask_token_id; block_len];
                block_ids_host[0] = sampled[gpu_accepted];
                dsc.block_ids
                    .view(0, &[block_len])?
                    .write_bytes(bytemuck::cast_slice(&block_ids_host))?;
                paged.fill(
                    &block_ids_host,
                    &dsc.x.view(0, &[block_len, self.cfg.hidden_size])?,
                )?;
            }
            let draft = self
                .encode_dflash2_selected(
                    ctx, state, s, pos_before, pending, m, chain, params, true,
                )?
                .commit()?;
            (done, sampled, draft)
        } else {
            let draft_pass = if drafted_dflash2 {
                self.encode_dflash2_selected(
                    ctx, state, s, pos_before, pending, m, chain, params, false,
                )?
            } else {
                let mtp_draw0 = match &state.hybrid {
                    Some(h) => h.next_mtp_rng_step(chain),
                    None => step0 + m,
                };
                self.encode_draft_selected(
                    ctx, state, s, core, pos_before, pending, m, chain, params,
                    mtp_draw0,
                )?
            };
            queue_draft(
                committed,
                draft_pass,
                &s.spec.as_ref().expect("spec scratch").verify_tokens,
                m,
                || {},
            )?
        };
        let verify_gpu_end = if self.profile {
            let t = done.timing()?;
            let gap = DRAFT_GPU_END
                .lock()
                .ok()
                .and_then(|g| *g)
                .map_or(f64::NAN, |end| (t.gpu_start_secs - end) * 1e3);
            eprintln!(
                "profile verify m={m}: gpu {:.2} ms, started {gap:.3} ms after draft ended",
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
            Some(t.gpu_end_secs)
        } else {
            None
        };
        state.spec = Some(SpecPending {
            pos_before,
            hist_before,
            tokens,
            sampled: sampled.clone(),
            uses_penalties: params.uses_penalties(),
            chain,
            verified_dflash2,
            drafted_dflash2,
            verify_gpu_end,
        });
        Ok((sampled, draft))
    }

    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        let core = &s.core;
        let s = &mut s.scratch;
        let pending = state.spec.take().ok_or_else(|| {
            anyhow::anyhow!("finish_speculation without a verify pass")
        })?;
        let m = pending.tokens.len();
        let rb = RollbackState::from_step(
            pending.pos_before,
            m,
            0,
            &pending.sampled,
            accepted,
        )?;
        let gpu_accepted = pending
            .sampled
            .iter()
            .zip(&pending.tokens[1..])
            .take_while(|(draw, draft)| draw == draft)
            .count();
        ensure!(
            accepted <= gpu_accepted,
            "accepted {accepted} rows but only {gpu_accepted} drafts were confirmed"
        );
        let chain = pending.chain;
        state.draft_vocab.note(pending.pos_before + 1, &pending.sampled[..=accepted]);
        state.pos = rb.new_pos;
        state.last_verified_dflash2 = pending.verified_dflash2;
        state.last_draft_dflash2 = pending.drafted_dflash2;
        if let (Some(pst), Some(before)) = (&mut state.ple, pending.hist_before) {
            pst.hist = NgramHasher::advance(before, &pending.tokens[..=accepted]);
        }
        if pending.uses_penalties {
            core.sampler.uncount_rejected(&pending.sampled, rb.kept);
        }

        if !propose {
            self.collect_drafts(s, draft, 0, &pending)?;
            if accepted < gpu_accepted {
                let s = &*s;
                if pending.drafted_dflash2 || self.mtp.is_none() {
                    self.encode_trunk_rollback_only(ctx, state, s, accepted, m)?
                        .commit()?
                        .wait()?;
                } else {
                    let capacity = s
                        .prefill
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
                    let wide = self.cfg.hc_width();
                    let hidden = capacity.hyper.view(0, &[1, wide])?;
                    let keep = capacity.hyper.view(accepted * wide, &[wide])?;
                    self.encode_draft(
                        ctx,
                        state,
                        s,
                        core,
                        &hidden,
                        0,
                        0,
                        pending.pos_before,
                        Some(&keep),
                        Some((accepted, m)),
                        0,
                        &SamplingParams::greedy(),
                        0,
                    )?
                    .commit()?
                    .wait()?;
                }
            }
            return Ok(Vec::new());
        }
        ensure!(
            accepted == gpu_accepted,
            "the step continues past a row the GPU did not confirm"
        );
        if chain == 0 {
            self.collect_drafts(s, draft, 0, &pending)?;
            return Ok(Vec::new());
        }
        #[cfg(target_os = "linux")]
        self.encode_verify_ahead(
            ctx,
            state,
            s,
            core,
            chain,
            accepted + 1,
            m,
            pending.drafted_dflash2,
            &draft,
        )?;
        self.collect_drafts(s, draft, chain, &pending)
    }

    // --- continuous batching (rows::DeviceGraph) ---------------------------

    /// Whether continuous batching supports parked successor steps (including
    /// models with PLE, via `bs.sync` right before the first n-gram gather).
    pub(crate) fn supports_rows_parking(&self) -> bool {
        self.max_batch_rows() > 0
    }

    /// Encodes a continuous batch over [`rows::Layout`] into an open
    /// [`ComputePass`], writing vocab-sized F32 logits for all `layout.len()`
    /// rows into `batch_scratch.buffers().logits`. Callers with a PLE layer
    /// must stage the batch's n-gram inputs first via
    /// [`Self::stage_batch_inputs`].
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        layout: rows::Layout<'_, Qwen4ExpGraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let runs: Vec<(&Qwen4ExpGraphState, usize, usize)> =
            layout.runs().map(|r| (r.state, r.offset, r.len)).collect();
        self.encode_batch_runs_parked(ctx, bs, runs, layout.len(), ids, None)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    /// Callers with a PLE layer must stage the batch's n-gram inputs first via
    /// [`Self::stage_batch_runs`].
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        runs: Vec<(&Qwen4ExpGraphState, usize, usize)>,
        total_len: usize,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        self.encode_batch_runs_parked(ctx, bs, runs, total_len, ids, None)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    /// When `park` is `Some(value)`, encodes `bs.sync.encode_wait(&pass, value)`
    /// right before the first n-gram gather so the embedding and earlier layers
    /// overlap host n-gram staging, mirroring `src/qwen4exp/batch.rs`.
    pub(crate) fn encode_batch_runs_parked<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        runs: Vec<(&Qwen4ExpGraphState, usize, usize)>,
        total_len: usize,
        ids: &Tensor,
        mut park: Option<u64>,
    ) -> Result<ComputePass<'c>> {
        let layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
        };
        let m = layout.len();
        ensure!(m > 0, "empty batch layout");
        ensure!(
            m <= bs.prefill.m,
            "batch of {m} rows exceeds batch scratch capacity {}",
            bs.prefill.m
        );
        ensure!(
            ids.dtype() == DType::U32 && ids.shape() == [m],
            "batch ids {:?} {:?} do not match {m} rows",
            ids.dtype(),
            ids.shape()
        );
        for run in layout.runs() {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batch run {}..{} exceeds session capacity {}",
                run.state.pos,
                run.state.pos + run.len,
                run.state.capacity
            );
            ensure!(
                run.state.pos as i64 + run.state.rope_delta >= 0,
                "batch rotary position {} + {} is negative",
                run.state.pos,
                run.state.rope_delta
            );
        }

        let ps = bs.prefill.rows(m)?;
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pass = begin_batched(ctx, m)?;
        pass.set_label("qwen4exp graph batch");
        #[cfg(target_os = "linux")]
        pass.set_short();

        ensure!(
            self.embed_paged.is_none(),
            "batched decode over a paged token embedding"
        );
        embed_rows(ctx, &pass, &self.embed_tokens, ids, &ps.x)?;
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let dequant = &bs.scratch.dequant;
        for (li, layer) in self.layers.iter().enumerate() {
            if let (Some(w), Some(p)) = (&layer.ple, &ps.ple) {
                if let Some(value) = park.take() {
                    // First use of host-staged data: the n-gram rows. The
                    // embedding and any earlier layers ran while the host read
                    // the previous step's draws and staged them.
                    bs.sync.encode_wait(&pass, value)?;
                }
                let ple = cfg.ple.as_ref().expect("PLE weights without PLE config");
                let wide = cfg.hc_width();
                let eps = cfg.rms_norm_eps;
                self.gather_ngram(ctx, &pass, w, p, m)?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &w.norm_query,
                    &p.query_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.emb, &p.query_n])?;
                project_mat(ctx, &pass, &p.emb, &w.key_proj, &p.key, dequant)?;
                project_mat(ctx, &pass, &p.emb, &w.value_proj, &p.value, dequant)?;
                pass.level_barrier(&[&p.key, &p.value])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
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
                    ctx, &pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
                )?;
                pass.level_barrier(&[&p.gated])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &p.gated,
                    &w.norm_conv,
                    &p.gated_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.gated_n])?;
                for run in layout.runs() {
                    let pst = run
                        .state
                        .ple
                        .as_ref()
                        .context("PLE weights without PLE state")?;
                    for within in 0..run.len {
                        let r = run.offset + within;
                        ple::ple_conv1d_step(
                            ctx,
                            &pass,
                            &pst.conv_windows[run.state.conv_slot],
                            &p.gated_n.view(r * wide, &[wide])?,
                            &w.conv_w,
                            &p.gated.view(r * wide, &[wide])?,
                            &ps.hyper.view(r * wide, &[wide])?,
                            ple.ngram_size,
                        )?;
                        if within + 1 < run.len {
                            pass.level_barrier(&[
                                &ps.hyper,
                                &pst.conv_windows[run.state.conv_slot],
                            ])?;
                        }
                    }
                }
                pass.level_barrier(&[&ps.hyper])?;
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                dequant,
                None,
                false,
            )?;
            let hc_target =
                Some(HcInjectTarget { hyper: &ps.hyper, inj: &ps.hc.inj, g });
            let mixer_injected = match &layer.mixer {
                MixerW::Gdn(w) => self.gdn_batch_rows(
                    ctx, &pass, w, li, &layout, &ps, dequant, hc_target,
                )?,
                MixerW::Attn(w) => self.attn_batch_rows(
                    ctx, &pass, w, li, &layout, &ps, bs, dequant, hc_target,
                )?,
            };
            if mixer_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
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
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                &ps.hc,
                m,
                dequant,
                None,
                false,
            )?;
            let moe_injected = prefill_moe(
                ctx,
                &pass,
                &moe_dims(cfg),
                &layer.ffn,
                &PrefillMoeIo {
                    x: &ps.hc.mixed,
                    out: &ps.branch_out,
                    stack: &ps.stack,
                    mlp_gate: &ps.mlp_gate,
                    mlp_up: &ps.mlp_up,
                    mlp_act: &ps.mlp_act,
                    dequant,
                    hc_inject: hc_target,
                },
                &ps.moe,
            )?;
            if moe_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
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
            }
        }

        self.hc_read_rows_with_inject(
            ctx,
            &pass,
            &self.final_mixer,
            &ps.hyper,
            &ps.hc,
            m,
            dequant,
            None,
            false,
        )?;
        let logits = bs.core.batch_logits.view(0, &[m, cfg.vocab_size])?;
        project_mat(ctx, &pass, &ps.hc.mixed, &self.lm_head, &logits, dequant)?;
        pass.level_barrier(&[&logits])?;
        if let Some(mtp) = &self.mtp
            && layout.runs().all(|r| r.len == 1 && r.state.pos >= 1)
        {
            self.mtp_rows(ctx, &pass, mtp, &layout, &bs.scratch, &ps, ids)?;
        }
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_rows_cache_writes(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        rows: &[(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)],
        theta: f32,
        dequant: &Tensor,
        ps: &PrefillScratch,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let idx = &cfg.indexer;
        let ratio = idx.compress_ratio;
        let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
        let nh = idx.n_heads;
        let qk_width = (nh + 1) * INDEXER_D;

        project_mat(ctx, pass, &ps.hc.mixed, &w.k_proj, &ps.k_new, dequant)?;
        project_mat(ctx, pass, &ps.hc.mixed, &w.v_proj, &ps.v_new, dequant)?;
        project_mat(ctx, pass, &ps.hc.mixed, &w.indexer.qk_proj, &ps.idx_qk, dequant)?;
        pass.level_barrier(&[&ps.k_new, &ps.v_new, &ps.idx_qk])?;

        let mut scatter_written: Vec<&Tensor> = Vec::with_capacity(rows.len() * 3);
        for (r, &(k_cache, v_cache, idx_keys, _, pos, rope_delta)) in
            rows.iter().enumerate()
        {
            ensure!(
                pos as i64 + rope_delta >= 0,
                "rotary position {pos} + {rope_delta} is negative"
            );
            k_norm_rope_scatter_decode(
                ctx,
                pass,
                &ps.k_new.view(r * nkv * hd, &[nkv, hd])?,
                &w.k_norm,
                k_cache,
                rot,
                pos,
                theta,
                eps,
                rope_delta,
            )?;
            scatter_kv(
                ctx,
                pass,
                v_cache,
                &ps.v_new.view(r * nkv * hd, &[nkv, hd])?,
                pos,
            )?;
            let idx_qk = ps.idx_qk.view(r * qk_width, &[qk_width])?;
            qsa::qsa_scatter_keys(ctx, pass, &idx_qk, idx_keys, nh, pos)?;
            scatter_written.push(&k_cache.values);
            scatter_written.push(&v_cache.values);
            scatter_written.push(idx_keys);
        }
        pass.level_barrier(&scatter_written)?;

        let mut completed_blk_keys: Vec<&Tensor> = Vec::new();
        for &(_, _, idx_keys, blk_keys, pos, rope_delta) in rows {
            let len = pos + 1;
            if len.is_multiple_of(ratio) {
                qsa::qsa_block_keys(
                    ctx,
                    pass,
                    idx_keys,
                    &w.indexer.k_norm,
                    blk_keys,
                    ratio,
                    len / ratio - 1,
                    1,
                    rot,
                    theta,
                    eps,
                    Rope::Delta(rope_delta),
                )?;
                completed_blk_keys.push(blk_keys);
            }
        }
        if !completed_blk_keys.is_empty() {
            pass.level_barrier(&completed_blk_keys)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        layout: &ExecLayout<'_>,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        ids: &Tensor,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (h, g, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        let wide = cfg.hc_width();
        let m = layout.len();
        let hidden_in = ps
            .mtp_hidden_in
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft head without prefill scratch"))?;
        let hyper = ps
            .mtp_hyper
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft head without scratch"))?;
        ensure!(
            hidden_in.shape() == [m, wide] && hyper.shape() == [m, wide],
            "draft head scratch is not {m} rows wide"
        );
        let msts = layout
            .runs()
            .map(|r| r.state.mtp.as_ref())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| anyhow::anyhow!("draft head weights without head state"))?;
        for (r, mst) in msts.iter().enumerate() {
            copy_words(ctx, pass, &mst.hidden, &hidden_in.view(r * wide, &[wide])?)?;
        }
        pass.level_barrier(&[hidden_in])?;
        let theta = self.mtp_theta();

        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hidden_in,
            &mtp.norm_hidden,
            &ps.hc.hn,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        embed_rows(ctx, pass, &self.embed_tokens, ids, &ps.x)?;
        pass.level_barrier(&[&ps.hc.hn, &ps.x])?;
        let hn_streams = ps.hc.hn.view(0, &[m * g, h])?;
        let hyper_streams = hyper.view(0, &[m * g, h])?;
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

        let MixerW::Attn(w) = &mtp.layer.mixer else {
            bail!("draft head block is not attention")
        };
        let attn: Vec<(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)> = layout
            .runs()
            .zip(&msts)
            .map(|(r, mst)| {
                let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } =
                    &mst.layer
                else {
                    bail!("draft head state is not attention")
                };
                Ok((
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    r.state.pos - 1,
                    r.state.rope_delta,
                ))
            })
            .collect::<Result<_>>()?;
        self.hc_read_rows_with_inject(
            ctx,
            pass,
            &mtp.layer.attn_hc,
            hyper,
            &ps.hc,
            m,
            &s.dequant,
            None,
            false,
        )?;
        self.attn_rows_cache_writes(ctx, pass, w, &attn, theta, &s.dequant, ps)?;

        let mut hidden_written: Vec<&Tensor> = Vec::with_capacity(msts.len());
        for (r, mst) in msts.iter().enumerate() {
            copy_words(ctx, pass, &ps.hyper.view(r * wide, &[wide])?, &mst.hidden)?;
            hidden_written.push(&mst.hidden);
        }
        pass.level_barrier(&hidden_written)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_batch_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        layer: usize,
        layout: &ExecLayout<'_>,
        ps: &PrefillScratch,
        dequant: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let dim_v = heads * cfg.linear_value_head_dim;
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
            dequant,
        )?;
        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;

        // Collect per-row state/window bindings; runs with multiple tokens
        // execute sequentially on their own state to preserve token order.
        let run_states: Vec<(&Tensor, &Tensor, usize, usize)> = layout
            .runs()
            .map(|run| match &run.state.layers[layer] {
                LayerState::Gdn { state, conv_windows } => {
                    Ok((state, &conv_windows[run.state.conv_slot], run.offset, run.len))
                }
                LayerState::Attn { .. } => {
                    bail!("row {}: layer {layer} state is not recurrent", run.offset)
                }
            })
            .collect::<Result<_>>()?;

        let all_single = run_states.iter().all(|&(_, _, _, len)| len == 1);
        #[cfg(target_os = "linux")]
        let did_fused_step = if all_single
            && let Some((st0, win0, off0, _)) = run_states.first()
        {
            let ok = crate::kernels::gdn::gdn_step_conv_gated_fused(
                ctx,
                pass,
                &ps.qkv.view(*off0 * c, &[c])?,
                win0,
                &w.conv_w,
                &ps.a.view(*off0 * heads, &[heads])?,
                &ps.b.view(*off0 * heads, &[heads])?,
                &w.a_log,
                &w.dt_bias,
                st0,
                &ps.z.view(*off0 * dim_v, &[dim_v])?,
                &w.norm_w,
                &ps.gdn_gated.view(*off0 * dim_v, &[dim_v])?,
                self.gdn_scale,
                cfg.linear_num_key_heads,
                cfg.rms_norm_eps,
                self.gdn_gate,
            )?;
            if ok {
                for &(st, win, off, _) in run_states.iter().skip(1) {
                    let row_ok = crate::kernels::gdn::gdn_step_conv_gated_fused(
                        ctx,
                        pass,
                        &ps.qkv.view(off * c, &[c])?,
                        win,
                        &w.conv_w,
                        &ps.a.view(off * heads, &[heads])?,
                        &ps.b.view(off * heads, &[heads])?,
                        &w.a_log,
                        &w.dt_bias,
                        st,
                        &ps.z.view(off * dim_v, &[dim_v])?,
                        &w.norm_w,
                        &ps.gdn_gated.view(off * dim_v, &[dim_v])?,
                        self.gdn_scale,
                        cfg.linear_num_key_heads,
                        cfg.rms_norm_eps,
                        self.gdn_gate,
                    )?;
                    ensure!(row_ok, "gdn_step_conv_gated_fused disagreed on row {off}");
                }
            }
            ok
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let did_fused_step = false;

        if !did_fused_step {
            let max_within =
                run_states.iter().map(|&(_, _, _, l)| l).max().unwrap_or(0);
            for within in 0..max_within {
                for &(st, win, off, len) in &run_states {
                    if within >= len {
                        continue;
                    }
                    let r = off + within;
                    conv1d_step(
                        ctx,
                        pass,
                        win,
                        &ps.qkv.view(r * c, &[c])?,
                        &w.conv_w,
                        &ps.qkv_conv.view(r * c, &[c])?,
                    )?;
                    if !all_single {
                        pass.level_barrier(&[&ps.qkv_conv, win])?;
                        gdn_step_gated_fused(
                            ctx,
                            pass,
                            &ps.qkv_conv.view(r * c, &[c])?,
                            &ps.a.view(r * heads, &[heads])?,
                            &ps.b.view(r * heads, &[heads])?,
                            &w.a_log,
                            &w.dt_bias,
                            st,
                            &ps.z.view(r * dim_v, &[dim_v])?,
                            &w.norm_w,
                            &ps.gdn_gated.view(r * dim_v, &[dim_v])?,
                            self.gdn_scale,
                            cfg.linear_num_key_heads,
                            cfg.rms_norm_eps,
                            self.gdn_gate,
                        )?;
                        pass.level_barrier(&[&ps.gdn_gated, st])?;
                    }
                }
                if all_single {
                    pass.level_barrier(&[&ps.qkv_conv])?;
                    for &(st, _, off, _) in &run_states {
                        gdn_step_gated_fused(
                            ctx,
                            pass,
                            &ps.qkv_conv.view(off * c, &[c])?,
                            &ps.a.view(off * heads, &[heads])?,
                            &ps.b.view(off * heads, &[heads])?,
                            &w.a_log,
                            &w.dt_bias,
                            st,
                            &ps.z.view(off * dim_v, &[dim_v])?,
                            &w.norm_w,
                            &ps.gdn_gated.view(off * dim_v, &[dim_v])?,
                            self.gdn_scale,
                            cfg.linear_num_key_heads,
                            cfg.rms_norm_eps,
                            self.gdn_gate,
                        )?;
                    }
                }
            }
        }
        pass.level_barrier(&[&ps.gdn_gated])?;
        self.project_branch_out(
            ctx,
            pass,
            &ps.gdn_gated,
            &w.out_proj,
            &ps.branch_out,
            Some(dequant),
            layout.len(),
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_batch_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        layer: usize,
        layout: &ExecLayout<'_>,
        ps: &PrefillScratch,
        bs: &Qwen4ExpGraphBatchScratch,
        dequant: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let idx = &cfg.indexer;
        let ratio = idx.compress_ratio;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = idx.n_heads;
        let qk_width = (nh + 1) * INDEXER_D;

        let mut attn_rows: Vec<(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)> =
            Vec::with_capacity(layout.len());
        for run in layout.runs() {
            let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } =
                &run.state.layers[layer]
            else {
                bail!("attention row over a recurrent layer's state at layer {layer}");
            };
            for within in 0..run.len {
                attn_rows.push((
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    run.state.pos + within,
                    run.state.rope_delta,
                ));
            }
        }
        ensure!(
            attn_rows.len() <= bs.row_attn.len(),
            "more attention rows ({}) than batch scratch ({})",
            attn_rows.len(),
            bs.row_attn.len()
        );

        let grouped = gguf_project_sets(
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
                dequant,
            )?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                dequant,
            )?;
        }
        pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;

        let q = |r: usize| ps.q.view(r * nq * hd, &[nq, hd]);
        let idx_q = |r: usize| ps.idx_q.view(r * nh * INDEXER_D, &[nh, INDEXER_D]);
        let idx_qk = |r: usize| ps.idx_qk.view(r * qk_width, &[qk_width]);
        let attn_o = |r: usize| ps.attn_o.view(r * nq * hd, &[nq, hd]);

        let mut prep_written: Vec<&Tensor> =
            Vec::with_capacity(3 + attn_rows.len() * 3);
        prep_written.extend_from_slice(&[&ps.q, &ps.gate, &ps.idx_q]);
        for (r, &(k_cache, v_cache, idx_keys, _, pos, rope_delta)) in
            attn_rows.iter().enumerate()
        {
            let qg_r = ps.qg.view(r * nq * 2 * hd, &[nq, 2 * hd])?;
            let q_r = q(r)?;
            let gate_r = ps.gate.view(r * nq * hd, &[nq, hd])?;
            let k_r = ps.k_new.view(r * nkv * hd, &[nkv, hd])?;
            let v_r = ps.v_new.view(r * nkv * hd, &[nkv, hd])?;
            let idx_qk_r = idx_qk(r)?;
            let idx_q_r = idx_q(r)?;
            #[cfg(target_os = "linux")]
            let did_fused_prep = crate::kernels::attention::attn_qkv_qsa_prep_q8(
                ctx,
                pass,
                &qg_r,
                &w.q_norm,
                &q_r,
                &gate_r,
                &k_r,
                &w.k_norm,
                k_cache,
                &v_r,
                v_cache,
                &idx_qk_r,
                &w.indexer.q_norm,
                &idx_q_r,
                idx_keys,
                nq,
                nh,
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
                    ctx, pass, &qg_r, &w.q_norm, &q_r, &gate_r, rot, pos, theta, eps,
                    rope_delta,
                )?;
                k_norm_rope_scatter_decode(
                    ctx, pass, &k_r, &w.k_norm, k_cache, rot, pos, theta, eps,
                    rope_delta,
                )?;
                scatter_kv(ctx, pass, v_cache, &v_r, pos)?;
                qsa::qsa_prep_q(
                    ctx,
                    pass,
                    &idx_qk_r,
                    &w.indexer.q_norm,
                    &idx_q_r,
                    nh,
                    rot,
                    pos,
                    theta,
                    eps,
                    Rope::Delta(rope_delta),
                )?;
                qsa::qsa_scatter_keys(ctx, pass, &idx_qk_r, idx_keys, nh, pos)?;
            }
            prep_written.push(&k_cache.values);
            prep_written.push(&v_cache.values);
            prep_written.push(idx_keys);
        }
        pass.level_barrier(&prep_written)?;

        let mut completed_blk_keys: Vec<&Tensor> = Vec::new();
        for &(_, _, idx_keys, blk_keys, pos, rope_delta) in &attn_rows {
            let len = pos + 1;
            if len.is_multiple_of(ratio) {
                qsa::qsa_block_keys(
                    ctx,
                    pass,
                    idx_keys,
                    &w.indexer.k_norm,
                    blk_keys,
                    ratio,
                    len / ratio - 1,
                    1,
                    rot,
                    theta,
                    eps,
                    Rope::Delta(rope_delta),
                )?;
                completed_blk_keys.push(blk_keys);
            }
        }
        if !completed_blk_keys.is_empty() {
            pass.level_barrier(&completed_blk_keys)?;
        }

        let is_sparse = |row: &(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)| {
            row.4 + 1 > idx.dense_limit()
        };
        let mut sparse_scores: Vec<&Tensor> = Vec::new();
        for (r, &(k_cache, v_cache, _, blk_keys, pos, _)) in
            attn_rows.iter().enumerate()
        {
            let rs = &bs.row_attn[r];
            if pos + 1 > idx.dense_limit() {
                qsa::qsa_scores(
                    ctx,
                    pass,
                    &idx_q(r)?,
                    blk_keys,
                    &rs.qsa.scores,
                    nh,
                    qsa::visible_blocks(pos, ratio),
                    pos,
                    ratio,
                )?;
                sparse_scores.push(&rs.qsa.scores);
            } else {
                sdpa_decode(
                    ctx,
                    pass,
                    &q(r)?,
                    k_cache,
                    v_cache,
                    &attn_o(r)?,
                    pos + 1,
                    self.attn_scale,
                    Some((&rs.sdpa_partials, &rs.sdpa_stats)),
                )?;
            }
        }
        if !sparse_scores.is_empty() {
            pass.level_barrier(&sparse_scores)?;
            let mut sparse_sel: Vec<&Tensor> =
                Vec::with_capacity(sparse_scores.len() * 2);
            for (r, row) in
                attn_rows.iter().enumerate().filter(|(_, row)| is_sparse(row))
            {
                let rs = &bs.row_attn[r];
                let pos = row.4;
                qsa::qsa_select_blocks(
                    ctx,
                    pass,
                    &rs.qsa.scores,
                    &rs.qsa.sel,
                    &rs.qsa.n_sel,
                    1,
                    qsa::visible_blocks(pos, ratio),
                    pos,
                    ratio,
                    idx.block_topk(),
                )?;
                sparse_sel.push(&rs.qsa.sel);
                sparse_sel.push(&rs.qsa.n_sel);
            }
            pass.level_barrier(&sparse_sel)?;
            for (r, &(k_cache, v_cache, _, _, pos, _)) in
                attn_rows.iter().enumerate().filter(|(_, row)| is_sparse(row))
            {
                let rs = &bs.row_attn[r];
                qsa::qsa_attention(
                    ctx,
                    pass,
                    &q(r)?,
                    k_cache,
                    v_cache,
                    &rs.qsa.sel,
                    &rs.qsa.n_sel,
                    &attn_o(r)?,
                    &rs.qsa.split_scratch(),
                    1,
                    idx.block_topk(),
                    ratio,
                    pos,
                    self.attn_scale,
                )?;
            }
        }
        pass.level_barrier(&[&ps.attn_o])?;
        sigmoid_mul_bf16(ctx, pass, &ps.gate, &ps.attn_o, &ps.attn_gated)?;
        pass.level_barrier(&[&ps.attn_gated])?;
        self.project_branch_out(
            ctx,
            pass,
            &ps.attn_gated,
            &w.o_proj,
            &ps.branch_out,
            Some(dequant),
            attn_rows.len(),
            hc_inject,
        )
    }
}
