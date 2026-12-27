//! Standalone Graph IR execution engine for GLM 5.3 Flash (`glm5-next` GGUF
//! and `glm5_next` oMLX / MLX safetensors), driven directly by a validated
//! [`ModelGraphSpec`].
//!
//! This module drives Lily's native GLM 5.3 Vulkan kernels directly from
//! [`ModelGraphSpec`] and [`crate::glm53::config::Config`] metadata with zero
//! dependency on `crate::glm53::Glm53Model` or `crate::glm53::engine::*`.
//!
//! All fast paths from the dedicated GLM 5.3 backend are preserved verbatim:
//! - Zero-copy `gguf::Mapped::map` weight loading for GGUF checkpoints and
//!   direct `QWeight::from_mlx` loading via [`crate::glm53::mlx::MlxReader`]
//!   for oMLX / MLX safetensors directories (zero GGUF repacking).
//! - F32 activations, 4-stream mHC (`glm53::hc_post_mix`, `hc_pre2`, `hc_mean`),
//!   `glm53::kda` (which takes `kda_wy` at `m > 32` without a snapshot),
//!   absorbed GLM DSA (`gemv_with_chunked` / `gemm_with` for `k_b` / `v_b`,
//!   `DsaScratch::sessions` for multi-session decode batches, and
//!   `glm53::dsa_attend` with `5..=8` row chunking onto SIMT `m <= 4` so verify
//!   rows stay bit-exact against 1-row decode).
//! - MoE FFN (`glm53::router_topk`, `deepseek4::x_f16_iq2` +
//!   `glm53::moe_gate_up_xh` for `IQ2_XXS` at `m <= MAX_ROWS`,
//!   `glm53::moe_grouped_dot` for GGUF prefill, and `glm53::moe_down` fused
//!   with the shared expert output).
//! - Projection dispatch via `gemv_sets_chunked` (`GemvMode::Standard`) for
//!   `m <= MAX_ROWS`, shared `glm53::to_bf16` + `glm53::gemm_bx` when
//!   `m > MAX_ROWS` and `ctx.matrix_units()` holds, and `glm53::gemm_bf16_m8` /
//!   `glm53::gemm` (`sgemm_m8` on M4).
//! - [`PREFILL_CHUNK`] = 2048 with 1-layer-per-pass prefill pipelining (max 2
//!   passes in flight) and the 4-cut decode/verify pass schedule
//!   (`[0, 2, n/3, 2n/3]`).
//! - Continuous batching via [`crate::engine::rows::{BatchScratch, Layout}`] up
//!   to [`MAX_ROWS`] (8) rows, recurrent-state persistence with
//!   single-allocation `blit_tensors` snapshots/restores, Linux `-mu{}-m8{}`
//!   checkpoint-id gating, and memory accounting matching `Glm53Model`.
//! - Speculative decoding supporting built-in chained MTP (`blk.45`), external
//!   DFlash2 parallel block-diffusion drafting, reactive [`HybridDrafter`]
//!   switching, `ContextCopy` point-mass draft distributions, KDA row-0
//!   snapshot/replay rollback, and DSA incomplete-pool tail reconstruction.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;

use crate::dflash2::{
    DFlash2Config, DFlash2Scratch, DFlash2Snapshot, DFlash2State, DFlash2Weights,
    Proposals as DfProposals, VerifyCost, dflash2_dir_from_env, resolve_dflash2_pack,
};
use crate::engine::cache::{blit_tensors, host_copy};
use crate::engine::memory::SessionFit;
use crate::engine::proposals::Proposals;
use crate::engine::{
    LoadOptions, PrefixVisitor, ScratchApi, Segment, checkpoint, expect_layout_end,
    rows,
};
use crate::generate::completed_verification;
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::glm53::config::{ARCH as GLM53_ARCH, Config, LayerKind};
use crate::glm53::mlx::{MlxReader, dir_checkpoint_id};
use crate::glm53::{schema, tokenizer};
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::spec::{ModelGraphSpec, strip_weight_suffix};
use crate::kernels::elementwise::{ARGMAX_GROUPS, copy_words};
use crate::kernels::glm53::{
    self as k, GemvLayout, GemvMode, KdaInputs, KdaParams, PoolParams, QWeight, Rows,
};
use crate::kernels::projection::{
    ProjectionRows, gemv_sets_chunked, gemv_with_chunked, row_chunks,
};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, VerifyBarriers, VerifySampling,
    draft_params, draft_step, sample_draft_prob_f32,
};
use crate::kernels::{Arg, Pos};
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext, PendingPass};
use crate::safetensors::Checkpoint;
use crate::spec::accept::{RollbackState, use_spec_sampling};
use crate::spec::control::{
    DrafterKind, HybridDrafter, dflash2_hybrid_env, draft_gate_env,
};
use crate::tensor::{DType, Tensor};

/// Accepted `arch_family` name for HuggingFace / oMLX GLM 5.3 Flash specs.
const GLM53_ARCH_MLX: &str = "glm5_next";

/// Prompt prefill chunk size (projections on the matrix units).
pub(crate) const PREFILL_CHUNK: usize = 2048;

/// Maximum verify / exact-GEMV rows one decode or verify step takes without
/// switching to the prefill GEMM/MoE path (`8` rows).
pub(crate) const MAX_ROWS: usize = k::GEMV_MAX_ROWS_WIDE;

/// Maximum speculative draft tokens verified or chained in one step.
pub(crate) const MAX_DRAFTS: usize = MAX_ROWS - 1;

/// Minimum raw MTP confidence for proposing the first greedy draft (`j == 0`).
const DRAFT_MIN_PROB: f32 = 0.3;

/// Marginal probability floors for chained greedy drafts (`j >= 1`).
const CHAIN_MIN_CUM_PROB: f32 = 0.12;
const CHAIN_MIN_SLOT_PROB: f32 = 0.20;

/// Selects the kept prefix of chained MTP proposals: keeps the full chain
/// under stochastic sampling (`T > 0`) so Leviathan-Chen speculative sampling
/// retains full acceptance; under greedy decoding (when `min_prob > 0.0`) gates
/// slot `0` on `p_0 >= min_prob` and chained slots `j >= 1` on cumulative and
/// per-slot probability floors.
fn filter_proposals(
    ids: &[u32],
    probs: &[f32],
    min_prob: f32,
    stochastic: bool,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut cum_prob = 1.0f32;
    let chain_cum_floor = min_prob.min(CHAIN_MIN_CUM_PROB);
    let chain_slot_floor = min_prob.min(CHAIN_MIN_SLOT_PROB);
    for (j, (&id, &p)) in ids.iter().zip(probs).enumerate() {
        if !stochastic && min_prob > 0.0 {
            cum_prob *= p;
            let keep = if j == 0 {
                cum_prob >= min_prob
            } else {
                cum_prob >= chain_cum_floor && p >= chain_slot_floor
            };
            if !keep {
                break;
            }
        }
        out.push(id);
    }
    out
}

/// Converts one Q8_0 block (f16 scale, 32 int8) into a Q4_0 block (f16 scale,
/// 16 bytes of nibbles: value `j` low, `j + 16` high), matching llama.cpp's
/// `quantize_row_q4_0_ref`.
fn q8_0_to_q4_0(b: &[u8], out: &mut [u8]) {
    let d8 = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    let x: [f32; 32] = std::array::from_fn(|i| d8 * f32::from(b[2 + i] as i8));
    let max =
        x.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    let q = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
    for j in 0..16 {
        out[2 + j] = q(x[j]) | (q(x[j + 16]) << 4);
    }
}

/// Returns the mapped/uploaded weight buffers plus `generated` (the Q4_0 draft
/// head) once if it is not already present.
fn weight_inventory(mapped: &[Buffer], generated: Option<&Tensor>) -> Vec<Buffer> {
    let mut all = mapped.to_vec();
    if let Some(t) = generated {
        let b = t.shared_buffer();
        if !all.iter().any(|x| std::ptr::eq::<GpuBuffer>(&**x, &*b)) {
            all.push(b);
        }
    }
    all
}

/// Source of slot `r` (`0..new_pos % 4`) of a trunk DSA layer's incomplete
/// indexer pool after rolling back a verify pass at `pos0` to `new_pos`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DsaTailSource {
    /// Kept from the pre-verify `(tail_k, tail_g)` buffer at slot `r`.
    PreVerify(usize),
    /// Taken from the verify pass's raw `(ik, ig)` at verify row `row`.
    VerifyRow(usize),
}

/// Plans which source populates each slot `0..new_pos % 4` of a trunk DSA
/// layer's `(tail_k, tail_g)` after rolling back a verify pass starting at
/// `pos0` to `new_pos`. Empty when `new_pos % 4 == 0`.
fn dsa_tail_plan(pos0: usize, new_pos: usize) -> Vec<DsaTailSource> {
    let rem = new_pos % 4;
    if rem == 0 {
        return Vec::new();
    }
    let pool_start = (new_pos / 4) * 4;
    (0..rem)
        .map(|r| {
            let p = pool_start + r;
            if p < pos0 {
                DsaTailSource::PreVerify(r)
            } else {
                DsaTailSource::VerifyRow(p - pos0)
            }
        })
        .collect()
}

/// Builds the `count` dense-window row lists (`[count][s]`, padded with
/// `u32::MAX`) for chained MTP steps at positions `p .. p + count`.
fn mtp_sel_rows(
    mtp_min: Option<usize>,
    p: usize,
    count: usize,
    limit: usize,
) -> Vec<u32> {
    let s = limit.next_multiple_of(8);
    let base_min = mtp_min.unwrap_or(p);
    let mut rows = vec![u32::MAX; count * s];
    for j in 0..count {
        let pj = p + j;
        let first = base_min.max((pj + 1).saturating_sub(limit));
        let dst = &mut rows[j * s..(j + 1) * s];
        for (slot, row) in (first..=pj).enumerate() {
            dst[slot] = row as u32;
        }
    }
    rows
}

/// Copies `bytes` between host-visible shared tensors while the GPU is idle on
/// both ranges.
fn copy_host_bytes(src: &Tensor, from: usize, dst: &Tensor, to: usize, bytes: usize) {
    assert!(from + bytes <= src.byte_len() && to + bytes <= dst.byte_len());
    // SAFETY: both tensors are host-visible shared storage and the caller
    // guarantees the GPU is idle on both ranges.
    unsafe {
        core::ptr::copy_nonoverlapping(
            src.contents_ptr().add(from),
            dst.contents_ptr().add(to),
            bytes,
        );
    }
}

/// Fails if any token id is outside the model vocabulary.
fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

/// Writes `words` to the start of a U32 GPU tensor and zeroes the tail.
fn write_words(t: &Tensor, words: &[u32]) -> Result<()> {
    ensure!(t.dtype() == DType::U32, "staging words into a {:?} tensor", t.dtype());
    ensure!(
        words.len() <= t.numel(),
        "{} words do not fit a tensor of {}",
        words.len(),
        t.numel()
    );
    let mut all = vec![0u32; t.numel()];
    all[..words.len()].copy_from_slice(words);
    t.write_bytes(bytemuck::cast_slice(&all))
}

/// Resolves a spec tensor reference (with or without trailing `.weight`) to an
/// exact GGUF tensor name.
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

/// Resolves a required spec tensor reference to an exact GGUF tensor name.
fn resolve_tensor_name(gguf: &Gguf, raw: &str, role: &str) -> Result<String> {
    resolve_optional_name(gguf, raw)
        .with_context(|| format!("GGUF has no tensor for {role} (spec name {raw:?})"))
}

/// Validates a `ModelGraphSpec` against a parsed GLM 5.3 Flash [`Config`].
fn validate_spec_against_config(spec: &ModelGraphSpec, cfg: &Config) -> Result<()> {
    ensure!(
        spec.arch_family == GLM53_ARCH || spec.arch_family == GLM53_ARCH_MLX,
        "Glm53GraphExec expected arch_family {GLM53_ARCH:?} or {GLM53_ARCH_MLX:?}, got {:?}",
        spec.arch_family
    );
    ensure!(
        spec.dims.num_layers == cfg.n_trunk || spec.dims.num_layers == cfg.n_layer,
        "spec num_layers {} does not match GLM 5.3 trunk {} or total {}",
        spec.dims.num_layers,
        cfg.n_trunk,
        cfg.n_layer
    );
    ensure!(
        spec.layer_schedule.len() == spec.dims.num_layers,
        "spec layer_schedule len {} does not match num_layers {}",
        spec.layer_schedule.len(),
        spec.dims.num_layers
    );
    ensure!(
        spec.dims.hidden_size == cfg.hidden && spec.dims.vocab_size == cfg.vocab,
        "spec dims (hidden={}, vocab={}) do not match GLM 5.3 (hidden={}, vocab={})",
        spec.dims.hidden_size,
        spec.dims.vocab_size,
        cfg.hidden,
        cfg.vocab
    );
    ensure!(
        spec.dims.num_attention_heads == cfg.n_head,
        "spec num_attention_heads {} does not match GLM 5.3 {}",
        spec.dims.num_attention_heads,
        cfg.n_head
    );
    Ok(())
}

/// Element counts of every recurrent state tensor, in fixed snapshot order.
fn recurrent_shapes(cfg: &Config) -> impl Iterator<Item = usize> + '_ {
    cfg.kinds.iter().flat_map(|kind| match kind {
        LayerKind::Kda => [
            3 * (cfg.kda_conv - 1) * cfg.kda_projection(),
            cfg.kda_heads * cfg.kda_dim * cfg.kda_dim,
        ],
        LayerKind::Dsa => [4 * cfg.indexer_dim; 2],
    })
}

/// GPU bytes of one session's caches, recurrent state, optional DFlash2 KV
/// ring, and `checkpoints` snapshots of the recurrent state (matching
/// `crate::glm53::engine`).
fn session_size(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
    draft: u64,
) -> Option<u64> {
    let c = (capacity.max(4) as u128).next_multiple_of(4);
    let recurrent = 4 * recurrent_shapes(cfg).sum::<usize>() as u128 + draft as u128;
    let dsa = cfg.kinds.iter().filter(|&&k| k == LayerKind::Dsa).count() as u128;
    let prefix = 2 * dsa * (c * cfg.kv_lora as u128 + c / 4 * cfg.indexer_dim as u128);
    let scores = 4 * PREFILL_CHUNK as u128 * (c / 4 + 1);
    u64::try_from(
        recurrent.checked_mul(checkpoints as u128 + 1)?.checked_add(prefix + scores)?,
    )
    .ok()
}

/// Computes the fitted context/capacity budget for a compressed-KV GLM 5.3
/// executor when `options.memory_limit` is set (matching
/// `SessionFit::for_compressed`).
fn compute_session_fit(
    ctx: &MetalContext,
    exec: &Glm53GraphExec,
    options: &LoadOptions,
) -> Result<Option<SessionFit>> {
    let Some(limit) = options.memory_limit else {
        return Ok(None);
    };
    #[cfg(target_os = "linux")]
    let limit = crate::engine::memory::cap_limit_to_working_set(
        limit,
        ctx.recommended_working_set() as u64,
    );
    let checkpoints = options.session_checkpoints.unwrap_or(
        crate::engine::memory::CHECKPOINTS_PER_SESSION
            + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
    );
    let before = ctx.current_allocated();
    ensure!((before as u64) < limit, "model weights exceed the memory limit");
    let scratch =
        crate::experts::expert_cache::plan::scratch_bytes(ctx, before, || {
            exec.new_batch_scratch(ctx, exec.prefill_rows)
        })?;
    let room = limit.saturating_sub(before as u64).saturating_sub(scratch);
    let draft = exec.dflash2.as_ref().map_or(Ok(0), |df| df.config.ring_bytes())?;
    let cost = |n: usize| {
        let capacity =
            n.checked_add(exec.verify_max_rows)?.checked_next_multiple_of(4)?;
        let live = session_size(&exec.cfg, capacity, checkpoints, draft)?;
        let scores =
            (capacity as u64 / 4 + 1).checked_mul(4 * exec.prefill_rows as u64)?;
        let reserve = live.checked_add(scores)?;
        (reserve <= room).then_some(SessionFit { limit, context: n, capacity, reserve })
    };
    let mut lo = 512usize;
    let mut hi = exec.context_cap;
    ensure!(
        lo <= hi && cost(lo).is_some(),
        "weights, scratch and a 512-token session exceed the memory limit"
    );
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if cost(mid).is_some() {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    cost(lo).map(Some).context("session size overflow")
}

/// Single-weight chunked exact GEMV helper.
fn gemv_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    gemv_sets_chunked(ctx, pass, &[(w, y)], x, m)
}

/// Loads a 3D per-head MLX projection (`embed_q` = `[H, kv_lora, key_dim]` or
/// `unembed_out` = `[H, value_dim, kv_lora]`), transposing the last two dims
/// per head if an unquantized checkpoint stores them swapped.
fn mlx_head_3d(
    r: &mut MlxReader<'_>,
    base: &str,
    heads: usize,
    rows_per_head: usize,
    cols: usize,
) -> Result<QWeight> {
    let w_name = format!("{base}.weight");
    if r.has(&format!("{base}.scales")) {
        return r.qweight(base, cols, heads * rows_per_head);
    }
    let wm = r.meta(&w_name)?;
    if wm.shape == [heads, rows_per_head, cols]
        || wm.shape == [heads * rows_per_head, cols]
    {
        return r.qweight(base, cols, heads * rows_per_head);
    }
    if wm.shape == [heads, cols, rows_per_head] {
        let (_s, vals) = r.read_as_f32_vec(&w_name)?;
        let mut out = vec![0u16; heads * rows_per_head * cols];
        for h in 0..heads {
            let src_base = h * cols * rows_per_head;
            let dst_base = h * rows_per_head * cols;
            for row in 0..rows_per_head {
                for col in 0..cols {
                    out[dst_base + row * cols + col] =
                        bf16::from_f32(vals[src_base + col * rows_per_head + row])
                            .to_bits();
                }
            }
        }
        let t = r.alloc_bytes(
            bytemuck::cast_slice(&out),
            &[heads * rows_per_head * cols],
            DType::BF16,
        )?;
        return QWeight::new(t, GgmlType::Bf16, cols, heads * rows_per_head);
    }
    bail!(
        "{w_name}: unexpected shape {:?} (expected [{heads}, {rows_per_head}, {cols}] or transposed)",
        wm.shape
    );
}

/// Reads GLM 5.3 `self_attn.conv1d.weight` (`[3 * proj, conv]`) and splits it
/// into `(q_conv, k_conv, v_conv)` F32 tensors on the GPU.
fn mlx_kda_conv(
    r: &mut MlxReader<'_>,
    name: &str,
    proj: usize,
    conv: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (_shape, vals) = r.read_as_f32_vec(name)?;
    let per = proj * conv;
    ensure!(
        vals.len() == 3 * per,
        "{name}: {} elements, expected 3 * {proj} * {conv} = {}",
        vals.len(),
        3 * per
    );
    let q = r.alloc_f32(&vals[0..per], &[per])?;
    let k = r.alloc_f32(&vals[per..2 * per], &[per])?;
    let v = r.alloc_f32(&vals[2 * per..3 * per], &[per])?;
    Ok((q, k, v))
}

struct HcW {
    fn_w: QWeight,
    scale: Tensor,
    base: Tensor,
}

struct KdaW {
    q: QWeight,
    k: QWeight,
    v: QWeight,
    f_a: QWeight,
    f_b: QWeight,
    beta: QWeight,
    g_a: QWeight,
    g_b: QWeight,
    out: QWeight,
    q_conv: Tensor,
    k_conv: Tensor,
    v_conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    o_norm: Tensor,
}

struct IndexerW {
    q_b: QWeight,
    k: QWeight,
    proj: QWeight,
    gate: QWeight,
    norm_w: Tensor,
    norm_b: Tensor,
    ape: Tensor,
}

struct DsaW {
    q_a: QWeight,
    q_a_norm: Tensor,
    q_b: QWeight,
    kv_a: QWeight,
    kv_a_norm: Tensor,
    k_b: QWeight,
    v_b: QWeight,
    out: QWeight,
    indexer: Option<IndexerW>,
}

// Keep attention descriptors inline in LayerW for each decode traversal.
#[allow(clippy::large_enum_variant)]
enum AttnW {
    Kda(KdaW),
    Dsa(DsaW),
}

// Boxing MoE would add an indirection for every layer after the dense prefix.
#[allow(clippy::large_enum_variant)]
enum FfnW {
    Dense {
        gate: QWeight,
        up: QWeight,
        down: QWeight,
    },
    Moe {
        router: QWeight,
        bias: Tensor,
        gate: QWeight,
        up: QWeight,
        down: QWeight,
        sh_gate: QWeight,
        sh_up: QWeight,
        sh_down: QWeight,
    },
}

struct LayerW {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    hc: Option<[HcW; 2]>,
    attn: AttnW,
    ffn: FfnW,
}

/// The MTP block's own weights besides its layer's (`blk.45.nextn.*`).
struct NextnW {
    eh_proj: QWeight,
    enorm: Tensor,
    hnorm: Tensor,
    shared_head_norm: Tensor,
}

/// Verify pass metadata held until `finish_speculation` resolves `accepted`.
struct VerifiedRows {
    pos: usize,
    rows: usize,
    draws: Vec<u32>,
    next_drafts: usize,
    params: SamplingParams,
    step0: usize,
    verified_dflash2: bool,
}

/// Per-KDA-layer raw projection inputs for verify rows `1..rows - 1`
/// (`MAX_ROWS - 2` rows), replayed from the row-0 snapshot in
/// `finish_speculation` when `0 < accepted < rows - 1`.
struct KdaReplay {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    beta: Tensor,
}

/// Per-trunk-DSA-layer pre-verify `(tail_k, tail_g)` and verify raw `(ik, ig)`
/// rows `0..rows - 1` so `finish_speculation` can reconstruct the incomplete
/// indexer pool's tail on partial rollbacks.
struct DsaTailSave {
    tail_k: Tensor,
    tail_g: Tensor,
    ik: Tensor,
    ig: Tensor,
}

/// Which rows' logits a forward step computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Logits {
    None,
    Last,
    All,
}

/// One contiguous run of rows belonging to a single session inside a packed
/// activation tensor.
#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Glm53GraphState,
    offset: usize,
    len: usize,
}

impl ExecRun<'_> {
    /// Returns the original buffer when `offset == 0`, otherwise a view at
    /// `offset * width` of length `len * width`.
    fn packed<'a>(&self, t: &'a Tensor, width: usize) -> Result<Cow<'a, Tensor>> {
        if self.offset == 0 {
            Ok(Cow::Borrowed(t))
        } else {
            Ok(Cow::Owned(t.view(self.offset * width, &[self.len * width])?))
        }
    }
}

/// Packed run layout decoupled from `crate::engine::rows::Layout` so both
/// `rows::DeviceGraph` and direct `encode_batch` callers share one encoder.
struct ExecLayout<'a> {
    runs: Vec<ExecRun<'a>>,
    total_len: usize,
    sessions: bool,
}

impl<'a> ExecLayout<'a> {
    fn sequence(state: &'a Glm53GraphState, len: usize) -> Self {
        Self {
            runs: vec![ExecRun { state, offset: 0, len }],
            total_len: len,
            sessions: false,
        }
    }

    fn from_rows_layout(layout: &rows::Layout<'a, Glm53GraphState>) -> Self {
        let sessions = matches!(layout, rows::Layout::Sessions(_));
        let runs: Vec<ExecRun<'a>> = layout
            .runs()
            .map(|r| ExecRun { state: r.state, offset: r.offset, len: r.len })
            .collect();
        let total_len = layout.len();
        Self { runs, total_len, sessions }
    }
}

/// Standalone GLM 5.3 Flash execution engine driven by a validated
/// [`ModelGraphSpec`].
pub(crate) struct Glm53GraphExec {
    cfg: Config,
    checkpoint_id: String,
    fit: Option<SessionFit>,
    mapped: Option<Mapped>,
    extra_buffers: Vec<Buffer>,
    stop_ids: Vec<u32>,
    layers: Vec<LayerW>,
    nextn: NextnW,
    embed: QWeight,
    output: QWeight,
    /// Output head requantized to Q4_0 for MTP/DFlash2 drafting only
    /// ([`Self::build_draft_head`]).
    draft_head: Option<QWeight>,
    output_norm: Tensor,
    /// Optional external DFlash2 parallel block-diffusion drafter.
    dflash2: Option<Box<DFlash2Weights>>,
    /// Whether the built-in MTP block (`blk.45`) is enabled (standalone or as
    /// hybrid fallback when `dflash2` is also loaded).
    mtp: bool,
    /// Maximum neural draft tokens proposed per step (`0..=MAX_DRAFTS`).
    draft_depth: usize,
    /// Minimum raw softmax probability required to propose greedy MTP drafts.
    draft_min_prob: f32,
    /// Whether DFlash2 selector confidence gating (`LILY_DRAFT_GATE`) is active.
    draft_gate: bool,
    prefill_rows: usize,
    verify_max_rows: usize,
    context_cap: usize,
}

impl Glm53GraphExec {
    /// Opens and zero-copy maps a GLM 5.3 Flash GGUF checkpoint using the
    /// validated [`ModelGraphSpec`] and default [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, &LoadOptions::default())
    }

    /// Opens and zero-copy maps a GLM 5.3 Flash GGUF checkpoint using the
    /// validated [`ModelGraphSpec`], configuring MTP, optional DFlash2,
    /// `draft_head`, and `memory_limit` session fitting from `options`.
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        let cfg = Config::from_gguf(gguf)?;
        validate_spec_against_config(spec, &cfg)?;
        schema::validate(gguf, &cfg)?;
        let generation = checkpoint::file_generation(&gguf.path)?;
        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(std::rc::Rc::new))
            .transpose()?;
        let mapped = Mapped::map(ctx, gguf)?.with_lora(lora_set.clone());

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let q = |s: &str| mapped.q(&n(s));
            let f = |s: &str| mapped.f32(&n(s));
            let hc = if il < cfg.n_trunk {
                let side = |p: &str| -> Result<HcW> {
                    Ok(HcW {
                        fn_w: q(&format!("hc_{p}_fn.weight"))?,
                        scale: f(&format!("hc_{p}_scale.weight"))?,
                        base: f(&format!("hc_{p}_base.weight"))?,
                    })
                };
                Some([side("attn")?, side("ffn")?])
            } else {
                None
            };
            let attn = match cfg.kinds[il] {
                LayerKind::Kda => AttnW::Kda(KdaW {
                    q: q("kda_q.weight")?,
                    k: q("kda_k.weight")?,
                    v: q("kda_v.weight")?,
                    f_a: q("kda_f_a.weight")?,
                    f_b: q("kda_f_b.weight")?,
                    beta: q("kda_beta.weight")?,
                    g_a: q("kda_g_a.weight")?,
                    g_b: q("kda_g_b.weight")?,
                    out: q("kda_output.weight")?,
                    q_conv: f("kda_q_conv.weight")?,
                    k_conv: f("kda_k_conv.weight")?,
                    v_conv: f("kda_v_conv.weight")?,
                    a_log: f("kda_a_log.weight")?,
                    dt_bias: f("kda_dt_bias.weight")?,
                    o_norm: f("kda_o_norm.weight")?,
                }),
                LayerKind::Dsa => AttnW::Dsa(DsaW {
                    q_a: q("attn_q_a.weight")?,
                    q_a_norm: f("attn_q_a_norm.weight")?,
                    q_b: q("attn_q_b.weight")?,
                    kv_a: q("attn_kv_a_mqa.weight")?,
                    kv_a_norm: f("attn_kv_a_norm.weight")?,
                    k_b: q("attn_k_b.weight")?,
                    v_b: q("attn_v_b.weight")?,
                    out: q("attn_output.weight")?,
                    indexer: if il < cfg.n_trunk {
                        Some(IndexerW {
                            q_b: q("indexer.attn_q_b.weight")?,
                            k: q("indexer.attn_k.weight")?,
                            proj: q("indexer.proj.weight")?,
                            gate: q("indexer.pool_gate.weight")?,
                            norm_w: f("indexer.k_norm.weight")?,
                            norm_b: f("indexer.k_norm.bias")?,
                            ape: mapped.bytes(&n("indexer.pool_ape.weight"))?,
                        })
                    } else {
                        None
                    },
                }),
            };
            let ffn = if cfg.is_moe(il) {
                FfnW::Moe {
                    router: q("ffn_gate_inp.weight")?,
                    bias: f("exp_probs_b.bias")?,
                    gate: q("ffn_gate_exps.weight")?,
                    up: q("ffn_up_exps.weight")?,
                    down: q("ffn_down_exps.weight")?,
                    sh_gate: q("ffn_gate_shexp.weight")?,
                    sh_up: q("ffn_up_shexp.weight")?,
                    sh_down: q("ffn_down_shexp.weight")?,
                }
            } else {
                FfnW::Dense {
                    gate: q("ffn_gate.weight")?,
                    up: q("ffn_up.weight")?,
                    down: q("ffn_down.weight")?,
                }
            };
            layers.push(LayerW {
                attn_norm: f("attn_norm.weight")?,
                ffn_norm: f("ffn_norm.weight")?,
                hc,
                attn,
                ffn,
            });
        }

        let embed_name =
            resolve_tensor_name(gguf, &spec.embeddings.embed_tokens, "embed_tokens")?;
        let embed = mapped.q(&embed_name)?;
        let output_name = match &spec.embeddings.lm_head {
            Some(raw) => resolve_tensor_name(gguf, raw, "lm_head")?,
            None => "output.weight".to_string(),
        };
        let output = mapped.q(&output_name)?;
        let output_norm_name =
            resolve_tensor_name(gguf, &spec.embeddings.final_norm, "final_norm")?;
        let output_norm = mapped.f32(&output_norm_name)?;
        let mn = |s: &str| format!("blk.{}.nextn.{s}", cfg.mtp_layer());
        let nextn = NextnW {
            eh_proj: mapped.q(&mn("eh_proj.weight"))?,
            enorm: mapped.f32(&mn("enorm.weight"))?,
            hnorm: mapped.f32(&mn("hnorm.weight"))?,
            shared_head_norm: mapped.f32(&mn("shared_head_norm.weight"))?,
        };

        let context_cap = max_seq.max(1).min(cfg.context_length);
        let checkpoint_id = checkpoint::checkpoint_identity(gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let (checkpoint_id, extra_buffers) = if let Some(ref lora) = lora_set {
            lora.finish()?;
            (format!("{checkpoint_id};lora={}", lora.identity()), lora.buffers())
        } else {
            (checkpoint_id, Vec::new())
        };
        let stop_ids = tokenizer::stop_ids(gguf).unwrap_or_else(|_| {
            if spec.dims.eos_token_ids.is_empty() {
                vec![cfg.eos, cfg.eot, cfg.eom]
            } else {
                spec.dims.eos_token_ids.clone()
            }
        });

        let mut exec = Self {
            cfg,
            checkpoint_id,
            fit: None,
            mapped: Some(mapped),
            extra_buffers,
            stop_ids,
            layers,
            nextn,
            embed,
            output,
            draft_head: None,
            output_norm,
            dflash2: None,
            mtp: false,
            draft_depth: 0,
            draft_min_prob: 0.0,
            draft_gate: cfg!(target_os = "linux") && draft_gate_env(),
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows: MAX_ROWS,
            context_cap,
        };
        exec.configure_options(ctx, options)?;
        Ok(exec)
    }

    /// Opens a GLM 5.3 Flash oMLX / MLX safetensors checkpoint directory
    /// directly via [`MlxReader`] and `QWeight::from_mlx` with zero GGUF
    /// repacking and default [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_mlx(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_mlx_with_options(ctx, dir, spec, max_seq, &LoadOptions::default())
    }

    /// Opens a GLM 5.3 Flash oMLX / MLX safetensors checkpoint directory with
    /// MTP, optional DFlash2, `draft_head`, and `memory_limit` session fitting
    /// configured from `options`.
    pub(crate) fn load_mlx_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        ensure!(
            options.lora.is_none(),
            "--lora is currently supported for GGUF GLM 5.3 checkpoints (not native MLX GLM 5.3 directories yet)"
        );
        let cfg_bytes = std::fs::read(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let cfg = Config::from_config_json(&cfg_val)?;
        validate_spec_against_config(spec, &cfg)?;
        let ckpt = Checkpoint::open(dir)?;
        let mut r = MlxReader::new(ctx, &ckpt, &cfg_val);

        let model_prefix = if r.has("language_model.model.embed_tokens.weight") {
            "language_model.model."
        } else if r.has("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if r.has("model.embed_tokens.weight") {
            "model."
        } else {
            bail!("cannot find embed_tokens.weight in {}", dir.display());
        };
        let lm_head_base = if r.has("language_model.lm_head.weight") {
            "language_model.lm_head"
        } else if r.has("model.language_model.lm_head.weight") {
            "model.language_model.lm_head"
        } else if r.has("lm_head.weight") {
            "lm_head"
        } else {
            bail!("cannot find lm_head.weight in {}", dir.display());
        };

        let h = cfg.hidden;
        let embed = r.qweight(&format!("{model_prefix}embed_tokens"), h, cfg.vocab)?;
        ensure!(
            embed.mlx.is_some() || embed.ty == GgmlType::Q8_0,
            "GLM-5.3 MLX checkpoint {model_prefix}embed_tokens must be MLX-quantized \
             (got unquantized {:?})",
            embed.ty
        );
        let output = r.qweight(lm_head_base, h, cfg.vocab)?;
        let output_norm =
            r.tensor_f32(&format!("{model_prefix}norm.weight"), Some(h))?;

        let kda_proj = cfg.kda_projection();
        let hq = cfg.n_head * cfg.key_dim;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("{model_prefix}layers.{il}.");
            let attn_norm =
                r.tensor_f32(&format!("{p}input_layernorm.weight"), Some(h))?;
            let ffn_norm =
                r.tensor_f32(&format!("{p}post_attention_layernorm.weight"), Some(h))?;
            let hc = if il < cfg.n_trunk {
                let side = |r: &mut MlxReader<'_>, kind: &str| -> Result<HcW> {
                    let hp = format!("{p}{kind}_hc");
                    Ok(HcW {
                        fn_w: r.hc_fn(
                            &format!("{hp}.fn"),
                            cfg.hc_dim(),
                            cfg.hc_mix(),
                        )?,
                        scale: r.hc_vec(&format!("{hp}.scale"), 3)?,
                        base: r.hc_vec(&format!("{hp}.base"), cfg.hc_mix())?,
                    })
                };
                Some([side(&mut r, "attn")?, side(&mut r, "ffn")?])
            } else {
                None
            };
            let attn = match cfg.kinds[il] {
                LayerKind::Kda => {
                    let sa = format!("{p}self_attn");
                    let (q_conv, k_conv, v_conv) = mlx_kda_conv(
                        &mut r,
                        &format!("{sa}.conv1d.weight"),
                        kda_proj,
                        cfg.kda_conv,
                    )?;
                    AttnW::Kda(KdaW {
                        q: r.qweight(&format!("{sa}.q_proj"), h, kda_proj)?,
                        k: r.qweight(&format!("{sa}.k_proj"), h, kda_proj)?,
                        v: r.qweight(&format!("{sa}.v_proj"), h, kda_proj)?,
                        f_a: r.qweight(
                            &format!("{sa}.forget_gate.f_a_proj"),
                            h,
                            cfg.kda_dim,
                        )?,
                        f_b: r.qweight(
                            &format!("{sa}.forget_gate.f_b_proj"),
                            cfg.kda_dim,
                            kda_proj,
                        )?,
                        beta: r.qweight(&format!("{sa}.b_proj"), h, cfg.kda_heads)?,
                        g_a: r.qweight(&format!("{sa}.g_a_proj"), h, cfg.kda_dim)?,
                        g_b: r.qweight(
                            &format!("{sa}.g_b_proj"),
                            cfg.kda_dim,
                            kda_proj,
                        )?,
                        out: r.qweight(&format!("{sa}.o_proj"), kda_proj, h)?,
                        q_conv,
                        k_conv,
                        v_conv,
                        a_log: r.tensor_f32(
                            &format!("{sa}.forget_gate.A_log"),
                            Some(cfg.kda_heads),
                        )?,
                        dt_bias: r.tensor_f32(
                            &format!("{sa}.forget_gate.dt_bias"),
                            Some(kda_proj),
                        )?,
                        o_norm: r.tensor_f32(
                            &format!("{sa}.o_norm.weight"),
                            Some(cfg.kda_dim),
                        )?,
                    })
                }
                LayerKind::Dsa => {
                    let sa = format!("{p}self_attn");
                    let indexer = if il < cfg.n_trunk {
                        let ix = format!("{sa}.indexer");
                        let ape_base = format!("{ix}.index_kpool_compress_ape");
                        let ape_name = if r.has(&format!("{ape_base}.weight")) {
                            format!("{ape_base}.weight")
                        } else {
                            ape_base
                        };
                        Some(IndexerW {
                            q_b: r.qweight(
                                &format!("{ix}.wq_b"),
                                cfg.q_lora,
                                cfg.indexer_heads * cfg.indexer_dim,
                            )?,
                            k: r.qweight(&format!("{ix}.wk"), h, cfg.indexer_dim)?,
                            proj: r.qweight(
                                &format!("{ix}.weights_proj"),
                                h,
                                cfg.indexer_heads,
                            )?,
                            gate: r.qweight(
                                &format!("{ix}.index_kpool_compress_gate"),
                                h,
                                cfg.indexer_dim,
                            )?,
                            norm_w: r.tensor_f32(
                                &format!("{ix}.k_norm.weight"),
                                Some(cfg.indexer_dim),
                            )?,
                            norm_b: r.tensor_f32(
                                &format!("{ix}.k_norm.bias"),
                                Some(cfg.indexer_dim),
                            )?,
                            ape: r.tensor_bf16(
                                &ape_name,
                                cfg.indexer_pool * cfg.indexer_dim,
                            )?,
                        })
                    } else {
                        None
                    };
                    AttnW::Dsa(DsaW {
                        q_a: r.qweight(&format!("{sa}.q_a_proj"), h, cfg.q_lora)?,
                        q_a_norm: r.tensor_f32(
                            &format!("{sa}.q_a_layernorm.weight"),
                            Some(cfg.q_lora),
                        )?,
                        q_b: r.qweight(&format!("{sa}.q_b_proj"), cfg.q_lora, hq)?,
                        kv_a: r.qweight(
                            &format!("{sa}.kv_a_proj_with_mqa"),
                            h,
                            cfg.kv_lora,
                        )?,
                        kv_a_norm: r.tensor_f32(
                            &format!("{sa}.kv_a_layernorm.weight"),
                            Some(cfg.kv_lora),
                        )?,
                        k_b: mlx_head_3d(
                            &mut r,
                            &format!("{sa}.embed_q"),
                            cfg.n_head,
                            cfg.kv_lora,
                            cfg.key_dim,
                        )?,
                        v_b: mlx_head_3d(
                            &mut r,
                            &format!("{sa}.unembed_out"),
                            cfg.n_head,
                            cfg.value_dim,
                            cfg.kv_lora,
                        )?,
                        out: r.qweight(
                            &format!("{sa}.o_proj"),
                            cfg.n_head * cfg.value_dim,
                            h,
                        )?,
                        indexer,
                    })
                }
            };
            let ffn = if cfg.is_moe(il) {
                let mp = format!("{p}mlp");
                FfnW::Moe {
                    router: r.qweight(&format!("{mp}.gate"), h, cfg.n_expert)?,
                    bias: r.tensor_f32(
                        &format!("{mp}.gate.e_score_correction_bias"),
                        Some(cfg.n_expert),
                    )?,
                    gate: r.qweight(
                        &format!("{mp}.switch_mlp.gate_proj"),
                        h,
                        cfg.n_expert * cfg.ff_expert,
                    )?,
                    up: r.qweight(
                        &format!("{mp}.switch_mlp.up_proj"),
                        h,
                        cfg.n_expert * cfg.ff_expert,
                    )?,
                    down: r.qweight(
                        &format!("{mp}.switch_mlp.down_proj"),
                        cfg.ff_expert,
                        cfg.n_expert * h,
                    )?,
                    sh_gate: r.qweight(
                        &format!("{mp}.shared_experts.gate_proj"),
                        h,
                        cfg.ff_expert,
                    )?,
                    sh_up: r.qweight(
                        &format!("{mp}.shared_experts.up_proj"),
                        h,
                        cfg.ff_expert,
                    )?,
                    sh_down: r.qweight(
                        &format!("{mp}.shared_experts.down_proj"),
                        cfg.ff_expert,
                        h,
                    )?,
                }
            } else {
                let mp = format!("{p}mlp");
                FfnW::Dense {
                    gate: r.qweight(&format!("{mp}.gate_proj"), h, cfg.ff_dense)?,
                    up: r.qweight(&format!("{mp}.up_proj"), h, cfg.ff_dense)?,
                    down: r.qweight(&format!("{mp}.down_proj"), cfg.ff_dense, h)?,
                }
            };
            layers.push(LayerW { attn_norm, ffn_norm, hc, attn, ffn });
        }

        let mp = format!("{model_prefix}layers.{}.", cfg.mtp_layer());
        let sh_norm_name = if r.has(&format!("{mp}shared_head.norm.weight")) {
            format!("{mp}shared_head.norm.weight")
        } else {
            format!("{mp}shared_head_norm.weight")
        };
        let nextn = NextnW {
            eh_proj: r.qweight(&format!("{mp}eh_proj"), 2 * h, h)?,
            enorm: r.tensor_f32(&format!("{mp}enorm.weight"), Some(h))?,
            hnorm: r.tensor_f32(&format!("{mp}hnorm.weight"), Some(h))?,
            shared_head_norm: r.tensor_f32(&sh_norm_name, Some(h))?,
        };

        let context_cap = max_seq.max(1).min(cfg.context_length);
        let checkpoint_id = dir_checkpoint_id(dir, &cfg_bytes)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let stop_ids = if spec.dims.eos_token_ids.is_empty() {
            vec![cfg.eos, cfg.eot, cfg.eom]
        } else {
            spec.dims.eos_token_ids.clone()
        };

        let mut exec = Self {
            cfg,
            checkpoint_id,
            fit: None,
            mapped: None,
            extra_buffers: r.buffers,
            stop_ids,
            layers,
            nextn,
            embed,
            output,
            draft_head: None,
            output_norm,
            dflash2: None,
            mtp: false,
            draft_depth: 0,
            draft_min_prob: 0.0,
            draft_gate: cfg!(target_os = "linux") && draft_gate_env(),
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows: MAX_ROWS,
            context_cap,
        };
        exec.configure_options(ctx, options)?;
        Ok(exec)
    }

    fn configure_options(
        &mut self,
        ctx: &MetalContext,
        options: &LoadOptions,
    ) -> Result<()> {
        let dflash2_dir = if options.mtp_drafts > 0 {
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
        if let Some(df_dir) = dflash2_dir {
            let pack = resolve_dflash2_pack(
                options.memory_limit.is_some() && !ctx.matrix_units(),
            );
            let df = DFlash2Weights::load_with_pack(ctx, &df_dir, &self.cfg, pack)?;
            ensure!(
                df.config.uses_hc_mean_capture(),
                "glm53 --dflash2 supports only bidirectional (is_causal=false) HC-mean checkpoints"
            );
            let hybrid = dflash2_hybrid_env();
            let hybrid_note = if hybrid { ", hybrid MTP fallback enabled" } else { "" };
            eprintln!(
                "glm53 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            self.draft_depth =
                options.mtp_drafts.clamp(1, df.config.max_drafts().min(MAX_DRAFTS));
            self.dflash2 = Some(Box::new(df));
            self.mtp = hybrid;
            self.build_draft_head(ctx)?;
        } else {
            self.mtp = options.mtp_drafts > 0;
            self.draft_depth = options.mtp_drafts.min(MAX_DRAFTS);
            if self.mtp {
                self.build_draft_head(ctx)?;
            }
        }
        self.draft_min_prob = DRAFT_MIN_PROB;
        self.fit = compute_session_fit(ctx, self, options)?;
        Ok(())
    }

    /// Requantizes a Q8_0 output head to Q4_0 for MTP / DFlash2 drafting only
    /// (half the bytes; verify still uses the full output head). No-op for any
    /// non-Q8_0 head.
    pub(crate) fn build_draft_head(&mut self, ctx: &MetalContext) -> Result<()> {
        let w = &self.output;
        if w.ty != GgmlType::Q8_0 {
            return Ok(());
        }
        ensure!(w.cols.is_multiple_of(32), "head rows of {} values", w.cols);
        let src = w.t.contents();
        let blocks = w.rows * w.cols / 32;
        ensure!(src.len() >= blocks * 34, "Q8_0 head of {} bytes", src.len());
        let mut dst = vec![0u8; blocks * 18];
        let threads =
            std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let per = blocks.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, out) in dst.chunks_mut(per * 18).enumerate() {
                let src = &src[t * per * 34..];
                scope.spawn(move || {
                    for (b, o) in out.chunks_mut(18).enumerate() {
                        q8_0_to_q4_0(&src[b * 34..b * 34 + 34], o);
                    }
                });
            }
        });
        self.draft_head =
            Some(QWeight::from_bytes(ctx, &dst, GgmlType::Q4_0, w.cols, w.rows)?);
        Ok(())
    }

    /// Model configuration parsed from the GGUF or `config.json`.
    #[allow(dead_code)]
    pub(crate) fn config(&self) -> &Config {
        &self.cfg
    }

    /// Maximum sequence length served by this executor.
    #[allow(dead_code)]
    pub(crate) fn max_seq(&self) -> usize {
        self.context_cap()
    }

    /// Maximum sequence length served by this executor (alias matching
    /// `Gemma4GraphExec::context_cap`).
    pub(crate) fn context_cap(&self) -> usize {
        self.fit.map_or(self.context_cap, |f| f.context)
    }

    /// Fitted memory limit in bytes, when loaded with `options.memory_limit`.
    #[allow(dead_code)]
    pub(crate) fn memory_limit(&self) -> Option<u64> {
        self.fit.map(|f| f.limit)
    }

    /// Reserved session bytes from `SessionFit`, when loaded with
    /// `options.memory_limit`.
    #[allow(dead_code)]
    pub(crate) fn acquire_reserve(&self) -> Option<u64> {
        self.fit.map(|f| f.reserve)
    }

    /// Vocabulary size.
    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    /// Stop / EOS token IDs.
    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    /// Prompt prefill chunk size.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    /// Maximum exact-GEMV / verify row width.
    #[allow(dead_code)]
    pub(crate) fn verify_max_rows(&self) -> usize {
        self.verify_max_rows
    }

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Glm53GraphState> {
        let max_capacity = self.fit.map_or(
            (self.context_cap + self.verify_max_rows).min(self.cfg.context_length),
            |f| f.capacity,
        );
        ensure!(
            capacity <= max_capacity,
            "session exceeds fitted capacity {max_capacity}"
        );
        let cap = capacity.max(4).min(max_capacity);
        let mut st = Glm53GraphState::new(ctx, &self.cfg, cap, max_capacity)?;
        if let Some(df) = &self.dflash2 {
            st.dflash2 = Some(DFlash2State::new(ctx, &df.config)?);
            st.hybrid = self.mtp.then(|| HybridDrafter::new(df.config.sliding_window));
            st.last_draft_dflash2 = true;
            st.last_verified_dflash2 = true;
        }
        Ok(st)
    }

    /// Allocates a continuous-batching scratch wrapper for `rows::DeviceGraph`.
    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Glm53GraphBatchScratch> {
        Glm53GraphBatchScratch::new(ctx, self, capacity)
    }

    fn buffer_slice(&self) -> &[Buffer] {
        match &self.mapped {
            Some(m) => m.buffers.as_slice(),
            None => self.extra_buffers.as_slice(),
        }
    }

    /// Borrowed references to every mapped or uploaded GPU weight buffer.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.buffer_slice().iter().map(Rc::as_ref).collect()
    }

    /// Owned `Rc` handles to every mapped or uploaded GPU weight buffer,
    /// deduplicated draft head, and any loaded DFlash2 weights (for
    /// `MemoryPolicy::weight_buffers`).
    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        let mut bufs = weight_inventory(
            self.buffer_slice(),
            self.draft_head.as_ref().map(|w| &w.t),
        );
        if let Some(df) = &self.dflash2 {
            bufs.extend(df.buffers.iter().cloned());
        }
        bufs
    }

    /// F16 latent rows plus the trunk's F16 pooled keys per four tokens.
    pub(crate) fn bytes_per_token(&self) -> usize {
        let dsa = self.cfg.kinds.iter().filter(|k| **k == LayerKind::Dsa).count();
        dsa * self.cfg.kv_lora * 2
            + dsa.saturating_sub(1) * self.cfg.indexer_dim * 2 / 4
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// recurrent-state snapshots (including DFlash2's sliding KV ring).
    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        let Some(draft) =
            self.dflash2.as_ref().map_or(Ok(0), |df| df.config.ring_bytes()).ok()
        else {
            return usize::MAX;
        };
        session_size(&self.cfg, capacity, checkpoints, draft)
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(usize::MAX)
    }

    /// Peak memory reserve required when rotating sessions up to `max_seq`
    /// (matching `crate::engine::memory::compressed_peak`).
    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        )
    }

    /// Peak memory reserve for session rotation with an explicit checkpoint count.
    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        let Some(capacity) =
            max_seq.max(64).checked_next_multiple_of(4).and_then(|c| c.checked_mul(2))
        else {
            return usize::MAX;
        };
        let Some(draft) =
            self.dflash2.as_ref().map_or(Ok(0), |df| df.config.ring_bytes()).ok()
        else {
            return usize::MAX;
        };
        let Some(live) = session_size(&self.cfg, capacity, checkpoints, draft) else {
            return usize::MAX;
        };
        let Some(scores) =
            (capacity as u64 / 4 + 1).checked_mul(4 * self.prefill_rows as u64)
        else {
            return usize::MAX;
        };
        live.checked_add(scores)
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(usize::MAX)
    }

    /// Maximum rows allowed in a continuous-batching pass (up to [`MAX_ROWS`]).
    /// Fitted loads reserve one live session; draft heads own shared scratch.
    pub(crate) fn max_batch_rows(&self) -> usize {
        if self.fit.is_some() || self.mtp || self.dflash2.is_some() {
            0
        } else {
            self.verify_max_rows
        }
    }

    /// Persistence format tag binding disk snapshots to this checkpoint and
    /// prefill geometry (matching `crate::glm53::engine`).
    pub(crate) fn persistence_format(&self) -> String {
        checkpoint::tag("glm53", &self.checkpoint_id, (self.prefill_rows, self.mtp))
    }

    /// Optional persistence format tag returning `None` when DFlash2 assistant
    /// state is loaded (assistant rings are not disk-persisted).
    #[allow(dead_code)]
    pub(crate) fn persistence_format_opt(&self) -> Option<String> {
        self.dflash2.is_none().then(|| self.persistence_format())
    }

    /// Reads a serialized [`Glm53GraphSnapshot`] from `r`, validating position
    /// bounds and trailing EOF against this model's geometry.
    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Glm53GraphSnapshot> {
        let pos = checkpoint::read_position(r, self.cfg.context_length)?;
        let tensors = recurrent_shapes(&self.cfg)
            .map(|n| checkpoint::read_tensor(ctx, r, n, DType::F32))
            .collect::<Result<_>>()?;
        expect_layout_end(r, "GLM53 graph snapshot")?;
        Ok(Glm53GraphSnapshot { pos, tensors, dflash2: None })
    }

    /// Begins a concurrent compute pass (or serial pass when
    /// `LILY_GLM53_SERIAL` is set).
    fn begin<'c>(&self, ctx: &'c MetalContext) -> Result<ComputePass<'c>> {
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SERIAL.get_or_init(|| std::env::var_os("LILY_GLM53_SERIAL").is_some()) {
            ctx.begin()
        } else {
            ctx.begin_concurrent()
        }
    }

    /// Feeds prompt `tokens` in chunks of [`PREFILL_CHUNK`] (using 1-layer
    /// prefill pass pipelining with max 2 passes in flight). Returns the last
    /// row's logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53GraphState,
        scratch: &mut Glm53GraphBatchScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty GLM 5.3 graph prefill");
        check_tokens(tokens, self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let n_chunks = tokens.len().div_ceil(self.prefill_rows);
        for (i, chunk) in tokens.chunks(self.prefill_rows).enumerate() {
            scratch.stage_tokens(chunk)?;
            let want =
                if logits && i + 1 == n_chunks { Logits::Last } else { Logits::None };
            let df_tail = self
                .dflash2
                .as_ref()
                .map_or(0, |df| chunk.len().min(df.config.sliding_window));
            let df_aux =
                (df_tail > 0)
                    .then(|| {
                        scratch.scratch.dflash2.as_ref().map(|dsc| {
                            (&dsc.aux_prefill, chunk.len() - df_tail, df_tail)
                        })
                    })
                    .flatten();
            let pos_before = state.pos;
            let sc = &scratch.scratch;
            self.run_rows(
                ctx,
                state,
                sc,
                &scratch.core,
                chunk.len(),
                want,
                None,
                df_aux,
                |pass| {
                    if df_tail > 0
                        && let (Some(df), Some(dst), Some(dsc)) =
                            (&self.dflash2, &state.dflash2, &sc.dflash2)
                    {
                        df.materialize_ctx(
                            ctx,
                            pass,
                            dst,
                            dsc,
                            &dsc.aux_prefill,
                            df_tail,
                            Arg::Const(df_tail),
                            pos_before + chunk.len() - df_tail,
                            0,
                            &sc.dflash2_dequant,
                        )?;
                    }
                    Ok(())
                },
            )?;
            state.pos += chunk.len();
        }
        if logits { Ok(Some(scratch.core.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state.pos`,
    /// and returns the resulting vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53GraphState,
        scratch: &mut Glm53GraphBatchScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        check_tokens(&[token], self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        scratch.stage_tokens(&[token])?;
        let sc = &scratch.scratch;
        let df_aux = sc.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        let pos_before = state.pos;
        self.run_rows(
            ctx,
            state,
            sc,
            &scratch.core,
            1,
            Logits::Last,
            None,
            df_aux,
            |pass| {
                if let (Some(df), Some(dst), Some(dsc)) =
                    (&self.dflash2, &state.dflash2, &sc.dflash2)
                {
                    df.materialize_ctx(
                        ctx,
                        pass,
                        dst,
                        dsc,
                        &dsc.aux_verify,
                        1,
                        Arg::Const(1),
                        pos_before,
                        0,
                        &sc.dflash2_dequant,
                    )?;
                }
                Ok(())
            },
        )?;
        state.pos += 1;
        scratch.core.logits.to_f32()
    }

    /// Encodes a single-token decode step reading the input token ID from GPU
    /// buffer `token_buf` and writing vocab-sized F32 logits into `out_logits`,
    /// returning the open [`ComputePass`] so callers can append GPU sampling
    /// before ending/committing.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Glm53GraphState,
        scratch: &Glm53GraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(state.pos < state.capacity, "decode step past state capacity");
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32 && out_logits.numel() >= self.cfg.vocab,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab
        );
        let pass = self.begin(ctx)?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        let layout = ExecLayout::sequence(state, 1);
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            scratch,
            token_buf,
            Logits::Last,
            Some(out_logits),
            0..self.cfg.n_trunk,
            None,
            None,
            df_aux,
        )?;
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &state.dflash2, &scratch.dflash2)
        {
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                &dsc.aux_verify,
                1,
                Arg::Const(1),
                state.pos,
                0,
                &scratch.dflash2_dequant,
            )?;
        }
        Ok(pass)
    }

    /// Encodes and commits a pipelined single-token GPU decode step reading
    /// from `token_buf` and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Glm53GraphState,
        scratch: &Glm53GraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, scratch, token_buf, out_logits)?.commit()
    }

    /// Encodes a continuous batch matching [`rows::DeviceGraph::encode_batch`]
    /// and returns the open [`ComputePass`] so [`rows`] can append sampling.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Glm53GraphBatchScratch,
        layout: rows::Layout<'_, Glm53GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout::from_rows_layout(&layout);
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs,
    /// allowing enum-wrapped [`rows::DeviceGraph`] callers to dispatch without
    /// rebuilding a slice of typed `BatchRow`s.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Glm53GraphBatchScratch,
        runs: Vec<(&Glm53GraphState, usize, usize)>,
        total_len: usize,
        sessions: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
            sessions,
        };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Glm53GraphBatchScratch,
        exec_layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sc = &batch_scratch.scratch;
        ensure!(
            exec_layout.total_len <= self.verify_max_rows,
            "batched GLM 5.3 step of {} rows exceeds max {}",
            exec_layout.total_len,
            self.verify_max_rows
        );
        for run in &exec_layout.runs {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batched GLM 5.3 step exceeds session cache capacity"
            );
        }
        let pass = self.begin(ctx)?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        pass.set_label("glm53 graph batch");
        self.encode_rows(
            ctx,
            &pass,
            exec_layout,
            sc,
            ids,
            Logits::All,
            Some(&batch_scratch.core.batch_logits),
            0..self.cfg.n_trunk,
            None,
            None,
            None,
        )?;
        Ok(pass)
    }

    /// Encodes and commits a continuous batch of 1-token decode rows across
    /// `states` with the corresponding host `tokens`, returning the in-flight
    /// [`PendingPass`]. Logits are written to `batch_scratch.buffers().logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Glm53GraphBatchScratch,
        states: &mut [&mut Glm53GraphState],
        tokens: &[u32],
    ) -> Result<PendingPass<'c>> {
        let n = states.len();
        ensure!(n == tokens.len(), "batch states ({n}) != tokens ({})", tokens.len());
        ensure!(
            (1..=self.max_batch_rows()).contains(&n),
            "batch of {n} rows exceeds max_batch_rows {}",
            self.max_batch_rows()
        );
        check_tokens(tokens, self.cfg.vocab)?;
        for st in states.iter_mut() {
            st.ensure_capacity(ctx, st.pos + 1)?;
        }
        let sc = &batch_scratch.scratch;
        let core = &batch_scratch.core;
        batch_scratch.stage_tokens(tokens)?;
        let runs: Vec<ExecRun<'_>> = states
            .iter()
            .enumerate()
            .map(|(i, st)| ExecRun { state: st, offset: i, len: 1 })
            .collect();
        let exec_layout = ExecLayout { runs, total_len: n, sessions: true };
        let pass = self.begin(ctx)?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        pass.set_label("glm53 graph batch");
        self.encode_rows(
            ctx,
            &pass,
            &exec_layout,
            sc,
            &core.batch_tokens,
            Logits::All,
            Some(&core.batch_logits),
            0..self.cfg.n_trunk,
            None,
            None,
            None,
        )?;
        pass.commit()
    }

    // -----------------------------------------------------------------------
    // Speculation (MTP blk.45 + DFlash2 + HybridDrafter + ContextCopy)
    // -----------------------------------------------------------------------

    /// Returns a mutable handle to the loaded DFlash2 head for verify-curve
    /// calibration.
    #[cfg(target_os = "linux")]
    #[allow(dead_code)]
    pub(crate) fn calibration_head(&mut self) -> Option<&mut DFlash2Weights> {
        self.dflash2.as_deref_mut()
    }

    /// Maximum neural drafts per step (up to [`MAX_DRAFTS`]), or `0` when
    /// speculation is disabled.
    #[allow(dead_code)]
    pub(crate) fn max_drafts(&self) -> usize {
        if self.mtp || self.dflash2.is_some() { self.draft_depth } else { 0 }
    }

    /// Maximum verbatim `ContextCopy` drafts a single [`Self::verify`] pass
    /// accepts (up to [`MAX_DRAFTS`] whenever speculation is enabled).
    #[allow(dead_code)]
    pub(crate) fn max_copy_drafts(&self) -> usize {
        if self.mtp || self.dflash2.is_some() { MAX_DRAFTS } else { 0 }
    }

    /// Whether [`Self::set_copy_draft_dists`] can stage point-mass
    /// distributions for sampled `ContextCopy` drafts.
    #[allow(dead_code)]
    pub(crate) fn supports_sampled_copy(&self) -> bool {
        self.mtp || self.dflash2.is_some()
    }

    /// Whether this step adapts verify depth from DFlash2 selector confidence.
    #[allow(dead_code)]
    pub(crate) fn self_gating_drafts(
        &self,
        state: &Glm53GraphState,
        _drafts: usize,
    ) -> bool {
        state.use_dflash2() && self.draft_gate
    }

    /// Feeds completed step acceptance and wall-clock timing into the session's
    /// [`HybridDrafter`] controller.
    #[allow(dead_code)]
    pub(crate) fn observe_spec_step(
        &self,
        state: &mut Glm53GraphState,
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

    /// Resets per-generation draft RNG and hybrid switcher state before a new
    /// request begins drafting.
    #[allow(dead_code)]
    pub(crate) fn reset_draft_rng(&self, state: &mut Glm53GraphState) {
        if let Some(dst) = &state.dflash2 {
            dst.reset_rng();
        }
        if let Some(h) = &mut state.hybrid {
            h.reset_for_generation();
        }
        state.last_draft_dflash2 = state.dflash2.is_some();
        state.last_verified_dflash2 = state.dflash2.is_some();
    }

    /// Stages point-mass draft distributions (`q(d) = 1.0`) for verbatim
    /// `ContextCopy` drafts before [`Self::verify`].
    #[allow(dead_code)]
    pub(crate) fn set_copy_draft_dists(
        &self,
        scratch: &mut Glm53GraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        ensure!(
            drafts.len() <= MAX_DRAFTS,
            "{} copy drafts exceed {MAX_DRAFTS}",
            drafts.len()
        );
        scratch.draft_dists.write_point_mass(drafts)?;
        scratch.copy_drafts.clear();
        scratch.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    fn collect_proposals(
        &self,
        state: &mut Glm53GraphState,
        scratch: &Glm53GraphScratch,
        limit: usize,
        params: &SamplingParams,
    ) -> Result<Vec<u32>> {
        Proposals::after_anchor(&scratch.mtp_io, &scratch.mtp_prob).stage_chain(
            limit,
            &mut state.last_mtp_drafts,
            |ids, probs| {
                filter_proposals(ids, probs, self.draft_min_prob, !params.is_greedy())
            },
        )
    }

    fn collect_dflash2_proposals(
        &self,
        state: &mut Glm53GraphState,
        scratch: &Glm53GraphScratch,
        limit: usize,
    ) -> Result<Vec<u32>> {
        let gate = VerifyCost::DEFAULT.gate(self.draft_gate, self.dflash2.as_deref());
        DfProposals::after_anchor(&scratch.mtp_io, &scratch.mtp_prob).stage(
            limit,
            gate,
            &mut state.last_mtp_drafts,
        )
    }

    /// Proposes the first up to `drafts` speculative tokens following `first`
    /// using either DFlash2 or chained MTP `blk.45`.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53GraphState,
        scratch: &mut Glm53GraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        ensure!(state.pos > 0, "drafting before any token was fed");
        let limit = drafts.min(self.max_drafts());
        if limit == 0 {
            state.last_mtp_drafts.clear();
            scratch.scratch.copy_drafts.clear();
            return Ok(Vec::new());
        }
        scratch.scratch.copy_drafts.clear();
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        if use_df2 {
            let sc = &scratch.scratch;
            let df = self
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 weights"))?;
            let dsc = sc
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
            let dst = state
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 state"))?;
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = first;
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            let rng_step = dst.next_rng_step(limit);
            let pass = self.begin(ctx)?;
            #[cfg(target_os = "linux")]
            pass.set_short();
            self.encode_dflash2_draft(
                ctx, &pass, dst, dsc, sc, state.pos, limit, params, rng_step,
            )?;
            pass.commit_wait()?;
            state.mtp_next = None;
            return self.collect_dflash2_proposals(state, sc, limit);
        }
        let p = state.pos - 1;
        state.ensure_capacity(ctx, p + limit)?;
        if state.mtp_next != Some(p) {
            state.mtp_min = Some(p);
        }
        scratch.stage_mtp_token(first)?;
        let sc = &scratch.scratch;
        let core = &scratch.core;
        self.prepare_mtp_sel(state, sc, p, limit)?;
        let hidden = sc.hidden.view(0, &[self.cfg.hidden])?;
        let token = sc.mtp_io.view(0, &[1])?;
        let mtp_step0 = match &state.hybrid {
            Some(h) => h.next_mtp_rng_step(limit),
            None => step0,
        };
        let pass = self.begin(ctx)?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        self.encode_mtp_chain(
            ctx, &pass, state, sc, core, &token, &hidden, p, limit, params, mtp_step0,
        )?;
        pass.commit_wait()?;
        state.mtp_next = Some(p + 1);
        self.collect_proposals(state, sc, limit, params)
    }

    /// Runs a verify pass over `[pending, drafts...]` with KDA row-0 snapshotting
    /// and DSA tail saving, returning the sampled draws and a completed
    /// [`PendingPass`] handle for [`Self::finish_speculation`].
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Glm53GraphState,
        scratch: &mut Glm53GraphBatchScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let rows = 1 + drafts.len();
        ensure!(
            rows <= self.verify_max_rows,
            "GLM verifies at most {MAX_DRAFTS} drafts a step, got {}",
            drafts.len()
        );
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        state.ensure_capacity(ctx, state.pos + rows)?;
        scratch.stage_spec_tokens(pending, drafts)?;
        if rows > 2 {
            state.save_dsa_tails(&scratch.scratch);
        }
        let snap = (rows > 1).then_some(0);
        let use_spec = use_spec_sampling(
            !params.is_greedy(),
            drafts,
            &state.last_mtp_drafts,
            &scratch.scratch.copy_drafts,
        );
        scratch.scratch.copy_drafts.clear();
        let sc: &Glm53GraphScratch = &scratch.scratch;
        let core: &UnifiedScratch = &scratch.core;
        let df_aux = sc.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, rows));
        let layout = ExecLayout::sequence(state, rows);
        self.run_step_4cut(
            ctx,
            &layout,
            sc,
            &sc.spec_tokens,
            Logits::All,
            Some(&core.batch_logits),
            snap,
            df_aux,
            |pass| {
                VerifySampling {
                    logits: &core.batch_logits,
                    tokens: &sc.spec_tokens,
                    draws: &core.batch_draws,
                    sampler: &core.sampler,
                    params,
                    step0,
                    rows,
                    use_spec,
                    barriers: VerifyBarriers::AfterEachRow,
                }
                .encode(ctx, pass, |r| sc.draft_dists.slot(r))
            },
        )?;
        let (draws, done) = completed_verification(ctx, &core.batch_draws, rows)?;
        state.spec = Some(VerifiedRows {
            pos: state.pos,
            rows,
            draws: draws.clone(),
            next_drafts,
            params: *params,
            step0,
            verified_dflash2: state.last_draft_dflash2,
        });
        state.pos += rows;
        Ok((draws, done))
    }

    /// Completes a verify pass: rolls KDA/DSA state back to `accepted`, replays
    /// accepted KDA rows `1..=accepted` when needed, materializes accepted
    /// rows into DFlash2's KV ring, and proposes the next draft burst.
    #[allow(dead_code)]
    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53GraphState,
        scratch: &mut Glm53GraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let VerifiedRows {
            pos: pos0,
            rows,
            draws,
            next_drafts,
            params,
            step0,
            verified_dflash2,
        } = state
            .spec
            .take()
            .ok_or_else(|| anyhow::anyhow!("no verify pass pending"))?;
        let rb = RollbackState::from_step(pos0, rows, step0, &draws, accepted)?;
        let kept = rb.kept;
        state.pos = rb.new_pos;
        state.last_verified_dflash2 = verified_dflash2;
        state.last_mtp_drafts.clear();
        scratch.scratch.copy_drafts.clear();
        if rb.rollback {
            state.take_kda_snapshots(&mut scratch.scratch);
            if rows > 2 {
                state.restore_dsa_tails(&scratch.scratch, pos0, state.pos);
            }
        }
        rb.uncount_if_penalized(&params, &draws, &scratch.core.sampler);
        let limit = if propose { next_drafts.min(self.max_drafts()) } else { 0 };
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        let has_df2 = self.dflash2.is_some()
            && state.dflash2.is_some()
            && scratch.scratch.dflash2.is_some();
        let sc = &scratch.scratch;
        let core = &scratch.core;
        if limit > 0 {
            if !use_df2 {
                state.ensure_capacity(ctx, pos0 + accepted + limit)?;
                if state.mtp_next != Some(pos0) {
                    state.mtp_min = Some(pos0);
                }
                self.prepare_mtp_sel(state, sc, pos0 + accepted, limit)?;
            } else {
                let df = self.dflash2.as_ref().expect("checked");
                let dsc = sc.dflash2.as_ref().expect("checked");
                let attn_len = df.config.attn_block_len(limit);
                let mut block_ids = vec![df.config.mask_token_id; attn_len];
                block_ids[0] = draws[accepted];
                dsc.block_ids
                    .view(0, &[attn_len])?
                    .write_bytes(bytemuck::cast_slice(&block_ids))?;
            }
        }
        if rb.need_replay || has_df2 || limit > 0 {
            let hidden = self.cfg.hidden;
            let pass = self.begin(ctx)?;
            #[cfg(target_os = "linux")]
            pass.set_short();
            if rb.need_replay {
                self.encode_replay_kda(ctx, &pass, state, sc, accepted)?;
                if has_df2 || limit > 0 {
                    pass.memory_barrier()?;
                }
            }
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &sc.dflash2)
            {
                df.materialize_ctx(
                    ctx,
                    &pass,
                    dst,
                    dsc,
                    &dsc.aux_verify,
                    kept,
                    Arg::Const(kept),
                    pos0,
                    0,
                    &sc.dflash2_dequant,
                )?;
            }
            if limit > 0 {
                if use_df2 {
                    let dst = state.dflash2.as_ref().expect("checked");
                    let dsc = sc.dflash2.as_ref().expect("checked");
                    let rng_step = dst.next_rng_step(limit);
                    self.encode_dflash2_draft(
                        ctx,
                        &pass,
                        dst,
                        dsc,
                        sc,
                        pos0 + kept,
                        limit,
                        &params,
                        rng_step,
                    )?;
                } else {
                    for r in 0..accepted {
                        let token = core.batch_draws.view(r, &[1])?;
                        let h = sc.hidden.view(r * hidden, &[hidden])?;
                        self.encode_mtp_catchup(
                            ctx,
                            &pass,
                            state,
                            sc,
                            &token,
                            &h,
                            pos0 + r,
                        )?;
                    }
                    let token0 = core.batch_draws.view(accepted, &[1])?;
                    let h0 = sc.hidden.view(accepted * hidden, &[hidden])?;
                    let mtp_step0 = match &state.hybrid {
                        Some(h) => h.next_mtp_rng_step(limit),
                        None => step0 + kept,
                    };
                    self.encode_mtp_chain(
                        ctx,
                        &pass,
                        state,
                        sc,
                        core,
                        &token0,
                        &h0,
                        pos0 + accepted,
                        limit,
                        &params,
                        mtp_step0,
                    )?;
                }
            }
            pass.commit_wait()?;
        }
        let proposals = if limit > 0 {
            if use_df2 {
                state.mtp_next = None;
                self.collect_dflash2_proposals(state, &scratch.scratch, limit)?
            } else {
                state.mtp_next = Some(pos0 + kept);
                self.collect_proposals(state, &scratch.scratch, limit, &params)?
            }
        } else {
            state.mtp_next = None;
            Vec::new()
        };
        let hidden = self.cfg.hidden;
        if accepted > 0 {
            let row = scratch.scratch.hidden.view(accepted * hidden, &[hidden])?;
            let first = scratch.scratch.hidden.view(0, &[hidden])?;
            first.write_bytes(row.contents())?;
        }
        Ok(proposals)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash2_draft(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &DFlash2State,
        dsc: &DFlash2Scratch,
        sc: &Glm53GraphScratch,
        base_pos: usize,
        limit: usize,
        params: &SamplingParams,
        rng_step: usize,
    ) -> Result<()> {
        let df = self
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no DFlash2 weights"))?;
        let cfg = &self.cfg;
        let attn_len = df.config.attn_block_len(limit);
        k::embed(ctx, pass, &self.embed, &dsc.block_ids, &sc.h, attn_len)?;
        pass.memory_barrier()?;
        crate::kernels::dflash2::extract_stream0_f32_bf16(
            ctx, pass, &sc.h, &dsc.x, attn_len, cfg.n_hc, cfg.hidden,
        )?;
        pass.memory_barrier()?;
        let pred_hs = df.encode_draft_block_body(
            ctx,
            pass,
            dst,
            dsc,
            Pos::host(base_pos),
            0,
            limit,
            &sc.dflash2_dequant,
        )?;
        crate::kernels::dflash2::cast_bf16_to_f32(
            ctx,
            pass,
            &pred_hs,
            &sc.hidden_norm,
            limit * cfg.hidden,
        )?;
        pass.memory_barrier()?;
        let head = self.draft_head.as_ref().unwrap_or(&self.output);
        let pred_logits = crate::moe_ffn::prefix_rows(&dsc.pred_logits, limit)?;
        gemv_chunked(ctx, pass, head, &sc.hidden_norm, &pred_logits, limit)?;
        pass.memory_barrier()?;
        let out_tokens = sc.mtp_io.view(1, &[limit])?;
        let out_probs = sc.mtp_prob.view(0, &[limit])?;
        df.encode_draft_block_tail(
            ctx,
            pass,
            dsc,
            &pred_hs,
            &pred_logits,
            crate::kernels::dflash2::TopkLayout::Full,
            &dsc.block_ids,
            limit,
            params,
            rng_step,
            &out_tokens,
            &out_probs,
            &sc.draft_dists,
            &sc.dflash2_dequant,
        )
    }

    fn prepare_mtp_sel(
        &self,
        st: &Glm53GraphState,
        sc: &Glm53GraphScratch,
        p: usize,
        count: usize,
    ) -> Result<()> {
        ensure!((1..=MAX_DRAFTS).contains(&count), "MTP selection for {count} steps");
        let limit = self.cfg.indexer_selected_limit();
        let s = limit.next_multiple_of(8);
        let rows = mtp_sel_rows(st.mtp_min, p, count, limit);
        let dst = sc.mtp_sel.view(0, &[count * s])?;
        write_words(&dst, &rows)
    }

    fn encode_mtp_input(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Glm53GraphScratch,
        token: &Tensor,
        hidden: &Tensor,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let l = &self.layers[cfg.mtp_layer()];
        let nx = &self.nextn;
        k::embed(ctx, pass, &self.embed, token, &sc.mtp_emb, 1)?;
        pass.memory_barrier()?;
        let e = sc.mtp_emb.view(0, &[cfg.hidden])?;
        let cat_e = sc.mtp_cat.view(0, &[cfg.hidden])?;
        let cat_h = sc.mtp_cat.view(cfg.hidden, &[cfg.hidden])?;
        k::rmsnorm(ctx, pass, &e, Some(&nx.enorm), &cat_e, 1, cfg.hidden, cfg.rms_eps)?;
        k::rmsnorm(
            ctx,
            pass,
            hidden,
            Some(&nx.hnorm),
            &cat_h,
            1,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &nx.eh_proj, &sc.mtp_cat, &sc.mtp_x, 1)?;
        crate::lora::apply_lora_qweight_sets(
            ctx,
            pass,
            &[(&nx.eh_proj, &sc.mtp_x)],
            &sc.mtp_cat,
            1,
        )?;
        pass.memory_barrier()?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.mtp_x,
            Some(&l.attn_norm),
            &sc.xn,
            1,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_catchup(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53GraphState,
        sc: &Glm53GraphScratch,
        token: &Tensor,
        hidden: &Tensor,
        p: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let il = cfg.mtp_layer();
        let l = &self.layers[il];
        self.encode_mtp_input(ctx, pass, sc, token, hidden)?;
        let (AttnW::Dsa(w), LayerState::Dsa { latent, .. }) = (&l.attn, &st.layers[il])
        else {
            bail!("the MTP block's attention is not DSA");
        };
        k::gemv(ctx, pass, &w.kv_a, &sc.xn, &sc.kv_raw, 1)?;
        crate::lora::apply_lora_qweight_sets(
            ctx,
            pass,
            &[(&w.kv_a, &sc.kv_raw)],
            &sc.xn,
            1,
        )?;
        pass.memory_barrier()?;
        k::kv_store(ctx, pass, &sc.kv_raw, &w.kv_a_norm, latent, p, 1, cfg.rms_eps)?;
        pass.memory_barrier()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_chain(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53GraphState,
        sc: &Glm53GraphScratch,
        core: &UnifiedScratch,
        token0: &Tensor,
        hidden0: &Tensor,
        p: usize,
        count: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<()> {
        ensure!((1..=MAX_DRAFTS).contains(&count), "MTP chain of {count} steps");
        ensure!(
            p + count <= st.capacity,
            "state capacity {} for MTP chain ending at {}",
            st.capacity,
            p + count
        );
        let cfg = &self.cfg;
        let il = cfg.mtp_layer();
        let l = &self.layers[il];
        let nx = &self.nextn;
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        let head = self.draft_head.as_ref().unwrap_or(&self.output);
        let head_params = draft_params(params);
        let layout = ExecLayout::sequence(st, 1);
        for j in 0..count {
            let tok = if j == 0 { token0.clone() } else { sc.mtp_io.view(j, &[1])? };
            let hin = if j == 0 { hidden0.clone() } else { sc.mtp_x_out.clone() };
            self.encode_mtp_input(ctx, pass, sc, &tok, &hin)?;
            let sel = sc.mtp_sel.view(j * s, &[s])?;
            self.attention(
                ctx,
                pass,
                &layout,
                sc,
                &l.attn,
                il,
                None,
                Some((p + j, &sel)),
            )?;
            k::add(ctx, pass, &sc.mtp_x, &sc.attn_out, &sc.mtp_h1, cfg.hidden)?;
            pass.memory_barrier()?;
            k::rmsnorm(
                ctx,
                pass,
                &sc.mtp_h1,
                Some(&l.ffn_norm),
                &sc.xn,
                1,
                cfg.hidden,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;
            self.ffn(ctx, pass, sc, &l.ffn, 1)?;
            k::add(ctx, pass, &sc.mtp_h1, &sc.ffn_out, &sc.mtp_x_out, cfg.hidden)?;
            pass.memory_barrier()?;
            k::rmsnorm(
                ctx,
                pass,
                &sc.mtp_x_out,
                Some(&nx.shared_head_norm),
                &sc.hidden_norm,
                1,
                cfg.hidden,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;
            k::gemv(ctx, pass, head, &sc.hidden_norm, &core.batch_logits, 1)?;
            crate::lora::apply_lora_qweight_sets(
                ctx,
                pass,
                &[(head, &core.batch_logits)],
                &sc.hidden_norm,
                1,
            )?;
            pass.memory_barrier()?;
            let out = sc.mtp_io.view(1 + j, &[1])?;
            let prob = sc.mtp_prob.view(j, &[1])?;
            let dist = sc.draft_dists.slot(j)?;
            sample_draft_prob_f32(
                ctx,
                pass,
                &core.logits,
                &core.sampler,
                &head_params,
                draft_step(step0 + j),
                &out,
                &dist,
                &prob,
                &sc.draft_argmax_sums,
            )?;
            pass.memory_barrier()?;
        }
        Ok(())
    }

    fn encode_replay_kda(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Glm53GraphState,
        sc: &Glm53GraphScratch,
        rows: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let max_replay = self.verify_max_rows - 2;
        ensure!(
            (1..=max_replay).contains(&rows),
            "KDA replay of {rows} rows (max {max_replay})"
        );
        let proj = cfg.kda_projection();
        let mut kda_idx = 0usize;
        for il in 0..cfg.n_trunk {
            let (AttnW::Kda(w), LayerState::Kda { conv, s }, Some(rep)) =
                (&self.layers[il].attn, &st.layers[il], &sc.kda_replay[il])
            else {
                continue;
            };
            let q = rep.q.view(0, &[rows * proj])?;
            let k = rep.k.view(0, &[rows * proj])?;
            let v = rep.v.view(0, &[rows * proj])?;
            let gate = rep.gate.view(0, &[rows * proj])?;
            let beta = rep.beta.view(0, &[rows * cfg.kda_heads])?;
            let out_gate = sc.kog.view(0, &[rows * proj])?;
            let kout = sc.kout.view(kda_idx * rows * proj, &[rows * proj])?;
            kda_idx += 1;
            let p = KdaParams {
                q_conv: &w.q_conv,
                k_conv: &w.k_conv,
                v_conv: &w.v_conv,
                a_log: &w.a_log,
                dt_bias: &w.dt_bias,
                o_norm: &w.o_norm,
                heads: cfg.kda_heads,
                lower_bound: cfg.kda_gate_lower_bound,
                eps: cfg.rms_eps,
            };
            let x = KdaInputs {
                q: &q,
                k: &k,
                v: &v,
                gate: &gate,
                beta: &beta,
                out_gate: &out_gate,
                edges: None,
            };
            k::kda(ctx, pass, &p, &x, conv, s, &kout, rows, None)?;
        }
        Ok(())
    }

    /// Runs `m` rows staged in `core.batch_tokens` without advancing `st.pos`.
    /// Small steps (`m <= MAX_ROWS`) use the 4-cut pass schedule
    /// (`[0, 2, n/3, 2n/3]`) with `pass.set_short()`; prompt runs pipeline 1
    /// layer per pass with max 2 passes in flight.
    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Glm53GraphState,
        sc: &Glm53GraphScratch,
        core: &UnifiedScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(st.pos + m <= st.capacity, "GLM 5.3 step exceeds cache capacity");
        ensure!((1..=self.prefill_rows).contains(&m), "forward of {m} rows");
        let n = self.cfg.n_trunk;
        let layout = ExecLayout::sequence(st, m);
        let out_logits = out_logits.or(Some(&core.batch_logits));
        if m <= self.verify_max_rows {
            return self.run_step_4cut(
                ctx,
                &layout,
                sc,
                &core.batch_tokens,
                logits,
                out_logits,
                None,
                dflash2_aux,
                tail,
            );
        }
        let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
        let mut tail = Some(tail);
        for il in 0..n {
            let pass = self.begin(ctx)?;
            self.encode_rows(
                ctx,
                &pass,
                &layout,
                sc,
                &core.batch_tokens,
                logits,
                out_logits,
                il..il + 1,
                None,
                None,
                dflash2_aux,
            )?;
            // At most two passes in flight: wait for the oldest before
            // submitting a third.
            while pending.len() >= 2 {
                if let Some(p) = pending.pop_front() {
                    p.wait()?;
                }
            }
            if il + 1 == n {
                if let Some(f) = tail.take() {
                    f(&pass)?;
                }
                pass.commit_wait()?;
            } else {
                pending.push_back(pass.commit()?);
            }
        }
        for p in pending {
            p.wait()?;
        }
        Ok(())
    }

    /// 4-cut synchronous step schedule (`[0, 2, n/3, 2n/3]`) matching
    /// `Glm53Model::run_step_with_aux`, marking every short pass with
    /// `pass.set_short()`.
    #[allow(clippy::too_many_arguments)]
    fn run_step_4cut(
        &self,
        ctx: &MetalContext,
        layout: &ExecLayout<'_>,
        sc: &Glm53GraphScratch,
        tokens: &Tensor,
        logits: Logits,
        out_logits: Option<&Tensor>,
        snap: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let n = self.cfg.n_trunk;
        let cuts = [0, 2.min(n), n / 3, 2 * n / 3];
        let mut pending = Vec::with_capacity(cuts.len());
        for w in cuts.windows(2) {
            if w[1] > w[0] {
                let pass = self.begin(ctx)?;
                #[cfg(target_os = "linux")]
                pass.set_short();
                self.encode_rows(
                    ctx,
                    &pass,
                    layout,
                    sc,
                    tokens,
                    logits,
                    out_logits,
                    w[0]..w[1],
                    snap,
                    None,
                    dflash2_aux,
                )?;
                pending.push(pass.commit()?);
            }
        }
        let pass = self.begin(ctx)?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        let last = cuts[cuts.len() - 1].max(cuts[1]);
        self.encode_rows(
            ctx,
            &pass,
            layout,
            sc,
            tokens,
            logits,
            out_logits,
            last..n,
            snap,
            None,
            dflash2_aux,
        )?;
        tail(&pass)?;
        let r = pass.commit_wait();
        for p in pending {
            p.wait()?;
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Glm53GraphScratch,
        tokens: &Tensor,
        logits: Logits,
        out_logits: Option<&Tensor>,
        layers: std::ops::Range<usize>,
        snap: Option<usize>,
        mtp: Option<(usize, &Tensor)>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        ensure!(layers.end <= cfg.n_trunk, "layers {layers:?}");
        ensure!(
            logits != Logits::All || m <= self.verify_max_rows,
            "logits of {m} rows"
        );
        if layers.start == 0 {
            k::embed(ctx, pass, &self.embed, tokens, &sc.h, m)?;
            pass.memory_barrier()?;
        }
        for il in layers.clone() {
            let l = &self.layers[il];
            let [hc_a, hc_f] = l.hc.as_ref().expect("trunk layer has HC");
            let prev_flushed = il > 0
                && dflash2_aux.is_some()
                && self.dflash2.as_ref().is_some_and(|df| {
                    df.config.tap_index_at_layer_exit(il - 1).is_some()
                });
            let prev = (il > 0 && !prev_flushed).then_some(&sc.ffn_out);
            self.hc_pre(ctx, pass, sc, hc_a, &l.attn_norm, m, prev)?;
            self.attention(ctx, pass, layout, sc, &l.attn, il, snap, mtp)?;
            self.hc_pre(ctx, pass, sc, hc_f, &l.ffn_norm, m, Some(&sc.attn_out))?;
            self.ffn(ctx, pass, sc, &l.ffn, m)?;
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) = df.config.tap_index_at_layer_exit(il)
            {
                k::hc_post(
                    ctx,
                    pass,
                    &sc.h,
                    &sc.ffn_out,
                    &sc.split,
                    &sc.h,
                    m,
                    cfg.hidden,
                )?;
                pass.memory_barrier()?;
                crate::kernels::dflash2::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    pass,
                    &sc.h,
                    dst_aux,
                    cfg.hidden,
                    cfg.n_hc,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                pass.memory_barrier()?;
            }
        }
        if layers.end < cfg.n_trunk {
            return Ok(());
        }
        let last_flushed = dflash2_aux.is_some()
            && self.dflash2.as_ref().is_some_and(|df| {
                df.config.tap_index_at_layer_exit(cfg.n_trunk - 1).is_some()
            });
        if !last_flushed {
            k::hc_post(ctx, pass, &sc.h, &sc.ffn_out, &sc.split, &sc.h, m, cfg.hidden)?;
            pass.memory_barrier()?;
        }
        self.encode_head(ctx, pass, sc, m, logits, out_logits)
    }

    /// Projections sharing an input: exact GEMV (`gemv_sets_chunked` /
    /// `GemvMode::Standard`) up to [`MAX_ROWS`], shared `to_bf16` +
    /// `k::gemm_bx` on matrix-unit GPUs, and `k::gemm_bf16_m8` / `k::gemm`
    /// (`sgemm_m8` on M4) beyond.
    fn proj(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        xb: Option<&Tensor>,
        m: usize,
    ) -> Result<()> {
        if m <= self.verify_max_rows {
            if sets.iter().any(|(w, _)| w.mlx.is_some()) {
                for &(w, y) in sets {
                    gemv_chunked(ctx, pass, w, x, y, m)?;
                }
                return Ok(());
            }
            return gemv_sets_chunked(ctx, pass, sets, x, m);
        }
        for &(w, y) in sets {
            match xb {
                Some(xb) if k::gemm_bx_takes(w) && ctx.matrix_units() => {
                    k::gemm_bx(ctx, pass, w, xb, y, m)?
                }
                _ if !ctx.matrix_units()
                    && ctx.matrix8_bf16()
                    && w.ty == GgmlType::Bf16 =>
                {
                    k::gemm_bf16_m8(ctx, pass, w, x, y, m)?
                }
                _ => k::gemm(ctx, pass, w, x, y, m)?,
            }
        }
        crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, m)
    }

    /// Projections sharing an input `x`, routing dense F32-I/O prompt runs
    /// (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) through `ProjectionRows::project_with_scratch`
    /// onto 2x INT8 NAX while reusing `scratch` (BF16 `sc.xbf`) and keeping
    /// non-INT8 / small-`m` / M4 fallbacks intact.
    #[allow(clippy::too_many_arguments)]
    fn proj_scratch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        scratch: &Tensor,
        m: usize,
    ) -> Result<()> {
        if sets.is_empty() {
            return Ok(());
        }
        if m <= self.verify_max_rows {
            return self.proj(ctx, pass, sets, x, None, m);
        }
        let policy = ProjectionRows { len: m, gemv_limit: self.verify_max_rows };
        #[cfg(target_os = "linux")]
        {
            if policy.can_use_i8_q8_0(ctx, sets, x, scratch)
                || policy.can_use_i8_q4_k_repacked(ctx, sets, x, scratch)
                || policy.can_use_i8_kquant_raw(ctx, sets, x, scratch)
            {
                return policy.project_with_scratch(
                    ctx,
                    pass,
                    scratch,
                    x,
                    sets,
                    GemvMode::Standard,
                );
            }
            if sets.iter().any(|(w, _)| {
                matches!(
                    w.ty,
                    GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
                )
            }) {
                let mut q8: Vec<(&QWeight, &Tensor)> = Vec::new();
                let mut kq: Vec<(&QWeight, &Tensor)> = Vec::new();
                let mut rest: Vec<(&QWeight, &Tensor)> = Vec::new();
                for &pair in sets {
                    match pair.0.ty {
                        GgmlType::Q8_0 => q8.push(pair),
                        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => kq.push(pair),
                        _ => rest.push(pair),
                    }
                }
                let q8_ok =
                    !q8.is_empty() && policy.can_use_i8_q8_0(ctx, &q8, x, scratch);
                let kq_ok = !kq.is_empty()
                    && (policy.can_use_i8_q4_k_repacked(ctx, &kq, x, scratch)
                        || policy.can_use_i8_kquant_raw(ctx, &kq, x, scratch));
                if !q8_ok {
                    rest.append(&mut q8);
                }
                if !kq_ok {
                    rest.append(&mut kq);
                }
                if q8_ok || kq_ok {
                    let mut scratch_dirty = false;
                    if q8_ok {
                        policy.project_with_scratch(
                            ctx,
                            pass,
                            scratch,
                            x,
                            &q8,
                            GemvMode::Standard,
                        )?;
                        scratch_dirty = true;
                    }
                    if kq_ok {
                        if scratch_dirty {
                            pass.memory_barrier()?;
                        }
                        policy.project_with_scratch(
                            ctx,
                            pass,
                            scratch,
                            x,
                            &kq,
                            GemvMode::Standard,
                        )?;
                        scratch_dirty = true;
                    }
                    if !rest.is_empty() {
                        let needs_bf16 = ctx.matrix_units()
                            && rest.iter().any(|(w, _)| k::gemm_bx_takes(w));
                        let xb = if needs_bf16 {
                            if scratch_dirty {
                                pass.memory_barrier()?;
                            }
                            k::to_bf16(ctx, pass, x, scratch, m * rest[0].0.cols)?;
                            pass.memory_barrier()?;
                            Some(scratch)
                        } else {
                            None
                        };
                        self.proj(ctx, pass, &rest, x, xb, m)?;
                    }
                    return Ok(());
                }
            }
        }
        let _ = policy;
        let xb = if ctx.matrix_units() {
            k::to_bf16(ctx, pass, x, scratch, m * sets[0].0.cols)?;
            pass.memory_barrier()?;
            Some(scratch)
        } else {
            None
        };
        self.proj(ctx, pass, sets, x, xb, m)
    }

    /// Rounds `x` (`m` rows of `width`) once to BF16 in `sc.xbf` for prompt
    /// GEMMs on matrix-unit GPUs. Skipped on GPUs without 16x16 matrix units
    /// (M4 consumes F32 directly via `sgemm_m8`).
    #[allow(dead_code)]
    fn bf16_input<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &'s Glm53GraphScratch,
        x: &Tensor,
        width: usize,
        m: usize,
    ) -> Result<Option<&'s Tensor>> {
        if m <= self.verify_max_rows || !ctx.matrix_units() {
            return Ok(None);
        }
        k::to_bf16(ctx, pass, x, &sc.xbf, m * width)?;
        pass.memory_barrier()?;
        Ok(Some(&sc.xbf))
    }

    /// 4-stream mHC pre fused with the previous sublayer's mHC post.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Glm53GraphScratch,
        hc: &HcW,
        norm: &Tensor,
        m: usize,
        post: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let post = post.map(|block| (block, &sc.split));
        k::hc_post_mix(
            ctx,
            pass,
            &sc.h,
            post,
            &hc.fn_w,
            &sc.hc_partial,
            m,
            cfg.hidden,
        )?;
        pass.memory_barrier()?;
        k::hc_pre2(
            ctx,
            pass,
            &sc.hc_partial,
            &hc.scale,
            &hc.base,
            &sc.h,
            norm,
            &sc.split,
            &sc.xn,
            m,
            cfg.hidden,
            cfg.sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()
    }

    /// Attention sublayer (`sc.xn` -> `sc.attn_out`) for both KDA and DSA.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Glm53GraphScratch,
        a: &AttnW,
        il: usize,
        snap: Option<usize>,
        mtp: Option<(usize, &Tensor)>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        match a {
            AttnW::Kda(w) => {
                self.proj_scratch(
                    ctx,
                    pass,
                    &[
                        (&w.q, &sc.kq),
                        (&w.k, &sc.kk),
                        (&w.v, &sc.kv),
                        (&w.f_a, &sc.klow),
                        (&w.beta, &sc.kbeta),
                        (&w.g_a, &sc.klow2),
                    ],
                    &sc.xn,
                    &sc.xbf,
                    m,
                )?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, &[(&w.f_b, &sc.kgate)], &sc.klow, None, m)?;
                self.proj(ctx, pass, &[(&w.g_b, &sc.kog)], &sc.klow2, None, m)?;
                // Multi-draft verify (`m > 2`): save raw rows `1..m - 1` before
                // `k::kda` overwrites `q, k, v, gate` in place, so a partial
                // rollback replays from `kda_alt`.
                let save_replay = snap.is_some() && m > 2;
                if save_replay {
                    let rep = sc.kda_replay[il]
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("layer {il}: no KDA replay"))?;
                    let n = m - 2;
                    let proj = cfg.kda_projection();
                    let heads = cfg.kda_heads;
                    copy_words(
                        ctx,
                        pass,
                        &sc.kq.view(proj, &[n * proj])?,
                        &rep.q.view(0, &[n * proj])?,
                    )?;
                    copy_words(
                        ctx,
                        pass,
                        &sc.kk.view(proj, &[n * proj])?,
                        &rep.k.view(0, &[n * proj])?,
                    )?;
                    copy_words(
                        ctx,
                        pass,
                        &sc.kv.view(proj, &[n * proj])?,
                        &rep.v.view(0, &[n * proj])?,
                    )?;
                    copy_words(
                        ctx,
                        pass,
                        &sc.kbeta.view(heads, &[n * heads])?,
                        &rep.beta.view(0, &[n * heads])?,
                    )?;
                }
                pass.memory_barrier()?;
                if save_replay {
                    let rep = sc.kda_replay[il]
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("layer {il}: no KDA replay"))?;
                    let n = m - 2;
                    let proj = cfg.kda_projection();
                    copy_words(
                        ctx,
                        pass,
                        &sc.kgate.view(proj, &[n * proj])?,
                        &rep.gate.view(0, &[n * proj])?,
                    )?;
                    pass.memory_barrier()?;
                }
                let p = KdaParams {
                    q_conv: &w.q_conv,
                    k_conv: &w.k_conv,
                    v_conv: &w.v_conv,
                    a_log: &w.a_log,
                    dt_bias: &w.dt_bias,
                    o_norm: &w.o_norm,
                    heads: cfg.kda_heads,
                    lower_bound: cfg.kda_gate_lower_bound,
                    eps: cfg.rms_eps,
                };
                let pw = cfg.kda_projection();
                for run in &layout.runs {
                    let LayerState::Kda { conv, s } = &run.state.layers[il] else {
                        bail!("layer {il}: expected KDA state");
                    };
                    let x = KdaInputs {
                        q: &*run.packed(&sc.kq, pw)?,
                        k: &*run.packed(&sc.kk, pw)?,
                        v: &*run.packed(&sc.kv, pw)?,
                        gate: &*run.packed(&sc.kgate, pw)?,
                        beta: &*run.packed(&sc.kbeta, cfg.kda_heads)?,
                        out_gate: &*run.packed(&sc.kog, pw)?,
                        edges: Some(&sc.kedges),
                    };
                    let kda_snap = match (snap, &sc.kda_alt[il]) {
                        (Some(row), Some((conv_alt, s_alt))) => {
                            Some(k::KdaSnapshot { row, conv: conv_alt, state: s_alt })
                        }
                        (None, _) => None,
                        (Some(_), None) => bail!("layer {il}: no KDA alternate"),
                    };
                    // `k::kda` dispatches `kda_wy` automatically at `run.len > 32`.
                    k::kda(
                        ctx,
                        pass,
                        &p,
                        &x,
                        conv,
                        s,
                        run.packed(&sc.kout, pw)?.as_ref(),
                        run.len,
                        kda_snap,
                    )?;
                }
                pass.memory_barrier()?;
                self.proj_scratch(
                    ctx,
                    pass,
                    &[(&w.out, &sc.attn_out)],
                    &sc.kout,
                    &sc.xbf,
                    m,
                )?;
                pass.memory_barrier()
            }
            AttnW::Dsa(w) => {
                let kv = cfg.kv_lora;
                let hq = cfg.n_head * cfg.key_dim;
                let limit = cfg.indexer_selected_limit();
                let position = |st: &Glm53GraphState| mtp.map_or(st.pos, |(p, _)| p);
                let selected = |run: &ExecRun<'_>| {
                    w.indexer.is_some() && position(run.state) + run.len > limit
                };
                let sparse = layout.runs.iter().any(selected);

                // Level 1: projections reading `xn`.
                let mut sets = vec![(&w.q_a, &sc.qr), (&w.kv_a, &sc.kv_raw)];
                if let Some(ix) = &w.indexer {
                    sets.push((&ix.k, &sc.ik));
                    sets.push((&ix.gate, &sc.ig));
                    if sparse {
                        sets.push((&ix.proj, &sc.dsa.iw));
                    }
                }
                self.proj_scratch(ctx, pass, &sets, &sc.xn, &sc.xbf, m)?;
                pass.memory_barrier()?;

                // Level 2: norms, latent store, pooled keys.
                k::rmsnorm(
                    ctx,
                    pass,
                    &sc.qr,
                    Some(&w.q_a_norm),
                    &sc.qr,
                    m,
                    cfg.q_lora,
                    cfg.rms_eps,
                )?;
                for run in &layout.runs {
                    let pos0 = position(run.state);
                    let LayerState::Dsa { latent, pooled, tail_k, tail_g } =
                        &run.state.layers[il]
                    else {
                        bail!("layer {il}: expected DSA state");
                    };
                    k::kv_store(
                        ctx,
                        pass,
                        run.packed(&sc.kv_raw, kv)?.as_ref(),
                        &w.kv_a_norm,
                        latent,
                        pos0,
                        run.len,
                        cfg.rms_eps,
                    )?;
                    if let Some(ix) = &w.indexer {
                        if snap.is_some() && m > 2 {
                            let save =
                                sc.dsa_tail_save[il].as_ref().ok_or_else(|| {
                                    anyhow::anyhow!("layer {il}: no DSA tail save")
                                })?;
                            let n = (m - 1) * cfg.indexer_dim;
                            copy_words(
                                ctx,
                                pass,
                                &sc.ik.view(0, &[n])?,
                                &save.ik.view(0, &[n])?,
                            )?;
                            copy_words(
                                ctx,
                                pass,
                                &sc.ig.view(0, &[n])?,
                                &save.ig.view(0, &[n])?,
                            )?;
                        }
                        let pp = PoolParams {
                            norm_w: &ix.norm_w,
                            norm_b: &ix.norm_b,
                            ape: &ix.ape,
                        };
                        k::indexer_pool_update(
                            ctx,
                            pass,
                            &pp,
                            run.packed(&sc.ik, cfg.indexer_dim)?.as_ref(),
                            run.packed(&sc.ig, cfg.indexer_dim)?.as_ref(),
                            pooled,
                            tail_k,
                            tail_g,
                            pos0,
                            run.len,
                        )?;
                    }
                }
                pass.memory_barrier()?;

                // Level 3: queries.
                let mut sets = vec![(&w.q_b, &sc.q)];
                if let (true, Some(ix)) = (sparse, &w.indexer) {
                    sets.push((&ix.q_b, &sc.dsa.iq));
                }
                self.proj_scratch(ctx, pass, &sets, &sc.qr, &sc.xbf, m)?;
                pass.memory_barrier()?;

                // Level 4: absorbed queries (`k_b`).
                if m <= self.verify_max_rows {
                    gemv_with_chunked(
                        ctx,
                        pass,
                        &w.k_b,
                        &sc.q,
                        &sc.dsa.qk_low,
                        m,
                        GemvLayout {
                            x_group: kv,
                            x_row_stride: hq,
                            y_row_stride: cfg.n_head * kv,
                        },
                    )?;
                } else {
                    let l = k::GemmLayout {
                        ldx: hq,
                        ldy: cfg.n_head * kv,
                        batches: cfg.n_head,
                        x_batch: cfg.key_dim,
                        w_batch: kv,
                        y_batch: kv,
                    };
                    k::gemm_with(ctx, pass, &w.k_b, &sc.q, &sc.dsa.qk_low, m, kv, l)?;
                }

                // Level 5: indexer scoring/selection and DSA attention core.
                let attn_scale = 1.0 / (cfg.key_dim as f32).sqrt();
                if layout.sessions && layout.runs.iter().all(|r| r.len == 1) {
                    DsaScratch::sessions(
                        ctx,
                        pass,
                        cfg,
                        il,
                        &sc.dsa_rows,
                        layout.runs.iter().map(|r| r.state),
                    )?;
                } else if layout.runs.len() == 1 {
                    let st = layout.runs[0].state;
                    let pos0 = position(st);
                    let LayerState::Dsa { latent, pooled, .. } = &st.layers[il] else {
                        bail!("layer {il}: expected DSA state");
                    };
                    let rows = if sparse {
                        sc.dsa.score_pools(ctx, pass, cfg, st, pooled, m)?;
                        pass.memory_barrier()?;
                        sc.dsa.select(ctx, pass, cfg, st, m)?
                    } else if w.indexer.is_none() {
                        Rows::Selected {
                            sel: mtp.map_or(&sc.mtp_sel, |(_, sel)| sel),
                            count: limit.next_multiple_of(8),
                        }
                    } else {
                        Rows::Causal { pos0 }
                    };
                    pass.memory_barrier()?;
                    let s = match rows {
                        Rows::Causal { .. } => (pos0 + m).next_multiple_of(8),
                        Rows::Selected { count, .. } => count,
                    };
                    dsa_attend_chunked(
                        ctx,
                        pass,
                        cfg,
                        &sc.dsa,
                        latent,
                        rows,
                        m,
                        s,
                        attn_scale,
                        self.verify_max_rows,
                    )?;
                    pass.memory_barrier()?;
                } else {
                    // Multi-session verify blocks: score pools per sparse run,
                    // select indices, then run absorbed DSA per run.
                    let mut run_slices = Vec::with_capacity(layout.runs.len());
                    for run in &layout.runs {
                        run_slices.push(sc.dsa.slice(cfg, run.offset, run.len)?);
                    }
                    let mut any_sparse = false;
                    for (run, dsa_sc) in layout.runs.iter().zip(&run_slices) {
                        if selected(run) {
                            let LayerState::Dsa { pooled, .. } = &run.state.layers[il]
                            else {
                                bail!("layer {il}: expected DSA state");
                            };
                            dsa_sc.score_pools(
                                ctx, pass, cfg, run.state, pooled, run.len,
                            )?;
                            any_sparse = true;
                        }
                    }
                    if any_sparse {
                        pass.memory_barrier()?;
                    }
                    let mut run_rows = Vec::with_capacity(layout.runs.len());
                    for (run, dsa_sc) in layout.runs.iter().zip(&run_slices) {
                        let r = if selected(run) {
                            dsa_sc.select(ctx, pass, cfg, run.state, run.len)?
                        } else {
                            Rows::Causal { pos0: run.state.pos }
                        };
                        run_rows.push(r);
                    }
                    pass.memory_barrier()?;
                    for ((run, dsa_sc), rows) in
                        layout.runs.iter().zip(&run_slices).zip(run_rows)
                    {
                        let LayerState::Dsa { latent, .. } = &run.state.layers[il]
                        else {
                            bail!("layer {il}: expected DSA state");
                        };
                        let s = match rows {
                            Rows::Causal { .. } => {
                                (run.state.pos + run.len).next_multiple_of(8)
                            }
                            Rows::Selected { count, .. } => count,
                        };
                        dsa_attend_chunked(
                            ctx,
                            pass,
                            cfg,
                            dsa_sc,
                            latent,
                            rows,
                            run.len,
                            s,
                            attn_scale,
                            self.verify_max_rows,
                        )?;
                    }
                    pass.memory_barrier()?;
                }

                // Level 6: unembed (`v_b`) and output projection.
                if m <= self.verify_max_rows {
                    gemv_with_chunked(
                        ctx,
                        pass,
                        &w.v_b,
                        &sc.dsa.lat,
                        &sc.heads,
                        m,
                        GemvLayout {
                            x_group: cfg.value_dim,
                            x_row_stride: cfg.n_head * kv,
                            y_row_stride: cfg.n_head * cfg.value_dim,
                        },
                    )?;
                } else {
                    let l = k::GemmLayout {
                        ldx: cfg.n_head * kv,
                        ldy: cfg.n_head * cfg.value_dim,
                        batches: cfg.n_head,
                        x_batch: kv,
                        w_batch: cfg.value_dim,
                        y_batch: cfg.value_dim,
                    };
                    k::gemm_with(
                        ctx,
                        pass,
                        &w.v_b,
                        &sc.dsa.lat,
                        &sc.heads,
                        m,
                        cfg.value_dim,
                        l,
                    )?;
                }
                pass.memory_barrier()?;
                self.proj_scratch(
                    ctx,
                    pass,
                    &[(&w.out, &sc.attn_out)],
                    &sc.heads,
                    &sc.xbf,
                    m,
                )?;
                pass.memory_barrier()
            }
        }
    }

    /// FFN sublayer (`sc.xn` -> `sc.ffn_out`) for dense and MoE layers.
    fn ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Glm53GraphScratch,
        f: &FfnW,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let lim = cfg.swiglu_limit;
        match f {
            FfnW::Dense { gate, up, down } => {
                self.proj_scratch(
                    ctx,
                    pass,
                    &[(gate, &sc.fg), (up, &sc.fu)],
                    &sc.xn,
                    &sc.xbf,
                    m,
                )?;
                pass.memory_barrier()?;
                k::swiglu(ctx, pass, &sc.fg, &sc.fu, &sc.fmid, m * cfg.ff_dense, lim)?;
                pass.memory_barrier()?;
                self.proj_scratch(
                    ctx,
                    pass,
                    &[(down, &sc.ffn_out)],
                    &sc.fmid,
                    &sc.xbf,
                    m,
                )?;
                pass.memory_barrier()
            }
            FfnW::Moe { router, bias, gate, up, down, sh_gate, sh_up, sh_down } => {
                let used = cfg.n_expert_used;
                let xh = m <= self.verify_max_rows && gate.ty == GgmlType::Iq2Xxs;
                if xh {
                    crate::kernels::deepseek4::x_f16_iq2(
                        ctx, pass, &sc.xn, &sc.xh, m, cfg.hidden,
                    )?;
                }
                self.proj(ctx, pass, &[(router, &sc.rlogits)], &sc.xn, None, m)?;
                self.proj_scratch(
                    ctx,
                    pass,
                    &[(sh_gate, &sc.fg), (sh_up, &sc.fu)],
                    &sc.xn,
                    &sc.xbf,
                    m,
                )?;
                pass.memory_barrier()?;
                k::router_topk(
                    ctx,
                    pass,
                    &sc.rlogits,
                    bias,
                    &sc.rsel,
                    &sc.rw,
                    m,
                    cfg.n_expert,
                    used,
                    cfg.expert_weight_scale,
                )?;
                k::swiglu(ctx, pass, &sc.fg, &sc.fu, &sc.fmid, m * cfg.ff_expert, lim)?;
                pass.memory_barrier()?;
                if m > self.verify_max_rows {
                    self.proj_scratch(
                        ctx,
                        pass,
                        &[(sh_down, &sc.ffn_out)],
                        &sc.fmid,
                        &sc.xbf,
                        m,
                    )?;
                    pass.memory_barrier()?;
                    if gate.mlx.is_some() || up.mlx.is_some() || down.mlx.is_some() {
                        // Native MLX routed experts execute through F32
                        // `mlx_f32` kernels rather than GGUF `moe_grouped_dot`.
                        for (off, chunk) in row_chunks(m, self.verify_max_rows) {
                            let xn_v =
                                sc.xn.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                            let rsel_v = sc.rsel.view(off * used, &[chunk * used])?;
                            let rw_v = sc.rw.view(off * used, &[chunk * used])?;
                            let out_v = sc
                                .ffn_out
                                .view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                            k::moe_gate_up(
                                ctx,
                                pass,
                                gate,
                                up,
                                cfg.ff_expert,
                                &xn_v,
                                &rsel_v,
                                &rw_v,
                                &sc.moe_mid,
                                chunk,
                                used,
                                lim,
                            )?;
                            pass.memory_barrier()?;
                            k::moe_down(
                                ctx,
                                pass,
                                down,
                                cfg.hidden,
                                &sc.moe_mid,
                                &rsel_v,
                                Some(&out_v),
                                &out_v,
                                chunk,
                                used,
                            )?;
                            pass.memory_barrier()?;
                        }
                        return Ok(());
                    }
                    k::moe_grouped_dot(
                        ctx,
                        pass,
                        gate,
                        up,
                        down,
                        cfg.ff_expert,
                        cfg.hidden,
                        &sc.xn,
                        &sc.rsel,
                        &sc.rw,
                        &sc.ffn_out,
                        &sc.moe_group,
                        m,
                        used,
                        cfg.n_expert,
                        lim,
                    )?;
                    return pass.memory_barrier();
                }
                if xh {
                    k::moe_gate_up_xh(
                        ctx,
                        pass,
                        gate,
                        up,
                        cfg.ff_expert,
                        &sc.xh,
                        &sc.rsel,
                        &sc.rw,
                        &sc.moe_mid,
                        m,
                        used,
                        lim,
                    )?;
                } else {
                    k::moe_gate_up(
                        ctx,
                        pass,
                        gate,
                        up,
                        cfg.ff_expert,
                        &sc.xn,
                        &sc.rsel,
                        &sc.rw,
                        &sc.moe_mid,
                        m,
                        used,
                        lim,
                    )?;
                }
                self.proj(ctx, pass, &[(sh_down, &sc.ffn_out)], &sc.fmid, None, m)?;
                pass.memory_barrier()?;
                k::moe_down(
                    ctx,
                    pass,
                    down,
                    cfg.hidden,
                    &sc.moe_mid,
                    &sc.rsel,
                    Some(&sc.ffn_out),
                    &sc.ffn_out,
                    m,
                    used,
                )?;
                pass.memory_barrier()
            }
        }
    }

    fn encode_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Glm53GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (first, rows) = if logits == Logits::All { (0, m) } else { (m - 1, 1) };
        let h = sc.h.view(first * cfg.hc_dim(), &[rows * cfg.hc_dim()])?;
        k::hc_mean(ctx, pass, &h, &sc.hidden, rows, cfg.hidden)?;
        pass.memory_barrier()?;
        if logits == Logits::None {
            return Ok(());
        }
        k::rmsnorm(
            ctx,
            pass,
            &sc.hidden,
            Some(&self.output_norm),
            &sc.hidden_norm,
            rows,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        let target = out_logits.context("missing output logits buffer")?;
        gemv_chunked(ctx, pass, &self.output, &sc.hidden_norm, target, rows)?;
        pass.memory_barrier()
    }
}

/// Calls `k::dsa_attend`, chunking `5..=verify_max_rows` onto SIMT
/// `m <= GEMV_MAX_ROWS` (4 rows) so verify / multi-row steps stay bit-exact
/// against 1-row decode instead of switching to the f16 matrix-unit prefill
/// attention kernels.
#[allow(clippy::too_many_arguments)]
fn dsa_attend_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cfg: &Config,
    dsa: &DsaScratch,
    latent: &Tensor,
    rows: Rows<'_>,
    m: usize,
    s: usize,
    scale: f32,
    verify_max_rows: usize,
) -> Result<()> {
    if m <= verify_max_rows && m > k::GEMV_MAX_ROWS {
        let kv = cfg.kv_lora;
        let qk_row = cfg.n_head * kv;
        let score_row = cfg.n_head * s;
        let partial_row = k::DSA_LORA_CHUNKS * cfg.n_head * kv;
        for off in (0..m).step_by(k::GEMV_MAX_ROWS) {
            let chunk = (m - off).min(k::GEMV_MAX_ROWS);
            let qk_v = dsa.qk_low.view(off * qk_row, &[chunk * qk_row])?;
            let sc_v = dsa.scores.view(off * score_row, &[chunk * score_row])?;
            let dn_v = dsa.denom.view(off * cfg.n_head, &[chunk * cfg.n_head])?;
            let lt_v = dsa.lat.view(off * qk_row, &[chunk * qk_row])?;
            let pt_v = dsa.partial.view(off * partial_row, &[chunk * partial_row])?;
            let sel_v;
            let chunk_rows = match rows {
                Rows::Causal { pos0 } => Rows::Causal { pos0: pos0 + off },
                Rows::Selected { sel, count } => {
                    sel_v = sel.view(off * s, &[chunk * s])?;
                    Rows::Selected { sel: &sel_v, count }
                }
            };
            k::dsa_attend(
                ctx, pass, &qk_v, latent, chunk_rows, &sc_v, &dn_v, &lt_v, &pt_v,
                chunk, s, scale,
            )?;
        }
        Ok(())
    } else {
        k::dsa_attend(
            ctx,
            pass,
            &dsa.qk_low,
            latent,
            rows,
            &dsa.scores,
            &dsa.denom,
            &dsa.lat,
            &dsa.partial,
            m,
            s,
            scale,
        )
    }
}

/// One layer's recurrent KDA state or DSA latent / indexer caches.
enum LayerState {
    Kda { conv: Tensor, s: Tensor },
    Dsa { latent: Tensor, pooled: Tensor, tail_k: Tensor, tail_g: Tensor },
}

/// GPU-resident snapshot of all KDA conv windows/states, DSA incomplete-pool
/// tails, and any DFlash2 sliding KV ring, allocated as views over one
/// contiguous F32 buffer for single-submission `blit_tensors` snapshot/restore.
#[derive(Clone)]
pub(crate) struct Glm53GraphSnapshot {
    pos: usize,
    tensors: Vec<Tensor>,
    dflash2: Option<Rc<DFlash2Snapshot>>,
}

impl Glm53GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Total snapshot payload size in bytes.
    pub(crate) fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum::<usize>()
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
    }

    /// Disk serialization segment layout matching [`Glm53GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.dflash2.is_none(), "GLM assistant state cannot be persisted");
        Ok(checkpoint::layout(self.pos, &self.tensors))
    }
}

/// Per-session KDA recurrent states, DSA latent/pooled caches, speculative
/// cursors, optional DFlash2 KV ring state, and sequence position for
/// [`Glm53GraphExec`].
pub(crate) struct Glm53GraphState {
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    layers: Vec<LayerState>,
    /// Indexer pool scores, `[PREFILL_CHUNK][pool_cap]`.
    pool_scores: Tensor,
    pool_cap: usize,
    mtp_min: Option<usize>,
    mtp_next: Option<usize>,
    spec: Option<VerifiedRows>,
    last_mtp_drafts: Vec<u32>,
    dflash2: Option<DFlash2State>,
    hybrid: Option<HybridDrafter>,
    last_draft_dflash2: bool,
    last_verified_dflash2: bool,
}

impl Glm53GraphState {
    /// Whether this session currently drafts with DFlash2 rather than MTP.
    pub(crate) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        self.hybrid.as_ref().is_none_or(|h| h.active() == DrafterKind::DFlash2)
    }

    fn new(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        max_capacity: usize,
    ) -> Result<Self> {
        let capacity = capacity.next_multiple_of(4);
        let p = cfg.kda_projection();
        // Pack all KDA conv windows and states into one allocation zeroed on
        // the GPU (avoids ~70 separate allocations and ~20 ms host memset).
        let conv_len = 3 * (cfg.kda_conv - 1) * p;
        let s_len = cfg.kda_heads * cfg.kda_dim * cfg.kda_dim;
        let n_kda = cfg.kinds.iter().filter(|k| **k == LayerKind::Kda).count();
        let kda_all = Tensor::uninit(ctx, &[n_kda * (conv_len + s_len)], DType::F32)?;
        let mut kda_at = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(match cfg.kinds[il] {
                LayerKind::Kda => {
                    let conv = kda_all.view(kda_at, &[conv_len])?;
                    let s = kda_all.view(kda_at + conv_len, &[s_len])?;
                    kda_at += conv_len + s_len;
                    LayerState::Kda { conv, s }
                }
                LayerKind::Dsa => LayerState::Dsa {
                    latent: Tensor::zeros(ctx, &[capacity * cfg.kv_lora], DType::F16)?,
                    pooled: Tensor::zeros(
                        ctx,
                        &[capacity / 4 * cfg.indexer_dim],
                        DType::F16,
                    )?,
                    tail_k: Tensor::zeros(ctx, &[4 * cfg.indexer_dim], DType::F32)?,
                    tail_g: Tensor::zeros(ctx, &[4 * cfg.indexer_dim], DType::F32)?,
                },
            });
        }
        let pass = ctx.begin()?;
        k::zero(ctx, &pass, &kda_all)?;
        pass.commit_wait()?;
        let pool_cap = capacity / 4 + 1;
        let pool_scores = Tensor::zeros(ctx, &[PREFILL_CHUNK * pool_cap], DType::F32)?;
        Ok(Self {
            pos: 0,
            capacity,
            max_capacity,
            layers,
            pool_scores,
            pool_cap,
            mtp_min: None,
            mtp_next: None,
            spec: None,
            last_mtp_drafts: Vec::new(),
            dflash2: None,
            hybrid: None,
            last_draft_dflash2: false,
            last_verified_dflash2: false,
        })
    }

    fn recurrent(&self) -> Vec<&Tensor> {
        self.layers
            .iter()
            .flat_map(|l| match l {
                LayerState::Kda { conv, s } => [conv, s],
                LayerState::Dsa { tail_k, tail_g, .. } => [tail_k, tail_g],
            })
            .collect()
    }

    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Advances the position cursor after a committed GPU pass and invalidates
    /// the MTP cursor so a later hybrid handoff restarts cleanly.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
        self.mtp_next = None;
        self.mtp_min = None;
    }

    /// Swaps each KDA layer's live `(conv, s)` with the row-0 snapshot saved
    /// in `sc.kda_alt` during `verify`.
    pub(crate) fn take_kda_snapshots(&mut self, sc: &mut Glm53GraphScratch) {
        for (l, alt) in self.layers.iter_mut().zip(&mut sc.kda_alt) {
            if let (LayerState::Kda { conv, s }, Some((conv_alt, s_alt))) = (l, alt) {
                std::mem::swap(conv, conv_alt);
                std::mem::swap(s, s_alt);
            }
        }
    }

    /// Saves each trunk DSA layer's `(tail_k, tail_g)` before a multi-draft
    /// verify pass (`rows > 2`) so partial rollbacks can reconstruct the
    /// incomplete pool tail (GPU idle).
    pub(crate) fn save_dsa_tails(&self, sc: &Glm53GraphScratch) {
        for (l, save) in self.layers.iter().zip(&sc.dsa_tail_save) {
            if let (LayerState::Dsa { tail_k, tail_g, .. }, Some(save)) = (l, save) {
                copy_host_bytes(tail_k, 0, &save.tail_k, 0, tail_k.byte_len());
                copy_host_bytes(tail_g, 0, &save.tail_g, 0, tail_g.byte_len());
            }
        }
    }

    /// Reconstructs each trunk DSA layer's `(tail_k, tail_g)` at `new_pos`
    /// after rolling back a verify pass starting at `pos0` (GPU idle).
    pub(crate) fn restore_dsa_tails(
        &mut self,
        sc: &Glm53GraphScratch,
        pos0: usize,
        new_pos: usize,
    ) {
        let plan = dsa_tail_plan(pos0, new_pos);
        if plan.is_empty() {
            return;
        }
        for (l, save) in self.layers.iter().zip(&sc.dsa_tail_save) {
            let (LayerState::Dsa { tail_k, tail_g, .. }, Some(save)) = (l, save) else {
                continue;
            };
            let row_bytes = tail_k.byte_len() / 4;
            for (r, &src) in plan.iter().enumerate() {
                let dst_off = r * row_bytes;
                match src {
                    DsaTailSource::PreVerify(slot) => {
                        let src_off = slot * row_bytes;
                        copy_host_bytes(
                            &save.tail_k,
                            src_off,
                            tail_k,
                            dst_off,
                            row_bytes,
                        );
                        copy_host_bytes(
                            &save.tail_g,
                            src_off,
                            tail_g,
                            dst_off,
                            row_bytes,
                        );
                    }
                    DsaTailSource::VerifyRow(row) => {
                        let src_off = row * row_bytes;
                        copy_host_bytes(&save.ik, src_off, tail_k, dst_off, row_bytes);
                        copy_host_bytes(&save.ig, src_off, tail_g, dst_off, row_bytes);
                    }
                }
            }
        }
    }

    /// Zeroes all recurrent states, speculative cursors, and any DFlash2 ring,
    /// resetting `pos` to 0 (GPU idle).
    pub(crate) fn reset(&mut self) -> Result<()> {
        for l in &self.layers {
            match l {
                LayerState::Kda { conv, s } => {
                    conv.zero_fill();
                    s.zero_fill();
                }
                LayerState::Dsa { tail_k, tail_g, .. } => {
                    tail_k.zero_fill();
                    tail_g.zero_fill();
                }
            }
        }
        self.pos = 0;
        self.mtp_min = None;
        self.mtp_next = None;
        self.spec = None;
        self.last_mtp_drafts.clear();
        if let Some(df) = &self.dflash2 {
            df.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        Ok(())
    }

    /// Grows DSA latent/pooled caches and `pool_scores` (doubling up to
    /// `max_capacity`) so at least `tokens` positions fit.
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
            "session exceeds fitted capacity {}",
            self.max_capacity
        );
        let capacity = tokens
            .max(self.capacity.saturating_mul(2))
            .min(self.max_capacity)
            .next_multiple_of(4);
        for l in &mut self.layers {
            if let LayerState::Dsa { latent, pooled, .. } = l {
                let per_tok = latent.numel() / self.capacity;
                let per_pool = pooled.numel() / (self.capacity / 4);
                let nl = Tensor::zeros(ctx, &[capacity * per_tok], DType::F16)?;
                let np = Tensor::zeros(ctx, &[capacity / 4 * per_pool], DType::F16)?;
                host_copy(latent, &nl, self.pos * per_tok * 2);
                host_copy(pooled, &np, self.pos / 4 * per_pool * 2);
                *latent = nl;
                *pooled = np;
            }
        }
        self.pool_cap = capacity / 4 + 1;
        self.pool_scores =
            Tensor::zeros(ctx, &[PREFILL_CHUNK * self.pool_cap], DType::F32)?;
        self.capacity = capacity;
        Ok(())
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Kda { conv, s } => conv.byte_len() + s.byte_len(),
                LayerState::Dsa { latent, pooled, tail_k, tail_g } => {
                    latent.byte_len()
                        + pooled.byte_len()
                        + tail_k.byte_len()
                        + tail_g.byte_len()
                }
            })
            .sum::<usize>()
            + self.pool_scores.byte_len()
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
    }

    /// Captures all recurrent states into a single F32 allocation via one
    /// `blit_tensors` submission, plus any DFlash2 KV ring snapshot.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Glm53GraphSnapshot> {
        let live = self.recurrent();
        ensure!(
            live.iter().all(|t| t.dtype() == DType::F32 && t.byte_len() % 16 == 0),
            "recurrent state of unexpected tensors"
        );
        let total: usize = live.iter().map(|t| t.numel()).sum();
        let all = Tensor::uninit(ctx, &[total], DType::F32)?;
        let mut at = 0usize;
        let tensors = live
            .iter()
            .map(|t| {
                let v = all.view(at, t.shape());
                at += t.numel();
                v
            })
            .collect::<Result<Vec<_>>>()?;
        blit_tensors(ctx, live.into_iter().zip(&tensors))?;
        let dflash2 =
            self.dflash2.as_ref().map(|d| d.snapshot(ctx).map(Rc::new)).transpose()?;
        Ok(Glm53GraphSnapshot { pos: self.pos, tensors, dflash2 })
    }

    /// Historical snapshots are unsupported because KDA layers are recurrent.
    pub(crate) fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        _pos: usize,
        _fed_from: usize,
    ) -> Result<Option<Glm53GraphSnapshot>> {
        Ok(None)
    }

    /// Returns `false` because KDA layers cannot rewind without a snapshot.
    pub(crate) fn can_snapshot_at(&self) -> bool {
        false
    }

    /// Restores all recurrent states from `snapshot` via a single
    /// `blit_tensors` submission.
    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &Glm53GraphSnapshot,
    ) -> Result<()> {
        ensure!(snapshot.pos <= self.capacity, "snapshot past the state's capacity");
        let live = self.recurrent();
        ensure!(live.len() == snapshot.tensors.len(), "snapshot of another layout");
        for (dst, src) in live.iter().zip(&snapshot.tensors) {
            ensure!(dst.byte_len() == src.byte_len(), "snapshot tensor sizes differ");
        }
        blit_tensors(ctx, snapshot.tensors.iter().zip(live))?;
        if let (Some(dst), Some(snap)) = (&mut self.dflash2, &snapshot.dflash2) {
            dst.restore(ctx, snap)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
        self.pos = snapshot.pos;
        self.spec = None;
        self.mtp_next = None;
        self.mtp_min = None;
        self.last_mtp_drafts.clear();
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        Ok(())
    }

    /// Disk serialization layout of the live recurrent tensors.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.dflash2.is_none(), "GLM assistant state cannot be persisted");
        Ok(checkpoint::layout(self.pos, self.recurrent()))
    }

    /// Visits trunk DSA latent and pooled prefix rows for disk session tier
    /// persistence (skipping the final MTP layer).
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        if self.layers.is_empty() {
            return Ok(());
        }
        for layer in &self.layers[..self.layers.len() - 1] {
            if let LayerState::Dsa { latent, pooled, .. } = layer {
                visitor.rows(
                    latent,
                    0,
                    tokens,
                    written - tokens,
                    latent.numel() / self.capacity,
                )?;
                visitor.rows(
                    pooled,
                    0,
                    tokens / 4,
                    written / 4 - tokens / 4,
                    pooled.numel() / (self.capacity / 4),
                )?;
            }
        }
        Ok(())
    }

    /// Copies the first `tokens` DSA latent and pooled rows from `from` into
    /// `self` (a fork always restores a recurrent snapshot afterwards).
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            if let (
                LayerState::Dsa { latent: dl, pooled: dp, .. },
                LayerState::Dsa { latent: sl, pooled: sp, .. },
            ) = (dst, src)
            {
                let per_tok = sl.numel() / from.capacity;
                let per_pool = sp.numel() / (from.capacity / 4);
                host_copy(sl, dl, tokens * per_tok * 2);
                host_copy(sp, dp, tokens / 4 * per_pool * 2);
            }
        }
        ensure!(
            self.dflash2.is_some() == from.dflash2.is_some(),
            "DFlash2 state mismatch between sessions"
        );
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
            if let Some(src_h) = &from.hybrid {
                h.set_mtp_valid(src_h.mtp_valid());
            }
        }
        self.spec = None;
        self.mtp_next = None;
        self.mtp_min = None;
        self.last_mtp_drafts.clear();
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        Ok(())
    }
}

/// Packed DSA attention intermediates with precomputed per-row views for
/// multi-session decode batching (`DsaScratch::sessions`).
struct DsaScratch {
    qk_low: Tensor,
    scores: Tensor,
    denom: Tensor,
    lat: Tensor,
    partial: Tensor,
    iq: Tensor,
    iw: Tensor,
    sel: Tensor,
    sel_count: Tensor,
}

impl DsaScratch {
    fn new(ctx: &MetalContext, cfg: &Config, m: usize) -> Result<Self> {
        let f = |n| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        Ok(Self {
            qk_low: f(m * cfg.n_head * cfg.kv_lora)?,
            scores: f(m * cfg.n_head * s)?,
            denom: f(m * cfg.n_head)?,
            lat: f(m * cfg.n_head * cfg.kv_lora)?,
            partial: f(MAX_ROWS * k::DSA_LORA_CHUNKS * cfg.n_head * cfg.kv_lora)?,
            iq: f(m * cfg.indexer_heads * cfg.indexer_dim)?,
            iw: f(m * cfg.indexer_heads)?,
            sel: u(m * s)?,
            sel_count: u(m)?,
        })
    }

    fn slice(&self, cfg: &Config, off: usize, len: usize) -> Result<Self> {
        let view = |t: &Tensor, width| t.view(off * width, &[len * width]);
        let qk = cfg.n_head * cfg.kv_lora;
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        Ok(Self {
            qk_low: view(&self.qk_low, qk)?,
            scores: view(&self.scores, cfg.n_head * s)?,
            denom: view(&self.denom, cfg.n_head)?,
            lat: view(&self.lat, qk)?,
            partial: view(&self.partial, k::DSA_LORA_CHUNKS * qk)?,
            iq: view(&self.iq, cfg.indexer_heads * cfg.indexer_dim)?,
            iw: view(&self.iw, cfg.indexer_heads)?,
            sel: view(&self.sel, s)?,
            sel_count: view(&self.sel_count, 1)?,
        })
    }

    fn row(&self, cfg: &Config, i: usize) -> Result<Self> {
        self.slice(cfg, i, 1)
    }

    fn score_pools(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        cfg: &Config,
        st: &Glm53GraphState,
        pooled: &Tensor,
        m: usize,
    ) -> Result<()> {
        k::indexer_scores(
            ctx,
            pass,
            &self.iq,
            &self.iw,
            pooled,
            &st.pool_scores,
            m,
            st.pool_cap,
            st.pos,
            1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt(),
        )
    }

    fn select(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        cfg: &Config,
        st: &Glm53GraphState,
        m: usize,
    ) -> Result<Rows<'_>> {
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        k::indexer_topk(
            ctx,
            pass,
            &st.pool_scores,
            &self.sel,
            &self.sel_count,
            m,
            st.pool_cap,
            s,
            st.pos,
            cfg.indexer_top_k / cfg.indexer_pool,
        )?;
        Ok(Rows::Selected { sel: &self.sel, count: s })
    }

    /// Runs pooled indexer scoring, top-k selection, and absorbed DSA across
    /// up to [`MAX_ROWS`] (8) independent 1-row decode sessions in parallel.
    fn sessions<'a>(
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        cfg: &Config,
        il: usize,
        scratch: &[Self],
        states: impl ExactSizeIterator<Item = &'a Glm53GraphState> + Clone,
    ) -> Result<()> {
        let n = states.len();
        ensure!(n <= MAX_ROWS && n <= scratch.len(), "DSA batch of {n}");
        let limit = cfg.indexer_selected_limit();
        let mut sparse = false;
        for (st, sc) in states.clone().zip(scratch) {
            if st.pos + 1 > limit {
                let LayerState::Dsa { pooled, .. } = &st.layers[il] else {
                    bail!("layer {il}: expected DSA state");
                };
                sc.score_pools(ctx, pass, cfg, st, pooled, 1)?;
                sparse = true;
            }
        }
        if sparse {
            pass.memory_barrier()?;
        }
        let mut runs = [None; MAX_ROWS];
        for ((st, sc), dst) in states.zip(scratch).zip(&mut runs) {
            let LayerState::Dsa { latent, .. } = &st.layers[il] else {
                bail!("layer {il}: expected DSA state");
            };
            let rows = if st.pos + 1 > limit {
                sc.select(ctx, pass, cfg, st, 1)?
            } else {
                Rows::Causal { pos0: st.pos }
            };
            *dst = Some(k::DsaRun {
                qk_low: &sc.qk_low,
                cache: latent,
                rows,
                scores: &sc.scores,
                denom: &sc.denom,
                lat: &sc.lat,
                partial: &sc.partial,
                s: (st.pos + 1).min(limit).next_multiple_of(8),
            });
        }
        pass.memory_barrier()?;
        k::dsa_group(
            ctx,
            pass,
            runs[..n].iter().flatten().copied(),
            1,
            1.0 / (cfg.key_dim as f32).sqrt(),
        )?;
        pass.memory_barrier()
    }
}

/// Reusable per-step intermediates for up to [`PREFILL_CHUNK`] prefill rows
/// and [`MAX_ROWS`] exact-GEMV / verify rows.
pub(crate) struct Glm53GraphScratch {
    pub(crate) h: Tensor,
    hc_partial: Tensor,
    split: Tensor,
    pub(crate) xn: Tensor,
    pub(crate) attn_out: Tensor,
    pub(crate) ffn_out: Tensor,
    // KDA
    kq: Tensor,
    kk: Tensor,
    kv: Tensor,
    kgate: Tensor,
    kbeta: Tensor,
    kog: Tensor,
    klow: Tensor,
    klow2: Tensor,
    kout: Tensor,
    xbf: Tensor,
    kedges: Tensor,
    // DSA
    qr: Tensor,
    q: Tensor,
    kv_raw: Tensor,
    dsa: DsaScratch,
    dsa_rows: Vec<DsaScratch>,
    heads: Tensor,
    ik: Tensor,
    ig: Tensor,
    // FFN
    fg: Tensor,
    fu: Tensor,
    fmid: Tensor,
    rlogits: Tensor,
    rsel: Tensor,
    rw: Tensor,
    moe_mid: Tensor,
    kda_alt: Vec<Option<(Tensor, Tensor)>>,
    kda_replay: Vec<Option<KdaReplay>>,
    dsa_tail_save: Vec<Option<DsaTailSave>>,
    xh: Tensor,
    moe_group: k::MoeGroupScratch,
    // Head
    pub(crate) hidden: Tensor,
    hidden_norm: Tensor,
    spec_tokens: Tensor,
    mtp_io: Tensor,
    mtp_emb: Tensor,
    mtp_cat: Tensor,
    mtp_x: Tensor,
    mtp_h1: Tensor,
    mtp_x_out: Tensor,
    mtp_sel: Tensor,
    mtp_prob: Tensor,
    draft_dists: DraftDists,
    copy_drafts: Vec<u32>,
    draft_argmax_sums: Tensor,
    dflash2: Option<DFlash2Scratch>,
    dflash2_dequant: Tensor,
}

impl Glm53GraphScratch {
    /// Allocates reusable scratch and the shared [`UnifiedScratch`] core sized
    /// for GLM 5.3 Flash [`Config`], `max_batch`, and an optional
    /// [`DFlash2Config`].
    fn new_with_dflash2(
        ctx: &MetalContext,
        cfg: &Config,
        max_batch: usize,
        df_cfg: Option<&DFlash2Config>,
    ) -> Result<(Self, UnifiedScratch)> {
        let dflash2 =
            df_cfg.map(|c| DFlash2Scratch::new(ctx, c, MAX_ROWS, None)).transpose()?;
        let dequant_numel = df_cfg.map_or(1, |c| {
            let fc_elems = c.hidden_size * c.target_layer_ids.len() * c.hidden_size;
            #[cfg(target_os = "linux")]
            let i8_elems = crate::kernels::qwen_gguf::gemm_q8_0_i8_scratch_bytes(
                c.sliding_window.max(MAX_ROWS),
                c.target_layer_ids.len() * c.hidden_size,
            )
            .map_or(0, |b| b.div_ceil(2));
            #[cfg(not(target_os = "linux"))]
            let i8_elems = 0usize;
            fc_elems.max(i8_elems).max(1)
        });
        let dflash2_dequant = Tensor::zeros(ctx, &[dequant_numel], DType::BF16)?;
        let (kda_alt, kda_replay) = {
            let p = cfg.kda_projection();
            let conv_len = 3 * (cfg.kda_conv - 1) * p;
            let s_len = cfg.kda_heads * cfg.kda_dim * cfg.kda_dim;
            let n_kda = cfg.kinds.iter().filter(|k| **k == LayerKind::Kda).count();
            let all = Tensor::uninit(ctx, &[n_kda * (conv_len + s_len)], DType::F32)?;
            let replay_rows = MAX_ROWS - 2;
            let rep_proj = replay_rows * p;
            let rep_beta = replay_rows * cfg.kda_heads;
            let rep_per_layer = 4 * rep_proj + rep_beta;
            let rep_all = Tensor::uninit(ctx, &[n_kda * rep_per_layer], DType::F32)?;
            let mut at = 0usize;
            let mut rat = 0usize;
            let mut alt = Vec::with_capacity(cfg.n_layer);
            let mut replay = Vec::with_capacity(cfg.n_layer);
            for il in 0..cfg.n_layer {
                if cfg.kinds[il] == LayerKind::Kda {
                    let conv = all.view(at, &[conv_len])?;
                    let s = all.view(at + conv_len, &[s_len])?;
                    at += conv_len + s_len;
                    alt.push(Some((conv, s)));
                    let q = rep_all.view(rat, &[rep_proj])?;
                    let k = rep_all.view(rat + rep_proj, &[rep_proj])?;
                    let v = rep_all.view(rat + 2 * rep_proj, &[rep_proj])?;
                    let gate = rep_all.view(rat + 3 * rep_proj, &[rep_proj])?;
                    let beta = rep_all.view(rat + 4 * rep_proj, &[rep_beta])?;
                    rat += rep_per_layer;
                    replay.push(Some(KdaReplay { q, k, v, gate, beta }));
                } else {
                    alt.push(None);
                    replay.push(None);
                }
            }
            (alt, replay)
        };
        let dsa_tail_save = {
            let tail_len = 4 * cfg.indexer_dim;
            let save_rows_len = MAX_DRAFTS * cfg.indexer_dim;
            let per_layer = 2 * tail_len + 2 * save_rows_len;
            let n_trunk_dsa = cfg.kinds[..cfg.n_trunk]
                .iter()
                .filter(|k| **k == LayerKind::Dsa)
                .count();
            let all = Tensor::zeros(ctx, &[n_trunk_dsa * per_layer], DType::F32)?;
            let mut at = 0usize;
            let mut saves = Vec::with_capacity(cfg.n_layer);
            for il in 0..cfg.n_layer {
                if il < cfg.n_trunk && cfg.kinds[il] == LayerKind::Dsa {
                    let tail_k = all.view(at, &[tail_len])?;
                    let tail_g = all.view(at + tail_len, &[tail_len])?;
                    let ik = all.view(at + 2 * tail_len, &[save_rows_len])?;
                    let ig =
                        all.view(at + 2 * tail_len + save_rows_len, &[save_rows_len])?;
                    at += per_layer;
                    saves.push(Some(DsaTailSave { tail_k, tail_g, ik, ig }));
                } else {
                    saves.push(None);
                }
            }
            saves
        };
        let m = PREFILL_CHUNK;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n: usize| Tensor::zeros(ctx, &[n], DType::U32);
        let p = cfg.kda_projection();
        let hq = cfg.n_head * cfg.key_dim;
        let s = cfg.indexer_selected_limit().next_multiple_of(8);
        let dsa = DsaScratch::new(ctx, cfg, m)?;
        let dsa_rows = (0..MAX_ROWS).map(|i| dsa.row(cfg, i)).collect::<Result<_>>()?;
        let batch_tokens = u(m)?;
        let batch_logits = f(MAX_ROWS * cfg.vocab)?;
        let logits = batch_logits.view(0, &[cfg.vocab])?;
        let batch_draws = u(MAX_ROWS)?;
        let next_token = u(2)?;
        let sampler = SamplerScratch::new(ctx, cfg.vocab)?;
        let core = UnifiedScratch::from_parts(
            cfg.vocab,
            max_batch,
            next_token,
            logits,
            batch_tokens,
            batch_logits,
            batch_draws,
            sampler,
        );
        let max_bf_width = [
            cfg.hidden,
            p,
            cfg.ff_dense,
            cfg.ff_expert,
            cfg.n_head * cfg.value_dim,
            cfg.q_lora,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let scratch = Self {
            h: f(m * cfg.hc_dim())?,
            hc_partial: f(m * k::hc_mix_groups(cfg.hidden) * 25)?,
            split: f(m * cfg.hc_mix())?,
            xn: f(m * cfg.hidden)?,
            attn_out: f(m * cfg.hidden)?,
            ffn_out: f(m * cfg.hidden)?,
            kq: f(m * p)?,
            kk: f(m * p)?,
            kv: f(m * p)?,
            kgate: f(m * p)?,
            kbeta: f(m * cfg.kda_heads)?,
            kog: f(m * p)?,
            klow: f(m * cfg.kda_dim)?,
            klow2: f(m * cfg.kda_dim)?,
            kout: f(m * p)?,
            xbf: Tensor::zeros(
                ctx,
                &[if ctx.matrix_units() { m * max_bf_width } else { 2 }],
                DType::BF16,
            )?,
            kedges: f(k::kda_edges_len(m, cfg.kda_heads))?,
            qr: f(m * cfg.q_lora)?,
            q: f(m * hq)?,
            kv_raw: f(m * cfg.kv_lora)?,
            dsa,
            dsa_rows,
            heads: f(m * cfg.n_head * cfg.value_dim)?,
            ik: f(m * cfg.indexer_dim)?,
            ig: f(m * cfg.indexer_dim)?,
            fg: f(m * cfg.ff_dense)?,
            fu: f(m * cfg.ff_dense)?,
            fmid: f(m * cfg.ff_dense)?,
            rlogits: f(m * cfg.n_expert)?,
            rsel: u(m * cfg.n_expert_used)?,
            rw: f(m * cfg.n_expert_used)?,
            moe_mid: f(MAX_ROWS * cfg.n_expert_used * cfg.ff_expert)?,
            kda_alt,
            kda_replay,
            dsa_tail_save,
            xh: Tensor::zeros(ctx, &[MAX_ROWS * cfg.hidden], DType::F16)?,
            moe_group: k::MoeGroupScratch::new(
                ctx,
                m * cfg.n_expert_used,
                cfg.n_expert,
                cfg.ff_expert,
                cfg.hidden,
            )?,
            hidden: f(m * cfg.hidden)?,
            hidden_norm: f(m * cfg.hidden)?,
            spec_tokens: u(MAX_ROWS)?,
            mtp_io: u(1 + MAX_DRAFTS)?,
            mtp_emb: f(cfg.hc_dim())?,
            mtp_cat: f(2 * cfg.hidden)?,
            mtp_x: f(cfg.hidden)?,
            mtp_h1: f(cfg.hidden)?,
            mtp_x_out: f(cfg.hidden)?,
            mtp_sel: u(MAX_DRAFTS * s)?,
            mtp_prob: f(MAX_DRAFTS)?,
            draft_dists: DraftDists::new(ctx, MAX_DRAFTS)?,
            copy_drafts: Vec::new(),
            draft_argmax_sums: f(ARGMAX_GROUPS)?,
            dflash2,
            dflash2_dequant,
        };
        Ok((scratch, core))
    }
}

/// Scratch wrapper composing [`UnifiedScratch`] for continuous batching and
/// single-step token/logit/sampler state through [`rows::DeviceGraph`].
pub(crate) struct Glm53GraphBatchScratch {
    pub(crate) core: UnifiedScratch,
    pub(crate) scratch: Glm53GraphScratch,
}

impl Glm53GraphBatchScratch {
    /// Allocates batching scratch sized for `exec` and `capacity` tokens.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Glm53GraphExec,
        _capacity: usize,
    ) -> Result<Self> {
        let (scratch, core) = Glm53GraphScratch::new_with_dflash2(
            ctx,
            &exec.cfg,
            exec.max_batch_rows(),
            exec.dflash2.as_deref().map(|df| &df.config),
        )?;
        Ok(Self { core, scratch })
    }

    /// Stages a prefill or decode run's token IDs (at most [`PREFILL_CHUNK`]).
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        check_tokens(tokens, self.core.vocab)?;
        write_words(&self.core.batch_tokens, tokens)
    }

    /// Stages a verify pass's rows: `pending`, then `drafts`.
    pub(crate) fn stage_spec_tokens(&self, pending: u32, drafts: &[u32]) -> Result<()> {
        let rows: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        ensure!(rows.len() <= MAX_ROWS, "verify of {} rows", rows.len());
        check_tokens(&rows, self.core.vocab)?;
        write_words(&self.scratch.spec_tokens, &rows)
    }

    /// Stages the MTP chain's anchor token (clearing draft slots).
    pub(crate) fn stage_mtp_token(&self, token: u32) -> Result<()> {
        check_tokens(&[token], self.core.vocab)?;
        write_words(&self.scratch.mtp_io, &[token])
    }

    /// Active sampler scratch.
    #[allow(dead_code)]
    pub(crate) fn sampler(&self) -> &SamplerScratch {
        &self.core.sampler
    }
}

impl ScratchApi for Glm53GraphBatchScratch {
    fn next_token(&self) -> &Tensor {
        ScratchApi::next_token(&self.core)
    }

    fn logits(&self) -> &Tensor {
        ScratchApi::logits(&self.core)
    }

    fn begin_request(&self) {
        self.core.begin_request();
    }
}

impl rows::BatchScratch for Glm53GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(&self.core)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }
}
