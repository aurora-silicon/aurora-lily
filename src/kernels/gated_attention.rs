//! Gated 128-wide grouped-query attention. Inkling uses an implicit sink
//! and relative bias. Glimmer specializes the same reductions without a
//! sink and keeps its tree, packing and independent-row policy local.
//! Shader names retain their existing pipeline-cache identities.

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::attention::{KV_Q8_GROUP, KvFormat};
use crate::kernels::glm53::QWeight;
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

pub(crate) mod glimmer;
mod m8;
mod matrix;

pub use m8::*;
pub use matrix::*;

const SOURCE: &str = "";

/// Maximum split-K chunks for decode/verify attention (`inkling2_attn_split`).
pub const ATTN_SPLIT_MAX_CHUNKS: usize = 128;

/// Bytes one Inkling 2 K or V cache row (one token, all `kv_width` channels
/// of a layer) takes in `format`: `kv_width` f16 values for
/// [`KvFormat::Bf16`] (the model's 16-bit cache), or `kv_width` int8 values
/// followed by their `kv_width / KV_Q8_GROUP` f16 scales for [`KvFormat::Q8`]
/// (1.0625 bytes a value). Every row stays contiguous, so the ring, prefix,
/// snapshot and disk copies move q8 rows exactly as they move f16 rows.
pub fn kv_row_bytes(format: KvFormat, kv_width: usize) -> usize {
    match format {
        KvFormat::Q8 => KvFormat::Q8.row_bytes(kv_width),
        KvFormat::Bf16 | KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
            kv_width * DType::F16.size()
        }
    }
}

/// The element type and row length of an Inkling 2 K/V cache in `format`
/// (`[slots, row]`): f16 values, or the packed q8 bytes of [`kv_row_bytes`].
pub fn kv_cache_layout(format: KvFormat, kv_width: usize) -> Result<(DType, usize)> {
    match format {
        KvFormat::Bf16 => Ok((DType::F16, kv_width)),
        KvFormat::Q8 => {
            ensure!(
                kv_width.is_multiple_of(KV_Q8_GROUP),
                "a q8 Inkling 2 K/V cache needs a width divisible by \
                 {KV_Q8_GROUP}, not {kv_width}"
            );
            Ok((DType::I8, kv_row_bytes(KvFormat::Q8, kv_width)))
        }
        KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
            anyhow::bail!("Inkling 2 runs q8 or bf16 K/V caches, not {}", format.name())
        }
    }
}

/// The format of an Inkling 2 K/V cache pair (`[slots, row]`), read from its
/// element type: every kernel that reads or writes the caches calls this, so
/// q8 bytes are never read as f16 or the other way round. q8 rows must hold
/// `n_head_kv` 128-wide heads, the only layout the q8 kernels address; f16 rows
/// keep the width the caller allocated.
pub fn kv_cache_format(k: &Tensor, v: &Tensor, n_head_kv: usize) -> Result<KvFormat> {
    ensure!(
        k.shape().len() == 2 && k.shape() == v.shape() && k.dtype() == v.dtype(),
        "Inkling 2 K/V caches differ: {:?} {:?} and {:?} {:?}",
        k.dtype(),
        k.shape(),
        v.dtype(),
        v.shape()
    );
    match k.dtype() {
        DType::F16 => Ok(KvFormat::Bf16),
        DType::I8 => {
            let row = kv_cache_layout(KvFormat::Q8, n_head_kv * 128)?.1;
            ensure!(
                k.shape()[1] == row,
                "Inkling 2 q8 K/V cache rows of {} bytes do not hold {n_head_kv} \
                 128-wide heads ({row} bytes)",
                k.shape()[1]
            );
            Ok(KvFormat::Q8)
        }
        other => anyhow::bail!("not an Inkling 2 K/V cache: {other:?} values"),
    }
}

/// Kernels shared with Glimmer and the matrix-unit kernels read f16 caches
/// only. Matrix-unit GPUs keep f16 Inkling 2 caches (see
/// `Inkling2GraphExec::kv_format`), so a q8 cache here is a routing bug.
pub(super) fn ensure_f16_kv(kernel: &str, k: &Tensor, v: &Tensor) -> Result<()> {
    ensure!(
        k.dtype() == DType::F16 && v.dtype() == DType::F16,
        "{kernel} reads f16 K/V caches only, got {:?}/{:?}",
        k.dtype(),
        v.dtype()
    );
    Ok(())
}

/// The q8 K/V variant of an attention kernel: the same source compiled with
/// `I2_KV_Q8`, reading [`kv_row_bytes`] rows instead of f16 ones.
fn kv_kernel(name: &'static str, format: KvFormat) -> Result<&'static str> {
    match format {
        KvFormat::Bf16 => Ok(name),
        KvFormat::Q8 => Ok(match name {
            "inkling2_attn" => "inkling2_attn_q8",
            "inkling2_attn_split" => "inkling2_attn_split_q8",
            "inkling2_attn_m8" => "inkling2_attn_m8_q8",
            "inkling2_attn_m8_rel_f32" => "inkling2_attn_m8_rel_f32_q8",
            "inkling2_attn_m8_split" => "inkling2_attn_m8_split_q8",
            "inkling2_attn_m8_split_rel_f32" => "inkling2_attn_m8_split_rel_f32_q8",
            "inkling2_attn_m8_split_bk64_1_rel_f32" => {
                "inkling2_attn_m8_split_bk64_1_rel_f32_q8"
            }
            "inkling2_attn_m8_bq8_split_rel_f32" => {
                "inkling2_attn_m8_bq8_split_rel_f32_q8"
            }
            "inkling2_attn_m8_bq8_split_bk64_1_rel_f32" => {
                "inkling2_attn_m8_bq8_split_bk64_1_rel_f32_q8"
            }
            other => anyhow::bail!("{other} has no q8 K/V cache variant"),
        }),
        KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
            anyhow::bail!("{name} has no {} K/V cache variant", format.name())
        }
    }
}

/// Relative-position bias GQA attention with zero sink (`head_dim = 128`).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    out: &Tensor,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
) -> Result<()> {
    attention_gated(
        ctx, pass, q, k_cache, v_cache, rel_table, sinks, out, None, rows, n_head,
        n_head_kv, pos0, slots, is_swa, window, extent,
    )
}

/// [`attention`] with optional fused output gate (`out = attn * sigmoid(gate)`).
#[allow(clippy::too_many_arguments)]
pub fn attention_gated(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
) -> Result<()> {
    attention_fused(
        ctx, pass, q, k_cache, v_cache, rel_table, sinks, out, gate, None, rows,
        n_head, n_head_kv, pos0, slots, is_swa, window, extent, 0.0, 0, 0.0,
    )
}

/// [`attention`] with optional fused sigmoid output gate AND optional fused Q L2 clip + log-scale tau.
#[allow(clippy::too_many_arguments)]
pub fn attention_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    let format = kv_cache_format(k_cache, v_cache, n_head_kv)?;
    let p =
        ctx.pipeline(kv_kernel("inkling2_attn", format)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            q.binding(),
            k_cache.binding(),
            v_cache.binding(),
            rel_table.binding(),
            sinks.binding(),
            out.binding(),
            gate.unwrap_or(out).binding(),
            q_clip.unwrap_or(q).binding(),
        ],
        &[
            &u32_bytes(n_head),
            &u32_bytes(n_head_kv),
            &u32_bytes(pos0),
            &u32_bytes(slots),
            &u32_bytes(usize::from(is_swa)),
            &u32_bytes(window),
            &u32_bytes(extent),
            &u32_bytes(usize::from(gate.is_some())),
            &u32_bytes(usize::from(q_clip.is_some())),
            &f32_bytes(qk_clip),
            &u32_bytes(log_floor),
            &f32_bytes(log_alpha),
        ],
        Grid::Threadgroups { groups: (n_head, rows, 1), threadgroup: (32, 1, 1) },
    )
}

/// Prompt-run FlashAttention on the matrix units (`inkling2_attn_mu`, `head_dim = 128`).
/// Requires `ctx.matrix_units()` and `(!is_swa || slots >= 128)`.
#[allow(clippy::too_many_arguments)]
fn attention_mu_inner<const SINK: bool>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rel_fused: Option<(&Tensor, &QWeight, Option<&Tensor>, f32)>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "inkling2_attn_mu requires matrix units");
    ensure_f16_kv("inkling2_attn_mu", k_cache, v_cache)?;
    ensure!(!is_swa || slots >= 128, "inkling2_attn_mu requires slots >= 128 for SWA");
    ensure!(
        n_head.is_multiple_of(n_head_kv),
        "inkling2_attn_mu H={n_head} kvh={n_head_kv}"
    );
    let (kname, r_proj, rel_bias_t, rel_clip_t, rel_ty, rel_clip_thr) = match rel_fused
    {
        Some((rp, rb, rc, thr)) => {
            ensure!(
                rb.ty == GgmlType::F32,
                "attention_mu fused rel_bias requires F32, got {:?}",
                rb.ty
            );
            (
                "inkling2_attn_mu_rel_f32",
                rp,
                &rb.t,
                rc.unwrap_or(rp),
                0u32,
                if rc.is_some() { thr } else { 0.0 },
            )
        }
        None if !SINK => {
            ("glimmer_attn_mu", rel_table, rel_table, rel_table, 3u32, 0.0)
        }
        None => ("inkling2_attn_mu", rel_table, rel_table, rel_table, 3u32, 0.0f32),
    };
    let g = n_head / n_head_kv;
    let p = ctx.pipeline(kname, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            q.binding(),
            k_cache.binding(),
            v_cache.binding(),
            rel_table.binding(),
            sinks.binding(),
            out.binding(),
            gate.unwrap_or(out).binding(),
            q_clip.unwrap_or(q).binding(),
            r_proj.binding(),
            rel_bias_t.binding(),
            rel_clip_t.binding(),
        ],
        &[
            &u32_bytes(n_head),
            &u32_bytes(n_head_kv),
            &u32_bytes(pos0),
            &u32_bytes(slots),
            &u32_bytes(usize::from(is_swa)),
            &u32_bytes(window),
            &u32_bytes(extent),
            &u32_bytes(rows),
            &u32_bytes(usize::from(gate.is_some())),
            &u32_bytes(usize::from(q_clip.is_some())),
            &f32_bytes(qk_clip),
            &u32_bytes(log_floor),
            &f32_bytes(log_alpha),
            &u32_bytes(rel_ty as usize),
            &f32_bytes(rel_clip_thr),
            &u32_bytes(usize::from(out.dtype() == DType::BF16)),
        ],
        Grid::Threadgroups {
            groups: ((rows * g).div_ceil(16), n_head_kv, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_mu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_mu_inner::<true>(
        ctx, pass, q, k_cache, v_cache, rel_table, sinks, out, gate, q_clip, None,
        rows, n_head, n_head_kv, pos0, slots, is_swa, window, extent, qk_clip,
        log_floor, log_alpha,
    )
}

/// Prompt-run FlashAttention on GPUs with subgroup 8x8x8 FP16 cooperative matrices
/// (`inkling2_attn_m8` / `inkling2_attn_m8_rel_f32`, `head_dim = 128`).
/// Requires `!ctx.matrix_units() && ctx.matrix8_f16() && ctx.max_workgroup_invocations() >= 128`
/// and `(!is_swa || slots >= 64)`.
#[allow(clippy::too_many_arguments)]
fn attention_m8_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rel_fused: Option<(&Tensor, &QWeight, Option<&Tensor>, f32)>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    ensure!(
        !ctx.matrix_units()
            && ctx.matrix8_f16()
            && ctx.max_workgroup_invocations() >= 256,
        "inkling2_attn_m8 requires 8x8x8 FP16 cooperative matrices and >= 128 workgroup invocations"
    );
    ensure!(!is_swa || slots >= 64, "inkling2_attn_m8 requires slots >= 64 for SWA");
    ensure!(
        n_head.is_multiple_of(n_head_kv),
        "inkling2_attn_m8 H={n_head} kvh={n_head_kv}"
    );
    let (kname, r_proj, rel_bias_t, rel_clip_t, rel_ty, rel_clip_thr) = match rel_fused
    {
        Some((rp, rb, rc, thr)) => {
            ensure!(
                rb.ty == GgmlType::F32,
                "attention_m8 fused rel_bias requires F32, got {:?}",
                rb.ty
            );
            (
                "inkling2_attn_m8_rel_f32",
                rp,
                &rb.t,
                rc.unwrap_or(rp),
                0u32,
                if rc.is_some() { thr } else { 0.0 },
            )
        }
        None => ("inkling2_attn_m8", rel_table, rel_table, rel_table, 3u32, 0.0f32),
    };
    let g = n_head / n_head_kv;
    let format = kv_cache_format(k_cache, v_cache, n_head_kv)?;
    let p = ctx.pipeline(kv_kernel(kname, format)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            q.binding(),
            k_cache.binding(),
            v_cache.binding(),
            rel_table.binding(),
            sinks.binding(),
            out.binding(),
            gate.unwrap_or(out).binding(),
            q_clip.unwrap_or(q).binding(),
            r_proj.binding(),
            rel_bias_t.binding(),
            rel_clip_t.binding(),
        ],
        &[
            &u32_bytes(n_head),
            &u32_bytes(n_head_kv),
            &u32_bytes(pos0),
            &u32_bytes(slots),
            &u32_bytes(usize::from(is_swa)),
            &u32_bytes(window),
            &u32_bytes(extent),
            &u32_bytes(rows),
            &u32_bytes(usize::from(gate.is_some())),
            &u32_bytes(usize::from(q_clip.is_some())),
            &f32_bytes(qk_clip),
            &u32_bytes(log_floor),
            &f32_bytes(log_alpha),
            &u32_bytes(rel_ty as usize),
            &f32_bytes(rel_clip_thr),
            &u32_bytes(usize::from(out.dtype() == DType::BF16)),
        ],
        Grid::Threadgroups {
            groups: ((rows * g).div_ceil(16), n_head_kv, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_m8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_m8_inner(
        ctx, pass, q, k_cache, v_cache, rel_table, sinks, out, gate, q_clip, None,
        rows, n_head, n_head_kv, pos0, slots, is_swa, window, extent, qk_clip,
        log_floor, log_alpha,
    )
}

/// [`attention_m8`] with fused `D == 16` F32 relative-position bias (`r_proj`, `rel_bias`,
/// optional `rel_clip`). Skips materialising `rel_table` in device memory.
#[allow(clippy::too_many_arguments)]
pub fn attention_m8_rel(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    r_proj: &Tensor,
    rel_bias: &QWeight,
    rel_clip: Option<&Tensor>,
    sinks: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip_thr: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_m8_inner(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        r_proj,
        sinks,
        out,
        gate,
        q_clip,
        Some((r_proj, rel_bias, rel_clip, rel_clip_thr)),
        rows,
        n_head,
        n_head_kv,
        pos0,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        log_floor,
        log_alpha,
    )
}

pub(super) fn choose_g_step_max(
    n_head: usize,
    n_head_kv: usize,
    max_g: usize,
) -> usize {
    if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) {
        return 1;
    }
    let g = n_head / n_head_kv;
    if g <= max_g {
        g
    } else if max_g >= 6 && g.is_multiple_of(6) {
        6
    } else if g.is_multiple_of(4) {
        4
    } else if g.is_multiple_of(3) {
        3
    } else if g.is_multiple_of(2) {
        2
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_attn_combine<const SINK: bool>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    partial: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    chunks: usize,
) -> Result<()> {
    let (name, tg, gz) = if !SINK {
        ("glimmer_attn_combine", 128usize, 1usize)
    } else if chunks <= 32 {
        ("inkling2_attn_combine_s32_z4", 32usize, 4usize)
    } else {
        ("inkling2_attn_combine", 128usize, 1usize)
    };
    let p_comb = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let out_bf16 = usize::from(out.dtype() == DType::BF16);
    pass.dispatch_at(
        &p_comb,
        &[partial.binding(), out.binding(), gate.unwrap_or(out).binding()],
        &[
            &u32_bytes(n_head),
            &u32_bytes(chunks),
            &u32_bytes(usize::from(gate.is_some())),
            &u32_bytes(out_bf16),
        ],
        Grid::Threadgroups { groups: (n_head, rows, gz), threadgroup: (tg, 1, 1) },
    )
}

/// Each partial holds a maximum, a sum and 128 weighted values. The
/// split dispatches pack these by live chunk count, so adjacent rows
/// with the same count have exactly the layout of a multi-row combine.
pub(crate) const PARTIAL_WIDTH: usize = 130;

/// The split kernels accept a zero-initialized `deferred` count for
/// single-row session dispatches. They set it only if a combine is needed.
/// A zero count means the attention kernel wrote its final output
/// directly. Those rows occupy no partial space, but keep their output
/// and gate positions between groups.
pub(crate) fn combine_sessions(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    partial: &Tensor,
    out: &Tensor,
    gate: &Tensor,
    n_head: usize,
    counts: &[usize],
) -> Result<()> {
    if counts.iter().all(|&c| c == 0) {
        return Ok(());
    }
    pass.level_barrier(&[partial])?;
    let width = n_head * 128;
    let mut start = 0;
    let mut row = 0;
    for group in counts.chunk_by(|a, b| a == b) {
        let chunks = group[0];
        let n = group.len();
        if chunks != 0 {
            let len = n * n_head * chunks * PARTIAL_WIDTH;
            dispatch_attn_combine::<true>(
                ctx,
                pass,
                &partial.view(start, &[len])?,
                &out.view(row * width, &[n * width])?,
                Some(&gate.view(row * width, &[n * width])?),
                n,
                n_head,
                chunks,
            )?;
            start += len;
        }
        row += n;
    }
    Ok(())
}

pub(crate) fn split_grid(max_keys: usize, base_wgs: usize) -> (usize, usize) {
    let max_chunks = if base_wgs >= 32 && max_keys <= 128 {
        1
    } else {
        let min_chunk = if max_keys <= 128 {
            16
        } else if max_keys <= 512 {
            64
        } else if max_keys <= 2048 {
            128
        } else {
            256
        };
        max_keys.div_ceil(min_chunk).clamp(1, ATTN_SPLIT_MAX_CHUNKS)
    };
    aligned_split_grid::<16>(max_keys, max_chunks)
}

/// Round the span before counting live chunks. The combine pass must not
/// read the extra partials that alignment or a short tail can eliminate.
fn aligned_split_grid<const ALIGN: usize>(
    max_keys: usize,
    max_chunks: usize,
) -> (usize, usize) {
    let chunk_keys = max_keys.div_ceil(max_chunks).next_multiple_of(ALIGN);
    let chunks = max_keys.div_ceil(chunk_keys).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    (chunks, chunk_keys)
}

/// Split-K + GQA-shared relative-position bias attention with implicit zero sink
/// (`head_dim = 128`). `partial` must hold at least `rows * n_head * ATTN_SPLIT_MAX_CHUNKS * 130` f32s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_split_inner<const SINK: bool>(
    deferred: Option<&mut usize>,
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rel_fused: Option<(&Tensor, &QWeight, Option<&Tensor>, f32)>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    let format = if SINK {
        kv_cache_format(k_cache, v_cache, n_head_kv)?
    } else {
        ensure_f16_kv("glimmer_attn_split", k_cache, v_cache)?;
        KvFormat::Bf16
    };
    let g_step = choose_g_step_max(n_head, n_head_kv, 4);
    let max_keys = if is_swa { (pos0 + rows).min(window) } else { pos0 + rows }.max(1);
    let (chunks, chunk_keys) = split_grid(max_keys, (n_head / g_step) * rows);

    if let Some((rp, rb, rc, thr)) = rel_fused {
        ensure_f16_kv("inkling2_attn_split_rel_f32", k_cache, v_cache)?;
        ensure!(
            rb.ty == GgmlType::F32,
            "attention_split fused rel_bias requires F32, got {:?}",
            rb.ty
        );
        let rel_clip_thr = if rc.is_some() { thr } else { 0.0 };
        let p_split =
            ctx.pipeline("inkling2_attn_split_rel_f32", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_split,
            &[
                q.binding(),
                k_cache.binding(),
                v_cache.binding(),
                rel_table.binding(),
                sinks.binding(),
                partial.binding(),
                q_clip.unwrap_or(q).binding(),
                out.binding(),
                gate.unwrap_or(out).binding(),
                rp.binding(),
                rb.t.binding(),
                rc.unwrap_or(rp).binding(),
            ],
            &[
                &u32_bytes(n_head),
                &u32_bytes(n_head_kv),
                &u32_bytes(g_step),
                &u32_bytes(pos0),
                &u32_bytes(slots),
                &u32_bytes(usize::from(is_swa)),
                &u32_bytes(window),
                &u32_bytes(extent),
                &u32_bytes(usize::from(q_clip.is_some())),
                &f32_bytes(qk_clip),
                &u32_bytes(log_floor),
                &f32_bytes(log_alpha),
                &u32_bytes(chunks),
                &u32_bytes(chunk_keys),
                &u32_bytes(usize::from(gate.is_some())),
                &f32_bytes(rel_clip_thr),
                &u32_bytes(usize::from(out.dtype() == DType::BF16)),
            ],
            Grid::Threadgroups {
                groups: (chunks, n_head / g_step, rows),
                threadgroup: (128, 1, 1),
            },
        )?;
    } else {
        let p_split = ctx.pipeline(
            if SINK {
                kv_kernel("inkling2_attn_split", format)?
            } else {
                "glimmer_attn_split"
            },
            SOURCE,
            MslVersion::V3_1,
        )?;
        pass.dispatch_at(
            &p_split,
            &[
                q.binding(),
                k_cache.binding(),
                v_cache.binding(),
                rel_table.binding(),
                sinks.binding(),
                partial.binding(),
                q_clip.unwrap_or(q).binding(),
                out.binding(),
                gate.unwrap_or(out).binding(),
            ],
            &[
                &u32_bytes(n_head),
                &u32_bytes(n_head_kv),
                &u32_bytes(g_step),
                &u32_bytes(pos0),
                &u32_bytes(slots),
                &u32_bytes(usize::from(is_swa)),
                &u32_bytes(window),
                &u32_bytes(extent),
                &u32_bytes(usize::from(q_clip.is_some())),
                &f32_bytes(qk_clip),
                &u32_bytes(log_floor),
                &f32_bytes(log_alpha),
                &u32_bytes(chunks),
                &u32_bytes(chunk_keys),
                &u32_bytes(usize::from(gate.is_some())),
                &u32_bytes(usize::from(out.dtype() == DType::BF16)),
            ],
            Grid::Threadgroups {
                groups: (chunks, n_head / g_step, rows),
                threadgroup: (128, 1, 1),
            },
        )?;
    }
    if chunks == 1 {
        return Ok(());
    }
    if let Some(count) = deferred {
        *count = chunks;
        return Ok(());
    }
    pass.level_barrier(&[partial])?;
    dispatch_attn_combine::<SINK>(ctx, pass, partial, out, gate, rows, n_head, chunks)
}

#[allow(clippy::too_many_arguments)]
pub fn attention_split_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_split_inner::<true>(
        None, ctx, pass, q, k_cache, v_cache, rel_table, sinks, partial, out, gate,
        q_clip, None, rows, n_head, n_head_kv, pos0, slots, is_swa, window, extent,
        qk_clip, log_floor, log_alpha,
    )
}

/// [`attention_split_fused`] with fused `D == 16` F32 relative-position bias computed on the fly.
#[allow(clippy::too_many_arguments)]
pub fn attention_split_rel(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    r_proj: &Tensor,
    rel_bias: &QWeight,
    rel_clip: Option<&Tensor>,
    sinks: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip_thr: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_split_inner::<true>(
        None,
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        r_proj,
        sinks,
        partial,
        out,
        gate,
        q_clip,
        Some((r_proj, rel_bias, rel_clip, rel_clip_thr)),
        rows,
        n_head,
        n_head_kv,
        pos0,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        log_floor,
        log_alpha,
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/gated_attention.rs"]
mod tests;
