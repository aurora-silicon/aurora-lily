//! Inkling 2 Mini GPU kernels (`vulkan/inkling2.comp`).
//!
//! Dispatches RMSNorm, L2 clip + log-scale tau, block attention-residual mix,
//! rank-64 loop controllers, causal short convolutions (static & dynamic),
//! relative-position bias attention with zero sink, SITU MoE, and generic
//! GGML embedding gather / MoE expert projections.

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::attention::{KV_Q8_GROUP, KvFormat};
use crate::kernels::glm53::QWeight;
use crate::kernels::grouped_moe::{GroupTiles, Grouping};
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// Bytes one Inkling 2 K or V cache row (one token, all `kv_width` channels
/// of a layer) takes in `format`: `kv_width` f16 values for
/// [`KvFormat::Bf16`] (the model's 16-bit cache), or `kv_width` int8 values
/// followed by their `kv_width / KV_Q8_GROUP` f16 scales for [`KvFormat::Q8`]
/// (1.0625 bytes a value). Every row stays contiguous, so the ring, prefix,
/// snapshot and disk copies move q8 rows exactly as they move f16 rows.
pub fn kv_row_bytes(format: KvFormat, kv_width: usize) -> usize {
    match format {
        KvFormat::Q8 => KvFormat::Q8.row_bytes(kv_width),
        KvFormat::Bf16 | KvFormat::Q4 | KvFormat::Nvfp4 => kv_width * DType::F16.size(),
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
        KvFormat::Q4 | KvFormat::Nvfp4 => {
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
/// `Inkling2Model::kv_format`), so a q8 cache here is a routing bug.
fn ensure_f16_kv(kernel: &str, k: &Tensor, v: &Tensor) -> Result<()> {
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
        KvFormat::Q4 | KvFormat::Nvfp4 => {
            anyhow::bail!("{name} has no {} K/V cache variant", format.name())
        }
    }
}

/// RMSNorm: `y[r] = rms(x[r], eps) * w` (or without `w` when `w` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: Option<&Tensor>,
    y: &Tensor,
    rows: usize,
    d: usize,
    eps: f32,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_rms_norm", SOURCE, MslVersion::V3_1)?;
    let out_bf16 = usize::from(y.dtype() == DType::BF16);
    let tg = if d.is_multiple_of(384)
        && d / 12 <= 256
        && d / 12 <= ctx.max_workgroup_invocations()
    {
        d / 12
    } else {
        256
    };
    pass.dispatch_at(
        &p,
        &[x.binding(), w.unwrap_or(x).binding(), y.binding()],
        &[
            &u32_bytes(d),
            &f32_bytes(eps),
            &u32_bytes(usize::from(w.is_some())),
            &u32_bytes(out_bf16),
        ],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Per-head L2 clip with optional per-channel scale and optional log-scale `tau(pos)`.
#[allow(clippy::too_many_arguments)]
pub fn l2_clip(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    scale: Option<&Tensor>,
    y: &Tensor,
    rows: usize,
    n_heads: usize,
    dim: usize,
    thresh: f32,
    pos0: usize,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_l2_clip", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x.binding(), scale.unwrap_or(x).binding(), y.binding()],
        &[
            &u32_bytes(n_heads),
            &u32_bytes(dim),
            &f32_bytes(thresh),
            &u32_bytes(usize::from(scale.is_some())),
            &u32_bytes(pos0),
            &u32_bytes(log_floor),
            &f32_bytes(log_alpha),
        ],
        Grid::Threadgroups { groups: (n_heads, rows, 1), threadgroup: (32, 1, 1) },
    )
}

/// Block attention-residual mix: `states_ptrs` is a GPU `u64` array of `n_states`
/// buffer addresses (each `[rows, h]` f32), `queries` is `[n_q, h]` f32, `out` is
/// `[n_q, rows, h]` f32.
#[allow(clippy::too_many_arguments)]
pub fn attn_res_mix(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    states_ptrs: &Tensor,
    queries: &Tensor,
    out: &Tensor,
    rows: usize,
    h: usize,
    n_states: usize,
    n_q: usize,
    eps: f32,
) -> Result<()> {
    attn_res_mix_fused(
        ctx,
        pass,
        states_ptrs,
        queries,
        out,
        None,
        None,
        rows,
        h,
        n_states,
        n_q,
        eps,
        eps,
    )
}

/// [`attn_res_mix`] with optional fused copy of the last state (`cur -> copy_dst`)
/// and optional fused RMSNorm (`out = rms_norm(out, norm_w)` when `n_q == 1`).
#[allow(clippy::too_many_arguments)]
pub fn attn_res_mix_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    states_ptrs: &Tensor,
    queries: &Tensor,
    out: &Tensor,
    copy_dst: Option<&Tensor>,
    norm_w: Option<&Tensor>,
    rows: usize,
    h: usize,
    n_states: usize,
    n_q: usize,
    eps: f32,
    norm_eps: f32,
) -> Result<()> {
    ensure!((1..=16).contains(&n_states), "inkling2_mix n_states={n_states}");
    ensure!((1..=4).contains(&n_q), "inkling2_mix n_q={n_q}");
    let out_bf16 = usize::from(out.dtype() == DType::BF16);
    let (name, tg) = if h.is_multiple_of(4) && h <= 4096 {
        let want = (h / 4).div_ceil(32) * 32;
        if want <= ctx.max_workgroup_invocations() {
            if n_q == 1 && n_states <= 4 && want <= 20 * 32 {
                ("inkling2_mix_q1_s4", want)
            } else if n_q == 1 && n_states <= 8 && want <= 20 * 32 {
                ("inkling2_mix_q1", want)
            } else if n_states <= 4 && want <= 20 * 32 {
                ("inkling2_mix_s4", want)
            } else {
                ("inkling2_mix", want)
            }
        } else {
            ("inkling2_mix", 256)
        }
    } else {
        ("inkling2_mix", 256)
    };
    ensure!(
        out_bf16 == 0 || name == "inkling2_mix_q1" || name == "inkling2_mix_q1_s4",
        "BF16 output only supported on inkling2_mix_q1"
    );
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            states_ptrs.binding(),
            queries.binding(),
            out.binding(),
            copy_dst.unwrap_or(out).binding(),
            norm_w.unwrap_or(out).binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(n_states),
            &u32_bytes(n_q),
            &f32_bytes(eps),
            &u32_bytes(usize::from(copy_dst.is_some())),
            &u32_bytes(usize::from(norm_w.is_some())),
            &f32_bytes(norm_eps),
            &u32_bytes(out_bf16),
        ],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Fused 3-query `attn_res_mix` + optional `copy_dst` + 3-way RMSNorm (+ optional BF16 output).
#[allow(clippy::too_many_arguments)]
pub fn attn_res_mix_q3_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    states_ptrs: &Tensor,
    queries: &Tensor,
    copy_dst: Option<&Tensor>,
    norm_w: [&Tensor; 3],
    out: [&Tensor; 3],
    rows: usize,
    h: usize,
    n_states: usize,
    eps: f32,
    norm_eps: f32,
) -> Result<()> {
    ensure!((1..=8).contains(&n_states), "inkling2_mix_q3_norm n_states={n_states}");
    ensure!(h.is_multiple_of(4) && h <= 2560, "inkling2_mix_q3_norm h={h}");
    let tg = (h / 4).div_ceil(32) * 32;
    ensure!(
        tg <= ctx.max_workgroup_invocations() && tg <= 20 * 32,
        "inkling2_mix_q3_norm tg={tg}"
    );
    let out_bf16 = usize::from(out[0].dtype() == DType::BF16);
    ensure!(
        out[1].dtype() == out[0].dtype() && out[2].dtype() == out[0].dtype(),
        "inkling2_mix_q3_norm output dtype mismatch"
    );
    let p = ctx.pipeline("inkling2_mix_q3_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            states_ptrs.binding(),
            queries.binding(),
            copy_dst.unwrap_or(out[0]).binding(),
            norm_w[0].binding(),
            norm_w[1].binding(),
            norm_w[2].binding(),
            out[0].binding(),
            out[1].binding(),
            out[2].binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(n_states),
            &f32_bytes(eps),
            &u32_bytes(usize::from(copy_dst.is_some())),
            &f32_bytes(norm_eps),
            &u32_bytes(out_bf16),
        ],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Loop controller input: `out[r] = [rms(cur[r]); rms(msg[r])]` (`[rows, 2 * h]`).
#[allow(clippy::too_many_arguments)]
pub fn ctrl_concat_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: &Tensor,
    msg: &Tensor,
    out: &Tensor,
    rows: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_ctrl_concat_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[cur.binding(), msg.binding(), out.binding()],
        &[&u32_bytes(h), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (rows, 2, 1), threadgroup: (256, 1, 1) },
    )
}

/// Whether [`ctrl_down_prefill_bf16_m8`] can fuse `ctrl_concat_norm` and the
/// BF16 `w_down` projection on 8x8x8 native BF16 cooperative matrices
/// (`vulkan/inkling2_ctrl_down_m8.comp`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn ctrl_down_prefill_bf16_m8_supported(
    ctx: &MetalContext,
    w_down: &QWeight,
    cur: &Tensor,
    msg: &Tensor,
    mid: &Tensor,
    rows: usize,
    h: usize,
    rank: usize,
) -> bool {
    !ctx.matrix_units()
        && ctx.matrix8_bf16()
        && ctx.max_workgroup_invocations() >= 256
        && rows > 0
        && h > 0
        && h.is_multiple_of(64)
        && rank > 0
        && w_down.ty == GgmlType::Bf16
        && w_down.rows == rank
        && w_down.cols == h * 2
        && w_down.row_bytes == h * 4
        && cur.dtype() == DType::F32
        && msg.dtype() == DType::F32
        && mid.dtype() == DType::F32
        && cur.binding().1.is_multiple_of(4)
        && msg.binding().1.is_multiple_of(4)
        && mid.binding().1.is_multiple_of(4)
}

/// Fused single-pass prefill loop controller concat-RMSNorm + BF16 `w_down`
/// projection on 8x8x8 BF16 cooperative matrices (`inkling2_ctrl_down_prefill_bf16_m8`),
/// eliminating the `[rows, 2 * h]` F32 `ctrl_cat` DRAM round-trip.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn ctrl_down_prefill_bf16_m8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: &Tensor,
    msg: &Tensor,
    w_down: &QWeight,
    mid: &Tensor,
    rows: usize,
    h: usize,
    rank: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        ctrl_down_prefill_bf16_m8_supported(ctx, w_down, cur, msg, mid, rows, h, rank),
        "ctrl_down_prefill_bf16_m8 unsupported shape/device"
    );
    let need_rh = rows
        .checked_mul(h)
        .ok_or_else(|| anyhow::anyhow!("ctrl_down_prefill_bf16_m8 rows*h overflow"))?;
    let need_rr = rows.checked_mul(rank).ok_or_else(|| {
        anyhow::anyhow!("ctrl_down_prefill_bf16_m8 rows*rank overflow")
    })?;
    let need_w = rank.checked_mul(w_down.row_bytes).ok_or_else(|| {
        anyhow::anyhow!("ctrl_down_prefill_bf16_m8 weight bytes overflow")
    })?;
    ensure!(cur.numel() >= need_rh && msg.numel() >= need_rh);
    ensure!(mid.numel() >= need_rr);
    ensure!(w_down.t.byte_len() >= need_w);
    ensure!(
        u32::try_from(rows).is_ok()
            && u32::try_from(h).is_ok()
            && u32::try_from(rank).is_ok()
            && u32::try_from(w_down.row_bytes).is_ok(),
        "ctrl_down_prefill_bf16_m8 dimensions exceed u32"
    );
    crate::kernels::ensure_disjoint(mid, cur, "ctrl_down_prefill_bf16_m8 cur")?;
    crate::kernels::ensure_disjoint(mid, msg, "ctrl_down_prefill_bf16_m8 msg")?;
    crate::kernels::ensure_disjoint(
        mid,
        &w_down.t,
        "ctrl_down_prefill_bf16_m8 w_down",
    )?;
    let p =
        ctx.pipeline("inkling2_ctrl_down_prefill_bf16_m8", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[cur.binding(), msg.binding(), w_down.t.binding(), mid.binding()],
        &[
            &u32_bytes(rows),
            &u32_bytes(h),
            &u32_bytes(rank),
            &u32_bytes(w_down.row_bytes),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups {
            groups: (rank.div_ceil(64), rows.div_ceil(32), 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Summation order of the BF16 loop-controller kernels ([`ctrl_down_f32`],
/// [`ctrl_down3_f32`], [`ctrl_blend_f32`], [`ctrl_blend3_f32`]).
///
/// The BF16 kernels normally give each lane eight weights per step, while
/// the F32 kernels give it four. Float addition is not associative, so the
/// same values summed in the two orders differ in the last bits. Weights that
/// were repacked losslessly from F32 at load time use [`CtrlOrder::F32`] to
/// reproduce the F32 kernel's results bit for bit. The flag has no effect on
/// F32 weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CtrlOrder {
    /// The BF16 kernel's own eight-wide steps (BF16 checkpoints).
    #[default]
    Native,
    /// The F32 kernel's four-wide steps (BF16 weights repacked from F32).
    F32,
}

impl CtrlOrder {
    fn flag(self) -> usize {
        usize::from(self == Self::F32)
    }
}

/// Fused F32/BF16 loop controller concat-norm + down-projection (`[rows, rank]`).
/// Loads each `W_down` weight vector ONCE across all `rows <= 8` tokens.
#[allow(clippy::too_many_arguments)]
pub fn ctrl_down_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: &Tensor,
    msg: &Tensor,
    w_down: &QWeight,
    mid: &Tensor,
    rows: usize,
    h: usize,
    rank: usize,
    eps: f32,
    order: CtrlOrder,
) -> Result<()> {
    ensure!(rows <= 8, "ctrl_down_f32 rows={rows} > 8");
    let name = match w_down.ty {
        GgmlType::F32 => "inkling2_ctrl_down_f32",
        GgmlType::Bf16 => "inkling2_ctrl_down_bf16",
        other => anyhow::bail!("ctrl_down unsupported weight type {other:?}"),
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[cur.binding(), msg.binding(), w_down.t.binding(), mid.binding()],
        &[
            &u32_bytes(h),
            &u32_bytes(rank),
            &f32_bytes(eps),
            &u32_bytes(rows),
            &u32_bytes(order.flag()),
        ],
        Grid::Threadgroups { groups: (rank, rows, 1), threadgroup: (32, 1, 1) },
    )
}

/// Fused F32/BF16 loop controller gain+forget projection + blend (`out = (1-tanh(f))*cur + tanh(g)*msg`).
/// Loads each `W_gain`/`W_forget` row ONCE across all `rows <= 8` tokens.
#[allow(clippy::too_many_arguments)]
pub fn ctrl_blend_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: &Tensor,
    msg: &Tensor,
    mid: &Tensor,
    w_gain: &QWeight,
    w_forget: &QWeight,
    out: &Tensor,
    rows: usize,
    h: usize,
    rank: usize,
    order: CtrlOrder,
) -> Result<()> {
    ctrl_blend_norm_f32(
        ctx, pass, cur, msg, mid, w_gain, w_forget, out, None, rows, h, rank, 1e-6,
        order,
    )
}

/// [`ctrl_blend_f32`] with optional fused RMSNorm (`h <= 3072 && h % 4 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn ctrl_blend_norm_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: &Tensor,
    msg: &Tensor,
    mid: &Tensor,
    w_gain: &QWeight,
    w_forget: &QWeight,
    out: &Tensor,
    norm_w: Option<&Tensor>,
    rows: usize,
    h: usize,
    rank: usize,
    norm_eps: f32,
    order: CtrlOrder,
) -> Result<()> {
    ensure!(rows <= 8 && rank <= 128, "ctrl_blend_f32 rows={rows} rank={rank}");
    ensure!(
        w_gain.ty == w_forget.ty,
        "ctrl_blend mismatched types {:?} vs {:?}",
        w_gain.ty,
        w_forget.ty
    );
    if norm_w.is_some() {
        ensure!(
            h <= 3072 && h.is_multiple_of(4),
            "ctrl_blend fused norm requires h <= 3072 and h % 4 == 0"
        );
    }
    let name = match w_gain.ty {
        GgmlType::F32 => "inkling2_ctrl_blend_f32",
        GgmlType::Bf16 => "inkling2_ctrl_blend_bf16",
        other => anyhow::bail!("ctrl_blend unsupported weight type {other:?}"),
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            cur.binding(),
            msg.binding(),
            mid.binding(),
            w_gain.t.binding(),
            w_forget.t.binding(),
            out.binding(),
            norm_w.unwrap_or(out).binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(rank),
            &u32_bytes(rows),
            &f32_bytes(norm_eps),
            &u32_bytes(order.flag()),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(32), rows, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Batched 3-way F32/BF16 loop controller down-projection (1 dispatch for Q, K, V).
/// Loads each `W_down` weight vector ONCE across all `rows <= 8` tokens.
#[allow(clippy::too_many_arguments)]
pub fn ctrl_down3_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: [&Tensor; 3],
    msg_out: &Tensor,
    w_down: [&QWeight; 3],
    mid_out: &Tensor,
    rows: usize,
    h: usize,
    rank: usize,
    eps: f32,
    order: CtrlOrder,
) -> Result<()> {
    ensure!(rows <= 8, "ctrl_down3_f32 rows={rows} > 8");
    let ty = w_down[0].ty;
    ensure!(
        w_down[1].ty == ty && w_down[2].ty == ty,
        "ctrl_down3 mismatched weight types"
    );
    let name = match ty {
        GgmlType::F32 => "inkling2_ctrl_down3_f32",
        GgmlType::Bf16 => "inkling2_ctrl_down3_bf16",
        other => anyhow::bail!("ctrl_down3 unsupported weight type {other:?}"),
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            cur[0].binding(),
            cur[1].binding(),
            cur[2].binding(),
            msg_out.binding(),
            w_down[0].t.binding(),
            w_down[1].t.binding(),
            w_down[2].t.binding(),
            mid_out.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(rank),
            &f32_bytes(eps),
            &u32_bytes(rows),
            &u32_bytes(order.flag()),
        ],
        Grid::Threadgroups {
            groups: (rank.div_ceil(2), rows, 3),
            threadgroup: (64, 1, 1),
        },
    )
}

/// Batched 3-way F32/BF16 coalesced loop controller gain+forget+blend (1 dispatch for Q, K, V).
/// Loads each `W_gain`/`W_forget` row ONCE across all `rows <= 8` tokens.
#[allow(clippy::too_many_arguments)]
pub fn ctrl_blend3_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: [&Tensor; 3],
    msg_out: &Tensor,
    mid_out: &Tensor,
    w_gain: [&QWeight; 3],
    w_forget: [&QWeight; 3],
    out: [&Tensor; 3],
    rows: usize,
    h: usize,
    rank: usize,
    order: CtrlOrder,
) -> Result<()> {
    ctrl_blend3_norm_f32(
        ctx, pass, cur, msg_out, mid_out, w_gain, w_forget, out, None, rows, h, rank,
        1e-6, order,
    )
}

/// [`ctrl_blend3_f32`] with optional fused 3-way RMSNorm (`h <= 3072 && h % 4 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn ctrl_blend3_norm_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: [&Tensor; 3],
    msg_out: &Tensor,
    mid_out: &Tensor,
    w_gain: [&QWeight; 3],
    w_forget: [&QWeight; 3],
    out: [&Tensor; 3],
    norm_w: Option<[&Tensor; 3]>,
    rows: usize,
    h: usize,
    rank: usize,
    norm_eps: f32,
    order: CtrlOrder,
) -> Result<()> {
    ensure!(rows <= 8 && rank <= 128, "ctrl_blend3_f32 rows={rows} rank={rank}");
    let ty = w_gain[0].ty;
    ensure!(
        w_gain[1].ty == ty
            && w_gain[2].ty == ty
            && w_forget[0].ty == ty
            && w_forget[1].ty == ty
            && w_forget[2].ty == ty,
        "ctrl_blend3 mismatched weight types"
    );
    if norm_w.is_some() {
        ensure!(
            h <= 3072 && h.is_multiple_of(4),
            "ctrl_blend3 fused norm requires h <= 3072 and h % 4 == 0"
        );
    }
    let name = match ty {
        GgmlType::F32 => "inkling2_ctrl_blend3_f32",
        GgmlType::Bf16 => "inkling2_ctrl_blend3_bf16",
        other => anyhow::bail!("ctrl_blend3 unsupported weight type {other:?}"),
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let nw = norm_w.unwrap_or(out);
    pass.dispatch_at(
        &p,
        &[
            cur[0].binding(),
            cur[1].binding(),
            cur[2].binding(),
            msg_out.binding(),
            mid_out.binding(),
            w_gain[0].t.binding(),
            w_gain[1].t.binding(),
            w_gain[2].t.binding(),
            w_forget[0].t.binding(),
            w_forget[1].t.binding(),
            w_forget[2].t.binding(),
            out[0].binding(),
            out[1].binding(),
            out[2].binding(),
            nw[0].binding(),
            nw[1].binding(),
            nw[2].binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(rank),
            &u32_bytes(rows),
            &u32_bytes(usize::from(norm_w.is_some())),
            &f32_bytes(norm_eps),
            &u32_bytes(order.flag()),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(32), rows, 3),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Workgroup size (`1024` or `512`) for [`ctrl_full_norm`] if the device and
/// tensor shapes satisfy its shared-memory and vectorization constraints.
pub fn ctrl_full_norm_supported(
    ctx: &MetalContext,
    h: usize,
    rank: usize,
    n_states: usize,
) -> Option<usize> {
    if h == 0
        || h > 3072
        || !h.is_multiple_of(8)
        || rank == 0
        || rank > 128
        || !rank.is_multiple_of(8)
        || n_states > 4
        || ctx.max_workgroup_shared_memory() < 27 * 1024
    {
        return None;
    }
    let tg = if ctx.max_workgroup_invocations() >= 1024 {
        1024
    } else if ctx.max_workgroup_invocations() >= 512 {
        512
    } else {
        return None;
    };
    if n_states > 0 && h / 4 > tg {
        return None;
    }
    Some(tg)
}

/// Single-dispatch fused loop controller: optional `attn_res_mix` (`n_states <= 4`)
/// + optional `copy_dst` + `ctrl_down` + `ctrl_blend` + optional `rms_norm` (+ BF16).
#[allow(clippy::too_many_arguments)]
pub fn ctrl_full_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: &Tensor,
    msg: &Tensor,
    w_down: &QWeight,
    w_gain: &QWeight,
    w_forget: &QWeight,
    norm_w: Option<&Tensor>,
    out: &Tensor,
    mix: Option<(&Tensor, &Tensor, Option<&Tensor>, usize)>,
    rows: usize,
    h: usize,
    rank: usize,
    eps: f32,
    norm_eps: f32,
) -> Result<()> {
    let n_states = mix.map_or(0, |(_, _, _, n)| n);
    let tg = ctrl_full_norm_supported(ctx, h, rank, n_states).ok_or_else(|| {
        anyhow::anyhow!(
            "ctrl_full_norm unsupported for h={h} rank={rank} n_states={n_states}"
        )
    })?;
    let ty = w_down.ty;
    ensure!(
        w_gain.ty == ty && w_forget.ty == ty,
        "ctrl_full_norm mismatched weight types"
    );
    let out_bf16 = usize::from(out.dtype() == DType::BF16);
    ensure!(
        out_bf16 == 0 || norm_w.is_some(),
        "ctrl_full_norm BF16 output requires fused norm"
    );
    let name = match ty {
        GgmlType::F32 => "inkling2_ctrl_full_norm_f32",
        GgmlType::Bf16 => "inkling2_ctrl_full_norm_bf16",
        other => anyhow::bail!("ctrl_full_norm unsupported weight type {other:?}"),
    };
    let (cur_or_ptrs, mix_q, copy_dst, has_copy) = match mix {
        Some((ptrs, q, cpy, n)) => {
            ensure!((1..=4).contains(&n), "ctrl_full_norm mix n_states={n}");
            (ptrs, q, cpy.unwrap_or(out), usize::from(cpy.is_some()))
        }
        None => (cur, cur, out, 0),
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            cur_or_ptrs.binding(),
            msg.binding(),
            w_down.t.binding(),
            w_gain.t.binding(),
            w_forget.t.binding(),
            norm_w.unwrap_or(out).binding(),
            out.binding(),
            mix_q.binding(),
            copy_dst.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(rank),
            &f32_bytes(eps),
            &u32_bytes(usize::from(norm_w.is_some())),
            &f32_bytes(norm_eps),
            &u32_bytes(out_bf16),
            &u32_bytes(n_states),
            &u32_bytes(has_copy),
        ],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Workgroup size (`1024` or `512`) for [`ctrl_full3_norm`] if supported.
pub fn ctrl_full3_norm_supported(
    ctx: &MetalContext,
    h: usize,
    rank: usize,
) -> Option<usize> {
    if h == 0
        || h > 3072
        || !h.is_multiple_of(8)
        || rank == 0
        || rank > 128
        || !rank.is_multiple_of(8)
        || ctx.max_workgroup_shared_memory() < 26 * 1024
    {
        return None;
    }
    if ctx.max_workgroup_invocations() >= 1024 {
        Some(1024)
    } else if ctx.max_workgroup_invocations() >= 512 {
        Some(512)
    } else {
        None
    }
}

/// Single-dispatch fused 3-way (Q, K, V) loop controller:
/// `ctrl_down3` + `ctrl_blend3` + optional 3-way `rms_norm3` (+ optional BF16 output).
#[allow(clippy::too_many_arguments)]
pub fn ctrl_full3_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: [&Tensor; 3],
    msg_out: &Tensor,
    w_down: [&QWeight; 3],
    w_gain: [&QWeight; 3],
    w_forget: [&QWeight; 3],
    norm_w: Option<[&Tensor; 3]>,
    out: [&Tensor; 3],
    rows: usize,
    h: usize,
    rank: usize,
    eps: f32,
    norm_eps: f32,
) -> Result<()> {
    let tg = ctrl_full3_norm_supported(ctx, h, rank).ok_or_else(|| {
        anyhow::anyhow!("ctrl_full3_norm unsupported for h={h} rank={rank}")
    })?;
    let ty = w_down[0].ty;
    ensure!(
        w_down[1].ty == ty
            && w_down[2].ty == ty
            && w_gain[0].ty == ty
            && w_gain[1].ty == ty
            && w_gain[2].ty == ty
            && w_forget[0].ty == ty
            && w_forget[1].ty == ty
            && w_forget[2].ty == ty,
        "ctrl_full3_norm mismatched weight types"
    );
    ensure!(
        out[1].dtype() == out[0].dtype() && out[2].dtype() == out[0].dtype(),
        "ctrl_full3_norm output dtype mismatch"
    );
    let out_bf16 = usize::from(out[0].dtype() == DType::BF16);
    ensure!(
        out_bf16 == 0 || norm_w.is_some(),
        "ctrl_full3_norm BF16 output requires fused norm"
    );
    let name = match ty {
        GgmlType::F32 => "inkling2_ctrl_full3_norm_f32",
        GgmlType::Bf16 => "inkling2_ctrl_full3_norm_bf16",
        other => anyhow::bail!("ctrl_full3_norm unsupported weight type {other:?}"),
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let nw = norm_w.unwrap_or(out);
    pass.dispatch_at(
        &p,
        &[
            cur[0].binding(),
            cur[1].binding(),
            cur[2].binding(),
            msg_out.binding(),
            w_down[0].t.binding(),
            w_down[1].t.binding(),
            w_down[2].t.binding(),
            w_gain[0].t.binding(),
            w_gain[1].t.binding(),
            w_gain[2].t.binding(),
            w_forget[0].t.binding(),
            w_forget[1].t.binding(),
            w_forget[2].t.binding(),
            nw[0].binding(),
            nw[1].binding(),
            nw[2].binding(),
            out[0].binding(),
            out[1].binding(),
            out[2].binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(rank),
            &f32_bytes(eps),
            &u32_bytes(rows),
            &u32_bytes(usize::from(norm_w.is_some())),
            &f32_bytes(norm_eps),
            &u32_bytes(out_bf16),
        ],
        Grid::Threadgroups { groups: (rows, 3, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Batched 3-way RMSNorm (1 dispatch for Q, K, V).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm3(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: [&Tensor; 3],
    w: [&Tensor; 3],
    y: [&Tensor; 3],
    rows: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_rms_norm3", SOURCE, MslVersion::V3_1)?;
    let out_bf16 = usize::from(y[0].dtype() == DType::BF16);
    let tg = if h.is_multiple_of(384)
        && h / 12 <= 256
        && h / 12 <= ctx.max_workgroup_invocations()
    {
        h / 12
    } else {
        256
    };
    pass.dispatch_at(
        &p,
        &[
            x[0].binding(),
            x[1].binding(),
            x[2].binding(),
            w[0].binding(),
            w[1].binding(),
            w[2].binding(),
            y[0].binding(),
            y[1].binding(),
            y[2].binding(),
        ],
        &[&u32_bytes(h), &f32_bytes(eps), &u32_bytes(out_bf16)],
        Grid::Threadgroups { groups: (rows, 3, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Loop controller blend: `out = (1 - tanh(forget)) * cur + tanh(gain) * msg`.
#[allow(clippy::too_many_arguments)]
pub fn ctrl_blend(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: &Tensor,
    msg: &Tensor,
    gain: &Tensor,
    forget: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_ctrl_blend", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            cur.binding(),
            msg.binding(),
            gain.binding(),
            forget.binding(),
            out.binding(),
        ],
        &[&u32_bytes(n)],
        Grid::Threadgroups {
            groups: (n.div_ceil(256), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Whether [`ctrl_blend_prefill_bf16_m8`] can fuse `gain = mid * w_gain^T`,
/// `forget = mid * w_forget^T`, and `out = (1 - tanh(forget)) * cur + tanh(gain) * msg`
/// on 8x8x8 BF16 cooperative matrices (`vulkan/inkling2_ctrl_m8.comp`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn ctrl_blend_prefill_bf16_m8_supported(
    ctx: &MetalContext,
    w_gain: &QWeight,
    w_forget: &QWeight,
    cur: &Tensor,
    msg: &Tensor,
    mid: &Tensor,
    out: &Tensor,
    rows: usize,
    h: usize,
    rank: usize,
) -> bool {
    !ctx.matrix_units()
        && ctx.matrix8_bf16()
        && ctx.max_workgroup_invocations() >= 256
        && rows > 0
        && h > 0
        && rank > 0
        && rank.is_multiple_of(32)
        && w_gain.ty == GgmlType::Bf16
        && w_forget.ty == GgmlType::Bf16
        && w_gain.rows == h
        && w_forget.rows == h
        && w_gain.cols == rank
        && w_forget.cols == rank
        && w_gain.row_bytes == rank * 2
        && w_forget.row_bytes == rank * 2
        && cur.dtype() == DType::F32
        && msg.dtype() == DType::F32
        && mid.dtype() == DType::F32
        && out.dtype() == DType::F32
        && cur.binding().1.is_multiple_of(4)
        && msg.binding().1.is_multiple_of(4)
        && mid.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
}

/// Fused prefill loop controller gain+forget BF16 GEMM + tanh blend on 8x8x8
/// BF16 cooperative matrices (`inkling2_ctrl_blend_prefill_bf16_m8`), skipping
/// both `[rows, h]` F32 intermediates (`ctrl_gain`, `ctrl_forget`).
/// `out` may alias `cur` (in-place update).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn ctrl_blend_prefill_bf16_m8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cur: &Tensor,
    msg: &Tensor,
    mid: &Tensor,
    w_gain: &QWeight,
    w_forget: &QWeight,
    out: &Tensor,
    rows: usize,
    h: usize,
    rank: usize,
) -> Result<()> {
    ensure!(
        ctrl_blend_prefill_bf16_m8_supported(
            ctx, w_gain, w_forget, cur, msg, mid, out, rows, h, rank
        ),
        "ctrl_blend_prefill_bf16_m8 unsupported shape/device"
    );
    let need_rh = rows
        .checked_mul(h)
        .ok_or_else(|| anyhow::anyhow!("ctrl_blend_prefill_bf16_m8 rows*h overflow"))?;
    let need_rr = rows.checked_mul(rank).ok_or_else(|| {
        anyhow::anyhow!("ctrl_blend_prefill_bf16_m8 rows*rank overflow")
    })?;
    let need_w = h.checked_mul(w_gain.row_bytes).ok_or_else(|| {
        anyhow::anyhow!("ctrl_blend_prefill_bf16_m8 weight bytes overflow")
    })?;
    ensure!(cur.numel() >= need_rh && msg.numel() >= need_rh && out.numel() >= need_rh);
    ensure!(mid.numel() >= need_rr);
    ensure!(w_gain.t.byte_len() >= need_w && w_forget.t.byte_len() >= need_w);
    ensure!(
        u32::try_from(rows).is_ok()
            && u32::try_from(h).is_ok()
            && u32::try_from(rank).is_ok()
            && u32::try_from(w_gain.row_bytes).is_ok(),
        "ctrl_blend_prefill_bf16_m8 dimensions exceed u32"
    );
    crate::kernels::ensure_disjoint(out, mid, "ctrl_blend_prefill_bf16_m8 mid")?;
    crate::kernels::ensure_disjoint(
        out,
        &w_gain.t,
        "ctrl_blend_prefill_bf16_m8 w_gain",
    )?;
    crate::kernels::ensure_disjoint(
        out,
        &w_forget.t,
        "ctrl_blend_prefill_bf16_m8 w_forget",
    )?;
    let p =
        ctx.pipeline("inkling2_ctrl_blend_prefill_bf16_m8", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            cur.binding(),
            msg.binding(),
            mid.binding(),
            w_gain.t.binding(),
            w_forget.t.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(rows),
            &u32_bytes(h),
            &u32_bytes(rank),
            &u32_bytes(w_gain.row_bytes),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(64), rows.div_ceil(32), 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Causal short convolution with residual, optional dynamic per-head taps,
/// and in-place history update (`[channels, n_conv - 1]`).
#[allow(clippy::too_many_arguments)]
pub fn short_conv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    weight: &Tensor,
    dyn_w: Option<&Tensor>,
    history: &Tensor,
    y: &Tensor,
    rows: usize,
    channels: usize,
    n_conv: usize,
    n_heads: usize,
) -> Result<()> {
    short_conv_traced(
        ctx, pass, x, weight, dyn_w, history, y, None, rows, channels, n_conv, n_heads,
    )
}

/// [`short_conv`] with optional per-row post-update history trace (`[rows, channels, n_conv - 1]`)
/// and optional fused residual add (`y += residual`).
#[allow(clippy::too_many_arguments)]
pub fn short_conv_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    weight: &Tensor,
    dyn_w: Option<&Tensor>,
    history: &Tensor,
    y: &Tensor,
    trace: Option<&Tensor>,
    residual: Option<&Tensor>,
    rows: usize,
    channels: usize,
    n_conv: usize,
    n_heads: usize,
) -> Result<()> {
    ensure!((2..=8).contains(&n_conv), "short_conv n_conv={n_conv}");
    let name = if n_conv == 4 && dyn_w.is_none() {
        "inkling2_sconv_4"
    } else {
        "inkling2_sconv"
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x.binding(),
            weight.binding(),
            dyn_w.unwrap_or(x).binding(),
            history.binding(),
            y.binding(),
            trace.unwrap_or(history).binding(),
            residual.unwrap_or(x).binding(),
        ],
        &[
            &u32_bytes(rows),
            &u32_bytes(channels),
            &u32_bytes(n_conv),
            &u32_bytes(if dyn_w.is_some() { n_heads } else { 0 }),
            &u32_bytes(usize::from(trace.is_some())),
            &u32_bytes(usize::from(residual.is_some())),
        ],
        Grid::Threadgroups {
            groups: (channels.div_ceil(32), 1, 1),
            threadgroup: (32, 1, 1),
        },
    )
}

/// [`short_conv`] with optional per-row post-update history trace.
#[allow(clippy::too_many_arguments)]
pub fn short_conv_traced(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    weight: &Tensor,
    dyn_w: Option<&Tensor>,
    history: &Tensor,
    y: &Tensor,
    trace: Option<&Tensor>,
    rows: usize,
    channels: usize,
    n_conv: usize,
    n_heads: usize,
) -> Result<()> {
    short_conv_fused(
        ctx, pass, x, weight, dyn_w, history, y, trace, None, rows, channels, n_conv,
        n_heads,
    )
}

/// Whether [`wo_sconv4_bf16`] can run for this attention output projection and
/// post-attention static short convolution (`rows in 1..=8`, `n_conv == 4`,
/// BF16 weights with `K % 8 == 0`, F32 activations/outputs/history).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn wo_sconv4_bf16_supported(
    w: &QWeight,
    x: &Tensor,
    conv_w: &Tensor,
    history: &Tensor,
    y: &Tensor,
    trace: Option<&Tensor>,
    residual: Option<&Tensor>,
    rows: usize,
    channels: usize,
    n_conv: usize,
) -> bool {
    (1..=8).contains(&rows)
        && n_conv == 4
        && channels > 0
        && w.ty == GgmlType::Bf16
        && w.rows == channels
        && w.cols > 0
        && w.cols.is_multiple_of(8)
        && w.row_bytes >= w.cols * 2
        && w.row_bytes.is_multiple_of(4)
        && w.t.binding().1.is_multiple_of(4)
        && x.dtype() == DType::F32
        && x.binding().1.is_multiple_of(4)
        && conv_w.dtype() == DType::F32
        && conv_w.binding().1.is_multiple_of(4)
        && history.dtype() == DType::F32
        && y.dtype() == DType::F32
        && trace.is_none_or(|t| t.dtype() == DType::F32)
        && residual.is_none_or(|r| r.dtype() == DType::F32)
        && u32::try_from(channels).is_ok()
        && u32::try_from(w.cols).is_ok()
        && u32::try_from(w.row_bytes).is_ok()
}

/// Fused attention output BF16 GEMV + static post-attention `short_conv_4`
/// (+ optional residual add + optional history trace) for `rows in 1..=8`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn wo_sconv4_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    conv_w: &Tensor,
    history: &Tensor,
    y: &Tensor,
    trace: Option<&Tensor>,
    residual: Option<&Tensor>,
    rows: usize,
    channels: usize,
) -> Result<()> {
    wo_sconv4_bf16_rows(
        ctx,
        pass,
        x,
        w,
        conv_w,
        &[history],
        y,
        trace,
        residual,
        rows,
        channels,
    )
}

/// A single history advances over consecutive tokens. With one history per
/// row only the projection is shared, and each history advances exactly once.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wo_sconv4_bf16_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    conv_w: &Tensor,
    histories: &[&Tensor],
    y: &Tensor,
    trace: Option<&Tensor>,
    residual: Option<&Tensor>,
    rows: usize,
    channels: usize,
) -> Result<()> {
    let sessions = histories.len() > 1;
    ensure!(
        histories.len() == 1
            || (sessions && histories.len() == rows && rows <= 4 && trace.is_none()),
        "wo_sconv4_bf16 invalid history count or trace"
    );
    let history = histories[0];
    ensure!(
        wo_sconv4_bf16_supported(
            w, x, conv_w, history, y, trace, residual, rows, channels, 4
        ),
        "wo_sconv4_bf16 unsupported shape/dtype"
    );
    let need_x = rows
        .checked_mul(w.cols)
        .ok_or_else(|| anyhow::anyhow!("wo_sconv4_bf16 rows*K overflow"))?;
    let need_y = rows
        .checked_mul(channels)
        .ok_or_else(|| anyhow::anyhow!("wo_sconv4_bf16 rows*H overflow"))?;
    let need_w = channels
        .checked_mul(w.row_bytes)
        .ok_or_else(|| anyhow::anyhow!("wo_sconv4_bf16 weight bytes overflow"))?;
    let need_cw = channels
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("wo_sconv4_bf16 conv_w overflow"))?;
    let need_hist = channels
        .checked_mul(3)
        .ok_or_else(|| anyhow::anyhow!("wo_sconv4_bf16 history overflow"))?;
    ensure!(x.numel() >= need_x, "wo_sconv4_bf16 x too small");
    ensure!(w.t.byte_len() >= need_w, "wo_sconv4_bf16 w too small");
    ensure!(conv_w.numel() >= need_cw, "wo_sconv4_bf16 conv_w too small");
    for (i, hist) in histories.iter().enumerate() {
        ensure!(
            hist.dtype() == DType::F32 && hist.numel() >= need_hist,
            "wo_sconv4_bf16 invalid history"
        );
        for other in &histories[..i] {
            crate::kernels::ensure_disjoint(hist, other, "wo_sconv4_bf16 histories")?;
        }
    }
    ensure!(y.numel() >= need_y, "wo_sconv4_bf16 y too small");
    if let Some(t) = trace {
        let need_tr = (2 + rows)
            .checked_mul(channels)
            .ok_or_else(|| anyhow::anyhow!("wo_sconv4_bf16 trace overflow"))?;
        ensure!(t.numel() >= need_tr, "wo_sconv4_bf16 trace too small");
    }
    if let Some(r) = residual {
        ensure!(r.numel() >= need_y, "wo_sconv4_bf16 residual too small");
    }
    // Enforce disjointness between writable outputs and `readonly` inputs (`x`, `w`, `conv_w`).
    for out in std::iter::once(y).chain(histories.iter().copied()).chain(trace) {
        crate::kernels::ensure_disjoint(out, x, "wo_sconv4_bf16 output/x")?;
        crate::kernels::ensure_disjoint(out, &w.t, "wo_sconv4_bf16 output/w")?;
        crate::kernels::ensure_disjoint(out, conv_w, "wo_sconv4_bf16 output/conv_w")?;
    }
    const NAMES: [&str; 8] = [
        "inkling2_wo_sconv4_bf16_m1",
        "inkling2_wo_sconv4_bf16_m2",
        "inkling2_wo_sconv4_bf16_m3",
        "inkling2_wo_sconv4_bf16_m4",
        "inkling2_wo_sconv4_bf16_m5",
        "inkling2_wo_sconv4_bf16_m6",
        "inkling2_wo_sconv4_bf16_m7",
        "inkling2_wo_sconv4_bf16_m8",
    ];
    let name = match histories.len() {
        2 => "inkling2_wo_sconv4_bf16_sessions_m2",
        3 => "inkling2_wo_sconv4_bf16_sessions_m3",
        4 => "inkling2_wo_sconv4_bf16_sessions_m4",
        _ => NAMES[rows - 1],
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let mut bindings = [
        x.binding(),
        w.t.binding(),
        conv_w.binding(),
        history.binding(),
        y.binding(),
        trace.unwrap_or(history).binding(),
        residual.unwrap_or(y).binding(),
        history.binding(),
        history.binding(),
        history.binding(),
    ];
    for (dst, hist) in bindings[7..].iter_mut().zip(&histories[1..]) {
        *dst = hist.binding();
    }
    pass.dispatch_at(
        &p,
        &bindings[..6 + histories.len()],
        &[
            &u32_bytes(channels),
            &u32_bytes(w.cols),
            &u32_bytes(w.row_bytes),
            &u32_bytes(usize::from(trace.is_some())),
            &u32_bytes(usize::from(residual.is_some())),
        ],
        Grid::Threadgroups {
            groups: (channels.div_ceil(16), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Store f32 K and V (`[rows, kv_width]`) into f16 KV cache.
#[allow(clippy::too_many_arguments)]
pub fn kv_store(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k_in: &Tensor,
    v_in: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rows: usize,
    kv_width: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
) -> Result<()> {
    ensure_f16_kv("inkling2_kv_store", k_cache, v_cache)?;
    let p = ctx.pipeline("inkling2_kv_store", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[k_in.binding(), v_in.binding(), k_cache.binding(), v_cache.binding()],
        &[
            &u32_bytes(kv_width),
            &u32_bytes(pos0),
            &u32_bytes(slots),
            &u32_bytes(usize::from(is_swa)),
        ],
        Grid::Threadgroups {
            groups: (kv_width.div_ceil(256), rows, 1),
            threadgroup: (256, 1, 1),
        },
    )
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

/// Fused K/V short_conv + L2 clip(K) / RMSNorm(V) + f16 KV cache store
/// (eliminates 4 dispatches + 2 barriers + k_conv/v_conv traffic per layer).
#[allow(clippy::too_many_arguments)]
pub fn kv_prep(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k_raw: &Tensor,
    v_raw: &Tensor,
    k_conv_w: &Tensor,
    v_conv_w: &Tensor,
    k_dyn: Option<&Tensor>,
    v_dyn: Option<&Tensor>,
    k_hist: &Tensor,
    v_hist: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    k_trace: Option<&Tensor>,
    v_trace: Option<&Tensor>,
    rows: usize,
    n_head_kv: usize,
    n_conv: usize,
    is_swa: bool,
    pos0: usize,
    slots: usize,
    qk_clip: f32,
    rms_eps: f32,
) -> Result<()> {
    kv_prep_dyn(
        ctx,
        pass,
        k_raw,
        v_raw,
        k_conv_w,
        v_conv_w,
        k_dyn,
        v_dyn,
        k_hist,
        v_hist,
        k_cache,
        v_cache,
        k_trace,
        v_trace,
        rows,
        n_head_kv,
        n_conv,
        is_swa,
        Param::U32(pos0 as u32),
        slots,
        qk_clip,
        rms_eps,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn kv_prep_dyn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k_raw: &Tensor,
    v_raw: &Tensor,
    k_conv_w: &Tensor,
    v_conv_w: &Tensor,
    k_dyn: Option<&Tensor>,
    v_dyn: Option<&Tensor>,
    k_hist: &Tensor,
    v_hist: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    k_trace: Option<&Tensor>,
    v_trace: Option<&Tensor>,
    rows: usize,
    n_head_kv: usize,
    n_conv: usize,
    is_swa: bool,
    pos0: Param<'_>,
    slots: usize,
    qk_clip: f32,
    rms_eps: f32,
) -> Result<()> {
    let q8 = kv_cache_format(k_cache, v_cache, n_head_kv)? == KvFormat::Q8;
    let name = if n_conv == 4 { "inkling2_kv_prep_4" } else { "inkling2_kv_prep" };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let has_trace = k_trace.is_some() && v_trace.is_some();
    pass.dispatch_with(
        &p,
        &[
            k_raw.binding(),
            v_raw.binding(),
            k_conv_w.binding(),
            v_conv_w.binding(),
            k_dyn.unwrap_or(k_raw).binding(),
            v_dyn.unwrap_or(v_raw).binding(),
            k_hist.binding(),
            v_hist.binding(),
            k_cache.binding(),
            v_cache.binding(),
            k_trace.unwrap_or(k_hist).binding(),
            v_trace.unwrap_or(v_hist).binding(),
        ],
        &[
            Param::U32(rows as u32),
            Param::U32(n_head_kv as u32),
            Param::U32(n_conv as u32),
            Param::U32(u32::from(is_swa)),
            pos0,
            Param::U32(slots as u32),
            Param::F32(qk_clip),
            Param::F32(rms_eps),
            Param::U32(u32::from(has_trace)),
            Param::U32(u32::from(q8)),
        ],
        Grid::Threadgroups { groups: (n_head_kv, 2, 1), threadgroup: (32, 1, 1) },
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

/// `out[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    up: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_silu_mul", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[gate.binding(), up.binding(), out.binding()],
        &[&u32_bytes(n)],
        Grid::Threadgroups {
            groups: (n.div_ceil(256), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// DSpark Markov GRU update: updates `rnn_state` in place and writes `latent`.
pub fn dspark_gru(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    joint_out: &Tensor,
    bias: &Tensor,
    rnn_state: &Tensor,
    latent: &Tensor,
    rank: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_dspark_gru", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[joint_out.binding(), bias.binding(), rnn_state.binding(), latent.binding()],
        &[&u32_bytes(rank)],
        Grid::Threadgroups {
            groups: (rank.div_ceil(256), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// DSpark GPU feature fusion + RMSNorm from `cap[n_targets, cap_stride, H]`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_fuse_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cap: &Tensor,
    weights: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    rows: usize,
    h: usize,
    cap_stride: usize,
    n_targets: usize,
    eps: f32,
    row_off: usize,
) -> Result<()> {
    dspark_fuse_norm_dyn(
        ctx,
        pass,
        cap,
        weights,
        norm_w,
        out,
        rows,
        h,
        cap_stride,
        n_targets,
        eps,
        Param::U32(row_off as u32),
    )
}

/// [`dspark_fuse_norm`] with a host or GPU-resident `row_off` parameter.
#[allow(clippy::too_many_arguments)]
pub fn dspark_fuse_norm_dyn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cap: &Tensor,
    weights: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    rows: usize,
    h: usize,
    cap_stride: usize,
    n_targets: usize,
    eps: f32,
    row_off: Param<'_>,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_dspark_fuse_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[cap.binding(), weights.binding(), norm_w.binding(), out.binding()],
        &[
            Param::U32(h as u32),
            Param::U32(cap_stride as u32),
            Param::U32(n_targets as u32),
            Param::F32(eps),
            row_off,
        ],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// DSpark per-head RMSNorm + Neox RoPE (in-place F32, or F16 store into `k_ctx`/`v_ctx`).
#[allow(clippy::too_many_arguments)]
pub fn dspark_qk_rope(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    norm_w: &Tensor,
    v_in: Option<&Tensor>,
    k_ctx: Option<&Tensor>,
    v_ctx: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    hd: usize,
    pos0: usize,
    eps: f32,
    rope_theta: f32,
) -> Result<()> {
    dspark_qk_rope_dyn(
        ctx,
        pass,
        x,
        norm_w,
        v_in,
        k_ctx,
        v_ctx,
        rows,
        n_head,
        hd,
        Param::U32(pos0 as u32),
        Param::U32(rows as u32),
        eps,
        rope_theta,
    )
}

/// [`dspark_qk_rope`] with host or GPU-resident `pos0` and `max_rows`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_qk_rope_dyn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    norm_w: &Tensor,
    v_in: Option<&Tensor>,
    k_ctx: Option<&Tensor>,
    v_ctx: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    hd: usize,
    pos0: Param<'_>,
    max_rows: Param<'_>,
    eps: f32,
    rope_theta: f32,
) -> Result<()> {
    let store_ctx = v_in.is_some() && k_ctx.is_some() && v_ctx.is_some();
    let p = ctx.pipeline("inkling2_dspark_qk_rope", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[
            x.binding(),
            norm_w.binding(),
            v_in.unwrap_or(x).binding(),
            k_ctx.unwrap_or(x).binding(),
            v_ctx.unwrap_or(x).binding(),
        ],
        &[
            Param::U32(n_head as u32),
            Param::U32(hd as u32),
            pos0,
            Param::F32(eps),
            Param::F32(rope_theta),
            Param::U32(u32::from(store_ctx)),
            max_rows,
        ],
        Grid::Threadgroups { groups: (n_head, rows, 1), threadgroup: (128, 1, 1) },
    )
}

/// DSpark non-causal GQA over `[ctx_kv(F16) ; block_kv(F32)]`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_attn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_ctx: &Tensor,
    v_ctx: &Tensor,
    k_blk: &Tensor,
    v_blk: &Tensor,
    out: &Tensor,
    n_head: usize,
    n_head_kv: usize,
    hd: usize,
    ctx_start: usize,
    ctx_pos: usize,
    block: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_dspark_attn", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            q.binding(),
            k_ctx.binding(),
            v_ctx.binding(),
            k_blk.binding(),
            v_blk.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(n_head),
            &u32_bytes(n_head_kv),
            &u32_bytes(hd),
            &u32_bytes(ctx_start),
            &u32_bytes(ctx_pos),
            &u32_bytes(block),
        ],
        Grid::Threadgroups { groups: (n_head, block, 1), threadgroup: (32, 1, 1) },
    )
}

/// Stages `[anchor_embd ; mask_embd ; ...]` into `cur[block, H]`.
pub fn dspark_init_cur(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    anchor_embd: &Tensor,
    mask_embd: &Tensor,
    cur: &Tensor,
    block: usize,
    h: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_dspark_init_cur", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[anchor_embd.binding(), mask_embd.binding(), cur.binding()],
        &[&u32_bytes(h)],
        Grid::Threadgroups {
            groups: (h.div_ceil(256), block, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// `out[i] = a[i] + b[i] + c[i]`.
pub fn add3(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_add3", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[a.binding(), b.binding(), c.binding(), out.binding()],
        &[&u32_bytes(n)],
        Grid::Threadgroups {
            groups: (n.div_ceil(256), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// `out[i] = a[i] * sigmoid(g[i])`.
pub fn gate_mul(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    g: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_gate_mul", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[a.binding(), g.binding(), out.binding()],
        &[&u32_bytes(n)],
        Grid::Threadgroups {
            groups: (n.div_ceil(256), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Fused residual add + RMSNorm: `sum_out = a + b`, `norm_out = rms_norm(sum_out, w)`.
#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    w: &Tensor,
    sum_out: &Tensor,
    norm_out: &Tensor,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_add_rms_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[a.binding(), b.binding(), w.binding(), sum_out.binding(), norm_out.binding()],
        &[&u32_bytes(dim), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// `out[i] = a[i] + b[i]`.
pub fn add(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_add", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[a.binding(), b.binding(), out.binding()],
        &[&u32_bytes(n)],
        Grid::Threadgroups {
            groups: (n.div_ceil(256), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Final logit softcap + unpad (`[rows, cols_in]` -> `[rows, cols_out]`).
#[allow(clippy::too_many_arguments)]
pub fn softcap(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    out: &Tensor,
    rows: usize,
    cols_in: usize,
    cols_out: usize,
    cap: f32,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_softcap", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x.binding(), out.binding()],
        &[&u32_bytes(cols_out), &u32_bytes(cols_in), &f32_bytes(cap)],
        Grid::Threadgroups {
            groups: (cols_out.div_ceil(256), rows, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Maximum split-K chunks for decode/verify attention (`inkling2_attn_split`).
pub const ATTN_SPLIT_MAX_CHUNKS: usize = 128;

/// Maximum split-K context chunks for DSpark attention (`inkling2_dspark_attn_split`).
pub const DSPARK_SPLIT_MAX_CHUNKS: usize = 64;

/// Maximum rows an expert's single tile computes via the register dot path in [`moe_grouped_mu`].
pub const MOE_MU_DOT_ROWS: usize = 4;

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

fn moe_gemm_gu_name(ty: GgmlType, r128: bool) -> Result<&'static str> {
    Ok(match (ty, r128) {
        (GgmlType::Q8_0, false) => "inkling2_gemm_moe_gu_situ_q8_0",
        (GgmlType::Q8_0, true) => "inkling2_gemm_moe_gu_situ_q8_0_r128",
        (GgmlType::Q4K, false) => "inkling2_gemm_moe_gu_situ_q4_k",
        (GgmlType::Q4K, true) => "inkling2_gemm_moe_gu_situ_q4_k_r128",
        (GgmlType::Q2K, false) => "inkling2_gemm_moe_gu_situ_q2_k",
        (GgmlType::Q2K, true) => "inkling2_gemm_moe_gu_situ_q2_k_r128",
        (GgmlType::Iq2Xxs, false) => "inkling2_gemm_moe_gu_situ_iq2_xxs",
        (GgmlType::Iq2Xxs, true) => "inkling2_gemm_moe_gu_situ_iq2_xxs_r128",
        (GgmlType::Bf16, false) => "inkling2_gemm_moe_gu_situ_bf16",
        (GgmlType::Bf16, true) => "inkling2_gemm_moe_gu_situ_bf16_r128",
        (GgmlType::F32, false) => "inkling2_gemm_moe_gu_situ_f32",
        (GgmlType::F32, true) => "inkling2_gemm_moe_gu_situ_f32_r128",
        (GgmlType::F16, false) => "inkling2_gemm_moe_gu_situ_f16",
        (GgmlType::F16, true) => "inkling2_gemm_moe_gu_situ_f16_r128",
        (GgmlType::Q4_0, false) => "inkling2_gemm_moe_gu_situ_q4_0",
        (GgmlType::Q4_0, true) => "inkling2_gemm_moe_gu_situ_q4_0_r128",
        (GgmlType::Q5K, false) => "inkling2_gemm_moe_gu_situ_q5_k",
        (GgmlType::Q5K, true) => "inkling2_gemm_moe_gu_situ_q5_k_r128",
        (GgmlType::Q6K, false) => "inkling2_gemm_moe_gu_situ_q6_k",
        (GgmlType::Q6K, true) => "inkling2_gemm_moe_gu_situ_q6_k_r128",
        (GgmlType::Iq4Nl, false) => "inkling2_gemm_moe_gu_situ_iq4_nl",
        (GgmlType::Iq4Nl, true) => "inkling2_gemm_moe_gu_situ_iq4_nl_r128",
        (GgmlType::Iq2S, false) => "inkling2_gemm_moe_gu_situ_iq2_s",
        (GgmlType::Iq2S, true) => "inkling2_gemm_moe_gu_situ_iq2_s_r128",
        (GgmlType::Mxfp4, false) => "inkling2_gemm_moe_gu_situ_mxfp4",
        (GgmlType::Mxfp4, true) => "inkling2_gemm_moe_gu_situ_mxfp4_r128",
        (GgmlType::Nvfp4, false) => "inkling2_gemm_moe_gu_situ_nvfp4",
        (GgmlType::Nvfp4, true) => "inkling2_gemm_moe_gu_situ_nvfp4_r128",
        (GgmlType::Q2_0, false) => "inkling2_gemm_moe_gu_situ_q2_0",
        (GgmlType::Q2_0, true) => "inkling2_gemm_moe_gu_situ_q2_0_r128",
        (GgmlType::Iq2Xs, false) => "inkling2_gemm_moe_gu_situ_iq2_xs",
        (GgmlType::Iq2Xs, true) => "inkling2_gemm_moe_gu_situ_iq2_xs_r128",
        (GgmlType::Iq3Xxs, false) => "inkling2_gemm_moe_gu_situ_iq3_xxs",
        (GgmlType::Iq3Xxs, true) => "inkling2_gemm_moe_gu_situ_iq3_xxs_r128",
        (GgmlType::Iq1S, false) => "inkling2_gemm_moe_gu_situ_iq1_s",
        (GgmlType::Iq1S, true) => "inkling2_gemm_moe_gu_situ_iq1_s_r128",
        (GgmlType::Iq1M, false) => "inkling2_gemm_moe_gu_situ_iq1_m",
        (GgmlType::Iq1M, true) => "inkling2_gemm_moe_gu_situ_iq1_m_r128",
        (GgmlType::Iq4Xs, false) => "inkling2_gemm_moe_gu_situ_iq4_xs",
        (GgmlType::Iq4Xs, true) => "inkling2_gemm_moe_gu_situ_iq4_xs_r128",
        (GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1, _) => {
            anyhow::bail!("unsupported GGML type {ty:?}")
        }
    })
}

fn moe_gemm_down_name(ty: GgmlType, r128: bool) -> Result<&'static str> {
    Ok(match (ty, r128) {
        (GgmlType::Q8_0, false) => "inkling2_gemm_moe_down_q8_0",
        (GgmlType::Q8_0, true) => "inkling2_gemm_moe_down_q8_0_r128",
        (GgmlType::Q4K, false) => "inkling2_gemm_moe_down_q4_k",
        (GgmlType::Q4K, true) => "inkling2_gemm_moe_down_q4_k_r128",
        (GgmlType::Q2K, false) => "inkling2_gemm_moe_down_q2_k",
        (GgmlType::Q2K, true) => "inkling2_gemm_moe_down_q2_k_r128",
        (GgmlType::Iq2Xxs, false) => "inkling2_gemm_moe_down_iq2_xxs",
        (GgmlType::Iq2Xxs, true) => "inkling2_gemm_moe_down_iq2_xxs_r128",
        (GgmlType::Bf16, false) => "inkling2_gemm_moe_down_bf16",
        (GgmlType::Bf16, true) => "inkling2_gemm_moe_down_bf16_r128",
        (GgmlType::F32, false) => "inkling2_gemm_moe_down_f32",
        (GgmlType::F32, true) => "inkling2_gemm_moe_down_f32_r128",
        (GgmlType::F16, false) => "inkling2_gemm_moe_down_f16",
        (GgmlType::F16, true) => "inkling2_gemm_moe_down_f16_r128",
        (GgmlType::Q4_0, false) => "inkling2_gemm_moe_down_q4_0",
        (GgmlType::Q4_0, true) => "inkling2_gemm_moe_down_q4_0_r128",
        (GgmlType::Q5K, false) => "inkling2_gemm_moe_down_q5_k",
        (GgmlType::Q5K, true) => "inkling2_gemm_moe_down_q5_k_r128",
        (GgmlType::Q6K, false) => "inkling2_gemm_moe_down_q6_k",
        (GgmlType::Q6K, true) => "inkling2_gemm_moe_down_q6_k_r128",
        (GgmlType::Iq4Nl, false) => "inkling2_gemm_moe_down_iq4_nl",
        (GgmlType::Iq4Nl, true) => "inkling2_gemm_moe_down_iq4_nl_r128",
        (GgmlType::Iq2S, false) => "inkling2_gemm_moe_down_iq2_s",
        (GgmlType::Iq2S, true) => "inkling2_gemm_moe_down_iq2_s_r128",
        (GgmlType::Mxfp4, false) => "inkling2_gemm_moe_down_mxfp4",
        (GgmlType::Mxfp4, true) => "inkling2_gemm_moe_down_mxfp4_r128",
        (GgmlType::Nvfp4, false) => "inkling2_gemm_moe_down_nvfp4",
        (GgmlType::Nvfp4, true) => "inkling2_gemm_moe_down_nvfp4_r128",
        (GgmlType::Q2_0, false) => "inkling2_gemm_moe_down_q2_0",
        (GgmlType::Q2_0, true) => "inkling2_gemm_moe_down_q2_0_r128",
        (GgmlType::Iq2Xs, false) => "inkling2_gemm_moe_down_iq2_xs",
        (GgmlType::Iq2Xs, true) => "inkling2_gemm_moe_down_iq2_xs_r128",
        (GgmlType::Iq3Xxs, false) => "inkling2_gemm_moe_down_iq3_xxs",
        (GgmlType::Iq3Xxs, true) => "inkling2_gemm_moe_down_iq3_xxs_r128",
        (GgmlType::Iq1S, false) => "inkling2_gemm_moe_down_iq1_s",
        (GgmlType::Iq1S, true) => "inkling2_gemm_moe_down_iq1_s_r128",
        (GgmlType::Iq1M, false) => "inkling2_gemm_moe_down_iq1_m",
        (GgmlType::Iq1M, true) => "inkling2_gemm_moe_down_iq1_m_r128",
        (GgmlType::Iq4Xs, false) => "inkling2_gemm_moe_down_iq4_xs",
        (GgmlType::Iq4Xs, true) => "inkling2_gemm_moe_down_iq4_xs_r128",
        (GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1, _) => {
            anyhow::bail!("unsupported GGML type {ty:?}")
        }
    })
}

/// Matrix-unit grouped MoE for prompt prefill (`inkling2_gemm.comp`):
/// `glm53_moe_group` + `glm53_to_bf16` + fused gate/up+SITU GEMM (BF16 `mid`)
/// + down GEMM (F32 `down_out`) + `inkling2_moe_sum`.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_mu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    xb: &Tensor,
    gate_up: &QWeight,
    gate_up_scale: Option<&Tensor>,
    down: &QWeight,
    down_scale: Option<&Tensor>,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    mid_bf16: &Tensor,
    down_out: &Tensor,
    moe_out: &Tensor,
    rows: usize,
    h: usize,
    ff: usize,
    n_expert: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
    force_r128: Option<bool>,
) -> Result<()> {
    moe_grouped_mu_slotted(
        ctx,
        pass,
        x,
        xb,
        gate_up,
        gate_up_scale,
        down,
        down_scale,
        exp_ids,
        exp_w,
        pairs,
        tiles,
        tile_count,
        mid_bf16,
        down_out,
        moe_out,
        None,
        rows,
        h,
        ff,
        n_expert,
        k_exp,
        beta,
        linear_beta,
        force_r128,
    )
}

/// Same as [`moe_grouped_mu`], with optional `(slot_of, n_slots)` remapping
/// for SSD-streamed expert slabs (`ExpertCache`).
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_mu_slotted(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    xb: &Tensor,
    gate_up: &QWeight,
    gate_up_scale: Option<&Tensor>,
    down: &QWeight,
    down_scale: Option<&Tensor>,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    mid_bf16: &Tensor,
    down_out: &Tensor,
    moe_out: &Tensor,
    slot_of: Option<(&Tensor, usize)>,
    rows: usize,
    h: usize,
    ff: usize,
    n_expert: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
    force_r128: Option<bool>,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "moe_grouped_mu requires matrix units");
    ensure!(
        h.is_multiple_of(64) && ff.is_multiple_of(64),
        "moe_grouped_mu requires H={h} and ff={ff} multiples of 64"
    );
    if slot_of.is_some() {
        ensure!(
            gate_up_scale.is_none() && down_scale.is_none(),
            "moe_grouped_mu_slotted does not support per-expert scale tensors"
        );
    }
    let total_pairs = rows * k_exp;
    let r128 = crate::kernels::moe_dispatch::select_r128_tile(
        total_pairs,
        n_expert,
        force_r128,
    );
    let tile_rows = if r128 { 128 } else { 64 };
    let max_tiles = GroupTiles { pairs, tiles, tile_count }.dispatch(
        ctx,
        pass,
        exp_ids,
        slot_of,
        total_pairs,
        n_expert,
        tile_rows,
        Grouping::Fixed,
    )?;
    crate::kernels::glm53::to_bf16(ctx, pass, x, xb, rows * h)?;
    pass.memory_barrier()?;

    let x_shift = crate::kernels::moe_dispatch::pair_row_shift(k_exp)?;
    let p_gu =
        ctx.pipeline(moe_gemm_gu_name(gate_up.ty, r128)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p_gu,
        &[
            xb.binding(),
            gate_up.t.binding(),
            mid_bf16.binding(),
            pairs.binding(),
            tiles.binding(),
            tile_count.binding(),
            gate_up_scale.unwrap_or(x).binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(h),
            &u32_bytes(gate_up.row_bytes),
            &u32_bytes(x_shift),
            &u32_bytes(usize::from(gate_up_scale.is_some())),
            &f32_bytes(beta),
            &f32_bytes(linear_beta),
            &u32_bytes(MOE_MU_DOT_ROWS),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(32), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    let p_dn =
        ctx.pipeline(moe_gemm_down_name(down.ty, r128)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p_dn,
        &[
            mid_bf16.binding(),
            down.t.binding(),
            down_out.binding(),
            pairs.binding(),
            tiles.binding(),
            tile_count.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(ff),
            &u32_bytes(down.row_bytes),
            &u32_bytes(0),
            &u32_bytes(MOE_MU_DOT_ROWS),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(64), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    moe_sum(ctx, pass, down_out, exp_ids, exp_w, down_scale, moe_out, rows, k_exp, h)
}

/// Minimum byte size of a `MAT_I8_G32` activation buffer holding `[rows, k]`
/// (`rows * k` int8 codes + `rows * (k / 32) * 8` bytes of `vec2(sx, qsum)`
/// metadata).
pub fn moe_i8_act_bytes(rows: usize, k: usize) -> Option<usize> {
    if !k.is_multiple_of(32) {
        return None;
    }
    let aq = rows.checked_mul(k)?;
    let meta = rows.checked_mul(k / 32)?.checked_mul(8)?;
    aq.checked_add(meta)
}

/// Whether [`moe_grouped_mu_i8_slotted`] can run this Inkling 2 MoE call on
/// M5-family 16x16x16 `SINT8 x SINT8 -> SINT32` cooperative matrices
/// (`inkling2_gemm_i8.comp`). Respects `LILY_INT8_MOE=0` and the PR #280
/// streamed-layer scale guard.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_mu_i8_supported(
    ctx: &MetalContext,
    gate_up: &QWeight,
    down: &QWeight,
    gate_up_scale: Option<&Tensor>,
    down_scale: Option<&Tensor>,
    slot_of: Option<(&Tensor, usize)>,
    rows: usize,
    h: usize,
    ff: usize,
    k_exp: usize,
) -> bool {
    ctx.matrix16_int8()
        && crate::kernels::qwen_gguf::i8_moe_enabled(ctx)
        && gate_up.ty == GgmlType::Q8_0
        && down.ty == GgmlType::Q8_0
        && gate_up.layout == crate::kernels::glm53::QWeightLayout::RowMajor
        && down.layout == crate::kernels::glm53::QWeightLayout::RowMajor
        && rows > 0
        && h > 0
        && ff > 0
        && k_exp > 0
        && h.is_multiple_of(64)
        && ff.is_multiple_of(64)
        && !(slot_of.is_some() && (gate_up_scale.is_some() || down_scale.is_some()))
}

/// M5-family 2x INT8 NAX grouped MoE for Inkling 2 Mini `Q8_0` prefill
/// (`inkling2_gemm_i8.comp`):
/// `GroupTiles` (64-row or 128-row tiles via `select_r128_tile`; disable r128
/// with `LILY_I2_MOE_I8_R128=0`) + `inkling2_quant_f32_to_i8_g32_moe` (direct
/// F32 -> `MAT_I8_G32` into `x_i8`, skipping the BF16 round-trip) +
/// `inkling2_gemm_moe_gu_situ_i8_q8_0[_r128]` (fused gate/up + optional
/// `gate_up_scale` + exact SITU + register-only `MAT_I8_G32` quant into
/// `mid_i8`) + `inkling2_gemm_moe_down_i8_q8_0[_r128]` (F32 `down_out`) +
/// `inkling2_moe_sum` (applies optional `down_scale`).
///
/// `x_i8` and `mid_i8` may alias the existing BF16 `xb` and `moe_mid_bf16`
/// scratch buffers (`MAT_I8_G32` is 1.25 bytes/elem vs BF16's 2.0 bytes/elem).
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_mu_i8_slotted(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    x_i8: &Tensor,
    gate_up: &QWeight,
    gate_up_scale: Option<&Tensor>,
    down: &QWeight,
    down_scale: Option<&Tensor>,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    mid_i8: &Tensor,
    down_out: &Tensor,
    moe_out: &Tensor,
    slot_of: Option<(&Tensor, usize)>,
    rows: usize,
    h: usize,
    ff: usize,
    n_expert: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    ensure!(ctx.matrix16_int8(), "moe_grouped_mu_i8 requires matrix16_int8");
    ensure!(
        crate::kernels::qwen_gguf::i8_moe_enabled(ctx),
        "moe_grouped_mu_i8 disabled by LILY_INT8_MOE"
    );
    ensure!(
        gate_up.ty == GgmlType::Q8_0 && down.ty == GgmlType::Q8_0,
        "moe_grouped_mu_i8 requires Q8_0 weights, got {:?}/{:?}",
        gate_up.ty,
        down.ty
    );
    ensure!(
        gate_up.layout == crate::kernels::glm53::QWeightLayout::RowMajor
            && down.layout == crate::kernels::glm53::QWeightLayout::RowMajor,
        "moe_grouped_mu_i8 requires RowMajor Q8_0 weights"
    );
    ensure!(
        h > 0 && ff > 0 && h.is_multiple_of(64) && ff.is_multiple_of(64),
        "moe_grouped_mu_i8 requires H={h} and ff={ff} positive multiples of 64"
    );
    ensure!(
        rows > 0 && k_exp > 0 && n_expert > 0,
        "moe_grouped_mu_i8 requires positive rows={rows}, k_exp={k_exp}, n_expert={n_expert}"
    );
    if slot_of.is_some() {
        ensure!(
            gate_up_scale.is_none() && down_scale.is_none(),
            "moe_grouped_mu_i8_slotted does not support per-expert scale tensors"
        );
    }
    let total_pairs = rows
        .checked_mul(k_exp)
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 pair count overflow"))?;
    let n_slots = slot_of.map_or(n_expert, |(_, s)| s);
    let gu_need_rows = n_slots
        .checked_mul(2)
        .and_then(|v| v.checked_mul(ff))
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 gate_up rows overflow"))?;
    let dn_need_rows = n_slots
        .checked_mul(h)
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 down rows overflow"))?;
    ensure!(
        gate_up.cols == h && gate_up.rows >= gu_need_rows,
        "moe_grouped_mu_i8 gate_up shape {}x{} < {gu_need_rows}x{h}",
        gate_up.rows,
        gate_up.cols
    );
    ensure!(
        down.cols == ff && down.rows >= dn_need_rows,
        "moe_grouped_mu_i8 down shape {}x{} < {dn_need_rows}x{ff}",
        down.rows,
        down.cols
    );
    let x_need = rows
        .checked_mul(h)
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 x numel overflow"))?;
    let dn_need = total_pairs
        .checked_mul(h)
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 down_out numel overflow"))?;
    let x_i8_need = moe_i8_act_bytes(rows, h)
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 x_i8 size overflow"))?;
    let mid_i8_need = moe_i8_act_bytes(total_pairs, ff)
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 mid_i8 size overflow"))?;
    ensure!(
        x.dtype() == DType::F32
            && x.numel() >= x_need
            && x.binding().1.is_multiple_of(4),
        "moe_grouped_mu_i8 requires 4-byte-aligned F32 x with >= {x_need} elems"
    );
    ensure!(
        x_i8.byte_len() >= x_i8_need && x_i8.binding().1.is_multiple_of(4),
        "moe_grouped_mu_i8 x_i8 bytes {} < {x_i8_need} or unaligned",
        x_i8.byte_len()
    );
    ensure!(
        mid_i8.byte_len() >= mid_i8_need && mid_i8.binding().1.is_multiple_of(4),
        "moe_grouped_mu_i8 mid_i8 bytes {} < {mid_i8_need} or unaligned",
        mid_i8.byte_len()
    );
    ensure!(
        down_out.dtype() == DType::F32
            && down_out.numel() >= dn_need
            && down_out.binding().1.is_multiple_of(4),
        "moe_grouped_mu_i8 requires 4-byte-aligned F32 down_out with >= {dn_need} elems"
    );
    if let Some(sc) = gate_up_scale {
        ensure!(
            sc.dtype() == DType::F32 && sc.numel() >= n_expert,
            "moe_grouped_mu_i8 gate_up_scale must be F32 with >= {n_expert} elems"
        );
    }
    if let Some(sc) = down_scale {
        ensure!(
            sc.dtype() == DType::F32 && sc.numel() >= n_expert,
            "moe_grouped_mu_i8 down_scale must be F32 with >= {n_expert} elems"
        );
    }
    ensure!(
        u32::try_from(rows).is_ok()
            && u32::try_from(h).is_ok()
            && u32::try_from(ff).is_ok()
            && u32::try_from(total_pairs).is_ok()
            && u32::try_from(gate_up.row_bytes).is_ok()
            && u32::try_from(down.row_bytes).is_ok()
            && u32::try_from(n_expert).is_ok()
            && u32::try_from(k_exp).is_ok(),
        "moe_grouped_mu_i8 dimensions exceed u32"
    );
    crate::kernels::ensure_disjoint(x, x_i8, "inkling2 moe_i8 x/x_i8")?;
    crate::kernels::ensure_disjoint(x_i8, mid_i8, "inkling2 moe_i8 x_i8/mid_i8")?;
    crate::kernels::ensure_disjoint(
        mid_i8,
        down_out,
        "inkling2 moe_i8 mid_i8/down_out",
    )?;
    crate::kernels::ensure_disjoint(
        down_out,
        moe_out,
        "inkling2 moe_i8 down_out/moe_out",
    )?;

    let r128 = crate::kernels::linear::env_flag_default_on("LILY_I2_MOE_I8_R128")
        && ctx.max_workgroup_invocations() >= 256
        && crate::kernels::moe_dispatch::select_r128_tile(total_pairs, n_expert, None);
    let tile_rows = if r128 { 128 } else { 64 };
    let max_tiles_need = total_pairs
        .div_ceil(tile_rows)
        .checked_add(n_expert)
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 max_tiles overflow"))?;
    let tiles_need = max_tiles_need
        .checked_mul(3)
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_mu_i8 tiles size overflow"))?;
    ensure!(
        tiles.dtype() == DType::U32 && tiles.numel() >= tiles_need,
        "moe_grouped_mu_i8 tiles len {} < {tiles_need}",
        tiles.numel()
    );
    let max_tiles = GroupTiles { pairs, tiles, tile_count }.dispatch(
        ctx,
        pass,
        exp_ids,
        slot_of,
        total_pairs,
        n_expert,
        tile_rows,
        Grouping::Fixed,
    )?;

    let p_q =
        ctx.pipeline("inkling2_quant_f32_to_i8_g32_moe", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p_q,
        &[x.binding(), x_i8.binding()],
        &[&u32_bytes(rows), &u32_bytes(h)],
        Grid::Threadgroups {
            groups: ((h / 32).div_ceil(16), rows.min(32768), rows.div_ceil(32768)),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    let x_shift = crate::kernels::moe_dispatch::pair_row_shift(k_exp)?;
    let (gu_name, dn_name, tg_x) = if r128 {
        (
            "inkling2_gemm_moe_gu_situ_i8_q8_0_r128",
            "inkling2_gemm_moe_down_i8_q8_0_r128",
            256,
        )
    } else {
        ("inkling2_gemm_moe_gu_situ_i8_q8_0", "inkling2_gemm_moe_down_i8_q8_0", 128)
    };
    let p_gu = ctx.pipeline(gu_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p_gu,
        &[
            x_i8.binding(),
            gate_up.t.binding(),
            mid_i8.binding(),
            pairs.binding(),
            tiles.binding(),
            tile_count.binding(),
            gate_up_scale.unwrap_or(x).binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(h),
            &u32_bytes(gate_up.row_bytes),
            &u32_bytes(x_shift),
            &u32_bytes(rows),
            &u32_bytes(total_pairs),
            &u32_bytes(usize::from(gate_up_scale.is_some())),
            &f32_bytes(beta),
            &f32_bytes(linear_beta),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(32), max_tiles, 1),
            threadgroup: (tg_x, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    let p_dn = ctx.pipeline(dn_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p_dn,
        &[
            mid_i8.binding(),
            down.t.binding(),
            down_out.binding(),
            pairs.binding(),
            tiles.binding(),
            tile_count.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(ff),
            &u32_bytes(down.row_bytes),
            &u32_bytes(total_pairs),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(64), max_tiles, 1),
            threadgroup: (tg_x, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    moe_sum(ctx, pass, down_out, exp_ids, exp_w, down_scale, moe_out, rows, k_exp, h)
}

/// Whether `sgemm.comp`'s grouped MoE kernel supports weights of `ty`.
pub fn sgemm_moe_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q8_0 => "sgemm_moe_q8_0",
        GgmlType::Q4K => "sgemm_moe_q4_k",
        GgmlType::Q5K => "sgemm_moe_q5_k",
        GgmlType::Q6K => "sgemm_moe_q6_k",
        GgmlType::Q2K => "sgemm_moe_q2_k",
        GgmlType::Iq4Nl => "sgemm_moe_iq4_nl",
        GgmlType::Iq2Xxs => "sgemm_moe_iq2_xxs",
        GgmlType::Iq2S => "sgemm_moe_iq2_s",
        GgmlType::Mxfp4 => "sgemm_moe_mxfp4",
        GgmlType::Nvfp4 => "sgemm_moe_nvfp4",
        GgmlType::Q2_0 => "sgemm_moe_q2_0",
        GgmlType::Iq2Xs => "sgemm_moe_iq2_xs",
        GgmlType::Iq3Xxs => "sgemm_moe_iq3_xxs",
        GgmlType::Iq1S => "sgemm_moe_iq1_s",
        GgmlType::Iq1M => "sgemm_moe_iq1_m",
        GgmlType::Iq4Xs => "sgemm_moe_iq4_xs",
        GgmlType::Bf16 => "sgemm_moe_bf16",
        _ => return None,
    })
}

/// Whether `sgemm_m8.comp`'s ping-pong double-buffered `32M x 64N x 32K`
/// grouped 8x8x8 FP16 cooperative-matrix MoE kernel supports weights of `ty`.
pub(crate) fn sgemm_moe_m8_t32_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q8_0 => "sgemm_moe_q8_0_m8_t32",
        GgmlType::Q4K => "sgemm_moe_q4_k_m8_t32",
        GgmlType::Q5K => "sgemm_moe_q5_k_m8_t32",
        GgmlType::Q6K => "sgemm_moe_q6_k_m8_t32",
        GgmlType::Iq4Nl => "sgemm_moe_iq4_nl_m8_t32",
        GgmlType::Iq2Xxs => "sgemm_moe_iq2_xxs_m8_t32",
        GgmlType::Iq2S => "sgemm_moe_iq2_s_m8_t32",
        GgmlType::Iq1S => "sgemm_moe_iq1_s_m8_t32",
        GgmlType::Q2K => "sgemm_moe_q2_k_m8_t32",
        GgmlType::Q2_0 => "sgemm_moe_q2_0_m8_t32",
        _ => return None,
    })
}

/// Whether `sgemm_m8.comp`'s grouped 8x8x8 FP16 cooperative-matrix MoE kernel
/// supports weights of `ty`.
pub(crate) fn sgemm_moe_m8_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q8_0 => "sgemm_moe_q8_0_m8",
        GgmlType::Q4K => "sgemm_moe_q4_k_m8",
        GgmlType::Q5K => "sgemm_moe_q5_k_m8",
        GgmlType::Q6K => "sgemm_moe_q6_k_m8",
        GgmlType::Iq4Nl => "sgemm_moe_iq4_nl_m8",
        GgmlType::Iq2Xxs => "sgemm_moe_iq2_xxs_m8",
        GgmlType::Iq2S => "sgemm_moe_iq2_s_m8",
        GgmlType::Iq2Xs => "sgemm_moe_iq2_xs_m8",
        GgmlType::Iq1S => "sgemm_moe_iq1_s_m8",
        GgmlType::Iq1M => "sgemm_moe_iq1_m_m8",
        GgmlType::Q2_0 => "sgemm_moe_q2_0_m8",
        GgmlType::Mxfp4 => "sgemm_moe_mxfp4_m8",
        GgmlType::Nvfp4 => "sgemm_moe_nvfp4_m8",
        GgmlType::Bf16 => "sgemm_moe_bf16_m8",
        _ => return None,
    })
}

fn sgemm_moe_m8_x16_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Nvfp4 => "sgemm_moe_nvfp4_m8_x16",
        GgmlType::Q8_0 => "sgemm_moe_q8_0_m8_x16",
        _ => return None,
    })
}

#[cfg(target_os = "linux")]
fn sgemm_moe_gu_situ_m8_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Nvfp4 => "sgemm_moe_gu_situ_nvfp4_m8",
        GgmlType::Q8_0 => "sgemm_moe_gu_situ_q8_0_m8",
        _ => return None,
    })
}

/// Grouped MoE for prompt prefill on GPUs without 16x16 matrix units (Apple M4 / G16):
/// groups routed pairs by expert with `glm53_moe_group` (32-row tiles when
/// using 8x8x8 cooperative-matrix `_m8` kernels and `tiles` has capacity, else
/// 64-row tiles), runs `sgemm_moe_<ty>[_m8]` for `gate_up` into `down_out`
/// (reused when `2 * ff <= h`), applies `inkling2_situ` (or `inkling2_situ_f16`
/// when `beta * linear_beta` bounds the output to FP16) into `situ_out`, runs
/// `sgemm_moe_<ty>[_m8[_x16]]` for `down` into `down_out`, and reduces with `moe_sum`.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_sgemm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    gate_up: &QWeight,
    gate_up_scale: Option<&Tensor>,
    down: &QWeight,
    down_scale: Option<&Tensor>,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    situ_out: &Tensor,
    down_out: &Tensor,
    moe_out: &Tensor,
    rows: usize,
    h: usize,
    ff: usize,
    n_expert: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    moe_grouped_sgemm_slotted(
        ctx,
        pass,
        x,
        gate_up,
        gate_up_scale,
        down,
        down_scale,
        exp_ids,
        exp_w,
        pairs,
        tiles,
        tile_count,
        situ_out,
        down_out,
        moe_out,
        None,
        rows,
        h,
        ff,
        n_expert,
        k_exp,
        beta,
        linear_beta,
    )
}

/// Same as [`moe_grouped_sgemm`], with optional `(slot_of, n_slots)` remapping
/// for SSD-streamed expert slabs (`ExpertCache`).
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_sgemm_slotted(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    gate_up: &QWeight,
    gate_up_scale: Option<&Tensor>,
    down: &QWeight,
    down_scale: Option<&Tensor>,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    situ_out: &Tensor,
    down_out: &Tensor,
    moe_out: &Tensor,
    slot_of: Option<(&Tensor, usize)>,
    rows: usize,
    h: usize,
    ff: usize,
    n_expert: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    ensure!(
        h.is_multiple_of(64)
            && ff.is_multiple_of(64)
            && 2 * ff <= h
            && k_exp.is_power_of_two(),
        "moe_grouped_sgemm requires H={h}, ff={ff} multiples of 64, 2*ff <= H, power-of-2 k_exp={k_exp}"
    );
    let total_pairs = rows * k_exp;
    let can_m8 = !ctx.matrix_units() && ctx.matrix8_f16();
    // On Inkling-2-Mini-Q2 (M4), legacy 32M x 128N `sgemm_moe_*_m8` beats
    // 32M x 64N `_t32` by ~15% on IQ2_S/IQ1_S/Q2_0 (94.3 vs 87.5 tok/s), while
    // dense projections still gain 10-16% from `_t64`. Keep `_t32` opt-in here
    // via `LILY_I2_M8_MOE_T32=1` (Gemma-4 keeps `_t32` on in `gemma4.rs`).
    let pingpong = can_m8
        && crate::kernels::glm53::m8_pingpong_enabled()
        && std::env::var("LILY_I2_M8_MOE_T32").ok().as_deref() == Some("1");
    let gu_m8 = can_m8
        .then(|| {
            if pingpong { sgemm_moe_m8_t32_name(gate_up.ty) } else { None }
                .or_else(|| sgemm_moe_m8_name(gate_up.ty))
        })
        .flatten();
    let use_situ_f16 = can_m8
        && ctx.max_workgroup_invocations() >= 256
        && beta > 0.0
        && linear_beta > 0.0
        && beta * linear_beta <= 32768.0
        && ff.is_multiple_of(4)
        && sgemm_moe_m8_x16_name(down.ty).is_some();
    let dn_m8 = if use_situ_f16 {
        sgemm_moe_m8_x16_name(down.ty)
    } else {
        can_m8
            .then(|| {
                if pingpong { sgemm_moe_m8_t32_name(down.ty) } else { None }
                    .or_else(|| sgemm_moe_m8_name(down.ty))
            })
            .flatten()
    };
    let gu_name = match gu_m8 {
        Some(name) => name,
        None => sgemm_moe_name(gate_up.ty).ok_or_else(|| {
            anyhow::anyhow!("no sgemm_moe kernel for {:?}", gate_up.ty)
        })?,
    };
    let dn_name = match dn_m8 {
        Some(name) => name,
        None => sgemm_moe_name(down.ty)
            .ok_or_else(|| anyhow::anyhow!("no sgemm_moe kernel for {:?}", down.ty))?,
    };
    let tiles_32 = total_pairs.div_ceil(32) + n_expert;
    let tile_rows =
        if gu_m8.is_some() && dn_m8.is_some() && tiles.numel() >= 3 * tiles_32 {
            32
        } else {
            64
        };
    let max_tiles = GroupTiles { pairs, tiles, tile_count }.dispatch(
        ctx,
        pass,
        exp_ids,
        slot_of,
        total_pairs,
        n_expert,
        tile_rows,
        Grouping::Fixed,
    )?;
    pass.memory_barrier()?;

    #[cfg(target_os = "linux")]
    let fused_gu_situ = if use_situ_f16
        && !(slot_of.is_some() && gate_up_scale.is_some())
        && x.dtype() == DType::F32
        && situ_out.binding().1.is_multiple_of(4)
        && gate_up_scale
            .is_none_or(|s| s.dtype() == DType::F32 && s.numel() >= n_expert)
        && crate::kernels::ensure_disjoint(situ_out, x, "moe_grouped_sgemm_gu_situ")
            .is_ok()
        && crate::kernels::ensure_disjoint(
            situ_out,
            &gate_up.t,
            "moe_grouped_sgemm_gu_situ",
        )
        .is_ok()
        && crate::kernels::ensure_disjoint(situ_out, pairs, "moe_grouped_sgemm_gu_situ")
            .is_ok()
        && crate::kernels::ensure_disjoint(situ_out, tiles, "moe_grouped_sgemm_gu_situ")
            .is_ok()
        && crate::kernels::ensure_disjoint(
            situ_out,
            tile_count,
            "moe_grouped_sgemm_gu_situ",
        )
        .is_ok()
        && gate_up_scale.is_none_or(|s| {
            crate::kernels::ensure_disjoint(situ_out, s, "moe_grouped_sgemm_gu_situ")
                .is_ok()
        }) {
        sgemm_moe_gu_situ_m8_name(gate_up.ty)
    } else {
        None
    };
    #[cfg(not(target_os = "linux"))]
    let fused_gu_situ: Option<&'static str> = None;

    if let Some(gu_situ_name) = fused_gu_situ {
        let p_gu = ctx.pipeline(gu_situ_name, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_gu,
            &[
                x.binding(),
                gate_up.t.binding(),
                situ_out.binding(),
                pairs.binding(),
                tiles.binding(),
                tile_count.binding(),
                gate_up_scale.unwrap_or(x).binding(),
            ],
            &[
                &u32_bytes(ff),
                &u32_bytes(h),
                &u32_bytes(gate_up.row_bytes),
                &u32_bytes(k_exp.trailing_zeros() as usize),
                &u32_bytes(usize::from(gate_up_scale.is_some())),
                &f32_bytes(beta),
                &f32_bytes(linear_beta),
            ],
            Grid::Threadgroups {
                groups: (ff.div_ceil(64), max_tiles, 1),
                threadgroup: (256, 1, 1),
            },
        )?;
        pass.memory_barrier()?;
    } else {
        let (gu_tile_n, gu_threads) =
            if gu_name.ends_with("_t32") { (64, 128) } else { (128, 256) };
        let p_gu = ctx.pipeline(gu_name, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_gu,
            &[
                x.binding(),
                gate_up.t.binding(),
                down_out.binding(),
                pairs.binding(),
                tiles.binding(),
                tile_count.binding(),
            ],
            &[
                &u32_bytes(2 * ff),
                &u32_bytes(h),
                &u32_bytes(gate_up.row_bytes),
                &u32_bytes(k_exp.trailing_zeros() as usize),
            ],
            Grid::Threadgroups {
                groups: ((2 * ff).div_ceil(gu_tile_n), max_tiles, 1),
                threadgroup: (gu_threads, 1, 1),
            },
        )?;
        pass.memory_barrier()?;

        if use_situ_f16 {
            situ_f16(
                ctx,
                pass,
                down_out,
                exp_ids,
                gate_up_scale,
                situ_out,
                total_pairs,
                ff,
                beta,
                linear_beta,
            )?;
        } else {
            situ(
                ctx,
                pass,
                down_out,
                exp_ids,
                gate_up_scale,
                situ_out,
                total_pairs,
                ff,
                beta,
                linear_beta,
            )?;
        }
        pass.memory_barrier()?;
    }

    let (dn_tile_n, dn_threads) =
        if dn_name.ends_with("_t32") { (64, 128) } else { (128, 256) };
    let p_dn = ctx.pipeline(dn_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p_dn,
        &[
            situ_out.binding(),
            down.t.binding(),
            down_out.binding(),
            pairs.binding(),
            tiles.binding(),
            tile_count.binding(),
        ],
        &[&u32_bytes(h), &u32_bytes(ff), &u32_bytes(down.row_bytes), &u32_bytes(0)],
        Grid::Threadgroups {
            groups: (h.div_ceil(dn_tile_n), max_tiles, 1),
            threadgroup: (dn_threads, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    moe_sum(ctx, pass, down_out, exp_ids, exp_w, down_scale, moe_out, rows, k_exp, h)
}

fn choose_g_step_max(n_head: usize, n_head_kv: usize, max_g: usize) -> usize {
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

/// Parallel-across-rows prefill short conv (does NOT mutate `history`; call
/// [`short_conv_hist_update`] after a memory barrier).
#[allow(clippy::too_many_arguments)]
pub fn short_conv_prefill(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    weight: &Tensor,
    dyn_w: Option<&Tensor>,
    history: &Tensor,
    y: &Tensor,
    residual: Option<&Tensor>,
    rows: usize,
    channels: usize,
    n_conv: usize,
    n_heads: usize,
) -> Result<()> {
    ensure!((2..=8).contains(&n_conv), "short_conv_prefill n_conv={n_conv}");
    let p = ctx.pipeline("inkling2_sconv_prefill", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x.binding(),
            weight.binding(),
            dyn_w.unwrap_or(x).binding(),
            history.binding(),
            y.binding(),
            residual.unwrap_or(x).binding(),
        ],
        &[
            &u32_bytes(rows),
            &u32_bytes(channels),
            &u32_bytes(n_conv),
            &u32_bytes(if dyn_w.is_some() { n_heads } else { 0 }),
            &u32_bytes(usize::from(residual.is_some())),
        ],
        Grid::Threadgroups {
            groups: (channels.div_ceil(256), rows, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Updates `history[C, hist_len]` from the last `hist_len` rows of `x[rows, C]`
/// (requires `rows >= hist_len`).
pub fn short_conv_hist_update(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    history: &Tensor,
    rows: usize,
    channels: usize,
    hist_len: usize,
) -> Result<()> {
    ensure!(
        rows >= hist_len,
        "short_conv_hist_update rows {rows} < hist_len {hist_len}"
    );
    let p = ctx.pipeline("inkling2_sconv_hist_update", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x.binding(), history.binding()],
        &[&u32_bytes(rows), &u32_bytes(channels), &u32_bytes(hist_len)],
        Grid::Threadgroups {
            groups: (channels.div_ceil(32), 1, 1),
            threadgroup: (32, 1, 1),
        },
    )
}

/// Parallel-across-rows prefill K/V short_conv + L2 clip(K) / RMSNorm(V) + f16 KV store
/// (does NOT mutate `k_hist`/`v_hist`; call [`short_conv_hist_update`] after a barrier).
#[allow(clippy::too_many_arguments)]
pub fn kv_prep_prefill(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k_raw: &Tensor,
    v_raw: &Tensor,
    k_conv_w: &Tensor,
    v_conv_w: &Tensor,
    k_dyn: Option<&Tensor>,
    v_dyn: Option<&Tensor>,
    k_hist: &Tensor,
    v_hist: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rows: usize,
    n_head_kv: usize,
    n_conv: usize,
    is_swa: bool,
    pos0: usize,
    slots: usize,
    qk_clip: f32,
    rms_eps: f32,
) -> Result<()> {
    let q8 = kv_cache_format(k_cache, v_cache, n_head_kv)? == KvFormat::Q8;
    let p = ctx.pipeline("inkling2_kv_prep_prefill", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            k_raw.binding(),
            v_raw.binding(),
            k_conv_w.binding(),
            v_conv_w.binding(),
            k_dyn.unwrap_or(k_raw).binding(),
            v_dyn.unwrap_or(v_raw).binding(),
            k_hist.binding(),
            v_hist.binding(),
            k_cache.binding(),
            v_cache.binding(),
        ],
        &[
            &u32_bytes(rows),
            &u32_bytes(n_head_kv),
            &u32_bytes(n_conv),
            &u32_bytes(usize::from(is_swa)),
            &u32_bytes(pos0),
            &u32_bytes(slots),
            &f32_bytes(qk_clip),
            &f32_bytes(rms_eps),
            &u32_bytes(usize::from(q8)),
        ],
        Grid::Threadgroups { groups: (n_head_kv, 2, rows), threadgroup: (32, 1, 1) },
    )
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

/// Glimmer shares the 128-wide gated GQA kernels. Its shader variants
/// omit the implicit sink. An extent of zero disables relative bias.
pub(crate) fn glimmer_gqa16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(target_os = "linux")
        && *ENABLED.get_or_init(|| {
            std::env::var_os("LILY_GLIMMER_GQA16").is_none_or(|v| v != "0")
                && std::env::var_os("LILY_G16_KERNELS").is_none_or(|v| v != "0")
        })
}

fn split_grid_gqa16(max_keys: usize) -> (usize, usize) {
    let min_chunk = if max_keys <= 4096 { 64 } else { 256 };
    let max_chunks = max_keys.div_ceil(min_chunk).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    let chunk_keys = max_keys.div_ceil(max_chunks).next_multiple_of(64);
    let chunks = max_keys.div_ceil(chunk_keys).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    (chunks, chunk_keys)
}

/// `u32` elements per verify row needed for pre-packed Ozaki `Q` tiles
/// (`2 KV heads * 512 uvec4 = 16 KB/row`).
pub(crate) const GLIMMER_Q_PACK_U32_PER_ROW: usize = 2 * 512 * 4;

fn glimmer_gqa16_max_r() -> usize {
    static MAX_R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_R.get_or_init(|| {
        match std::env::var("LILY_GLIMMER_GQA16_MAX_R").ok().as_deref() {
            Some("2") => 2,
            _ => 4,
        }
    })
}

/// Bytes per prefill row for pre-packed FP16 `Q` (`2 KV heads * 256 uvec4 = 8 KB/row`).
const GLIMMER_PREFILL_Q_PACK_BYTES: usize = 2 * 256 * 16;

fn glimmer_prefill_attn_r() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| match std::env::var("LILY_GLIMMER_PREFILL_R").ok().as_deref() {
        Some("0") | Some("1") => 1,
        _ => 4,
    })
}

/// `u32` elements per verify row for tree-masked Ozaki `Q` tiles
/// (`2 KV heads * 512 uvec4 = 16 KB/row`).
pub(crate) const GLIMMER_TREE_Q_PACK_U32_PER_ROW: usize = 2 * 512 * 4;

/// Tree-masked global (`window == 0`) or local SWA (`window != 0`) attention
/// for 16-node SpecInfer verification (`glimmer_tree.comp`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn glimmer_attention_tree(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    gate: &Tensor,
    out: &Tensor,
    partial: &Tensor,
    q_pack: &Tensor,
    tree_depths: &Tensor,
    tree_masks: &Tensor,
    rows: usize,
    pos: usize,
    window: usize,
) -> Result<()> {
    let slots = k.shape()[0];
    ensure!((1..=16).contains(&rows), "glimmer_attention_tree rows={rows}");
    ensure!(
        if window == 0 { slots >= pos + rows } else { slots >= window + rows - 1 },
        "Glimmer tree cache too small"
    );
    ensure!(
        partial.numel() >= rows * 32 * ATTN_SPLIT_MAX_CHUNKS * 130,
        "Glimmer tree split scratch too small"
    );
    if window == 0
        && out.dtype() == DType::F32
        && ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 256
        && glimmer_gqa16_enabled()
    {
        ensure!(
            q_pack.numel() >= rows * GLIMMER_TREE_Q_PACK_U32_PER_ROW,
            "Glimmer tree q_pack scratch too small"
        );
        let p_pack =
            ctx.pipeline("glimmer_attn_gqa16_tree_pack_q", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_pack,
            &[q.binding(), q_pack.binding()],
            &[&u32_bytes(rows)],
            Grid::Threadgroups { groups: (rows, 2, 1), threadgroup: (128, 1, 1) },
        )?;
        pass.level_barrier(&[q_pack])?;
        let max_keys = (pos + rows).max(1);
        let (chunks, chunk_keys) = split_grid_gqa16(max_keys);
        let p_split =
            ctx.pipeline("glimmer_attn_gqa16_tree_m4", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_split,
            &[
                q_pack.binding(),
                k.binding(),
                v.binding(),
                partial.binding(),
                out.binding(),
                gate.binding(),
                tree_masks.binding(),
            ],
            &[
                &u32_bytes(pos),
                &u32_bytes(chunks),
                &u32_bytes(chunk_keys),
                &u32_bytes(rows),
            ],
            Grid::Threadgroups {
                groups: (rows.div_ceil(4), 2, chunks),
                threadgroup: (256, 1, 1),
            },
        )?;
        if chunks == 1 {
            return Ok(());
        }
        pass.level_barrier(&[partial])?;
        dispatch_attn_combine::<false>(
            ctx,
            pass,
            partial,
            out,
            Some(gate),
            rows,
            32,
            chunks,
        )
    } else {
        let base_keys =
            if window != 0 { (pos + rows).min(window) } else { pos + rows }.max(1);
        let (base_chunks, mut chunk_keys) = split_grid(base_keys, 8 * rows);
        let max_span =
            if window == 0 { pos + rows } else { (pos + rows).min(window + rows - 1) }
                .max(1);
        let chunks = if max_span.div_ceil(chunk_keys) <= ATTN_SPLIT_MAX_CHUNKS {
            max_span.div_ceil(chunk_keys).max(base_chunks)
        } else {
            let (c, ck) = split_grid(max_span, 8 * rows);
            chunk_keys = ck;
            c
        };
        let p_split = ctx.pipeline("glimmer_attn_split_tree", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_split,
            &[
                q.binding(),
                k.binding(),
                v.binding(),
                partial.binding(),
                out.binding(),
                gate.binding(),
                tree_depths.binding(),
                tree_masks.binding(),
            ],
            &[
                &u32_bytes(pos),
                &u32_bytes(slots),
                &u32_bytes(window),
                &u32_bytes(chunks),
                &u32_bytes(chunk_keys),
            ],
            Grid::Threadgroups { groups: (chunks, 8, rows), threadgroup: (128, 1, 1) },
        )?;
        if chunks == 1 {
            return Ok(());
        }
        pass.level_barrier(&[partial])?;
        dispatch_attn_combine::<false>(
            ctx,
            pass,
            partial,
            out,
            Some(gate),
            rows,
            32,
            chunks,
        )
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn glimmer_attention(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    gate: &Tensor,
    out: &Tensor,
    partial: &Tensor,
    q_pack: &Tensor,
    rows: usize,
    pos: usize,
    window: usize,
    mu: bool,
) -> Result<()> {
    let slots = k.shape()[0];
    ensure!(
        if window == 0 { slots >= pos + rows } else { slots >= window + rows - 1 },
        "Glimmer cache too small"
    );
    if mu {
        let prefill_r = glimmer_prefill_attn_r();
        if window == 0
            && out.dtype() == DType::F32
            && ctx.matrix_units()
            && ctx.max_workgroup_invocations() >= 256
            && prefill_r >= 4
            && rows >= 4
            && partial.byte_len() >= rows * GLIMMER_PREFILL_Q_PACK_BYTES
        {
            let p_pack =
                ctx.pipeline("glimmer_attn_mu_pack_q", "", MslVersion::V3_1)?;
            pass.dispatch_at(
                &p_pack,
                &[q.binding(), partial.binding()],
                &[&u32_bytes(rows)],
                Grid::Threadgroups { groups: (rows, 2, 1), threadgroup: (128, 1, 1) },
            )?;
            pass.level_barrier(&[partial])?;
            let p_attn = ctx.pipeline("glimmer_attn_mu_r4", "", MslVersion::V3_1)?;
            return pass.dispatch_at(
                &p_attn,
                &[
                    partial.binding(),
                    k.binding(),
                    v.binding(),
                    out.binding(),
                    gate.binding(),
                ],
                &[&u32_bytes(pos), &u32_bytes(rows)],
                Grid::Threadgroups {
                    groups: (rows.div_ceil(4), 2, 1),
                    threadgroup: (256, 1, 1),
                },
            );
        }
        attention_mu_inner::<false>(
            ctx,
            pass,
            q,
            k,
            v,
            q,
            q,
            out,
            Some(gate),
            None,
            None,
            rows,
            32,
            2,
            pos,
            slots,
            window != 0,
            window,
            0,
            0.,
            0,
            0.,
        )
    } else if window == 0
        && out.dtype() == DType::F32
        && ctx.matrix_units()
        && glimmer_gqa16_enabled()
    {
        ensure!(
            partial.numel() >= rows * 32 * ATTN_SPLIT_MAX_CHUNKS * 130,
            "Glimmer split scratch too small"
        );
        ensure!(
            q_pack.numel() >= rows * GLIMMER_Q_PACK_U32_PER_ROW,
            "Glimmer q_pack scratch too small"
        );
        let max_r = if ctx.max_workgroup_invocations() >= 256 {
            glimmer_gqa16_max_r()
        } else {
            2
        };
        let (kernel, tile_r, tg) = if rows == 1 {
            ("glimmer_attn_gqa16_mu_m1", 1usize, 128usize)
        } else if max_r >= 4 && (rows.is_multiple_of(4) || rows % 4 == 3) {
            ("glimmer_attn_gqa16_mu_m4", 4usize, 256usize)
        } else {
            ("glimmer_attn_gqa16_mu_m2", 2usize, 128usize)
        };
        let p_pack = ctx.pipeline("glimmer_attn_gqa16_pack_q", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_pack,
            &[q.binding(), q_pack.binding()],
            &[&u32_bytes(rows)],
            Grid::Threadgroups { groups: (rows, 2, 1), threadgroup: (128, 1, 1) },
        )?;
        pass.level_barrier(&[q_pack])?;
        let tiles = rows.div_ceil(tile_r);
        let max_keys = (pos + rows).max(1);
        let (chunks, chunk_keys) = split_grid_gqa16(max_keys);
        let p_split = ctx.pipeline(kernel, "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_split,
            &[
                q_pack.binding(),
                k.binding(),
                v.binding(),
                partial.binding(),
                out.binding(),
                gate.binding(),
            ],
            &[
                &u32_bytes(pos),
                &u32_bytes(chunks),
                &u32_bytes(chunk_keys),
                &u32_bytes(rows),
            ],
            Grid::Threadgroups { groups: (tiles, 2, chunks), threadgroup: (tg, 1, 1) },
        )?;
        if chunks == 1 {
            return Ok(());
        }
        pass.level_barrier(&[partial])?;
        dispatch_attn_combine::<false>(
            ctx,
            pass,
            partial,
            out,
            Some(gate),
            rows,
            32,
            chunks,
        )
    } else {
        ensure!(
            partial.numel() >= rows * 32 * ATTN_SPLIT_MAX_CHUNKS * 130,
            "Glimmer split scratch too small"
        );
        attention_split_inner::<false>(
            None,
            ctx,
            pass,
            q,
            k,
            v,
            q,
            q,
            partial,
            out,
            Some(gate),
            None,
            None,
            rows,
            32,
            2,
            pos,
            slots,
            window != 0,
            window,
            0,
            0.,
            0,
            0.,
        )
    }
}

fn split_grid(max_keys: usize, base_wgs: usize) -> (usize, usize) {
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
    let chunk_keys = max_keys.div_ceil(max_chunks).next_multiple_of(16);
    let chunks = max_keys.div_ceil(chunk_keys).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    (chunks, chunk_keys)
}

/// When verifying independent Glimmer requests, each row must reduce the
/// same groups of keys it would have summed during ordinary batch decode.
pub(crate) fn glimmer_run_width(
    pos: usize,
    rows: usize,
    window: usize,
    matrix_units: bool,
) -> usize {
    if window == 0 && matrix_units && glimmer_gqa16_enabled() {
        let plan = split_grid_gqa16(pos + rows);
        return if (1..=rows).all(|n| split_grid_gqa16(pos + n) == plan) {
            rows
        } else {
            1
        };
    }
    let groups = 32 / choose_g_step_max(32, 2, 4);
    let keys = |n: usize| if window == 0 { pos + n } else { (pos + n).min(window) };
    let plan = split_grid(keys(rows), groups * rows);
    if (1..=rows).all(|n| split_grid(keys(n), groups) == plan) { rows } else { 1 }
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

/// Split-K grid `(chunks, chunk_keys)` for [`attention_mu_split_inner`].
/// Returns `(1, 0)` when the non-split kernel should run.
pub fn attn_mu_split_grid(
    pos0: usize,
    rows: usize,
    is_swa: bool,
    window: usize,
) -> (usize, usize) {
    attn_mu_split_grid_ex(pos0, rows, is_swa, window, false)
}

/// Per-token global attention reduction key `(chunk_keys, use_s32_combine)` as a pure
/// function of a single token position `pos`, independent of verify batch size `rows`.
/// `chunk_keys == 0` means the non-split kernel runs (`bk64 == false` and short context);
/// `use_s32_combine` tracks the `chunks <= 32` combine kernel threshold (`16,383 -> 16,384`).
pub fn attn_mu_split_global_key(pos: usize, bk64: bool) -> (usize, bool) {
    let n = pos + 1;
    if bk64 && n <= 2048 {
        return (64, true);
    }
    if !bk64 && n <= 128 {
        return (0, true);
    }
    let min_chunk = if n <= 2048 {
        128
    } else if n <= 8192 {
        256
    } else {
        512
    };
    let ck = n.div_ceil(ATTN_SPLIT_MAX_CHUNKS).max(min_chunk).next_multiple_of(128);
    let chunks = n.div_ceil(ck).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    if !bk64 && chunks == 1 { (0, true) } else { (ck, chunks <= 32) }
}

/// Split-K grid `(chunks, chunk_keys)` for [`attention_mu_split_inner`], using
/// single-tile `BK = 64` chunks aligned to 64-key boundaries when `bk64` is true
/// so `decode(1)` and `verify(m)` compute bit-identical per-token attention.
pub fn attn_mu_split_grid_ex(
    pos0: usize,
    rows: usize,
    is_swa: bool,
    window: usize,
    bk64: bool,
) -> (usize, usize) {
    if !is_swa {
        let last_pos = pos0 + rows.saturating_sub(1);
        let (ck, _) = attn_mu_split_global_key(last_pos, bk64);
        if ck == 0 {
            return (1, 0);
        }
        let chunks = (last_pos + 1).div_ceil(ck).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
        return (chunks, ck);
    }
    if bk64 {
        // SWA aligns `base_k` down to a 64-key boundary; include +63 slack when `pos0 >= window`
        // so both static and dynamic-pos VerifyAhead grids cover every active 64-key bucket.
        let max_keys = if pos0 + 1 > window {
            (window + rows.saturating_sub(1) + 63).min(pos0 + rows).max(1)
        } else {
            (pos0 + rows).max(1)
        };
        if max_keys <= 2048 {
            let chunks = max_keys.div_ceil(64).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
            return (chunks, 64);
        }
    }
    let base_k = (pos0 + 1).saturating_sub(window);
    let max_keys = (pos0 + rows).saturating_sub(base_k).max(1);
    if max_keys <= 128 {
        return (1, 0);
    }
    let (align, min_chunk) = if max_keys <= 2048 {
        (128, 128)
    } else if max_keys <= 8192 {
        (128, 256)
    } else {
        (128, 512)
    };
    let chunk_keys =
        max_keys.div_ceil(ATTN_SPLIT_MAX_CHUNKS).max(min_chunk).next_multiple_of(align);
    let chunks = max_keys.div_ceil(chunk_keys).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    if chunks == 1 { (1, 0) } else { (chunks, chunk_keys) }
}

/// Matrix-unit Split-K FlashAttention (`inkling2_attn_mu_split` + `inkling2_attn_combine`,
/// `head_dim = 128`) for decode and small-batch verify (`rows >= 1`). Packs `rows * G` query heads
/// into `BQ = 16` cooperative-matrix tiles and splits keys across the grid Z dimension.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_mu_split_inner(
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
    pos0: Param<'_>,
    max_pos: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "inkling2_attn_mu_split requires matrix units");
    ensure_f16_kv("inkling2_attn_mu_split", k_cache, v_cache)?;
    ensure!(
        !is_swa || slots >= 128,
        "inkling2_attn_mu_split requires slots >= 128 for SWA"
    );
    ensure!(
        n_head.is_multiple_of(n_head_kv),
        "inkling2_attn_mu_split H={n_head} kvh={n_head_kv}"
    );
    let bk64 = rel_fused.is_some();
    // If a global verify batch straddles a per-token reduction boundary (e.g. the
    // 2,048-key BK64 -> BK128 cutoff, 8,192-key chunk step, or 16,384-key 32->33 chunk
    // combine kernel switch), split the batch at the cutoff so every token uses the
    // exact same tile, chunk, and combine kernel as `decode(1)`.
    if !is_swa
        && rows > 1
        && let Param::U32(p0_u32) = pos0
    {
        let p0 = p0_u32 as usize;
        let key0 = attn_mu_split_global_key(p0, bk64);
        if key0 != attn_mu_split_global_key(p0 + rows - 1, bk64) {
            let split_r = (1..rows)
                .find(|&r| attn_mu_split_global_key(p0 + r, bk64) != key0)
                .unwrap_or(rows);
            if split_r < rows {
                let hd = 128usize;
                let r1 = split_r;
                let r2 = rows - split_r;
                let q1 = q.view(0, &[r1, n_head * hd])?;
                let q2 = q.view(r1 * n_head * hd, &[r2, n_head * hd])?;
                let s1 = sinks.view(0, &[r1, n_head])?;
                let s2 = sinks.view(r1 * n_head, &[r2, n_head])?;
                let o1 = out.view(0, &[r1, n_head * hd])?;
                let o2 = out.view(r1 * n_head * hd, &[r2, n_head * hd])?;
                let g1 = gate.map(|g| g.view(0, &[r1, n_head * hd])).transpose()?;
                let g2 = gate
                    .map(|g| g.view(r1 * n_head * hd, &[r2, n_head * hd]))
                    .transpose()?;
                if let Some((rp, rb, rc, thr)) = rel_fused {
                    let rp1 = rp.view(0, &[r1, n_head * 16])?;
                    let rp2 = rp.view(r1 * n_head * 16, &[r2, n_head * 16])?;
                    attention_mu_split_inner(
                        None,
                        ctx,
                        pass,
                        &q1,
                        k_cache,
                        v_cache,
                        &rp1,
                        &s1,
                        partial,
                        &o1,
                        g1.as_ref(),
                        q_clip,
                        Some((&rp1, rb, rc, thr)),
                        r1,
                        n_head,
                        n_head_kv,
                        Param::U32(p0 as u32),
                        p0,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    )?;
                    pass.memory_barrier()?;
                    return attention_mu_split_inner(
                        None,
                        ctx,
                        pass,
                        &q2,
                        k_cache,
                        v_cache,
                        &rp2,
                        &s2,
                        partial,
                        &o2,
                        g2.as_ref(),
                        q_clip,
                        Some((&rp2, rb, rc, thr)),
                        r2,
                        n_head,
                        n_head_kv,
                        Param::U32((p0 + r1) as u32),
                        p0 + r1,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    );
                } else {
                    let rt1 = rel_table.view(0, &[r1, n_head * extent])?;
                    let rt2 =
                        rel_table.view(r1 * n_head * extent, &[r2, n_head * extent])?;
                    attention_mu_split_inner(
                        None,
                        ctx,
                        pass,
                        &q1,
                        k_cache,
                        v_cache,
                        &rt1,
                        &s1,
                        partial,
                        &o1,
                        g1.as_ref(),
                        q_clip,
                        None,
                        r1,
                        n_head,
                        n_head_kv,
                        Param::U32(p0 as u32),
                        p0,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    )?;
                    pass.memory_barrier()?;
                    return attention_mu_split_inner(
                        None,
                        ctx,
                        pass,
                        &q2,
                        k_cache,
                        v_cache,
                        &rt2,
                        &s2,
                        partial,
                        &o2,
                        g2.as_ref(),
                        q_clip,
                        None,
                        r2,
                        n_head,
                        n_head_kv,
                        Param::U32((p0 + r1) as u32),
                        p0 + r1,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    );
                }
            }
        }
    }
    let g = n_head / n_head_kv;
    let q_tiles = (rows * g).div_ceil(16);
    let (chunks, chunk_keys) =
        attn_mu_split_grid_ex(max_pos, rows, is_swa, window, bk64);
    if chunk_keys == 0 {
        let pos_u = match pos0 {
            Param::U32(v) => v as usize,
            _ => max_pos,
        };
        return attention_mu_inner::<true>(
            ctx, pass, q, k_cache, v_cache, rel_table, sinks, out, gate, q_clip,
            rel_fused, rows, n_head, n_head_kv, pos_u, slots, is_swa, window, extent,
            qk_clip, log_floor, log_alpha,
        );
    }
    let (kname, r_proj, rel_bias_t, rel_clip_t, rel_ty, rel_clip_thr) = match rel_fused
    {
        Some((rp, rb, rc, thr)) => {
            ensure!(
                rb.ty == GgmlType::F32,
                "attention_mu_split fused rel_bias requires F32, got {:?}",
                rb.ty
            );
            let kname = if chunk_keys == 64 {
                "inkling2_attn_mu_split_bk64_1_rel_f32"
            } else {
                "inkling2_attn_mu_split_rel_f32"
            };
            (
                kname,
                rp,
                &rb.t,
                rc.unwrap_or(rp),
                0u32,
                if rc.is_some() { thr } else { 0.0 },
            )
        }
        None => {
            ("inkling2_attn_mu_split", rel_table, rel_table, rel_table, 3u32, 0.0f32)
        }
    };
    let p_split = ctx.pipeline(kname, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_split,
        &[
            q.binding(),
            k_cache.binding(),
            v_cache.binding(),
            rel_table.binding(),
            sinks.binding(),
            partial.binding(),
            q_clip.unwrap_or(q).binding(),
            r_proj.binding(),
            rel_bias_t.binding(),
            rel_clip_t.binding(),
        ],
        &[
            Param::U32(n_head as u32),
            Param::U32(n_head_kv as u32),
            pos0,
            Param::U32(slots as u32),
            Param::U32(u32::from(is_swa)),
            Param::U32(window as u32),
            Param::U32(extent as u32),
            Param::U32(rows as u32),
            Param::U32(u32::from(q_clip.is_some())),
            Param::F32(qk_clip),
            Param::U32(log_floor as u32),
            Param::F32(log_alpha),
            Param::U32(chunks as u32),
            Param::U32(chunk_keys as u32),
            Param::U32(rel_ty),
            Param::F32(rel_clip_thr),
        ],
        Grid::Threadgroups {
            groups: (q_tiles, n_head_kv, chunks),
            threadgroup: (128, 1, 1),
        },
    )?;
    if let Some(count) = deferred {
        *count = chunks;
        return Ok(());
    }
    pass.level_barrier(&[partial])?;
    dispatch_attn_combine::<true>(ctx, pass, partial, out, gate, rows, n_head, chunks)
}

#[allow(clippy::too_many_arguments)]
pub fn attention_mu_split(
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
    attention_mu_split_inner(
        None,
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        rel_table,
        sinks,
        partial,
        out,
        gate,
        q_clip,
        None,
        rows,
        n_head,
        n_head_kv,
        Param::U32(pos0 as u32),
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

/// [`attention_mu_split`] with fused `D == 16` relative-position bias (`r_proj`, `rel_bias`,
/// `rel_clip`, `rel_clip_thr`) computed on the fly in L1 cache — skips `inkling2_rel_bias`!
#[allow(clippy::too_many_arguments)]
pub fn attention_mu_split_rel(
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
    attention_mu_split_rel_dyn(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        r_proj,
        rel_bias,
        rel_clip,
        sinks,
        partial,
        out,
        gate,
        q_clip,
        rows,
        n_head,
        n_head_kv,
        Param::U32(pos0 as u32),
        pos0,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        rel_clip_thr,
        log_floor,
        log_alpha,
    )
}

/// Dynamic-`pos0` variant of [`attention_mu_split_rel`] for pre-encoded verify passes.
#[allow(clippy::too_many_arguments)]
pub fn attention_mu_split_rel_dyn(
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
    pos0: Param<'_>,
    max_pos: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip_thr: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_mu_split_inner(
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
        max_pos,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        log_floor,
        log_alpha,
    )
}

/// Workgroup threads of the 8x8x8 FP16 cooperative-matrix attention kernels
/// (`vulkan/inkling2_attn_m8.comp`).
pub(crate) const ATTN_M8_THREADS: usize = 128;
/// Exact workgroup shared-memory footprint (bytes) of `inkling2_attn_m8[_split]_rel_f32`:
/// `q_tile` (4096) + `kv_tile` (4096) + `s_tile` (4096) + `p_tile` (2048)
/// + `r_tile` (1024) + `row_max`/`row_sum`/`row_alpha`/`row_sink` (256) = 15616 B.
pub(crate) const ATTN_M8_SHARED_BYTES: usize = 15_616;

/// Pure capability and limits gate for the 8x8x8 FP16 cooperative-matrix
/// split-K FlashAttention kernels (`vulkan/inkling2_attn_m8.comp`).
pub(crate) fn attention_m8_split_eligible(
    matrix_units: bool,
    matrix8_f16: bool,
    max_workgroup_invocations: usize,
    max_workgroup_shared_memory: usize,
) -> bool {
    !matrix_units
        && matrix8_f16
        && max_workgroup_invocations >= ATTN_M8_THREADS
        && max_workgroup_shared_memory >= ATTN_M8_SHARED_BYTES
}

/// Whether this device runs the 8x8x8 FP16 cooperative-matrix split-K
/// FlashAttention kernels (`inkling2_attn_m8_split` / `inkling2_attn_m8_split_rel_f32`).
pub fn attention_m8_split_supported(ctx: &MetalContext) -> bool {
    cfg!(target_os = "linux")
        && attention_m8_split_eligible(
            ctx.matrix_units(),
            ctx.matrix8_f16(),
            ctx.max_workgroup_invocations(),
            ctx.max_workgroup_shared_memory(),
        )
}

/// 8x8x8 cooperative-matrix Split-K FlashAttention (`inkling2_attn_m8_split[_rel_f32]` +
/// `inkling2_attn_combine`, `head_dim = 128`) for decode and small-batch verify on GPUs
/// without 16x16 matrix units.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_m8_split_inner(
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
    pos0: Param<'_>,
    max_pos: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    ensure!(
        attention_m8_split_supported(ctx),
        "inkling2_attn_m8_split requires 8x8x8 FP16 cooperative matrices, >= 128 threads, and >= 15616 B shared memory"
    );
    ensure!(
        !is_swa || slots >= 64,
        "inkling2_attn_m8_split requires slots >= 64 for SWA"
    );
    ensure!(
        n_head.is_multiple_of(n_head_kv),
        "inkling2_attn_m8_split H={n_head} kvh={n_head_kv}"
    );
    let bk64 = rel_fused.is_some();
    if !is_swa
        && rows > 1
        && let Param::U32(p0_u32) = pos0
    {
        let p0 = p0_u32 as usize;
        let key0 = attn_mu_split_global_key(p0, bk64);
        if key0 != attn_mu_split_global_key(p0 + rows - 1, bk64) {
            let split_r = (1..rows)
                .find(|&r| attn_mu_split_global_key(p0 + r, bk64) != key0)
                .unwrap_or(rows);
            if split_r < rows {
                let hd = 128usize;
                let r1 = split_r;
                let r2 = rows - split_r;
                let q1 = q.view(0, &[r1, n_head * hd])?;
                let q2 = q.view(r1 * n_head * hd, &[r2, n_head * hd])?;
                let s1 = sinks.view(0, &[r1, n_head])?;
                let s2 = sinks.view(r1 * n_head, &[r2, n_head])?;
                let o1 = out.view(0, &[r1, n_head * hd])?;
                let o2 = out.view(r1 * n_head * hd, &[r2, n_head * hd])?;
                let g1 = gate.map(|g| g.view(0, &[r1, n_head * hd])).transpose()?;
                let g2 = gate
                    .map(|g| g.view(r1 * n_head * hd, &[r2, n_head * hd]))
                    .transpose()?;
                if let Some((rp, rb, rc, thr)) = rel_fused {
                    let rp1 = rp.view(0, &[r1, n_head * 16])?;
                    let rp2 = rp.view(r1 * n_head * 16, &[r2, n_head * 16])?;
                    attention_m8_split_inner(
                        None,
                        ctx,
                        pass,
                        &q1,
                        k_cache,
                        v_cache,
                        &rp1,
                        &s1,
                        partial,
                        &o1,
                        g1.as_ref(),
                        q_clip,
                        Some((&rp1, rb, rc, thr)),
                        r1,
                        n_head,
                        n_head_kv,
                        Param::U32(p0 as u32),
                        p0,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    )?;
                    pass.memory_barrier()?;
                    return attention_m8_split_inner(
                        None,
                        ctx,
                        pass,
                        &q2,
                        k_cache,
                        v_cache,
                        &rp2,
                        &s2,
                        partial,
                        &o2,
                        g2.as_ref(),
                        q_clip,
                        Some((&rp2, rb, rc, thr)),
                        r2,
                        n_head,
                        n_head_kv,
                        Param::U32((p0 + r1) as u32),
                        p0 + r1,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    );
                } else {
                    let rt1 = rel_table.view(0, &[r1, n_head * extent])?;
                    let rt2 =
                        rel_table.view(r1 * n_head * extent, &[r2, n_head * extent])?;
                    attention_m8_split_inner(
                        None,
                        ctx,
                        pass,
                        &q1,
                        k_cache,
                        v_cache,
                        &rt1,
                        &s1,
                        partial,
                        &o1,
                        g1.as_ref(),
                        q_clip,
                        None,
                        r1,
                        n_head,
                        n_head_kv,
                        Param::U32(p0 as u32),
                        p0,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    )?;
                    pass.memory_barrier()?;
                    return attention_m8_split_inner(
                        None,
                        ctx,
                        pass,
                        &q2,
                        k_cache,
                        v_cache,
                        &rt2,
                        &s2,
                        partial,
                        &o2,
                        g2.as_ref(),
                        q_clip,
                        None,
                        r2,
                        n_head,
                        n_head_kv,
                        Param::U32((p0 + r1) as u32),
                        p0 + r1,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    );
                }
            }
        }
    }
    let g = n_head / n_head_kv;
    let q_tiles = (rows * g).div_ceil(16);
    let (chunks, chunk_keys) =
        attn_mu_split_grid_ex(max_pos, rows, is_swa, window, bk64);
    if chunk_keys == 0 {
        let pos_u = match pos0 {
            Param::U32(v) => v as usize,
            _ => max_pos,
        };
        return attention_m8_inner(
            ctx, pass, q, k_cache, v_cache, rel_table, sinks, out, gate, q_clip,
            rel_fused, rows, n_head, n_head_kv, pos_u, slots, is_swa, window, extent,
            qk_clip, log_floor, log_alpha,
        );
    }
    let (kname, r_proj, rel_bias_t, rel_clip_t, rel_ty, rel_clip_thr) = match rel_fused
    {
        Some((rp, rb, rc, thr)) => {
            ensure!(
                rb.ty == GgmlType::F32,
                "attention_m8_split fused rel_bias requires F32, got {:?}",
                rb.ty
            );
            let kname = if rows * g <= 8 {
                if chunk_keys == 64 {
                    "inkling2_attn_m8_bq8_split_bk64_1_rel_f32"
                } else {
                    "inkling2_attn_m8_bq8_split_rel_f32"
                }
            } else if chunk_keys == 64 {
                "inkling2_attn_m8_split_bk64_1_rel_f32"
            } else {
                "inkling2_attn_m8_split_rel_f32"
            };
            (
                kname,
                rp,
                &rb.t,
                rc.unwrap_or(rp),
                0u32,
                if rc.is_some() { thr } else { 0.0 },
            )
        }
        None => {
            ("inkling2_attn_m8_split", rel_table, rel_table, rel_table, 3u32, 0.0f32)
        }
    };
    let format = kv_cache_format(k_cache, v_cache, n_head_kv)?;
    let p_split = ctx.pipeline(kv_kernel(kname, format)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_split,
        &[
            q.binding(),
            k_cache.binding(),
            v_cache.binding(),
            rel_table.binding(),
            sinks.binding(),
            partial.binding(),
            q_clip.unwrap_or(q).binding(),
            r_proj.binding(),
            rel_bias_t.binding(),
            rel_clip_t.binding(),
        ],
        &[
            Param::U32(n_head as u32),
            Param::U32(n_head_kv as u32),
            pos0,
            Param::U32(slots as u32),
            Param::U32(u32::from(is_swa)),
            Param::U32(window as u32),
            Param::U32(extent as u32),
            Param::U32(rows as u32),
            Param::U32(u32::from(q_clip.is_some())),
            Param::F32(qk_clip),
            Param::U32(log_floor as u32),
            Param::F32(log_alpha),
            Param::U32(chunks as u32),
            Param::U32(chunk_keys as u32),
            Param::U32(rel_ty),
            Param::F32(rel_clip_thr),
        ],
        Grid::Threadgroups {
            groups: (q_tiles, n_head_kv, chunks),
            threadgroup: (ATTN_M8_THREADS, 1, 1),
        },
    )?;
    if let Some(count) = deferred {
        *count = chunks;
        return Ok(());
    }
    pass.level_barrier(&[partial])?;
    dispatch_attn_combine::<true>(ctx, pass, partial, out, gate, rows, n_head, chunks)
}

#[allow(clippy::too_many_arguments)]
pub fn attention_m8_split(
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
    attention_m8_split_inner(
        None,
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        rel_table,
        sinks,
        partial,
        out,
        gate,
        q_clip,
        None,
        rows,
        n_head,
        n_head_kv,
        Param::U32(pos0 as u32),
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

/// [`attention_m8_split`] with fused `D == 16` relative-position bias (`r_proj`, `rel_bias`,
/// `rel_clip`, `rel_clip_thr`) computed on the fly — skips `inkling2_rel_bias`.
#[allow(clippy::too_many_arguments)]
pub fn attention_m8_split_rel(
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
    attention_m8_split_rel_dyn(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        r_proj,
        rel_bias,
        rel_clip,
        sinks,
        partial,
        out,
        gate,
        q_clip,
        rows,
        n_head,
        n_head_kv,
        Param::U32(pos0 as u32),
        pos0,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        rel_clip_thr,
        log_floor,
        log_alpha,
    )
}

/// Dynamic-`pos0` variant of [`attention_m8_split_rel`] for pre-encoded verify passes.
#[allow(clippy::too_many_arguments)]
pub fn attention_m8_split_rel_dyn(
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
    pos0: Param<'_>,
    max_pos: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip_thr: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_m8_split_inner(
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
        max_pos,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        log_floor,
        log_alpha,
    )
}

/// Split-K + GQA-shared DSpark non-causal GQA over `[ctx_kv(F16) ; block_kv(F32)]` (`hd = 128`).
#[allow(clippy::too_many_arguments)]
pub fn dspark_attn_split(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_ctx: &Tensor,
    v_ctx: &Tensor,
    k_blk: &Tensor,
    v_blk: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    n_head: usize,
    n_head_kv: usize,
    hd: usize,
    ctx_start: usize,
    ctx_pos: usize,
    block: usize,
) -> Result<()> {
    if hd != 128 {
        return dspark_attn(
            ctx, pass, q, k_ctx, v_ctx, k_blk, v_blk, out, n_head, n_head_kv, hd,
            ctx_start, ctx_pos, block,
        );
    }
    let ctx_len = ctx_pos.saturating_sub(ctx_start);
    dspark_attn_split_dyn(
        ctx,
        pass,
        q,
        k_ctx,
        v_ctx,
        k_blk,
        v_blk,
        partial,
        out,
        n_head,
        n_head_kv,
        Param::U32(ctx_start as u32),
        Param::U32(ctx_pos as u32),
        ctx_len,
        block,
    )
}

/// [`dspark_attn_split`] (`hd = 128`) with host or GPU-resident `ctx_start` and `ctx_pos`.
/// `max_ctx_len` must be an upper bound on `ctx_pos - ctx_start`.
/// Split-K grid `(ctx_chunks, chunk_keys)` for [`dspark_attn_split_dyn`].
pub fn dspark_split_grid(max_ctx_len: usize) -> (usize, usize) {
    if max_ctx_len == 0 {
        (0, 16)
    } else {
        let min_chunk = if max_ctx_len <= 256 {
            32
        } else if max_ctx_len <= 1024 {
            64
        } else {
            128
        };
        let ck = max_ctx_len
            .div_ceil(DSPARK_SPLIT_MAX_CHUNKS)
            .max(min_chunk)
            .next_multiple_of(16);
        let cc = max_ctx_len.div_ceil(ck).clamp(1, DSPARK_SPLIT_MAX_CHUNKS);
        (cc, ck)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dspark_attn_split_dyn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_ctx: &Tensor,
    v_ctx: &Tensor,
    k_blk: &Tensor,
    v_blk: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    n_head: usize,
    n_head_kv: usize,
    ctx_start: Param<'_>,
    ctx_pos: Param<'_>,
    max_ctx_len: usize,
    block: usize,
) -> Result<()> {
    let g_step = choose_g_step_max(n_head, n_head_kv, 4);
    let (ctx_chunks, chunk_keys) = dspark_split_grid(max_ctx_len);
    let total_chunks = ctx_chunks + 1;

    let p_split =
        ctx.pipeline("inkling2_dspark_attn_split", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_split,
        &[
            q.binding(),
            k_ctx.binding(),
            v_ctx.binding(),
            k_blk.binding(),
            v_blk.binding(),
            partial.binding(),
        ],
        &[
            Param::U32(n_head as u32),
            Param::U32(n_head_kv as u32),
            Param::U32(g_step as u32),
            ctx_start,
            ctx_pos,
            Param::U32(block as u32),
            Param::U32(ctx_chunks as u32),
            Param::U32(chunk_keys as u32),
        ],
        Grid::Threadgroups {
            groups: (total_chunks, n_head / g_step, block),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.level_barrier(&[partial])?;

    let p_comb =
        ctx.pipeline("inkling2_dspark_attn_combine", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p_comb,
        &[partial.binding(), out.binding()],
        &[&u32_bytes(n_head), &u32_bytes(total_chunks)],
        Grid::Threadgroups { groups: (n_head, block, 1), threadgroup: (128, 1, 1) },
    )
}

/// Relative-position bias projection: `[n_rows, rel_len] @ [rel_len, ext]^T -> [n_rows, ext]`.
#[allow(clippy::too_many_arguments)]
pub fn rel_bias(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    r_proj: &Tensor,
    bias: &QWeight,
    out: &Tensor,
    n_rows: usize,
) -> Result<()> {
    rel_bias_clipped(ctx, pass, r_proj, bias, out, None, n_rows, 1, 0.0, 0, 0, 0.0)
}

/// [`rel_bias`] with optional fused L2 clip + log-scale tau (valid for any `n_rows = rows * nh` when `D <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn rel_bias_clipped(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    r_proj: &Tensor,
    bias: &QWeight,
    out: &Tensor,
    r_clip: Option<&Tensor>,
    n_rows: usize,
    nh: usize,
    rel_clip: f32,
    pos0: usize,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    rel_bias_clipped_ext(
        ctx, pass, r_proj, bias, out, r_clip, n_rows, nh, bias.rows, rel_clip, pos0,
        log_floor, log_alpha,
    )
}

/// [`rel_bias_clipped`] trimmed to only the first `active_ext <= bias.rows` relative distances.
#[allow(clippy::too_many_arguments)]
pub fn rel_bias_clipped_ext(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    r_proj: &Tensor,
    bias: &QWeight,
    out: &Tensor,
    r_clip: Option<&Tensor>,
    n_rows: usize,
    nh: usize,
    active_ext: usize,
    rel_clip: f32,
    pos0: usize,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    ensure!(
        active_ext > 0 && active_ext <= bias.rows,
        "rel_bias active_ext {active_ext} > {}",
        bias.rows
    );
    let ty_code: usize = match bias.ty {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Bf16 => 2,
        other => anyhow::bail!("rel_bias unsupported type {other:?}"),
    };
    let p = ctx.pipeline("inkling2_rel_bias", SOURCE, MslVersion::V3_1)?;
    let (groups_x, groups_y) = if bias.cols <= 16 {
        (active_ext.div_ceil(32), n_rows.div_ceil(32))
    } else {
        (active_ext.div_ceil(128), n_rows)
    };
    pass.dispatch_at(
        &p,
        &[
            r_proj.binding(),
            bias.t.binding(),
            out.binding(),
            r_clip.unwrap_or(r_proj).binding(),
        ],
        &[
            &u32_bytes(bias.cols),
            &u32_bytes(active_ext),
            &u32_bytes(ty_code),
            &u32_bytes(n_rows),
            &u32_bytes(usize::from(r_clip.is_some())),
            &f32_bytes(rel_clip),
            &u32_bytes(pos0),
            &u32_bytes(log_floor),
            &f32_bytes(log_alpha),
            &u32_bytes(nh.max(1)),
        ],
        Grid::Threadgroups {
            groups: (groups_x, groups_y, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Device-side f32 copy (`dst[0..n] = src[0..n]`).
pub fn copy_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    n: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_copy_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[src.binding(), dst.binding()],
        &[&u32_bytes(n)],
        Grid::Threadgroups {
            groups: (n.div_ceil(256), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Sigmoid top-k router with optional bias and `route_scale`.
#[allow(clippy::too_many_arguments)]
pub fn router(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    bias: Option<&Tensor>,
    out_ids: &Tensor,
    out_w: &Tensor,
    rows: usize,
    n_expert: usize,
    top_k: usize,
    route_scale: f32,
) -> Result<()> {
    ensure!(n_expert <= 256 && top_k <= 16, "router E={n_expert} K={top_k}");
    let p = ctx.pipeline("inkling2_router", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            logits.binding(),
            bias.unwrap_or(logits).binding(),
            out_ids.binding(),
            out_w.binding(),
        ],
        &[
            &u32_bytes(n_expert),
            &u32_bytes(top_k),
            &u32_bytes(usize::from(bias.is_some())),
            &f32_bytes(route_scale),
        ],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (32, 1, 1) },
    )
}

/// SITU activation on `[rows * k, 2 * ff]` -> `[rows * k, ff]`, with optional per-expert scale.
#[allow(clippy::too_many_arguments)]
pub fn situ(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &Tensor,
    exp_ids: &Tensor,
    exp_scale: Option<&Tensor>,
    out: &Tensor,
    rows_k: usize,
    ff: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_situ", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            gate_up.binding(),
            exp_ids.binding(),
            exp_scale.unwrap_or(gate_up).binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(ff),
            &f32_bytes(beta),
            &f32_bytes(linear_beta),
            &u32_bytes(usize::from(exp_scale.is_some())),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(256), rows_k, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn situ_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &Tensor,
    exp_ids: &Tensor,
    exp_scale: Option<&Tensor>,
    out: &Tensor,
    rows_k: usize,
    ff: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_situ_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            gate_up.binding(),
            exp_ids.binding(),
            exp_scale.unwrap_or(gate_up).binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(ff),
            &f32_bytes(beta),
            &f32_bytes(linear_beta),
            &u32_bytes(usize::from(exp_scale.is_some())),
        ],
        Grid::Threadgroups {
            groups: ((ff / 4).div_ceil(256), rows_k, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Weighted MoE expert sum `[rows, k, h]` -> `[rows, h]`, with optional per-expert down_scale.
#[allow(clippy::too_many_arguments)]
pub fn moe_sum(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    in_buf: &Tensor,
    exp_ids: &Tensor,
    weights: &Tensor,
    down_scale: Option<&Tensor>,
    out: &Tensor,
    rows: usize,
    k: usize,
    h: usize,
) -> Result<()> {
    let (name, groups_x, tg_x) =
        if h.is_multiple_of(4) && rows >= 8 && ctx.max_workgroup_invocations() >= 256 {
            ("inkling2_moe_sum_vec4", (h / 4).div_ceil(256), 256)
        } else {
            ("inkling2_moe_sum", h.div_ceil(64), 64)
        };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            in_buf.binding(),
            exp_ids.binding(),
            weights.binding(),
            down_scale.unwrap_or(in_buf).binding(),
            out.binding(),
        ],
        &[&u32_bytes(h), &u32_bytes(k), &u32_bytes(usize::from(down_scale.is_some()))],
        Grid::Threadgroups { groups: (groups_x, rows, 1), threadgroup: (tg_x, 1, 1) },
    )
}

/// Fused MoE weighted expert sum + static post-FFN short conv + residual add + optional trace.
#[allow(clippy::too_many_arguments)]
pub fn moe_sum_sconv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down_out: &Tensor,
    exp_ids: &Tensor,
    weights: &Tensor,
    down_scale: Option<&Tensor>,
    conv_w: &Tensor,
    history: &Tensor,
    y: &Tensor,
    trace: Option<&Tensor>,
    residual: Option<&Tensor>,
    rows: usize,
    k: usize,
    h: usize,
    n_conv: usize,
) -> Result<()> {
    ensure!((2..=8).contains(&n_conv), "moe_sum_sconv n_conv={n_conv}");
    let fast4 = n_conv == 4 && rows * k <= 64;
    let (name, tg) = if fast4 {
        ("inkling2_moe_sum_sconv_4", 32usize)
    } else {
        ("inkling2_moe_sum_sconv", 64usize)
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            down_out.binding(),
            exp_ids.binding(),
            weights.binding(),
            down_scale.unwrap_or(down_out).binding(),
            conv_w.binding(),
            history.binding(),
            y.binding(),
            trace.unwrap_or(history).binding(),
            residual.unwrap_or(y).binding(),
        ],
        &[
            &u32_bytes(rows),
            &u32_bytes(h),
            &u32_bytes(k),
            &u32_bytes(usize::from(down_scale.is_some())),
            &u32_bytes(n_conv),
            &u32_bytes(usize::from(trace.is_some())),
            &u32_bytes(usize::from(residual.is_some())),
        ],
        Grid::Threadgroups { groups: (h.div_ceil(tg), 1, 1), threadgroup: (tg, 1, 1) },
    )
}

fn embed_name(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "inkling2_embed_q8_0",
        GgmlType::Q4K => "inkling2_embed_q4_k",
        GgmlType::Q2K => "inkling2_embed_q2_k",
        GgmlType::Iq2Xxs => "inkling2_embed_iq2_xxs",
        GgmlType::Bf16 => "inkling2_embed_bf16",
        GgmlType::F32 => "inkling2_embed_f32",
        GgmlType::F16 => "inkling2_embed_f16",
        GgmlType::Q4_0 => "inkling2_embed_q4_0",
        GgmlType::Q5K => "inkling2_embed_q5_k",
        GgmlType::Q6K => "inkling2_embed_q6_k",
        GgmlType::Iq4Nl => "inkling2_embed_iq4_nl",
        GgmlType::Iq2S => "inkling2_embed_iq2_s",
        GgmlType::Mxfp4 => "inkling2_embed_mxfp4",
        GgmlType::Nvfp4 => "inkling2_embed_nvfp4",
        GgmlType::Q2_0 => "inkling2_embed_q2_0",
        GgmlType::Iq2Xs => "inkling2_embed_iq2_xs",
        GgmlType::Iq3Xxs => "inkling2_embed_iq3_xxs",
        GgmlType::Iq1S => "inkling2_embed_iq1_s",
        GgmlType::Iq1M => "inkling2_embed_iq1_m",
        GgmlType::Iq4Xs => "inkling2_embed_iq4_xs",
        GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            anyhow::bail!("unsupported GGML type {ty:?}")
        }
    })
}

fn moe_name(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "inkling2_moe_q8_0",
        GgmlType::Q4K => "inkling2_moe_q4_k",
        GgmlType::Q2K => "inkling2_moe_q2_k",
        GgmlType::Iq2Xxs => "inkling2_moe_iq2_xxs",
        GgmlType::Bf16 => "inkling2_moe_bf16",
        GgmlType::F32 => "inkling2_moe_f32",
        GgmlType::F16 => "inkling2_moe_f16",
        GgmlType::Q4_0 => "inkling2_moe_q4_0",
        GgmlType::Q5K => "inkling2_moe_q5_k",
        GgmlType::Q6K => "inkling2_moe_q6_k",
        GgmlType::Iq4Nl => "inkling2_moe_iq4_nl",
        GgmlType::Iq2S => "inkling2_moe_iq2_s",
        GgmlType::Mxfp4 => "inkling2_moe_mxfp4",
        GgmlType::Nvfp4 => "inkling2_moe_nvfp4",
        GgmlType::Q2_0 => "inkling2_moe_q2_0",
        GgmlType::Iq2Xs => "inkling2_moe_iq2_xs",
        GgmlType::Iq3Xxs => "inkling2_moe_iq3_xxs",
        GgmlType::Iq1S => "inkling2_moe_iq1_s",
        GgmlType::Iq1M => "inkling2_moe_iq1_m",
        GgmlType::Iq4Xs => "inkling2_moe_iq4_xs",
        GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            anyhow::bail!("unsupported GGML type {ty:?}")
        }
    })
}

/// Embedding gather from any GGML weight type (`ids: [rows] u32` -> `out: [rows, h] f32`).
pub fn embed(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ids: &Tensor,
    w: &QWeight,
    out: &Tensor,
    rows: usize,
) -> Result<()> {
    if let Some(ref qw) = w.mlx {
        return crate::kernels::mlx_f32::embed(ctx, pass, qw, ids, out, rows, 1.0, 1);
    }
    ensure!(w.cols.is_multiple_of(32), "embed cols {} not a multiple of 32", w.cols);
    let p = ctx.pipeline(embed_name(w.ty)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[ids.binding(), w.t.binding(), out.binding()],
        &[&u32_bytes(w.cols), &u32_bytes(w.row_bytes), &u32_bytes(w.rows)],
        Grid::Threadgroups { groups: (w.cols / 32, rows, 1), threadgroup: (32, 1, 1) },
    )
}

fn moe_q8_i8_enabled(ctx: &MetalContext) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ctx.shader_int8()
        && *ON.get_or_init(|| {
            crate::kernels::linear::env_flag_default_on("LILY_I2_MOE_Q8_I8")
        })
}

fn moe_gu_situ_name(ty: GgmlType, q8_i8: bool) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 if q8_i8 => "inkling2_moe_gu_situ_q8_0_i8",
        GgmlType::Q8_0 => "inkling2_moe_gu_situ_q8_0",
        GgmlType::Q4K => "inkling2_moe_gu_situ_q4_k",
        GgmlType::Q2K => "inkling2_moe_gu_situ_q2_k",
        GgmlType::Iq2Xxs => "inkling2_moe_gu_situ_iq2_xxs",
        GgmlType::Bf16 => "inkling2_moe_gu_situ_bf16",
        GgmlType::F32 => "inkling2_moe_gu_situ_f32",
        GgmlType::F16 => "inkling2_moe_gu_situ_f16",
        GgmlType::Q4_0 => "inkling2_moe_gu_situ_q4_0",
        GgmlType::Q5K => "inkling2_moe_gu_situ_q5_k",
        GgmlType::Q6K => "inkling2_moe_gu_situ_q6_k",
        GgmlType::Iq4Nl => "inkling2_moe_gu_situ_iq4_nl",
        GgmlType::Iq2S => "inkling2_moe_gu_situ_iq2_s",
        GgmlType::Mxfp4 => "inkling2_moe_gu_situ_mxfp4",
        GgmlType::Nvfp4 => "inkling2_moe_gu_situ_nvfp4",
        GgmlType::Q2_0 => "inkling2_moe_gu_situ_q2_0",
        GgmlType::Iq2Xs => "inkling2_moe_gu_situ_iq2_xs",
        GgmlType::Iq3Xxs => "inkling2_moe_gu_situ_iq3_xxs",
        GgmlType::Iq1S => "inkling2_moe_gu_situ_iq1_s",
        GgmlType::Iq1M => "inkling2_moe_gu_situ_iq1_m",
        GgmlType::Iq4Xs => "inkling2_moe_gu_situ_iq4_xs",
        GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            anyhow::bail!("unsupported GGML type {ty:?}")
        }
    })
}

fn moe_down_sum_name(ty: GgmlType, q8_i8: bool) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 if q8_i8 => "inkling2_moe_down_sum_q8_0_i8",
        GgmlType::Q8_0 => "inkling2_moe_down_sum_q8_0",
        GgmlType::Q4K => "inkling2_moe_down_sum_q4_k",
        GgmlType::Q2K => "inkling2_moe_down_sum_q2_k",
        GgmlType::Iq2Xxs => "inkling2_moe_down_sum_iq2_xxs",
        GgmlType::Bf16 => "inkling2_moe_down_sum_bf16",
        GgmlType::F32 => "inkling2_moe_down_sum_f32",
        GgmlType::F16 => "inkling2_moe_down_sum_f16",
        GgmlType::Q4_0 => "inkling2_moe_down_sum_q4_0",
        GgmlType::Q5K => "inkling2_moe_down_sum_q5_k",
        GgmlType::Q6K => "inkling2_moe_down_sum_q6_k",
        GgmlType::Iq4Nl => "inkling2_moe_down_sum_iq4_nl",
        GgmlType::Iq2S => "inkling2_moe_down_sum_iq2_s",
        GgmlType::Mxfp4 => "inkling2_moe_down_sum_mxfp4",
        GgmlType::Nvfp4 => "inkling2_moe_down_sum_nvfp4",
        GgmlType::Q2_0 => "inkling2_moe_down_sum_q2_0",
        GgmlType::Iq2Xs => "inkling2_moe_down_sum_iq2_xs",
        GgmlType::Iq3Xxs => "inkling2_moe_down_sum_iq3_xxs",
        GgmlType::Iq1S => "inkling2_moe_down_sum_iq1_s",
        GgmlType::Iq1M => "inkling2_moe_down_sum_iq1_m",
        GgmlType::Iq4Xs => "inkling2_moe_down_sum_iq4_xs",
        GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            anyhow::bail!("unsupported GGML type {ty:?}")
        }
    })
}

/// Remaps `n` routed expert ids through `slot_of` into `out_slots` and
/// optionally gathers per-assignment `gu_scale[e]` and `dn_scale[e]` into
/// `out_gu_sc` / `out_dn_sc` for SSD-streamed MoE decode/verify.
#[allow(clippy::too_many_arguments)]
pub fn moe_remap_slots_scales(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    exp_ids: &Tensor,
    slot_of: &Tensor,
    gu_scale: Option<&Tensor>,
    dn_scale: Option<&Tensor>,
    out_slots: &Tensor,
    out_gu_sc: &Tensor,
    out_dn_sc: &Tensor,
    n: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_moe_remap_scales", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            exp_ids.binding(),
            slot_of.binding(),
            gu_scale.unwrap_or(out_gu_sc).binding(),
            dn_scale.unwrap_or(out_dn_sc).binding(),
            out_slots.binding(),
            out_gu_sc.binding(),
            out_dn_sc.binding(),
        ],
        &[
            &u32_bytes(n),
            &u32_bytes(usize::from(gu_scale.is_some())),
            &u32_bytes(usize::from(dn_scale.is_some())),
        ],
        Grid::Threadgroups { groups: (n.div_ceil(64), 1, 1), threadgroup: (64, 1, 1) },
    )
}

/// Fused MoE gate+up projection + SITU activation + optional per-expert scale.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_situ(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    exp_ids: &Tensor,
    exp_scale: Option<&Tensor>,
    y: &Tensor,
    rows_k: usize,
    ff: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    moe_gate_up_situ_ex(
        ctx,
        pass,
        x,
        w,
        exp_ids,
        exp_scale,
        false,
        y,
        rows_k,
        ff,
        k_exp,
        beta,
        linear_beta,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_situ_ex(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    exp_ids: &Tensor,
    exp_scale: Option<&Tensor>,
    per_rk_scale: bool,
    y: &Tensor,
    rows_k: usize,
    ff: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    let q8_i8 = w.ty == GgmlType::Q8_0 && moe_q8_i8_enabled(ctx);
    let p = ctx.pipeline(moe_gu_situ_name(w.ty, q8_i8)?, SOURCE, MslVersion::V3_1)?;
    let (gx, tg) = match w.ty {
        GgmlType::Nvfp4 => (ff.div_ceil(16), 64),
        _ => (ff.div_ceil(64), 256),
    };
    let scale_mode = match (exp_scale.is_some(), per_rk_scale) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => 2,
    };
    pass.dispatch_at(
        &p,
        &[
            x.binding(),
            w.t.binding(),
            exp_ids.binding(),
            exp_scale.unwrap_or(x).binding(),
            y.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(w.cols),
            &u32_bytes(w.row_bytes),
            &u32_bytes(k_exp),
            &u32_bytes(scale_mode),
            &f32_bytes(beta),
            &f32_bytes(linear_beta),
        ],
        Grid::Threadgroups { groups: (gx, rows_k, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Fused MoE down projection + weighted expert sum + optional per-expert scale.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_sum(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    situ_out: &Tensor,
    w: &QWeight,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    exp_scale: Option<&Tensor>,
    moe_out: &Tensor,
    rows: usize,
    k_exp: usize,
    h: usize,
) -> Result<()> {
    moe_down_sum_sconv4_ex(
        ctx, pass, situ_out, w, exp_ids, exp_w, exp_scale, false, moe_out, None, rows,
        k_exp, h,
    )
}

/// [`moe_down_sum`] with optional fused single-token `sconv_4` + residual add
/// epilogue (`sconv4 = Some((conv_w, hist, residual))`, `rows == 1`).
#[allow(clippy::too_many_arguments)]
pub fn moe_down_sum_sconv4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    situ_out: &Tensor,
    w: &QWeight,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    exp_scale: Option<&Tensor>,
    out: &Tensor,
    sconv4: Option<(&Tensor, &Tensor, &Tensor)>,
    rows: usize,
    k_exp: usize,
    h: usize,
) -> Result<()> {
    moe_down_sum_sconv4_ex(
        ctx, pass, situ_out, w, exp_ids, exp_w, exp_scale, false, out, sconv4, rows,
        k_exp, h,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_down_sum_sconv4_ex(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    situ_out: &Tensor,
    w: &QWeight,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    exp_scale: Option<&Tensor>,
    per_rk_scale: bool,
    out: &Tensor,
    sconv4: Option<(&Tensor, &Tensor, &Tensor)>,
    rows: usize,
    k_exp: usize,
    h: usize,
) -> Result<()> {
    let histories;
    let epilogue = if let Some((cw, hist, residual)) = sconv4 {
        ensure!(rows == 1, "moe_down_sum_sconv4 fused epilogue requires rows == 1");
        histories = [hist];
        Some((cw, &histories[..], residual))
    } else {
        None
    };
    moe_down_rows(
        ctx,
        pass,
        situ_out,
        w,
        exp_ids,
        exp_w,
        exp_scale,
        per_rk_scale,
        out,
        epilogue,
        rows,
        k_exp,
        h,
    )
}

/// Output rows a subgroup of `inkling2_moe_down_sum_q2_0` takes (its
/// `DSQ2_R`): each activation load feeds both. More rows a subgroup cut
/// activation reads but ran slower on the M4 (fewer subgroups in flight).
const DOWN_Q2_0_ROWS: usize = 2;
/// Subgroups a workgroup of `inkling2_moe_down_sum_q2_0` (its `DSQ2_SG`).
const DOWN_Q2_0_SUBGROUPS: usize = 1;
/// Adjacent rows a row group of `inkling2_moe_down_m4_q2_0` takes (its
/// `DM4Q2_RM`). Its workgroup keeps 64 rows, the count the router writes into
/// the indirect dispatch, so it runs `8 / DOWN_M4_Q2_0_ROWS` subgroups. On
/// the M4 one row took 405 us a four-token call and four rows spilled
/// (659 us), where two took 276 us and the shared-table kernel 446 us.
const DOWN_M4_Q2_0_ROWS: usize = 2;

/// Interleave sessions over the same output channels for weight locality.
/// Every row in the fused epilogue must advance a distinct history once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_down_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    situ_out: &Tensor,
    w: &QWeight,
    exp_ids: &Tensor,
    exp_w: &Tensor,
    exp_scale: Option<&Tensor>,
    per_rk_scale: bool,
    out: &Tensor,
    sconv4: Option<(&Tensor, &[&Tensor], &Tensor)>,
    rows: usize,
    k_exp: usize,
    h: usize,
) -> Result<()> {
    let (name, gx, tg) = if w.ty == GgmlType::Nvfp4 && k_exp == 8 {
        ("inkling2_moe_down_sum8_nvfp4", h.div_ceil(8), 64)
    } else if w.ty == GgmlType::Q2_0 {
        (
            "inkling2_moe_down_sum_q2_0",
            h.div_ceil(DOWN_Q2_0_ROWS * DOWN_Q2_0_SUBGROUPS),
            32 * DOWN_Q2_0_SUBGROUPS,
        )
    } else {
        let tg =
            if matches!(w.ty, GgmlType::Q8_0 | GgmlType::Nvfp4) { 128 } else { 256 };
        let q8_i8 = w.ty == GgmlType::Q8_0 && moe_q8_i8_enabled(ctx);
        (moe_down_sum_name(w.ty, q8_i8)?, h.div_ceil(8), tg)
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let scale_mode = match (exp_scale.is_some(), per_rk_scale) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => 2,
    };
    let mut histories = [out.binding(); 4];
    let (conv_w, residual) = if let Some((cw, hs, res)) = sconv4 {
        ensure!(hs.len() == rows && (1..=4).contains(&rows), "invalid down histories");
        for (slot, hist) in histories.iter_mut().zip(hs) {
            *slot = hist.binding();
        }
        (cw, res)
    } else {
        (out, out)
    };
    pass.dispatch_at(
        &p,
        &[
            situ_out.binding(),
            w.t.binding(),
            exp_ids.binding(),
            exp_w.binding(),
            exp_scale.unwrap_or(situ_out).binding(),
            out.binding(),
            conv_w.binding(),
            residual.binding(),
            histories[0],
            histories[1],
            histories[2],
            histories[3],
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(w.cols),
            &u32_bytes(w.row_bytes),
            &u32_bytes(k_exp),
            &u32_bytes(scale_mode),
            &u32_bytes(usize::from(sconv4.is_some())),
        ],
        Grid::Threadgroups { groups: (rows, gx, 1), threadgroup: (tg, 1, 1) },
    )
}

fn moe_gu_m4_name(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "inkling2_moe_gu_m4_q8_0",
        GgmlType::Q4K => "inkling2_moe_gu_m4_q4_k",
        GgmlType::Q2K => "inkling2_moe_gu_m4_q2_k",
        GgmlType::Iq2Xxs => "inkling2_moe_gu_m4_iq2_xxs",
        GgmlType::Bf16 => "inkling2_moe_gu_m4_bf16",
        GgmlType::F32 => "inkling2_moe_gu_m4_f32",
        GgmlType::F16 => "inkling2_moe_gu_m4_f16",
        GgmlType::Q4_0 => "inkling2_moe_gu_m4_q4_0",
        GgmlType::Q5K => "inkling2_moe_gu_m4_q5_k",
        GgmlType::Q6K => "inkling2_moe_gu_m4_q6_k",
        GgmlType::Iq4Nl => "inkling2_moe_gu_m4_iq4_nl",
        GgmlType::Iq2S => "inkling2_moe_gu_m4_iq2_s",
        GgmlType::Mxfp4 => "inkling2_moe_gu_m4_mxfp4",
        GgmlType::Nvfp4 => "inkling2_moe_gu_m4_nvfp4",
        GgmlType::Q2_0 => "inkling2_moe_gu_m4_q2_0",
        GgmlType::Iq2Xs => "inkling2_moe_gu_m4_iq2_xs",
        GgmlType::Iq3Xxs => "inkling2_moe_gu_m4_iq3_xxs",
        GgmlType::Iq1S => "inkling2_moe_gu_m4_iq1_s",
        GgmlType::Iq1M => "inkling2_moe_gu_m4_iq1_m",
        GgmlType::Iq4Xs => "inkling2_moe_gu_m4_iq4_xs",
        GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            anyhow::bail!("unsupported GGML type {ty:?}")
        }
    })
}

fn moe_down_m4_name(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "inkling2_moe_down_m4_q8_0",
        GgmlType::Q4K => "inkling2_moe_down_m4_q4_k",
        GgmlType::Q2K => "inkling2_moe_down_m4_q2_k",
        GgmlType::Iq2Xxs => "inkling2_moe_down_m4_iq2_xxs",
        GgmlType::Bf16 => "inkling2_moe_down_m4_bf16",
        GgmlType::F32 => "inkling2_moe_down_m4_f32",
        GgmlType::F16 => "inkling2_moe_down_m4_f16",
        GgmlType::Q4_0 => "inkling2_moe_down_m4_q4_0",
        GgmlType::Q5K => "inkling2_moe_down_m4_q5_k",
        GgmlType::Q6K => "inkling2_moe_down_m4_q6_k",
        GgmlType::Iq4Nl => "inkling2_moe_down_m4_iq4_nl",
        GgmlType::Iq2S => "inkling2_moe_down_m4_iq2_s",
        GgmlType::Mxfp4 => "inkling2_moe_down_m4_mxfp4",
        GgmlType::Nvfp4 => "inkling2_moe_down_m4_nvfp4",
        GgmlType::Q2_0 => "inkling2_moe_down_m4_q2_0",
        GgmlType::Iq2Xs => "inkling2_moe_down_m4_iq2_xs",
        GgmlType::Iq3Xxs => "inkling2_moe_down_m4_iq3_xxs",
        GgmlType::Iq1S => "inkling2_moe_down_m4_iq1_s",
        GgmlType::Iq1M => "inkling2_moe_down_m4_iq1_m",
        GgmlType::Iq4Xs => "inkling2_moe_down_m4_iq4_xs",
        GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            anyhow::bail!("unsupported GGML type {ty:?}")
        }
    })
}

/// Groups `rows_k` expert assignments by expert into up-to-8-token tiles on GPU.
#[allow(clippy::too_many_arguments)]
pub fn moe_bucket(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    exp_ids: &Tensor,
    sorted_rk: &Tensor,
    tiles: &Tensor,
    n_tiles: &Tensor,
    rows_k: usize,
    n_expert: usize,
) -> Result<()> {
    ensure!(n_expert <= 256, "moe_bucket E={n_expert}");
    let p = ctx.pipeline("inkling2_moe_bucket", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[exp_ids.binding(), sorted_rk.binding(), tiles.binding(), n_tiles.binding()],
        &[&u32_bytes(rows_k), &u32_bytes(n_expert)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused MoE sigmoid top-k router + expert bucketing into up-to-8-token tiles
/// (`rows <= 8`, `n_expert <= 256`, `top_k <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn router_bucket(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    bias: Option<&Tensor>,
    out_ids: &Tensor,
    out_w: &Tensor,
    sorted_rk: &Tensor,
    tiles: &Tensor,
    n_tiles: &Tensor,
    rows: usize,
    n_expert: usize,
    top_k: usize,
    route_scale: f32,
) -> Result<()> {
    router_bucket_ex(
        ctx,
        pass,
        logits,
        bias,
        out_ids,
        out_w,
        sorted_rk,
        tiles,
        n_tiles,
        rows,
        n_expert,
        top_k,
        route_scale,
        None,
    )
}

/// [`router_bucket`] that also writes `VkDispatchIndirectCommand` tuples for
/// `moe_gu_m4` (at `n_tiles[4..7]`, byte offset 16) and `moe_down_m4` (at
/// `n_tiles[8..11]`, byte offset 32) when `indirect_gx = Some((gx_gu, gx_down))`.
#[allow(clippy::too_many_arguments)]
pub fn router_bucket_ex(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    bias: Option<&Tensor>,
    out_ids: &Tensor,
    out_w: &Tensor,
    sorted_rk: &Tensor,
    tiles: &Tensor,
    n_tiles: &Tensor,
    rows: usize,
    n_expert: usize,
    top_k: usize,
    route_scale: f32,
    indirect_gx: Option<(usize, usize)>,
) -> Result<()> {
    ensure!(rows <= 8 && n_expert <= 256 && top_k <= 16, "router_bucket shape");
    let (gx_gu, gx_down) = indirect_gx.unwrap_or((0, 0));
    if indirect_gx.is_some() {
        ensure!(n_tiles.numel() >= 12, "router_bucket_ex indirect needs n_tiles[12]");
    }
    let p = ctx.pipeline("inkling2_router_bucket", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            logits.binding(),
            bias.unwrap_or(logits).binding(),
            out_ids.binding(),
            out_w.binding(),
            sorted_rk.binding(),
            tiles.binding(),
            n_tiles.binding(),
        ],
        &[
            &u32_bytes(rows),
            &u32_bytes(n_expert),
            &u32_bytes(top_k),
            &u32_bytes(usize::from(bias.is_some())),
            &f32_bytes(route_scale),
            &u32_bytes(gx_gu),
            &u32_bytes(gx_down),
        ],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Workgroup size (`1024` or `512`) for fused single-row [`router_bf16`] if supported.
pub fn router_bf16_supported(
    ctx: &MetalContext,
    w: &QWeight,
    h: usize,
    n_expert: usize,
    top_k: usize,
) -> Option<usize> {
    if w.ty != GgmlType::Bf16
        || h == 0
        || h > 4096
        || !h.is_multiple_of(8)
        || n_expert == 0
        || n_expert > 256
        || top_k == 0
        || top_k > 16
        || ctx.max_workgroup_shared_memory() < 20 * 1024
    {
        return None;
    }
    if ctx.max_workgroup_invocations() >= 1024 {
        Some(1024)
    } else if ctx.max_workgroup_invocations() >= 512 {
        Some(512)
    } else {
        None
    }
}

/// Fused single-token BF16 router projection + sigmoid top-k selection.
#[allow(clippy::too_many_arguments)]
pub fn router_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    bias: Option<&Tensor>,
    out_ids: &Tensor,
    out_w: &Tensor,
    h: usize,
    n_expert: usize,
    top_k: usize,
    route_scale: f32,
) -> Result<()> {
    let tg = router_bf16_supported(ctx, w, h, n_expert, top_k)
        .ok_or_else(|| anyhow::anyhow!("router_bf16 unsupported shape"))?;
    let p = ctx.pipeline("inkling2_router_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x.binding(),
            w.t.binding(),
            bias.unwrap_or(x).binding(),
            out_ids.binding(),
            out_w.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(n_expert),
            &u32_bytes(top_k),
            &u32_bytes(usize::from(bias.is_some())),
            &f32_bytes(route_scale),
        ],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Workgroup size (`1024` or `512`) for fused multi-row [`router_bucket_bf16_ex`] if supported.
pub fn router_bucket_bf16_supported(
    ctx: &MetalContext,
    w: &QWeight,
    rows: usize,
    h: usize,
    n_expert: usize,
    top_k: usize,
) -> Option<usize> {
    if w.ty != GgmlType::Bf16
        || !(2..=8).contains(&rows)
        || h == 0
        || !h.is_multiple_of(8)
        || n_expert == 0
        || n_expert > 256
        || top_k == 0
        || top_k > 16
        || ctx.max_workgroup_shared_memory() < 29 * 1024
    {
        return None;
    }
    if ctx.max_workgroup_invocations() >= 1024 {
        Some(1024)
    } else if ctx.max_workgroup_invocations() >= 512 {
        Some(512)
    } else {
        None
    }
}

/// Fused multi-row (`2..=8`) BF16 router projection + top-k + expert bucketing
/// + optional indirect MoE dispatch commands.
#[allow(clippy::too_many_arguments)]
pub fn router_bucket_bf16_ex(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    bias: Option<&Tensor>,
    out_ids: &Tensor,
    out_w: &Tensor,
    sorted_rk: &Tensor,
    tiles: &Tensor,
    n_tiles: &Tensor,
    rows: usize,
    h: usize,
    n_expert: usize,
    top_k: usize,
    route_scale: f32,
    indirect_gx: Option<(usize, usize)>,
) -> Result<()> {
    let tg = router_bucket_bf16_supported(ctx, w, rows, h, n_expert, top_k)
        .ok_or_else(|| anyhow::anyhow!("router_bucket_bf16 unsupported shape"))?;
    let (gx_gu, gx_down) = indirect_gx.unwrap_or((0, 0));
    if indirect_gx.is_some() {
        ensure!(
            n_tiles.numel() >= 12,
            "router_bucket_bf16_ex indirect needs n_tiles[12]"
        );
    }
    let p = ctx.pipeline("inkling2_router_bucket_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x.binding(),
            w.t.binding(),
            bias.unwrap_or(x).binding(),
            out_ids.binding(),
            out_w.binding(),
            sorted_rk.binding(),
            tiles.binding(),
            n_tiles.binding(),
        ],
        &[
            &u32_bytes(rows),
            &u32_bytes(h),
            &u32_bytes(n_expert),
            &u32_bytes(top_k),
            &u32_bytes(usize::from(bias.is_some())),
            &f32_bytes(route_scale),
            &u32_bytes(gx_gu),
            &u32_bytes(gx_down),
        ],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Fused DSpark Markov `embed(markov_w1[prev_tok]) + concat + joint_proj(BF16) + GRU`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_markov_gru_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    prev_tok: &Tensor,
    rnn_in: &Tensor,
    markov_w1: &QWeight,
    h_slot: &Tensor,
    f_rnn_last: &Tensor,
    joint_proj: &QWeight,
    joint_proj_b: &Tensor,
    rnn_out: &Tensor,
    latent: &Tensor,
    rank: usize,
    h: usize,
) -> Result<()> {
    ensure!(
        markov_w1.ty == GgmlType::Bf16
            && joint_proj.ty == GgmlType::Bf16
            && rank.is_multiple_of(8)
            && h.is_multiple_of(8),
        "dspark_markov_gru_bf16 unsupported shape"
    );
    let p =
        ctx.pipeline("inkling2_dspark_markov_gru_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            prev_tok.binding(),
            rnn_in.binding(),
            markov_w1.t.binding(),
            h_slot.binding(),
            f_rnn_last.binding(),
            joint_proj.t.binding(),
            joint_proj_b.binding(),
            rnn_out.binding(),
            latent.binding(),
        ],
        &[&u32_bytes(rank), &u32_bytes(h), &u32_bytes(markov_w1.rows)],
        Grid::Threadgroups {
            groups: (rank.div_ceil(4), 1, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Fused DSpark `combined = hidden_out(BF16) * latent + h_slot + hidden_out_b`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_hidden_out_add_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    latent: &Tensor,
    hidden_out: &QWeight,
    h_slot: &Tensor,
    hidden_out_b: &Tensor,
    combined: &Tensor,
    h: usize,
    rank: usize,
) -> Result<()> {
    ensure!(
        hidden_out.ty == GgmlType::Bf16 && rank <= 512 && rank.is_multiple_of(8),
        "dspark_hidden_out_add_bf16 unsupported shape"
    );
    let p =
        ctx.pipeline("inkling2_dspark_hidden_out_add_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            latent.binding(),
            hidden_out.t.binding(),
            h_slot.binding(),
            hidden_out_b.binding(),
            combined.binding(),
        ],
        &[&u32_bytes(h), &u32_bytes(rank)],
        Grid::Threadgroups { groups: (h.div_ceil(32), 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused Q4_0 draft LM head GEMV (32 rows/WG, 4 rows/subgroup, zero outer loop)
/// + greedy argmax (`out_tok: u32[1]`).
#[allow(clippy::too_many_arguments)]
pub fn draft_head_q4_0_argmax(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    part_val: &Tensor,
    part_idx: &Tensor,
    out_tok: &Tensor,
    vocab: usize,
) -> Result<()> {
    ensure!(
        w.ty == GgmlType::Q4_0 && w.cols.is_multiple_of(32) && w.rows >= vocab,
        "draft_head_q4_0_argmax unsupported weight"
    );
    let n_parts = vocab.div_ceil(32).max(1);
    ensure!(
        part_val.numel() >= n_parts && part_idx.numel() >= n_parts,
        "draft_head_q4_0_argmax part buffers too small ({} < {n_parts})",
        part_val.numel()
    );
    let p1 =
        ctx.pipeline("inkling2_draft_head_q4_0_argmax", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p1,
        &[x.binding(), w.t.binding(), part_val.binding(), part_idx.binding()],
        &[&u32_bytes(vocab), &u32_bytes(w.cols), &u32_bytes(w.row_bytes)],
        Grid::Threadgroups { groups: (n_parts, 1, 1), threadgroup: (128, 1, 1) },
    )?;
    pass.level_barrier(&[part_val, part_idx])?;
    let p2 = ctx.pipeline("inkling2_argmax_final", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p2,
        &[part_val.binding(), part_idx.binding(), out_tok.binding()],
        &[&u32_bytes(n_parts)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused Q2_K draft LM head GEMV (32 rows/WG, 4 rows/subgroup, 2.625 bpw)
/// + greedy argmax (`out_tok: u32[1]`).
#[allow(clippy::too_many_arguments)]
pub fn draft_head_q2_k_argmax(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    part_val: &Tensor,
    part_idx: &Tensor,
    out_tok: &Tensor,
    vocab: usize,
) -> Result<()> {
    ensure!(
        w.ty == GgmlType::Q2K && w.cols.is_multiple_of(256) && w.rows >= vocab,
        "draft_head_q2_k_argmax unsupported weight"
    );
    let n_parts = vocab.div_ceil(64).max(1);
    ensure!(
        part_val.numel() >= n_parts && part_idx.numel() >= n_parts,
        "draft_head_q2_k_argmax part buffers too small ({} < {n_parts})",
        part_val.numel()
    );
    let p1 =
        ctx.pipeline("inkling2_draft_head_q2_k_argmax", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p1,
        &[x.binding(), w.t.binding(), part_val.binding(), part_idx.binding()],
        &[&u32_bytes(vocab), &u32_bytes(w.cols), &u32_bytes(w.row_bytes)],
        Grid::Threadgroups { groups: (n_parts, 1, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[part_val, part_idx])?;
    let p2 = ctx.pipeline("inkling2_argmax_final", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p2,
        &[part_val.binding(), part_idx.binding(), out_tok.binding()],
        &[&u32_bytes(n_parts)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

// Keep the original public path for callers of Inkling's verifier.
pub use super::elementwise::argmax_rows;

/// GPU speculative acceptance + anchor staging + DSpark `rnn_state` zeroing.
#[allow(clippy::too_many_arguments)]
pub fn spec_accept(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    staged_ids: &Tensor,
    draws_gpu: &Tensor,
    spec_meta: &Tensor,
    ds_best_toks: &Tensor,
    ds_rnn_state: &Tensor,
    rows: usize,
    pos_before: usize,
    rank: usize,
    ds_window: usize,
) -> Result<()> {
    spec_accept_dyn(
        ctx,
        pass,
        staged_ids,
        draws_gpu,
        spec_meta,
        ds_best_toks,
        ds_rnn_state,
        rows,
        Param::U32(pos_before as u32),
        rank,
        ds_window,
    )
}

/// Dynamic-`pos_before` variant of [`spec_accept`].
#[allow(clippy::too_many_arguments)]
pub fn spec_accept_dyn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    staged_ids: &Tensor,
    draws_gpu: &Tensor,
    spec_meta: &Tensor,
    ds_best_toks: &Tensor,
    ds_rnn_state: &Tensor,
    rows: usize,
    pos_before: Param<'_>,
    rank: usize,
    ds_window: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_spec_accept", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[
            staged_ids.binding(),
            draws_gpu.binding(),
            spec_meta.binding(),
            ds_best_toks.binding(),
            ds_rnn_state.binding(),
        ],
        &[
            Param::U32(rows as u32),
            pos_before,
            Param::U32(rank as u32),
            Param::U32(ds_window as u32),
        ],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Parallel GPU short-conv history rollback across all `n_entries` (48 slots x 4) tensors.
#[expect(
    clippy::too_many_arguments,
    reason = "Keep the public dispatch signature aligned with the rollback shader."
)]
pub fn sconv_rollback(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    spec_meta: &Tensor,
    rb_table: &Tensor,
    rows: usize,
    hist_len: usize,
    n_entries: usize,
    max_floats: usize,
) -> Result<()> {
    let p = ctx.pipeline("inkling2_sconv_rollback", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[spec_meta.binding(), rb_table.binding()],
        &[&u32_bytes(rows), &u32_bytes(hist_len)],
        Grid::Threadgroups {
            groups: (max_floats.div_ceil(256), n_entries, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Grouped multi-row (up to 8 tokens/tile) MoE gate+up + SITU + optional scale.
#[allow(clippy::too_many_arguments)]
pub fn moe_gu_m4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    sorted_rk: &Tensor,
    tiles: &Tensor,
    n_tiles: &Tensor,
    exp_scale: Option<&Tensor>,
    situ_out: &Tensor,
    max_tiles: usize,
    ff: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    moe_gu_m4_ex(
        ctx,
        pass,
        x,
        w,
        sorted_rk,
        tiles,
        n_tiles,
        None,
        exp_scale,
        situ_out,
        max_tiles,
        ff,
        k_exp,
        beta,
        linear_beta,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_gu_m4_ex(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    sorted_rk: &Tensor,
    tiles: &Tensor,
    n_tiles: &Tensor,
    indirect_off: Option<usize>,
    exp_scale: Option<&Tensor>,
    situ_out: &Tensor,
    max_tiles: usize,
    ff: usize,
    k_exp: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<()> {
    GateGrid::new(w.ty, ff, false).encode(
        ctx,
        pass,
        x,
        w,
        sorted_rk,
        tiles,
        n_tiles,
        indirect_off,
        exp_scale,
        situ_out,
        max_tiles,
        k_exp,
        beta,
        linear_beta,
    )
}

/// The router writes the indirect group count. It must agree with the
/// channel count in each workgroup of the consuming projection.
#[derive(Clone, Copy)]
pub(crate) struct GateGrid {
    ff: usize,
    pub(crate) groups: usize,
    threads: usize,
}

impl GateGrid {
    pub(crate) fn new(ty: GgmlType, ff: usize, sessions: bool) -> Self {
        // A resident decode tile contains at most four rows. Smaller Q8
        // groups keep enough tiles in flight even when rows share experts.
        let (channels, threads) = match ty {
            GgmlType::Q8_0 if sessions => (8, 64),
            GgmlType::Nvfp4 => (16, 64),
            // GUM4_R of inkling2_moe_m4.comp: four weight rows a lane.
            GgmlType::Iq2Xxs | GgmlType::Iq2Xs | GgmlType::Iq2S => (64, 256),
            _ => (32, 256),
        };
        Self { ff, groups: ff.div_ceil(channels), threads }
    }

    /// The same grid supports direct dispatch and router-generated tiles.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &QWeight,
        sorted_rk: &Tensor,
        tiles: &Tensor,
        n_tiles: &Tensor,
        indirect_off: Option<usize>,
        exp_scale: Option<&Tensor>,
        situ_out: &Tensor,
        max_tiles: usize,
        k_exp: usize,
        beta: f32,
        linear_beta: f32,
    ) -> Result<()> {
        let p = ctx.pipeline(moe_gu_m4_name(w.ty)?, SOURCE, MslVersion::V3_1)?;
        let Self { ff, groups: gx, threads: tg } = self;
        let bufs = [
            x.binding(),
            w.t.binding(),
            sorted_rk.binding(),
            tiles.binding(),
            n_tiles.binding(),
            exp_scale.unwrap_or(x).binding(),
            situ_out.binding(),
        ];
        let b_ff = u32_bytes(ff);
        let b_cols = u32_bytes(w.cols);
        let b_rb = u32_bytes(w.row_bytes);
        let b_k = u32_bytes(k_exp);
        let b_hs = u32_bytes(usize::from(exp_scale.is_some()));
        let b_beta = f32_bytes(beta);
        let b_lb = f32_bytes(linear_beta);
        let params: [&[u8]; 7] = [&b_ff, &b_cols, &b_rb, &b_k, &b_hs, &b_beta, &b_lb];
        if let Some(off) = indirect_off {
            let (ibuf, ioff) = n_tiles.binding();
            pass.dispatch_indirect_at(
                &p,
                &bufs,
                &params,
                (ibuf, ioff + off),
                (gx, max_tiles, 1),
                (tg, 1, 1),
            )
        } else {
            pass.dispatch_at(
                &p,
                &bufs,
                &params,
                Grid::Threadgroups {
                    groups: (gx, max_tiles, 1),
                    threadgroup: (tg, 1, 1),
                },
            )
        }
    }
}

/// Grouped multi-row (up to 8 tokens/tile) MoE down projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_m4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    situ_out: &Tensor,
    w: &QWeight,
    sorted_rk: &Tensor,
    tiles: &Tensor,
    n_tiles: &Tensor,
    down_out: &Tensor,
    max_tiles: usize,
    h: usize,
) -> Result<()> {
    moe_down_m4_ex(
        ctx, pass, situ_out, w, sorted_rk, tiles, n_tiles, None, down_out, max_tiles, h,
    )
}

/// Direct launches and the router's indirect command must cover the same
/// number of down-projection channels, including the last partial group.
pub(crate) fn down_m4_groups(ty: GgmlType, h: usize) -> usize {
    let channels = if matches!(ty, GgmlType::Nvfp4 | GgmlType::Q8_0) { 32 } else { 64 };
    h.div_ceil(channels)
}

#[allow(clippy::too_many_arguments)]
pub fn moe_down_m4_ex(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    situ_out: &Tensor,
    w: &QWeight,
    sorted_rk: &Tensor,
    tiles: &Tensor,
    n_tiles: &Tensor,
    indirect_off: Option<usize>,
    down_out: &Tensor,
    max_tiles: usize,
    h: usize,
) -> Result<()> {
    let p = ctx.pipeline(moe_down_m4_name(w.ty)?, SOURCE, MslVersion::V3_1)?;
    let gx = down_m4_groups(w.ty, h);
    let bufs = [
        situ_out.binding(),
        w.t.binding(),
        sorted_rk.binding(),
        tiles.binding(),
        n_tiles.binding(),
        down_out.binding(),
    ];
    let b_h = u32_bytes(h);
    let b_cols = u32_bytes(w.cols);
    let b_rb = u32_bytes(w.row_bytes);
    let params: [&[u8]; 3] = [&b_h, &b_cols, &b_rb];
    let tg = match w.ty {
        GgmlType::Nvfp4 => 64,
        GgmlType::Q8_0 => 128,
        GgmlType::Q2_0 => 32 * (8 / DOWN_M4_Q2_0_ROWS),
        _ => 256,
    };
    if let Some(off) = indirect_off {
        let (ibuf, ioff) = n_tiles.binding();
        pass.dispatch_indirect_at(
            &p,
            &bufs,
            &params,
            (ibuf, ioff + off),
            (gx, max_tiles, 1),
            (tg, 1, 1),
        )
    } else {
        pass.dispatch_at(
            &p,
            &bufs,
            &params,
            Grid::Threadgroups { groups: (gx, max_tiles, 1), threadgroup: (tg, 1, 1) },
        )
    }
}

/// Routed MoE expert projection for any GGML type:
/// `w` is `[n_expert * n_out, k_in]`, `exp_ids` is `[rows * k_exp] u32`,
/// `k_exp_for_x = k_exp` when `x` is `[rows, k_in]` (gate_up), or `0` when `x` is
/// `[rows * k_exp, k_in]` (down).
#[allow(clippy::too_many_arguments)]
pub fn moe_proj(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    exp_ids: &Tensor,
    y: &Tensor,
    rows_k: usize,
    n_out: usize,
    k_exp_for_x: usize,
) -> Result<()> {
    ensure!(w.cols.is_multiple_of(32), "moe_proj cols {} not a multiple of 32", w.cols);
    let p = ctx.pipeline(moe_name(w.ty)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x.binding(), w.t.binding(), exp_ids.binding(), y.binding()],
        &[
            &u32_bytes(n_out),
            &u32_bytes(w.cols),
            &u32_bytes(w.row_bytes),
            &u32_bytes(k_exp_for_x),
        ],
        Grid::Threadgroups {
            groups: (n_out.div_ceil(8), rows_k, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/inkling2.rs"]
mod tests;
