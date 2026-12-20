//! F32-activation native MLX quantization kernels for Linux Vulkan.
//!
//! Covers all six MLX affine bit widths (`bits ∈ {2, 3, 4, 5, 6, 8}`,
//! `group_size ∈ {32, 64, 128}`) and OCP MXFP8 (`F8_E4M3FN` codes + `UE8M0`
//! shared exponents, `group_size = 32`) with no cooperative-matrix extensions,
//! so the same shaders run on M1, M4, M5 Max, and RADV.
//!
//! Dense projections stream up to 8 activation rows per workgroup tile with
//! identical per-row F32 arithmetic (row-invariant across decode and prefill);
//! this provides the F32-activation substrate for
//! [`QWeight::from_mlx`](crate::kernels::glm53::QWeight::from_mlx) across
//! Lily's five F32-graph backends (`glm53`, `gemma4`, `qwen36`, `deepseek4`,
//! `inkling2`), allowing native MLX/oMLX checkpoints to run directly with zero
//! GGUF repacking. Dedicated cooperative-matrix prefill GEMM paths can layer on
//! top later without changing loader or caller ABIs.

use anyhow::{Result, bail, ensure};

#[cfg(target_os = "linux")]
use crate::kernels::{ensure_disjoint, f32_bytes, u32_bytes};
use crate::metal::{ComputePass, MetalContext};
#[cfg(target_os = "linux")]
use crate::metal::{Grid, MslVersion};
#[cfg(target_os = "linux")]
use crate::tensor::DType;
use crate::tensor::Tensor;
use crate::weights::{QuantMode, QuantWeights};

#[cfg(target_os = "linux")]
const SOURCE: &str = "";

#[cfg(target_os = "linux")]
const MAX_WG_COUNT: usize = 65_535;
#[cfg(target_os = "linux")]
const GEMV_SUBGROUPS: usize = 4;
#[cfg(target_os = "linux")]
const EMBED_THREADS: usize = 64;

/// Activation function applied by [`moe_gate_up`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeAct {
    /// SwiGLU (`silu(g) * u`), optionally clamped when `limit > 1e-6`.
    SwiGlu,
    /// GeGLU using Gemma 4's tanh GELU approximation.
    GeGlu,
}

/// Returns `(rows, cols)` for a supported MLX [`QuantWeights`] tensor,
/// rejecting unsupported encodings (`Nvfp4`, `Mxfp4`, or invalid dimensions).
pub fn quant_dims(qw: &QuantWeights) -> Result<(usize, usize)> {
    ensure!(
        qw.codes.shape().len() == 2,
        "MLX weight codes must be 2D, got {:?}",
        qw.codes.shape()
    );
    let rows = qw.codes.shape()[0];
    let cols = match qw.mode() {
        QuantMode::Affine => {
            ensure!(
                matches!(qw.bits, 2 | 3 | 4 | 5 | 6 | 8),
                "unsupported MLX affine bit width {} (expected 2, 3, 4, 5, 6, or 8)",
                qw.bits
            );
            ensure!(
                matches!(qw.group_size, 32 | 64 | 128),
                "unsupported MLX affine group size {} (expected 32, 64, or 128)",
                qw.group_size
            );
            ensure!(
                qw.codes.dtype() == crate::tensor::DType::U32,
                "MLX affine codes must be U32, got {:?}",
                qw.codes.dtype()
            );
            let words = qw.codes.shape()[1];
            ensure!(
                words.is_multiple_of(qw.bits),
                "MLX affine codes width {words} is not divisible by bits={}",
                qw.bits
            );
            (words / qw.bits) * 32
        }
        QuantMode::Mxfp8 => match qw.codes.dtype() {
            crate::tensor::DType::U32 => qw.codes.shape()[1] * 4,
            crate::tensor::DType::I8 => qw.codes.shape()[1],
            dt => bail!("MLX MXFP8 codes must be U32 or I8, got {dt:?}"),
        },
        other => bail!("MLX F32 kernels do not support {other:?} yet"),
    };
    ensure!(
        cols > 0 && cols.is_multiple_of(32),
        "MLX weight cols={cols} must be a positive multiple of 32"
    );
    ensure!(
        qw.mode() != QuantMode::Affine || cols.is_multiple_of(qw.group_size),
        "MLX affine weight cols={cols} must be divisible by group_size={}",
        qw.group_size
    );
    Ok((rows, cols))
}

#[cfg(target_os = "linux")]
fn validate_quant(qw: &QuantWeights, what: &str) -> Result<(usize, usize)> {
    let (rows, cols) = quant_dims(qw)?;
    ensure!(rows > 0, "{what}: row count must be positive");
    ensure!(
        qw.codes.binding().1.is_multiple_of(4),
        "{what}: codes offset must be 4-byte aligned"
    );
    match qw.mode() {
        QuantMode::Affine => {
            let words_per_row = (cols / 32) * qw.bits;
            let groups = cols / qw.group_size;
            ensure!(
                qw.codes.dtype() == DType::U32
                    && qw.codes.shape() == [rows, words_per_row],
                "{what}: codes must be U32 [{rows}, {words_per_row}], got {:?} {:?}",
                qw.codes.dtype(),
                qw.codes.shape()
            );
            ensure!(
                qw.scales.dtype() == DType::BF16 && qw.scales.shape() == [rows, groups],
                "{what}: scales must be BF16 [{rows}, {groups}], got {:?} {:?}",
                qw.scales.dtype(),
                qw.scales.shape()
            );
            ensure!(
                qw.biases.dtype() == DType::BF16 && qw.biases.shape() == [rows, groups],
                "{what}: biases must be BF16 [{rows}, {groups}], got {:?} {:?}",
                qw.biases.dtype(),
                qw.biases.shape()
            );
        }
        QuantMode::Mxfp8 => {
            let codes_bytes = rows * cols;
            let scale_bytes = rows * (cols / 32);
            ensure!(
                matches!(qw.codes.dtype(), DType::U32 | DType::I8)
                    && qw.codes.byte_len() == codes_bytes,
                "{what}: MXFP8 codes must hold {codes_bytes} bytes, got {:?} ({})",
                qw.codes.dtype(),
                qw.codes.byte_len()
            );
            ensure!(
                matches!(qw.scales.dtype(), DType::I8 | DType::U32)
                    && qw.scales.byte_len() == scale_bytes,
                "{what}: MXFP8 scales must hold {scale_bytes} bytes, got {:?} ({})",
                qw.scales.dtype(),
                qw.scales.byte_len()
            );
        }
        other => bail!("{what}: unsupported MLX mode {other:?}"),
    }
    Ok((rows, cols))
}

#[cfg(target_os = "linux")]
fn ensure_disjoint_qw(qw: &QuantWeights, out: &Tensor, what: &str) -> Result<()> {
    ensure_disjoint(&qw.codes, out, what)?;
    ensure_disjoint(&qw.scales, out, what)?;
    if qw.mode() == QuantMode::Affine {
        ensure_disjoint(&qw.biases, out, what)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn kernel_name(kind: &str, qw: &QuantWeights) -> Result<&'static str> {
    Ok(match (kind, qw.mode(), qw.bits) {
        ("gemv", QuantMode::Affine, 2) => "mlx_f32_gemv_q2",
        ("gemv", QuantMode::Affine, 3) => "mlx_f32_gemv_q3",
        ("gemv", QuantMode::Affine, 4) => "mlx_f32_gemv_q4",
        ("gemv", QuantMode::Affine, 5) => "mlx_f32_gemv_q5",
        ("gemv", QuantMode::Affine, 6) => "mlx_f32_gemv_q6",
        ("gemv", QuantMode::Affine, 8) => "mlx_f32_gemv_q8",
        ("gemv", QuantMode::Mxfp8, _) => "mlx_f32_gemv_mxfp8",
        ("embed", QuantMode::Affine, 2) => "mlx_f32_embed_q2",
        ("embed", QuantMode::Affine, 3) => "mlx_f32_embed_q3",
        ("embed", QuantMode::Affine, 4) => "mlx_f32_embed_q4",
        ("embed", QuantMode::Affine, 5) => "mlx_f32_embed_q5",
        ("embed", QuantMode::Affine, 6) => "mlx_f32_embed_q6",
        ("embed", QuantMode::Affine, 8) => "mlx_f32_embed_q8",
        ("embed", QuantMode::Mxfp8, _) => "mlx_f32_embed_mxfp8",
        ("moe_gu", QuantMode::Affine, 2) => "mlx_f32_moe_gate_up_q2",
        ("moe_gu", QuantMode::Affine, 3) => "mlx_f32_moe_gate_up_q3",
        ("moe_gu", QuantMode::Affine, 4) => "mlx_f32_moe_gate_up_q4",
        ("moe_gu", QuantMode::Affine, 5) => "mlx_f32_moe_gate_up_q5",
        ("moe_gu", QuantMode::Affine, 6) => "mlx_f32_moe_gate_up_q6",
        ("moe_gu", QuantMode::Affine, 8) => "mlx_f32_moe_gate_up_q8",
        ("moe_gu", QuantMode::Mxfp8, _) => "mlx_f32_moe_gate_up_mxfp8",
        ("moe_dn", QuantMode::Affine, 2) => "mlx_f32_moe_down_q2",
        ("moe_dn", QuantMode::Affine, 3) => "mlx_f32_moe_down_q3",
        ("moe_dn", QuantMode::Affine, 4) => "mlx_f32_moe_down_q4",
        ("moe_dn", QuantMode::Affine, 5) => "mlx_f32_moe_down_q5",
        ("moe_dn", QuantMode::Affine, 6) => "mlx_f32_moe_down_q6",
        ("moe_dn", QuantMode::Affine, 8) => "mlx_f32_moe_down_q8",
        ("moe_dn", QuantMode::Mxfp8, _) => "mlx_f32_moe_down_mxfp8",
        (_, mode, bits) => bail!("no mlx_f32 {kind} kernel for {mode:?} bits={bits}"),
    })
}

/// Dense F32-in / F32-out GEMV supporting arbitrary `m >= 1` (row-invariant
/// across `m`), grouped activation vectors (`x_group`), explicit row strides
/// (`ldx`, `ldy`), and element base offsets (`x_off`, `y_off`).
///
/// Computes `y[y_off + i * ldy + r] = dot(w[r], x[x_off + i * ldx + (r / x_group) * K])`.
#[allow(clippy::too_many_arguments)]
pub fn gemv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qw: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    x_group: usize,
    ldx: usize,
    ldy: usize,
    x_off: usize,
    y_off: usize,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, qw, x, y, m, x_group, ldx, ldy, x_off, y_off);
        bail!("mlx_f32::gemv is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        let (n, k) = validate_quant(qw, "mlx_f32::gemv")?;
        if m == 0 {
            return Ok(());
        }
        ensure!(x_group > 0, "mlx_f32::gemv: x_group must be positive");
        ensure!(x.dtype() == DType::F32, "mlx_f32::gemv: x must be F32");
        ensure!(y.dtype() == DType::F32, "mlx_f32::gemv: y must be F32");
        let ldy = if ldy == 0 { n } else { ldy };
        let x_groups = n.div_ceil(x_group);
        let x_need = x_off
            .checked_add(
                (m - 1)
                    .checked_mul(ldx)
                    .and_then(|v| v.checked_add(x_groups * k))
                    .ok_or_else(|| anyhow::anyhow!("mlx_f32::gemv: x size overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("mlx_f32::gemv: x offset overflow"))?;
        let y_need = y_off
            .checked_add(
                (m - 1)
                    .checked_mul(ldy)
                    .and_then(|v| v.checked_add(n))
                    .ok_or_else(|| anyhow::anyhow!("mlx_f32::gemv: y size overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("mlx_f32::gemv: y offset overflow"))?;
        ensure!(
            x.numel() >= x_need,
            "mlx_f32::gemv: x has {} elements, need at least {x_need}",
            x.numel()
        );
        ensure!(
            y.numel() >= y_need,
            "mlx_f32::gemv: y has {} elements, need at least {y_need}",
            y.numel()
        );
        ensure_disjoint_qw(qw, y, "mlx_f32::gemv w/y")?;
        ensure_disjoint(x, y, "mlx_f32::gemv x/y")?;
        ensure!(
            u32::try_from(k).is_ok()
                && u32::try_from(n).is_ok()
                && u32::try_from(m).is_ok()
                && u32::try_from(x_group).is_ok()
                && u32::try_from(ldx).is_ok()
                && u32::try_from(ldy).is_ok()
                && u32::try_from(x_off).is_ok()
                && u32::try_from(y_off).is_ok(),
            "mlx_f32::gemv: dimensions exceed u32 parameter range"
        );

        let name = kernel_name("gemv", qw)?;
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        let gx = n.div_ceil(GEMV_SUBGROUPS).min(MAX_WG_COUNT);
        let gy = m.div_ceil(8).min(MAX_WG_COUNT);
        let grid = Grid::Threadgroups {
            groups: (gx, gy, 1),
            threadgroup: (32 * GEMV_SUBGROUPS, 1, 1),
        };
        if qw.mode() == QuantMode::Affine {
            pass.dispatch_at(
                &pipeline,
                &[
                    qw.codes.binding(),
                    qw.scales.binding(),
                    qw.biases.binding(),
                    x.binding(),
                    y.binding(),
                ],
                &[
                    &u32_bytes(k),
                    &u32_bytes(n),
                    &u32_bytes(m),
                    &u32_bytes(qw.group_size),
                    &u32_bytes(x_group),
                    &u32_bytes(ldx),
                    &u32_bytes(ldy),
                    &u32_bytes(x_off),
                    &u32_bytes(y_off),
                ],
                grid,
            )
        } else {
            pass.dispatch_at(
                &pipeline,
                &[qw.codes.binding(), qw.scales.binding(), x.binding(), y.binding()],
                &[
                    &u32_bytes(k),
                    &u32_bytes(n),
                    &u32_bytes(m),
                    &u32_bytes(x_group),
                    &u32_bytes(ldx),
                    &u32_bytes(ldy),
                    &u32_bytes(x_off),
                    &u32_bytes(y_off),
                ],
                grid,
            )
        }
    }
}

/// Dequantizing embedding gather into `out: F32 [m, n_streams, H]`, scaled by
/// `scale` (`1.0` normally, `sqrt(H)` for Gemma 4).
///
/// Uses `n_streams = 1` for Gemma 4 / Qwen 3.6 / Inkling 2 and `n_streams = 4`
/// for GLM 5.3 / DeepSeek V4.
#[allow(clippy::too_many_arguments)]
pub fn embed(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QuantWeights,
    ids: &Tensor,
    out: &Tensor,
    m: usize,
    scale: f32,
    n_streams: usize,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, table, ids, out, m, scale, n_streams);
        bail!("mlx_f32::embed is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        let (vocab, h) = validate_quant(table, "mlx_f32::embed")?;
        if m == 0 {
            return Ok(());
        }
        ensure!(n_streams > 0, "mlx_f32::embed: n_streams must be positive");
        ensure!(
            ids.dtype() == DType::U32 && ids.numel() >= m,
            "mlx_f32::embed: ids must be U32 with at least {m} elements"
        );
        let out_need = m
            .checked_mul(n_streams)
            .and_then(|v| v.checked_mul(h))
            .ok_or_else(|| anyhow::anyhow!("mlx_f32::embed: output size overflow"))?;
        ensure!(
            out.dtype() == DType::F32 && out.numel() >= out_need,
            "mlx_f32::embed: out must be F32 with at least {out_need} elements"
        );
        ensure_disjoint_qw(table, out, "mlx_f32::embed table/out")?;
        ensure_disjoint(ids, out, "mlx_f32::embed ids/out")?;
        ensure!(
            u32::try_from(h).is_ok()
                && u32::try_from(vocab).is_ok()
                && u32::try_from(n_streams).is_ok()
                && u32::try_from(m).is_ok(),
            "mlx_f32::embed: dimensions exceed u32 parameter range"
        );

        let name = kernel_name("embed", table)?;
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        let blocks32 = h / 32;
        let grid = Grid::Threadgroups {
            groups: (blocks32.div_ceil(EMBED_THREADS), m.min(MAX_WG_COUNT), 1),
            threadgroup: (EMBED_THREADS, 1, 1),
        };
        if table.mode() == QuantMode::Affine {
            pass.dispatch_at(
                &pipeline,
                &[
                    table.codes.binding(),
                    table.scales.binding(),
                    table.biases.binding(),
                    ids.binding(),
                    out.binding(),
                ],
                &[
                    &u32_bytes(h),
                    &u32_bytes(vocab),
                    &u32_bytes(table.group_size),
                    &f32_bytes(scale),
                    &u32_bytes(n_streams),
                    &u32_bytes(m),
                ],
                grid,
            )
        } else {
            pass.dispatch_at(
                &pipeline,
                &[
                    table.codes.binding(),
                    table.scales.binding(),
                    ids.binding(),
                    out.binding(),
                ],
                &[
                    &u32_bytes(h),
                    &u32_bytes(vocab),
                    &f32_bytes(scale),
                    &u32_bytes(n_streams),
                    &u32_bytes(m),
                ],
                grid,
            )
        }
    }
}

/// Fused F32-in / F32-out MoE `gate + up + activation` supporting both
/// separate `(gate, up)` stacks (`up_row_off = 0, e_row_stride = ff`) and
/// fused `[E * 2 * ff, H]` stacks (`up == gate, up_row_off = ff,
/// e_row_stride = 2 * ff`).
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QuantWeights,
    up: &QuantWeights,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: Option<&Tensor>,
    mid: &Tensor,
    m: usize,
    top_k: usize,
    fused_gate_up: bool,
    act: MoeAct,
    limit: f32,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (
            ctx,
            pass,
            gate,
            up,
            ff,
            x,
            sel,
            weights,
            mid,
            m,
            top_k,
            fused_gate_up,
            act,
            limit,
        );
        bail!("mlx_f32::moe_gate_up is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        let (g_rows, h) = validate_quant(gate, "mlx_f32::moe_gate_up(gate)")?;
        let (u_rows, u_h) = validate_quant(up, "mlx_f32::moe_gate_up(up)")?;
        ensure!(
            gate.mode() == up.mode()
                && gate.bits == up.bits
                && gate.group_size == up.group_size
                && h == u_h
                && g_rows == u_rows,
            "mlx_f32::moe_gate_up: gate and up weights differ"
        );
        if m == 0 || top_k == 0 {
            return Ok(());
        }
        let e_row_stride = if fused_gate_up {
            ff.checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("mlx_f32::moe_gate_up: ff overflow"))?
        } else {
            ff
        };
        let up_row_off = if fused_gate_up { ff } else { 0 };
        ensure!(
            ff > 0 && g_rows.is_multiple_of(e_row_stride),
            "mlx_f32::moe_gate_up: stacked rows {g_rows} not divisible by {e_row_stride}"
        );
        let pairs = m.checked_mul(top_k).ok_or_else(|| {
            anyhow::anyhow!("mlx_f32::moe_gate_up: m * top_k overflow")
        })?;
        ensure!(
            x.dtype() == DType::F32 && x.numel() >= m * h,
            "mlx_f32::moe_gate_up: x must be F32 with at least {} elements",
            m * h
        );
        ensure!(
            sel.dtype() == DType::U32 && sel.numel() >= pairs,
            "mlx_f32::moe_gate_up: sel must be U32 with at least {pairs} elements"
        );
        ensure!(
            mid.dtype() == DType::F32 && mid.numel() >= pairs * ff,
            "mlx_f32::moe_gate_up: mid must be F32 with at least {} elements",
            pairs * ff
        );
        let has_weights = if let Some(w) = weights {
            ensure!(
                w.dtype() == DType::F32 && w.numel() >= pairs,
                "mlx_f32::moe_gate_up: weights must be F32 with at least {pairs} elements"
            );
            ensure_disjoint(w, mid, "mlx_f32::moe_gate_up weights/mid")?;
            1usize
        } else {
            0usize
        };
        ensure_disjoint_qw(gate, mid, "mlx_f32::moe_gate_up gate/mid")?;
        ensure_disjoint_qw(up, mid, "mlx_f32::moe_gate_up up/mid")?;
        ensure_disjoint(x, mid, "mlx_f32::moe_gate_up x/mid")?;
        ensure_disjoint(sel, mid, "mlx_f32::moe_gate_up sel/mid")?;
        ensure!(
            u32::try_from(h).is_ok()
                && u32::try_from(ff).is_ok()
                && u32::try_from(m).is_ok()
                && u32::try_from(top_k).is_ok()
                && u32::try_from(e_row_stride).is_ok()
                && u32::try_from(up_row_off).is_ok(),
            "mlx_f32::moe_gate_up: dimensions exceed u32 parameter range"
        );
        let w_bind = weights.unwrap_or(x).binding();
        let act_kind = match act {
            MoeAct::SwiGlu => 0usize,
            MoeAct::GeGlu => 1usize,
        };

        let name = kernel_name("moe_gu", gate)?;
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        let gx = ff.div_ceil(GEMV_SUBGROUPS).min(MAX_WG_COUNT);
        let gy = pairs.min(MAX_WG_COUNT);
        let grid = Grid::Threadgroups {
            groups: (gx, gy, 1),
            threadgroup: (32 * GEMV_SUBGROUPS, 1, 1),
        };
        if gate.mode() == QuantMode::Affine {
            pass.dispatch_at(
                &pipeline,
                &[
                    gate.codes.binding(),
                    gate.scales.binding(),
                    gate.biases.binding(),
                    up.codes.binding(),
                    up.scales.binding(),
                    up.biases.binding(),
                    x.binding(),
                    sel.binding(),
                    w_bind,
                    mid.binding(),
                ],
                &[
                    &u32_bytes(h),
                    &u32_bytes(gate.group_size),
                    &u32_bytes(ff),
                    &u32_bytes(m),
                    &u32_bytes(top_k),
                    &u32_bytes(e_row_stride),
                    &u32_bytes(up_row_off),
                    &u32_bytes(act_kind),
                    &u32_bytes(has_weights),
                    &f32_bytes(limit),
                ],
                grid,
            )
        } else {
            pass.dispatch_at(
                &pipeline,
                &[
                    gate.codes.binding(),
                    gate.scales.binding(),
                    up.codes.binding(),
                    up.scales.binding(),
                    x.binding(),
                    sel.binding(),
                    w_bind,
                    mid.binding(),
                ],
                &[
                    &u32_bytes(h),
                    &u32_bytes(ff),
                    &u32_bytes(m),
                    &u32_bytes(top_k),
                    &u32_bytes(e_row_stride),
                    &u32_bytes(up_row_off),
                    &u32_bytes(act_kind),
                    &u32_bytes(has_weights),
                    &f32_bytes(limit),
                ],
                grid,
            )
        }
    }
}

/// Fused F32-in / F32-out MoE `down + weighted combine` with optional residual
/// `add` (`out` may alias `add`).
#[allow(clippy::too_many_arguments)]
pub fn moe_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QuantWeights,
    hidden: usize,
    mid: &Tensor,
    sel: &Tensor,
    weights: Option<&Tensor>,
    add: Option<&Tensor>,
    out: &Tensor,
    m: usize,
    top_k: usize,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, down, hidden, mid, sel, weights, add, out, m, top_k);
        bail!("mlx_f32::moe_down is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        let (rows, f) = validate_quant(down, "mlx_f32::moe_down")?;
        if m == 0 || top_k == 0 {
            return Ok(());
        }
        ensure!(
            hidden > 0 && rows.is_multiple_of(hidden),
            "mlx_f32::moe_down: stacked rows {rows} not divisible by hidden={hidden}"
        );
        let pairs = m
            .checked_mul(top_k)
            .ok_or_else(|| anyhow::anyhow!("mlx_f32::moe_down: m * top_k overflow"))?;
        ensure!(
            mid.dtype() == DType::F32 && mid.numel() >= pairs * f,
            "mlx_f32::moe_down: mid must be F32 with at least {} elements",
            pairs * f
        );
        ensure!(
            sel.dtype() == DType::U32 && sel.numel() >= pairs,
            "mlx_f32::moe_down: sel must be U32 with at least {pairs} elements"
        );
        ensure!(
            out.dtype() == DType::F32 && out.numel() >= m * hidden,
            "mlx_f32::moe_down: out must be F32 with at least {} elements",
            m * hidden
        );
        let has_weights = if let Some(w) = weights {
            ensure!(
                w.dtype() == DType::F32 && w.numel() >= pairs,
                "mlx_f32::moe_down: weights must be F32 with at least {pairs} elements"
            );
            ensure_disjoint(w, out, "mlx_f32::moe_down weights/out")?;
            1usize
        } else {
            0usize
        };
        let has_add = if let Some(a) = add {
            ensure!(
                a.dtype() == DType::F32 && a.numel() >= m * hidden,
                "mlx_f32::moe_down: add must be F32 with at least {} elements",
                m * hidden
            );
            let (ab, ao) = a.binding();
            let (ob, oo) = out.binding();
            if ab.address() + ao as u64 != ob.address() + oo as u64 {
                ensure_disjoint(a, out, "mlx_f32::moe_down add/out")?;
            }
            1usize
        } else {
            0usize
        };
        ensure_disjoint_qw(down, out, "mlx_f32::moe_down down/out")?;
        ensure_disjoint(mid, out, "mlx_f32::moe_down mid/out")?;
        ensure_disjoint(sel, out, "mlx_f32::moe_down sel/out")?;
        ensure!(
            u32::try_from(f).is_ok()
                && u32::try_from(hidden).is_ok()
                && u32::try_from(m).is_ok()
                && u32::try_from(top_k).is_ok(),
            "mlx_f32::moe_down: dimensions exceed u32 parameter range"
        );
        let w_bind = weights.unwrap_or(mid).binding();
        let add_bind = add.unwrap_or(out).binding();

        let name = kernel_name("moe_dn", down)?;
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        let gx = hidden.div_ceil(GEMV_SUBGROUPS).min(MAX_WG_COUNT);
        let gy = m.min(MAX_WG_COUNT);
        let grid = Grid::Threadgroups {
            groups: (gx, gy, 1),
            threadgroup: (32 * GEMV_SUBGROUPS, 1, 1),
        };
        if down.mode() == QuantMode::Affine {
            pass.dispatch_at(
                &pipeline,
                &[
                    down.codes.binding(),
                    down.scales.binding(),
                    down.biases.binding(),
                    mid.binding(),
                    sel.binding(),
                    w_bind,
                    add_bind,
                    out.binding(),
                ],
                &[
                    &u32_bytes(f),
                    &u32_bytes(down.group_size),
                    &u32_bytes(hidden),
                    &u32_bytes(m),
                    &u32_bytes(top_k),
                    &u32_bytes(has_weights),
                    &u32_bytes(has_add),
                ],
                grid,
            )
        } else {
            pass.dispatch_at(
                &pipeline,
                &[
                    down.codes.binding(),
                    down.scales.binding(),
                    mid.binding(),
                    sel.binding(),
                    w_bind,
                    add_bind,
                    out.binding(),
                ],
                &[
                    &u32_bytes(f),
                    &u32_bytes(hidden),
                    &u32_bytes(m),
                    &u32_bytes(top_k),
                    &u32_bytes(has_weights),
                    &u32_bytes(has_add),
                ],
                grid,
            )
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "../../tests/unit/kernels/mlx_f32.rs"]
mod tests;
