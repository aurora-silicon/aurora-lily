//! Native MLX quantization kernels for Linux Vulkan:
//! - Affine `bits ∈ {2, 3, 5, 6}` dense GEMV / small-M (`m = 1..=16`, BF16 or
//!   F32 output) and dense block dequantization to BF16 (so large prefills
//!   reuse `gemm_bf16_nt_nax`).
//! - MXFP8 (`E4M3FN` codes + `E8M0` shared exponent, `group_size = 32`) dense
//!   GEMV / small-M and dense block dequantization to BF16. Matches OCP MXFP8:
//!   `e8m0 == 0` maps to `2^-127`, `255` maps to NaN, and `1..=254` map to
//!   `2^(e - 127)`.
//! - Affine `bits ∈ {2, 3, 5, 6}` MoE decode/verify/prefill:
//!   - `moe_mlx_gate_up_ext`: fused gate + up + SwiGLU for any `m >= 1`.
//!   - `moe_mlx_down_combine_ext`: down + weighted combine (+ optional shared
//!     expert residual) for any `m >= 1`.
//!   - `gemm_mlx_grouped_nt_ext`: `16x16x16` BF16 NAX grouped MoE prefill GEMM.
//!
//! Functions accept raw `codes`/`scales` (and `biases` for affine) tensors so
//! callers can integrate them with any weight wrapper without coupling to
//! `QuantWeights`.

use anyhow::{Result, bail, ensure};

use crate::kernels::quant::MoeTile;
#[cfg(target_os = "linux")]
use crate::kernels::{ensure_disjoint, u32_bytes};
use crate::metal::{ComputePass, MetalContext};
#[cfg(target_os = "linux")]
use crate::metal::{Grid, MslVersion};
#[cfg(target_os = "linux")]
use crate::tensor::DType;
use crate::tensor::Tensor;

#[cfg(target_os = "linux")]
const QUANT_SOURCE: &str = "";
#[cfg(target_os = "linux")]
const MOE_SOURCE: &str = "";

#[cfg(target_os = "linux")]
const MAX_WG_COUNT: usize = 65_535;
#[cfg(target_os = "linux")]
const GEMV_SUBGROUPS: usize = 4;
#[cfg(target_os = "linux")]
const DEQUANT_THREADS: usize = 64;

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn validate_affine_layout(
    codes: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    bits: usize,
    group_size: usize,
    k: usize,
    rows: usize,
    what: &str,
) -> Result<()> {
    ensure!(
        matches!(bits, 2 | 3 | 5 | 6),
        "{what}: unsupported MLX affine bit width {bits} (expected 2, 3, 5, or 6)"
    );
    ensure!(
        matches!(group_size, 32 | 64 | 128),
        "{what}: unsupported group size {group_size} (expected 32, 64, or 128)"
    );
    ensure!(
        k > 0 && k.is_multiple_of(32),
        "{what}: k={k} must be a positive multiple of 32"
    );
    ensure!(
        k.is_multiple_of(group_size),
        "{what}: k={k} must be divisible by group_size={group_size}"
    );
    ensure!(rows > 0, "{what}: row count must be positive");
    let words_per_row = (k / 32) * bits;
    let groups = k / group_size;
    ensure!(
        codes.dtype() == DType::U32 && codes.shape() == [rows, words_per_row],
        "{what}: codes must be U32 [{rows}, {words_per_row}], got {:?} {:?}",
        codes.dtype(),
        codes.shape()
    );
    ensure!(
        scales.dtype() == DType::BF16 && scales.shape() == [rows, groups],
        "{what}: scales must be BF16 [{rows}, {groups}], got {:?} {:?}",
        scales.dtype(),
        scales.shape()
    );
    ensure!(
        biases.dtype() == DType::BF16 && biases.shape() == [rows, groups],
        "{what}: biases must be BF16 [{rows}, {groups}], got {:?} {:?}",
        biases.dtype(),
        biases.shape()
    );
    ensure!(
        codes.binding().1.is_multiple_of(4),
        "{what}: codes offset must be 4-byte aligned"
    );
    Ok(())
}

#[cfg(target_os = "linux")]
fn validate_mxfp8_layout(
    codes: &Tensor,
    scales: &Tensor,
    k: usize,
    rows: usize,
    what: &str,
) -> Result<()> {
    ensure!(
        k > 0 && k.is_multiple_of(32),
        "{what}: k={k} must be a positive multiple of 32"
    );
    ensure!(rows > 0, "{what}: row count must be positive");
    let codes_bytes = rows * k;
    let scale_bytes = rows * (k / 32);
    ensure!(
        matches!(codes.dtype(), DType::U32 | DType::I8)
            && codes.byte_len() == codes_bytes
            && !codes.shape().is_empty()
            && codes.shape()[0] == rows,
        "{what}: MXFP8 codes must be U32 [{rows}, {}] or I8 [{rows}, {k}], got {:?} {:?}",
        k / 4,
        codes.dtype(),
        codes.shape()
    );
    ensure!(
        matches!(scales.dtype(), DType::I8 | DType::U32)
            && scales.byte_len() == scale_bytes
            && !scales.shape().is_empty()
            && scales.shape()[0] == rows,
        "{what}: MXFP8 scales must be I8 [{rows}, {}] (or packed U32 of {scale_bytes} bytes), \
         got {:?} {:?}",
        k / 32,
        scales.dtype(),
        scales.shape()
    );
    ensure!(
        codes.binding().1.is_multiple_of(16),
        "{what}: MXFP8 codes offset must be 16-byte aligned (kernels read U32x4)"
    );
    Ok(())
}

#[cfg(target_os = "linux")]
fn gemv_affine_kernel(bits: usize, f32_out: bool) -> Result<&'static str> {
    Ok(match (bits, f32_out) {
        (2, false) => "mlx_gemv_q2_bf16",
        (2, true) => "mlx_gemv_q2_f32",
        (3, false) => "mlx_gemv_q3_bf16",
        (3, true) => "mlx_gemv_q3_f32",
        (5, false) => "mlx_gemv_q5_bf16",
        (5, true) => "mlx_gemv_q5_f32",
        (6, false) => "mlx_gemv_q6_bf16",
        (6, true) => "mlx_gemv_q6_f32",
        _ => bail!("unsupported MLX affine bit width {bits}"),
    })
}

#[cfg(target_os = "linux")]
fn dequant_affine_kernel(bits: usize) -> Result<&'static str> {
    Ok(match bits {
        2 => "mlx_dequant_q2_bf16",
        3 => "mlx_dequant_q3_bf16",
        5 => "mlx_dequant_q5_bf16",
        6 => "mlx_dequant_q6_bf16",
        _ => bail!("unsupported MLX affine bit width {bits}"),
    })
}

#[cfg(target_os = "linux")]
fn moe_gate_up_kernel(bits: usize) -> Result<&'static str> {
    Ok(match bits {
        2 => "moe_mlx_q2_gate_up",
        3 => "moe_mlx_q3_gate_up",
        5 => "moe_mlx_q5_gate_up",
        6 => "moe_mlx_q6_gate_up",
        _ => bail!("unsupported MLX affine bit width {bits}"),
    })
}

#[cfg(target_os = "linux")]
fn moe_down_combine_kernel(bits: usize) -> Result<&'static str> {
    Ok(match bits {
        2 => "moe_mlx_q2_down_combine",
        3 => "moe_mlx_q3_down_combine",
        5 => "moe_mlx_q5_down_combine",
        6 => "moe_mlx_q6_down_combine",
        _ => bail!("unsupported MLX affine bit width {bits}"),
    })
}

#[cfg(target_os = "linux")]
fn grouped_nax_kernel(bits: usize, tile: MoeTile) -> Result<&'static str> {
    Ok(match (bits, tile) {
        (2, MoeTile::T32Sg4) => "gemm_mlx_q2_nt_nax_grouped_t32x4",
        (2, MoeTile::T64Sg4) => "gemm_mlx_q2_nt_nax_grouped_t64x4",
        (3, MoeTile::T32Sg4) => "gemm_mlx_q3_nt_nax_grouped_t32x4",
        (3, MoeTile::T64Sg4) => "gemm_mlx_q3_nt_nax_grouped_t64x4",
        (5, MoeTile::T32Sg4) => "gemm_mlx_q5_nt_nax_grouped_t32x4",
        (5, MoeTile::T64Sg4) => "gemm_mlx_q5_nt_nax_grouped_t64x4",
        (6, MoeTile::T32Sg4) => "gemm_mlx_q6_nt_nax_grouped_t32x4",
        (6, MoeTile::T64Sg4) => "gemm_mlx_q6_nt_nax_grouped_t64x4",
        _ => bail!("unsupported MLX affine bit width {bits}"),
    })
}

#[cfg(target_os = "linux")]
fn infer_indices_shape(indices: &Tensor, what: &str) -> Result<(usize, usize)> {
    ensure!(indices.dtype() == DType::U32, "{what}: indices must be U32");
    match indices.shape() {
        [top_k] if *top_k > 0 => Ok((1, *top_k)),
        [m, top_k] if *m > 0 && *top_k > 0 => Ok((*m, *top_k)),
        other => {
            bail!("{what}: indices must be U32 [top_k] or [m, top_k], got {other:?}")
        }
    }
}

/// Dense affine MLX GEMV / small-M projection (`y = x * dequant(W)^T`) for
/// `bits ∈ {2, 3, 5, 6}`, `group_size ∈ {32, 64, 128}`, and `m = 1..=16`.
/// Supports `BF16` or `F32` output (`y`).
#[allow(clippy::too_many_arguments)]
pub fn mlx_gemv_ext(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    codes: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    bits: usize,
    group_size: usize,
    k: usize,
    n: usize,
    x: &Tensor,
    y: &Tensor,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, codes, scales, biases, bits, group_size, k, n, x, y);
        bail!("mlx_gemv_ext is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        validate_affine_layout(
            codes,
            scales,
            biases,
            bits,
            group_size,
            k,
            n,
            "mlx_gemv_ext",
        )?;
        ensure!(x.dtype() == DType::BF16, "mlx_gemv_ext: x must be BF16");
        ensure!(
            k > 0 && x.numel().is_multiple_of(k),
            "mlx_gemv_ext: x numel not divisible by k={k}"
        );
        let m = x.numel() / k;
        ensure!((1..=16).contains(&m), "mlx_gemv_ext: m={m} out of range 1..=16");
        let f32_out = match y.dtype() {
            DType::BF16 => false,
            DType::F32 => true,
            dt => bail!("mlx_gemv_ext: y must be BF16 or F32, got {dt:?}"),
        };
        ensure!(y.numel() == m * n, "mlx_gemv_ext: y must have {m}*{n} elements");
        ensure!(
            x.binding().1.is_multiple_of(4),
            "mlx_gemv_ext: x offset must be 4-byte aligned"
        );
        ensure_disjoint(codes, y, "mlx_gemv_ext codes/y")?;
        ensure_disjoint(scales, y, "mlx_gemv_ext scales/y")?;
        ensure_disjoint(biases, y, "mlx_gemv_ext biases/y")?;
        ensure_disjoint(x, y, "mlx_gemv_ext x/y")?;

        let name = gemv_affine_kernel(bits, f32_out)?;
        let pipeline = ctx.pipeline(name, QUANT_SOURCE, MslVersion::V3_1)?;
        let gx = n.div_ceil(GEMV_SUBGROUPS).min(MAX_WG_COUNT);
        let gy = m.div_ceil(8);
        pass.dispatch_at(
            &pipeline,
            &[
                codes.binding(),
                scales.binding(),
                biases.binding(),
                x.binding(),
                y.binding(),
            ],
            &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m), &u32_bytes(group_size)],
            Grid::Threadgroups {
                groups: (gx, gy, 1),
                threadgroup: (32 * GEMV_SUBGROUPS, 1, 1),
            },
        )
    }
}

/// Dense MXFP8 GEMV / small-M projection (`y = x * dequant(W)^T`, `gs = 32`)
/// for `m = 1..=16`. Supports `BF16` or `F32` output (`y`).
#[allow(clippy::too_many_arguments)]
pub fn mlx_gemv_mxfp8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    codes: &Tensor,
    scales: &Tensor,
    k: usize,
    n: usize,
    x: &Tensor,
    y: &Tensor,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, codes, scales, k, n, x, y);
        bail!("mlx_gemv_mxfp8 is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        validate_mxfp8_layout(codes, scales, k, n, "mlx_gemv_mxfp8")?;
        ensure!(x.dtype() == DType::BF16, "mlx_gemv_mxfp8: x must be BF16");
        ensure!(
            x.numel().is_multiple_of(k),
            "mlx_gemv_mxfp8: x numel not divisible by k={k}"
        );
        let m = x.numel() / k;
        ensure!((1..=16).contains(&m), "mlx_gemv_mxfp8: m={m} out of range 1..=16");
        let f32_out = match y.dtype() {
            DType::BF16 => false,
            DType::F32 => true,
            dt => bail!("mlx_gemv_mxfp8: y must be BF16 or F32, got {dt:?}"),
        };
        ensure!(y.numel() == m * n, "mlx_gemv_mxfp8: y must have {m}*{n} elements");
        ensure!(
            x.binding().1.is_multiple_of(4),
            "mlx_gemv_mxfp8: x offset must be 4-byte aligned"
        );
        ensure_disjoint(codes, y, "mlx_gemv_mxfp8 codes/y")?;
        ensure_disjoint(scales, y, "mlx_gemv_mxfp8 scales/y")?;
        ensure_disjoint(x, y, "mlx_gemv_mxfp8 x/y")?;

        let name = if f32_out { "mlx_gemv_mxfp8_f32" } else { "mlx_gemv_mxfp8_bf16" };
        let pipeline = ctx.pipeline(name, QUANT_SOURCE, MslVersion::V3_1)?;
        let gx = n.div_ceil(GEMV_SUBGROUPS).min(MAX_WG_COUNT);
        let gy = m.div_ceil(8);
        pass.dispatch_at(
            &pipeline,
            &[codes.binding(), scales.binding(), x.binding(), y.binding()],
            &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
            Grid::Threadgroups {
                groups: (gx, gy, 1),
                threadgroup: (32 * GEMV_SUBGROUPS, 1, 1),
            },
        )
    }
}

/// Dense affine MLX block dequantization to `BF16 [n, k]` for
/// `bits ∈ {2, 3, 5, 6}` and `group_size ∈ {32, 64, 128}`.
#[allow(clippy::too_many_arguments)]
pub fn mlx_dequant_ext(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    codes: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    bits: usize,
    group_size: usize,
    k: usize,
    n: usize,
    out: &Tensor,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, codes, scales, biases, bits, group_size, k, n, out);
        bail!("mlx_dequant_ext is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        validate_affine_layout(
            codes,
            scales,
            biases,
            bits,
            group_size,
            k,
            n,
            "mlx_dequant_ext",
        )?;
        ensure!(
            out.dtype() == DType::BF16 && out.shape() == [n, k],
            "mlx_dequant_ext: out must be BF16 [{n}, {k}], got {:?} {:?}",
            out.dtype(),
            out.shape()
        );
        ensure!(
            out.binding().1.is_multiple_of(4),
            "mlx_dequant_ext: out offset must be 4-byte aligned"
        );
        ensure_disjoint(codes, out, "mlx_dequant_ext codes/out")?;
        ensure_disjoint(scales, out, "mlx_dequant_ext scales/out")?;
        ensure_disjoint(biases, out, "mlx_dequant_ext biases/out")?;

        let name = dequant_affine_kernel(bits)?;
        let pipeline = ctx.pipeline(name, QUANT_SOURCE, MslVersion::V3_1)?;
        let blocks32 = k / 32;
        pass.dispatch_at(
            &pipeline,
            &[codes.binding(), scales.binding(), biases.binding(), out.binding()],
            &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(group_size)],
            Grid::Threadgroups {
                groups: (blocks32.div_ceil(DEQUANT_THREADS), n.min(MAX_WG_COUNT), 1),
                threadgroup: (DEQUANT_THREADS, 1, 1),
            },
        )
    }
}

/// Dense MXFP8 block dequantization to `BF16 [n, k]` (`group_size = 32`).
#[allow(clippy::too_many_arguments)]
pub fn mlx_dequant_mxfp8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    codes: &Tensor,
    scales: &Tensor,
    k: usize,
    n: usize,
    out: &Tensor,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, codes, scales, k, n, out);
        bail!("mlx_dequant_mxfp8 is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        validate_mxfp8_layout(codes, scales, k, n, "mlx_dequant_mxfp8")?;
        ensure!(
            out.dtype() == DType::BF16 && out.shape() == [n, k],
            "mlx_dequant_mxfp8: out must be BF16 [{n}, {k}], got {:?} {:?}",
            out.dtype(),
            out.shape()
        );
        ensure!(
            out.binding().1.is_multiple_of(4),
            "mlx_dequant_mxfp8: out offset must be 4-byte aligned"
        );
        ensure_disjoint(codes, out, "mlx_dequant_mxfp8 codes/out")?;
        ensure_disjoint(scales, out, "mlx_dequant_mxfp8 scales/out")?;

        let pipeline =
            ctx.pipeline("mlx_dequant_mxfp8_bf16", QUANT_SOURCE, MslVersion::V3_1)?;
        let blocks32 = k / 32;
        pass.dispatch_at(
            &pipeline,
            &[codes.binding(), scales.binding(), out.binding()],
            &[&u32_bytes(k), &u32_bytes(n)],
            Grid::Threadgroups {
                groups: (blocks32.div_ceil(DEQUANT_THREADS), n.min(MAX_WG_COUNT), 1),
                threadgroup: (DEQUANT_THREADS, 1, 1),
            },
        )
    }
}

/// Fused affine MLX MoE `gate + up + SwiGLU` for `bits ∈ {2, 3, 5, 6}`,
/// `group_size ∈ {32, 64, 128}`, and arbitrary `m >= 1`. Row-invariant across
/// `m`. Writes `act: BF16 [m * top_k, inter]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_mlx_gate_up_ext(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_codes: &Tensor,
    gate_scales: &Tensor,
    gate_biases: &Tensor,
    up_codes: &Tensor,
    up_scales: &Tensor,
    up_biases: &Tensor,
    bits: usize,
    group_size: usize,
    h: usize,
    inter: usize,
    x: &Tensor,
    indices: &Tensor,
    act: &Tensor,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (
            ctx,
            pass,
            gate_codes,
            gate_scales,
            gate_biases,
            up_codes,
            up_scales,
            up_biases,
            bits,
            group_size,
            h,
            inter,
            x,
            indices,
            act,
        );
        bail!("moe_mlx_gate_up_ext is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        ensure!(inter > 0, "moe_mlx_gate_up_ext: inter must be positive");
        let stacked_rows = gate_codes.shape().first().copied().unwrap_or(0);
        ensure!(
            stacked_rows > 0 && stacked_rows.is_multiple_of(inter),
            "moe_mlx_gate_up_ext: stacked rows {stacked_rows} not divisible by inter={inter}"
        );
        validate_affine_layout(
            gate_codes,
            gate_scales,
            gate_biases,
            bits,
            group_size,
            h,
            stacked_rows,
            "moe_mlx_gate_up_ext(gate)",
        )?;
        validate_affine_layout(
            up_codes,
            up_scales,
            up_biases,
            bits,
            group_size,
            h,
            stacked_rows,
            "moe_mlx_gate_up_ext(up)",
        )?;
        let (m, top_k) = infer_indices_shape(indices, "moe_mlx_gate_up_ext")?;
        let pairs = m * top_k;
        ensure!(
            x.dtype() == DType::BF16 && x.numel() == m * h,
            "moe_mlx_gate_up_ext: bad x"
        );
        ensure!(
            act.dtype() == DType::BF16 && act.numel() == pairs * inter,
            "moe_mlx_gate_up_ext: act must be BF16 [{pairs}, {inter}]"
        );
        ensure!(
            x.binding().1.is_multiple_of(4),
            "moe_mlx_gate_up_ext: x must be 4-byte aligned"
        );
        for (t, what) in [
            (gate_codes, "gate.codes"),
            (gate_scales, "gate.scales"),
            (gate_biases, "gate.biases"),
            (up_codes, "up.codes"),
            (up_scales, "up.scales"),
            (up_biases, "up.biases"),
            (x, "x"),
            (indices, "indices"),
        ] {
            ensure_disjoint(t, act, &format!("moe_mlx_gate_up_ext {what}/act"))?;
        }

        let name = moe_gate_up_kernel(bits)?;
        let pipeline = ctx.pipeline(name, MOE_SOURCE, MslVersion::V3_1)?;
        let gx = inter.div_ceil(GEMV_SUBGROUPS).min(MAX_WG_COUNT);
        let gy = pairs.min(MAX_WG_COUNT);
        pass.dispatch_at(
            &pipeline,
            &[
                gate_codes.binding(),
                gate_scales.binding(),
                gate_biases.binding(),
                up_codes.binding(),
                up_scales.binding(),
                up_biases.binding(),
                x.binding(),
                indices.binding(),
                act.binding(),
            ],
            &[
                &u32_bytes(h),
                &u32_bytes(group_size),
                &u32_bytes(inter),
                &u32_bytes(m),
                &u32_bytes(top_k),
            ],
            Grid::Threadgroups {
                groups: (gx, gy, 1),
                threadgroup: (32 * GEMV_SUBGROUPS, 1, 1),
            },
        )
    }
}

/// Fused affine MLX MoE `down + weighted combine` (+ optional shared expert
/// sigmoid residual) for `bits ∈ {2, 3, 5, 6}`, `group_size ∈ {32, 64, 128}`,
/// and arbitrary `m >= 1`. Row-invariant across `m`.
///
/// When `shared` is `Some((shared_out, shared_gate))`, `shared_out` must be
/// `BF16 [m, h]` and `shared_gate` must be `F32 [m]` or `BF16 [m]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_mlx_down_combine_ext(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    codes: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    bits: usize,
    group_size: usize,
    inter: usize,
    h: usize,
    x: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    shared: Option<(&Tensor, &Tensor)>,
    out: &Tensor,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (
            ctx, pass, codes, scales, biases, bits, group_size, inter, h, x, indices,
            scores, shared, out,
        );
        bail!("moe_mlx_down_combine_ext is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        ensure!(h > 0, "moe_mlx_down_combine_ext: h must be positive");
        let stacked_rows = codes.shape().first().copied().unwrap_or(0);
        ensure!(
            stacked_rows > 0 && stacked_rows.is_multiple_of(h),
            "moe_mlx_down_combine_ext: stacked rows {stacked_rows} not divisible by h={h}"
        );
        validate_affine_layout(
            codes,
            scales,
            biases,
            bits,
            group_size,
            inter,
            stacked_rows,
            "moe_mlx_down_combine_ext",
        )?;
        let (m, top_k) = infer_indices_shape(indices, "moe_mlx_down_combine_ext")?;
        let pairs = m * top_k;
        ensure!(
            scores.dtype() == DType::F32 && scores.numel() == pairs,
            "moe_mlx_down_combine_ext: scores must be F32 [{pairs}]"
        );
        ensure!(
            x.dtype() == DType::BF16 && x.numel() == pairs * inter,
            "moe_mlx_down_combine_ext: x must be BF16 [{pairs}, {inter}]"
        );
        ensure!(
            out.dtype() == DType::BF16 && out.numel() == m * h,
            "moe_mlx_down_combine_ext: out must be BF16 [{m}, {h}]"
        );
        ensure!(
            x.binding().1.is_multiple_of(4),
            "moe_mlx_down_combine_ext: x must be 4-byte aligned"
        );
        let has_shared = if let Some((s_out, s_gate)) = shared {
            ensure!(
                s_out.dtype() == DType::BF16 && s_out.numel() == m * h,
                "moe_mlx_down_combine_ext: shared_out must be BF16 [{m}, {h}]"
            );
            ensure!(
                s_gate.numel() == m,
                "moe_mlx_down_combine_ext: shared_gate must have {m} elements"
            );
            let mode = match s_gate.dtype() {
                DType::F32 => 1usize,
                DType::BF16 => 2usize,
                dt => bail!(
                    "moe_mlx_down_combine_ext: shared_gate must be F32 or BF16, got {dt:?}"
                ),
            };
            ensure_disjoint(s_out, out, "moe_mlx_down_combine_ext shared_out/out")?;
            ensure_disjoint(s_gate, out, "moe_mlx_down_combine_ext shared_gate/out")?;
            mode
        } else {
            0usize
        };
        let (s_out, s_gate) = shared.unwrap_or((x, scores));
        for (t, what) in [
            (codes, "codes"),
            (scales, "scales"),
            (biases, "biases"),
            (x, "x"),
            (indices, "indices"),
            (scores, "scores"),
        ] {
            ensure_disjoint(t, out, &format!("moe_mlx_down_combine_ext {what}/out"))?;
        }

        let name = moe_down_combine_kernel(bits)?;
        let pipeline = ctx.pipeline(name, MOE_SOURCE, MslVersion::V3_1)?;
        let rpr = if inter / 32 <= 16 { 2 } else { 1 };
        let gx = h.div_ceil(GEMV_SUBGROUPS * rpr).min(MAX_WG_COUNT);
        let gy = m.min(MAX_WG_COUNT);
        pass.dispatch_at(
            &pipeline,
            &[
                codes.binding(),
                scales.binding(),
                biases.binding(),
                x.binding(),
                indices.binding(),
                scores.binding(),
                s_out.binding(),
                s_gate.binding(),
                out.binding(),
            ],
            &[
                &u32_bytes(inter),
                &u32_bytes(group_size),
                &u32_bytes(h),
                &u32_bytes(m),
                &u32_bytes(top_k),
                &u32_bytes(has_shared),
            ],
            Grid::Threadgroups {
                groups: (gx, gy, 1),
                threadgroup: (32 * GEMV_SUBGROUPS, 1, 1),
            },
        )
    }
}

/// Grouped affine MLX MoE prefill GEMM on the `16x16x16` BF16 cooperative
/// matrix units (NAX) for `bits ∈ {2, 3, 5, 6}`, `group_size ∈ {32, 64, 128}`,
/// `k % 64 == 0`, and `n_per % 64 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_mlx_grouped_nt_ext(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    tile: MoeTile,
    codes: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    bits: usize,
    group_size: usize,
    k: usize,
    n_per: usize,
    a: &Tensor,
    c: &Tensor,
    blocks: &Tensor,
    block_count: usize,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (
            ctx,
            pass,
            tile,
            codes,
            scales,
            biases,
            bits,
            group_size,
            k,
            n_per,
            a,
            c,
            blocks,
            block_count,
        );
        bail!("gemm_mlx_grouped_nt_ext is implemented on Linux Vulkan only");
    }
    #[cfg(target_os = "linux")]
    {
        ensure!(
            ctx.matrix_units(),
            "gemm_mlx_grouped_nt_ext requires matrix units (AGX3 NAX)"
        );
        let stacked_rows = codes.shape().first().copied().unwrap_or(0);
        ensure!(
            k > 0 && k.is_multiple_of(64),
            "gemm_mlx_grouped_nt_ext: k={k} must be a positive multiple of 64"
        );
        ensure!(
            n_per > 0 && n_per.is_multiple_of(64),
            "gemm_mlx_grouped_nt_ext: n_per={n_per} must be a positive multiple of 64"
        );
        ensure!(
            stacked_rows > 0 && stacked_rows.is_multiple_of(n_per),
            "gemm_mlx_grouped_nt_ext: stacked rows {stacked_rows} not divisible by n_per={n_per}"
        );
        validate_affine_layout(
            codes,
            scales,
            biases,
            bits,
            group_size,
            k,
            stacked_rows,
            "gemm_mlx_grouped_nt_ext",
        )?;
        ensure!(a.dtype() == DType::BF16, "gemm_mlx_grouped_nt_ext: a must be BF16");
        ensure!(c.dtype() == DType::BF16, "gemm_mlx_grouped_nt_ext: c must be BF16");
        ensure!(
            a.numel().is_multiple_of(k),
            "gemm_mlx_grouped_nt_ext: a numel not divisible by k={k}"
        );
        let s = a.numel() / k;
        ensure!(
            c.numel() == s * n_per,
            "gemm_mlx_grouped_nt_ext: c must have {s}*{n_per} elements"
        );
        ensure!(
            blocks.dtype() == DType::U32 && blocks.numel() >= block_count * 4,
            "gemm_mlx_grouped_nt_ext: blocks must be U32 with at least {} elements",
            block_count * 4
        );
        for (t, what) in [
            (codes, "codes"),
            (scales, "scales"),
            (biases, "biases"),
            (a, "a"),
            (blocks, "blocks"),
        ] {
            ensure_disjoint(t, c, &format!("gemm_mlx_grouped_nt_ext {what}/c"))?;
        }
        if block_count == 0 {
            return Ok(());
        }

        let name = grouped_nax_kernel(bits, tile)?;
        let pipeline = ctx.pipeline(name, MOE_SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &pipeline,
            &[
                codes.binding(),
                scales.binding(),
                biases.binding(),
                a.binding(),
                c.binding(),
                blocks.binding(),
            ],
            &[&u32_bytes(k), &u32_bytes(n_per), &u32_bytes(group_size)],
            Grid::Threadgroups {
                groups: (block_count, 1, 1),
                threadgroup: (32 * tile.simdgroups(), 1, 1),
            },
        )
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "../../tests/unit/kernels/mlx_ext.rs"]
mod tests;
