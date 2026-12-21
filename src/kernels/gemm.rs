//! BF16 matrix multiplication over row-major `[out, in]` weights.

use std::sync::OnceLock;

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::qwen_gguf::QWeight;
use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// Threads of a threadgroup, which computes a 64x64 tile of C. Metal's
/// kernel runs one `matmul2d` on four simdgroups. The Vulkan kernel's
/// subgroups each hold a 32x64 tile of their own (`vulkan/gemm.comp`): two
/// cover the tile, and share nothing.
#[cfg(not(target_os = "linux"))]
const TILE_THREADS: usize = 128;
#[cfg(target_os = "linux")]
const TILE_THREADS: usize = 64;

fn nax_version(ctx: &MetalContext) -> Result<MslVersion> {
    static VERSION: OnceLock<Result<Option<MslVersion>, String>> = OnceLock::new();
    let resolved = VERSION.get_or_init(|| {
        let probe = |v: MslVersion| ctx.pipeline("gemm_bf16_nt_nax", SOURCE, v).is_ok();
        Ok([MslVersion::V4_0, MslVersion::V4_1].into_iter().find(|v| probe(*v)))
    });
    resolved.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?.ok_or_else(|| {
        anyhow::anyhow!("the NAX GEMM compiles at no supported language version")
    })
}

/// Shared-B prefill GEMM variants (`gemm_bf16_nt_nax_shb` / `shb4`).
/// `LILY_GEMM_SHB=1` forces them for every eligible shape, `=0` disables
/// them; by default they are used only where the ABBA interleaved timings
/// on M5 Max (25 rounds, `gemm_prefill_abba_timing`) put them ahead of the
/// 16-row `gemm_bf16_nt_nax_r16` kernel: wide outputs with deep K
/// (`N >= 6144 && K >= 2048`, or `K >= 4096`), where sharing one staged B
/// tile across subgroups outweighs the barrier. Everywhere else `r16`
/// wins (e.g. 45.1 vs 37.4 TFLOP/s at 2048x2048x2048, 49.9 vs 42.2 at
/// 4096x2048x2048, min over 25 rounds).
#[cfg(target_os = "linux")]
fn use_shb_gemm() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LILY_GEMM_SHB").is_some_and(|v| v == "1"))
}

/// Whether shared-B is disabled outright (`LILY_GEMM_SHB=0`).
#[cfg(target_os = "linux")]
fn shb_gemm_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("LILY_GEMM_SHB").is_some_and(|v| v == "0"))
}

/// The 16-row subgroup prefill kernel (`gemm_bf16_nt_nax_r16`), on by
/// default for tile-exact shapes; `LILY_GEMM_R16=0` keeps the shipped
/// 32-row kernel for A/B. It accumulates in the same MAT_K64 grouping, so
/// its outputs are bit-identical to `gemm_bf16_nt_nax`.
#[cfg(target_os = "linux")]
fn use_r16_gemm() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LILY_GEMM_R16").is_none_or(|v| v != "0"))
}

#[cfg(target_os = "linux")]
fn use_sk_gemm() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LILY_GEMM_SK").is_none_or(|v| v != "0"))
}

#[cfg(target_os = "linux")]
fn select_prefill_nax_kernel(
    ctx: &MetalContext,
    a_off: usize,
    b_off: usize,
    c_off: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Option<(&'static str, usize, usize, usize)> {
    if !ctx.matrix_units()
        || !k.is_multiple_of(64)
        || !a_off.is_multiple_of(4)
        || !b_off.is_multiple_of(4)
    {
        return None;
    }
    if use_sk_gemm() && m >= 16 && n <= 256 {
        if n <= 16 {
            return Some(("gemm_bf16_nt_nax_sk16", 16, 16, 256));
        } else if n <= 32 {
            return Some(("gemm_bf16_nt_nax_sk32", 16, 32, 128));
        } else if m <= 1024 && k >= 1024 {
            return Some(("gemm_bf16_nt_nax_sk64", 16, 64, 128));
        }
    }
    if !shb_gemm_disabled()
        && c_off.is_multiple_of(4)
        && ((m >= 128 && n >= 512) || (m > 1024 && n >= 128))
        && (use_shb_gemm() || (n >= 6144 && k >= 2048) || k >= 4096)
    {
        if m >= 256 && n >= 1024 {
            return Some(("gemm_bf16_nt_nax_shb", 256, 64, 256));
        } else {
            return Some(("gemm_bf16_nt_nax_shb4", 128, 64, 128));
        }
    }
    if use_r16_gemm() && m >= 32 && n.is_multiple_of(64) && c_off.is_multiple_of(4) {
        return Some(("gemm_bf16_nt_nax_r16", 64, 64, 128));
    }
    None
}

/// Dispatch helper for BF16 `C = A B^T` over raw buffer bindings. When
/// `allow_regroup` is true (explicit prefill opt-in), matrix-unit GPUs route
/// large shapes to shared-B 256x64 / 128x64 tiles and narrow shapes (N <= 256)
/// to intra-threadgroup split-K tiles; when false, generic callers keep the
/// position-invariant kernel.
#[allow(clippy::too_many_arguments)]
fn dispatch_bf16_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a_bind: (&crate::metal::GpuBuffer, usize),
    b_bind: (&crate::metal::GpuBuffer, usize),
    c_bind: (&crate::metal::GpuBuffer, usize),
    m: usize,
    n: usize,
    k: usize,
    allow_regroup: bool,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    if allow_regroup
        && let Some((name, m_tile, n_tile, tg)) =
            select_prefill_nax_kernel(ctx, a_bind.1, b_bind.1, c_bind.1, m, n, k)
    {
        let pipeline = ctx.pipeline(name, SOURCE, nax_version(ctx)?)?;
        return pass.dispatch_at(
            &pipeline,
            &[a_bind, b_bind, c_bind],
            &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
            Grid::Threadgroups {
                groups: (n.div_ceil(n_tile), m.div_ceil(m_tile), 1),
                threadgroup: (tg, 1, 1),
            },
        );
    }
    let _ = allow_regroup;
    #[cfg(target_os = "linux")]
    if ctx.matrix_units()
        && m <= 16
        && k.is_multiple_of(64)
        && a_bind.1.is_multiple_of(4)
        && b_bind.1.is_multiple_of(4)
    {
        let pipeline =
            ctx.pipeline("gemm_bf16_nt_nax_m16", SOURCE, nax_version(ctx)?)?;
        return pass.dispatch_at(
            &pipeline,
            &[a_bind, b_bind, c_bind],
            &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
            Grid::Threadgroups {
                groups: (n.div_ceil(32), 1, 1),
                threadgroup: (32, 1, 1),
            },
        );
    }
    let (pipeline, tg, m_tile) = if cfg!(target_os = "linux") && !ctx.matrix_units() {
        if ctx.matrix8_bf16() {
            (ctx.pipeline("gemm_bf16_nt_m8", SOURCE, MslVersion::V3_1)?, 128, 64)
        } else {
            (ctx.pipeline("gemm_bf16_nt_scalar", SOURCE, MslVersion::V3_1)?, 256, 64)
        }
    } else {
        (ctx.pipeline("gemm_bf16_nt_nax", SOURCE, nax_version(ctx)?)?, TILE_THREADS, 64)
    };
    pass.dispatch_at(
        &pipeline,
        &[a_bind, b_bind, c_bind],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
        Grid::Threadgroups {
            groups: (n.div_ceil(64), m.div_ceil(m_tile), 1),
            threadgroup: (tg, 1, 1),
        },
    )
}

fn validate_tensor_gemm(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
) -> Result<(usize, usize, usize)> {
    ensure!(a.shape().len() == 2, "A rank {} != 2", a.shape().len());
    ensure!(b.shape().len() == 2, "B rank {} != 2", b.shape().len());
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.shape()[0];
    ensure!(m > 0 && n > 0 && k > 0, "empty GEMM {m}x{k}x{n}");
    ensure!(b.shape() == [n, k], "B shape {:?} != [{n}, {k}]", b.shape());
    ensure!(a.dtype() == DType::BF16, "A dtype {:?} != BF16", a.dtype());
    ensure!(b.dtype() == DType::BF16, "B dtype {:?} != BF16", b.dtype());
    ensure!(c.dtype() == DType::BF16, "C dtype {:?} != BF16", c.dtype());
    // Output shape is arbitrary but must contain M*N contiguous elements.
    let expected_c =
        m.checked_mul(n).ok_or_else(|| anyhow::anyhow!("C numel overflow {m}x{n}"))?;
    ensure!(c.numel() == expected_c, "C numel {} != {m}x{n}", c.numel());
    Ok((m, n, k))
}

/// Position-invariant BF16 `C = A B^T`: each output row depends only on its
/// row of `A` and on `B`, never on `M`, `N`, or tile placement.
pub fn gemm_bf16_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
) -> Result<()> {
    let (m, n, k) = validate_tensor_gemm(a, b, c)?;
    dispatch_bf16_nt(ctx, pass, a.binding(), b.binding(), c.binding(), m, n, k, false)
}

/// Prefill-optimized [`gemm_bf16_nt`] that opts into shared-B (`shb`/`shb4`)
/// and split-K (`sk16`/`sk32`/`sk64`) matrix-unit tiles on Linux. Each kernel
/// accumulates in FP32 and rounds once to BF16, but may regroup K differently
/// from [`gemm_bf16_nt`].
pub fn gemm_bf16_nt_prefill(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
) -> Result<()> {
    let (m, n, k) = validate_tensor_gemm(a, b, c)?;
    dispatch_bf16_nt(ctx, pass, a.binding(), b.binding(), c.binding(), m, n, k, true)
}

/// Prefill-optimized [`gemm_bf16_nt_prefill`] reading a contiguous row-major
/// BF16 [`QWeight`] directly without staging through a dequantization buffer.
pub fn gemm_bf16_nt_raw(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &QWeight,
    c: &Tensor,
) -> Result<()> {
    ensure!(a.shape().len() == 2, "A rank {} != 2", a.shape().len());
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.rows;
    ensure!(m > 0 && n > 0 && k > 0, "empty raw GEMM {m}x{k}x{n}");
    ensure!(a.dtype() == DType::BF16, "A dtype {:?} != BF16", a.dtype());
    ensure!(c.dtype() == DType::BF16, "C dtype {:?} != BF16", c.dtype());
    ensure!(b.ty == GgmlType::Bf16, "B ggml type {:?} != Bf16", b.ty);
    ensure!(b.cols == k, "B cols {} != K {k}", b.cols);
    let expected_row_bytes = k
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("B row_bytes overflow for K={k}"))?;
    ensure!(
        b.row_bytes == expected_row_bytes,
        "B row_bytes {} != contiguous BF16 {expected_row_bytes}",
        b.row_bytes
    );
    let expected_b_bytes = n
        .checked_mul(b.row_bytes)
        .ok_or_else(|| anyhow::anyhow!("B byte size overflow {n}x{}", b.row_bytes))?;
    ensure!(
        b.t.byte_len() >= expected_b_bytes,
        "B backing buffer {} < {expected_b_bytes}",
        b.t.byte_len()
    );
    let expected_c =
        m.checked_mul(n).ok_or_else(|| anyhow::anyhow!("C numel overflow {m}x{n}"))?;
    ensure!(c.numel() == expected_c, "C numel {} != {m}x{n}", c.numel());
    dispatch_bf16_nt(ctx, pass, a.binding(), b.t.binding(), c.binding(), m, n, k, true)
}

/// [`gemm_bf16_nt`] with a bias epilogue: `C = bf16(A B^T + bias)`, rounded
/// once (a Linear layer's output).
pub fn gemm_bf16_nt_bias(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    c: &Tensor,
) -> Result<()> {
    let (m, n, k) = validate_tensor_gemm(a, b, c)?;
    ensure!(bias.numel() == n, "bias numel {} != N {n}", bias.numel());
    let (pipeline, tg) = if cfg!(target_os = "linux") && !ctx.matrix_units() {
        if ctx.matrix8_bf16() {
            (ctx.pipeline("gemm_bf16_nt_bias_m8", SOURCE, MslVersion::V3_1)?, 128)
        } else {
            (ctx.pipeline("gemm_bf16_nt_bias_scalar", SOURCE, MslVersion::V3_1)?, 256)
        }
    } else {
        (
            ctx.pipeline("gemm_bf16_nt_bias_nax", SOURCE, nax_version(ctx)?)?,
            TILE_THREADS,
        )
    };
    pass.dispatch_at(
        &pipeline,
        &[a.binding(), b.binding(), c.binding(), bias.binding()],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
        Grid::Threadgroups {
            groups: (n.div_ceil(64), m.div_ceil(64), 1),
            threadgroup: (tg, 1, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/gemm.rs"]
mod tests;
