//! BF16 matrix multiplication over row-major `[out, in]` weights.

use std::sync::OnceLock;

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::qwen_gguf::QWeight;
use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = include_str!("metal/gemm.metal");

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

#[cfg(target_os = "linux")]
fn use_shb_gemm() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LILY_GEMM_SHB").is_none_or(|v| v != "0"))
}

#[cfg(target_os = "linux")]
fn use_sk_gemm() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LILY_GEMM_SK").is_none_or(|v| v != "0"))
}

/// Dispatch helper for BF16 `C = A B^T` over raw buffer bindings, routing
/// large matrix-unit prefill GEMMs to the shared-B 256x64 / 128x64 tiles and
/// narrow projections (N <= 256) to intra-threadgroup split-K tiles.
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
) -> Result<()> {
    #[cfg(target_os = "linux")]
    if ctx.matrix_units()
        && use_sk_gemm()
        && k.is_multiple_of(64)
        && a_bind.1.is_multiple_of(4)
        && b_bind.1.is_multiple_of(4)
        && m >= 16
        && n <= 256
    {
        let pick = if n <= 16 {
            Some(("gemm_bf16_nt_nax_sk16", 16usize, 256usize))
        } else if n <= 32 {
            Some(("gemm_bf16_nt_nax_sk32", 32usize, 128usize))
        } else if m <= 1024 && k >= 1024 {
            Some(("gemm_bf16_nt_nax_sk64", 64usize, 128usize))
        } else {
            None
        };
        if let Some((name, n_tile, tg)) = pick {
            let pipeline = ctx.pipeline(name, SOURCE, nax_version(ctx)?)?;
            return pass.dispatch_at(
                &pipeline,
                &[a_bind, b_bind, c_bind],
                &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
                Grid::Threadgroups {
                    groups: (n.div_ceil(n_tile), m.div_ceil(16), 1),
                    threadgroup: (tg, 1, 1),
                },
            );
        }
    }
    #[cfg(target_os = "linux")]
    if ctx.matrix_units()
        && use_shb_gemm()
        && k.is_multiple_of(64)
        && a_bind.1.is_multiple_of(4)
        && b_bind.1.is_multiple_of(4)
        && c_bind.1.is_multiple_of(4)
        && ((m >= 128 && n >= 512) || (m > 1024 && n >= 128))
    {
        let (name, m_tile, tg) = if m >= 256 && n >= 1024 {
            ("gemm_bf16_nt_nax_shb", 256, 256)
        } else {
            ("gemm_bf16_nt_nax_shb4", 128, 128)
        };
        let pipeline = ctx.pipeline(name, SOURCE, nax_version(ctx)?)?;
        return pass.dispatch_at(
            &pipeline,
            &[a_bind, b_bind, c_bind],
            &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
            Grid::Threadgroups {
                groups: (n.div_ceil(64), m.div_ceil(m_tile), 1),
                threadgroup: (tg, 1, 1),
            },
        );
    }
    let (pipeline, tg, m_tile) = if cfg!(target_os = "linux") && !ctx.matrix_units() {
        (ctx.pipeline("gemm_bf16_nt_scalar", SOURCE, MslVersion::V3_1)?, 256, 64)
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

pub fn gemm_bf16_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
) -> Result<()> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.shape()[0];
    ensure!(b.shape() == [n, k], "B shape {:?} != [{n}, {k}]", b.shape());
    // Output shape is arbitrary but must contain M*N contiguous elements.
    ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
    dispatch_bf16_nt(ctx, pass, a.binding(), b.binding(), c.binding(), m, n, k)
}

/// [`gemm_bf16_nt`] reading a contiguous row-major BF16 [`QWeight`] directly
/// without staging through a dequantization buffer.
pub fn gemm_bf16_nt_raw(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &QWeight,
    c: &Tensor,
) -> Result<()> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.rows;
    ensure!(a.dtype() == DType::BF16, "A dtype {:?} != BF16", a.dtype());
    ensure!(c.dtype() == DType::BF16, "C dtype {:?} != BF16", c.dtype());
    ensure!(b.ty == GgmlType::Bf16, "B ggml type {:?} != Bf16", b.ty);
    ensure!(b.cols == k, "B cols {} != K {k}", b.cols);
    ensure!(
        b.row_bytes == k * 2,
        "B row_bytes {} != contiguous BF16 {}",
        b.row_bytes,
        k * 2
    );
    ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
    dispatch_bf16_nt(ctx, pass, a.binding(), b.t.binding(), c.binding(), m, n, k)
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
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.shape()[0];
    ensure!(b.shape() == [n, k], "B shape {:?} != [{n}, {k}]", b.shape());
    ensure!(bias.numel() == n, "bias numel {} != N {n}", bias.numel());
    ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
    let (pipeline, tg) = if cfg!(target_os = "linux") && !ctx.matrix_units() {
        (ctx.pipeline("gemm_bf16_nt_bias_scalar", SOURCE, MslVersion::V3_1)?, 256)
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
