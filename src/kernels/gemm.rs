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

/// Workgroup shared-memory footprint (bytes) of `gemm_bf16_nt_nax_shb` and
/// `gemm_bf16_nt_nax_shb4` (`2 * 64 * 8` `uvec4`s = 16 KiB).
#[cfg(target_os = "linux")]
const SHB_SHARED_BYTES: usize = 16_384;

/// Minimum `shb4` (`128x64`) workgroup count on 80-core M5 Ultra (`G17D`)
/// before shared-B reuse beats the 64x64 spill-free `r16` kernel (measured
/// 2026-12-25 across 69 shapes on `ewb-m5u`: at `< 256` WGs, e.g.
/// `768x2048x2048` = 192 WGs or `512x2048x2048` = 128 WGs, `r16` stays faster
/// because `shb4` halves grid parallelism; at `>= 256` WGs with
/// `M >= 512, N >= 512, K >= 512`, `shb4` wins every shape up to 100.7 TFLOP/s
/// at `4096x2048x12288`, +5% to +29% over `r16`).
#[cfg(target_os = "linux")]
const M5U_SHB4_MIN_WGS: usize = 256;

/// Explicit BF16 prefill GEMM kernel override (`LILY_BF16_GEMM`).
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bf16GemmOverride {
    Auto,
    Shb4,
    Shb,
    R16,
    Nax,
}

#[cfg(target_os = "linux")]
impl Bf16GemmOverride {
    fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some("shb4") | Some("SHB4") => Self::Shb4,
            Some("shb") | Some("SHB") => Self::Shb,
            Some("r16") | Some("R16") => Self::R16,
            Some("nax") | Some("NAX") => Self::Nax,
            _ => Self::Auto,
        }
    }

    fn from_env() -> Self {
        static OVERRIDE: OnceLock<Bf16GemmOverride> = OnceLock::new();
        *OVERRIDE.get_or_init(|| {
            let val = std::env::var("LILY_BF16_GEMM").ok();
            Self::parse(val.as_deref())
        })
    }
}

/// Shared-B prefill GEMM override (`LILY_GEMM_SHB=1` forces shared-B on all
/// matrix-unit GPUs; `LILY_GEMM_SHB=0` disables the M5 Ultra `shb4` default).
/// On M5 Max (`G17C`, 2026-12-05), zero-barrier `r16` beats shared-B across
/// Qwen4 prefill shapes; on 80-core M5 Ultra (`G17D`, 2026-12-25), `shb4`
/// (`128x64`) beats `r16` on large saturated shapes (`m5u_shb4_shape`).
#[cfg(target_os = "linux")]
fn shb_gemm_env() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| std::env::var_os("LILY_GEMM_SHB").map(|v| v == "1"))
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

/// Whether `(m, n, k)` lies in the large-shape regime where `gemm_bf16_nt_nax_shb4`
/// beats `gemm_bf16_nt_nax_r16` on 80-core M5 Ultra (`G17D`).
#[cfg(target_os = "linux")]
fn m5u_shb4_shape(m: usize, n: usize, k: usize) -> bool {
    if k < 512 || n < 512 {
        return false;
    }
    // Large-vocab `lm_head` (`N >= 32768`) saturates 80 cores by `M >= 256`
    // (`256x2048x248320`: 96.1 vs 87.3 TFLOP/s, +10.0%); ordinary projections
    // keep `r16` at `M <= 256` and switch to `shb4` at `M >= 512` once the
    // `128x64` grid has at least 256 workgroups (~3.2 WGs/core on G17D).
    let wgs = m.div_ceil(128).saturating_mul(n.div_ceil(64));
    (m >= 512 && wgs >= M5U_SHB4_MIN_WGS) || (m >= 256 && n >= 32_768)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn select_prefill_nax_kernel_with(
    matrix_units: bool,
    is_m5_ultra: bool,
    max_wg_invocations: usize,
    max_wg_shared: usize,
    a_off: usize,
    b_off: usize,
    c_off: usize,
    m: usize,
    n: usize,
    k: usize,
    bf16_override: Bf16GemmOverride,
    shb_env: Option<bool>,
    use_r16: bool,
    use_sk: bool,
) -> Option<(&'static str, usize, usize, usize)> {
    if !matrix_units
        || !k.is_multiple_of(64)
        || !a_off.is_multiple_of(4)
        || !b_off.is_multiple_of(4)
    {
        return None;
    }
    let k8 = k / 8;
    let idx32_ok = m.checked_mul(k8).is_some_and(|v| v <= u32::MAX as usize)
        && n.checked_mul(k8).is_some_and(|v| v <= u32::MAX as usize);
    let can_shb4 = c_off.is_multiple_of(4)
        && idx32_ok
        && max_wg_invocations >= 128
        && max_wg_shared >= SHB_SHARED_BYTES;
    let can_shb = c_off.is_multiple_of(4)
        && idx32_ok
        && max_wg_invocations >= 256
        && max_wg_shared >= SHB_SHARED_BYTES;
    let can_r16 = m >= 32
        && n.is_multiple_of(64)
        && c_off.is_multiple_of(4)
        && idx32_ok
        && max_wg_invocations >= 128;

    match bf16_override {
        Bf16GemmOverride::Nax => return None,
        Bf16GemmOverride::Shb4 => {
            return can_shb4.then_some(("gemm_bf16_nt_nax_shb4", 128, 64, 128));
        }
        Bf16GemmOverride::Shb => {
            return can_shb.then_some(("gemm_bf16_nt_nax_shb", 256, 64, 256));
        }
        Bf16GemmOverride::R16 => {
            return can_r16.then_some(("gemm_bf16_nt_nax_r16", 64, 64, 128));
        }
        Bf16GemmOverride::Auto => {}
    }

    if use_sk && idx32_ok && m >= 16 && n <= 256 {
        if n <= 16 && max_wg_invocations >= 256 {
            return Some(("gemm_bf16_nt_nax_sk16", 16, 16, 256));
        } else if n > 16 && n <= 32 && max_wg_invocations >= 128 {
            return Some(("gemm_bf16_nt_nax_sk32", 16, 32, 128));
        } else if n > 32 && m <= 1024 && k >= 1024 && max_wg_invocations >= 128 {
            return Some(("gemm_bf16_nt_nax_sk64", 16, 64, 128));
        }
    }
    if shb_env == Some(true) && ((m >= 128 && n >= 512) || (m > 1024 && n >= 128)) {
        if m >= 256 && n >= 1024 && can_shb {
            return Some(("gemm_bf16_nt_nax_shb", 256, 64, 256));
        } else if can_shb4 {
            return Some(("gemm_bf16_nt_nax_shb4", 128, 64, 128));
        }
    }
    if shb_env != Some(false) && is_m5_ultra && can_shb4 && m5u_shb4_shape(m, n, k) {
        return Some(("gemm_bf16_nt_nax_shb4", 128, 64, 128));
    }
    if use_r16 && can_r16 {
        return Some(("gemm_bf16_nt_nax_r16", 64, 64, 128));
    }
    None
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
    select_prefill_nax_kernel_with(
        ctx.matrix_units(),
        ctx.is_m5_ultra(),
        ctx.max_workgroup_invocations(),
        ctx.max_workgroup_shared_memory(),
        a_off,
        b_off,
        c_off,
        m,
        n,
        k,
        Bf16GemmOverride::from_env(),
        shb_gemm_env(),
        use_r16_gemm(),
        use_sk_gemm(),
    )
}

/// Dispatch helper for BF16 `C = A B^T` over raw buffer bindings. When
/// `allow_regroup` is true (explicit prefill opt-in), matrix-unit GPUs route
/// narrow shapes (`N <= 256`) to intra-threadgroup split-K tiles, large
/// saturated shapes on M5 Ultra (or opt-in `LILY_GEMM_SHB=1` /
/// `LILY_BF16_GEMM=shb4|shb`) to shared-B 128x64 / 256x64 tiles, and
/// remaining tile-exact shapes (`M >= 32`, `N % 64 == 0`, `K % 64 == 0`) to
/// the spill-free 16-row subgroup kernel (`gemm_bf16_nt_nax_r16`); when false,
/// generic callers keep the position-invariant kernel.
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

/// Prefill-optimized [`gemm_bf16_nt`] that routes tile-exact shapes to the
/// spill-free 16-row subgroup kernel (`r16`, bit-identical to
/// [`gemm_bf16_nt`]), narrow shapes to split-K (`sk16`/`sk32`/`sk64`), and
/// large saturated M5 Ultra shapes (or opt-in `LILY_GEMM_SHB=1` /
/// `LILY_BF16_GEMM`) to shared-B (`shb4`/`shb`) on Linux. Each kernel
/// accumulates in FP32 and rounds once to BF16; split-K and shared-B may
/// regroup K differently from [`gemm_bf16_nt`].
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
