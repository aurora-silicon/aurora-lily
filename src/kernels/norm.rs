//! Normalization kernels: weighted RMSNorm (row-wise) with fp32 reduction.

use anyhow::{Result, ensure};

use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Default threads per row-reduction threadgroup.
const TG: usize = 256;
const RESIDUAL_H: usize = 2048;

const SOURCE: &str = "";

#[cfg(target_os = "linux")]
fn norm_max_tg(ctx: &MetalContext) -> usize {
    let cap = (ctx.max_workgroup_invocations() as usize).min(512);
    // Largest power of two <= cap (at least 32 for one subgroup).
    if cap >= 512 {
        512
    } else if cap >= 256 {
        256
    } else if cap >= 128 {
        128
    } else if cap >= 64 {
        64
    } else {
        32
    }
}

#[cfg(target_os = "linux")]
fn norm_tg(ctx: &MetalContext) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env =
        *ENV.get_or_init(|| match std::env::var("LILY_NORM_TG").ok().as_deref() {
            Some("64") => Some(64),
            Some("128") => Some(128),
            Some("256") => Some(256),
            Some("512") => Some(512),
            _ => None,
        });
    // Hill-climbed on M5 Ultra (80-core G17D, 2026-12-24): TG=512 with vec4
    // beat TG=256 by +27.8% across H=2048..5120 (4/4 interleaved wins).
    let max_tg = norm_max_tg(ctx);
    env.unwrap_or_else(|| if ctx.is_m5_ultra() && max_tg >= 512 { 512 } else { TG })
        .min(max_tg)
}

/// Choose a valid power-of-two threadgroup size (`64..=512`) so the kernel's
/// fixed register cache (`max_iters * elems_per_iter` elements per thread)
/// covers the full row width `h` without truncation.
#[cfg(target_os = "linux")]
fn norm_tg_for_vec(
    ctx: &MetalContext,
    h: usize,
    max_iters: usize,
    elems_per_iter: usize,
) -> usize {
    let max_tg = norm_max_tg(ctx);
    let min_tg = h.div_ceil(max_iters * elems_per_iter).max(32).next_power_of_two();
    norm_tg(ctx).max(min_tg).min(max_tg)
}

#[cfg(target_os = "linux")]
fn norm_h2048_vec() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_NORM_H2048_VEC").ok().as_deref(),
            Some("0") | Some("false") | Some("no")
        )
    })
}

#[cfg(target_os = "linux")]
fn norm_vec4_rmsnorm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_NORM_VEC4").ok().as_deref(),
            Some("0") | Some("false") | Some("no")
        )
    })
}

/// Fuses BF16-rounded `x += b` with `out = rmsnorm(x) * (w_bias + w)`.
/// The normalized result may differ from separate kernels by one BF16 ULP.
#[allow(clippy::too_many_arguments)]
pub fn add_rmsnorm_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    b: &Tensor,
    w: &Tensor,
    out: &Tensor,
    eps: f32,
    w_bias: f32,
) -> Result<()> {
    let h =
        *x.shape().last().ok_or_else(|| anyhow::anyhow!("rmsnorm on 0-d tensor"))?;
    ensure!(h > 0, "rmsnorm requires H > 0");
    let m = x.numel() / h;
    ensure!(m > 0, "rmsnorm requires non-empty input");
    let _ =
        u32::try_from(h).map_err(|_| anyhow::anyhow!("rmsnorm H {h} exceeds u32"))?;
    ensure!(b.numel() == x.numel(), "addend numel mismatch");
    ensure!(w.numel() == h, "weight numel {} != H {h}", w.numel());
    ensure!(out.numel() == x.numel(), "output numel mismatch");
    for t in [x, b, w, out] {
        ensure!(t.dtype() == DType::BF16, "rmsnorm expects BF16, got {:?}", t.dtype());
    }
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint(x, out, "add_rmsnorm_bf16 x/out")?;
        crate::kernels::ensure_disjoint(b, out, "add_rmsnorm_bf16 b/out")?;
        crate::kernels::ensure_disjoint(w, out, "add_rmsnorm_bf16 w/out")?;
    }
    #[cfg(target_os = "linux")]
    {
        let aligned4 = x.binding().1.is_multiple_of(4)
            && b.binding().1.is_multiple_of(4)
            && w.binding().1.is_multiple_of(4)
            && out.binding().1.is_multiple_of(4);
        if h == RESIDUAL_H && (!norm_h2048_vec() || !aligned4) {
            let pipeline =
                ctx.pipeline("add_rmsnorm_bf16", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), b.binding(), w.binding(), out.binding()],
                &[&eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
            );
        }
        if aligned4 && h == 2560 && norm_tg(ctx) == TG {
            let pipeline =
                ctx.pipeline("add_rmsnorm_bf16_h2560", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), b.binding(), w.binding(), out.binding()],
                &[&eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
            );
        }
        if aligned4 && h == 5120 && norm_tg(ctx) == TG {
            let pipeline =
                ctx.pipeline("add_rmsnorm_bf16_h5120", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), b.binding(), w.binding(), out.binding()],
                &[&eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
            );
        }
        if aligned4 && h.is_multiple_of(4) && (1024..=8192).contains(&h) {
            let tg = norm_tg_for_vec(ctx, h, 8, 4);
            let pipeline =
                ctx.pipeline("add_rmsnorm_bf16_vec4", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), b.binding(), w.binding(), out.binding()],
                &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (tg, 1, 1) },
            );
        }
        if aligned4 && h.is_multiple_of(2) && h <= 4096 {
            let tg = norm_tg_for_vec(ctx, h, 8, 2);
            let pipeline =
                ctx.pipeline("add_rmsnorm_bf16_vec2", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), b.binding(), w.binding(), out.binding()],
                &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (tg, 1, 1) },
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    if h == RESIDUAL_H {
        let pipeline = ctx.pipeline("add_rmsnorm_bf16", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[x.binding(), b.binding(), w.binding(), out.binding()],
            &[&eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
            Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
        );
    }
    let pipeline = ctx.pipeline("add_rmsnorm_bf16_any", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), b.binding(), w.binding(), out.binding()],
        &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// RMSNorm over the last dimension with gain `w_bias + w`.
pub fn rmsnorm_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    out: &Tensor,
    eps: f32,
    w_bias: f32,
) -> Result<()> {
    let h =
        *x.shape().last().ok_or_else(|| anyhow::anyhow!("rmsnorm on 0-d tensor"))?;
    let m = x.numel() / h;
    ensure!(w.numel() == h, "weight numel {} != H {h}", w.numel());
    ensure!(out.numel() == x.numel(), "output numel mismatch");
    for t in [x, w, out] {
        ensure!(t.dtype() == DType::BF16, "rmsnorm expects BF16, got {:?}", t.dtype());
    }
    #[cfg(target_os = "linux")]
    if h == 128 || h == 256 {
        let name = if h == 128 { "rmsnorm_bf16_sg128" } else { "rmsnorm_bf16_sg256" };
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[x.binding(), w.binding(), out.binding()],
            &[&u32_bytes(m), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
            Grid::Threadgroups {
                groups: (m.div_ceil(4), 1, 1),
                threadgroup: (128, 1, 1),
            },
        );
    }
    #[cfg(target_os = "linux")]
    if m > 0
        && h > 0
        && x.binding().1.is_multiple_of(4)
        && w.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        if norm_vec4_rmsnorm() && h.is_multiple_of(4) && (1024..=8192).contains(&h) {
            let tg = norm_tg_for_vec(ctx, h, 8, 4);
            let pipeline =
                ctx.pipeline("rmsnorm_bf16_vec4", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), w.binding(), out.binding()],
                &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (tg, 1, 1) },
            );
        }
        if h.is_multiple_of(2) && h <= 8192 {
            let tg = norm_tg_for_vec(ctx, h, 16, 2);
            let pipeline =
                ctx.pipeline("rmsnorm_bf16_vec2", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), w.binding(), out.binding()],
                &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (tg, 1, 1) },
            );
        }
    }
    let pipeline = ctx.pipeline("rmsnorm_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), w.binding(), out.binding()],
        &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// LayerNorm over the last dimension with weight and bias, statistics in
/// f32 (two-pass): `out = (x - mean) / sqrt(var + eps) * w + b`.
pub fn layernorm_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    out: &Tensor,
    eps: f32,
) -> Result<()> {
    let h =
        *x.shape().last().ok_or_else(|| anyhow::anyhow!("layernorm on 0-d tensor"))?;
    let m = x.numel() / h;
    ensure!(w.numel() == h, "weight numel {} != H {h}", w.numel());
    ensure!(b.numel() == h, "bias numel {} != H {h}", b.numel());
    ensure!(out.numel() == x.numel(), "output numel mismatch");
    for t in [x, w, b, out] {
        ensure!(
            t.dtype() == DType::BF16,
            "layernorm expects BF16, got {:?}",
            t.dtype()
        );
    }
    let pipeline = ctx.pipeline("layernorm_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), w.binding(), b.binding(), out.binding()],
        &[&u32_bytes(h), &eps.to_ne_bytes()],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/norm.rs"]
mod tests;
