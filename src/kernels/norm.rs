//! Normalization kernels: weighted RMSNorm (row-wise) with fp32 reduction.

use anyhow::{Result, ensure};

use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Threads per row-reduction threadgroup.
const TG: usize = 256;
const RESIDUAL_H: usize = 2048;

const SOURCE: &str = "";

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
    if h == RESIDUAL_H {
        let pipeline = ctx.pipeline("add_rmsnorm_bf16", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[x.binding(), b.binding(), w.binding(), out.binding()],
            &[&eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
            Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
        );
    }
    #[cfg(target_os = "linux")]
    {
        let aligned4 = x.binding().1.is_multiple_of(4)
            && b.binding().1.is_multiple_of(4)
            && w.binding().1.is_multiple_of(4)
            && out.binding().1.is_multiple_of(4);
        if aligned4 && h == 2560 {
            let pipeline =
                ctx.pipeline("add_rmsnorm_bf16_h2560", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), b.binding(), w.binding(), out.binding()],
                &[&eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
            );
        }
        if aligned4 && h == 5120 {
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
            let pipeline =
                ctx.pipeline("add_rmsnorm_bf16_vec4", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), b.binding(), w.binding(), out.binding()],
                &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
            );
        }
        if aligned4 && h.is_multiple_of(2) && h <= 4096 {
            let pipeline =
                ctx.pipeline("add_rmsnorm_bf16_vec2", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[x.binding(), b.binding(), w.binding(), out.binding()],
                &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
            );
        }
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
        && h.is_multiple_of(2)
        && h <= 8192
        && x.binding().1.is_multiple_of(4)
        && w.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        let pipeline = ctx.pipeline("rmsnorm_bf16_vec2", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[x.binding(), w.binding(), out.binding()],
            &[&u32_bytes(h), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
            Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (TG, 1, 1) },
        );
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
