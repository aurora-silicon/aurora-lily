//! Per-Layer (n-gram) Embedding kernels: quantized table gather (ids come
//! from the host-side hasher in `qwen4exp::ngram`),
//! the per-stream gate, and the dilated causal conv that closes the module.

use anyhow::{Result, ensure};

use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

const SOURCE: &str = include_str!("metal/ple.metal");
const TG: usize = 256;
/// Largest conv context `(kernel - 1) * dilation` the register window holds.
pub const PLE_MAX_CONTEXT: usize = 16;

/// `out[m, j*K..]` = dequantized table row `ids[m, j]` (affine `bits ∈ {2, 3, 4, 5, 6, 8}`,
/// any group size dividing the row width).
pub fn ple_gather_quant(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QuantWeights,
    ids: &Tensor,
    heads: usize,
    out: &Tensor,
) -> Result<()> {
    let k = table.in_features();
    ensure!(
        ids.dtype() == DType::U32 && ids.numel().is_multiple_of(heads),
        "ids must be U32 [M, heads]"
    );
    let m = ids.numel() / heads;
    ensure!(
        out.numel() == m * heads * k && out.dtype() == DType::BF16,
        "out must be BF16 [M, heads*K]"
    );
    ensure!(
        matches!(table.bits, 2 | 3 | 4 | 5 | 6 | 8),
        "n-gram table gather supports 2/3/4/5/6/8 bits, got {}",
        table.bits
    );
    ensure!(
        k > 0
            && (k * table.bits).is_multiple_of(32)
            && k.is_multiple_of(table.group_size),
        "row width {k} / group {} not valid for {}-bit gather",
        table.group_size,
        table.bits
    );
    match table.bits {
        4 | 8 => {
            let per_word = 32 / table.bits;
            ensure!(
                k.is_multiple_of(per_word) && table.group_size.is_multiple_of(per_word),
                "row width {k} / group {} not word-packable for {}-bit gather",
                table.group_size,
                table.bits
            );
            let fn_name = if table.bits == 4 {
                "ple_gather_q4_bf16"
            } else {
                "ple_gather_q8_bf16"
            };
            let words = k / per_word;
            let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[
                    table.codes.binding(),
                    table.scales.binding(),
                    table.biases.binding(),
                    ids.binding(),
                    out.binding(),
                ],
                &[&u32_bytes(k), &u32_bytes(table.group_size), &u32_bytes(heads)],
                Grid::Threads {
                    grid: (words, heads, m),
                    threadgroup: (words.min(TG), 1, 1),
                },
            )
        }
        bits => {
            let pipeline =
                ctx.pipeline("ple_gather_qbits_bf16", SOURCE, MslVersion::V3_1)?;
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
                    &u32_bytes(k),
                    &u32_bytes(table.group_size),
                    &u32_bytes(heads),
                    &u32_bytes(bits),
                ],
                Grid::Threads { grid: (k, heads, m), threadgroup: (k.min(TG), 1, 1) },
            )
        }
    }
}

/// `out[m, j*K..]` = dequantized table row `ids[m, j]` (Q4, any group size
/// dividing the row width).
pub fn ple_gather_q4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QuantWeights,
    ids: &Tensor,
    heads: usize,
    out: &Tensor,
) -> Result<()> {
    ensure!(table.bits == 4, "n-gram table gather is 4-bit only");
    ple_gather_quant(ctx, pass, table, ids, heads, out)
}

/// `gated[r, g*h+i] = sigmoid(signed_sqrt(<key_g, query_g> / sqrt(h))) * value[r, i]`.
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_value_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    key: &Tensor,
    query: &Tensor,
    value: &Tensor,
    gated: &Tensor,
    h: usize,
    groups: usize,
) -> Result<()> {
    let wide = groups * h;
    ensure!(
        key.numel().is_multiple_of(wide) && key.numel() > 0,
        "key must be [rows, G*H]"
    );
    let rows = key.numel() / wide;
    for (name, t, len) in [
        ("key", key, rows * wide),
        ("query", query, rows * wide),
        ("value", value, rows * h),
        ("gated", gated, rows * wide),
    ] {
        ensure!(
            t.numel() == len && t.dtype() == DType::BF16,
            "{name} must be BF16 [{len}]"
        );
    }
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    let pipeline = ctx.pipeline("ple_gate_value_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[key.binding(), query.binding(), value.binding(), gated.binding()],
        &[&u32_bytes(h), &u32_bytes(groups), &inv_sqrt_h.to_ne_bytes()],
        Grid::Threadgroups { groups: (rows * groups, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

fn check_conv(w: &Tensor, c: usize, dilation: usize) -> Result<usize> {
    ensure!(
        w.numel().is_multiple_of(c) && w.dtype() == DType::BF16,
        "conv weight must be BF16 [KD, C]"
    );
    let kd = w.numel() / c;
    ensure!(kd >= 2 && dilation >= 1, "conv kernel {kd} / dilation {dilation} invalid");
    let s = (kd - 1) * dilation;
    ensure!(
        s <= PLE_MAX_CONTEXT,
        "conv context {s} exceeds register window {PLE_MAX_CONTEXT}"
    );
    Ok(s)
}

/// Dilated causal depthwise conv + SiLU over `x` (`[M, C]`), accumulated as
/// `hyper += base + silu(conv)`. Windows are double-buffered like the GDN conv.
#[allow(clippy::too_many_arguments)]
pub fn ple_conv1d_prefill(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    window_in: &Tensor,
    window_out: &Tensor,
    x: &Tensor,
    w: &Tensor,
    base: &Tensor,
    hyper: &Tensor,
    dilation: usize,
) -> Result<()> {
    ensure!(x.shape().len() == 2, "x must be [M, C]");
    let (m, c) = (x.shape()[0], x.shape()[1]);
    let s = check_conv(w, c, dilation)?;
    let kd = w.numel() / c;
    for (name, t) in [("window_in", window_in), ("window_out", window_out)] {
        ensure!(
            t.numel() == c * s && t.dtype() == DType::BF16,
            "{name} must be BF16 [C, S]"
        );
    }
    let (in_buf, in_off) = window_in.binding();
    let (out_buf, out_off) = window_out.binding();
    ensure!(
        !(std::ptr::eq(in_buf, out_buf) && in_off == out_off),
        "windows must be distinct"
    );
    for (name, t) in [("base", base), ("hyper", hyper)] {
        ensure!(
            t.numel() == m * c && t.dtype() == DType::BF16,
            "{name} must be BF16 [M, C]"
        );
    }
    let buffers_overlap = |a: &Tensor, b: &Tensor| -> bool {
        let (ab, ao) = a.binding();
        let (bb, bo) = b.binding();
        let ae = ao + a.byte_len();
        let be = bo + b.byte_len();
        std::ptr::eq(ab, bb) && ao < be && bo < ae
    };
    // The M-tiled kernel reads `x[r - t*dilation]` across rows and tiles without
    // a rolling copy, so fall back to the rolling kernel if `x` aliases `hyper`.
    if cfg!(target_os = "linux") && m > 64 && !buffers_overlap(x, hyper) {
        let pipeline =
            ctx.pipeline("ple_conv1d_prefill_tiled_bf16", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[
                window_in.binding(),
                window_out.binding(),
                x.binding(),
                w.binding(),
                base.binding(),
                hyper.binding(),
            ],
            &[&u32_bytes(c), &u32_bytes(kd), &u32_bytes(dilation), &u32_bytes(m)],
            Grid::Threads {
                grid: (c, m.div_ceil(64), 1),
                threadgroup: (TG.min(c), 1, 1),
            },
        );
    }
    let pipeline = ctx.pipeline("ple_conv1d_prefill_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            window_in.binding(),
            window_out.binding(),
            x.binding(),
            w.binding(),
            base.binding(),
            hyper.binding(),
        ],
        &[&u32_bytes(c), &u32_bytes(kd), &u32_bytes(dilation), &u32_bytes(m)],
        Grid::Threads { grid: (c, 1, 1), threadgroup: (TG.min(c), 1, 1) },
    )
}

/// Single-token [`ple_conv1d_prefill`]; the window is shifted in place.
#[allow(clippy::too_many_arguments)]
pub fn ple_conv1d_step(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    window: &Tensor,
    x: &Tensor,
    w: &Tensor,
    base: &Tensor,
    hyper: &Tensor,
    dilation: usize,
) -> Result<()> {
    let c = x.numel();
    let s = check_conv(w, c, dilation)?;
    let kd = w.numel() / c;
    ensure!(
        window.numel() == c * s && window.dtype() == DType::BF16,
        "window must be BF16 [C, S]"
    );
    for (name, t) in [("x", x), ("base", base), ("hyper", hyper)] {
        ensure!(t.numel() == c && t.dtype() == DType::BF16, "{name} must be BF16 [C]");
    }
    let pipeline = ctx.pipeline("ple_conv1d_step_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[window.binding(), x.binding(), w.binding(), base.binding(), hyper.binding()],
        &[&u32_bytes(c), &u32_bytes(kd), &u32_bytes(dilation)],
        Grid::Threads { grid: (c, 1, 1), threadgroup: (TG.min(c), 1, 1) },
    )
}

/// Fused single-token PLE decode tail on Linux Vulkan: combines
/// `rmsnorm_grouped(key)`, `ple_gate_value`, `rmsnorm_grouped(gated)`, and
/// `ple_conv1d_step` into one dispatch (eliminating three barriers and three
/// `[G, H]` DRAM round-trips per PLE layer). Returns `Ok(true)` when the fused
/// kernel ran and `Ok(false)` when the caller should fall back to the unfused
/// 4-dispatch chain.
#[allow(clippy::too_many_arguments)]
pub fn ple_decode_fused_step(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    key: &Tensor,
    norm_key: &Tensor,
    query_n: &Tensor,
    value: &Tensor,
    norm_conv: &Tensor,
    window: &Tensor,
    conv_w: &Tensor,
    hyper: &Tensor,
    h: usize,
    groups: usize,
    dilation: usize,
    eps: f32,
    w_bias: f32,
) -> Result<bool> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (
            ctx, pass, key, norm_key, query_n, value, norm_conv, window, conv_w, hyper,
            h, groups, dilation, eps, w_bias,
        );
        return Ok(false);
    }
    #[cfg(target_os = "linux")]
    {
        if !h.is_multiple_of(8)
            || h == 0
            || h > TG * 8
            || groups == 0
            || ctx.max_workgroup_invocations() < TG
        {
            return Ok(false);
        }
        let c = groups * h;
        let s = check_conv(conv_w, c, dilation)?;
        let kd = conv_w.numel() / c;
        for (name, t, len) in [
            ("key", key, c),
            ("norm_key", norm_key, c),
            ("query_n", query_n, c),
            ("value", value, h),
            ("norm_conv", norm_conv, c),
            ("window", window, c * s),
            ("hyper", hyper, c),
        ] {
            ensure!(
                t.numel() == len && t.dtype() == DType::BF16,
                "{name} must be BF16 [{len}]"
            );
        }
        let aligned = [key, norm_key, query_n, value, norm_conv, hyper]
            .iter()
            .all(|t| t.binding().1.is_multiple_of(4));
        if !aligned {
            return Ok(false);
        }
        let overlaps = |a: &Tensor, b: &Tensor| -> bool {
            let (ab, ao) = a.binding();
            let (bb, bo) = b.binding();
            std::ptr::eq(ab, bb) && ao < bo + b.byte_len() && bo < ao + a.byte_len()
        };
        if [key, norm_key, query_n, value, norm_conv, window, conv_w]
            .iter()
            .any(|t| overlaps(t, hyper))
            || [key, norm_key, query_n, value, norm_conv, conv_w]
                .iter()
                .any(|t| overlaps(t, window))
        {
            return Ok(false);
        }
        let inv_sqrt_h = 1.0 / (h as f32).sqrt();
        let pipeline =
            ctx.pipeline("ple_decode_fused_bf16", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &pipeline,
            &[
                key.binding(),
                norm_key.binding(),
                query_n.binding(),
                value.binding(),
                norm_conv.binding(),
                window.binding(),
                conv_w.binding(),
                hyper.binding(),
            ],
            &[
                &u32_bytes(h),
                &u32_bytes(groups),
                &u32_bytes(kd),
                &u32_bytes(dilation),
                &eps.to_ne_bytes(),
                &w_bias.to_ne_bytes(),
                &inv_sqrt_h.to_ne_bytes(),
            ],
            Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (TG, 1, 1) },
        )?;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/ple.rs"]
mod tests;
