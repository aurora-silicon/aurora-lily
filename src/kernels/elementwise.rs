//! Element-wise, embedding, and argmax kernels.

use anyhow::{Result, ensure};

use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

fn binary_op(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    fn_name: &'static str,
    dtype: DType,
    a: &Tensor,
    b: &Tensor,
    out: &Tensor,
) -> Result<()> {
    binary_op_source(ctx, pass, fn_name, dtype, a, b, out, SOURCE)
}

#[allow(clippy::too_many_arguments)]
fn binary_op_source(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    fn_name: &'static str,
    dtype: DType,
    a: &Tensor,
    b: &Tensor,
    out: &Tensor,
    source: &'static str,
) -> Result<()> {
    let n = a.numel();
    ensure!(b.numel() == n && out.numel() == n, "size mismatch in {fn_name}");
    for t in [a, b, out] {
        ensure!(t.dtype() == dtype, "{fn_name} expects {dtype:?}, got {:?}", t.dtype());
    }
    let pipeline = ctx.pipeline(fn_name, source, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[a.binding(), b.binding(), out.binding()],
        &[],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

pub fn add_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    out: &Tensor,
) -> Result<()> {
    binary_op(ctx, pass, "add_bf16", DType::BF16, a, b, out)
}

/// Copies `src` into `dst` (same byte length, any dtype) as a compute
/// dispatch, so a state restore can sit inside a pass between other kernels.
/// XORs every word of `src` (any dtype, a multiple of 16 bytes) into
/// `out[0]` (`U32 [1]`): a read-bandwidth probe over a whole buffer.
pub fn checksum_words(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let bytes = src.byte_len();
    ensure!(bytes.is_multiple_of(16) && bytes > 0, "checksum needs a 16-byte multiple");
    ensure!(out.numel() == 1 && out.dtype() == DType::U32, "out must be U32 [1]");
    let n4 = bytes / 16;
    let pipeline = ctx.pipeline("checksum_u32", SOURCE, MslVersion::V3_1)?;
    let threads = n4.min(40 * 1024 * 8);
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), out.binding()],
        &[&u32_bytes(n4)],
        Grid::Threads { grid: (threads, 1, 1), threadgroup: (256, 1, 1) },
    )
}

pub fn copy_words(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
) -> Result<()> {
    let bytes = src.byte_len();
    ensure!(
        dst.byte_len() == bytes && bytes.is_multiple_of(4) && bytes > 0,
        "copy needs equal, word-sized buffers"
    );
    let words = bytes / 4;
    #[cfg(target_os = "linux")]
    if words.is_multiple_of(4)
        && src.binding().1.is_multiple_of(16)
        && dst.binding().1.is_multiple_of(16)
    {
        let vec4s = words / 4;
        let threads = vec4s.div_ceil(4);
        let pipeline = ctx.pipeline("copy_u32x4", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[src.binding(), dst.binding()],
            &[&u32_bytes(vec4s)],
            Grid::Threads {
                grid: (threads, 1, 1),
                threadgroup: (256.min(threads), 1, 1),
            },
        );
    }
    let pipeline = ctx.pipeline("copy_u32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), dst.binding()],
        &[],
        Grid::Threads { grid: (words, 1, 1), threadgroup: (256.min(words), 1, 1) },
    )
}

pub fn silu_mul_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    up: &Tensor,
    out: &Tensor,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let n = gate.numel();
        if n > 0
            && up.numel() == n
            && out.numel() == n
            && gate.dtype() == DType::BF16
            && up.dtype() == DType::BF16
            && out.dtype() == DType::BF16
        {
            if n.is_multiple_of(8)
                && gate.binding().1.is_multiple_of(16)
                && up.binding().1.is_multiple_of(16)
                && out.binding().1.is_multiple_of(16)
            {
                let n8 = n / 8;
                let pipeline =
                    ctx.pipeline("silu_mul_bf16_vec8", SOURCE, MslVersion::V3_1)?;
                return pass.dispatch_at(
                    &pipeline,
                    &[gate.binding(), up.binding(), out.binding()],
                    &[],
                    Grid::Threads {
                        grid: (n8, 1, 1),
                        threadgroup: (256.min(n8), 1, 1),
                    },
                );
            }
            if n.is_multiple_of(4)
                && gate.binding().1.is_multiple_of(8)
                && up.binding().1.is_multiple_of(8)
                && out.binding().1.is_multiple_of(8)
            {
                let n4 = n / 4;
                let pipeline =
                    ctx.pipeline("silu_mul_bf16_vec4", SOURCE, MslVersion::V3_1)?;
                return pass.dispatch_at(
                    &pipeline,
                    &[gate.binding(), up.binding(), out.binding()],
                    &[],
                    Grid::Threads {
                        grid: (n4, 1, 1),
                        threadgroup: (256.min(n4), 1, 1),
                    },
                );
            }
        }
    }
    binary_op(ctx, pass, "silu_mul_bf16", DType::BF16, gate, up, out)
}

/// `out[r, c] = silu(gu[r, c]) * gu[r, n + c]` over the gate|up halves of a
/// `[m, 2n]` stack (a fused gate|up GEMM output) into `out` `[m, n]`: the
/// same expression as [`silu_mul_bf16`], addressing the halves in place.
pub fn silu_mul_rows_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gu: &Tensor,
    out: &Tensor,
) -> Result<()> {
    ensure!(gu.shape().len() == 2 && out.shape().len() == 2, "gu/out must be 2-D");
    let (m, n) = (out.shape()[0], out.shape()[1]);
    ensure!(
        gu.shape()[0] == m && gu.shape()[1] == 2 * n,
        "gu shape {:?} is not [{m}, {}]",
        gu.shape(),
        2 * n
    );
    ensure!(
        gu.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "silu_mul_rows_bf16 expects BF16"
    );
    let pipeline = ctx.pipeline("silu_mul_gu_rows_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[gu.binding(), out.binding()],
        &[&u32_bytes(n)],
        Grid::Threads { grid: (n, m, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

pub fn sigmoid_mul_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    x: &Tensor,
    out: &Tensor,
) -> Result<()> {
    binary_op(ctx, pass, "sigmoid_mul_bf16", DType::BF16, gate, x, out)
}

/// Splits fused `[m, n_total]` rows into two to four contiguous outputs.
pub fn split_cols_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dsts: &[&Tensor],
) -> Result<()> {
    ensure!((2..=4).contains(&dsts.len()), "split_cols takes 2..=4 destinations");
    ensure!(src.dtype() == DType::BF16, "split_cols src must be BF16");
    let m = src.shape()[0];
    let n_total = src.numel() / m;
    let mut widths = [0u32; 4];
    let mut sum = 0usize;
    for (j, d) in dsts.iter().enumerate() {
        ensure!(d.dtype() == DType::BF16, "split_cols dsts must be BF16");
        ensure!(
            d.shape()[0] == m && d.numel().is_multiple_of(m),
            "split_cols dst {j} shape {:?} not [{m}, w]",
            d.shape()
        );
        let w = d.numel() / m;
        widths[j] = u32::try_from(w)?;
        sum += w;
    }
    ensure!(sum == n_total, "split_cols widths sum {sum} != src columns {n_total}");
    let mut widths_bytes = [0u8; 16];
    for (chunk, w) in widths_bytes.chunks_exact_mut(4).zip(widths) {
        chunk.copy_from_slice(&w.to_ne_bytes());
    }
    // Unused slots have zero width and are never written.
    let dst = |j: usize| dsts.get(j).copied().unwrap_or(dsts[0]).binding();
    let pipeline = ctx.pipeline("split_cols_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), dst(0), dst(1), dst(2), dst(3)],
        &[&widths_bytes, &crate::kernels::u32_bytes(n_total)],
        Grid::Threads { grid: (n_total, m, 1), threadgroup: (256.min(n_total), 1, 1) },
    )
}

/// Batched embedding lookup: `out[i, :] = table[ids[i], :]`.
pub fn gather_rows_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &Tensor,
    ids: &Tensor,
    out: &Tensor,
) -> Result<()> {
    ensure!(ids.dtype() == DType::U32, "ids must be U32");
    let m = ids.numel();
    ensure!(m > 0 && out.numel().is_multiple_of(m), "out rows mismatch");
    let h = out.numel() / m;
    ensure!(table.numel().is_multiple_of(h), "table not a multiple of row size");
    // Eight elements per thread when the rows and the buffers allow 16-byte
    // accesses (the MoE input gather: 2 560-wide rows).
    let aligned = |t: &Tensor| t.binding().1.is_multiple_of(16);
    if h.is_multiple_of(8) && aligned(table) && aligned(out) {
        let w = h / 8;
        let pipeline = ctx.pipeline("gather_rows_bf16_x8", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[table.binding(), ids.binding(), out.binding()],
            &[&crate::kernels::u32_bytes(w)],
            Grid::Threads { grid: (m * w, 1, 1), threadgroup: (256.min(m * w), 1, 1) },
        );
    }
    let pipeline = ctx.pipeline("gather_rows_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[table.binding(), ids.binding(), out.binding()],
        &[&crate::kernels::u32_bytes(h)],
        Grid::Threads { grid: (m * h, 1, 1), threadgroup: (256.min(m * h), 1, 1) },
    )
}

/// Copies row `row` of the `[rows, h]` bf16 `table` into `out` (`[h]`).
pub fn gather_row_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &Tensor,
    out: &Tensor,
    row: usize,
) -> Result<()> {
    let h = out.numel();
    ensure!(table.numel().is_multiple_of(h), "table not a multiple of row size");
    ensure!(row < table.numel() / h, "row {row} out of range");
    let pipeline = ctx.pipeline("gather_row_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[table.binding(), out.binding()],
        &[&crate::kernels::u32_bytes(row), &crate::kernels::u32_bytes(h)],
        Grid::Threads { grid: (h, 1, 1), threadgroup: (256.min(h), 1, 1) },
    )
}

/// Maximum threadgroups and partial pairs allocated for argmax scratch.
pub const ARGMAX_GROUPS: usize = 256;

const ARGMAX_GROUPS_DEFAULT: usize = 64;

/// Active partial threadgroup count for `argmax_f32`, `argmax_rows`, and
/// `argmax_prob_f32` (`LILY_ARGMAX_GROUPS`: `1..=256`; defaults to `160` on
/// 80-core M5 Ultra to saturate two full waves, and `64` otherwise).
pub fn argmax_groups_for(ctx: &MetalContext) -> usize {
    crate::env_tuning::knobs().argmax_groups.unwrap_or_else(|| {
        #[cfg(target_os = "linux")]
        if ctx.is_m5_ultra() {
            return 160;
        }
        let _ = ctx;
        ARGMAX_GROUPS_DEFAULT
    })
}

#[inline]
fn argmax_vec4_enabled() -> bool {
    crate::env_tuning::knobs().argmax_vec4
}

/// Parallel greedy argmax over all `rows` of `logits[rows, vocab]` -> `out[rows]`.
#[allow(clippy::too_many_arguments)]
pub fn argmax_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    part_val: &Tensor,
    part_idx: &Tensor,
    out: &Tensor,
    rows: usize,
    vocab: usize,
) -> Result<()> {
    let groups = argmax_groups_for(ctx);
    ensure!(
        vocab > 0
            && rows > 0
            && rows <= logits.numel() / vocab
            && rows <= out.numel()
            && rows <= part_val.numel().min(part_idx.numel()) / groups,
        "invalid multi-row argmax shape"
    );
    ensure!(
        logits.dtype() == DType::F32
            && part_val.dtype() == DType::F32
            && part_idx.dtype() == DType::U32
            && out.dtype() == DType::U32,
        "invalid multi-row argmax dtype"
    );
    let p1 = ctx.pipeline("argmax_rows_partial", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p1,
        &[logits.binding(), part_val.binding(), part_idx.binding()],
        &[&u32_bytes(vocab)],
        Grid::Threadgroups { groups: (groups, rows, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[part_val, part_idx])?;
    let p2 = ctx.pipeline("argmax_rows_final", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p2,
        &[part_val.binding(), part_idx.binding(), out.binding()],
        &[&u32_bytes(groups)],
        Grid::Threadgroups { groups: (1, rows, 1), threadgroup: (256, 1, 1) },
    )
}

/// Reduces `x` into `(value, index)` partials.
fn argmax_f32_partial(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    partials: &Tensor,
) -> Result<()> {
    let n = x.numel();
    let groups = argmax_groups_for(ctx);
    ensure!(n > 0, "empty argmax input");
    ensure!(x.dtype() == DType::F32, "argmax input must be F32");
    ensure!(
        partials.numel() * partials.dtype().size() >= groups * 8,
        "partials scratch too small"
    );
    let chunk = n.div_ceil(groups);
    let fn_name = if argmax_vec4_enabled() && x.binding().1.is_multiple_of(16) {
        "argmax_f32_partial_v4"
    } else {
        "argmax_f32_partial"
    };
    let partial = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &partial,
        &[x.binding(), partials.binding()],
        &[&u32_bytes(n), &u32_bytes(chunk)],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Reduces argmax partials and writes the first-max index.
fn argmax_f32_final(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    partials: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let groups = argmax_groups_for(ctx);
    ensure!(out.dtype() == DType::U32 && out.numel() >= 1, "out must be U32[1]");
    ensure!(
        partials.numel() * partials.dtype().size() >= groups * 8,
        "partials scratch too small"
    );
    let pipeline = ctx.pipeline("argmax_f32_final", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[partials.binding(), out.binding()],
        &[&u32_bytes(groups)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// First-max argmax into `out`; `partials` needs `ARGMAX_GROUPS * 8` bytes.
pub fn argmax_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    partials: &Tensor,
    out: &Tensor,
) -> Result<()> {
    argmax_f32_partial(ctx, pass, x, partials)?;
    // The final stage consumes the partial stage.
    pass.level_barrier(&[partials])?;
    argmax_f32_final(ctx, pass, partials, out)
}

/// [`argmax_f32`] that also writes the softmax probability of the maximum
/// into `prob` (F32 `[1]`); `sums` holds `ARGMAX_GROUPS` floats. Entries of
/// -inf count as absent.
pub fn argmax_prob_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    partials: &Tensor,
    sums: &Tensor,
    out: &Tensor,
    prob: &Tensor,
) -> Result<()> {
    let n = x.numel();
    let groups = argmax_groups_for(ctx);
    ensure!(n > 0 && x.dtype() == DType::F32, "argmax input must be non-empty F32");
    ensure!(
        partials.numel() * partials.dtype().size() >= groups * 8
            && sums.dtype() == DType::F32
            && sums.numel() >= groups,
        "argmax scratch too small"
    );
    ensure!(out.dtype() == DType::U32 && out.numel() >= 1, "out must be U32[1]");
    ensure!(prob.dtype() == DType::F32 && prob.numel() >= 1, "prob must be F32[1]");
    let chunk = n.div_ceil(groups);
    let partial = ctx.pipeline("argmax_prob_f32_partial", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &partial,
        &[x.binding(), partials.binding(), sums.binding()],
        &[&u32_bytes(n), &u32_bytes(chunk)],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[partials, sums])?;
    let fin = ctx.pipeline("argmax_prob_f32_final", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &fin,
        &[partials.binding(), sums.binding(), out.binding(), prob.binding()],
        &[&u32_bytes(groups)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Which GELU [`gelu_bf16`] applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gelu {
    /// `gelu_pytorch_tanh`: `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
    Tanh,
    /// `nn.GELU()`: `0.5 x (1 + erf(x / sqrt 2))`.
    Erf,
}

/// `x = gelu(x)` in place, in f32 from and to bf16.
pub fn gelu_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    form: Gelu,
) -> Result<()> {
    let n = x.numel();
    ensure!(n > 0 && x.dtype() == DType::BF16, "gelu expects a non-empty BF16 tensor");
    let pipeline = ctx.pipeline("gelu_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding()],
        &[&u32_bytes(usize::from(form == Gelu::Erf))],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// Elementwise GeGLU: `out[i] = bf16(gelu_tanh(f32(gate[i])) * f32(up[i]))`.
///
/// Matches the tanh branch of `KERNEL_gelu_bf16` while clamping the inner
/// argument to `[-20, 20]` so extreme negative values do not overflow `exp` to
/// `NaN`.
pub fn gelu_mul_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    up: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let n = gate.numel();
    ensure!(n > 0, "gelu_mul_bf16 expects non-empty tensors");
    ensure!(up.numel() == n && out.numel() == n, "size mismatch in gelu_mul_bf16");
    for t in [gate, up, out] {
        ensure!(
            t.dtype() == DType::BF16,
            "gelu_mul_bf16 expects BF16, got {:?}",
            t.dtype()
        );
    }
    binary_op(ctx, pass, "gelu_mul_bf16", DType::BF16, gate, up, out)
}

/// Elementwise BF16 multiply by scalar: `out[i] = bf16(f32(inp[i]) * factor)`.
/// Safe both in-place (`inp == out`) and out-of-place.
pub fn scale_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    inp: &Tensor,
    out: &Tensor,
    factor: f32,
) -> Result<()> {
    let n = inp.numel();
    ensure!(n > 0 && out.numel() == n, "scale_bf16 expects equal non-empty tensors");
    ensure!(
        inp.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "scale_bf16 expects BF16"
    );
    let pipeline = ctx.pipeline("scale_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[inp.binding(), out.binding()],
        &[&f32_bytes(factor)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// Elementwise squared ReLU with optional soft clamp:
/// `r = max(f32(inp[i]), 0.0); v = r * r;` and if `tanh_clamp_scale` is
/// `Some(c)` with `c > 0.0`, `v = c * tanh(min(v / c, 20.0))`.
pub fn squared_relu_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    inp: &Tensor,
    out: &Tensor,
    tanh_clamp_scale: Option<f32>,
) -> Result<()> {
    let n = inp.numel();
    ensure!(
        n > 0 && out.numel() == n,
        "squared_relu_bf16 expects equal non-empty tensors"
    );
    ensure!(
        inp.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "squared_relu_bf16 expects BF16"
    );
    let clamp = tanh_clamp_scale.unwrap_or(0.0);
    let pipeline = ctx.pipeline("squared_relu_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[inp.binding(), out.binding()],
        &[&f32_bytes(clamp)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// Rounds F32 values in place to the nearest bfloat16 (ties to even),
/// leaving infinities and NaN unchanged.
pub fn round_bf16_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
) -> Result<()> {
    let n = x.numel();
    ensure!(n > 0 && x.dtype() == DType::F32, "round_bf16_f32 expects non-empty F32");
    let pipeline = ctx.pipeline("round_bf16_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding()],
        &[],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// In-place row-wise bias add over the first `rows * cols` elements of `x`:
/// `x[r * cols + c] = bf16(f32(x[r * cols + c]) + f32(bias[c]))`.
pub fn add_bias_rows_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    bias: &Tensor,
    rows: usize,
    cols: usize,
) -> Result<()> {
    ensure!(
        x.dtype() == DType::BF16 && bias.dtype() == DType::BF16,
        "add_bias_rows_bf16 expects BF16"
    );
    ensure!(rows > 0 && cols > 0, "add_bias_rows_bf16 expects rows > 0 && cols > 0");
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("add_bias_rows_bf16 size overflow"))?;
    ensure!(
        x.numel() >= n && bias.numel() >= cols,
        "add_bias_rows_bf16 buffer too small for [{rows}, {cols}]"
    );
    ensure!(
        u32::try_from(cols).is_ok() && u32::try_from(n).is_ok(),
        "add_bias_rows_bf16 dimensions exceed u32"
    );
    let pipeline = ctx.pipeline("add_bias_rows_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), bias.binding()],
        &[&u32_bytes(cols)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// In-place F32 scaling and optional tanh softcap:
/// `v = logits[i] * scale; if cap > 0.0 { v = cap * tanh(clamp(v / cap, -20.0, 20.0)); }`.
pub fn scale_softcap_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    scale: f32,
    cap: f32,
) -> Result<()> {
    let n = logits.numel();
    ensure!(
        n > 0 && logits.dtype() == DType::F32,
        "scale_softcap_f32 expects a non-empty F32 tensor"
    );
    let pipeline = ctx.pipeline("scale_softcap_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding()],
        &[&f32_bytes(scale), &f32_bytes(cap)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// Elementwise F32 -> BF16 cast with round-to-nearest-even.
pub fn cast_f32_to_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
) -> Result<()> {
    let n = src.numel();
    ensure!(
        src.dtype() == DType::F32,
        "cast_f32_to_bf16 expects F32 src, got {:?}",
        src.dtype()
    );
    ensure!(
        dst.dtype() == DType::BF16,
        "cast_f32_to_bf16 expects BF16 dst, got {:?}",
        dst.dtype()
    );
    ensure!(
        n > 0 && n == dst.numel(),
        "cast_f32_to_bf16 expects equal non-empty tensors"
    );
    #[cfg(target_os = "linux")]
    if n >= 8
        && n.is_multiple_of(8)
        && src.binding().1.is_multiple_of(16)
        && dst.binding().1.is_multiple_of(16)
    {
        let n8 = n / 8;
        let pipeline =
            ctx.pipeline("cast_f32_to_bf16_vec8", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[src.binding(), dst.binding()],
            &[],
            Grid::Threads { grid: (n8, 1, 1), threadgroup: (256.min(n8), 1, 1) },
        );
    }
    let pipeline = ctx.pipeline("cast_f32_to_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), dst.binding()],
        &[],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/elementwise.rs"]
mod tests;
