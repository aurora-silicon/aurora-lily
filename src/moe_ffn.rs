//! The model-agnostic sparse-MoE FFN graph: quantized projection dispatch,
//! the decode gather-GEMV path, and the GPU-resident batched prefill path
//! (router → top-k → counting sort → grouped GEMMs → combine), plus the
//! scratch buffers both paths own.

use anyhow::{Context as _, Result, ensure};

use crate::kernels::elementwise::{
    gather_rows_bf16, silu_mul_bf16, silu_mul_rows_bf16, split_cols_bf16,
};
#[cfg(target_os = "linux")]
use crate::kernels::mlx_ext;
use crate::kernels::{moe, quant, qwen_gguf, skinny};
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::{DType, Tensor};
use crate::weights::{GgufLinear, LinearWeights, MoeWeights, QuantMode, QuantWeights};

/// The FFN shape a model hands the shared graph.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeDims {
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_intermediate: usize,
    pub hidden: usize,
    pub norm_topk_prob: bool,
    /// GGUF experts: the down rows' stored width (ds4 pads 640 to 768),
    /// which sizes the grouped prefill's activations; `None` for affine.
    pub gguf_down_cols: Option<usize>,
}

/// GEMVs of GGUF stacks over `m` (<= 4) rows of the same bfloat16 input
/// (`x` rows of the stacks' width): each part writes its rows of its stack's
/// output (rows of the stack's width apart), parts of one type and width
/// going out together, four to a dispatch.
pub(crate) fn gguf_gemv_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&GgufLinear, &Tensor)],
    m: usize,
) -> Result<()> {
    let mut items: Vec<(&qwen_gguf::QWeight, Tensor, usize)> = Vec::new();
    for &(g, y) in sets {
        let n_total = g.out_features();
        let mut off = 0;
        for p in &g.parts {
            items.push((p, y.view(off, &[y.numel() - off])?, n_total));
            off += p.rows;
        }
    }
    // Rows of a part's output apart: its stack's width, or (0) its own rows,
    // which parts of different widths can share in one dispatch.
    let stride_of = |it: &(&qwen_gguf::QWeight, Tensor, usize)| {
        if it.2 == it.0.rows { 0 } else { it.2 }
    };
    while !items.is_empty() {
        let (ty, cols, stride) = (items[0].0.ty, items[0].0.cols, stride_of(&items[0]));
        let can_mix_q8_bf16 = cfg!(target_os = "linux")
            && qwen_gguf::use_g16_kernels(ctx)
            && ctx.shader_int8()
            && cols.is_multiple_of(32)
            && cols > 0
            && ctx.max_workgroup_invocations() >= 256
            && x.binding().1.is_multiple_of(4)
            && matches!(ty, crate::gguf::GgmlType::Q8_0 | crate::gguf::GgmlType::Bf16)
            && items.iter().any(|it| {
                it.0.ty == crate::gguf::GgmlType::Q8_0
                    && it.0.cols == cols
                    && (m == 1 || stride_of(it) == stride)
            })
            && items.iter().any(|it| {
                it.0.ty == crate::gguf::GgmlType::Bf16
                    && it.0.cols == cols
                    && it.0.rows <= 640
                    && it.0.t.binding().1.is_multiple_of(4)
                    && (m == 1 || stride_of(it) == stride)
            })
            && {
                let tasks = cols / 32;
                let mut width = 32;
                while width > tasks {
                    width /= 2;
                }
                let mix_rows: usize = items
                    .iter()
                    .filter(|it| {
                        it.0.cols == cols
                            && (m == 1 || stride_of(it) == stride)
                            && (it.0.ty == crate::gguf::GgmlType::Q8_0
                                || (it.0.ty == crate::gguf::GgmlType::Bf16
                                    && it.0.rows <= 640
                                    && it.0.t.binding().1.is_multiple_of(4)))
                    })
                    .take(4)
                    .map(|it| it.0.rows)
                    .sum();
                let split =
                    if mix_rows < 1024 * width / 32 && tasks >= 128 { 8 } else { 1 };
                split == 1 && (mix_rows >= 32 || m > qwen_gguf::GEMV_MAX_ROWS)
            };
        let can_mix_q8_f32 = cfg!(target_os = "linux")
            && !can_mix_q8_bf16
            && qwen_gguf::use_g16_kernels(ctx)
            && ctx.shader_int8()
            && cols.is_multiple_of(32)
            && cols > 0
            && ctx.max_workgroup_invocations() >= 256
            && x.binding().1.is_multiple_of(4)
            && matches!(ty, crate::gguf::GgmlType::Q8_0 | crate::gguf::GgmlType::F32)
            && items.iter().any(|it| {
                it.0.ty == crate::gguf::GgmlType::Q8_0
                    && it.0.cols == cols
                    && (m == 1 || stride_of(it) == stride)
            })
            && items.iter().any(|it| {
                it.0.ty == crate::gguf::GgmlType::F32
                    && it.0.cols == cols
                    && it.0.rows <= 512
                    && it.0.t.binding().1.is_multiple_of(16)
                    && (m == 1 || stride_of(it) == stride)
            })
            && {
                let tasks = cols / 32;
                let mut width = 32;
                while width > tasks {
                    width /= 2;
                }
                let mix_rows: usize = items
                    .iter()
                    .filter(|it| {
                        it.0.cols == cols
                            && (m == 1 || stride_of(it) == stride)
                            && (it.0.ty == crate::gguf::GgmlType::Q8_0
                                || (it.0.ty == crate::gguf::GgmlType::F32
                                    && it.0.rows <= 512
                                    && it.0.t.binding().1.is_multiple_of(16)))
                    })
                    .take(4)
                    .map(|it| it.0.rows)
                    .sum();
                let split =
                    if mix_rows < 1024 * width / 32 && tasks >= 128 { 8 } else { 1 };
                split == 1 && (mix_rows >= 32 || m > qwen_gguf::GEMV_MAX_ROWS)
            };
        let mut group = Vec::new();
        let mut rest = Vec::new();
        for it in items {
            let type_ok = if can_mix_q8_bf16 {
                it.0.ty == crate::gguf::GgmlType::Q8_0
                    || (it.0.ty == crate::gguf::GgmlType::Bf16
                        && it.0.rows <= 640
                        && it.0.t.binding().1.is_multiple_of(4))
            } else if can_mix_q8_f32 {
                it.0.ty == crate::gguf::GgmlType::Q8_0
                    || (it.0.ty == crate::gguf::GgmlType::F32
                        && it.0.rows <= 512
                        && it.0.t.binding().1.is_multiple_of(16))
            } else {
                it.0.ty == ty
            };
            if group.len() < 4
                && type_ok
                && it.0.cols == cols
                && (m == 1 || stride_of(&it) == stride)
            {
                group.push(it);
            } else {
                rest.push(it);
            }
        }
        let pairs: Vec<(&qwen_gguf::QWeight, &Tensor)> =
            group.iter().map(|(w, y, _)| (*w, y)).collect();
        let y_stride = (stride != 0).then_some(stride);
        qwen_gguf::gemv_sets(ctx, pass, x, &pairs, m, cols, y_stride)?;
        items = rest;
    }
    if sets.iter().any(|(g, _)| g.has_lora()) {
        let mut dispatches = Vec::new();
        for &(g, y) in sets {
            let n_total = g.out_features();
            let mut off = 0;
            for p in &g.parts {
                if let Some(ref lora) = p.lora {
                    dispatches.push(crate::lora::LoraDispatch {
                        lora,
                        x,
                        y,
                        x_row_stride: p.cols,
                        y_col_offset: off,
                        y_row_stride: n_total,
                    });
                }
                off += p.rows;
            }
        }
        crate::lora::apply_lora_batch(ctx, pass, &dispatches, m)?;
    }
    Ok(())
}

/// Applies runtime LoRA attachments (if any) for a list of `(LinearWeights, y)`
/// projections sharing input `x` (`m` rows). Zero overhead when none carry LoRA.
fn apply_linear_sets_lora(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&LinearWeights, &Tensor)],
    m: usize,
) -> Result<()> {
    if !sets.iter().any(|(w, _)| w.has_lora()) {
        return Ok(());
    }
    let mut dispatches = Vec::new();
    for &(w, y) in sets {
        match w {
            LinearWeights::Affine(q) => {
                if let Some(ref lora) = q.lora {
                    dispatches.push(crate::lora::LoraDispatch {
                        lora,
                        x,
                        y,
                        x_row_stride: q.in_features(),
                        y_col_offset: 0,
                        y_row_stride: q.out_features(),
                    });
                }
            }
            LinearWeights::Gguf(g) => {
                let n_total = g.out_features();
                let mut off = 0;
                for p in &g.parts {
                    if let Some(ref lora) = p.lora {
                        dispatches.push(crate::lora::LoraDispatch {
                            lora,
                            x,
                            y,
                            x_row_stride: p.cols,
                            y_col_offset: off,
                            y_row_stride: n_total,
                        });
                    }
                    off += p.rows;
                }
            }
        }
    }
    crate::lora::apply_lora_batch(ctx, pass, &dispatches, m)
}

/// Applies runtime LoRA attachments (if any) for one `GgufLinear` into `c`.
fn apply_gguf_linear_lora(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    g: &GgufLinear,
    a: &Tensor,
    c: &Tensor,
    m: usize,
) -> Result<()> {
    if !g.has_lora() {
        return Ok(());
    }
    let n_total = g.out_features();
    let mut dispatches = Vec::new();
    let mut off = 0;
    for p in &g.parts {
        if let Some(ref lora) = p.lora {
            dispatches.push(crate::lora::LoraDispatch {
                lora,
                x: a,
                y: c,
                x_row_stride: p.cols,
                y_col_offset: off,
                y_row_stride: n_total,
            });
        }
        off += p.rows;
    }
    crate::lora::apply_lora_batch(ctx, pass, &dispatches, m)
}

/// One row through a linear layer of either storage: `y = W x` (`y`
/// bfloat16 or f32).
pub(crate) fn linear_gemv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
) -> Result<()> {
    match w {
        LinearWeights::Affine(w) => {
            quant::gemv_quant(ctx, pass, w, x, y)?;
            if let Some(ref lora) = w.lora {
                crate::lora::apply_lora_single(
                    ctx,
                    pass,
                    lora,
                    x,
                    y,
                    1,
                    w.in_features(),
                    w.out_features(),
                )?;
            }
            Ok(())
        }
        LinearWeights::Gguf(g) => gguf_gemv_sets(ctx, pass, x, &[(g, y)], 1),
    }
}

/// [`quant::gemv_quant_sets`] over layers of either storage; mixed sets
/// (e.g. an unquantized BF16 router alongside affine shared-expert weights in
/// oMLX checkpoints) dispatch each storage group independently on the same pass.
pub(crate) fn linear_gemv_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&LinearWeights, &Tensor)],
) -> Result<()> {
    let mut affine: Vec<(&QuantWeights, &Tensor)> = Vec::new();
    let mut gguf: Vec<(&GgufLinear, &Tensor)> = Vec::new();
    for &(w, y) in sets {
        match w {
            LinearWeights::Affine(q) => affine.push((q, y)),
            LinearWeights::Gguf(g) => gguf.push((g, y)),
        }
    }
    if !affine.is_empty() {
        quant::gemv_quant_sets(ctx, pass, x, &affine)?;
        if affine.iter().any(|(q, _)| q.lora.is_some()) {
            let mut dispatches = Vec::new();
            for &(q, y) in &affine {
                if let Some(ref lora) = q.lora {
                    dispatches.push(crate::lora::LoraDispatch {
                        lora,
                        x,
                        y,
                        x_row_stride: q.in_features(),
                        y_col_offset: 0,
                        y_row_stride: q.out_features(),
                    });
                }
            }
            crate::lora::apply_lora_batch(ctx, pass, &dispatches, 1)?;
        }
    }
    if !gguf.is_empty() {
        gguf_gemv_sets(ctx, pass, x, &gguf, 1)?;
    }
    Ok(())
}

/// Maximum row count routed through chunked cooperative-matrix GGUF GEMV
/// (`qg_cmat_q8_0` / `qg_cmat_bf16`, `<= 16` rows per chunk) on NAX GPUs
/// before handing off to the larger-tile `qg_gemm_q8_0_nt_nax_i8_direct` /
/// BF16 prefill GEMMs. Measured on M5 Max (2026-12-26): at `m = 20..32`,
/// `qg_gemm_q8_0_nt_nax_i8_direct` (64x64 tile, zero split-K) underfills 40
/// cores and takes 29.0 ms vs 8.8..10.8 ms for two balanced `qg_cmat_q8_0`
/// chunks.
#[cfg(target_os = "linux")]
pub(crate) const GGUF_CMAT_CHUNK_MAX_ROWS: usize = 64;

/// Splits `m` (`17..=64`) into `<= 4` even-offset row chunks of size `<= 16`
/// so balanced `m = 20..=32` shapes keep every chunk in `9..=16` (routing both
/// halves to `qg_cmat_q8_0` / `qg_cmat_bf16` rather than leaving a 5..8-row
/// tail on the slower wide `r1_i8_m5..m8` GEMV), while `m = 17..=19` pairs a
/// full 16-row CMAT chunk with a fast `1..=3`-row tail.
#[cfg(target_os = "linux")]
pub(crate) fn gguf_cmat_chunk_plan(m: usize) -> ([usize; 4], usize) {
    debug_assert!(
        m <= GGUF_CMAT_CHUNK_MAX_ROWS,
        "gguf_cmat_chunk_plan requires m <= {GGUF_CMAT_CHUNK_MAX_ROWS}, got {m}"
    );
    let mut chunks = [0usize; 4];
    let mut len = 0usize;
    let mut rem = m;
    while rem > 32 && len < 2 {
        chunks[len] = qwen_gguf::GEMV_MAX_ROWS_CMAT;
        len += 1;
        rem -= qwen_gguf::GEMV_MAX_ROWS_CMAT;
    }
    if rem <= qwen_gguf::GEMV_MAX_ROWS_CMAT {
        chunks[len] = rem;
        len += 1;
    } else if rem <= 19 {
        chunks[len] = qwen_gguf::GEMV_MAX_ROWS_CMAT;
        chunks[len + 1] = rem - qwen_gguf::GEMV_MAX_ROWS_CMAT;
        len += 2;
    } else {
        let first = rem.div_ceil(2).next_multiple_of(2);
        chunks[len] = first;
        chunks[len + 1] = rem - first;
        len += 2;
    }
    (chunks, len)
}

#[cfg(target_os = "linux")]
fn gguf_project_sets_cmat_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    gguf: &[(&GgufLinear, &Tensor)],
    m: usize,
) -> Result<bool> {
    if !ctx.matrix_units()
        || m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
        || m > GGUF_CMAT_CHUNK_MAX_ROWS
        || a.dtype() != DType::BF16
        || a.shape().len() != 2
    {
        return Ok(false);
    }
    let k = a.shape()[1];
    if !k.is_multiple_of(32)
        || !gguf.iter().all(|(_, y)| matches!(y.dtype(), DType::BF16 | DType::F32))
    {
        return Ok(false);
    }
    let (chunks, n_chunks) = gguf_cmat_chunk_plan(m);
    for &rows in &chunks[..n_chunks] {
        if rows > qwen_gguf::GEMV_MAX_ROWS
            && !gguf.iter().all(|(g, _)| {
                g.parts.iter().all(|p| qwen_gguf::gemv_supports_part(ctx, p, a, rows))
            })
        {
            return Ok(false);
        }
    }
    let mut r0 = 0usize;
    for &rows in &chunks[..n_chunks] {
        let a_r = a.view(r0 * k, &[rows, k])?;
        let mut y_views: Vec<Tensor> = Vec::with_capacity(gguf.len());
        for &(g, y) in gguf {
            let n_total = g.out_features();
            y_views.push(y.view(r0 * n_total, &[rows * n_total])?);
        }
        let chunk_sets: Vec<(&GgufLinear, &Tensor)> =
            gguf.iter().zip(y_views.iter()).map(|(&(g, _), yr)| (g, yr)).collect();
        gguf_gemv_sets(ctx, pass, &a_r, &chunk_sets, rows)?;
        r0 += rows;
    }
    Ok(true)
}

/// Up to [`qwen_gguf::GEMV_MAX_ROWS`] rows (or [`qwen_gguf::GEMV_MAX_ROWS_WIDE`]
/// / [`qwen_gguf::GEMV_MAX_ROWS_CMAT`] when every part supports it, and
/// chunked `<= 16`-row CMAT dispatches up to [`GGUF_CMAT_CHUNK_MAX_ROWS`] on
/// NAX GPUs) of `a` through GGUF layers that read it, by the GEMV in as few
/// dispatches as their types and widths allow (dispatches of one level run one
/// after another here); `false`, with nothing encoded, for more rows or affine
/// weights (the caller then projects them one by one).
pub(crate) fn gguf_project_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&LinearWeights, &Tensor)],
) -> Result<bool> {
    let m = a.shape()[0];
    let Some(gguf) = sets
        .iter()
        .map(|(w, y)| w.gguf().map(|g| (g, *y)))
        .collect::<Option<Vec<(&GgufLinear, &Tensor)>>>()
    else {
        return Ok(false);
    };
    #[cfg(target_os = "linux")]
    if m > qwen_gguf::GEMV_MAX_ROWS_CMAT {
        return gguf_project_sets_cmat_chunked(ctx, pass, a, &gguf, m);
    }
    #[cfg(not(target_os = "linux"))]
    if m > qwen_gguf::GEMV_MAX_ROWS_CMAT {
        return Ok(false);
    }
    if m > qwen_gguf::GEMV_MAX_ROWS
        && !gguf.iter().all(|(g, _)| {
            g.parts.iter().all(|p| qwen_gguf::gemv_supports_part(ctx, p, a, m))
        })
    {
        return Ok(false);
    }
    gguf_gemv_sets(ctx, pass, a, &gguf, m)?;
    Ok(true)
}

/// Projects `a` `[m, K]` through an already-stacked weight group as one
/// skinny GEMM into `stack_c` when eligible, returning the `[m, n_total]`
/// view holding the stacked output; `None` when the stack must be projected
/// slice by slice (the caller then dispatches the per-slice projections).
/// `widths` are the slice widths in stack order.
pub(crate) fn project_stack_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    stack_w: &LinearWeights,
    stack_c: &Tensor,
    widths: &[usize],
) -> Result<Option<Tensor>> {
    let Some(c) = stack_fused_view(a, stack_w, stack_c, widths)? else {
        return Ok(None);
    };
    let stack_w = stack_w.affine()?;
    if stack_w.bits == 4 {
        skinny::gemm_skinny_q4_nt(ctx, pass, a, stack_w, &c)?;
    } else {
        skinny::gemm_skinny_q8_nt(ctx, pass, a, stack_w, &c)?;
    }
    Ok(Some(c))
}

/// Whether [`project_stack_fused`] projects this stack as one skinny GEMM,
/// and if so the `[m, n_total]` view of `stack_c` it writes.
pub(crate) fn stack_fused_view(
    a: &Tensor,
    stack_w: &LinearWeights,
    stack_c: &Tensor,
    widths: &[usize],
) -> Result<Option<Tensor>> {
    let m = a.shape()[0];
    let n_total = stack_w.out_features();
    if widths.iter().sum::<usize>() != n_total || !skinny::dense_smallm_routes(m) {
        return Ok(None);
    }
    // GGUF and non-affine (e.g. MXFP8) stacks go out as their slices.
    let LinearWeights::Affine(stack_w) = stack_w else {
        return Ok(None);
    };
    if stack_w.mode() != QuantMode::Affine || stack_w.lora.is_some() {
        return Ok(None);
    }
    // Fusing is bit-identical only when the stack and every slice choose
    // the same skinny variant; staged and register-A reduce in different
    // f32 orders.
    let fused = match stack_w.bits {
        4 => {
            let walk_ok =
                skinny::q4_block_walk_ok(stack_w.in_features(), stack_w.group_size);
            skinny::stack_route_uniform(m, n_total, widths, walk_ok)
        }
        // A `--q8-dense` stack: the Q8 kernel's choice for a bf16 output
        // depends on m and the packing only, never on the width, so the
        // stack and its slices always take the same variant (the per-slice
        // `project_mat` route, whose packing condition this repeats).
        8 => {
            stack_w.group_size.is_multiple_of(8)
                && stack_w.in_features().is_multiple_of(8)
                && stack_c.dtype() == DType::BF16
        }
        _ => false,
    };
    if !fused {
        return Ok(None);
    }
    Ok(Some(stack_c.view(0, &[m, n_total])?))
}

/// Minimum total output columns for routing dense INT8 NAX prefill projections
/// (below 512, e.g. `hc_*_down` at `N = 256, K = 8192` or GDN `a/b` at `N = 32`,
/// activation quantization bandwidth or low N-tile parallelism favors fused/split-K).
#[cfg(target_os = "linux")]
const I8_DENSE_MIN_N: usize = 512;

/// Minimum row count `M` for routing affine Q4/Q8 dense projections to the
/// 2x INT8 NAX `64 N x 128 M` GEMM (`gemm_q{4,8}_nt_nax_i8_m128`). Below 128
/// rows a single 128-row tile underfills the 8 subgroups and fused/skinny wins.
#[cfg(target_os = "linux")]
const AFFINE_I8_DENSE_MIN_M: usize = 128;

/// Projects an already-stacked weight group as one skinny GEMM when eligible
/// and splits the result into the slice outputs; otherwise dispatches the
/// corresponding per-slice projections. Keeping both arms here prevents the
/// fused and fallback projection lists from drifting.
///
/// On Vulkan a stack that could go out fused at a register-A row count goes
/// out as its slices instead (`skinny::stack_as_slices`): dispatches of one
/// level, the smallest first, each writing its own output, so the level that
/// splits the fused output is not encoded. The bits are the fused stack's
/// (`stack_fused_view` admits a stack only where they are).
pub(crate) fn project_stack_or_slices<const N: usize>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    stack_w: &LinearWeights,
    stack_c: &Tensor,
    projections: [(&LinearWeights, &Tensor); N],
    scratch: &Tensor,
) -> Result<()> {
    let m = a.shape()[0];
    if gguf_project_sets(ctx, pass, a, &projections)? {
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    if m > qwen_gguf::GEMV_MAX_ROWS_WIDE
        && qwen_gguf::i8_q4k_dense_enabled(ctx)
        && a.dtype() == DType::BF16
        && a.shape().len() == 2
        && a.shape()[1].is_multiple_of(256)
        && qwen_gguf::gemm_q4_k_i8_scratch_bytes(m, a.shape()[1])
            .is_some_and(|need| scratch.byte_len() >= need)
        && projections.iter().all(|(w, out)| {
            out.dtype() == DType::BF16
                && w.gguf().is_some_and(|g| {
                    !g.parts.is_empty()
                        && g.parts.iter().all(|p| {
                            p.ty == crate::gguf::GgmlType::Q4K
                                && p.layout
                                    == crate::kernels::glm53::QWeightLayout::RowMajor
                                && p.t.binding().1.is_multiple_of(2)
                                && p.cols == a.shape()[1]
                        })
                })
        })
        && projections.iter().map(|(w, _)| w.out_features()).sum::<usize>()
            >= I8_DENSE_MIN_N
    {
        let mut sets = Vec::with_capacity(N);
        for (w, out) in projections {
            if let Some(g) = w.gguf() {
                sets.push((g.parts.as_slice(), out));
            }
        }
        qwen_gguf::gemm_q4_k_i8_sets(ctx, pass, a, &sets, scratch)?;
        return apply_linear_sets_lora(ctx, pass, a, &projections, m);
    }
    #[cfg(target_os = "linux")]
    if m > qwen_gguf::GEMV_MAX_ROWS_WIDE
        && qwen_gguf::i8_dense_enabled(ctx)
        && a.dtype() == DType::BF16
        && a.shape().len() == 2
        && a.shape()[1].is_multiple_of(64)
        && qwen_gguf::gemm_q8_0_i8_scratch_bytes(m, a.shape()[1])
            .is_some_and(|need| scratch.byte_len() >= need)
        && projections.iter().all(|(w, out)| {
            out.dtype() == DType::BF16
                && w.gguf().is_some_and(|g| {
                    !g.parts.is_empty()
                        && g.parts.iter().all(|p| {
                            p.ty == crate::gguf::GgmlType::Q8_0
                                && p.cols == a.shape()[1]
                        })
                })
        })
        && projections.iter().map(|(w, _)| w.out_features()).sum::<usize>()
            >= I8_DENSE_MIN_N
    {
        let mut sets = Vec::with_capacity(N);
        for (w, out) in projections {
            if let Some(g) = w.gguf() {
                sets.push((g.parts.as_slice(), out));
            }
        }
        qwen_gguf::gemm_q8_0_i8_sets(ctx, pass, a, &sets, scratch)?;
        return apply_linear_sets_lora(ctx, pass, a, &projections, m);
    }
    #[cfg(target_os = "linux")]
    if m >= AFFINE_I8_DENSE_MIN_M
        && quant::affine_i8_dense_enabled(ctx)
        && a.dtype() == DType::BF16
        && a.shape().len() == 2
        && quant::i8_b_qs_scratch_bytes(m, a.shape()[1])
            .is_some_and(|need| scratch.byte_len() >= need)
    {
        let mut i8_sets: Vec<(&QuantWeights, &Tensor)> = Vec::with_capacity(N);
        let mut i8_linear: Vec<(&LinearWeights, &Tensor)> = Vec::with_capacity(N);
        let mut rest: Vec<(&LinearWeights, &Tensor)> = Vec::new();
        let mut total_i8_n = 0usize;
        for (w, out) in projections {
            if let LinearWeights::Affine(qw) = w
                && qw.out_features() >= 256
                && quant::affine_i8_dense_takes(a, qw, out)
            {
                total_i8_n += qw.out_features();
                i8_sets.push((qw, out));
                i8_linear.push((w, out));
            } else {
                rest.push((w, out));
            }
        }
        if !i8_sets.is_empty() && total_i8_n >= I8_DENSE_MIN_N {
            quant::gemm_quant_i8_sets(ctx, pass, a, &i8_sets, scratch)?;
            apply_linear_sets_lora(ctx, pass, a, &i8_linear, m)?;
            for (w, out) in rest {
                project_mat(ctx, pass, a, w, out, scratch)?;
            }
            return Ok(());
        }
    }
    let widths: [usize; N] = std::array::from_fn(|i| projections[i].1.numel() / m);
    #[cfg(target_os = "linux")]
    if N >= 2 && skinny::dense_smallm_routes(m) {
        let affine_sets: Option<Vec<(&QuantWeights, &Tensor)>> = projections
            .iter()
            .map(|(w, out)| w.affine().ok().map(|aw| (aw, *out)))
            .collect();
        if let Some(sets) = affine_sets
            && skinny::gemm_skinny_cmat_sets(ctx, pass, a, &sets)?
        {
            return apply_linear_sets_lora(ctx, pass, a, &projections, m);
        }
    }
    if skinny::stack_as_slices(m)
        && stack_fused_view(a, stack_w, stack_c, &widths)?.is_some()
    {
        let mut order: [usize; N] = std::array::from_fn(|i| i);
        order.sort_by_key(|&i| widths[i]);
        for i in order {
            let (w, out) = projections[i];
            project_mat(ctx, pass, a, w, out, scratch)?;
        }
        return Ok(());
    }
    if let Some(c) = project_stack_fused(ctx, pass, a, stack_w, stack_c, &widths)? {
        pass.level_barrier(&[&c])?;
        let outs: [&Tensor; N] = std::array::from_fn(|i| projections[i].1);
        split_cols_bf16(ctx, pass, &c, &outs)?;
        return Ok(());
    }

    for (w, out) in projections {
        project_mat(ctx, pass, a, w, out, scratch)?;
    }
    Ok(())
}

/// Dispatches a GEMM on the projection's storage precision; quantized weights
/// stage a bf16 dequant into `scratch` first (see `quant::gemm_q4_bf16_nt`),
/// unless the site routes to a skinny small-m kernel (4- and 8-bit) or, on
/// Vulkan, to the GEMM that dequantizes in its loop (`quant::fused_route`:
/// the staged route's weights, K split where that is faster, for the chunks
/// where it is the faster). Every route ends with one dispatch writing `c`;
/// ordering after it is the caller's (the dequant staging carries its own
/// internal barrier).
pub(crate) fn project_mat(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &LinearWeights,
    c: &Tensor,
    scratch: &Tensor,
) -> Result<()> {
    let m = a.shape()[0];
    let w = match w {
        LinearWeights::Affine(w) => w,
        LinearWeights::Gguf(g) => return gguf_project_mat(ctx, pass, a, g, c, scratch),
    };
    project_mat_affine_base(ctx, pass, a, w, c, scratch, m)?;
    if let Some(ref lora) = w.lora {
        crate::lora::apply_lora_single(
            ctx,
            pass,
            lora,
            a,
            c,
            m,
            w.in_features(),
            w.out_features(),
        )?;
    }
    Ok(())
}

fn project_mat_affine_base(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    scratch: &Tensor,
    m: usize,
) -> Result<()> {
    if skinny::dense_smallm_routes(m) {
        #[cfg(target_os = "linux")]
        match w.mode() {
            QuantMode::Mxfp8 => {
                return mlx_ext::mlx_gemv_mxfp8(
                    ctx,
                    pass,
                    &w.codes,
                    &w.scales,
                    w.in_features(),
                    w.out_features(),
                    a,
                    c,
                );
            }
            QuantMode::Affine if matches!(w.bits, 2 | 3 | 5 | 6) => {
                return mlx_ext::mlx_gemv_ext(
                    ctx,
                    pass,
                    &w.codes,
                    &w.scales,
                    &w.biases,
                    w.bits,
                    w.group_size,
                    w.in_features(),
                    w.out_features(),
                    a,
                    c,
                );
            }
            _ => {}
        }
        if w.mode() == QuantMode::Affine && w.bits == 4 {
            return skinny::gemm_skinny_q4_nt(ctx, pass, a, w, c);
        }
        if w.mode() == QuantMode::Affine
            && w.bits == 8
            && w.group_size.is_multiple_of(8)
            && w.in_features().is_multiple_of(8)
        {
            return skinny::gemm_skinny_q8_nt(ctx, pass, a, w, c);
        }
    }
    #[cfg(target_os = "linux")]
    if m >= AFFINE_I8_DENSE_MIN_M
        && w.out_features() >= I8_DENSE_MIN_N
        && quant::affine_i8_dense_enabled(ctx)
        && quant::affine_i8_dense_takes(a, w, c)
        && quant::i8_b_qs_scratch_bytes(m, w.in_features())
            .is_some_and(|need| scratch.byte_len() >= need)
    {
        return quant::gemm_quant_i8_nt(ctx, pass, a, w, c, scratch);
    }
    #[cfg(target_os = "linux")]
    if ctx.matrix_units()
        && let Some(tile) = quant::fused_route(a, w, c)
    {
        return quant::gemm_quant_fused_nt(ctx, pass, a, w, c, tile);
    }
    quant::gemm_quant_bf16_nt(ctx, pass, a, w, c, scratch)
}

/// [`project_mat`] for GGUF weights: up to four rows by the GEMV (every
/// part of a stack into its columns), more by the bfloat16 GEMM over the
/// weight dequantized into `scratch` (one part: `c` holds whole rows of it).
fn gguf_project_mat(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    g: &GgufLinear,
    c: &Tensor,
    scratch: &Tensor,
) -> Result<()> {
    let m = a.shape()[0];
    if m <= qwen_gguf::GEMV_MAX_ROWS {
        return gguf_gemv_sets(ctx, pass, a, &[(g, c)], m);
    }
    let wide_ok = m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
        && g.parts.iter().all(|p| qwen_gguf::gemv_supports_part(ctx, p, a, m));
    if wide_ok {
        return gguf_gemv_sets(ctx, pass, a, &[(g, c)], m);
    }
    #[cfg(target_os = "linux")]
    if gguf_project_sets_cmat_chunked(ctx, pass, a, &[(g, c)], m)? {
        return Ok(());
    }
    // Repacked Q8_0 weights cannot take the raw dequant/sgemm fallbacks
    // below: use the INT8 prefill GEMM when eligible, else chunk through
    // the repacked decode GEMV (m <= 8 per dispatch).
    #[cfg(target_os = "linux")]
    if g.parts
        .iter()
        .any(|p| p.layout == crate::kernels::glm53::QWeightLayout::Q8_0NaxTile16x32)
    {
        let (n, k) = (g.out_features(), g.in_features());
        if qwen_gguf::i8_dense_enabled(ctx)
            && c.dtype() == DType::BF16
            && a.dtype() == DType::BF16
            && a.shape().len() == 2
            && k.is_multiple_of(32)
            && !g.parts.is_empty()
            && g.parts.iter().all(|p| p.ty == crate::gguf::GgmlType::Q8_0)
            && qwen_gguf::gemm_q8_0_i8_scratch_bytes(m, k)
                .is_some_and(|need| scratch.byte_len() >= need)
        {
            qwen_gguf::gemm_q8_0_i8_sets(
                ctx,
                pass,
                a,
                &[(g.parts.as_slice(), c)],
                scratch,
            )?;
            return apply_gguf_linear_lora(ctx, pass, g, a, c, m);
        }
        for r in (0..m).step_by(qwen_gguf::GEMV_MAX_ROWS_WIDE) {
            let rows = (m - r).min(qwen_gguf::GEMV_MAX_ROWS_WIDE);
            let a_r = a.view(r * k, &[rows, k])?;
            let c_r = c.view(r * n, &[rows * n])?;
            gguf_gemv_sets(ctx, pass, &a_r, &[(g, &c_r)], rows)?;
        }
        return Ok(());
    }
    let (n, k) = (g.out_features(), g.in_features());
    #[cfg(target_os = "linux")]
    if qwen_gguf::i8_q4k_dense_enabled(ctx)
        && n >= I8_DENSE_MIN_N
        && c.dtype() == DType::BF16
        && a.dtype() == DType::BF16
        && a.shape().len() == 2
        && k.is_multiple_of(256)
        && !g.parts.is_empty()
        && g.parts.iter().all(|p| {
            p.ty == crate::gguf::GgmlType::Q4K
                && p.layout == crate::kernels::glm53::QWeightLayout::RowMajor
                && p.t.binding().1.is_multiple_of(2)
                && p.cols == k
        })
        && qwen_gguf::gemm_q4_k_i8_scratch_bytes(m, k)
            .is_some_and(|need| scratch.byte_len() >= need)
    {
        qwen_gguf::gemm_q4_k_i8_sets(
            ctx,
            pass,
            a,
            &[(g.parts.as_slice(), c)],
            scratch,
        )?;
        return apply_gguf_linear_lora(ctx, pass, g, a, c, m);
    }
    #[cfg(target_os = "linux")]
    if qwen_gguf::i8_dense_enabled(ctx)
        && n >= I8_DENSE_MIN_N
        && c.dtype() == DType::BF16
        && a.dtype() == DType::BF16
        && a.shape().len() == 2
        && k.is_multiple_of(64)
        && !g.parts.is_empty()
        && g.parts.iter().all(|p| p.ty == crate::gguf::GgmlType::Q8_0)
        && qwen_gguf::gemm_q8_0_i8_scratch_bytes(m, k)
            .is_some_and(|need| scratch.byte_len() >= need)
    {
        qwen_gguf::gemm_q8_0_i8_sets(
            ctx,
            pass,
            a,
            &[(g.parts.as_slice(), c)],
            scratch,
        )?;
        return apply_gguf_linear_lora(ctx, pass, g, a, c, m);
    }
    let direct_bf16 = |p: &qwen_gguf::QWeight| {
        p.ty == crate::gguf::GgmlType::Bf16 && p.row_bytes == p.cols * 2
    };
    // Non-matrix-unit GPUs (M4, M1, RDNA): fused FP16-FMA tiled GEMM straight
    // from the GGUF blocks into the destination columns (no dequant staging or
    // column copy).
    if qwen_gguf::use_g16_kernels(ctx)
        && k.is_multiple_of(32)
        && g.parts.iter().all(|p| qwen_gguf::sgemm_supports_type(p.ty))
    {
        let mut off = 0;
        for p in &g.parts {
            qwen_gguf::sgemm_part(ctx, pass, a, p, c, m, k, n, off)?;
            off += p.rows;
        }
        return apply_gguf_linear_lora(ctx, pass, g, a, c, m);
    }
    // A stack into bfloat output (the indexer's q | k): each part by the
    // GEMM into the staging past its weights (or straight from contiguous
    // BF16 weights without a staging copy), then into its columns.
    let largest = g
        .parts
        .iter()
        .map(|p| if direct_bf16(p) { p.rows * m } else { p.rows * (k + m) })
        .max()
        .unwrap_or(0);
    if g.parts.len() > 1 && c.dtype() == DType::BF16 && scratch.numel() >= largest {
        let mut off = 0;
        for p in &g.parts {
            let out = if direct_bf16(p) {
                let out = scratch.view(0, &[m, p.rows])?;
                crate::kernels::gemm::gemm_bf16_nt_raw(ctx, pass, a, p, &out)?;
                out
            } else {
                let staged = scratch.view(0, &[p.rows, k])?;
                let out = scratch.view(p.rows * k, &[m, p.rows])?;
                qwen_gguf::dequant_bf16(ctx, pass, p, &staged)?;
                pass.level_barrier(&[&staged])?;
                crate::kernels::gemm::gemm_bf16_nt_prefill(
                    ctx, pass, a, &staged, &out,
                )?;
                out
            };
            pass.level_barrier(&[&out])?;
            qwen_gguf::copy_cols_bf16(ctx, pass, &out, c, m, p.rows, n, off)?;
            pass.level_barrier(&[c])?;
            off += p.rows;
        }
        return apply_gguf_linear_lora(ctx, pass, g, a, c, m);
    }
    // Single contiguous BF16 weight into BF16 output: read weights directly
    // (no dequant staging copy, no scratch contention, no barrier against
    // sibling projections).
    if g.parts.len() == 1 && c.dtype() == DType::BF16 && direct_bf16(&g.parts[0]) {
        crate::kernels::gemm::gemm_bf16_nt_raw(ctx, pass, a, &g.parts[0], c)?;
        return apply_gguf_linear_lora(ctx, pass, g, a, c, m);
    }
    // The GEMM writes one part's whole bfloat16 rows from a staged copy:
    // anything else (f32 output, a weight larger than the staging, the LM
    // head of a batched step) falls back to GEMV four rows at a time
    // (single-pass wide/CMAT cases up to GEMV_MAX_ROWS_CMAT already returned
    // early above via `gemv_supports_part`).
    if g.parts.len() != 1 || c.dtype() != DType::BF16 || scratch.numel() < n * k {
        for r in (0..m).step_by(qwen_gguf::GEMV_MAX_ROWS) {
            let rows = (m - r).min(qwen_gguf::GEMV_MAX_ROWS);
            let a_r = a.view(r * k, &[rows, k])?;
            let c_r = c.view(r * n, &[rows * n])?;
            gguf_gemv_sets(ctx, pass, &a_r, &[(g, &c_r)], rows)?;
        }
        return Ok(());
    }
    let w = &g.parts[0];
    ensure!(scratch.dtype() == DType::BF16, "dequant scratch is {:?}", scratch.dtype());
    let staged = scratch.view(0, &[n, k])?;
    qwen_gguf::dequant_bf16(ctx, pass, w, &staged)?;
    pass.level_barrier(&[&staged])?;
    crate::kernels::gemm::gemm_bf16_nt_prefill(ctx, pass, a, &staged, c)?;
    apply_gguf_linear_lora(ctx, pass, g, a, c, m)?;
    pass.level_barrier(&[c])
}

/// Decode-side MoE intermediates: the router distribution and the top-k
/// expert projections, all device-resident (no readback per step).
pub(crate) struct MoeScratch {
    pub router_logits: Tensor,
    pub indices: Tensor,
    /// The routed ids as expert-cache slots (`MoeWeights::slot_of`); aliases
    /// `indices` when the experts are resident.
    pub slots: Tensor,
    pub scores: Tensor,
    /// Zero-initialized atomic counter used by the fused Level-0 MoE router +
    /// top-K dispatch on Linux (reset by the last exiting router workgroup).
    #[cfg(target_os = "linux")]
    pub router_done: Tensor,
    pub act: Tensor,
    pub shared_out: Tensor,
    pub shared_gate: Tensor,
}

impl MoeScratch {
    pub fn new(ctx: &MetalContext, dims: &MoeDims) -> Result<Self> {
        let (e, k, i, h) =
            (dims.num_experts, dims.top_k, dims.moe_intermediate, dims.hidden);
        Ok(Self {
            router_logits: Tensor::zeros(ctx, &[e], DType::F32)?,
            indices: Tensor::zeros(ctx, &[k], DType::U32)?,
            slots: Tensor::zeros(ctx, &[k], DType::U32)?,
            scores: Tensor::zeros(ctx, &[k], DType::F32)?,
            #[cfg(target_os = "linux")]
            router_done: Tensor::zeros(ctx, &[1], DType::U32)?,
            act: Tensor::zeros(ctx, &[k, i], DType::BF16)?,
            shared_out: Tensor::zeros(ctx, &[h], DType::BF16)?,
            shared_gate: Tensor::zeros(ctx, &[1], DType::F32)?,
        })
    }
}

/// GPU-resident MoE prefill intermediates (capacity-sized, viewed per chunk):
/// the router distribution, the counting-sort state, the sentinel-padded block
/// maps, and the expert-slot activations (`S = m·top_k` rows).
pub(crate) struct PrefillMoeScratch {
    pub router_logits: Tensor,
    pub shared_out: Tensor,
    pub shared_gate: Tensor,
    pub indices: Tensor,
    /// The routed ids as expert-cache slots for the small-m kernels
    /// (`MoeWeights::slot_of`; the grouped route remaps in its block map).
    pub slots: Tensor,
    pub scores: Tensor,
    pub counts: Tensor,
    pub cursors: Tensor,
    pub offsets: Tensor,
    pub tile_offsets: Tensor,
    pub ids_sorted: Tensor,
    pub slot_of: Tensor,
    pub blocks_gu: Tensor,
    pub blocks_dn: Tensor,
    pub gx: Tensor,
    /// `[S, inter]` expert gate / up outputs (grouped route only).
    pub eg: Tensor,
    pub eu: Tensor,
    /// `[S, inter]` expert activations `silu(gate) * up`, one row per
    /// routed pair; both routes' down input.
    pub ea: Tensor,
    /// `[S, h]` expert down outputs (grouped route; the small-m route
    /// combines in-kernel).
    pub ed: Tensor,
    /// Row-tile capacity bound `ceil(S/T) + min(E, S)` at `tile.rows()` —
    /// covers any expert split without a readback; block-map slots past the
    /// real count carry the sentinel the grouped GEMM kernels skip.
    pub tile_capacity: usize,
    /// The grouped-GEMM row-tile config `tile_capacity` was computed at: the
    /// policy's alloc tile for the backing scratch (the sizing bound), the
    /// policy's per-chunk answer for a chunk view.
    pub tile: quant::MoeTile,
    /// The grouped prefill of GGUF experts (`qwen_gguf::moe_grouped`).
    pub gguf: Option<qwen_gguf::MoeGroupScratch>,
    /// The chunk's grouped-MoE execution route: block-mapped grouped GEMM at
    /// `tile`, or the small-m GEMV fast path. Set together with
    /// `tile`/`tile_capacity` in [`Self::chunk`]; `prefill_moe` re-checks it
    /// against the fixed shipped policy (the desync guard).
    pub route: quant::MoeRoute,
}

/// A row-prefix view of `t` (same buffer, leading dimension shrunk to `m`).
pub(crate) fn prefix_rows(t: &Tensor, m: usize) -> Result<Tensor> {
    let mut shape = t.shape().to_vec();
    shape[0] = m;
    t.view(0, &shape)
}

impl PrefillMoeScratch {
    /// Capacity-sized buffers for chunks of up to `m` rows.
    pub fn new(ctx: &MetalContext, dims: &MoeDims, m: usize) -> Result<Self> {
        let (e, k, mi, h) =
            (dims.num_experts, dims.top_k, dims.moe_intermediate, dims.hidden);
        let bf = DType::BF16;
        let u32t = DType::U32;
        let moe_policy = quant::moe_tile_mroute_table();
        let s_total = m * k;
        // Sized at the policy's alloc tile: cap is monotone nonincreasing in
        // tile rows, so the smallest tile the policy can emit bounds every
        // m-routed chunk's map.
        let alloc_tile = moe_policy.alloc_tile();
        // Tail chunks have S < E: bounding the partial-tile term by min(E, S)
        // keeps the sentinel share sane on short tails.
        let cap = s_total.div_ceil(alloc_tile.rows()) + e.min(s_total);
        // GGUF experts take their own grouped GEMMs (`gguf`) or the gathers:
        // the affine route's staging is one row each (~0.6 GB less at a
        // 4096-row chunk).
        let slots = if dims.gguf_down_cols.is_some() { 1 } else { s_total };
        Ok(Self {
            router_logits: Tensor::zeros(ctx, &[m, e], bf)?,
            shared_out: Tensor::zeros(ctx, &[m, h], bf)?,
            shared_gate: Tensor::zeros(ctx, &[m], bf)?,
            indices: Tensor::zeros(ctx, &[m, k], u32t)?,
            slots: Tensor::zeros(ctx, &[m, k], u32t)?,
            scores: Tensor::zeros(ctx, &[m, k], DType::F32)?,
            counts: Tensor::zeros(ctx, &[e], u32t)?,
            cursors: Tensor::zeros(ctx, &[e], u32t)?,
            offsets: Tensor::zeros(ctx, &[e + 1], u32t)?,
            tile_offsets: Tensor::zeros(ctx, &[e + 1], u32t)?,
            ids_sorted: Tensor::zeros(ctx, &[s_total], u32t)?,
            slot_of: Tensor::zeros(ctx, &[m, k], u32t)?,
            blocks_gu: Tensor::zeros(ctx, &[cap * (mi / 64) * 4], u32t)?,
            blocks_dn: Tensor::zeros(ctx, &[cap * (h / 64) * 4], u32t)?,
            gx: Tensor::zeros(ctx, &[slots, h], bf)?,
            eg: Tensor::zeros(ctx, &[slots, mi], bf)?,
            eu: Tensor::zeros(ctx, &[slots, mi], bf)?,
            ea: Tensor::zeros(ctx, &[s_total, mi], bf)?,
            ed: Tensor::zeros(ctx, &[slots, h], bf)?,
            tile_capacity: cap,
            tile: alloc_tile,
            gguf: if ctx.matrix_units() || qwen_gguf::use_g16_kernels(ctx) {
                dims.gguf_down_cols
                    .map(|cols| {
                        qwen_gguf::MoeGroupScratch::new(ctx, s_total, e, cols, h)
                    })
                    .transpose()?
            } else {
                None
            },
            route: quant::MoeRoute::Grouped(alloc_tile),
        })
    }

    /// Per-chunk views (`S = m·top_k` slot rows, the chunk's own row-tile
    /// capacity bound). `moe_build_blocks` rewrites the whole view. Wider
    /// execution tiles consume a shorter prefix, so stale tiles from a larger
    /// previous chunk stay unreachable.
    pub fn chunk(&self, m: usize) -> Result<Self> {
        let e = self.counts.numel();
        let k = self.indices.shape()[1];
        let s_total = m * k;
        // Set route, tile, and capacity together. The GEMV route retains
        // bounded unused block-map views.
        let policy = quant::moe_tile_mroute_table();
        let route = policy.route_for(m);
        let tile = match route {
            quant::MoeRoute::Grouped(tile) => tile,
            quant::MoeRoute::SmallmGemv => policy.alloc_tile(),
        };
        let cap = s_total.div_ceil(tile.rows()) + e.min(s_total);
        let slot_rows = |t: &Tensor| prefix_rows(t, s_total.min(t.shape()[0]));
        let block_view = |t: &Tensor| {
            let words_per_tile = t.numel() / self.tile_capacity;
            t.view(0, &[cap * words_per_tile])
        };
        Ok(Self {
            router_logits: prefix_rows(&self.router_logits, m)?,
            shared_out: prefix_rows(&self.shared_out, m)?,
            shared_gate: prefix_rows(&self.shared_gate, m)?,
            indices: prefix_rows(&self.indices, m)?,
            slots: prefix_rows(&self.slots, m)?,
            scores: prefix_rows(&self.scores, m)?,
            counts: self.counts.view(0, self.counts.shape())?,
            cursors: self.cursors.view(0, self.cursors.shape())?,
            offsets: self.offsets.view(0, self.offsets.shape())?,
            tile_offsets: self.tile_offsets.view(0, self.tile_offsets.shape())?,
            ids_sorted: self.ids_sorted.view(0, &[s_total])?,
            slot_of: prefix_rows(&self.slot_of, m)?,
            blocks_gu: block_view(&self.blocks_gu)?,
            blocks_dn: block_view(&self.blocks_dn)?,
            gx: slot_rows(&self.gx)?,
            eg: slot_rows(&self.eg)?,
            eu: slot_rows(&self.eu)?,
            ea: slot_rows(&self.ea)?,
            ed: slot_rows(&self.ed)?,
            tile_capacity: cap,
            tile,
            route,
            gguf: self.gguf.clone(),
        })
    }
}

/// The prefill router's projection: `x` `[m, h]` through the router `gate`
/// into `logits` `[m, E]` (bf16), on the route `project_mat` picks for `m`.
/// [`prefill_moe`] and the cross-layer prediction log
/// (`Qwen4ExpModel::enable_expert_prediction`) both route through here and
/// [`router_select_rows`], so a prediction runs the real router's kernels.
pub(crate) fn router_project_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &LinearWeights,
    x: &Tensor,
    logits: &Tensor,
    dequant: &Tensor,
) -> Result<()> {
    project_mat(ctx, pass, x, gate, logits, dequant)
}

/// The prefill routing decision over `logits` `[m, E]`: per-row softmax,
/// top-k into `indices`/`scores` `[m, k]`, renormalised when the model
/// says so.
pub(crate) fn router_select_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dims: &MoeDims,
    logits: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
) -> Result<()> {
    moe::moe_router_topk_rows(ctx, pass, logits, indices, scores, dims.norm_topk_prob)
}

/// The decode routing decision over `logits` `[E]` (see
/// [`router_select_rows`]).
pub(crate) fn router_select_decode(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dims: &MoeDims,
    logits: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
) -> Result<()> {
    moe::moe_router_topk(ctx, pass, logits, indices, scores, dims.norm_topk_prob)
}

/// The per-chunk tensors the prefill FFN reads and writes.
pub(crate) struct PrefillMoeIo<'a> {
    /// `[m, h]` FFN input.
    pub x: &'a Tensor,
    /// `[m, h]` FFN output (routed experts plus the gated shared expert).
    pub out: &'a Tensor,
    /// Fused-stack GEMM staging (see `project_stack_or_slices`).
    pub stack: &'a Tensor,
    pub mlp_gate: &'a Tensor,
    pub mlp_up: &'a Tensor,
    pub mlp_act: &'a Tensor,
    /// Dequant staging for the batched fallback GEMM.
    pub dequant: &'a Tensor,
    /// Optional fused in-place hyper-connection inject epilogue target.
    pub hc_inject: Option<qwen_gguf::HcInjectTarget<'a>>,
}

#[cfg(target_os = "linux")]
#[inline]
fn qwen_hc_unfused_env() -> bool {
    crate::env_tuning::knobs().qwen_hc_unfused
}

/// Whether chunked `moe_smallm_q4` execution is enabled for `m = 9..=16` on
/// Linux (`LILY_MOE_SMALLM_M16`, default on).
#[cfg(target_os = "linux")]
fn moe_smallm_m16_enabled() -> bool {
    crate::kernels::moe_dispatch::moe_smallm_m16_enabled()
}

/// The prefill MoE FFN, GPU-resident end to end: router GEMM → per-row
/// softmax/top-k → then either (grouped route, m > 8) counting sort
/// (histogram, serial scans, atomic scatter) → GPU-built block map
/// (sentinel-padded to a readback-free capacity bound) → grouped expert GEMMs
/// → per-row combine with the gated shared-expert add, or (small-m route, m <= 8,
/// and chunked slices of <= 8 rows on Linux for m = 9..=16 when
/// `LILY_MOE_SMALLM_M16` is enabled) the two fused small-batch expert kernels
/// (gate + up + SwiGLU; down + combine + shared add per row), the batched
/// shape of the decode gathers. No host round-trip and no per-layer
/// allocations, so the whole chunk stays in one command buffer.
/// Returns `true` when `io.hc_inject` was fused directly into `hyper`.
pub(crate) fn prefill_moe(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dims: &MoeDims,
    moe_w: &MoeWeights,
    io: &PrefillMoeIo<'_>,
    ms: &PrefillMoeScratch,
) -> Result<bool> {
    let m = io.x.shape()[0];
    let (e, top_k, inter) = (dims.num_experts, dims.top_k, dims.moe_intermediate);
    let h = dims.hidden;
    let policy = quant::moe_tile_mroute_table();
    // Desync guard, extended to the route: the chunk view and this function
    // must agree on the policy's answer — a mismatch would consume block maps
    // scanned at another tile (dropping rows SILENTLY) or run the GEMV path
    // over unsorted state the grouped kernels needed.
    let s_slots = m * top_k;
    ensure!(
        ms.route == policy.route_for(m),
        "prefill MoE route desync: chunk m={m} carries route={} but the policy routes {}",
        ms.route.label(),
        policy.route_for(m).label(),
    );
    if let quant::MoeRoute::Grouped(tile) = ms.route {
        ensure!(
            ms.tile == tile
                && ms.tile_capacity
                    == s_slots.div_ceil(ms.tile.rows()) + e.min(s_slots),
            "prefill MoE tile desync: chunk m={m} carries tile={} cap={} but the policy routes {}",
            ms.tile.label(),
            ms.tile_capacity,
            tile.label(),
        );
    }
    // Level structure for a concurrent encoder (serial encoders ignore the
    // barriers): the shared expert depends only on `x`, so its projections
    // are encoded alongside the router and the two chains meet at the final
    // gated add.
    let shared = &moe_w.shared;
    // The shared expert's gate|up as one stacked GEMM when eligible: its
    // SwiGLU then reads the two halves in place (no split copy).
    let inter_s = io.mlp_gate.numel() / m;
    let stack_view =
        stack_fused_view(io.x, &shared.gate_up_proj, io.stack, &[inter_s, inter_s])?;
    // The route `project_mat` gives an 8-bit weight at a small m.
    if moe_w.expert_gate.gguf().is_some() {
        return gguf_prefill_moe(ctx, pass, dims, moe_w, io, ms);
    }
    let skinny_q8 = |w: &LinearWeights| {
        let LinearWeights::Affine(w) = w else { return false };
        w.mode() == QuantMode::Affine
            && skinny::dense_smallm_routes(m)
            && w.bits == 8
            && w.group_size.is_multiple_of(8)
            && w.in_features().is_multiple_of(8)
    };
    let stacked_gu = match stack_view {
        // Where the router, the stack and the shared gate all take the
        // small-m 8-bit kernel they go out together: one dispatch where the
        // backend does not overlap a level's dispatches (the same bits).
        Some(c)
            if skinny_q8(&moe_w.gate)
                && skinny_q8(&shared.gate_up_proj)
                && skinny_q8(&moe_w.shared_gate)
                && !moe_w.gate.has_lora()
                && !shared.gate_up_proj.has_lora()
                && !moe_w.shared_gate.has_lora() =>
        {
            skinny::gemm_skinny_q8_nt_sets(
                ctx,
                pass,
                io.x,
                &[
                    (moe_w.gate.affine()?, &ms.router_logits),
                    (shared.gate_up_proj.affine()?, &c),
                    (moe_w.shared_gate.affine()?, &ms.shared_gate),
                ],
            )?;
            Some(c)
        }
        Some(c)
            if skinny_q8(&shared.gate_up_proj)
                && skinny_q8(&moe_w.shared_gate)
                && !shared.gate_up_proj.has_lora()
                && !moe_w.shared_gate.has_lora() =>
        {
            router_project_rows(
                ctx,
                pass,
                &moe_w.gate,
                io.x,
                &ms.router_logits,
                io.dequant,
            )?;
            skinny::gemm_skinny_q8_nt_sets(
                ctx,
                pass,
                io.x,
                &[
                    (shared.gate_up_proj.affine()?, &c),
                    (moe_w.shared_gate.affine()?, &ms.shared_gate),
                ],
            )?;
            Some(c)
        }
        _ => {
            router_project_rows(
                ctx,
                pass,
                &moe_w.gate,
                io.x,
                &ms.router_logits,
                io.dequant,
            )?;
            let stacked_gu = project_stack_fused(
                ctx,
                pass,
                io.x,
                &shared.gate_up_proj,
                io.stack,
                &[inter_s, inter_s],
            )?;
            if stacked_gu.is_none() {
                #[cfg(target_os = "linux")]
                let batched_gu_i8 = io.x.shape()[0] >= AFFINE_I8_DENSE_MIN_M
                    && quant::affine_i8_dense_enabled(ctx)
                    && quant::i8_b_qs_scratch_bytes(io.x.shape()[0], io.x.shape()[1])
                        .is_some_and(|need| io.dequant.byte_len() >= need)
                    && match (&shared.gate_proj, &shared.up_proj) {
                        (LinearWeights::Affine(gw), LinearWeights::Affine(uw))
                            if gw.out_features() + uw.out_features()
                                >= I8_DENSE_MIN_N
                                && quant::affine_i8_dense_takes(
                                    io.x,
                                    gw,
                                    io.mlp_gate,
                                )
                                && quant::affine_i8_dense_takes(
                                    io.x, uw, io.mlp_up,
                                ) =>
                        {
                            quant::gemm_quant_i8_sets(
                                ctx,
                                pass,
                                io.x,
                                &[(gw, io.mlp_gate), (uw, io.mlp_up)],
                                io.dequant,
                            )?;
                            true
                        }
                        _ => false,
                    };
                #[cfg(not(target_os = "linux"))]
                let batched_gu_i8 = false;
                if !batched_gu_i8 {
                    project_mat(
                        ctx,
                        pass,
                        io.x,
                        &shared.gate_proj,
                        io.mlp_gate,
                        io.dequant,
                    )?;
                    project_mat(
                        ctx,
                        pass,
                        io.x,
                        &shared.up_proj,
                        io.mlp_up,
                        io.dequant,
                    )?;
                }
            }
            project_mat(
                ctx,
                pass,
                io.x,
                &moe_w.shared_gate,
                &ms.shared_gate,
                io.dequant,
            )?;
            stacked_gu
        }
    };
    pass.level_barrier(&[
        &ms.router_logits,
        io.stack,
        io.mlp_gate,
        io.mlp_up,
        &ms.shared_gate,
    ])?;
    router_select_rows(ctx, pass, dims, &ms.router_logits, &ms.indices, &ms.scores)?;
    match &stacked_gu {
        Some(gu) => silu_mul_rows_bf16(ctx, pass, gu, io.mlp_act)?,
        None => silu_mul_bf16(ctx, pass, io.mlp_gate, io.mlp_up, io.mlp_act)?,
    }
    pass.level_barrier(&[&ms.indices, &ms.scores, io.mlp_act])?;
    let slots = match &moe_w.slot_of {
        Some(table) => {
            resolve_experts(pass, moe_w, &ms.indices, s_slots)?;
            moe::moe_remap_slots(ctx, pass, &ms.indices, table, &ms.slots, s_slots)?;
            pass.level_barrier(&[&ms.slots])?;
            &ms.slots
        }
        None => &ms.indices,
    };
    project_mat(ctx, pass, io.mlp_act, &shared.down_proj, &ms.shared_out, io.dequant)?;

    let tile = match ms.route {
        quant::MoeRoute::Grouped(tile) => {
            #[cfg(target_os = "linux")]
            if let (Ok(gate_w), Ok(up_w), Ok(down_w)) = (
                moe_w.expert_gate.affine(),
                moe_w.expert_up.affine(),
                moe_w.expert_down.affine(),
            ) {
                let any_ext = matches!(gate_w.bits, 2 | 3 | 5 | 6)
                    || matches!(up_w.bits, 2 | 3 | 5 | 6)
                    || matches!(down_w.bits, 2 | 3 | 5 | 6);
                let all_ext = matches!(gate_w.bits, 2 | 3 | 5 | 6)
                    && up_w.bits == gate_w.bits
                    && matches!(down_w.bits, 2 | 3 | 5 | 6);
                let nax_grouped_ok = ctx.matrix_units()
                    && h.is_multiple_of(64)
                    && inter.is_multiple_of(64);
                if all_ext && ((m <= 16 && moe_smallm_m16_enabled()) || !nax_grouped_ok)
                {
                    mlx_ext::moe_mlx_gate_up_ext(
                        ctx,
                        pass,
                        &gate_w.codes,
                        &gate_w.scales,
                        &gate_w.biases,
                        &up_w.codes,
                        &up_w.scales,
                        &up_w.biases,
                        gate_w.bits,
                        gate_w.group_size,
                        h,
                        inter,
                        io.x,
                        slots,
                        &ms.ea,
                    )?;
                    pass.level_barrier(&[&ms.ea, &ms.shared_out])?;
                    mlx_ext::moe_mlx_down_combine_ext(
                        ctx,
                        pass,
                        &down_w.codes,
                        &down_w.scales,
                        &down_w.biases,
                        down_w.bits,
                        down_w.group_size,
                        inter,
                        h,
                        &ms.ea,
                        slots,
                        &ms.scores,
                        Some((&ms.shared_out, &ms.shared_gate)),
                        io.out,
                    )?;
                    return Ok(false);
                }
                if any_ext && !nax_grouped_ok {
                    anyhow::bail!(
                        "mixed {}/{}/{}-bit MoE prefill (m={m}) requires matrix units and 64-aligned dims (h={h}, inter={inter})",
                        gate_w.bits,
                        up_w.bits,
                        down_w.bits
                    );
                }
                if !any_ext
                    && io.x.binding().1.is_multiple_of(4)
                    && ms.ea.binding().1.is_multiple_of(4)
                    && ms.tile_offsets.numel() >= moe::MOE_SORTED_INDIRECT_WORDS
                    && ms.blocks_gu.numel()
                        >= moe::moe_sorted_nax_max_tiles(s_slots, e) * 4
                    && ms.blocks_dn.numel()
                        >= moe::moe_sorted_nax_max_tiles(s_slots, e) * 4
                    && moe::moe_sorted_nax_supported(
                        ctx, gate_w, up_w, down_w, e, h, inter, m, top_k,
                    )
                {
                    let indirect_args =
                        ms.tile_offsets.view(0, &[moe::MOE_SORTED_INDIRECT_WORDS])?;
                    let small_max =
                        moe::moe_sorted_small_max_rows(ctx, gate_w.bits, down_w.bits);
                    let plan = moe::moe_sort_tiles_t16(
                        ctx,
                        pass,
                        &ms.indices,
                        moe_w.slot_of.as_ref(),
                        &ms.ids_sorted,
                        &ms.slot_of,
                        &ms.blocks_gu,
                        &ms.blocks_dn,
                        &indirect_args,
                        e,
                        top_k,
                        inter,
                        h,
                        small_max,
                    )?;
                    pass.memory_barrier_indirect()?;
                    moe::moe_sorted_nax_gate_up(
                        ctx,
                        pass,
                        gate_w,
                        up_w,
                        inter,
                        io.x,
                        &ms.ids_sorted,
                        &ms.ea,
                        &ms.blocks_gu,
                        &ms.blocks_dn,
                        &indirect_args,
                        plan,
                    )?;
                    pass.level_barrier(&[&ms.ea])?;
                    moe::moe_sorted_nax_down(
                        ctx,
                        pass,
                        down_w,
                        h,
                        &ms.ea,
                        &ms.ed,
                        &ms.blocks_gu,
                        &ms.blocks_dn,
                        &indirect_args,
                        s_slots,
                        plan,
                    )?;
                    pass.level_barrier(&[&ms.ed, &ms.shared_out])?;
                    if !qwen_hc_unfused_env()
                        && let Some(hc) = io.hc_inject
                        && h.is_multiple_of(4)
                        && hc.g > 0
                    {
                        moe::moe_combine_rows_gate_add_hc_inject(
                            ctx,
                            pass,
                            &ms.ed,
                            &ms.slot_of,
                            &ms.scores,
                            &ms.shared_out,
                            &ms.shared_gate,
                            hc.hyper,
                            hc.inj,
                            hc.g,
                            top_k,
                        )?;
                        return Ok(true);
                    }
                    moe::moe_combine_rows_gate_add(
                        ctx,
                        pass,
                        &ms.ed,
                        &ms.slot_of,
                        &ms.scores,
                        &ms.shared_out,
                        &ms.shared_gate,
                        io.out,
                        top_k,
                    )?;
                    return Ok(false);
                }
                if !any_ext
                    && moe_smallm_m16_enabled()
                    && moe::moe_smallm_chunked_supported(
                        gate_w, up_w, down_w, h, inter, m, top_k,
                    )
                {
                    // Chunk into slices of MOE_SMALLM_MAX_M = 8 (4 dispatches + 1
                    // barrier vs Grouped's 10 dispatches + 6 barriers; also takes
                    // precedence over opt-in LILY_INT8_MOE=1 for m = 9..=16). Chunk
                    // 0 has 8 rows, outside hc_inject's 2..=4 range, so return
                    // Ok(false) and let the caller run one hc_inject_bf16 over m.
                    moe::moe_smallm_chunked(
                        ctx,
                        pass,
                        gate_w,
                        up_w,
                        down_w,
                        h,
                        inter,
                        io.x,
                        slots,
                        &ms.scores,
                        &ms.ea,
                        &ms.shared_out,
                        &ms.shared_gate,
                        io.out,
                        m,
                        top_k,
                    )?;
                    return Ok(false);
                }
            }
            tile
        }
        quant::MoeRoute::SmallmGemv => {
            let (gate_w, up_w, down_w) = (
                moe_w.expert_gate.affine()?,
                moe_w.expert_up.affine()?,
                moe_w.expert_down.affine()?,
            );
            #[cfg(target_os = "linux")]
            ensure!(
                matches!(gate_w.bits, 2 | 3 | 4 | 5 | 6 | 8)
                    && up_w.bits == gate_w.bits
                    && matches!(down_w.bits, 2 | 3 | 4 | 5 | 6 | 8),
                "small-m route requires affine 2/3/4/5/6/8-bit experts with matching gate/up (got {}/{}/{})",
                gate_w.bits,
                up_w.bits,
                down_w.bits
            );
            #[cfg(not(target_os = "linux"))]
            ensure!(
                gate_w.bits == 4 && up_w.bits == 4 && down_w.bits == 4,
                "small-m route requires q4 experts"
            );
            // The fused kernels consume the router output directly in
            // natural (row, k) pair order: no union map, no counting sort,
            // no gather, no block maps, and the combine and the shared add
            // ride in the down kernel.
            #[cfg(target_os = "linux")]
            if matches!(gate_w.bits, 2 | 3 | 5 | 6) {
                mlx_ext::moe_mlx_gate_up_ext(
                    ctx,
                    pass,
                    &gate_w.codes,
                    &gate_w.scales,
                    &gate_w.biases,
                    &up_w.codes,
                    &up_w.scales,
                    &up_w.biases,
                    gate_w.bits,
                    gate_w.group_size,
                    h,
                    inter,
                    io.x,
                    slots,
                    &ms.ea,
                )?;
            } else {
                moe::moe_smallm_gate_up(
                    ctx, pass, gate_w, up_w, inter, io.x, slots, &ms.ea, top_k,
                )?;
            }
            #[cfg(not(target_os = "linux"))]
            moe::moe_smallm_gate_up(
                ctx, pass, gate_w, up_w, inter, io.x, slots, &ms.ea, top_k,
            )?;
            pass.level_barrier(&[&ms.ea, &ms.shared_out])?;
            #[cfg(target_os = "linux")]
            if matches!(down_w.bits, 2 | 3 | 5 | 6) {
                mlx_ext::moe_mlx_down_combine_ext(
                    ctx,
                    pass,
                    &down_w.codes,
                    &down_w.scales,
                    &down_w.biases,
                    down_w.bits,
                    down_w.group_size,
                    inter,
                    h,
                    &ms.ea,
                    slots,
                    &ms.scores,
                    Some((&ms.shared_out, &ms.shared_gate)),
                    io.out,
                )?;
                return Ok(false);
            }
            #[cfg(target_os = "linux")]
            if !qwen_hc_unfused_env()
                && let Some(hc) = io.hc_inject
                && moe::moe_smallm_down_combine_hc_inject_supported(down_w, h, m, hc.g)
            {
                moe::moe_smallm_down_combine_hc_inject(
                    ctx,
                    pass,
                    down_w,
                    h,
                    &ms.ea,
                    slots,
                    &ms.scores,
                    &ms.shared_out,
                    &ms.shared_gate,
                    hc.hyper,
                    hc.inj,
                    hc.g,
                    top_k,
                )?;
                return Ok(true);
            }
            moe::moe_smallm_down_combine(
                ctx,
                pass,
                down_w,
                h,
                &ms.ea,
                slots,
                &ms.scores,
                &ms.shared_out,
                &ms.shared_gate,
                io.out,
                top_k,
            )?;
            return Ok(false);
        }
    };

    #[cfg(target_os = "linux")]
    let use_i8_grouped = h.is_multiple_of(64)
        && inter.is_multiple_of(64)
        && moe_w.expert_gate.affine().is_ok_and(|w| {
            matches!(w.bits, 4 | 8)
                && w.group_size == 64
                && quant::int8_moe_enabled_for_tile(ctx, w.bits, tile)
        })
        && moe_w.expert_up.affine().is_ok_and(|w| {
            matches!(w.bits, 4 | 8)
                && w.group_size == 64
                && quant::int8_moe_enabled_for_tile(ctx, w.bits, tile)
        })
        && moe_w.expert_down.affine().is_ok_and(|w| {
            matches!(w.bits, 4 | 8)
                && w.group_size == 64
                && quant::int8_moe_enabled_for_tile(ctx, w.bits, tile)
        });
    #[cfg(not(target_os = "linux"))]
    let use_i8_grouped = false;

    // Choose the activation format on the shipped route first. Asking for
    // INT8 eligibility on T64 instead would switch Q8 to BF16 by default.
    // Widen the scan, both maps and all their consumers together so each
    // expert's successive 32-row tiles can share one weight load. On short
    // chunks too few rows land on each expert to amortize a wider tile.
    #[cfg(target_os = "linux")]
    let tile = if use_i8_grouped
        && tile == quant::MoeTile::T32Sg4
        && m >= 1024
        && ctx.matrix16_int8()
        && quant::grouped_i8_gu_fused_enabled()
        && moe_w.expert_gate.affine()?.bits == 8
        && moe_w.expert_up.affine()?.bits == 8
        && moe_w.expert_down.affine()?.bits == 8
    {
        quant::MoeTile::T64Sg4
    } else {
        tile
    };
    moe::fill_zero_u32(ctx, pass, &ms.counts)?;
    moe::fill_zero_u32(ctx, pass, &ms.cursors)?;
    pass.level_barrier(&[&ms.counts, &ms.cursors])?;
    moe::moe_sort_slots(
        ctx,
        pass,
        &moe::MoeSortBuffers {
            indices: &ms.indices,
            counts: &ms.counts,
            cursors: &ms.cursors,
            offsets: &ms.offsets,
            tile_offsets: &ms.tile_offsets,
            ids_sorted: &ms.ids_sorted,
            slot_of: &ms.slot_of,
        },
        e,
        top_k,
        tile.rows(),
    )?;
    pass.level_barrier(&[&ms.ids_sorted, &ms.offsets, &ms.tile_offsets, &ms.slot_of])?;

    #[cfg(target_os = "linux")]
    if use_i8_grouped {
        quant::gather_quant_i8_g32(
            ctx,
            pass,
            io.x,
            &ms.ids_sorted,
            &ms.gx,
            s_slots,
            h,
        )?;
    } else {
        gather_rows_bf16(ctx, pass, io.x, &ms.ids_sorted, &ms.gx)?;
    }
    #[cfg(not(target_os = "linux"))]
    gather_rows_bf16(ctx, pass, io.x, &ms.ids_sorted, &ms.gx)?;
    moe::moe_build_blocks(
        ctx,
        pass,
        &ms.offsets,
        &ms.tile_offsets,
        &ms.blocks_gu,
        moe_w.slot_of.as_ref(),
        e,
        inter,
        tile.rows(),
    )?;
    moe::moe_build_blocks(
        ctx,
        pass,
        &ms.offsets,
        &ms.tile_offsets,
        &ms.blocks_dn,
        moe_w.slot_of.as_ref(),
        e,
        h,
        tile.rows(),
    )?;
    pass.level_barrier(&[&ms.gx, &ms.blocks_gu, &ms.blocks_dn])?;

    // The original chunk view bounds the widened map. Skip dispatching
    // workgroups for the extra sentinel blocks at the end of that view.
    let cap = s_slots.div_ceil(tile.rows()) + e.min(s_slots);
    debug_assert!(cap <= ms.tile_capacity);
    let nb_gu = cap * (inter / 64);
    let nb_dn = cap * (h / 64);
    #[cfg(target_os = "linux")]
    if use_i8_grouped {
        let gate_w = moe_w.expert_gate.affine()?;
        let up_w = moe_w.expert_up.affine()?;
        if quant::grouped_i8_gu_fused_enabled()
            && ctx.matrix16_int8()
            && gate_w.bits == up_w.bits
            && gate_w.group_size == up_w.group_size
            && inter.is_multiple_of(32)
        {
            quant::gemm_quant_grouped_gu_i8_nt(
                ctx,
                pass,
                &ms.gx,
                s_slots,
                gate_w,
                up_w,
                &ms.ea,
                inter,
                &ms.blocks_gu,
                nb_gu,
                tile,
            )?;
        } else {
            quant::gemm_quant_grouped_i8_nt(
                ctx,
                pass,
                &ms.gx,
                s_slots,
                gate_w,
                &ms.eg,
                &ms.blocks_gu,
                nb_gu,
                tile,
            )?;
            quant::gemm_quant_grouped_i8_nt(
                ctx,
                pass,
                &ms.gx,
                s_slots,
                up_w,
                &ms.eu,
                &ms.blocks_gu,
                nb_gu,
                tile,
            )?;
            pass.level_barrier(&[&ms.eg, &ms.eu])?;
            quant::silu_mul_quant_i8_g32(
                ctx, pass, &ms.eg, &ms.eu, &ms.ea, s_slots, inter,
            )?;
        }
        pass.level_barrier(&[&ms.ea])?;
        quant::gemm_quant_grouped_i8_nt(
            ctx,
            pass,
            &ms.ea,
            s_slots,
            moe_w.expert_down.affine()?,
            &ms.ed,
            &ms.blocks_dn,
            nb_dn,
            tile,
        )?;
    } else {
        let grouped = |a: &Tensor,
                       w: &QuantWeights,
                       c: &Tensor,
                       blocks: &Tensor,
                       nb: usize| {
            let n_per = c.numel() / s_slots;
            match w.bits {
                8 => quant::gemm_q8_grouped_nt(ctx, pass, a, w, c, blocks, nb, tile),
                2 | 3 | 5 | 6 => mlx_ext::gemm_mlx_grouped_nt_ext(
                    ctx,
                    pass,
                    tile,
                    &w.codes,
                    &w.scales,
                    &w.biases,
                    w.bits,
                    w.group_size,
                    w.in_features(),
                    n_per,
                    a,
                    c,
                    blocks,
                    nb,
                ),
                _ => quant::gemm_q4_grouped_nt(ctx, pass, a, w, c, blocks, nb, tile),
            }
        };
        grouped(&ms.gx, moe_w.expert_gate.affine()?, &ms.eg, &ms.blocks_gu, nb_gu)?;
        grouped(&ms.gx, moe_w.expert_up.affine()?, &ms.eu, &ms.blocks_gu, nb_gu)?;
        pass.level_barrier(&[&ms.eg, &ms.eu])?;
        silu_mul_bf16(ctx, pass, &ms.eg, &ms.eu, &ms.ea)?;
        pass.level_barrier(&[&ms.ea])?;
        grouped(&ms.ea, moe_w.expert_down.affine()?, &ms.ed, &ms.blocks_dn, nb_dn)?;
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = use_i8_grouped;
        quant::gemm_q4_grouped_nt(
            ctx,
            pass,
            &ms.gx,
            moe_w.expert_gate.affine()?,
            &ms.eg,
            &ms.blocks_gu,
            nb_gu,
            tile,
        )?;
        quant::gemm_q4_grouped_nt(
            ctx,
            pass,
            &ms.gx,
            moe_w.expert_up.affine()?,
            &ms.eu,
            &ms.blocks_gu,
            nb_gu,
            tile,
        )?;
        pass.level_barrier(&[&ms.eg, &ms.eu])?;
        silu_mul_bf16(ctx, pass, &ms.eg, &ms.eu, &ms.ea)?;
        pass.level_barrier(&[&ms.ea])?;
        quant::gemm_q4_grouped_nt(
            ctx,
            pass,
            &ms.ea,
            moe_w.expert_down.affine()?,
            &ms.ed,
            &ms.blocks_dn,
            nb_dn,
            tile,
        )?;
    }
    // Both chains are complete: the routed rows are in `ed`, the shared
    // expert in `shared_out`; one pass combines and adds them.
    pass.level_barrier(&[&ms.ed, &ms.shared_out])?;
    moe::moe_combine_rows_gate_add(
        ctx,
        pass,
        &ms.ed,
        &ms.slot_of,
        &ms.scores,
        &ms.shared_out,
        &ms.shared_gate,
        io.out,
        top_k,
    )?;
    Ok(false)
}

/// With a served expert cache: starts resolving the routed ids in `indices`
/// (`count` of them, written by the router) by enqueuing the request and
/// signalling `routed`. Call [`resolve_experts_wait`] before any dispatch that
/// reads the resolved expert slots; independent work (such as the shared
/// expert's activation and down projection) can run in between to overlap GPU
/// execution with expert-cache lookup and SSD I/O.
fn resolve_experts_begin<'a>(
    pass: &ComputePass<'_>,
    moe_w: &'a MoeWeights,
    indices: &Tensor,
    count: usize,
) -> Result<Option<(&'a crate::metal::SharedEvent, u64)>> {
    if let Some((link, layer)) = &moe_w.cache {
        let seq = link.enqueue(*layer, indices, count);
        pass.on_abandon(link.canceller(seq));
        pass.signal_event(&link.routed, seq)?;
        return Ok(Some((&link.ready, seq)));
    }
    Ok(None)
}

/// Waits for a [`resolve_experts_begin`] resolution to complete on the GPU and
/// marks it as the pass's polling milestone.
fn resolve_experts_wait(
    pass: &ComputePass<'_>,
    pending: Option<(&crate::metal::SharedEvent, u64)>,
) -> Result<()> {
    if let Some((ready, seq)) = pending {
        pass.wait_event(ready, seq)?;
        // The last cached layer's resolution leaves only that layer's
        // experts and the pass's tail to run: a polled wait for the pass
        // blocks until then and polls only that tail, instead of keeping a
        // core polling through misses of varying length.
        pass.set_milestone(ready, seq);
    }
    Ok(())
}

/// Convenience wrapper for call sites without independent work to overlap.
fn resolve_experts(
    pass: &ComputePass<'_>,
    moe_w: &MoeWeights,
    indices: &Tensor,
    count: usize,
) -> Result<()> {
    let pending = resolve_experts_begin(pass, moe_w, indices, count)?;
    resolve_experts_wait(pass, pending)
}

/// The single-token tensors the decode FFN reads and writes.
pub(crate) struct DecodeMoeIo<'a> {
    /// `[h]` FFN input.
    pub x: &'a Tensor,
    /// `[h]` FFN output.
    pub out: &'a Tensor,
    /// `[2*inter]` shared-expert gate|up matvec output; `mlp_gate`/`mlp_up`
    /// are its two halves.
    pub mlp_gu: &'a Tensor,
    pub mlp_gate: &'a Tensor,
    pub mlp_up: &'a Tensor,
    pub mlp_act: &'a Tensor,
    /// Optional fused in-place hyper-connection inject epilogue target.
    pub hc_inject: Option<qwen_gguf::HcInjectTarget<'a>>,
}

/// The decode MoE FFN, fully on-GPU: router GEMV + softmax/top-k kernel,
/// gather-GEMVs over the stacked experts through the device-resident indices,
/// the shared expert through the dense-MLP scratch, and the score-weighted
/// combine into `io.out`. Encoded for a concurrent pass: every inter-level
/// data edge is marked with a barrier except the final write, which the
/// caller orders.
/// Returns `true` when `io.hc_inject` was fused directly into `hyper`.
pub(crate) fn decode_moe(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dims: &MoeDims,
    moe_w: &MoeWeights,
    io: &DecodeMoeIo<'_>,
    ms: &MoeScratch,
) -> Result<bool> {
    let inter = dims.moe_intermediate;
    // The shared expert reads only `x` and writes only its own scratch, so
    // its whole chain is independent of the router and of the expert gathers;
    // encoding it interleaved puts the two on the same dependency levels.
    let shared = &moe_w.shared;

    if crate::ablate::on(crate::ablate::Group::Moe) {
        return Ok(false);
    }
    if moe_w.expert_gate.gguf().is_some() {
        return gguf_decode_moe(ctx, pass, dims, moe_w, io, ms);
    }
    // Level 1 — the routing decision, and the shared expert's activation
    // (or fused SwiGLU + shared down_proj when affine Q8 supports it).
    #[cfg(target_os = "linux")]
    let fused_shared_down = if !crate::ablate::on(crate::ablate::Group::Shared)
        && !crate::ablate::on(crate::ablate::Group::Topk)
        && moe_w.slot_of.is_none()
        && !shared.down_proj.has_lora()
        && let Ok(sd_w) = shared.down_proj.affine()
        && quant::gemv_q8_r1_i8_from_swiglu_supported(
            ctx,
            sd_w,
            io.mlp_gate,
            io.mlp_up,
            &ms.shared_out,
        ) {
        Some(sd_w)
    } else {
        None
    };
    #[cfg(not(target_os = "linux"))]
    let fused_shared_down: Option<&QuantWeights> = None;

    // Level 0 + Level 1 fused when router is single-part BF16, shared expert
    // is affine Q8, and Level 1 has only router top-k (no separate SwiGLU).
    #[cfg(target_os = "linux")]
    let did_fused_l0_router = if fused_shared_down.is_some()
        && !crate::ablate::on(crate::ablate::Group::Router)
        && !crate::ablate::on(crate::ablate::Group::Shared)
        && !crate::ablate::on(crate::ablate::Group::Topk)
        && moe_w.slot_of.is_none()
        && !moe_w.gate.has_lora()
        && !shared.gate_up_proj.has_lora()
        && !moe_w.shared_gate.has_lora()
        && let Some(rg) = moe_w.gate.gguf().filter(|g| g.parts.len() == 1)
        && let (Ok(sgu), Ok(sg)) =
            (shared.gate_up_proj.affine(), moe_w.shared_gate.affine())
    {
        let target = quant::RouterBf16TopkTarget {
            w: &rg.parts[0],
            logits: &ms.router_logits,
            indices: &ms.indices,
            scores: &ms.scores,
            done: &ms.router_done,
            renorm: dims.norm_topk_prob,
        };
        if quant::gemv_q8_r1_i8_sets_router_bf16_topk_e8_supported(
            ctx,
            io.x,
            (sgu, io.mlp_gu),
            (sg, &ms.shared_gate),
            &target,
        ) {
            quant::gemv_q8_r1_i8_sets_router_bf16_topk_e8(
                ctx,
                pass,
                io.x,
                (sgu, io.mlp_gu),
                (sg, &ms.shared_gate),
                &target,
            )?;
            pass.level_barrier(&[
                io.mlp_gu,
                &ms.shared_gate,
                &ms.router_logits,
                &ms.indices,
                &ms.scores,
                &ms.router_done,
            ])?;
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(not(target_os = "linux"))]
    let did_fused_l0_router = false;

    if !did_fused_l0_router {
        // Level 0 — everything whose only input is `x`: the router's projection
        // and the shared expert's, as one dispatch
        // where the backend does not overlap a level's dispatches.
        let mut level0: Vec<(&LinearWeights, &Tensor)> = Vec::with_capacity(3);
        if !crate::ablate::on(crate::ablate::Group::Router) {
            level0.push((&moe_w.gate, &ms.router_logits));
        }
        if !crate::ablate::on(crate::ablate::Group::Shared) {
            level0.push((&shared.gate_up_proj, io.mlp_gu));
            level0.push((&moe_w.shared_gate, &ms.shared_gate));
        }
        linear_gemv_sets(ctx, pass, io.x, &level0)?;
        pass.level_barrier(&[&ms.router_logits, io.mlp_gu, &ms.shared_gate])?;

        if !crate::ablate::on(crate::ablate::Group::Topk) {
            router_select_decode(
                ctx,
                pass,
                dims,
                &ms.router_logits,
                &ms.indices,
                &ms.scores,
            )?;
            if fused_shared_down.is_some() {
                pass.level_barrier(&[&ms.indices, &ms.scores])?;
            } else {
                silu_mul_bf16(ctx, pass, io.mlp_gate, io.mlp_up, io.mlp_act)?;
                pass.level_barrier(&[&ms.indices, &ms.scores, io.mlp_act])?;
            }
        }
    }
    let slots = match &moe_w.slot_of {
        Some(table) => {
            resolve_experts(pass, moe_w, &ms.indices, dims.top_k)?;
            moe::moe_remap_slots(ctx, pass, &ms.indices, table, &ms.slots, dims.top_k)?;
            pass.level_barrier(&[&ms.slots])?;
            &ms.slots
        }
        None => &ms.indices,
    };

    if crate::ablate::on(crate::ablate::Group::Gather) {
        return Ok(false);
    }
    let gate_w = moe_w.expert_gate.affine()?;
    let up_w = moe_w.expert_up.affine()?;
    #[cfg(target_os = "linux")]
    if matches!(gate_w.bits, 2 | 3 | 5 | 6) {
        ensure!(
            up_w.bits == gate_w.bits && up_w.group_size == gate_w.group_size,
            "expert gate/up bits or group sizes differ ({}/{} vs {}/{})",
            gate_w.bits,
            gate_w.group_size,
            up_w.bits,
            up_w.group_size
        );
        mlx_ext::moe_mlx_gate_up_ext(
            ctx,
            pass,
            &gate_w.codes,
            &gate_w.scales,
            &gate_w.biases,
            &up_w.codes,
            &up_w.scales,
            &up_w.biases,
            gate_w.bits,
            gate_w.group_size,
            dims.hidden,
            inter,
            io.x,
            slots,
            &ms.act,
        )?;
    } else {
        moe::moe_gather_gemv_gate_up(
            ctx, pass, gate_w, up_w, inter, io.x, slots, &ms.act,
        )?;
    }
    #[cfg(not(target_os = "linux"))]
    moe::moe_gather_gemv_gate_up(ctx, pass, gate_w, up_w, inter, io.x, slots, &ms.act)?;
    if let Some(sd_w) = fused_shared_down {
        #[cfg(target_os = "linux")]
        quant::gemv_q8_r1_i8_from_swiglu(
            ctx,
            pass,
            sd_w,
            io.mlp_gate,
            io.mlp_up,
            &ms.shared_out,
        )?;
        let _ = sd_w;
    } else if !crate::ablate::on(crate::ablate::Group::Shared) {
        linear_gemv(ctx, pass, &shared.down_proj, io.mlp_act, &ms.shared_out)?;
    }
    pass.level_barrier(&[&ms.act, &ms.shared_out])?;

    if crate::ablate::on(crate::ablate::Group::Down) {
        return Ok(false);
    }
    let down_w = moe_w.expert_down.affine()?;
    #[cfg(target_os = "linux")]
    if matches!(down_w.bits, 2 | 3 | 5 | 6) {
        mlx_ext::moe_mlx_down_combine_ext(
            ctx,
            pass,
            &down_w.codes,
            &down_w.scales,
            &down_w.biases,
            down_w.bits,
            down_w.group_size,
            inter,
            dims.hidden,
            &ms.act,
            slots,
            &ms.scores,
            Some((&ms.shared_out, &ms.shared_gate)),
            io.out,
        )?;
        return Ok(false);
    }
    #[cfg(target_os = "linux")]
    if !qwen_hc_unfused_env()
        && let Some(hc) = io.hc_inject
        && moe::moe_gather_gemv_q8_down_combine_hc_inject_supported(
            ctx,
            down_w,
            dims.hidden,
            &ms.act,
            slots.numel(),
            hc.g,
        )
    {
        moe::moe_gather_gemv_q8_down_combine_hc_inject(
            ctx,
            pass,
            down_w,
            dims.hidden,
            &ms.act,
            slots,
            &ms.scores,
            Some((&ms.shared_out, &ms.shared_gate)),
            hc.hyper,
            hc.inj,
            hc.g,
        )?;
        return Ok(true);
    }
    moe::moe_gather_gemv_down_combine(
        ctx,
        pass,
        down_w,
        dims.hidden,
        &ms.act,
        slots,
        &ms.scores,
        Some((&ms.shared_out, &ms.shared_gate)),
        io.out,
    )?;
    Ok(false)
}

/// The single GGUF part of an expert stack.
fn expert_part(w: &LinearWeights) -> Result<&qwen_gguf::QWeight> {
    match w.gguf() {
        Some(g) if g.parts.len() == 1 => Ok(&g.parts[0]),
        _ => anyhow::bail!("GGUF experts are one tensor per stack"),
    }
}

/// [`decode_moe`] over GGUF weights (`kernels::qwen_gguf`): the same levels
/// and arithmetic, the router, shared expert and its gate as GGUF GEMVs,
/// the routed experts through the GGUF gathers.
fn gguf_decode_moe(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dims: &MoeDims,
    moe_w: &MoeWeights,
    io: &DecodeMoeIo<'_>,
    ms: &MoeScratch,
) -> Result<bool> {
    let (inter, k) = (dims.moe_intermediate, dims.top_k);
    let shared = &moe_w.shared;
    #[cfg(target_os = "linux")]
    let fused_sh_down = shared.down_proj.gguf().and_then(|d| {
        (d.parts.len() == 1
            && !d.has_lora()
            && qwen_gguf::gemv_q8_0_from_swiglu_supported(
                ctx,
                &d.parts[0],
                io.mlp_gate,
                io.mlp_up,
                1,
            ))
        .then_some(&d.parts[0])
    });
    #[cfg(not(target_os = "linux"))]
    let fused_sh_down: Option<&qwen_gguf::QWeight> = None;

    linear_gemv_sets(
        ctx,
        pass,
        io.x,
        &[
            (&moe_w.gate, &ms.router_logits),
            (&shared.gate_up_proj, io.mlp_gu),
            (&moe_w.shared_gate, &ms.shared_gate),
        ],
    )?;
    pass.level_barrier(&[&ms.router_logits, io.mlp_gu, &ms.shared_gate])?;
    if let Some(sh_down) = fused_sh_down {
        router_select_decode(
            ctx,
            pass,
            dims,
            &ms.router_logits,
            &ms.indices,
            &ms.scores,
        )?;
        if moe_w.slot_of.is_none() {
            #[cfg(target_os = "linux")]
            qwen_gguf::gemv_q8_0_from_swiglu(
                ctx,
                pass,
                io.mlp_gate,
                io.mlp_up,
                sh_down,
                &ms.shared_out,
                1,
            )?;
        }
        pass.level_barrier(&[&ms.indices, &ms.scores])?;
    } else {
        if !moe::moe_router_topk_silu_fused(
            ctx,
            pass,
            &ms.router_logits,
            &ms.indices,
            &ms.scores,
            io.mlp_gate,
            io.mlp_up,
            io.mlp_act,
            dims.norm_topk_prob,
        )? {
            router_select_decode(
                ctx,
                pass,
                dims,
                &ms.router_logits,
                &ms.indices,
                &ms.scores,
            )?;
            silu_mul_bf16(ctx, pass, io.mlp_gate, io.mlp_up, io.mlp_act)?;
        }
        pass.level_barrier(&[&ms.indices, &ms.scores, io.mlp_act])?;
    }
    let (gate_w, up_w, down_w) = (
        expert_part(&moe_w.expert_gate)?,
        expert_part(&moe_w.expert_up)?,
        expert_part(&moe_w.expert_down)?,
    );
    let inline_slot = moe_w.slot_of.is_some()
        && qwen_gguf::moe_supports_inline_slot_of(gate_w, down_w, inter, 1);
    let (slots, inline_table) = match &moe_w.slot_of {
        Some(table) => {
            // Signal the expert cache immediately, then run the shared expert's
            // down projection on the GPU while the cache thread resolves hits
            // or streams missing experts from disk.
            let pending = resolve_experts_begin(pass, moe_w, &ms.indices, k)?;
            if let Some(sh_down) = fused_sh_down {
                #[cfg(target_os = "linux")]
                qwen_gguf::gemv_q8_0_from_swiglu(
                    ctx,
                    pass,
                    io.mlp_gate,
                    io.mlp_up,
                    sh_down,
                    &ms.shared_out,
                    1,
                )?;
            } else {
                linear_gemv(ctx, pass, &shared.down_proj, io.mlp_act, &ms.shared_out)?;
            }
            resolve_experts_wait(pass, pending)?;
            if inline_slot {
                (&ms.indices, Some(table))
            } else {
                moe::moe_remap_slots(ctx, pass, &ms.indices, table, &ms.slots, k)?;
                pass.level_barrier(&[&ms.slots])?;
                (&ms.slots, None)
            }
        }
        None => (&ms.indices, None),
    };
    qwen_gguf::moe_gate_up_slotted(
        ctx,
        pass,
        gate_w,
        up_w,
        inter,
        io.x,
        slots,
        inline_table,
        &ms.act,
        1,
        k,
    )?;
    if moe_w.slot_of.is_none() && fused_sh_down.is_none() {
        linear_gemv(ctx, pass, &shared.down_proj, io.mlp_act, &ms.shared_out)?;
    }
    pass.level_barrier(&[&ms.act, &ms.shared_out])?;
    let shared_add =
        Some(qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate });
    #[cfg(target_os = "linux")]
    if inline_table.is_none()
        && let Some(hc) = io.hc_inject
        && qwen_gguf::moe_down_hc_inject_supported(down_w, inter, &ms.act, 1, hc.g)
    {
        qwen_gguf::moe_down_hc_inject(
            ctx,
            pass,
            down_w,
            inter,
            dims.hidden,
            &ms.act,
            slots,
            &ms.scores,
            shared_add,
            hc,
            1,
            k,
        )?;
        return Ok(true);
    }
    qwen_gguf::moe_down_slotted(
        ctx,
        pass,
        down_w,
        inter,
        dims.hidden,
        &ms.act,
        slots,
        inline_table,
        &ms.scores,
        shared_add,
        io.out,
        1,
        k,
    )?;
    Ok(false)
}

/// Rows from which GGUF experts in prefill/verify take the grouped GEMMs on
/// the matrix units rather than chunked `gate_up2` + `down2` gathers.
/// Measured on M5 Max (2026-12-26) across `m = 8..=32` on `Qwen4-35B-A3B`:
/// chunked `down2` beats grouped NAX from `m = 9` through `m = 20` (-2.1 to
/// -5.2 ms), ties at `m = 24` (43.3 vs 43.6 ms), and grouped NAX wins from
/// `m >= 28` (-2.7 to -4.2 ms).
pub(crate) const GGUF_GROUPED_MIN_ROWS: usize = 24;

/// High-level routing tier chosen by [`gguf_prefill_moe`] for `m` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GgufMoeRoute {
    VerifyGrouped,
    GroupedSgemm,
    GroupedI8,
    GroupedMixedDownI8,
    GroupedBf16,
    UngroupedChunkedDown,
    UngroupedDirect,
}

/// Pure host routing decision for [`gguf_prefill_moe`], kept separate from
/// GPU handles so unit tests can verify `m = 1..=23` (direct row-parallel
/// `down2` or `<= 4`-row fallback chunked `down2`) and `m >= 24` (grouped NAX)
/// directly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_gguf_moe_route(
    m: usize,
    verify_grouped_ok: bool,
    g16_sgemm_ok: bool,
    grouped_i8_ok: bool,
    grouped_mixed_down_i8_ok: bool,
    grouped_bf16_ok: bool,
    inline_slot: bool,
    down_ty: crate::gguf::GgmlType,
    inter: usize,
    g16_down2_unified: bool,
) -> GgufMoeRoute {
    if verify_grouped_ok {
        return GgufMoeRoute::VerifyGrouped;
    }
    if g16_sgemm_ok && m >= 8 {
        return GgufMoeRoute::GroupedSgemm;
    }
    if m >= GGUF_GROUPED_MIN_ROWS {
        if grouped_i8_ok {
            return GgufMoeRoute::GroupedI8;
        }
        if grouped_mixed_down_i8_ok {
            return GgufMoeRoute::GroupedMixedDownI8;
        }
        if grouped_bf16_ok {
            return GgufMoeRoute::GroupedBf16;
        }
    }
    if !inline_slot
        && let Some(chunk) =
            gguf_ungrouped_down_chunk_rows(down_ty, inter, g16_down2_unified)
        && m > chunk
    {
        GgufMoeRoute::UngroupedChunkedDown
    } else {
        GgufMoeRoute::UngroupedDirect
    }
}

/// Maximum rows per chunk for ungrouped `moe_down_slotted` / `moe_down_hc_inject`
/// when `m` exceeds the direct `down2` limit, preventing fallbacks to scalar
/// `qg_moe_down_*`.
///
/// When `g16_down2_unified` is true, row-parallel `qg_g16_moe_down2_*` kernels
/// (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `BF16` at `inter == 512`) handle
/// `m = 1..=MOE_DOWN2_MAX_ROWS` in a single `gl_WorkGroupID.y` dispatch (no
/// chunking needed, returning `None`). When `g16_down2_unified` is false
/// (e.g. `LILY_G16_KERNELS=0`, `LILY_QWEN_I8_DECODE=0`, or packed-4 `down2`
/// types), returns `Some(GEMV_MAX_ROWS)` (`4`) so `m >= 5` stays on `down2`
/// rather than falling onto scalar `qg_moe_down_*`.
pub(crate) fn gguf_ungrouped_down_chunk_rows(
    down_ty: crate::gguf::GgmlType,
    inter: usize,
    g16_down2_unified: bool,
) -> Option<usize> {
    if inter != 512 {
        return None;
    }
    match down_ty {
        crate::gguf::GgmlType::Q8_0
        | crate::gguf::GgmlType::Q4K
        | crate::gguf::GgmlType::Q5K
        | crate::gguf::GgmlType::Q6K
        | crate::gguf::GgmlType::Iq4Xs
        | crate::gguf::GgmlType::Bf16 => {
            if g16_down2_unified {
                None
            } else {
                Some(qwen_gguf::GEMV_MAX_ROWS)
            }
        }
        crate::gguf::GgmlType::Q2K
        | crate::gguf::GgmlType::Mxfp4
        | crate::gguf::GgmlType::Iq4Nl
        | crate::gguf::GgmlType::Iq3Xxs
        | crate::gguf::GgmlType::Iq2S
        | crate::gguf::GgmlType::Iq2Xs
        | crate::gguf::GgmlType::Iq2Xxs => Some(qwen_gguf::GEMV_MAX_ROWS),
        _ => None,
    }
}

/// Whether `down` at `inter` can run directly in a single row-parallel
/// `qg_g16_moe_down2_*` dispatch without chunking.
fn gguf_g16_down2_unified_ok(
    down: &qwen_gguf::QWeight,
    inter: usize,
    act: &Tensor,
    m: usize,
    used: usize,
) -> bool {
    if !qwen_gguf::g16_verify_enabled()
        || inter != 512
        || !(1..=qwen_gguf::MOE_DOWN2_MAX_ROWS).contains(&m)
        || m.checked_mul(used).is_none_or(|n| u32::try_from(n).is_err())
    {
        return false;
    }
    match down.ty {
        crate::gguf::GgmlType::Q8_0
        | crate::gguf::GgmlType::Q4K
        | crate::gguf::GgmlType::Q5K
        | crate::gguf::GgmlType::Iq4Xs
        | crate::gguf::GgmlType::Bf16 => true,
        crate::gguf::GgmlType::Q6K => {
            qwen_gguf::i8_decode_enabled() && act.binding().1.is_multiple_of(4)
        }
        _ => false,
    }
}

/// [`prefill_moe`] over GGUF weights: the router and the shared expert by
/// [`project_mat`], the routed experts of every row through the decode
/// gathers (one expert walk per (row, slot) pair; grouped GEMMs on the
/// matrix units are the faster form still to come).
fn gguf_prefill_moe(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dims: &MoeDims,
    moe_w: &MoeWeights,
    io: &PrefillMoeIo<'_>,
    ms: &PrefillMoeScratch,
) -> Result<bool> {
    let m = io.x.shape()[0];
    let (inter, k) = (dims.moe_intermediate, dims.top_k);
    let shared = &moe_w.shared;
    let (gate, up, down) = (
        expert_part(&moe_w.expert_gate)?,
        expert_part(&moe_w.expert_up)?,
        expert_part(&moe_w.expert_down)?,
    );
    let verify_grouped_sc = ms.gguf.as_ref().filter(|sc| {
        qwen_gguf::use_verify_grouped_moe_for(ctx, gate.ty, down.ty, m)
            && gate.cols.is_multiple_of(256)
            && inter.is_multiple_of(256)
            && down.cols == inter
            && down.cols == sc.down_cols()
    });
    #[cfg(target_os = "linux")]
    let fused_sh_down = shared.down_proj.gguf().and_then(|d| {
        (d.parts.len() == 1
            && !d.has_lora()
            && qwen_gguf::gemv_q8_0_from_swiglu_supported(
                ctx,
                &d.parts[0],
                io.mlp_gate,
                io.mlp_up,
                m,
            ))
        .then_some(&d.parts[0])
    });
    #[cfg(not(target_os = "linux"))]
    let fused_sh_down: Option<&qwen_gguf::QWeight> = None;

    let grouped = gguf_project_sets(
        ctx,
        pass,
        io.x,
        &[
            (&moe_w.gate, &ms.router_logits),
            (&shared.gate_proj, io.mlp_gate),
            (&shared.up_proj, io.mlp_up),
            (&moe_w.shared_gate, &ms.shared_gate),
        ],
    )?;
    if !grouped {
        router_project_rows(
            ctx,
            pass,
            &moe_w.gate,
            io.x,
            &ms.router_logits,
            io.dequant,
        )?;
        #[cfg(target_os = "linux")]
        let shared_i8_batched = m > GGUF_CMAT_CHUNK_MAX_ROWS
            && qwen_gguf::i8_dense_enabled(ctx)
            && io.x.dtype() == DType::BF16
            && io.x.shape().len() == 2
            && io.x.shape()[1].is_multiple_of(64)
            && io.mlp_gate.dtype() == DType::BF16
            && io.mlp_up.dtype() == DType::BF16
            && qwen_gguf::gemm_q8_0_i8_scratch_bytes(m, io.x.shape()[1])
                .is_some_and(|need| io.dequant.byte_len() >= need)
            && shared.gate_proj.out_features() + shared.up_proj.out_features()
                >= I8_DENSE_MIN_N
            && [(&shared.gate_proj, io.mlp_gate), (&shared.up_proj, io.mlp_up)]
                .iter()
                .all(|(w, _)| {
                    w.gguf().is_some_and(|g| {
                        !g.parts.is_empty()
                            && g.parts.iter().all(|p| {
                                p.ty == crate::gguf::GgmlType::Q8_0
                                    && p.cols == io.x.shape()[1]
                            })
                    })
                });
        #[cfg(not(target_os = "linux"))]
        let shared_i8_batched = false;
        if shared_i8_batched {
            #[cfg(target_os = "linux")]
            if let (Some(g_gate), Some(g_up)) =
                (shared.gate_proj.gguf(), shared.up_proj.gguf())
            {
                qwen_gguf::gemm_q8_0_i8_sets(
                    ctx,
                    pass,
                    io.x,
                    &[
                        (g_gate.parts.as_slice(), io.mlp_gate),
                        (g_up.parts.as_slice(), io.mlp_up),
                    ],
                    io.dequant,
                )?;
                apply_linear_sets_lora(
                    ctx,
                    pass,
                    io.x,
                    &[(&shared.gate_proj, io.mlp_gate), (&shared.up_proj, io.mlp_up)],
                    m,
                )?;
            }
        } else {
            project_mat(ctx, pass, io.x, &shared.gate_proj, io.mlp_gate, io.dequant)?;
            project_mat(ctx, pass, io.x, &shared.up_proj, io.mlp_up, io.dequant)?;
        }
        project_mat(ctx, pass, io.x, &moe_w.shared_gate, &ms.shared_gate, io.dequant)?;
    }
    pass.level_barrier(&[&ms.router_logits, io.mlp_gate, io.mlp_up, &ms.shared_gate])?;
    #[cfg(target_os = "linux")]
    let fused_router_group = verify_grouped_sc.is_some()
        && moe_w.slot_of.is_none()
        && (2..=8).contains(&m)
        && (1..=256).contains(&dims.num_experts)
        && (1..=8).contains(&k)
        && m * k <= 64
        && ms.router_logits.dtype() == DType::BF16;
    #[cfg(not(target_os = "linux"))]
    let fused_router_group = false;

    let mut shared_out_ready = false;
    if fused_router_group {
        #[cfg(target_os = "linux")]
        if let Some(sc) = verify_grouped_sc {
            qwen_gguf::moe_router_topk_group_e8(
                ctx,
                pass,
                &ms.router_logits,
                &ms.indices,
                &ms.scores,
                sc,
                None,
                m,
                dims.num_experts,
                k,
                dims.norm_topk_prob,
                4,
            )?;
        }
        if let Some(sh_down) = fused_sh_down {
            #[cfg(target_os = "linux")]
            qwen_gguf::gemv_q8_0_from_swiglu(
                ctx,
                pass,
                io.mlp_gate,
                io.mlp_up,
                sh_down,
                &ms.shared_out,
                m,
            )?;
            pass.level_barrier(&[&ms.indices, &ms.scores, &ms.shared_out])?;
            shared_out_ready = true;
        } else {
            silu_mul_bf16(ctx, pass, io.mlp_gate, io.mlp_up, io.mlp_act)?;
            pass.level_barrier(&[&ms.indices, &ms.scores, io.mlp_act])?;
            project_mat(
                ctx,
                pass,
                io.mlp_act,
                &shared.down_proj,
                &ms.shared_out,
                io.dequant,
            )?;
        }
    } else if let Some(sh_down) = fused_sh_down {
        router_select_rows(
            ctx,
            pass,
            dims,
            &ms.router_logits,
            &ms.indices,
            &ms.scores,
        )?;
        if moe_w.slot_of.is_none() {
            #[cfg(target_os = "linux")]
            qwen_gguf::gemv_q8_0_from_swiglu(
                ctx,
                pass,
                io.mlp_gate,
                io.mlp_up,
                sh_down,
                &ms.shared_out,
                m,
            )?;
            pass.level_barrier(&[&ms.indices, &ms.scores, &ms.shared_out])?;
            shared_out_ready = true;
        } else {
            pass.level_barrier(&[&ms.indices, &ms.scores])?;
            let pending_experts =
                resolve_experts_begin(pass, moe_w, &ms.indices, m * k)?;
            #[cfg(target_os = "linux")]
            qwen_gguf::gemv_q8_0_from_swiglu(
                ctx,
                pass,
                io.mlp_gate,
                io.mlp_up,
                sh_down,
                &ms.shared_out,
                m,
            )?;
            resolve_experts_wait(pass, pending_experts)?;
        }
    } else {
        if !moe::moe_router_topk_rows_silu_fused(
            ctx,
            pass,
            &ms.router_logits,
            &ms.indices,
            &ms.scores,
            io.mlp_gate,
            io.mlp_up,
            io.mlp_act,
            dims.norm_topk_prob,
        )? {
            router_select_rows(
                ctx,
                pass,
                dims,
                &ms.router_logits,
                &ms.indices,
                &ms.scores,
            )?;
            silu_mul_bf16(ctx, pass, io.mlp_gate, io.mlp_up, io.mlp_act)?;
        }
        pass.level_barrier(&[&ms.indices, &ms.scores, io.mlp_act])?;
        let pending_experts = if moe_w.slot_of.is_some() {
            resolve_experts_begin(pass, moe_w, &ms.indices, m * k)?
        } else {
            None
        };
        project_mat(
            ctx,
            pass,
            io.mlp_act,
            &shared.down_proj,
            &ms.shared_out,
            io.dequant,
        )?;
        resolve_experts_wait(pass, pending_experts)?;
    }
    let g16_sgemm_ok = ms.gguf.as_ref().is_some_and(|sc| {
        qwen_gguf::use_g16_kernels(ctx)
            && qwen_gguf::moe_grouped_sgemm_supports(gate.ty, down.ty)
            && gate.cols.is_multiple_of(32)
            && down.cols.is_multiple_of(32)
            && down.cols == sc.down_cols()
    });
    #[cfg(target_os = "linux")]
    let grouped_i8_ok = ms.gguf.as_ref().is_some_and(|sc| {
        qwen_gguf::i8_moe_enabled(ctx)
            && qwen_gguf::moe_grouped_i8_supports(gate.ty, down.ty)
            && gate.ty == up.ty
            && inter <= down.cols
            && down.cols == sc.down_cols()
            && inter.is_multiple_of(64)
            && dims.hidden.is_multiple_of(64)
            && gate.cols.is_multiple_of(
                if matches!(
                    gate.ty,
                    crate::gguf::GgmlType::Q4K
                        | crate::gguf::GgmlType::Q5K
                        | crate::gguf::GgmlType::Q2K
                        | crate::gguf::GgmlType::Iq2Xxs
                ) {
                    256
                } else {
                    64
                },
            )
            && down.cols.is_multiple_of(
                if matches!(
                    down.ty,
                    crate::gguf::GgmlType::Q4K
                        | crate::gguf::GgmlType::Q5K
                        | crate::gguf::GgmlType::Q2K
                ) {
                    256
                } else {
                    64
                },
            )
            && gate.t.binding().1.is_multiple_of(2)
            && up.t.binding().1.is_multiple_of(2)
            && down.t.binding().1.is_multiple_of(2)
            && io.dequant.binding().1.is_multiple_of(8)
            && sc.act.binding().1.is_multiple_of(8)
            && qwen_gguf::moe_grouped_i8_x_bytes_for(m, gate.cols, gate.ty)
                .is_some_and(|need| io.dequant.byte_len() >= need)
    });
    #[cfg(not(target_os = "linux"))]
    let grouped_i8_ok = false;
    #[cfg(target_os = "linux")]
    let grouped_mixed_down_i8_ok = ms.gguf.as_ref().is_some_and(|sc| {
        qwen_gguf::i8_moe_enabled(ctx)
            && qwen_gguf::moe_grouped_mixed_down_i8_supports(gate.ty, down.ty)
            && gate.ty == up.ty
            && gate.cols.is_multiple_of(64)
            && down.cols.is_multiple_of(256)
            && down.cols == sc.down_cols()
            && inter <= down.cols
            && inter.is_multiple_of(64)
            && dims.hidden.is_multiple_of(64)
            && down.t.binding().1.is_multiple_of(2)
            && io.dequant.binding().1.is_multiple_of(8)
            && qwen_gguf::moe_grouped_mixed_down_i8_act_bytes(m * k, inter)
                .is_some_and(|need| io.dequant.byte_len() >= need)
    });
    #[cfg(not(target_os = "linux"))]
    let grouped_mixed_down_i8_ok = false;
    let grouped_bf16_ok = ms.gguf.as_ref().is_some_and(|sc| {
        ctx.matrix_units()
            && qwen_gguf::moe_grouped_supports(gate.ty, down.ty)
            && gate.cols.is_multiple_of(64)
            && down.cols.is_multiple_of(64)
            && down.cols == sc.down_cols()
            && inter.is_multiple_of(32)
            && dims.hidden.is_multiple_of(64)
    });
    let inline_slot = moe_w.slot_of.is_some()
        && qwen_gguf::moe_supports_inline_slot_of(gate, down, inter, m);
    let g16_down2_unified = gguf_g16_down2_unified_ok(down, inter, &ms.ea, m, k);
    let route = select_gguf_moe_route(
        m,
        verify_grouped_sc.is_some(),
        g16_sgemm_ok,
        grouped_i8_ok,
        grouped_mixed_down_i8_ok,
        grouped_bf16_ok,
        inline_slot,
        down.ty,
        inter,
        g16_down2_unified,
    );
    match route {
        GgufMoeRoute::VerifyGrouped => {
            let sc = verify_grouped_sc
                .context("VerifyGrouped route selected without scratch")?;
            if !shared_out_ready {
                pass.level_barrier(&[&ms.shared_out])?;
            }
            let shared_add =
                qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate };
            #[cfg(target_os = "linux")]
            if let Some(hc) = io.hc_inject
                && qwen_gguf::moe_combine_hc_inject_enabled()
            {
                qwen_gguf::moe_verify_grouped_hc_inject(
                    ctx,
                    pass,
                    gate,
                    up,
                    down,
                    inter,
                    dims.hidden,
                    io.x,
                    &ms.indices,
                    &ms.scores,
                    shared_add,
                    io.out,
                    sc,
                    moe_w.slot_of.as_ref(),
                    m,
                    k,
                    dims.num_experts,
                    fused_router_group,
                    hc,
                )?;
                return Ok(true);
            }
            if fused_router_group {
                qwen_gguf::moe_verify_grouped_pregrouped(
                    ctx,
                    pass,
                    gate,
                    up,
                    down,
                    inter,
                    dims.hidden,
                    io.x,
                    &ms.indices,
                    &ms.scores,
                    shared_add,
                    io.out,
                    sc,
                    moe_w.slot_of.as_ref(),
                    m,
                    k,
                    dims.num_experts,
                )?;
                return Ok(false);
            }
            qwen_gguf::moe_verify_grouped(
                ctx,
                pass,
                gate,
                up,
                down,
                inter,
                dims.hidden,
                io.x,
                &ms.indices,
                &ms.scores,
                shared_add,
                io.out,
                sc,
                moe_w.slot_of.as_ref(),
                m,
                k,
                dims.num_experts,
            )?;
            return Ok(false);
        }
        GgufMoeRoute::GroupedSgemm => {
            let sc = ms
                .gguf
                .as_ref()
                .context("GroupedSgemm route selected without scratch")?;
            pass.level_barrier(&[&ms.shared_out])?;
            qwen_gguf::moe_grouped_sgemm(
                ctx,
                pass,
                gate,
                up,
                down,
                inter,
                dims.hidden,
                io.x,
                &ms.indices,
                &ms.scores,
                qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate },
                io.out,
                sc,
                moe_w.slot_of.as_ref(),
                m,
                k,
                dims.num_experts,
            )?;
            return Ok(false);
        }
        GgufMoeRoute::GroupedI8 => {
            #[cfg(target_os = "linux")]
            {
                let sc = ms
                    .gguf
                    .as_ref()
                    .context("GroupedI8 route selected without scratch")?;
                pass.level_barrier(&[&ms.shared_out])?;
                qwen_gguf::moe_grouped_i8(
                    ctx,
                    pass,
                    gate,
                    up,
                    down,
                    inter,
                    dims.hidden,
                    io.x,
                    &ms.indices,
                    &ms.scores,
                    qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate },
                    io.out,
                    sc,
                    io.dequant,
                    moe_w.slot_of.as_ref(),
                    m,
                    k,
                    dims.num_experts,
                )?;
                return Ok(false);
            }
            #[cfg(not(target_os = "linux"))]
            anyhow::bail!("GroupedI8 is disabled on non-Linux");
        }
        GgufMoeRoute::GroupedMixedDownI8 => {
            #[cfg(target_os = "linux")]
            {
                let sc = ms
                    .gguf
                    .as_ref()
                    .context("GroupedMixedDownI8 route selected without scratch")?;
                pass.level_barrier(&[&ms.shared_out])?;
                qwen_gguf::moe_grouped_mixed_down_i8(
                    ctx,
                    pass,
                    gate,
                    up,
                    down,
                    inter,
                    dims.hidden,
                    io.x,
                    &ms.indices,
                    &ms.scores,
                    qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate },
                    io.out,
                    sc,
                    io.dequant,
                    moe_w.slot_of.as_ref(),
                    m,
                    k,
                    dims.num_experts,
                )?;
                return Ok(false);
            }
            #[cfg(not(target_os = "linux"))]
            anyhow::bail!("GroupedMixedDownI8 is disabled on non-Linux");
        }
        GgufMoeRoute::GroupedBf16 => {
            let sc = ms
                .gguf
                .as_ref()
                .context("GroupedBf16 route selected without scratch")?;
            pass.level_barrier(&[&ms.shared_out])?;
            qwen_gguf::moe_grouped(
                ctx,
                pass,
                gate,
                up,
                down,
                inter,
                dims.hidden,
                io.x,
                &ms.indices,
                &ms.scores,
                qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate },
                io.out,
                sc,
                moe_w.slot_of.as_ref(),
                m,
                k,
                dims.num_experts,
            )?;
            return Ok(false);
        }
        GgufMoeRoute::UngroupedChunkedDown | GgufMoeRoute::UngroupedDirect => {}
    }
    let (slots, inline_table) = match &moe_w.slot_of {
        Some(table) if inline_slot => (&ms.indices, Some(table)),
        Some(table) => {
            moe::moe_remap_slots(ctx, pass, &ms.indices, table, &ms.slots, m * k)?;
            pass.level_barrier(&[&ms.slots])?;
            (&ms.slots, None)
        }
        None => (&ms.indices, None),
    };
    qwen_gguf::moe_gate_up_slotted(
        ctx,
        pass,
        gate,
        up,
        inter,
        io.x,
        slots,
        inline_table,
        &ms.ea,
        m,
        k,
    )?;
    pass.level_barrier(&[&ms.ea, &ms.shared_out])?;
    let shared_add =
        Some(qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate });
    if route == GgufMoeRoute::UngroupedChunkedDown
        && let Some(down_chunk) =
            gguf_ungrouped_down_chunk_rows(down.ty, inter, g16_down2_unified)
    {
        #[cfg(target_os = "linux")]
        let use_hc = io.hc_inject.is_some_and(|hc| {
            qwen_gguf::moe_down_hc_inject_supported(
                down, inter, &ms.ea, down_chunk, hc.g,
            )
        });
        #[cfg(not(target_os = "linux"))]
        let use_hc = false;
        for r0 in (0..m).step_by(down_chunk) {
            let rows = down_chunk.min(m - r0);
            let ea_r = ms.ea.view(r0 * k * inter, &[rows * k * inter])?;
            let slots_r = slots.view(r0 * k, &[rows * k])?;
            let scores_r = ms.scores.view(r0 * k, &[rows * k])?;
            let sh_out_r =
                ms.shared_out.view(r0 * dims.hidden, &[rows * dims.hidden])?;
            let sh_gate_r = ms.shared_gate.view(r0, &[rows])?;
            let sh_r = Some(qwen_gguf::SharedAdd { out: &sh_out_r, gate: &sh_gate_r });
            #[cfg(target_os = "linux")]
            if use_hc && let Some(hc) = io.hc_inject {
                let hyper_r = hc
                    .hyper
                    .view(r0 * hc.g * dims.hidden, &[rows * hc.g * dims.hidden])?;
                let inj_r = hc.inj.view(r0 * hc.g, &[rows * hc.g])?;
                qwen_gguf::moe_down_hc_inject(
                    ctx,
                    pass,
                    down,
                    inter,
                    dims.hidden,
                    &ea_r,
                    &slots_r,
                    &scores_r,
                    sh_r,
                    qwen_gguf::HcInjectTarget { hyper: &hyper_r, inj: &inj_r, g: hc.g },
                    rows,
                    k,
                )?;
                continue;
            }
            let out_r = io.out.view(r0 * dims.hidden, &[rows * dims.hidden])?;
            qwen_gguf::moe_down_slotted(
                ctx,
                pass,
                down,
                inter,
                dims.hidden,
                &ea_r,
                &slots_r,
                None,
                &scores_r,
                sh_r,
                &out_r,
                rows,
                k,
            )?;
        }
        return Ok(use_hc);
    }
    #[cfg(target_os = "linux")]
    if inline_table.is_none()
        && let Some(hc) = io.hc_inject
        && qwen_gguf::moe_down_hc_inject_supported(down, inter, &ms.ea, m, hc.g)
    {
        qwen_gguf::moe_down_hc_inject(
            ctx,
            pass,
            down,
            inter,
            dims.hidden,
            &ms.ea,
            slots,
            &ms.scores,
            shared_add,
            hc,
            m,
            k,
        )?;
        return Ok(true);
    }
    qwen_gguf::moe_down_slotted(
        ctx,
        pass,
        down,
        inter,
        dims.hidden,
        &ms.ea,
        slots,
        inline_table,
        &ms.scores,
        shared_add,
        io.out,
        m,
        k,
    )?;
    Ok(false)
}

/// GGUF prefill MoE when the shared expert SwiGLU FFN is already running in
/// flight on ANE (launched via `Qwen4AnePrefill::kick_shared_ffn`): runs GPU
/// router + `shared_gate` + `resolve_experts` + routed experts concurrently
/// with ANE, calls `finish_shared` right before combining to wait on the ANE
/// completion fence and unpack `ms.shared_out`, then combines into `io.out`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_moe_ane_shared<'a>(
    ctx: &'a MetalContext,
    mut pass: ComputePass<'a>,
    dims: &MoeDims,
    moe_w: &MoeWeights,
    io: &PrefillMoeIo<'_>,
    ms: &PrefillMoeScratch,
    mut advance_shared: impl FnMut(ComputePass<'a>, &Tensor) -> Result<ComputePass<'a>>,
    finish_shared: impl FnOnce(ComputePass<'a>, &Tensor) -> Result<ComputePass<'a>>,
) -> Result<ComputePass<'a>> {
    let m = io.x.shape()[0];
    let (inter, k) = (dims.moe_intermediate, dims.top_k);
    let grouped = gguf_project_sets(
        ctx,
        &pass,
        io.x,
        &[(&moe_w.gate, &ms.router_logits), (&moe_w.shared_gate, &ms.shared_gate)],
    )?;
    if !grouped {
        router_project_rows(
            ctx,
            &pass,
            &moe_w.gate,
            io.x,
            &ms.router_logits,
            io.dequant,
        )?;
        project_mat(ctx, &pass, io.x, &moe_w.shared_gate, &ms.shared_gate, io.dequant)?;
    }
    pass.level_barrier(&[&ms.router_logits, &ms.shared_gate])?;
    router_select_rows(ctx, &pass, dims, &ms.router_logits, &ms.indices, &ms.scores)?;
    pass.level_barrier(&[&ms.indices, &ms.scores])?;
    if moe_w.slot_of.is_some() {
        resolve_experts(&pass, moe_w, &ms.indices, m * k)?;
    }
    let (gate, up, down) = (
        expert_part(&moe_w.expert_gate)?,
        expert_part(&moe_w.expert_up)?,
        expert_part(&moe_w.expert_down)?,
    );
    if let Some(sc) = &ms.gguf
        && qwen_gguf::use_g16_kernels(ctx)
        && m >= 8
        && qwen_gguf::moe_grouped_sgemm_supports(gate.ty, down.ty)
        && gate.cols.is_multiple_of(32)
        && down.cols.is_multiple_of(32)
        && down.cols == sc.down_cols()
    {
        pass = qwen_gguf::moe_grouped_sgemm_routed_with_steps(
            ctx,
            pass,
            gate,
            up,
            down,
            inter,
            dims.hidden,
            io.x,
            &ms.indices,
            sc,
            moe_w.slot_of.as_ref(),
            m,
            k,
            dims.num_experts,
            |p| advance_shared(p, &ms.shared_out),
        )?;
        pass = finish_shared(pass, &ms.shared_out)?;
        pass.level_barrier(&[&sc.down, &ms.shared_out])?;
        qwen_gguf::moe_combine(
            ctx,
            &pass,
            sc,
            &ms.scores,
            qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate },
            io.out,
            m,
            k,
            dims.hidden,
        )?;
        return Ok(pass);
    }
    if let Some(sc) = &ms.gguf
        && ctx.matrix_units()
        && m >= GGUF_GROUPED_MIN_ROWS
        && qwen_gguf::moe_grouped_supports(gate.ty, down.ty)
        && gate.cols.is_multiple_of(64)
        && down.cols.is_multiple_of(64)
        && down.cols == sc.down_cols()
        && inter.is_multiple_of(32)
        && dims.hidden.is_multiple_of(64)
    {
        pass = qwen_gguf::moe_grouped_routed_with_steps(
            ctx,
            pass,
            gate,
            up,
            down,
            inter,
            dims.hidden,
            io.x,
            &ms.indices,
            sc,
            moe_w.slot_of.as_ref(),
            m,
            k,
            dims.num_experts,
            |p| advance_shared(p, &ms.shared_out),
        )?;
        pass = finish_shared(pass, &ms.shared_out)?;
        pass.level_barrier(&[&sc.down, &ms.shared_out])?;
        qwen_gguf::moe_combine(
            ctx,
            &pass,
            sc,
            &ms.scores,
            qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate },
            io.out,
            m,
            k,
            dims.hidden,
        )?;
        return Ok(pass);
    }
    let slots = match &moe_w.slot_of {
        Some(table) => {
            moe::moe_remap_slots(ctx, &pass, &ms.indices, table, &ms.slots, m * k)?;
            pass.level_barrier(&[&ms.slots])?;
            &ms.slots
        }
        None => &ms.indices,
    };
    qwen_gguf::moe_gate_up(ctx, &pass, gate, up, inter, io.x, slots, &ms.ea, m, k)?;
    pass = finish_shared(pass, &ms.shared_out)?;
    pass.level_barrier(&[&ms.ea, &ms.shared_out])?;
    qwen_gguf::moe_down(
        ctx,
        &pass,
        down,
        inter,
        dims.hidden,
        &ms.ea,
        slots,
        &ms.scores,
        Some(qwen_gguf::SharedAdd { out: &ms.shared_out, gate: &ms.shared_gate }),
        io.out,
        m,
        k,
    )?;
    Ok(pass)
}

/// `out[r]` = the embedding rows of `ids` (`[m]`), for a table of either
/// storage.
pub(crate) fn embed_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &LinearWeights,
    ids: &Tensor,
    out: &Tensor,
) -> Result<()> {
    match table {
        LinearWeights::Affine(w) => quant::gather_rows_quant(ctx, pass, w, ids, out),
        LinearWeights::Gguf(_) => {
            qwen_gguf::embed_bf16(ctx, pass, expert_part(table)?, ids, out, ids.numel())
        }
    }
}
