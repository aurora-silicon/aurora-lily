//! Rust dispatch wrappers for Mistral Multimodal Embed (Clipstral) kernels.
//!
//! All non-matrix kernels live in `vulkan/mistral_embed.comp` using 16-bit
//! `LILY_BF16_BITS` operations so they run bit-identically on M5 (matrix units),
//! M4 (G16), and M1 (G13). On M5 (`ctx.matrix_units()`), dense GEMMs with
//! `M >= 9` dispatch to `gemm::gemm_bf16_nt[_bias]` and FlashAttention to
//! `vulkan/mistral_embed_attn_mu.comp`.

use anyhow::{Result, ensure};

use crate::kernels::gemm;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// Query tile size for FlashAttention on M5 matrix units (`mistral_embed_attn_mu_d128`).
pub const ATTN_MU_BQ: usize = 32;
/// Query tile size for FlashAttention on non-matrix-unit GPUs (`mistral_embed_attn_scalar_d128`).
pub const ATTN_SCALAR_BQ: usize = 16;
/// Row threshold below which BF16 GEMV runs instead of tiled/matrix GEMM.
pub const GEMV_MAX_M: usize = 8;

/// RMSNorm (`F.rms_norm(x.float(), ..., eps).type_as(x) * weight`), BF16 -> BF16.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    dst: &Tensor,
    rows: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        h > 0 && h.is_multiple_of(4),
        "rmsnorm H {h} must be a positive multiple of 4"
    );
    ensure!(
        x.dtype() == DType::BF16
            && w.dtype() == DType::BF16
            && dst.dtype() == DType::BF16
    );
    ensure!(x.numel() >= rows * h && w.numel() >= h && dst.numel() >= rows * h);
    let pipeline =
        ctx.pipeline("mistral_embed_rmsnorm_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[x.binding(), w.binding(), dst.binding()],
        &[Param::U32(h as u32), Param::F32(eps)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused residual add (`x += b`) followed by RMSNorm (`dst = rmsnorm(x)`), BF16.
#[allow(clippy::too_many_arguments)]
pub fn add_rmsnorm_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    b: &Tensor,
    w: &Tensor,
    dst: &Tensor,
    rows: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        h > 0 && h.is_multiple_of(4),
        "add_rmsnorm H {h} must be a positive multiple of 4"
    );
    ensure!(
        x.dtype() == DType::BF16
            && b.dtype() == DType::BF16
            && w.dtype() == DType::BF16
            && dst.dtype() == DType::BF16
    );
    ensure!(
        x.numel() >= rows * h
            && b.numel() >= rows * h
            && w.numel() >= h
            && dst.numel() >= rows * h
    );
    let pipeline =
        ctx.pipeline("mistral_embed_add_rmsnorm_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[x.binding(), b.binding(), w.binding(), dst.binding()],
        &[Param::U32(h as u32), Param::F32(eps)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// LayerNorm with weight and bias, BF16 -> BF16.
#[allow(clippy::too_many_arguments)]
pub fn layernorm_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    bias: &Tensor,
    dst: &Tensor,
    rows: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        h > 0 && h.is_multiple_of(4),
        "layernorm H {h} must be a positive multiple of 4"
    );
    ensure!(
        x.dtype() == DType::BF16
            && w.dtype() == DType::BF16
            && bias.dtype() == DType::BF16
            && dst.dtype() == DType::BF16
    );
    ensure!(
        x.numel() >= rows * h
            && w.numel() >= h
            && bias.numel() >= h
            && dst.numel() >= rows * h
    );
    let pipeline =
        ctx.pipeline("mistral_embed_layernorm_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[x.binding(), w.binding(), bias.binding(), dst.binding()],
        &[Param::U32(h as u32), Param::F32(eps)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused residual add (`x += res`) followed by LayerNorm (`dst = layernorm(x)`), BF16.
#[allow(clippy::too_many_arguments)]
pub fn add_layernorm_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    res: &Tensor,
    w: &Tensor,
    bias: &Tensor,
    dst: &Tensor,
    rows: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        h > 0 && h.is_multiple_of(4),
        "add_layernorm H {h} must be a positive multiple of 4"
    );
    ensure!(
        x.dtype() == DType::BF16
            && res.dtype() == DType::BF16
            && w.dtype() == DType::BF16
            && bias.dtype() == DType::BF16
            && dst.dtype() == DType::BF16
    );
    let pipeline =
        ctx.pipeline("mistral_embed_add_layernorm_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[x.binding(), res.binding(), w.binding(), bias.binding(), dst.binding()],
        &[Param::U32(h as u32), Param::F32(eps)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// In-place `a += b` over `numel` BF16 values (`numel` multiple of 4).
pub fn add_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    numel: usize,
) -> Result<()> {
    ensure!(numel.is_multiple_of(4), "add_bf16 numel {numel} must be a multiple of 4");
    ensure!(a.dtype() == DType::BF16 && b.dtype() == DType::BF16);
    ensure!(a.numel() >= numel && b.numel() >= numel);
    let pipeline = ctx.pipeline("mistral_embed_add_bf16", SOURCE, MslVersion::V3_1)?;
    let n4 = numel / 4;
    pass.dispatch_with(
        &pipeline,
        &[a.binding(), b.binding()],
        &[],
        Grid::Threads { grid: (n4, 1, 1), threadgroup: (256.min(n4.max(1)), 1, 1) },
    )
}

/// Fused `dst[r, c] = bf16(bf16(silu(gu[r, c])) * gu[r, ff + c])`.
pub fn silu_mul_gu_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gu: &Tensor,
    dst: &Tensor,
    rows: usize,
    ff: usize,
) -> Result<()> {
    ensure!(
        ff > 0 && ff.is_multiple_of(4),
        "silu_mul_gu FF {ff} must be a multiple of 4"
    );
    ensure!(gu.dtype() == DType::BF16 && dst.dtype() == DType::BF16);
    ensure!(gu.numel() >= rows * 2 * ff && dst.numel() >= rows * ff);
    let pipeline =
        ctx.pipeline("mistral_embed_silu_mul_gu_bf16", SOURCE, MslVersion::V3_1)?;
    let ff4 = ff / 4;
    pass.dispatch_with(
        &pipeline,
        &[gu.binding(), dst.binding()],
        &[Param::U32(ff as u32)],
        Grid::Threads { grid: (ff4, rows, 1), threadgroup: (256.min(ff4), 1, 1) },
    )
}

/// In-place exact-erf GELU over `numel` BF16 values (`numel` multiple of 4).
pub fn gelu_erf_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    numel: usize,
) -> Result<()> {
    ensure!(
        numel.is_multiple_of(4),
        "gelu_erf_bf16 numel {numel} must be a multiple of 4"
    );
    ensure!(x.dtype() == DType::BF16 && x.numel() >= numel);
    let pipeline =
        ctx.pipeline("mistral_embed_gelu_erf_bf16", SOURCE, MslVersion::V3_1)?;
    let n4 = numel / 4;
    pass.dispatch_with(
        &pipeline,
        &[x.binding()],
        &[],
        Grid::Threads { grid: (n4, 1, 1), threadgroup: (256.min(n4.max(1)), 1, 1) },
    )
}

/// In-place 1D interleaved RoPE on Q and K thirds of fused `qkv [rows, 3*h]`.
#[allow(clippy::too_many_arguments)]
pub fn rope_1d_qkv_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    positions: &Tensor,
    rows: usize,
    h: usize,
    head_dim: usize,
    theta: f32,
) -> Result<()> {
    ensure!(qkv.dtype() == DType::BF16 && positions.dtype() == DType::U32);
    ensure!(qkv.numel() >= rows * 3 * h && positions.numel() >= rows);
    ensure!(h.is_multiple_of(head_dim) && head_dim.is_multiple_of(2));
    let pipeline =
        ctx.pipeline("mistral_embed_rope_1d_qkv_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[qkv.binding(), positions.binding()],
        &[Param::U32(h as u32), Param::U32(head_dim as u32), Param::F32(theta)],
        Grid::Threads { grid: (h, rows, 1), threadgroup: (256.min(h), 1, 1) },
    )
}

/// In-place 2D interleaved RoPE on Q and K thirds of fused `qkv [rows, 3*h]`.
/// `positions_hw` is `U32 [2 * rows]` with interleaved `(h, w)` coordinates.
#[allow(clippy::too_many_arguments)]
pub fn rope_2d_qkv_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    positions_hw: &Tensor,
    rows: usize,
    h: usize,
    head_dim: usize,
    theta: f32,
) -> Result<()> {
    ensure!(qkv.dtype() == DType::BF16 && positions_hw.dtype() == DType::U32);
    ensure!(qkv.numel() >= rows * 3 * h && positions_hw.numel() >= 2 * rows);
    ensure!(h.is_multiple_of(head_dim) && head_dim.is_multiple_of(4));
    let pipeline =
        ctx.pipeline("mistral_embed_rope_2d_qkv_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[qkv.binding(), positions_hw.binding()],
        &[Param::U32(h as u32), Param::U32(head_dim as u32), Param::F32(theta)],
        Grid::Threads { grid: (h, rows, 1), threadgroup: (256.min(h), 1, 1) },
    )
}

/// In-place 3D rotate-half RoPE on Q and K thirds of fused `qkv [rows, 3*h]`.
#[allow(clippy::too_many_arguments)]
pub fn rope_3d_qkv_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    rows: usize,
    h: usize,
    head_dim: usize,
    grid_h: usize,
    grid_w: usize,
    theta: f32,
) -> Result<()> {
    ensure!(qkv.dtype() == DType::BF16 && qkv.numel() >= rows * 3 * h);
    ensure!(h.is_multiple_of(head_dim) && head_dim.is_multiple_of(2));
    ensure!(grid_h > 0 && grid_w > 0 && rows.is_multiple_of(grid_h * grid_w));
    let pipeline =
        ctx.pipeline("mistral_embed_rope_3d_qkv_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[qkv.binding()],
        &[
            Param::U32(h as u32),
            Param::U32(head_dim as u32),
            Param::U32(grid_h as u32),
            Param::U32(grid_w as u32),
            Param::F32(theta),
        ],
        Grid::Threads { grid: (h, rows, 1), threadgroup: (256.min(h), 1, 1) },
    )
}

/// 2x2 spatial unfold in PyTorch `F.unfold` `(d, kh, kw)` order for packed images.
/// `meta` is `U32 [4 * total_merged]` with `(src_img_offset, grid_w, mr, mc)` per token.
pub fn patch_merge_unfold_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    meta: &Tensor,
    total_merged: usize,
    d: usize,
) -> Result<()> {
    ensure!(src.dtype() == DType::BF16 && dst.dtype() == DType::BF16);
    ensure!(meta.dtype() == DType::U32 && meta.numel() >= 4 * total_merged);
    ensure!(dst.numel() >= total_merged * 4 * d);
    let pipeline = ctx.pipeline(
        "mistral_embed_patch_merge_unfold_bf16",
        SOURCE,
        MslVersion::V3_1,
    )?;
    pass.dispatch_with(
        &pipeline,
        &[src.binding(), dst.binding(), meta.binding()],
        &[Param::U32(d as u32)],
        Grid::Threads { grid: (d, total_merged, 1), threadgroup: (256.min(d), 1, 1) },
    )
}

/// Gathers `batch` EOS token rows from `src [N, h]` into `dst [batch, h]`.
pub fn pool_eos_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    eos_indices: &Tensor,
    batch: usize,
    h: usize,
) -> Result<()> {
    ensure!(
        h.is_multiple_of(4) && src.dtype() == DType::BF16 && dst.dtype() == DType::BF16
    );
    ensure!(eos_indices.dtype() == DType::U32 && eos_indices.numel() >= batch);
    ensure!(dst.numel() >= batch * h);
    let pipeline =
        ctx.pipeline("mistral_embed_pool_eos_bf16", SOURCE, MslVersion::V3_1)?;
    let h4 = h / 4;
    pass.dispatch_with(
        &pipeline,
        &[src.binding(), dst.binding(), eos_indices.binding()],
        &[Param::U32(h as u32)],
        Grid::Threads { grid: (h4, batch, 1), threadgroup: (256.min(h4), 1, 1) },
    )
}

/// Per-segment `amax` pooling over `src [N, h]` into `dst [batch, h]`.
/// `segs` is `U32 [2 * batch]` with `(start_row, end_row)` per item.
pub fn pool_amax_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    segs: &Tensor,
    batch: usize,
    h: usize,
) -> Result<()> {
    ensure!(
        h.is_multiple_of(4) && src.dtype() == DType::BF16 && dst.dtype() == DType::BF16
    );
    ensure!(segs.dtype() == DType::U32 && segs.numel() >= 2 * batch);
    ensure!(dst.numel() >= batch * h);
    let pipeline =
        ctx.pipeline("mistral_embed_pool_amax_bf16", SOURCE, MslVersion::V3_1)?;
    let h4 = h / 4;
    pass.dispatch_with(
        &pipeline,
        &[src.binding(), dst.binding(), segs.binding()],
        &[Param::U32(h as u32)],
        Grid::Threads { grid: (h4, batch, 1), threadgroup: (256.min(h4), 1, 1) },
    )
}

/// Converts `src [batch, d]` BF16 to `dst [batch, d]` F32, optionally L2-normalizing in F32.
pub fn l2_norm_bf16_to_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    batch: usize,
    d: usize,
    normalize: bool,
) -> Result<()> {
    ensure!(
        d.is_multiple_of(4) && src.dtype() == DType::BF16 && dst.dtype() == DType::F32
    );
    ensure!(src.numel() >= batch * d && dst.numel() >= batch * d);
    let pipeline =
        ctx.pipeline("mistral_embed_l2_norm_bf16_to_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[src.binding(), dst.binding()],
        &[Param::U32(d as u32), Param::U32(u32::from(normalize))],
        Grid::Threadgroups { groups: (batch, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Smart BF16 linear projection `C[m, n] = A[m, k] @ B[n, k]^T (+ bias[n])`:
/// - `m <= 8`: multi-row BF16 GEMV (universal: M5, M4, M1)
/// - `m >= 9` on M5 (`ctx.matrix_units()`): cooperative-matrix NAX BF16 GEMM
/// - `m >= 9` on M4/M1: FP16-FMA-widened tiled BF16 SGEMM (32x64 for `m <= 32`, 64x128 for `m > 32`)
#[allow(clippy::too_many_arguments)]
pub fn linear_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    ensure!(m > 0 && n > 0 && k > 0);
    ensure!(
        k.is_multiple_of(32),
        "linear_bf16 requires K ({k}) to be a multiple of 32"
    );
    ensure!(
        a.dtype() == DType::BF16
            && b.dtype() == DType::BF16
            && c.dtype() == DType::BF16
    );
    ensure!(a.numel() >= m * k && b.numel() >= n * k && c.numel() >= m * n);
    if let Some(bv) = bias {
        ensure!(bv.dtype() == DType::BF16 && bv.numel() >= n);
    }

    if m <= GEMV_MAX_M {
        const NAMES: [&str; GEMV_MAX_M] = [
            "mistral_embed_gemv_bf16_m1",
            "mistral_embed_gemv_bf16_m2",
            "mistral_embed_gemv_bf16_m3",
            "mistral_embed_gemv_bf16_m4",
            "mistral_embed_gemv_bf16_m5",
            "mistral_embed_gemv_bf16_m6",
            "mistral_embed_gemv_bf16_m7",
            "mistral_embed_gemv_bf16_m8",
        ];
        let pipeline = ctx.pipeline(NAMES[m - 1], SOURCE, MslVersion::V3_1)?;
        let bias_binding = bias.map_or_else(|| c.binding(), Tensor::binding);
        return pass.dispatch_with(
            &pipeline,
            &[a.binding(), b.binding(), c.binding(), bias_binding],
            &[
                Param::U32(k as u32),
                Param::U32(n as u32),
                Param::U32(u32::from(bias.is_some())),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(8), 1, 1),
                threadgroup: (128, 1, 1),
            },
        );
    }

    if ctx.matrix_units() {
        let a_view = a.view(0, &[m, k])?;
        let b_view = b.view(0, &[n, k])?;
        let c_view = c.view(0, &[m, n])?;
        return match bias {
            Some(bv) => {
                gemm::gemm_bf16_nt_bias(ctx, pass, &a_view, &b_view, bv, &c_view)
            }
            None => gemm::gemm_bf16_nt(ctx, pass, &a_view, &b_view, &c_view),
        };
    }

    let bias_binding = bias.map_or_else(|| c.binding(), Tensor::binding);
    if m <= 32 {
        let pipeline =
            ctx.pipeline("mistral_embed_sgemm_bf16_small", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), b.binding(), c.binding(), bias_binding],
            &[
                Param::U32(k as u32),
                Param::U32(n as u32),
                Param::U32(m as u32),
                Param::U32(u32::from(bias.is_some())),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(64), m.div_ceil(32), 1),
                threadgroup: (128, 1, 1),
            },
        )
    } else {
        let pipeline =
            ctx.pipeline("mistral_embed_sgemm_bf16", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), b.binding(), c.binding(), bias_binding],
            &[
                Param::U32(k as u32),
                Param::U32(n as u32),
                Param::U32(m as u32),
                Param::U32(u32::from(bias.is_some())),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(128), m.div_ceil(64), 1),
                threadgroup: (256, 1, 1),
            },
        )
    }
}

/// Builds the host-side `tiles` descriptor (`[q_start, q_end, seg_start, seg_end]`
/// per tile) for packed variable-length segments `segs` (`(seg_start, seg_end)`).
pub fn build_attention_tiles(segs: &[(usize, usize)], bq: usize) -> Vec<u32> {
    let mut tiles = Vec::new();
    for &(start, end) in segs {
        let mut q = start;
        while q < end {
            let q_end = (q + bq).min(end);
            tiles.extend_from_slice(&[
                q as u32,
                q_end as u32,
                start as u32,
                end as u32,
            ]);
            q = q_end;
        }
    }
    tiles
}

/// Whether the device should use the non-NAX 8x8x8 FP16 -> FP32 cooperative-matrix
/// attention kernel (`mistral_embed_attn_m8_d128` in `embed_attn_m8.comp`).
pub fn attention_m8_supported(ctx: &MetalContext) -> bool {
    !ctx.matrix_units()
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 128
        && ctx.max_workgroup_shared_memory() >= 16384
}

/// Packed FlashAttention (`head_dim = 128`) over fused `qkv [N, 3*h]` -> `out [N, h]`.
/// Dispatches `mistral_embed_attn_mu_d128` on 16x16 matrix-unit GPUs
/// (`ctx.matrix_units()`), `mistral_embed_attn_m8_d128` on non-NAX GPUs with
/// 8x8x8 FP16 cooperative matrices (`ctx.matrix8_f16()`), and falls back to
/// `mistral_embed_attn_scalar_d128` otherwise.
#[allow(clippy::too_many_arguments)]
pub fn attention_d128(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    out: &Tensor,
    tiles: &Tensor,
    num_tiles: usize,
    heads: usize,
    is_causal: bool,
) -> Result<()> {
    let (name, ver) = if ctx.matrix_units() {
        ("mistral_embed_attn_mu_d128", MslVersion::V4_0)
    } else if attention_m8_supported(ctx) {
        ("mistral_embed_attn_m8_d128", MslVersion::V3_1)
    } else {
        ("mistral_embed_attn_scalar_d128", MslVersion::V3_1)
    };
    attention_d128_kernel(
        ctx, pass, qkv, out, tiles, num_tiles, heads, is_causal, name, ver,
    )
}

/// Explicitly dispatches the scalar `mistral_embed_attn_scalar_d128` fallback
/// (for unit tests comparing the M8 and scalar paths).
#[allow(clippy::too_many_arguments)]
pub fn attention_d128_scalar(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    out: &Tensor,
    tiles: &Tensor,
    num_tiles: usize,
    heads: usize,
    is_causal: bool,
) -> Result<()> {
    attention_d128_kernel(
        ctx,
        pass,
        qkv,
        out,
        tiles,
        num_tiles,
        heads,
        is_causal,
        "mistral_embed_attn_scalar_d128",
        MslVersion::V3_1,
    )
}

#[allow(clippy::too_many_arguments)]
fn attention_d128_kernel(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    out: &Tensor,
    tiles: &Tensor,
    num_tiles: usize,
    heads: usize,
    is_causal: bool,
    name: &'static str,
    ver: MslVersion,
) -> Result<()> {
    let h = heads * 128;
    ensure!(num_tiles > 0 && heads > 0);
    ensure!(qkv.dtype() == DType::BF16 && out.dtype() == DType::BF16);
    ensure!(tiles.dtype() == DType::U32 && tiles.numel() >= 4 * num_tiles);
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint(qkv, out, "mistral_embed attn qkv/out")?;
        crate::kernels::ensure_disjoint(tiles, out, "mistral_embed attn tiles/out")?;
    }
    let scale = 1.0f32 / (128.0f32).sqrt();
    let pipeline = ctx.pipeline(name, SOURCE, ver)?;
    pass.dispatch_with(
        &pipeline,
        &[qkv.binding(), out.binding(), tiles.binding()],
        &[Param::U32(h as u32), Param::F32(scale), Param::U32(u32::from(is_causal))],
        Grid::Threadgroups { groups: (num_tiles, heads, 1), threadgroup: (128, 1, 1) },
    )
}

/// Packs row-major BF16 `src[row_offset..row_offset+m, channels]` into an
/// imported ANE FP16 surface `dst` (`[1, channels, 1, chunk_m]`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn ane_pack_bf16_to_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &crate::metal::GpuBuffer,
    row_offset: usize,
    m: usize,
    channels: usize,
    row_stride_bytes: usize,
) -> Result<()> {
    ensure!(m > 0 && channels > 0 && src.dtype() == DType::BF16);
    ensure!(src.numel() >= (row_offset + m) * channels);
    ensure!(
        row_stride_bytes.is_multiple_of(2)
            && row_stride_bytes >= 2 * m
            && dst.length() >= channels * row_stride_bytes
    );
    let pipeline =
        ctx.pipeline("mistral_embed_ane_pack_bf16_to_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[src.binding(), (dst, 0)],
        &[
            Param::U32(m as u32),
            Param::U32(channels as u32),
            Param::U32((row_stride_bytes / 2) as u32),
            Param::U32(row_offset as u32),
        ],
        Grid::Threadgroups {
            groups: (channels.div_ceil(16), m.div_ceil(16), 1),
            threadgroup: (16, 16, 1),
        },
    )
}

/// Unpacks an imported ANE FP16 surface `src` (`[1, out_c, 1, chunk_m]`) into
/// row-major BF16 `dst[row_offset..row_offset+m, out_c]`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn ane_unpack_f16_to_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &crate::metal::GpuBuffer,
    src_stride_bytes: usize,
    dst: &Tensor,
    row_offset: usize,
    m: usize,
    out_c: usize,
) -> Result<()> {
    ensure!(m > 0 && out_c > 0 && dst.dtype() == DType::BF16);
    ensure!(dst.numel() >= (row_offset + m) * out_c);
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= 2 * m
            && src.length() >= out_c * src_stride_bytes
    );
    let pipeline =
        ctx.pipeline("mistral_embed_ane_unpack_f16_to_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[(src, 0), dst.binding()],
        &[
            Param::U32(m as u32),
            Param::U32(out_c as u32),
            Param::U32((src_stride_bytes / 2) as u32),
            Param::U32(row_offset as u32),
        ],
        Grid::Threadgroups {
            groups: (m.div_ceil(16), out_c.div_ceil(16), 1),
            threadgroup: (16, 16, 1),
        },
    )
}

/// Fused RMSNorm + transpose/pack directly into an imported ANE FP16 surface.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_to_ane_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    dst: &crate::metal::GpuBuffer,
    dst_stride_bytes: usize,
    row_offset: usize,
    m: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    ensure!(m > 0 && h > 0 && h.is_multiple_of(16));
    ensure!(x.dtype() == DType::BF16 && w.dtype() == DType::BF16);
    ensure!(x.numel() >= (row_offset + m) * h && w.numel() >= h);
    ensure!(
        dst_stride_bytes.is_multiple_of(2)
            && dst_stride_bytes >= 2 * m
            && dst.length() >= h * dst_stride_bytes
    );
    let pipeline =
        ctx.pipeline("mistral_embed_rmsnorm_to_ane_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[x.binding(), w.binding(), (dst, 0)],
        &[
            Param::U32(m as u32),
            Param::U32(h as u32),
            Param::U32((dst_stride_bytes / 2) as u32),
            Param::U32(row_offset as u32),
            Param::F32(eps),
        ],
        Grid::Threadgroups { groups: (m.div_ceil(16), 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused ANE unpack (`src_ane`) + residual add (`x += src`) + RMSNorm (`w`) +
/// ANE pack (`dst_ane`) in a single GPU dispatch.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn ane_add_rmsnorm_to_ane_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    src: &crate::metal::GpuBuffer,
    src_stride_bytes: usize,
    w: &Tensor,
    dst: &crate::metal::GpuBuffer,
    dst_stride_bytes: usize,
    row_offset: usize,
    m: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    ensure!(m > 0 && h > 0 && h.is_multiple_of(16));
    ensure!(x.dtype() == DType::BF16 && w.dtype() == DType::BF16);
    ensure!(x.numel() >= (row_offset + m) * h && w.numel() >= h);
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= 2 * m
            && src.length() >= h * src_stride_bytes
    );
    ensure!(
        dst_stride_bytes.is_multiple_of(2)
            && dst_stride_bytes >= 2 * m
            && dst.length() >= h * dst_stride_bytes
    );
    let pipeline = ctx.pipeline(
        "mistral_embed_ane_add_rmsnorm_to_ane_f16",
        SOURCE,
        MslVersion::V3_1,
    )?;
    pass.dispatch_with(
        &pipeline,
        &[x.binding(), (src, 0), w.binding(), (dst, 0)],
        &[
            Param::U32(m as u32),
            Param::U32(h as u32),
            Param::U32((src_stride_bytes / 2) as u32),
            Param::U32((dst_stride_bytes / 2) as u32),
            Param::U32(row_offset as u32),
            Param::F32(eps),
        ],
        Grid::Threadgroups { groups: (m.div_ceil(16), 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused ANE QKV unpack + interleaved 1D or 2D RoPE on Q & K -> `dst_qkv [total_m, 3*h]`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn ane_unpack_qkv_rope(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &crate::metal::GpuBuffer,
    src_stride_bytes: usize,
    dst_qkv: &Tensor,
    pos: &Tensor,
    row_offset: usize,
    m: usize,
    h: usize,
    head_dim: usize,
    theta: f32,
    is_2d: bool,
) -> Result<()> {
    ensure!(m > 0 && h > 0 && h.is_multiple_of(16) && head_dim.is_multiple_of(16));
    ensure!(dst_qkv.dtype() == DType::BF16 && pos.dtype() == DType::U32);
    ensure!(dst_qkv.numel() >= (row_offset + m) * 3 * h);
    ensure!(pos.numel() >= (row_offset + m) * if is_2d { 2 } else { 1 });
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= 2 * m
            && src.length() >= 3 * h * src_stride_bytes
    );
    let name = if is_2d {
        "mistral_embed_ane_unpack_qkv_rope_2d"
    } else {
        "mistral_embed_ane_unpack_qkv_rope_1d"
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[(src, 0), dst_qkv.binding(), pos.binding()],
        &[
            Param::U32(m as u32),
            Param::U32(h as u32),
            Param::U32(head_dim as u32),
            Param::U32((src_stride_bytes / 2) as u32),
            Param::U32(row_offset as u32),
            Param::F32(theta),
        ],
        Grid::Threadgroups {
            groups: (m.div_ceil(16), (3 * h).div_ceil(16), 1),
            threadgroup: (16, 16, 1),
        },
    )
}

/// Split Q8_32 linear projection `C[M, N] = A[M, K] @ dequant(Q[N, K], S[N, K/32])^T [+ bias]`.
///
/// Dispatches:
/// - `M <= 8`: Split Q8_32 GEMV (`mistral_embed_gemv_q8_m1..m8`, ~1.8-1.9x faster on M5/M4/M1)
/// - `M > 8 && matrix_units`: M5 NAX cooperative-matrix Q8_32 GEMM
///   (64x32-tile `r32c` form: spill-free on Borealis)
/// - `M <= 32 && !matrix_units`: `mistral_embed_sgemm_q8_small` (32x64 tile)
/// - `M > 32 && !matrix_units`: `mistral_embed_sgemm_q8` (64x128 tile)
#[allow(clippy::too_many_arguments)]
pub fn linear_q8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    q: &Tensor,
    s: &Tensor,
    bias: Option<&Tensor>,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    ensure!(
        m > 0 && n > 0 && k > 0 && k.is_multiple_of(32),
        "Q8_32 K {k} must divide 32"
    );
    ensure!(
        a.dtype() == DType::BF16
            && q.dtype() == DType::I8
            && s.dtype() == DType::F16
            && c.dtype() == DType::BF16
    );
    ensure!(
        a.numel() >= m * k
            && q.numel() >= n * k
            && s.numel() >= n * (k / 32)
            && c.numel() >= m * n
    );
    let bias_binding = match bias {
        Some(bi) => {
            ensure!(bi.dtype() == DType::BF16 && bi.numel() >= n);
            bi.binding()
        }
        None => c.binding(),
    };

    if m <= GEMV_MAX_M {
        let name = match m {
            1 => "mistral_embed_gemv_q8_m1",
            2 => "mistral_embed_gemv_q8_m2",
            3 => "mistral_embed_gemv_q8_m3",
            4 => "mistral_embed_gemv_q8_m4",
            5 => "mistral_embed_gemv_q8_m5",
            6 => "mistral_embed_gemv_q8_m6",
            7 => "mistral_embed_gemv_q8_m7",
            _ => "mistral_embed_gemv_q8_m8",
        };
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), q.binding(), s.binding(), c.binding(), bias_binding],
            &[
                Param::U32(k as u32),
                Param::U32(n as u32),
                Param::U32(u32::from(bias.is_some())),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(8), 1, 1),
                threadgroup: (128, 1, 1),
            },
        )
    } else if ctx.matrix_units() {
        linear_q8_r32c(ctx, pass, a, q, s, bias, c, m, n, k)
    } else if m <= 32 {
        let pipeline =
            ctx.pipeline("mistral_embed_sgemm_q8_small", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), q.binding(), s.binding(), c.binding(), bias_binding],
            &[
                Param::U32(k as u32),
                Param::U32(n as u32),
                Param::U32(m as u32),
                Param::U32(u32::from(bias.is_some())),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(64), m.div_ceil(32), 1),
                threadgroup: (128, 1, 1),
            },
        )
    } else {
        let pipeline =
            ctx.pipeline("mistral_embed_sgemm_q8", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), q.binding(), s.binding(), c.binding(), bias_binding],
            &[
                Param::U32(k as u32),
                Param::U32(n as u32),
                Param::U32(m as u32),
                Param::U32(u32::from(bias.is_some())),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(128), m.div_ceil(64), 1),
                threadgroup: (256, 1, 1),
            },
        )
    }
}

/// 64x32-tile (64-thread) Q8_32 NAX GEMM variant
/// (`mistral_embed_gemm_q8_nt[_bias]_nax_r32c`): each subgroup owns a 32x32
/// tile (4 accumulators) instead of a 32x64 tile, keeping the B-decode
/// efficiency of the 64-wide tile while removing its Borealis spills.
/// Matrix-units only; `m > 8`.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_r32c(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    q: &Tensor,
    s: &Tensor,
    bias: Option<&Tensor>,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    ensure!(
        m > GEMV_MAX_M && n > 0 && k > 0 && k.is_multiple_of(32),
        "linear_q8_r32c requires m > {GEMV_MAX_M}, n > 0, K a multiple of 32 (m={m}, n={n}, k={k})"
    );
    ensure!(ctx.matrix_units(), "linear_q8_r32c requires matrix units");
    ensure!(
        a.dtype() == DType::BF16
            && q.dtype() == DType::I8
            && s.dtype() == DType::F16
            && c.dtype() == DType::BF16
    );
    ensure!(
        a.numel() >= m * k
            && q.numel() >= n * k
            && s.numel() >= n * (k / 32)
            && c.numel() >= m * n
    );
    if let Some(bi) = bias {
        ensure!(bi.dtype() == DType::BF16 && bi.numel() >= n);
        let pipeline = ctx.pipeline(
            "mistral_embed_gemm_q8_nt_bias_nax_r32c",
            SOURCE,
            MslVersion::V4_0,
        )?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), q.binding(), s.binding(), c.binding(), bi.binding()],
            &[Param::U32(k as u32), Param::U32(n as u32), Param::U32(m as u32)],
            Grid::Threadgroups {
                groups: (n.div_ceil(32), m.div_ceil(64), 1),
                threadgroup: (64, 1, 1),
            },
        )
    } else {
        let pipeline = ctx.pipeline(
            "mistral_embed_gemm_q8_nt_nax_r32c",
            SOURCE,
            MslVersion::V4_0,
        )?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), q.binding(), s.binding(), c.binding()],
            &[Param::U32(k as u32), Param::U32(n as u32), Param::U32(m as u32)],
            Grid::Threadgroups {
                groups: (n.div_ceil(32), m.div_ceil(64), 1),
                threadgroup: (64, 1, 1),
            },
        )
    }
}

/// Benchmark-only baseline for the 32-row Q8_32 NAX GEMM
/// (`mistral_embed_gemm_q8_nt[_bias]_nax`): 64x64 tile, 8 accumulators per
/// subgroup, 106:146 Borealis spills. Production dispatch uses
/// [`linear_q8_r32c`]; this helper exists only so the `#[ignore]` ABBA bench
/// can A/B against the shipped kernel. Matrix-units only; `m > 8`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q8_baseline(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    q: &Tensor,
    s: &Tensor,
    bias: Option<&Tensor>,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    ensure!(
        m > GEMV_MAX_M && n > 0 && k > 0 && k.is_multiple_of(32),
        "linear_q8_baseline requires m > {GEMV_MAX_M}, n > 0, K a multiple of 32 (m={m}, n={n}, k={k})"
    );
    ensure!(ctx.matrix_units(), "linear_q8_baseline requires matrix units");
    if let Some(bi) = bias {
        ensure!(bi.dtype() == DType::BF16 && bi.numel() >= n);
        let pipeline = ctx.pipeline(
            "mistral_embed_gemm_q8_nt_bias_nax",
            SOURCE,
            MslVersion::V4_0,
        )?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), q.binding(), s.binding(), c.binding(), bi.binding()],
            &[Param::U32(k as u32), Param::U32(n as u32), Param::U32(m as u32)],
            Grid::Threadgroups {
                groups: (n.div_ceil(64), m.div_ceil(64), 1),
                threadgroup: (64, 1, 1),
            },
        )
    } else {
        let pipeline =
            ctx.pipeline("mistral_embed_gemm_q8_nt_nax", SOURCE, MslVersion::V4_0)?;
        pass.dispatch_with(
            &pipeline,
            &[a.binding(), q.binding(), s.binding(), c.binding()],
            &[Param::U32(k as u32), Param::U32(n as u32), Param::U32(m as u32)],
            Grid::Threadgroups {
                groups: (n.div_ceil(64), m.div_ceil(64), 1),
                threadgroup: (64, 1, 1),
            },
        )
    }
}
