//! EmbeddingGemma 2 multimodal Vulkan compute kernels (`vulkan/embeddinggemma2_mm.comp`):
//! soft-token scatter, Vision (`gemma4v`), and Audio Conformer (`gemma4a`).

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::{f32_bytes, glm53, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Empty on Metal: these kernels live in `vulkan/embeddinggemma2_mm.comp` and
/// are built to SPIR-V by `build.rs` on Linux.
pub const SOURCE: &str = "";

fn check_dtype(ts: &[&Tensor], dt: DType, name: &str) -> Result<()> {
    for t in ts {
        ensure!(t.dtype() == dt, "{name} expects {dt:?}, got {:?}", t.dtype());
    }
    Ok(())
}

fn check_f32(ts: &[&Tensor], name: &str) -> Result<()> {
    check_dtype(ts, DType::F32, name)
}

fn check_bf16(ts: &[&Tensor], name: &str) -> Result<()> {
    check_dtype(ts, DType::BF16, name)
}

fn check_disjoint_ro(reads: &[&Tensor], writes: &[&Tensor], name: &str) -> Result<()> {
    #[cfg(target_os = "linux")]
    for r in reads {
        for w in writes {
            crate::kernels::ensure_disjoint(r, w, name)?;
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (reads, writes, name);
    Ok(())
}

/// Overwrites rows `dst_rows[i]` in `x_f32 [M, H]` and `x_bf16 [M, H]` with unscaled
/// F32 multimodal soft tokens `[n_soft, H]`.
#[allow(clippy::too_many_arguments)]
pub fn scatter_soft_tokens(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src_soft_f32: &Tensor,
    dst_rows: &Tensor,
    x_f32: &Tensor,
    x_bf16: &Tensor,
    h: usize,
    n_soft: usize,
) -> Result<()> {
    if n_soft == 0 {
        return Ok(());
    }
    check_f32(&[src_soft_f32, x_f32], "eg2 scatter f32")?;
    check_dtype(&[dst_rows], DType::U32, "eg2 scatter dst_rows")?;
    check_bf16(&[x_bf16], "eg2 scatter bf16")?;
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(src_soft_f32.numel() >= n_soft * h && dst_rows.numel() >= n_soft);
    check_disjoint_ro(&[src_soft_f32, dst_rows], &[x_f32, x_bf16], "eg2 scatter")?;
    let p = ctx.pipeline("eg2_scatter_soft_tokens", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            src_soft_f32.binding(),
            dst_rows.binding(),
            x_f32.binding(),
            x_bf16.binding(),
        ],
        &[&u32_bytes(h), &u32_bytes(n_soft)],
        Grid::Threadgroups { groups: (n_soft, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Vision (`gemma4v`): adds 2D factorized position embeddings to `x [m, h]` in-place,
/// then applies RMSNorm(`ln1_w`, `eps`) writing `out_bf16` and optionally `out_f32`.
#[allow(clippy::too_many_arguments)]
pub fn vision_add_pos_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    pos_tbl: &Tensor,
    pos_x: &Tensor,
    pos_y: &Tensor,
    ln1_w: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    h: usize,
    pos_size: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[x, pos_tbl, ln1_w], "eg2_v add_pos_norm f32")?;
    check_dtype(&[pos_x, pos_y], DType::U32, "eg2_v add_pos_norm pos")?;
    check_bf16(&[out_bf16], "eg2_v add_pos_norm bf16")?;
    let reads = [pos_tbl, pos_x, pos_y, ln1_w];
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_v add_pos_norm out_f32")?;
        ensure!(f.numel() >= m * h);
        check_disjoint_ro(&reads, &[x, out_bf16, f], "eg2_v add_pos_norm")?;
    } else {
        check_disjoint_ro(&reads, &[x, out_bf16], "eg2_v add_pos_norm")?;
    }
    ensure!(h.is_multiple_of(4) && h > 0 && pos_size > 0);
    ensure!(
        x.numel() >= m * h
            && pos_tbl.numel() >= 2 * pos_size * h
            && pos_x.numel() >= m
            && pos_y.numel() >= m
            && ln1_w.numel() >= h
            && out_bf16.numel() >= m * h
    );
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(x);
    let p = ctx.pipeline("eg2_v_add_pos_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x.binding(),
            pos_tbl.binding(),
            pos_x.binding(),
            pos_y.binding(),
            ln1_w.binding(),
            out_bf16.binding(),
            f32_ref.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(pos_size),
            &f32_bytes(eps),
            &want_f32.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Vision (`gemma4v`): per-head Q/K/V RMSNorm (`q_norm`, `k_norm`, unweighted for V) +
/// 2D axial NeoX RoPE (`head_dim = 64` or `72`) -> F16 `[m, n_head, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn vision_qkv_rope2d(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f32: &Tensor,
    k_f32: &Tensor,
    v_f32: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    inv_freq: &Tensor,
    pos_x: &Tensor,
    pos_y: &Tensor,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    n_head: usize,
    head_dim: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[q_f32, k_f32, v_f32, q_norm, k_norm, inv_freq], "eg2_v rope2d f32")?;
    check_dtype(&[pos_x, pos_y], DType::U32, "eg2_v rope2d pos")?;
    check_dtype(&[q_f16, k_f16, v_f16], DType::F16, "eg2_v rope2d f16")?;
    let (name, groups_x) = match head_dim {
        64 => ("eg2_v_qkv_rope2d_64", (3 * n_head).div_ceil(4)),
        72 => ("eg2_v_qkv_rope2d_72", 3 * n_head),
        other => anyhow::bail!("eg2_v rope2d unsupported head_dim {other}"),
    };
    let need = m * n_head * head_dim;
    ensure!(
        q_f32.numel() >= need
            && k_f32.numel() >= need
            && v_f32.numel() >= need
            && q_f16.numel() >= need
            && k_f16.numel() >= need
            && v_f16.numel() >= need
            && q_norm.numel() >= head_dim
            && k_norm.numel() >= head_dim
            && inv_freq.numel() >= head_dim / 4
            && pos_x.numel() >= m
            && pos_y.numel() >= m
    );
    check_disjoint_ro(
        &[q_f32, k_f32, v_f32, q_norm, k_norm, inv_freq, pos_x, pos_y],
        &[q_f16, k_f16, v_f16],
        "eg2_v rope2d",
    )?;
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            q_f32.binding(),
            k_f32.binding(),
            v_f32.binding(),
            q_norm.binding(),
            k_norm.binding(),
            inv_freq.binding(),
            pos_x.binding(),
            pos_y.binding(),
            q_f16.binding(),
            k_f16.binding(),
            v_f16.binding(),
        ],
        &[&u32_bytes(n_head), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (groups_x, m, 1), threadgroup: (32, 1, 1) },
    )
}

/// Vision (`gemma4v`): per-head Q/K/V RMSNorm + 2D axial NeoX RoPE (`head_dim = 64`).
#[allow(clippy::too_many_arguments)]
pub fn vision_qkv_rope2d_64(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f32: &Tensor,
    k_f32: &Tensor,
    v_f32: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    inv_freq: &Tensor,
    pos_x: &Tensor,
    pos_y: &Tensor,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    n_head: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    vision_qkv_rope2d(
        ctx, pass, q_f32, k_f32, v_f32, q_norm, k_norm, inv_freq, pos_x, pos_y, q_f16,
        k_f16, v_f16, n_head, 64, m, eps,
    )
}

/// Vision (`gemma4v`, `head_dim = 64`): fused BF16 cooperative-matrix Q/K/V projection +
/// per-head RMSNorm (Q/K weighted, V unweighted) + 2D axial NeoX RoPE -> F16 `[m, n_head * 64]`.
/// Eliminates all intermediate F32 Q/K/V DRAM round-trips and the separate RoPE dispatch.
#[allow(clippy::too_many_arguments)]
pub fn vision_qkv_rope2d_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_bf16: &Tensor,
    w_q: &glm53::QWeight,
    w_k: &glm53::QWeight,
    w_v: &glm53::QWeight,
    q_norm: &Tensor,
    k_norm: &Tensor,
    inv_freq: &Tensor,
    pos_x: &Tensor,
    pos_y: &Tensor,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    n_head: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    ensure!(ctx.matrix_units(), "eg2_v fused qkv_rope2d_bf16 requires matrix units");
    check_bf16(&[x_bf16], "eg2_v fused qkv x_bf16")?;
    check_f32(&[q_norm, k_norm, inv_freq], "eg2_v fused qkv f32")?;
    check_dtype(&[pos_x, pos_y], DType::U32, "eg2_v fused qkv pos")?;
    check_dtype(&[q_f16, k_f16, v_f16], DType::F16, "eg2_v fused qkv f16")?;
    let k = w_q.cols;
    let n = n_head * 64;
    ensure!(n_head > 0 && k > 0 && k.is_multiple_of(64), "eg2_v fused qkv shape");
    for w in [w_q, w_k, w_v] {
        ensure!(
            w.ty == GgmlType::Bf16 && w.cols == k && w.rows == n,
            "eg2_v fused qkv expects BF16 [{n}, {k}], got {:?} [{}, {}]",
            w.ty,
            w.rows,
            w.cols
        );
    }
    ensure!(
        x_bf16.numel() >= m * k
            && q_norm.numel() >= 64
            && k_norm.numel() >= 64
            && inv_freq.numel() >= 16
            && pos_x.numel() >= m
            && pos_y.numel() >= m
            && q_f16.numel() >= m * n
            && k_f16.numel() >= m * n
            && v_f16.numel() >= m * n
    );
    check_disjoint_ro(
        &[x_bf16, &w_q.t, &w_k.t, &w_v.t, q_norm, k_norm, inv_freq, pos_x, pos_y],
        &[q_f16, k_f16, v_f16],
        "eg2_v fused qkv",
    )?;
    let p = ctx.pipeline("eg2_v_qkv_rope2d_bf16_m64", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x_bf16.binding(),
            w_q.t.binding(),
            w_k.t.binding(),
            w_v.t.binding(),
            q_norm.binding(),
            k_norm.binding(),
            inv_freq.binding(),
            pos_x.binding(),
            pos_y.binding(),
            q_f16.binding(),
            k_f16.binding(),
            v_f16.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n_head), &u32_bytes(m), &f32_bytes(eps)],
        Grid::Threadgroups {
            groups: (3 * n_head, m.div_ceil(64), 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Vision (`gemma4v`, `head_dim = 64`): fused matrix-unit Q8_0 Q/K/V projection
/// (BF16 activations x dequantized Q8_0 weights) + per-head RMSNorm (Q/K
/// weighted, V unweighted) + 2D axial NeoX RoPE -> F16 `[m, n_head * 64]`.
/// Eliminates all intermediate F32 Q/K/V DRAM round-trips and the separate RoPE
/// dispatch without quantizing Q/K activations to INT8 before unscaled vision
/// attention.
#[allow(clippy::too_many_arguments)]
pub fn vision_qkv_rope2d_q8_0(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_bf16: &Tensor,
    w_q: &glm53::QWeight,
    w_k: &glm53::QWeight,
    w_v: &glm53::QWeight,
    q_norm: &Tensor,
    k_norm: &Tensor,
    inv_freq: &Tensor,
    pos_x: &Tensor,
    pos_y: &Tensor,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    n_head: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    ensure!(ctx.matrix_units(), "eg2_v fused qkv_rope2d_q8_0 requires matrix units");
    check_bf16(&[x_bf16], "eg2_v fused q8 qkv x_bf16")?;
    check_f32(&[q_norm, k_norm, inv_freq], "eg2_v fused q8 qkv f32")?;
    check_dtype(&[pos_x, pos_y], DType::U32, "eg2_v fused q8 qkv pos")?;
    check_dtype(&[q_f16, k_f16, v_f16], DType::F16, "eg2_v fused q8 qkv f16")?;
    let k = w_q.cols;
    let n = n_head * 64;
    ensure!(n_head > 0 && k > 0 && k.is_multiple_of(64), "eg2_v fused q8 qkv shape");
    for w in [w_q, w_k, w_v] {
        ensure!(
            w.ty == GgmlType::Q8_0
                && w.cols == k
                && w.rows == n
                && w.row_bytes == w_q.row_bytes,
            "eg2_v fused q8 qkv expects Q8_0 [{n}, {k}], got {:?} [{}, {}]",
            w.ty,
            w.rows,
            w.cols
        );
    }
    ensure!(
        x_bf16.numel() >= m * k
            && q_norm.numel() >= 64
            && k_norm.numel() >= 64
            && inv_freq.numel() >= 16
            && pos_x.numel() >= m
            && pos_y.numel() >= m
            && q_f16.numel() >= m * n
            && k_f16.numel() >= m * n
            && v_f16.numel() >= m * n
    );
    check_disjoint_ro(
        &[x_bf16, &w_q.t, &w_k.t, &w_v.t, q_norm, k_norm, inv_freq, pos_x, pos_y],
        &[q_f16, k_f16, v_f16],
        "eg2_v fused q8 qkv",
    )?;
    let p = ctx.pipeline("eg2_v_qkv_rope2d_q8_0_m128", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x_bf16.binding(),
            w_q.t.binding(),
            w_k.t.binding(),
            w_v.t.binding(),
            q_norm.binding(),
            k_norm.binding(),
            inv_freq.binding(),
            pos_x.binding(),
            pos_y.binding(),
            q_f16.binding(),
            k_f16.binding(),
            v_f16.binding(),
        ],
        &[
            &u32_bytes(k),
            &u32_bytes(n_head),
            &u32_bytes(m),
            &u32_bytes(w_q.row_bytes),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups {
            groups: (3 * n_head, m.div_ceil(128), 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Elementwise F32 clamp to `[cmin, cmax]`, writing F32 and/or BF16 outputs
/// (`Gemma4ClippableLinear`). `dst_f32` may alias `src_f32`.
#[allow(clippy::too_many_arguments)]
pub fn clamp_f32_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src_f32: &Tensor,
    dst_f32: Option<&Tensor>,
    dst_bf16: Option<&Tensor>,
    n: usize,
    cmin: f32,
    cmax: f32,
) -> Result<()> {
    if n == 0 || (dst_f32.is_none() && dst_bf16.is_none()) {
        return Ok(());
    }
    check_f32(&[src_f32], "eg2 clamp src")?;
    ensure!(src_f32.numel() >= n);
    if let Some(f) = dst_f32 {
        check_f32(&[f], "eg2 clamp dst_f32")?;
        ensure!(f.numel() >= n);
    }
    if let Some(b) = dst_bf16 {
        check_bf16(&[b], "eg2 clamp dst_bf16")?;
        ensure!(b.numel() >= n);
    }
    let write_f32 = u32::from(dst_f32.is_some());
    let write_bf16 = u32::from(dst_bf16.is_some());
    let f32_ref = dst_f32.unwrap_or(src_f32);
    let bf16_ref = dst_bf16.unwrap_or(src_f32);
    let vec4_mode = u32::from(n.is_multiple_of(4));
    let gx = if vec4_mode != 0 { n / 4 } else { n };
    let p = ctx.pipeline("eg2_clamp_f32_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[src_f32.binding(), f32_ref.binding(), bf16_ref.binding()],
        &[
            &f32_bytes(cmin),
            &f32_bytes(cmax),
            &write_f32.to_le_bytes(),
            &write_bf16.to_le_bytes(),
            &vec4_mode.to_le_bytes(),
        ],
        Grid::Threads { grid: (gx, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Vision (`gemma4v`): packed multi-image `merge x merge` spatial avg pool,
/// scale by `sqrt(H)`, optional `(pooled - std_bias) * std_scale`, and unweighted
/// RMSNorm -> `out_bf16` (and optionally `out_f32`).
#[allow(clippy::too_many_arguments)]
pub fn vision_pool_norm_std(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    pool_meta: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    std_bias_scale: Option<(&Tensor, &Tensor)>,
    h: usize,
    merge: usize,
    total_soft: usize,
    eps: f32,
) -> Result<()> {
    if total_soft == 0 {
        return Ok(());
    }
    check_f32(&[x_f32], "eg2_v pool f32")?;
    check_dtype(&[pool_meta], DType::U32, "eg2_v pool meta")?;
    check_bf16(&[out_bf16], "eg2_v pool bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_v pool out_f32")?;
        ensure!(f.numel() >= total_soft * h);
    }
    if let Some((sb, ss)) = std_bias_scale {
        check_f32(&[sb, ss], "eg2_v pool std")?;
        ensure!(sb.numel() >= h && ss.numel() >= h);
    }
    ensure!(h.is_multiple_of(4) && h > 0 && merge > 0);
    ensure!(pool_meta.numel() >= 4 * total_soft && out_bf16.numel() >= total_soft * h);
    let want_f32 = u32::from(out_f32.is_some());
    let use_std = u32::from(std_bias_scale.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let (sb_ref, ss_ref) = std_bias_scale.unwrap_or((x_f32, x_f32));
    let reads: [&Tensor; 4] = [x_f32, pool_meta, sb_ref, ss_ref];
    if let Some(f) = out_f32 {
        check_disjoint_ro(&reads, &[out_bf16, f], "eg2_v pool")?;
    } else {
        check_disjoint_ro(&reads, &[out_bf16], "eg2_v pool")?;
    }
    let p = ctx.pipeline("eg2_v_pool_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x_f32.binding(),
            pool_meta.binding(),
            out_bf16.binding(),
            f32_ref.binding(),
            sb_ref.binding(),
            ss_ref.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(merge),
            &f32_bytes(eps),
            &want_f32.to_le_bytes(),
            &use_std.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (total_soft, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Vision (`gemma4v`): packed multi-image `merge x merge` spatial avg pool,
/// scale by `sqrt(H)`, and unweighted RMSNorm -> `out_bf16` (and optionally `out_f32`).
#[allow(clippy::too_many_arguments)]
pub fn vision_pool_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    pool_meta: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    h: usize,
    merge: usize,
    total_soft: usize,
    eps: f32,
) -> Result<()> {
    vision_pool_norm_std(
        ctx, pass, x_f32, pool_meta, out_bf16, out_f32, None, h, merge, total_soft, eps,
    )
}

/// Audio (`gemma4a`): SSCP 3x3 stride-2 pad-1 Conv2D + per-channel mean-subtracted
/// LayerNorm (`norm_w`, no bias) + ReLU -> `out_f32` (and optionally `out_bf16`).
/// Uses raw GGUF weight layout `[C_out, C_in, 3, 3]`.
#[allow(clippy::too_many_arguments)]
pub fn audio_sscp_conv2d(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    conv_w: &Tensor,
    norm_w: &Tensor,
    out_f32: &Tensor,
    out_bf16: Option<&Tensor>,
    t_in: usize,
    f_in: usize,
    c_in: usize,
    c_out: usize,
    eps: f32,
) -> Result<()> {
    if t_in == 0 || f_in == 0 {
        return Ok(());
    }
    check_f32(&[x_f32, conv_w, norm_w, out_f32], "eg2_a sscp_conv2d f32")?;
    if let Some(b) = out_bf16 {
        check_bf16(&[b], "eg2_a sscp_conv2d bf16")?;
    }
    ensure!(c_out > 0 && c_out <= 128 && c_in > 0);
    let t_out = (t_in - 1) / 2 + 1;
    let f_out = (f_in - 1) / 2 + 1;
    ensure!(
        x_f32.numel() >= t_in * f_in * c_in
            && conv_w.numel() >= 9 * c_in * c_out
            && norm_w.numel() >= c_out
            && out_f32.numel() >= t_out * f_out * c_out
    );
    if let Some(b) = out_bf16 {
        ensure!(b.numel() >= t_out * f_out * c_out);
        check_disjoint_ro(
            &[x_f32, conv_w, norm_w],
            &[out_f32, b],
            "eg2_a sscp_conv2d",
        )?;
    } else {
        check_disjoint_ro(&[x_f32, conv_w, norm_w], &[out_f32], "eg2_a sscp_conv2d")?;
    }
    let want_bf16 = u32::from(out_bf16.is_some());
    let bf16_ref = out_bf16.unwrap_or(out_f32);
    let (name, groups) = if c_out == 32 && c_in <= 128 && c_in.is_multiple_of(4) {
        ("eg2_a_sscp_conv2d_g32", (f_out.div_ceil(4), t_out, 1))
    } else {
        ("eg2_a_sscp_conv2d", (f_out, t_out, 1))
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x_f32.binding(),
            conv_w.binding(),
            norm_w.binding(),
            out_f32.binding(),
            bf16_ref.binding(),
        ],
        &[
            &u32_bytes(t_in),
            &u32_bytes(f_in),
            &u32_bytes(c_in),
            &u32_bytes(c_out),
            &f32_bytes(eps),
            &want_bf16.to_le_bytes(),
        ],
        Grid::Threadgroups { groups, threadgroup: (128, 1, 1) },
    )
}

/// Audio (`gemma4a`): coalesced SSCP Conv0 (`C_in == 1`, `C_out <= 128`) reading
/// repacked weights `[9, C_out]`.
#[allow(clippy::too_many_arguments)]
pub fn audio_sscp_conv2d_packed_c1(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    conv_w_packed: &Tensor,
    norm_w: &Tensor,
    out_f32: &Tensor,
    out_bf16: Option<&Tensor>,
    t_in: usize,
    f_in: usize,
    c_out: usize,
    eps: f32,
) -> Result<()> {
    if t_in == 0 || f_in == 0 {
        return Ok(());
    }
    check_f32(&[x_f32, conv_w_packed, norm_w, out_f32], "eg2_a sscp_c1 f32")?;
    if let Some(b) = out_bf16 {
        check_bf16(&[b], "eg2_a sscp_c1 bf16")?;
    }
    ensure!(c_out > 0 && c_out <= 128);
    let t_out = (t_in - 1) / 2 + 1;
    let f_out = (f_in - 1) / 2 + 1;
    ensure!(
        x_f32.numel() >= t_in * f_in
            && conv_w_packed.numel() >= 9 * c_out
            && norm_w.numel() >= c_out
            && out_f32.numel() >= t_out * f_out * c_out
    );
    if let Some(b) = out_bf16 {
        ensure!(b.numel() >= t_out * f_out * c_out);
        check_disjoint_ro(
            &[x_f32, conv_w_packed, norm_w],
            &[out_f32, b],
            "eg2_a sscp_c1",
        )?;
    } else {
        check_disjoint_ro(
            &[x_f32, conv_w_packed, norm_w],
            &[out_f32],
            "eg2_a sscp_c1",
        )?;
    }
    let want_bf16 = u32::from(out_bf16.is_some());
    let bf16_ref = out_bf16.unwrap_or(out_f32);
    let p = ctx.pipeline("eg2_a_sscp_conv2d_packed_c1", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x_f32.binding(),
            conv_w_packed.binding(),
            norm_w.binding(),
            out_f32.binding(),
            bf16_ref.binding(),
        ],
        &[
            &u32_bytes(t_in),
            &u32_bytes(f_in),
            &u32_bytes(c_out),
            &f32_bytes(eps),
            &want_bf16.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (f_out, t_out, 1), threadgroup: (128, 1, 1) },
    )
}

/// Audio (`gemma4a`): coalesced barrier-free SSCP Conv1 (`C_out == 32`,
/// `C_in <= 128`, `C_in % 4 == 0`) reading repacked weights `[9, C_in, 32]`.
#[allow(clippy::too_many_arguments)]
pub fn audio_sscp_conv2d_packed_g32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    conv_w_packed: &Tensor,
    norm_w: &Tensor,
    out_f32: Option<&Tensor>,
    out_bf16: Option<&Tensor>,
    t_in: usize,
    f_in: usize,
    c_in: usize,
    eps: f32,
) -> Result<()> {
    if t_in == 0 || f_in == 0 || (out_f32.is_none() && out_bf16.is_none()) {
        return Ok(());
    }
    check_f32(&[x_f32, conv_w_packed, norm_w], "eg2_a sscp_g32 f32")?;
    ensure!(c_in > 0 && c_in <= 128 && c_in.is_multiple_of(4));
    let t_out = (t_in - 1) / 2 + 1;
    let f_out = (f_in - 1) / 2 + 1;
    let out_elems = t_out * f_out * 32;
    ensure!(
        x_f32.numel() >= t_in * f_in * c_in
            && conv_w_packed.numel() >= 9 * c_in * 32
            && norm_w.numel() >= 32
    );
    let reads = [x_f32, conv_w_packed, norm_w];
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_a sscp_g32 out_f32")?;
        ensure!(f.numel() >= out_elems);
        check_disjoint_ro(&reads, &[f], "eg2_a sscp_g32")?;
    }
    if let Some(b) = out_bf16 {
        check_bf16(&[b], "eg2_a sscp_g32 out_bf16")?;
        ensure!(b.numel() >= out_elems);
        check_disjoint_ro(&reads, &[b], "eg2_a sscp_g32")?;
    }
    let want_f32 = u32::from(out_f32.is_some());
    let want_bf16 = u32::from(out_bf16.is_some());
    let (f32_ref, bf16_ref) = match (out_f32, out_bf16) {
        (Some(f), Some(b)) => (f, b),
        (Some(f), None) => (f, f),
        (None, Some(b)) => (b, b),
        (None, None) => return Ok(()),
    };
    let p = ctx.pipeline("eg2_a_sscp_conv2d_packed_g32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x_f32.binding(),
            conv_w_packed.binding(),
            norm_w.binding(),
            f32_ref.binding(),
            bf16_ref.binding(),
        ],
        &[
            &u32_bytes(t_in),
            &u32_bytes(f_in),
            &u32_bytes(c_in),
            &f32_bytes(eps),
            &want_f32.to_le_bytes(),
            &want_bf16.to_le_bytes(),
        ],
        Grid::Threadgroups {
            groups: (f_out.div_ceil(4), t_out, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Audio (`gemma4a`): optional weighted RMSNorm followed by `[cmin, cmax]` clamp ->
/// `out_bf16` (and optionally `out_f32`).
#[allow(clippy::too_many_arguments)]
pub fn audio_rmsnorm_clamp(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    w_f32: Option<&Tensor>,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    h: usize,
    m: usize,
    eps: f32,
    cmin: f32,
    cmax: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[x_f32], "eg2_a rmsnorm_clamp x")?;
    if let Some(w) = w_f32 {
        check_f32(&[w], "eg2_a rmsnorm_clamp w")?;
        ensure!(w.numel() >= h);
    }
    check_bf16(&[out_bf16], "eg2_a rmsnorm_clamp bf16")?;
    let w_ref = w_f32.unwrap_or(x_f32);
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_a rmsnorm_clamp out_f32")?;
        ensure!(f.numel() >= m * h);
        check_disjoint_ro(&[x_f32, w_ref], &[out_bf16, f], "eg2_a rmsnorm_clamp")?;
    } else {
        check_disjoint_ro(&[x_f32, w_ref], &[out_bf16], "eg2_a rmsnorm_clamp")?;
    }
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(x_f32.numel() >= m * h && out_bf16.numel() >= m * h);
    let use_w = u32::from(w_f32.is_some());
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let p = ctx.pipeline("eg2_a_rmsnorm_clamp", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x_f32.binding(), w_ref.binding(), out_bf16.binding(), f32_ref.binding()],
        &[
            &u32_bytes(h),
            &f32_bytes(eps),
            &f32_bytes(cmin),
            &f32_bytes(cmax),
            &use_w.to_le_bytes(),
            &want_f32.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Audio (`gemma4a`): `clamp(silu(clamp(x, out_min, out_max)), inp_min, inp_max)`.
#[allow(clippy::too_many_arguments)]
pub fn audio_clamp_silu_clamp(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    d: usize,
    m: usize,
    out_min: f32,
    out_max: f32,
    inp_min: f32,
    inp_max: f32,
) -> Result<()> {
    if m == 0 || d == 0 {
        return Ok(());
    }
    check_f32(&[x_f32], "eg2_a clamp_silu_clamp x")?;
    check_bf16(&[out_bf16], "eg2_a clamp_silu_clamp bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_a clamp_silu_clamp f32")?;
        ensure!(f.numel() >= m * d);
        check_disjoint_ro(&[x_f32], &[out_bf16, f], "eg2_a clamp_silu_clamp")?;
    } else {
        check_disjoint_ro(&[x_f32], &[out_bf16], "eg2_a clamp_silu_clamp")?;
    }
    ensure!(x_f32.numel() >= m * d && out_bf16.numel() >= m * d);
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let gx = if d.is_multiple_of(4) { d / 4 } else { d };
    let p = ctx.pipeline("eg2_a_clamp_silu_clamp", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x_f32.binding(), out_bf16.binding(), f32_ref.binding()],
        &[
            &u32_bytes(d),
            &u32_bytes(m),
            &f32_bytes(out_min),
            &f32_bytes(out_max),
            &f32_bytes(inp_min),
            &f32_bytes(inp_max),
            &want_f32.to_le_bytes(),
        ],
        Grid::Threads { grid: (gx, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Audio (`gemma4a`): `sub` clamp + optional `post_w` RMSNorm + `res_scale` residual add
/// + optional `out_w` RMSNorm -> updates `x_f32` in-place and optionally writes `out_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn audio_post_res(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sub_f32: &Tensor,
    post_w: Option<&Tensor>,
    out_w: Option<&Tensor>,
    x_f32: &Tensor,
    out_bf16: Option<&Tensor>,
    h: usize,
    m: usize,
    eps: f32,
    sub_min: f32,
    sub_max: f32,
    res_scale: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[sub_f32, x_f32], "eg2_a post_res f32")?;
    if let Some(w) = post_w {
        check_f32(&[w], "eg2_a post_res post_w")?;
        ensure!(w.numel() >= h);
    }
    if let Some(w) = out_w {
        check_f32(&[w], "eg2_a post_res out_w")?;
        ensure!(w.numel() >= h);
    }
    if let Some(b) = out_bf16 {
        check_bf16(&[b], "eg2_a post_res out_bf16")?;
        ensure!(b.numel() >= m * h);
    }
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(sub_f32.numel() >= m * h && x_f32.numel() >= m * h);
    let post_ref = post_w.unwrap_or(sub_f32);
    let out_ref = out_w.unwrap_or(sub_f32);
    let bf16_ref = out_bf16.unwrap_or(x_f32);
    let reads = [sub_f32, post_ref, out_ref];
    if let Some(b) = out_bf16 {
        check_disjoint_ro(&reads, &[x_f32, b], "eg2_a post_res")?;
    } else {
        check_disjoint_ro(&reads, &[x_f32], "eg2_a post_res")?;
    }
    let use_post = u32::from(post_w.is_some());
    let use_out = u32::from(out_w.is_some());
    let want_bf16 = u32::from(out_bf16.is_some());
    let p = ctx.pipeline("eg2_a_post_res", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            sub_f32.binding(),
            post_ref.binding(),
            out_ref.binding(),
            x_f32.binding(),
            bf16_ref.binding(),
        ],
        &[
            &u32_bytes(h),
            &f32_bytes(eps),
            &f32_bytes(sub_min),
            &f32_bytes(sub_max),
            &f32_bytes(res_scale),
            &use_post.to_le_bytes(),
            &use_out.to_le_bytes(),
            &want_bf16.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Audio (`gemma4a`): fused `audio_post_res` + next sublayer `audio_rmsnorm_clamp`
/// in a single dispatch. Updates `x_f32` in-place and writes `out_bf16` (+ optional `out_f32`).
#[allow(clippy::too_many_arguments)]
pub fn audio_post_res_norm_clamp(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sub_f32: &Tensor,
    post_w: Option<&Tensor>,
    out_w: Option<&Tensor>,
    x_f32: &Tensor,
    next_w: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    h: usize,
    m: usize,
    eps: f32,
    sub_min: f32,
    sub_max: f32,
    res_scale: f32,
    next_min: f32,
    next_max: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[sub_f32, x_f32, next_w], "eg2_a post_res_norm_clamp f32")?;
    check_bf16(&[out_bf16], "eg2_a post_res_norm_clamp bf16")?;
    if let Some(w) = post_w {
        check_f32(&[w], "eg2_a post_res_norm_clamp post_w")?;
        ensure!(w.numel() >= h);
    }
    if let Some(w) = out_w {
        check_f32(&[w], "eg2_a post_res_norm_clamp out_w")?;
        ensure!(w.numel() >= h);
    }
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_a post_res_norm_clamp out_f32")?;
        ensure!(f.numel() >= m * h);
    }
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(
        sub_f32.numel() >= m * h
            && x_f32.numel() >= m * h
            && next_w.numel() >= h
            && out_bf16.numel() >= m * h
    );
    let post_ref = post_w.unwrap_or(sub_f32);
    let out_ref = out_w.unwrap_or(sub_f32);
    let reads = [sub_f32, post_ref, out_ref, next_w];
    if let Some(f) = out_f32 {
        check_disjoint_ro(&reads, &[x_f32, out_bf16, f], "eg2_a post_res_norm_clamp")?;
    } else {
        check_disjoint_ro(&reads, &[x_f32, out_bf16], "eg2_a post_res_norm_clamp")?;
    }
    let use_post = u32::from(post_w.is_some());
    let use_out = u32::from(out_w.is_some());
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(x_f32);
    let p = ctx.pipeline("eg2_a_post_res_norm_clamp", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            sub_f32.binding(),
            post_ref.binding(),
            out_ref.binding(),
            x_f32.binding(),
            next_w.binding(),
            out_bf16.binding(),
            f32_ref.binding(),
        ],
        &[
            &u32_bytes(h),
            &f32_bytes(eps),
            &f32_bytes(sub_min),
            &f32_bytes(sub_max),
            &f32_bytes(res_scale),
            &use_post.to_le_bytes(),
            &use_out.to_le_bytes(),
            &f32_bytes(next_min),
            &f32_bytes(next_max),
            &want_f32.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Audio (`gemma4a`): clamped GLU on `[M, 2 * H]` -> `[M, H]` F32.
#[allow(clippy::too_many_arguments)]
pub fn audio_clamp_glu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    out_f32: &Tensor,
    h: usize,
    m: usize,
    cmin: f32,
    cmax: f32,
) -> Result<()> {
    if m == 0 || h == 0 {
        return Ok(());
    }
    check_f32(&[x_f32, out_f32], "eg2_a clamp_glu f32")?;
    ensure!(x_f32.numel() >= m * 2 * h && out_f32.numel() >= m * h);
    check_disjoint_ro(&[x_f32], &[out_f32], "eg2_a clamp_glu")?;
    let gx = if h.is_multiple_of(4) { h / 4 } else { h };
    let p = ctx.pipeline("eg2_a_clamp_glu", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x_f32.binding(), out_f32.binding()],
        &[&u32_bytes(h), &u32_bytes(m), &f32_bytes(cmin), &f32_bytes(cmax)],
        Grid::Threads { grid: (gx, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Audio (`gemma4a`): causal depthwise Conv1D (`k = 5`, left-pad 4 zeros) + RMSNorm +
/// SiLU + clamp -> `out_bf16` (and optionally `out_f32`). Raw weight layout `[H, 5]`.
#[allow(clippy::too_many_arguments)]
pub fn audio_conv_dw5_norm_silu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    conv_w: &Tensor,
    norm_w: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    h: usize,
    m: usize,
    eps: f32,
    inp_min: f32,
    inp_max: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[x_f32, conv_w, norm_w], "eg2_a conv_dw5 f32")?;
    check_bf16(&[out_bf16], "eg2_a conv_dw5 bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_a conv_dw5 out_f32")?;
        ensure!(f.numel() >= m * h);
        check_disjoint_ro(&[x_f32, conv_w, norm_w], &[out_bf16, f], "eg2_a conv_dw5")?;
    } else {
        check_disjoint_ro(&[x_f32, conv_w, norm_w], &[out_bf16], "eg2_a conv_dw5")?;
    }
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(
        x_f32.numel() >= m * h
            && conv_w.numel() >= 5 * h
            && norm_w.numel() >= h
            && out_bf16.numel() >= m * h
    );
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let p = ctx.pipeline("eg2_a_conv_dw5_norm_silu", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x_f32.binding(),
            conv_w.binding(),
            norm_w.binding(),
            out_bf16.binding(),
            f32_ref.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(m),
            &f32_bytes(eps),
            &f32_bytes(inp_min),
            &f32_bytes(inp_max),
            &want_f32.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Audio (`gemma4a`): coalesced causal depthwise Conv1D (`k = 5`) reading transposed
/// weights `conv_dw_t [5, H]`, with optional per-frame `chunk_starts [M]` for batched chunks.
#[allow(clippy::too_many_arguments)]
pub fn audio_conv_dw5_t_norm_silu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    conv_w_t: &Tensor,
    norm_w: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    chunk_starts: Option<&Tensor>,
    h: usize,
    m: usize,
    eps: f32,
    inp_min: f32,
    inp_max: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[x_f32, conv_w_t, norm_w], "eg2_a conv_dw5_t f32")?;
    check_bf16(&[out_bf16], "eg2_a conv_dw5_t bf16")?;
    if let Some(cs) = chunk_starts {
        check_dtype(&[cs], DType::U32, "eg2_a conv_dw5_t chunk_starts")?;
        ensure!(cs.numel() >= m);
    }
    let cs_ref = chunk_starts.unwrap_or(x_f32);
    let reads = [x_f32, conv_w_t, norm_w, cs_ref];
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_a conv_dw5_t out_f32")?;
        ensure!(f.numel() >= m * h);
        check_disjoint_ro(&reads, &[out_bf16, f], "eg2_a conv_dw5_t")?;
    } else {
        check_disjoint_ro(&reads, &[out_bf16], "eg2_a conv_dw5_t")?;
    }
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(
        x_f32.numel() >= m * h
            && conv_w_t.numel() >= 5 * h
            && norm_w.numel() >= h
            && out_bf16.numel() >= m * h
    );
    let want_f32 = u32::from(out_f32.is_some());
    let use_bounds = u32::from(chunk_starts.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let p = ctx.pipeline("eg2_a_conv_dw5_t_norm_silu", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            x_f32.binding(),
            conv_w_t.binding(),
            norm_w.binding(),
            out_bf16.binding(),
            f32_ref.binding(),
            cs_ref.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(m),
            &f32_bytes(eps),
            &f32_bytes(inp_min),
            &f32_bytes(inp_max),
            &want_f32.to_le_bytes(),
            &use_bounds.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Audio (`gemma4a`): fused local causal RPE self-attention (`head_dim = 128`,
/// `0 <= t - k < max_past`, `softcap`, per-dim Q scale, K scale, Q/K/V/out clamps),
/// with optional per-frame `chunk_starts [M]` for packed multi-chunk batching.
#[allow(clippy::too_many_arguments)]
pub fn audio_attn_rpe_128_batched(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f32: &Tensor,
    k_f32: &Tensor,
    v_f32: &Tensor,
    rpe_k_f32: &Tensor,
    per_dim_scale: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    chunk_starts: Option<&Tensor>,
    n_head: usize,
    m: usize,
    max_past: usize,
    q_scale: f32,
    k_scale: f32,
    softcap: f32,
    q_clamp: (f32, f32),
    k_clamp: (f32, f32),
    v_clamp: (f32, f32),
    o_clamp: (f32, f32),
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(
        &[q_f32, k_f32, v_f32, rpe_k_f32, per_dim_scale],
        "eg2_a attn_rpe_128 f32",
    )?;
    check_bf16(&[out_bf16], "eg2_a attn_rpe_128 bf16")?;
    if let Some(cs) = chunk_starts {
        check_dtype(&[cs], DType::U32, "eg2_a attn_rpe_128 chunk_starts")?;
        ensure!(cs.numel() >= m);
    }
    let need = m * n_head * 128;
    ensure!(
        q_f32.numel() >= need
            && k_f32.numel() >= need
            && v_f32.numel() >= need
            && rpe_k_f32.numel() >= (max_past + 1) * n_head * 128
            && per_dim_scale.numel() >= 128
            && out_bf16.numel() >= need
    );
    let cs_ref = chunk_starts.unwrap_or(q_f32);
    let reads = [q_f32, k_f32, v_f32, rpe_k_f32, per_dim_scale, cs_ref];
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_a attn_rpe_128 out_f32")?;
        ensure!(f.numel() >= need);
        check_disjoint_ro(&reads, &[out_bf16, f], "eg2_a attn_rpe_128")?;
    } else {
        check_disjoint_ro(&reads, &[out_bf16], "eg2_a attn_rpe_128")?;
    }
    let want_f32 = u32::from(out_f32.is_some());
    let use_bounds = u32::from(chunk_starts.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let p = ctx.pipeline("eg2_a_attn_rpe_128", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            q_f32.binding(),
            k_f32.binding(),
            v_f32.binding(),
            rpe_k_f32.binding(),
            per_dim_scale.binding(),
            out_bf16.binding(),
            f32_ref.binding(),
            cs_ref.binding(),
        ],
        &[
            &u32_bytes(n_head),
            &u32_bytes(max_past),
            &f32_bytes(q_scale),
            &f32_bytes(k_scale),
            &f32_bytes(softcap),
            &f32_bytes(q_clamp.0),
            &f32_bytes(q_clamp.1),
            &f32_bytes(k_clamp.0),
            &f32_bytes(k_clamp.1),
            &f32_bytes(v_clamp.0),
            &f32_bytes(v_clamp.1),
            &f32_bytes(o_clamp.0),
            &f32_bytes(o_clamp.1),
            &want_f32.to_le_bytes(),
            &use_bounds.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (m, n_head, 1), threadgroup: (32, 1, 1) },
    )
}

/// Audio (`gemma4a`): fused local causal RPE self-attention (`head_dim = 128`,
/// `0 <= t - k < max_past`, `softcap`, per-dim Q scale, K scale, Q/K/V/out clamps).
#[allow(clippy::too_many_arguments)]
pub fn audio_attn_rpe_128(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f32: &Tensor,
    k_f32: &Tensor,
    v_f32: &Tensor,
    rpe_k_f32: &Tensor,
    per_dim_scale: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    m: usize,
    max_past: usize,
    q_scale: f32,
    k_scale: f32,
    softcap: f32,
    q_clamp: (f32, f32),
    k_clamp: (f32, f32),
    v_clamp: (f32, f32),
    o_clamp: (f32, f32),
) -> Result<()> {
    audio_attn_rpe_128_batched(
        ctx,
        pass,
        q_f32,
        k_f32,
        v_f32,
        rpe_k_f32,
        per_dim_scale,
        out_bf16,
        out_f32,
        None,
        n_head,
        m,
        max_past,
        q_scale,
        k_scale,
        softcap,
        q_clamp,
        k_clamp,
        v_clamp,
        o_clamp,
    )
}

/// Audio (`gemma4a`): add `bias_f32 [D]` to `x_f32 [M, D]`, then apply unweighted
/// RMSNorm(`eps`) -> `out_bf16` (and optionally `out_f32`).
#[allow(clippy::too_many_arguments)]
pub fn audio_bias_rmsnorm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    bias_f32: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    d: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[x_f32, bias_f32], "eg2_a bias_rmsnorm f32")?;
    check_bf16(&[out_bf16], "eg2_a bias_rmsnorm bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2_a bias_rmsnorm out_f32")?;
        ensure!(f.numel() >= m * d);
        check_disjoint_ro(&[x_f32, bias_f32], &[out_bf16, f], "eg2_a bias_rmsnorm")?;
    } else {
        check_disjoint_ro(&[x_f32, bias_f32], &[out_bf16], "eg2_a bias_rmsnorm")?;
    }
    ensure!(d.is_multiple_of(4) && d > 0);
    ensure!(
        x_f32.numel() >= m * d && bias_f32.numel() >= d && out_bf16.numel() >= m * d
    );
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let p = ctx.pipeline("eg2_a_bias_rmsnorm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x_f32.binding(), bias_f32.binding(), out_bf16.binding(), f32_ref.binding()],
        &[&u32_bytes(d), &f32_bytes(eps), &want_f32.to_le_bytes()],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Whether the fused BF16 `ffn_up + clamp_silu_clamp -> BF16` NAX kernel handles
/// this `(up, down)` pair at `m` rows (eliminates the `[m, ff]` F32 intermediate).
pub fn audio_ffn_up_silu_bf16_takes(
    ctx: &MetalContext,
    up: &crate::kernels::glm53::QWeight,
    down: &crate::kernels::glm53::QWeight,
    m: usize,
) -> bool {
    ctx.matrix_units()
        && up.ty == crate::gguf::GgmlType::Bf16
        && up.cols.is_multiple_of(64)
        && !crate::kernels::embeddinggemma2::needs_f32(down, m, true)
}

/// Audio (`gemma4a`): fused BF16 NAX `ffn_up` GEMM +
/// `clamp(silu(clamp(acc, out_min, out_max)), inp_min, inp_max)` -> `out_bf16 [m, ff]`.
#[allow(clippy::too_many_arguments)]
pub fn audio_ffn_up_silu_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_bf16: &Tensor,
    w_up: &crate::kernels::glm53::QWeight,
    out_bf16: &Tensor,
    m: usize,
    out_min: f32,
    out_max: f32,
    inp_min: f32,
    inp_max: f32,
) -> Result<()> {
    if m == 0 || w_up.rows == 0 {
        return Ok(());
    }
    ensure!(ctx.matrix_units(), "eg2_a ffn_up_silu_bf16 requires matrix units");
    ensure!(
        w_up.ty == crate::gguf::GgmlType::Bf16 && w_up.cols.is_multiple_of(64),
        "eg2_a ffn_up_silu_bf16 requires BF16 weight with K % 64 == 0"
    );
    check_bf16(&[x_bf16, out_bf16], "eg2_a ffn_up_silu_bf16")?;
    let k = w_up.cols;
    let n = w_up.rows;
    ensure!(x_bf16.numel() >= m * k && out_bf16.numel() >= m * n);
    check_disjoint_ro(&[x_bf16, &w_up.t], &[out_bf16], "eg2_a ffn_up_silu_bf16")?;
    let (name, groups, tg) = if m <= 64 {
        ("eg2_a_ffn_up_silu_bf16_m16", (n.div_ceil(32), m.div_ceil(16), 1), 32)
    } else {
        ("eg2_a_ffn_up_silu_bf16_m64", (n.div_ceil(64), m.div_ceil(64), 1), 128)
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x_bf16.binding(), w_up.t.binding(), out_bf16.binding()],
        &[
            &u32_bytes(k),
            &u32_bytes(n),
            &u32_bytes(m),
            &f32_bytes(out_min),
            &f32_bytes(out_max),
            &f32_bytes(inp_min),
            &f32_bytes(inp_max),
        ],
        Grid::Threadgroups { groups, threadgroup: (tg, 1, 1) },
    )
}

/// Whether the fused BF16 `conv_pw1 + clamp_glu -> F32` NAX kernel handles `pw1`.
pub fn audio_conv_pw1_glu_bf16_takes(
    ctx: &MetalContext,
    pw1: &crate::kernels::glm53::QWeight,
) -> bool {
    ctx.matrix_units()
        && pw1.ty == crate::gguf::GgmlType::Bf16
        && pw1.cols.is_multiple_of(64)
        && pw1.rows.is_multiple_of(2)
}

/// Audio (`gemma4a`): fused BF16 NAX split `conv_pw1` GEMM (`W [2*H, K]`) +
/// clamped GLU `clamp(a) * sigmoid(clamp(b))` -> `out_f32 [m, H]`.
#[allow(clippy::too_many_arguments)]
pub fn audio_conv_pw1_glu_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_bf16: &Tensor,
    w_pw1: &crate::kernels::glm53::QWeight,
    out_f32: &Tensor,
    m: usize,
    cmin: f32,
    cmax: f32,
) -> Result<()> {
    if m == 0 || w_pw1.rows == 0 {
        return Ok(());
    }
    ensure!(ctx.matrix_units(), "eg2_a conv_pw1_glu_bf16 requires matrix units");
    ensure!(
        w_pw1.ty == crate::gguf::GgmlType::Bf16
            && w_pw1.cols.is_multiple_of(64)
            && w_pw1.rows.is_multiple_of(2),
        "eg2_a conv_pw1_glu_bf16 requires BF16 weight with K % 64 == 0 and even rows"
    );
    check_bf16(&[x_bf16], "eg2_a conv_pw1_glu_bf16 x")?;
    check_f32(&[out_f32], "eg2_a conv_pw1_glu_bf16 out")?;
    let k = w_pw1.cols;
    let h = w_pw1.rows / 2;
    ensure!(x_bf16.numel() >= m * k && out_f32.numel() >= m * h);
    check_disjoint_ro(&[x_bf16, &w_pw1.t], &[out_f32], "eg2_a conv_pw1_glu_bf16")?;
    let (name, groups, tg) = if m <= 64 {
        ("eg2_a_conv_pw1_glu_bf16_m16", (h.div_ceil(16), m.div_ceil(32), 1), 32)
    } else {
        ("eg2_a_conv_pw1_glu_bf16_m64", (h.div_ceil(32), m.div_ceil(64), 1), 64)
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x_bf16.binding(), w_pw1.t.binding(), out_f32.binding()],
        &[
            &u32_bytes(k),
            &u32_bytes(h),
            &u32_bytes(m),
            &f32_bytes(cmin),
            &f32_bytes(cmax),
        ],
        Grid::Threadgroups { groups, threadgroup: (tg, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/embeddinggemma2_mm.rs"]
mod tests;
