//! EmbeddingGemma 2 Vulkan compute kernels (`vulkan/embeddinggemma2*.comp`) and
//! automatic BF16 / Q8_0 / quantized fallback projection routers.

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::{f32_bytes, glm53, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Empty on Metal: these kernels live in `vulkan/embeddinggemma2*.comp` and
/// are built to SPIR-V by `build.rs` on Linux.
pub const SOURCE: &str = "";
/// See [`SOURCE`].
pub const SOURCE_ATTN: &str = "";
/// See [`SOURCE`].
pub const SOURCE_GEMM: &str = "";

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

fn embed_name(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Bf16 => "eg2_embed_bf16",
        GgmlType::F16 => "eg2_embed_f16",
        GgmlType::F32 => "eg2_embed_f32",
        GgmlType::Q8_0 => "eg2_embed_q8_0",
        GgmlType::Q4_0 => "eg2_embed_q4_0",
        GgmlType::Q4K => "eg2_embed_q4_k",
        GgmlType::Q5K => "eg2_embed_q5_k",
        GgmlType::Q6K => "eg2_embed_q6_k",
        other => anyhow::bail!("no EmbeddingGemma 2 embedding kernel for {other:?}"),
    })
}

/// Token embedding lookup scaled by `scale`, writing `out_f32` (`[m, h]`) and
/// `out_bf16` (`[m, h]`).
#[allow(clippy::too_many_arguments)]
pub fn embed(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &glm53::QWeight,
    tokens: &Tensor,
    out_f32: &Tensor,
    out_bf16: &Tensor,
    m: usize,
    scale: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_dtype(&[tokens], DType::U32, "eg2 embed tokens")?;
    check_f32(&[out_f32], "eg2 embed out_f32")?;
    check_bf16(&[out_bf16], "eg2 embed out_bf16")?;
    let h = table.cols;
    ensure!(h.is_multiple_of(32), "eg2 embed width {h} not a multiple of 32");
    ensure!(
        tokens.numel() >= m && out_f32.numel() >= m * h && out_bf16.numel() >= m * h
    );
    check_disjoint_ro(&[tokens, &table.t], &[out_f32, out_bf16], "eg2 embed")?;
    let p = ctx.pipeline(embed_name(table.ty)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[tokens.binding(), table.t.binding(), out_f32.binding(), out_bf16.binding()],
        &[
            &u32_bytes(h),
            &u32_bytes(table.row_bytes),
            &u32_bytes(table.rows),
            &f32_bytes(scale),
        ],
        Grid::Threadgroups { groups: (h / 32, m, 1), threadgroup: (32, 1, 1) },
    )
}

/// RMSNorm(x, w) writing BF16 and optionally F32 (`[m, h]`). Weight `w` is unshifted.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_to_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    h: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[x, w], "eg2 rmsnorm")?;
    check_bf16(&[out_bf16], "eg2 rmsnorm out_bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2 rmsnorm out_f32")?;
        ensure!(f.numel() >= m * h);
        check_disjoint_ro(&[x, w], &[out_bf16, f], "eg2 rmsnorm")?;
    } else {
        check_disjoint_ro(&[x, w], &[out_bf16], "eg2 rmsnorm")?;
    }
    ensure!(h.is_multiple_of(4) && h > 0, "eg2 rmsnorm width {h}");
    ensure!(x.numel() >= m * h && w.numel() >= h && out_bf16.numel() >= m * h);
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let p = ctx.pipeline("eg2_rmsnorm_to_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x.binding(), w.binding(), out_bf16.binding(), f32_ref.binding()],
        &[&u32_bytes(h), &f32_bytes(eps), &want_f32.to_le_bytes()],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Scales `ple_raw` (`[m, n_layer, ple_dim]`) by `inv_sqrt_h`, applies RMSNorm with
/// `norm_w`, and transposes to `[n_layer, m, ple_dim]` F32.
#[allow(clippy::too_many_arguments)]
pub fn ple_norm_transpose(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ple_raw: &Tensor,
    norm_w: &Tensor,
    ple_out: &Tensor,
    n_layer: usize,
    ple_dim: usize,
    m: usize,
    inv_sqrt_h: f32,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[ple_raw, norm_w, ple_out], "eg2 ple_norm_transpose")?;
    ensure!(ple_dim.is_multiple_of(4) && ple_dim > 0);
    let total = m * n_layer * ple_dim;
    ensure!(
        ple_raw.numel() >= total
            && ple_out.numel() >= total
            && norm_w.numel() >= ple_dim
    );
    check_disjoint_ro(&[ple_raw, norm_w], &[ple_out], "eg2 ple_norm_transpose")?;
    let p = ctx.pipeline("eg2_ple_norm_transpose", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[ple_raw.binding(), norm_w.binding(), ple_out.binding()],
        &[
            &u32_bytes(n_layer),
            &u32_bytes(ple_dim),
            &u32_bytes(m),
            &f32_bytes(inv_sqrt_h),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups { groups: (m, n_layer, 1), threadgroup: (128, 1, 1) },
    )
}

/// Fused Q/K/V per-head RMSNorm + NeoX RoPE (Q/K; V unweighted RMSNorm only) -> F16.
#[allow(clippy::too_many_arguments)]
pub fn qkv_rope(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f32: &Tensor,
    k_f32: &Tensor,
    v_f32: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    inv_freq: &Tensor,
    positions: &Tensor,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[q_f32, k_f32, v_f32, q_norm, k_norm, inv_freq], "eg2 qkv_rope f32")?;
    check_dtype(&[positions], DType::U32, "eg2 qkv_rope positions")?;
    check_dtype(&[q_f16, k_f16, v_f16], DType::F16, "eg2 qkv_rope f16")?;
    let name = match head_dim {
        256 => "eg2_qkv_rope_256",
        512 => "eg2_qkv_rope_512",
        other => anyhow::bail!("eg2 qkv_rope unsupported head_dim {other}"),
    };
    let qn = m * n_head * head_dim;
    let kvn = m * kvh * head_dim;
    ensure!(
        q_f32.numel() >= qn
            && q_f16.numel() >= qn
            && k_f32.numel() >= kvn
            && k_f16.numel() >= kvn
            && v_f32.numel() >= kvn
            && v_f16.numel() >= kvn
            && q_norm.numel() >= head_dim
            && k_norm.numel() >= head_dim
            && inv_freq.numel() >= head_dim / 2
            && positions.numel() >= m
    );
    check_disjoint_ro(
        &[q_f32, k_f32, v_f32, q_norm, k_norm, inv_freq, positions],
        &[q_f16, k_f16, v_f16],
        "eg2 qkv_rope",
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
            positions.binding(),
            q_f16.binding(),
            k_f16.binding(),
            v_f16.binding(),
        ],
        &[&u32_bytes(n_head), &u32_bytes(kvh), &f32_bytes(eps)],
        Grid::Threadgroups {
            groups: (n_head + 2 * kvh, m, 1),
            threadgroup: (32, 1, 1),
        },
    )
}

/// Work one job of scalar attention may carry, in query rows x keys x heads x
/// `max(head_dim, 128)` (below 128 the per-key loop, not the head width,
/// sets the cost). The kernel driver gives a GPU job about 2 s, and the
/// scalar kernel's cost per row is linear in the keys it reads, so a global
/// layer or a large image is quadratic in its length. An M1 (J313, the
/// slowest GPU without matrix units) ran at most 3.4e-11 s a unit, from
/// head_dim 64 (vision, 5,040 patches: 1.32 s a dispatch) to 512 (a global
/// text layer, 2,048 tokens: 0.23 s), so this budget is about 0.25 s a job
/// there, an eighth of the driver's time (measured 2026-11-29).
pub const SCALAR_ATTN_JOB_UNITS: u64 = 7_000_000_000;

/// Query rows of scalar attention one job takes within `budget` units (see
/// [`SCALAR_ATTN_JOB_UNITS`]): a multiple of 8, the rows a workgroup covers,
/// at least 8. `keys` bounds the keys a row reads.
pub fn scalar_attention_job_rows(
    keys: usize,
    n_head: usize,
    head_dim: usize,
    budget: u64,
) -> usize {
    let per_row = (keys.max(1) as u64)
        .saturating_mul(n_head.max(1) as u64)
        .saturating_mul(head_dim.max(128) as u64);
    let rows = usize::try_from(budget / per_row).unwrap_or(usize::MAX);
    (rows / 8 * 8).max(8)
}

/// Non-NAX 8x8x8 FP16 -> FP32 cooperative-matrix attention kernel name and
/// `BQ` tile height for `head_dim` (`embed_attn_m8.comp`).
pub fn attention_m8_spec(head_dim: usize) -> Option<(&'static str, usize)> {
    match head_dim {
        64 => Some(("eg2_attn_m8_64", 32)),
        72 => Some(("eg2_attn_m8_72", 32)),
        256 => Some(("eg2_attn_m8_256", 16)),
        512 => Some(("eg2_attn_m8_512", 8)),
        _ => None,
    }
}

/// Whether the device should use the non-NAX 8x8x8 FP16 -> FP32 cooperative-matrix
/// attention path (`embed_attn_m8.comp`) for `head_dim`.
pub fn attention_m8_supported(ctx: &MetalContext, head_dim: usize) -> bool {
    !ctx.matrix_units()
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 128
        && ctx.max_workgroup_shared_memory() >= 16384
        && attention_m8_spec(head_dim).is_some()
}

/// Matrix-unit FlashAttention kernel name and `BQ` tile height for `head_dim`.
pub fn attention_mu_spec(head_dim: usize) -> Result<(&'static str, usize)> {
    match head_dim {
        64 => Ok(("eg2_attn_mu_64", 32)),
        72 => Ok(("eg2_attn_mu_72", 32)),
        256 => Ok(("eg2_attn_mu_256", 16)),
        512 => Ok(("eg2_attn_mu_512", 16)),
        other => anyhow::bail!("eg2 attention unsupported head_dim {other}"),
    }
}

/// Maximum number of query tokens per per-sequence attention tile for `(head_dim, n_head, kvh)`.
pub fn attention_tile_tokens(
    head_dim: usize,
    n_head: usize,
    kvh: usize,
) -> Result<usize> {
    ensure!(kvh > 0 && n_head.is_multiple_of(kvh));
    let g = n_head / kvh;
    let (_, bq) = attention_mu_spec(head_dim)?;
    ensure!(bq >= g, "eg2 attn BQ {bq} < G {g}");
    Ok(bq / g)
}

/// Builds per-sequence tile descriptors `[q_start, q_end, seq_start, seq_end]`
/// from packed sequence prefix offsets `seq_starts` (`len == batch_size + 1`).
/// Each tile covers at most `tile_tokens` tokens of one sequence so workgroups
/// never straddle packed sequence boundaries.
pub fn build_attention_tiles(seq_starts: &[u32], tile_tokens: usize) -> Vec<u32> {
    if seq_starts.len() < 2 || tile_tokens == 0 {
        return Vec::new();
    }
    let total_tokens = seq_starts.last().copied().unwrap_or(0) as usize;
    let mut tiles =
        Vec::with_capacity(4 * (total_tokens.div_ceil(tile_tokens) + seq_starts.len()));
    for win in seq_starts.windows(2) {
        let s_start = win[0] as usize;
        let s_end = win[1] as usize;
        let mut q = s_start;
        while q < s_end {
            let q_end = (q + tile_tokens).min(s_end);
            tiles.extend_from_slice(&[
                q as u32,
                q_end as u32,
                s_start as u32,
                s_end as u32,
            ]);
            q = q_end;
        }
    }
    tiles
}

/// [`attention`] over all `m` rows, as GPU jobs that each stay inside
/// [`SCALAR_ATTN_JOB_UNITS`] when the scalar kernel runs (no matrix units):
/// the work before it is committed and waited for, every chunk of rows goes
/// as its own job, and a new pass is returned for the work after it. With
/// matrix units, or when everything fits one job, it dispatches into `pass`
/// and returns it.
#[allow(clippy::too_many_arguments)]
pub fn attention_jobs<'c>(
    ctx: &'c MetalContext,
    pass: ComputePass<'c>,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    seq_bounds: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
    m: usize,
) -> Result<ComputePass<'c>> {
    attention_jobs_tiled(
        ctx,
        pass,
        q_f16,
        k_f16,
        v_f16,
        seq_bounds,
        None,
        out_bf16,
        out_f32,
        n_head,
        kvh,
        head_dim,
        half_window,
        m,
    )
}

/// [`attention_jobs`] with optional per-sequence tile descriptors `(tiles, num_tiles)`
/// for the matrix-unit path (falling back to `seq_bounds` on scalar / non-MU GPUs).
#[allow(clippy::too_many_arguments)]
pub fn attention_jobs_tiled<'c>(
    ctx: &'c MetalContext,
    pass: ComputePass<'c>,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    seq_bounds: &Tensor,
    tiles: Option<(&Tensor, usize)>,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
    m: usize,
) -> Result<ComputePass<'c>> {
    if ctx.matrix_units()
        && let Some((tiles_t, num_tiles)) = tiles
    {
        attention_tiled(
            ctx,
            &pass,
            q_f16,
            k_f16,
            v_f16,
            tiles_t,
            num_tiles,
            out_bf16,
            out_f32,
            n_head,
            kvh,
            head_dim,
            half_window,
            m,
        )?;
        return Ok(pass);
    }
    attention_jobs_within(
        ctx,
        pass,
        q_f16,
        k_f16,
        v_f16,
        seq_bounds,
        out_bf16,
        out_f32,
        n_head,
        kvh,
        head_dim,
        half_window,
        m,
        SCALAR_ATTN_JOB_UNITS,
        false,
    )
}

/// [`attention_jobs`] with the job budget given, and `force_scalar` to take
/// the scalar path where matrix units exist (for tests).
#[allow(clippy::too_many_arguments)]
pub fn attention_jobs_within<'c>(
    ctx: &'c MetalContext,
    pass: ComputePass<'c>,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    seq_bounds: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
    m: usize,
    budget: u64,
    force_scalar: bool,
) -> Result<ComputePass<'c>> {
    // Keys a row reads: its window, or at most the whole packed batch.
    let keys = if half_window > 0 { m.min(2 * half_window + 1) } else { m };
    let use_m8 = !force_scalar && attention_m8_supported(ctx, head_dim);
    let eff_budget = if use_m8 { budget.saturating_mul(4) } else { budget };
    let chunk = scalar_attention_job_rows(keys, n_head, head_dim, eff_budget);
    if (ctx.matrix_units() && !force_scalar) || chunk >= m {
        attention(
            ctx,
            &pass,
            q_f16,
            k_f16,
            v_f16,
            seq_bounds,
            out_bf16,
            out_f32,
            n_head,
            kvh,
            head_dim,
            half_window,
            m,
            force_scalar,
        )?;
        return Ok(pass);
    }
    pass.commit_wait()?;
    let mut row0 = 0;
    while row0 < m {
        let rows = chunk.min(m - row0);
        let job = ctx.begin_concurrent()?;
        if use_m8 {
            attention_m8_rows(
                ctx,
                &job,
                q_f16,
                k_f16,
                v_f16,
                seq_bounds,
                out_bf16,
                out_f32,
                n_head,
                kvh,
                head_dim,
                half_window,
                m,
                row0..row0 + rows,
            )?;
        } else {
            attention_rows(
                ctx,
                &job,
                q_f16,
                k_f16,
                v_f16,
                seq_bounds,
                out_bf16,
                out_f32,
                n_head,
                kvh,
                head_dim,
                half_window,
                m,
                row0..row0 + rows,
            )?;
        }
        job.commit_wait()?;
        row0 += rows;
    }
    ctx.begin_concurrent()
}

#[allow(clippy::too_many_arguments)]
fn attention_mu_dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    meta: &Tensor,
    tiles_count: Option<usize>,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
    m: usize,
    kernel_override: Option<(&'static str, usize)>,
) -> Result<()> {
    check_dtype(&[q_f16, k_f16, v_f16], DType::F16, "eg2 attn qkv")?;
    check_dtype(&[meta], DType::U32, "eg2 attn meta")?;
    check_bf16(&[out_bf16], "eg2 attn out_bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2 attn out_f32")?;
        ensure!(f.numel() >= m * n_head * head_dim);
    }
    ensure!(kvh > 0 && n_head.is_multiple_of(kvh));
    let qn = m * n_head * head_dim;
    let kvn = m * kvh * head_dim;
    ensure!(
        q_f16.numel() >= qn
            && k_f16.numel() >= kvn
            && v_f16.numel() >= kvn
            && out_bf16.numel() >= qn
    );
    // Shaders read q/k/v/meta through `readonly` (`NonWritable`) buffer references.
    crate::kernels::ensure_disjoint(q_f16, out_bf16, "eg2 attn q/out_bf16")?;
    crate::kernels::ensure_disjoint(k_f16, out_bf16, "eg2 attn k/out_bf16")?;
    crate::kernels::ensure_disjoint(v_f16, out_bf16, "eg2 attn v/out_bf16")?;
    crate::kernels::ensure_disjoint(meta, out_bf16, "eg2 attn meta/out_bf16")?;
    if let Some(f) = out_f32 {
        crate::kernels::ensure_disjoint(q_f16, f, "eg2 attn q/out_f32")?;
        crate::kernels::ensure_disjoint(k_f16, f, "eg2 attn k/out_f32")?;
        crate::kernels::ensure_disjoint(v_f16, f, "eg2 attn v/out_f32")?;
        crate::kernels::ensure_disjoint(meta, f, "eg2 attn meta/out_f32")?;
    }

    let (name, bq) = match kernel_override {
        Some(spec) => spec,
        None => attention_mu_spec(head_dim)?,
    };
    let g = n_head / kvh;
    let (use_tiles, groups_x) = match tiles_count {
        Some(num_tiles) => {
            ensure!(num_tiles > 0, "eg2 attn tiled requires num_tiles > 0");
            ensure!(meta.numel() >= 4 * num_tiles, "eg2 attn tiles buffer too small");
            ensure!(bq >= g, "eg2 attn BQ {bq} < G {g}");
            (1u32, num_tiles)
        }
        None => {
            ensure!(meta.numel() >= 2 * m, "eg2 attn seq_bounds buffer too small");
            let rows = m * g;
            (0u32, rows.div_ceil(bq))
        }
    };

    let want_f32 = u32::from(out_f32.is_some());
    // Bind out_bf16 as the unused f32 slot so it never aliases a read-only input.
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let bindings = [
        q_f16.binding(),
        k_f16.binding(),
        v_f16.binding(),
        meta.binding(),
        out_bf16.binding(),
        f32_ref.binding(),
    ];
    let nh_b = u32_bytes(n_head);
    let kvh_b = u32_bytes(kvh);
    let hw_b = u32_bytes(half_window);
    let m_b = u32_bytes(m);
    let want_b = want_f32.to_le_bytes();
    let tiles_b = use_tiles.to_le_bytes();
    let params: [&[u8]; 6] = [&nh_b, &kvh_b, &hw_b, &m_b, &want_b, &tiles_b];

    let p = ctx.pipeline(name, SOURCE_ATTN, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &bindings,
        &params,
        Grid::Threadgroups { groups: (groups_x, kvh, 1), threadgroup: (128, 1, 1) },
    )
}

/// Matrix-unit FlashAttention using per-sequence tile descriptors
/// `tiles [num_tiles] uvec4(q_start, q_end, seq_start, seq_end)`.
#[allow(clippy::too_many_arguments)]
pub fn attention_tiled(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    tiles: &Tensor,
    num_tiles: usize,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
    m: usize,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    ensure!(ctx.matrix_units(), "eg2 attention_tiled requires matrix units");
    attention_mu_dispatch(
        ctx,
        pass,
        q_f16,
        k_f16,
        v_f16,
        tiles,
        Some(num_tiles),
        out_bf16,
        out_f32,
        n_head,
        kvh,
        head_dim,
        half_window,
        m,
        None,
    )
}

/// Packed variable-length bidirectional sliding-window attention (F16 Q/K/V -> BF16 or F32 heads).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    seq_bounds: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
    m: usize,
    force_scalar: bool,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    if !force_scalar && ctx.matrix_units() {
        return attention_mu_dispatch(
            ctx,
            pass,
            q_f16,
            k_f16,
            v_f16,
            seq_bounds,
            None,
            out_bf16,
            out_f32,
            n_head,
            kvh,
            head_dim,
            half_window,
            m,
            None,
        );
    }
    if !force_scalar && attention_m8_supported(ctx, head_dim) {
        return attention_m8_rows(
            ctx,
            pass,
            q_f16,
            k_f16,
            v_f16,
            seq_bounds,
            out_bf16,
            out_f32,
            n_head,
            kvh,
            head_dim,
            half_window,
            m,
            0..m,
        );
    }
    attention_rows(
        ctx,
        pass,
        q_f16,
        k_f16,
        v_f16,
        seq_bounds,
        out_bf16,
        out_f32,
        n_head,
        kvh,
        head_dim,
        half_window,
        m,
        0..m,
    )
}

/// Non-NAX 8x8x8 FP16 -> FP32 cooperative-matrix attention kernel for query
/// rows `rows` of the `m` packed rows (`embed_attn_m8.comp`). Each workgroup
/// only writes to rows inside `rows`, so large batches can be split across GPU
/// jobs identically to [`attention_rows`].
#[allow(clippy::too_many_arguments)]
pub fn attention_m8_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    seq_bounds: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
    m: usize,
    rows: std::ops::Range<usize>,
) -> Result<()> {
    ensure!(
        rows.start <= rows.end && rows.end <= m,
        "eg2 attn m8 rows {rows:?} outside 0..{m}"
    );
    if rows.is_empty() {
        return Ok(());
    }
    ensure!(
        ctx.matrix8_f16()
            && ctx.max_workgroup_invocations() >= 128
            && ctx.max_workgroup_shared_memory() >= 16384,
        "eg2 attn m8 requires 8x8x8 FP16 cooperative matrices, >= 128 invocations, and >= 16 KiB shared memory"
    );
    let (name, bq) = attention_m8_spec(head_dim).ok_or_else(|| {
        anyhow::anyhow!("eg2 attn m8 unsupported head_dim {head_dim}")
    })?;
    check_dtype(&[q_f16, k_f16, v_f16], DType::F16, "eg2 attn m8 qkv")?;
    check_dtype(&[seq_bounds], DType::U32, "eg2 attn m8 bounds")?;
    check_bf16(&[out_bf16], "eg2 attn m8 out_bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2 attn m8 out_f32")?;
        ensure!(f.numel() >= m * n_head * head_dim);
    }
    ensure!(kvh > 0 && n_head.is_multiple_of(kvh));
    let qn = m * n_head * head_dim;
    let kvn = m * kvh * head_dim;
    ensure!(
        q_f16.numel() >= qn
            && k_f16.numel() >= kvn
            && v_f16.numel() >= kvn
            && seq_bounds.numel() >= 2 * m
            && out_bf16.numel() >= qn
    );
    // Shaders read q/k/v/seq_bounds through `readonly` (`NonWritable`) buffer references.
    check_disjoint_ro(
        &[q_f16, k_f16, v_f16, seq_bounds],
        &[out_bf16],
        "eg2 attn m8 out_bf16",
    )?;
    if let Some(f) = out_f32 {
        check_disjoint_ro(
            &[q_f16, k_f16, v_f16, seq_bounds],
            &[f],
            "eg2 attn m8 out_f32",
        )?;
    }

    let g = n_head / kvh;
    let groups_x = (rows.len() * g).div_ceil(bq);
    let want_f32 = u32::from(out_f32.is_some());
    // Bind out_bf16 as the unused f32 slot so it never aliases a read-only input.
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let bindings = [
        q_f16.binding(),
        k_f16.binding(),
        v_f16.binding(),
        seq_bounds.binding(),
        out_bf16.binding(),
        f32_ref.binding(),
    ];
    let nh_b = u32_bytes(n_head);
    let kvh_b = u32_bytes(kvh);
    let hw_b = u32_bytes(half_window);
    let m_b = u32_bytes(m);
    let want_b = want_f32.to_le_bytes();
    let row0_b = u32_bytes(rows.start);
    let row_end_b = u32_bytes(rows.end);
    let params: [&[u8]; 7] = [&nh_b, &kvh_b, &hw_b, &m_b, &want_b, &row0_b, &row_end_b];

    let p = ctx.pipeline(name, SOURCE_ATTN, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &bindings,
        &params,
        Grid::Threadgroups { groups: (groups_x, kvh, 1), threadgroup: (128, 1, 1) },
    )
}

/// The scalar attention kernel (no matrix units) for query rows `rows` of
/// the `m` packed rows: each row reads only its own keys, so the rows can be
/// split over several dispatches, and jobs, with the same result.
#[allow(clippy::too_many_arguments)]
pub fn attention_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q_f16: &Tensor,
    k_f16: &Tensor,
    v_f16: &Tensor,
    seq_bounds: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    n_head: usize,
    kvh: usize,
    head_dim: usize,
    half_window: usize,
    m: usize,
    rows: std::ops::Range<usize>,
) -> Result<()> {
    ensure!(
        rows.start <= rows.end && rows.end <= m,
        "eg2 attn rows {rows:?} outside 0..{m}"
    );
    if rows.is_empty() {
        return Ok(());
    }
    // A workgroup covers 8 rows; a range that ends before `m` must end on a
    // multiple of 8, or its last workgroup would also write the next range's rows.
    ensure!(
        rows.start.is_multiple_of(8) && (rows.end == m || rows.end.is_multiple_of(8)),
        "eg2 attn rows {rows:?} not aligned to 8"
    );
    check_dtype(&[q_f16, k_f16, v_f16], DType::F16, "eg2 attn qkv")?;
    check_dtype(&[seq_bounds], DType::U32, "eg2 attn bounds")?;
    check_bf16(&[out_bf16], "eg2 attn out_bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2 attn out_f32")?;
        ensure!(f.numel() >= m * n_head * head_dim);
    }
    ensure!(kvh > 0 && n_head.is_multiple_of(kvh));
    let qn = m * n_head * head_dim;
    let kvn = m * kvh * head_dim;
    ensure!(
        q_f16.numel() >= qn
            && k_f16.numel() >= kvn
            && v_f16.numel() >= kvn
            && seq_bounds.numel() >= 2 * m
            && out_bf16.numel() >= qn
    );
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(seq_bounds);
    let bindings = [
        q_f16.binding(),
        k_f16.binding(),
        v_f16.binding(),
        seq_bounds.binding(),
        out_bf16.binding(),
        f32_ref.binding(),
    ];
    let params: [&[u8]; 6] = [
        &u32_bytes(n_head),
        &u32_bytes(kvh),
        &u32_bytes(half_window),
        &u32_bytes(m),
        &want_f32.to_le_bytes(),
        &u32_bytes(rows.start),
    ];
    let name = match head_dim {
        64 => "eg2_attn_scalar_64",
        72 => "eg2_attn_scalar_72",
        256 => "eg2_attn_scalar_256",
        512 => "eg2_attn_scalar_512",
        other => anyhow::bail!("eg2 attention unsupported head_dim {other}"),
    };
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &bindings,
        &params,
        Grid::Threadgroups {
            groups: (rows.len().div_ceil(8), n_head, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Post-attention residual (`r = rmsnorm(attn_out, post_attn_norm) + x`) +
/// FFN input norm (`rmsnorm(r, ffn_norm)` -> `ffn_in_bf16` and optionally `ffn_in_f32`).
#[allow(clippy::too_many_arguments)]
pub fn post_attn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    attn_out: &Tensor,
    post_attn_norm: &Tensor,
    x: &Tensor,
    ffn_norm: &Tensor,
    ffn_in_bf16: &Tensor,
    ffn_in_f32: Option<&Tensor>,
    h: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[attn_out, post_attn_norm, x, ffn_norm], "eg2 post_attn")?;
    check_bf16(&[ffn_in_bf16], "eg2 post_attn bf16")?;
    if let Some(f) = ffn_in_f32 {
        check_f32(&[f], "eg2 post_attn f32")?;
        ensure!(f.numel() >= m * h);
        check_disjoint_ro(
            &[attn_out, post_attn_norm, ffn_norm],
            &[x, ffn_in_bf16, f],
            "eg2 post_attn",
        )?;
    } else {
        check_disjoint_ro(
            &[attn_out, post_attn_norm, ffn_norm],
            &[x, ffn_in_bf16],
            "eg2 post_attn",
        )?;
    }
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(
        attn_out.numel() >= m * h
            && post_attn_norm.numel() >= h
            && x.numel() >= m * h
            && ffn_norm.numel() >= h
            && ffn_in_bf16.numel() >= m * h
    );
    let want_f32 = u32::from(ffn_in_f32.is_some());
    let f32_ref = ffn_in_f32.unwrap_or(x);
    let p = ctx.pipeline("eg2_post_attn", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            attn_out.binding(),
            post_attn_norm.binding(),
            x.binding(),
            ffn_norm.binding(),
            ffn_in_bf16.binding(),
            f32_ref.binding(),
        ],
        &[&u32_bytes(h), &f32_bytes(eps), &want_f32.to_le_bytes()],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Post-FFN residual (`x = rmsnorm(ffn_out, post_ffw_norm) + x`) + BF16 cast (`pe_in_bf16`).
#[allow(clippy::too_many_arguments)]
pub fn post_ffn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ffn_out: &Tensor,
    post_ffw_norm: &Tensor,
    x: &Tensor,
    pe_in_bf16: &Tensor,
    h: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[ffn_out, post_ffw_norm, x], "eg2 post_ffn")?;
    check_bf16(&[pe_in_bf16], "eg2 post_ffn bf16")?;
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(
        ffn_out.numel() >= m * h
            && post_ffw_norm.numel() >= h
            && x.numel() >= m * h
            && pe_in_bf16.numel() >= m * h
    );
    check_disjoint_ro(&[ffn_out, post_ffw_norm], &[x, pe_in_bf16], "eg2 post_ffn")?;
    let p = ctx.pipeline("eg2_post_ffn", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            ffn_out.binding(),
            post_ffw_norm.binding(),
            x.binding(),
            pe_in_bf16.binding(),
        ],
        &[&u32_bytes(h), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Fused layer output:
/// `pe_out = (rmsnorm(p_out, post_norm) + x) * out_scale[0]`, followed by `next_norm(pe_out)`.
/// When `final_layer == false`, updates `x = pe_out` and writes `out_bf16` (and optionally `out_f32`).
/// When `final_layer == true`, writes `out_f32 = next_norm(pe_out)`.
#[allow(clippy::too_many_arguments)]
pub fn layer_out(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p_out: &Tensor,
    post_norm: &Tensor,
    x: &Tensor,
    out_scale: &Tensor,
    next_norm: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    h: usize,
    m: usize,
    eps: f32,
    final_layer: bool,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[p_out, post_norm, x, out_scale, next_norm], "eg2 layer_out")?;
    check_bf16(&[out_bf16], "eg2 layer_out bf16")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2 layer_out f32")?;
        ensure!(f.numel() >= m * h);
        let reads = [p_out, post_norm, out_scale, next_norm];
        if final_layer {
            check_disjoint_ro(&reads, &[x, f], "eg2 layer_out")?;
        } else {
            check_disjoint_ro(&reads, &[x, out_bf16, f], "eg2 layer_out")?;
        }
    } else if final_layer {
        anyhow::bail!("eg2 layer_out requires out_f32 when final_layer is true");
    } else {
        check_disjoint_ro(
            &[p_out, post_norm, out_scale, next_norm],
            &[x, out_bf16],
            "eg2 layer_out",
        )?;
    }
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(
        p_out.numel() >= m * h
            && post_norm.numel() >= h
            && x.numel() >= m * h
            && out_scale.numel() >= 1
            && next_norm.numel() >= h
            && out_bf16.numel() >= m * h
    );
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(x);
    let p = ctx.pipeline("eg2_layer_out", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            p_out.binding(),
            post_norm.binding(),
            x.binding(),
            out_scale.binding(),
            next_norm.binding(),
            out_bf16.binding(),
            f32_ref.binding(),
        ],
        &[
            &u32_bytes(h),
            &f32_bytes(eps),
            &u32_bytes(usize::from(final_layer)),
            &want_f32.to_le_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Elementwise fallback `gelu_tanh(gate) * up -> out_bf16` (and optional `out_f32`).
#[allow(clippy::too_many_arguments)]
pub fn geglu_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    up: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    ff: usize,
    m: usize,
) -> Result<()> {
    if m == 0 || ff == 0 {
        return Ok(());
    }
    check_f32(&[gate, up], "eg2 geglu_bf16")?;
    check_bf16(&[out_bf16], "eg2 geglu_bf16 out")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2 geglu_bf16 out_f32")?;
        ensure!(f.numel() >= m * ff);
        check_disjoint_ro(&[gate, up], &[out_bf16, f], "eg2 geglu_bf16")?;
    } else {
        check_disjoint_ro(&[gate, up], &[out_bf16], "eg2 geglu_bf16")?;
    }
    ensure!(
        gate.numel() >= m * ff && up.numel() >= m * ff && out_bf16.numel() >= m * ff
    );
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let gx = if ff.is_multiple_of(4) { ff / 4 } else { ff };
    let p = ctx.pipeline("eg2_geglu_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[gate.binding(), up.binding(), out_bf16.binding(), f32_ref.binding()],
        &[&u32_bytes(ff), &u32_bytes(m), &want_f32.to_le_bytes()],
        Grid::Threads { grid: (gx, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Elementwise fallback `gelu_tanh(gate) * inp_ple -> out_bf16` (and optional `out_f32`).
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    inp_ple: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    ple_dim: usize,
    m: usize,
) -> Result<()> {
    if m == 0 || ple_dim == 0 {
        return Ok(());
    }
    check_f32(&[gate, inp_ple], "eg2 ple_gate_bf16")?;
    check_bf16(&[out_bf16], "eg2 ple_gate_bf16 out")?;
    if let Some(f) = out_f32 {
        check_f32(&[f], "eg2 ple_gate_bf16 out_f32")?;
        ensure!(f.numel() >= m * ple_dim);
        check_disjoint_ro(&[gate, inp_ple], &[out_bf16, f], "eg2 ple_gate_bf16")?;
    } else {
        check_disjoint_ro(&[gate, inp_ple], &[out_bf16], "eg2 ple_gate_bf16")?;
    }
    ensure!(
        gate.numel() >= m * ple_dim
            && inp_ple.numel() >= m * ple_dim
            && out_bf16.numel() >= m * ple_dim
    );
    let want_f32 = u32::from(out_f32.is_some());
    let f32_ref = out_f32.unwrap_or(out_bf16);
    let gx = if ple_dim.is_multiple_of(4) { ple_dim / 4 } else { ple_dim };
    let p = ctx.pipeline("eg2_ple_gate_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[gate.binding(), inp_ple.binding(), out_bf16.binding(), f32_ref.binding()],
        &[&u32_bytes(ple_dim), &u32_bytes(m), &want_f32.to_le_bytes()],
        Grid::Threads { grid: (gx, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Packed variable-length mean pooling `[m, h]` F32 -> `out_f32 [b, h]` and `out_bf16 [b, h]`.
#[allow(clippy::too_many_arguments)]
pub fn mean_pool(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    h_final: &Tensor,
    seq_starts: &Tensor,
    out_f32: &Tensor,
    out_bf16: &Tensor,
    h: usize,
    b: usize,
) -> Result<()> {
    if b == 0 {
        return Ok(());
    }
    check_f32(&[h_final, out_f32], "eg2 mean_pool")?;
    check_dtype(&[seq_starts], DType::U32, "eg2 mean_pool seq_starts")?;
    check_bf16(&[out_bf16], "eg2 mean_pool out_bf16")?;
    ensure!(h.is_multiple_of(4) && h > 0);
    ensure!(
        seq_starts.numel() > b && out_f32.numel() >= b * h && out_bf16.numel() >= b * h
    );
    check_disjoint_ro(&[h_final, seq_starts], &[out_f32, out_bf16], "eg2 mean_pool")?;
    let col_groups = if b < 16 && h.is_multiple_of(16) { h / 16 } else { 1 };
    let p = ctx.pipeline("eg2_mean_pool", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            h_final.binding(),
            seq_starts.binding(),
            out_f32.binding(),
            out_bf16.binding(),
        ],
        &[&u32_bytes(h)],
        Grid::Threadgroups { groups: (b, col_groups, 1), threadgroup: (128, 1, 1) },
    )
}

// ---------------------------------------------------------------------------
// Specialized BF16 / Q8_0 / Q4_K / Q5_K cooperative-matrix GEMM, M5 INT8
// cooperative-matrix GEMM, and fused epilogue dispatch
// ---------------------------------------------------------------------------

/// Whether the M5 16x16x16 `SINT8 x SINT8 -> SINT32` pre-quantized direct
/// cooperative-matrix GEMM, GeGLU, and PLE kernels are enabled
/// (`ctx.matrix16_int8()`, opt-out via `LILY_EG2_NO_I8=1`).
pub fn i8_enabled(ctx: &MetalContext) -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let disabled = *DISABLED.get_or_init(|| {
        std::env::var_os("LILY_EG2_NO_I8").as_deref() == Some("1".as_ref())
    });
    !disabled && ctx.matrix16_int8()
}

/// Minimum scratch byte length needed by the pre-quantized INT8 GEMM/GeGLU/PLE
/// kernels (`eg2_quant_bf16_to_i8_g32_b`) for `[m, k]` BF16 activations.
/// Set `want_qsum = true` when any Q4_K weights will read this scratch.
pub fn i8_scratch_bytes(m: usize, k: usize, want_qsum: bool) -> Option<usize> {
    if !k.is_multiple_of(32) || m == 0 || k == 0 {
        return None;
    }
    let m_pad = m.div_ceil(16).checked_mul(16)?;
    let aq_bytes = m_pad.checked_mul(k)?;
    let am_off = (aq_bytes.checked_add(255)?) & !255;
    let am_bytes = m_pad.checked_mul(k / 32)?.checked_mul(4)?;
    let end = am_off.checked_add(am_bytes)?;
    if !want_qsum {
        return Some(end);
    }
    let qs_off = (end.checked_add(255)?) & !255;
    qs_off.checked_add(am_bytes)
}

type BufferBinding<'a> = (&'a crate::metal::GpuBuffer, usize);

fn i8_scratch_bindings(
    scratch: &Tensor,
    m: usize,
    k: usize,
    want_qsum: bool,
) -> Option<(BufferBinding<'_>, BufferBinding<'_>, BufferBinding<'_>)> {
    let need = i8_scratch_bytes(m, k, want_qsum)?;
    if scratch.byte_len() < need {
        return None;
    }
    let m_pad = m.div_ceil(16) * 16;
    let am_off = (m_pad * k + 255) & !255;
    let am_bytes = m_pad * (k / 32) * 4;
    let qs_off = if want_qsum { (am_off + am_bytes + 255) & !255 } else { am_off };
    let (buf, base) = scratch.binding();
    Some(((buf, base), (buf, base + am_off), (buf, base + qs_off)))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_quant_i8_b<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_bf16: &Tensor,
    scratch: &'a Tensor,
    m: usize,
    k: usize,
) -> Result<(BufferBinding<'a>, BufferBinding<'a>)> {
    let (aq_b, am_b, _) = i8_scratch_bindings(scratch, m, k, false)
        .ok_or_else(|| anyhow::anyhow!("eg2 i8 scratch too small for {m}x{k}"))?;
    #[cfg(target_os = "linux")]
    crate::kernels::ensure_disjoint(x_bf16, scratch, "eg2 quant_i8 x/scratch")?;
    let p =
        ctx.pipeline("eg2_quant_bf16_to_i8_g32_b_m32", SOURCE_GEMM, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x_bf16.binding(), aq_b, am_b],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (k / 32, m.div_ceil(32), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    Ok((aq_b, am_b))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_i8_sets_shader(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_bf16: &Tensor,
    scratch: &Tensor,
    sets: &[(&glm53::QWeight, &Tensor)],
    m: usize,
) -> Result<()> {
    ensure!((1..=3).contains(&sets.len()), "eg2 i8 sets len {}", sets.len());
    let w0 = sets[0].0;
    ensure!(w0.ty == GgmlType::Q8_0, "eg2 i8 sets expects Q8_0, got {:?}", w0.ty);
    ensure!(x_bf16.numel() >= m * w0.cols);
    let (aq_b, am_b) = dispatch_quant_i8_b(ctx, pass, x_bf16, scratch, m, w0.cols)?;

    let y0b = sets[0].1.binding();
    let mut w_binds = [w0.t.binding(); 3];
    let mut y_binds = [y0b; 3];
    let mut groups_x = 0usize;
    let mut ns = [0usize; 3];
    for (s, &(w, y)) in sets.iter().enumerate() {
        ensure!(w.ty == w0.ty && w.cols == w0.cols && w.row_bytes == w0.row_bytes);
        check_f32(&[y], "eg2 i8 sets out")?;
        ensure!(y.numel() >= m * w.rows);
        #[cfg(target_os = "linux")]
        {
            crate::kernels::ensure_disjoint(scratch, y, "eg2 i8 sets scratch/y")?;
            crate::kernels::ensure_disjoint(&w.t, y, "eg2 i8 sets w/y")?;
        }
        w_binds[s] = w.t.binding();
        y_binds[s] = y.binding();
        ns[s] = w.rows;
        groups_x += w.rows.div_ceil(64);
    }
    let params = [
        &u32_bytes(w0.cols)[..],
        &u32_bytes(m),
        &u32_bytes(w0.row_bytes),
        &u32_bytes(ns[0]),
        &u32_bytes(ns[1]),
        &u32_bytes(ns[2]),
    ];
    let grid = Grid::Threadgroups {
        groups: (groups_x, m.div_ceil(64), 1),
        threadgroup: (128, 1, 1),
    };
    let p = ctx.pipeline("eg2_i8_q8_0_sets_m64", SOURCE_GEMM, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[
            aq_b, am_b, w_binds[0], w_binds[1], w_binds[2], y_binds[0], y_binds[1],
            y_binds[2],
        ],
        &params,
        grid,
    )
}

/// Quantizes an F32 activation matrix `x [m, k]` directly into `scratch` once
/// and dispatches one or more `Q8_0` projections, writing F32 outputs.
///
/// - For `RowMajor` weights: quantizes into `MatB_i8` (`eg2_quant_f32_to_i8_g32_b_m32`)
///   and dispatches `eg2_i8_q8_0_sets_m64` in chunks of up to 3.
/// - For `Q8_0NaxTile16x32` repacked weights: quantizes into `MatA_i8`
///   (`eg2_quant_f32_to_i8_g32_a_m32`) and dispatches
///   `eg2_i8_q8_0_repacked_sets_m64n64` in chunks of up to 4, reading
///   `Q8_0NaxTile16x32` directly as `MatB_i8` with aligned vector loads.
///
/// Requires `ctx.matrix16_int8()` and `scratch.byte_len() >=
/// i8_scratch_bytes(m, k, false)`.
#[cfg(target_os = "linux")]
pub(crate) fn dispatch_i8_q8_0_sets_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    scratch: &Tensor,
    sets: &[(&glm53::QWeight, &Tensor)],
    m: usize,
) -> Result<()> {
    ensure!(!sets.is_empty(), "i8 q8_0 sets empty");
    let w0 = sets[0].0;
    let k = w0.cols;
    ensure!(x_f32.dtype() == DType::F32 && x_f32.numel() >= m * k, "i8 q8_0 F32 input");
    let (aq, am, _) = i8_scratch_bindings(scratch, m, k, false)
        .ok_or_else(|| anyhow::anyhow!("i8 scratch too small for {m}x{k}"))?;
    crate::kernels::ensure_disjoint(x_f32, scratch, "eg2 quant_f32_i8 x/scratch")?;

    if w0.layout == glm53::QWeightLayout::Q8_0NaxTile16x32 {
        let q_pipe = ctx.pipeline(
            "eg2_quant_f32_to_i8_g32_a_m32",
            SOURCE_GEMM,
            MslVersion::V4_0,
        )?;
        pass.dispatch_at(
            &q_pipe,
            &[x_f32.binding(), aq, am],
            &[&u32_bytes(m), &u32_bytes(k)],
            Grid::Threadgroups {
                groups: (k / 32, m.div_ceil(32), 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.memory_barrier()?;

        let gemm_pipe = ctx.pipeline(
            "eg2_i8_q8_0_repacked_sets_m64n64",
            SOURCE_GEMM,
            MslVersion::V4_0,
        )?;
        for chunk in sets.chunks(4) {
            let y0b = chunk[0].1.binding();
            let mut w_binds = [w0.t.binding(); 4];
            let mut y_binds = [y0b; 4];
            let mut groups_x = 0usize;
            let mut ns = [0usize; 4];
            for (s, &(w, y)) in chunk.iter().enumerate() {
                ensure!(
                    w.ty == GgmlType::Q8_0
                        && w.layout == glm53::QWeightLayout::Q8_0NaxTile16x32
                        && w.cols == k
                        && glm53::repacked_q8_0_fits_u32(w),
                    "i8 repacked q8_0 weight mismatch"
                );
                check_f32(&[y], "i8 repacked q8_0 out")?;
                ensure!(y.numel() >= m * w.rows);
                crate::kernels::ensure_disjoint(
                    scratch,
                    y,
                    "i8 repacked q8_0 scratch/y",
                )?;
                crate::kernels::ensure_disjoint(&w.t, y, "i8 repacked q8_0 w/y")?;
                w_binds[s] = w.t.binding();
                y_binds[s] = y.binding();
                ns[s] = w.rows;
                groups_x += w.rows.div_ceil(64);
            }
            let params = [
                &u32_bytes(k)[..],
                &u32_bytes(m),
                &u32_bytes(ns[0]),
                &u32_bytes(ns[1]),
                &u32_bytes(ns[2]),
                &u32_bytes(ns[3]),
            ];
            pass.dispatch_at(
                &gemm_pipe,
                &[
                    aq, am, w_binds[0], w_binds[1], w_binds[2], w_binds[3], y_binds[0],
                    y_binds[1], y_binds[2], y_binds[3],
                ],
                &params,
                Grid::Threadgroups {
                    groups: (groups_x, m.div_ceil(64), 1),
                    threadgroup: (128, 1, 1),
                },
            )?;
        }
        return Ok(());
    }

    let q_pipe =
        ctx.pipeline("eg2_quant_f32_to_i8_g32_b_m32", SOURCE_GEMM, MslVersion::V4_0)?;
    pass.dispatch_at(
        &q_pipe,
        &[x_f32.binding(), aq, am],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (k / 32, m.div_ceil(32), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    let gemm_pipe =
        ctx.pipeline("eg2_i8_q8_0_sets_m64", SOURCE_GEMM, MslVersion::V4_0)?;
    for chunk in sets.chunks(3) {
        let y0b = chunk[0].1.binding();
        let mut w_binds = [w0.t.binding(); 3];
        let mut y_binds = [y0b; 3];
        let mut groups_x = 0usize;
        let mut ns = [0usize; 3];
        for (s, &(w, y)) in chunk.iter().enumerate() {
            ensure!(
                w.ty == GgmlType::Q8_0
                    && w.layout == glm53::QWeightLayout::RowMajor
                    && w.cols == k
                    && w.row_bytes == w0.row_bytes,
                "i8 q8_0 weight mismatch"
            );
            check_f32(&[y], "i8 q8_0 out")?;
            ensure!(y.numel() >= m * w.rows);
            crate::kernels::ensure_disjoint(scratch, y, "i8 q8_0 scratch/y")?;
            crate::kernels::ensure_disjoint(&w.t, y, "i8 q8_0 w/y")?;
            w_binds[s] = w.t.binding();
            y_binds[s] = y.binding();
            ns[s] = w.rows;
            groups_x += w.rows.div_ceil(64);
        }
        let params = [
            &u32_bytes(k)[..],
            &u32_bytes(m),
            &u32_bytes(w0.row_bytes),
            &u32_bytes(ns[0]),
            &u32_bytes(ns[1]),
            &u32_bytes(ns[2]),
        ];
        pass.dispatch_at(
            &gemm_pipe,
            &[
                aq, am, w_binds[0], w_binds[1], w_binds[2], y_binds[0], y_binds[1],
                y_binds[2],
            ],
            &params,
            Grid::Threadgroups {
                groups: (groups_x, m.div_ceil(64), 1),
                threadgroup: (128, 1, 1),
            },
        )?;
    }
    Ok(())
}

/// Minimum scratch bytes for the repacked `Q4_K` INT8 prefill path:
/// `aq_a` codes plus aligned `am_a` (sx) and `qs_a` (qsum) F32 buffers.
#[cfg(target_os = "linux")]
pub(crate) fn i8_q4k_repacked_scratch_bytes(m: usize, k: usize) -> Option<usize> {
    if !k.is_multiple_of(32) || m == 0 || k == 0 {
        return None;
    }
    let m_pad = m.div_ceil(16).checked_mul(16)?;
    let aq_bytes = m_pad.checked_mul(k)?;
    let am_off = (aq_bytes.checked_add(255)?) & !255;
    let meta_bytes = m_pad.checked_mul(k / 32)?.checked_mul(4)?;
    let qs_off = (am_off.checked_add(meta_bytes)?.checked_add(255)?) & !255;
    qs_off.checked_add(meta_bytes)
}

#[cfg(target_os = "linux")]
fn i8_q4k_repacked_bindings(
    scratch: &Tensor,
    m: usize,
    k: usize,
) -> Result<(BufferBinding<'_>, BufferBinding<'_>, BufferBinding<'_>)> {
    let need = i8_q4k_repacked_scratch_bytes(m, k)
        .ok_or_else(|| anyhow::anyhow!("invalid i8 q4k repacked shape {m}x{k}"))?;
    ensure!(
        scratch.byte_len() >= need,
        "i8 q4k repacked scratch {} < {need}",
        scratch.byte_len()
    );
    let m_pad = m.div_ceil(16) * 16;
    let am_off = (m_pad * k + 255) & !255;
    let meta_bytes = m_pad * (k / 32) * 4;
    let qs_off = (am_off + meta_bytes + 255) & !255;
    let (buf, base) = scratch.binding();
    Ok(((buf, base), (buf, base + am_off), (buf, base + qs_off)))
}

/// Quantizes F32 `x [m, k]` once into MatA_i8 + `(sx, qsum)` scratch and
/// dispatches `Q4KNaxTile16x32` repacked weights through
/// `eg2_i8_q4_k_repacked_sets_m64n64` in chunks of up to 4 sets. Requires
/// `ctx.matrix16_int8()` and scratch of at least
/// `i8_q4k_repacked_scratch_bytes(m, k)` bytes.
#[cfg(target_os = "linux")]
pub(crate) fn dispatch_i8_q4_k_repacked_sets_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    scratch: &Tensor,
    sets: &[(&glm53::QWeight, &Tensor)],
    m: usize,
) -> Result<()> {
    ensure!(!sets.is_empty(), "i8 q4k repacked sets empty");
    let w0 = sets[0].0;
    let k = w0.cols;
    ensure!(
        ctx.matrix16_int8(),
        "i8 q4k repacked GEMM requires 16x16x16 INT8 cooperative matrices"
    );
    ensure!(
        x_f32.dtype() == DType::F32 && x_f32.numel() >= m * k,
        "i8 q4k repacked F32 input"
    );
    ensure!(
        k >= 256 && k.is_multiple_of(256),
        "i8 q4k repacked GEMM requires K % 256 == 0 (got {k})"
    );
    let (aq, am, qs) = i8_q4k_repacked_bindings(scratch, m, k)?;
    crate::kernels::ensure_disjoint(x_f32, scratch, "eg2 quant_f32_i8_q4k x/scratch")?;
    let q_pipe = ctx.pipeline(
        "glm53_quant_f32_to_i8_g32_a_qs_m32",
        SOURCE_GEMM,
        MslVersion::V4_0,
    )?;
    pass.dispatch_at(
        &q_pipe,
        &[x_f32.binding(), aq, am, qs],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (k / 32, m.div_ceil(32), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    let gemm_pipe = ctx.pipeline(
        "eg2_i8_q4_k_repacked_sets_m64n64",
        SOURCE_GEMM,
        MslVersion::V4_0,
    )?;
    for chunk in sets.chunks(4) {
        let y0b = chunk[0].1.binding();
        let mut w_binds = [w0.t.binding(); 4];
        let mut y_binds = [y0b; 4];
        let mut groups_x = 0usize;
        let mut ns = [0usize; 4];
        for (s, &(w, y)) in chunk.iter().enumerate() {
            ensure!(
                w.ty == GgmlType::Q4K
                    && w.layout == glm53::QWeightLayout::Q4KNaxTile16x32
                    && w.cols == k
                    && glm53::repacked_q4_k_fits_u32(w),
                "i8 repacked q4k weight mismatch"
            );
            check_f32(&[y], "i8 repacked q4k out")?;
            ensure!(y.numel() >= m * w.rows);
            crate::kernels::ensure_disjoint(scratch, y, "i8 repacked q4k scratch/y")?;
            crate::kernels::ensure_disjoint(&w.t, y, "i8 repacked q4k w/y")?;
            w_binds[s] = w.t.binding();
            y_binds[s] = y.binding();
            ns[s] = w.rows;
            groups_x += w.rows.div_ceil(64);
        }
        let params = [
            &u32_bytes(k)[..],
            &u32_bytes(m),
            &u32_bytes(ns[0]),
            &u32_bytes(ns[1]),
            &u32_bytes(ns[2]),
            &u32_bytes(ns[3]),
        ];
        pass.dispatch_at(
            &gemm_pipe,
            &[
                aq, am, qs, w_binds[0], w_binds[1], w_binds[2], w_binds[3], y_binds[0],
                y_binds[1], y_binds[2], y_binds[3],
            ],
            &params,
            Grid::Threadgroups {
                groups: (groups_x, m.div_ceil(64), 1),
                threadgroup: (128, 1, 1),
            },
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_sets_shader(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    x_bf16: &Tensor,
    sets: &[(&glm53::QWeight, &Tensor)],
    m: usize,
    tile_n: usize,
    groups_y: usize,
    tg: usize,
) -> Result<()> {
    ensure!((1..=3).contains(&sets.len()), "eg2 sets len {}", sets.len());
    let w0 = sets[0].0;
    ensure!(x_bf16.numel() >= m * w0.cols);
    let x0b = x_bf16.binding();
    let y0b = sets[0].1.binding();
    let mut bindings =
        [x0b, w0.t.binding(), w0.t.binding(), w0.t.binding(), y0b, y0b, y0b];
    let mut groups_x = 0usize;
    let mut ns = [0usize; 3];
    for (s, &(w, y)) in sets.iter().enumerate() {
        ensure!(w.ty == w0.ty && w.cols == w0.cols && w.row_bytes == w0.row_bytes);
        check_f32(&[y], "eg2 sets out")?;
        ensure!(y.numel() >= m * w.rows);
        #[cfg(target_os = "linux")]
        {
            crate::kernels::ensure_disjoint(x_bf16, y, "eg2 sets x/y")?;
            crate::kernels::ensure_disjoint(&w.t, y, "eg2 sets w/y")?;
        }
        bindings[1 + s] = w.t.binding();
        bindings[4 + s] = y.binding();
        ns[s] = w.rows;
        groups_x += w.rows.div_ceil(tile_n);
    }
    let p = ctx.pipeline(name, SOURCE_GEMM, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &bindings,
        &[
            &u32_bytes(w0.cols),
            &u32_bytes(m),
            &u32_bytes(w0.row_bytes),
            &u32_bytes(ns[0]),
            &u32_bytes(ns[1]),
            &u32_bytes(ns[2]),
        ],
        Grid::Threadgroups { groups: (groups_x, groups_y, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Projects `x_bf16` / `x_f32` onto 1..=3 weight matrices into F32 outputs `[m, N_s]`.
pub fn proj_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    x_bf16: &Tensor,
    sets: &[(&glm53::QWeight, &Tensor)],
    m: usize,
) -> Result<()> {
    proj_sets_i8(ctx, pass, x_f32, x_bf16, sets, m, None)
}

/// Like [`proj_sets`], using the M5 pre-quantized zero-SMEM INT8 cooperative-matrix
/// kernels when `i8_enabled(ctx)` and `i8_scratch` has enough capacity.
pub fn proj_sets_i8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    x_bf16: &Tensor,
    sets: &[(&glm53::QWeight, &Tensor)],
    m: usize,
    i8_scratch: Option<&Tensor>,
) -> Result<()> {
    if m == 0 || sets.is_empty() {
        return Ok(());
    }
    check_f32(&[x_f32], "eg2 proj x_f32")?;
    check_bf16(&[x_bf16], "eg2 proj x_bf16")?;
    let w0 = sets[0].0;
    let uniform = sets.iter().all(|(w, _)| {
        w.ty == w0.ty && w.cols == w0.cols && w.row_bytes == w0.row_bytes
    });
    // A mixed group goes one weight at a time, so each reads the input that
    // `needs_f32` said would be written for it.
    if !uniform {
        for set in sets {
            proj_sets_i8(
                ctx,
                pass,
                x_f32,
                x_bf16,
                std::slice::from_ref(set),
                m,
                i8_scratch,
            )?;
        }
        return Ok(());
    }
    if ctx.matrix_units() && sets.len() <= 3 && uniform {
        let total_n: usize = sets.iter().map(|(w, _)| w.rows).sum();
        let use_i8 = i8_enabled(ctx);
        if w0.ty == GgmlType::Bf16 && w0.cols.is_multiple_of(64) {
            if m <= 16 {
                let s3: Vec<_> = sets.iter().map(|&(w, y)| (w, y, 0u8)).collect();
                return glm53::gemv_cmat_bf16_sets_x3(
                    ctx,
                    pass,
                    [x_bf16, x_bf16, x_bf16],
                    &s3,
                    m,
                );
            } else if m <= 32 && total_n <= 1024 {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_cmat_bf16_n16_sk4",
                    x_bf16,
                    sets,
                    m,
                    16,
                    m.div_ceil(16),
                    128,
                );
            } else if m <= 64 || (m <= 128 && total_n <= 512) {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_gemm_bf16_sets_m16",
                    x_bf16,
                    sets,
                    m,
                    32,
                    m.div_ceil(16),
                    32,
                );
            } else {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_gemm_bf16_sets_m64",
                    x_bf16,
                    sets,
                    m,
                    64,
                    m.div_ceil(64),
                    128,
                );
            }
        }
        if w0.ty == GgmlType::Q8_0 && w0.cols.is_multiple_of(32) {
            if m <= 16 {
                let (name, tg) = if total_n <= 1024 {
                    ("eg2_cmat_q8_0_n16_sk8", 256)
                } else {
                    ("eg2_cmat_q8_0_n16_sk4", 128)
                };
                return dispatch_sets_shader(
                    ctx, pass, name, x_bf16, sets, m, 16, 1, tg,
                );
            } else if m <= 32 && total_n <= 1024 {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_cmat_q8_0_n16_sk4",
                    x_bf16,
                    sets,
                    m,
                    16,
                    m.div_ceil(16),
                    128,
                );
            } else if use_i8
                && (m > 64 || total_n >= 1024)
                && let Some(sc) = i8_scratch
                && i8_scratch_bindings(sc, m, w0.cols, false).is_some()
            {
                return dispatch_i8_sets_shader(ctx, pass, x_bf16, sc, sets, m);
            } else if m <= 64 {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_gemm_q8_0_sets_m16",
                    x_bf16,
                    sets,
                    m,
                    32,
                    m.div_ceil(16),
                    32,
                );
            } else if w0.cols.is_multiple_of(64) {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_gemm_q8_0_sets_m128",
                    x_bf16,
                    sets,
                    m,
                    64,
                    m.div_ceil(128),
                    128,
                );
            } else {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_gemm_q8_0_sets_m32",
                    x_bf16,
                    sets,
                    m,
                    32,
                    m.div_ceil(32),
                    32,
                );
            }
        }
        if w0.ty == GgmlType::Q4K && w0.cols.is_multiple_of(256) {
            if m <= 32 && (m <= 16 || total_n <= 1024) {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_cmat_q4_k_n16_sk4",
                    x_bf16,
                    sets,
                    m,
                    16,
                    m.div_ceil(16),
                    128,
                );
            } else if m <= 64 {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_gemm_q4_k_sets_m16",
                    x_bf16,
                    sets,
                    m,
                    32,
                    m.div_ceil(16),
                    32,
                );
            } else {
                return dispatch_sets_shader(
                    ctx,
                    pass,
                    "eg2_gemm_q4_k_sets_m128",
                    x_bf16,
                    sets,
                    m,
                    64,
                    m.div_ceil(128),
                    128,
                );
            }
        }
        if w0.ty == GgmlType::Q5K
            && w0.cols.is_multiple_of(256)
            && m > glm53::gemv_max_rows(w0.ty)
            && m <= 128
        {
            return dispatch_sets_shader(
                ctx,
                pass,
                "eg2_gemm_q5_k_sets_m64",
                x_bf16,
                sets,
                m,
                64,
                m.div_ceil(64),
                128,
            );
        }
    }

    // Unquantized F16/BF16/F32 with K % 16 == 0 and K % 64 != 0 (e.g. MedGemma 2
    // 26B-A4B vision ffn_down with K = 4304 in F16).
    if k16_takes(w0) {
        let mu = ctx.matrix_units();
        let name = match (mu, w0.ty) {
            (true, GgmlType::F16) => "eg2_gemm_k16_f16",
            (true, GgmlType::Bf16) => "eg2_gemm_k16_bf16",
            (true, GgmlType::F32) => "eg2_gemm_k16_f32",
            (false, GgmlType::F16) => "eg2_sgemm_k16_f16",
            (false, GgmlType::Bf16) => "eg2_sgemm_k16_bf16",
            (false, GgmlType::F32) => "eg2_sgemm_k16_f32",
            _ => unreachable!(),
        };
        let src = if mu { SOURCE_GEMM } else { SOURCE };
        let p = ctx.pipeline(name, src, MslVersion::V3_1)?;
        for &(w, y) in sets {
            check_f32(&[y], "eg2 k16 out")?;
            ensure!(y.numel() >= m * w.rows);
            let x = if mu { x_bf16 } else { x_f32 };
            ensure!(x.numel() >= m * w.cols);
            #[cfg(target_os = "linux")]
            {
                crate::kernels::ensure_disjoint(x, y, "eg2 k16 x/y")?;
                crate::kernels::ensure_disjoint(&w.t, y, "eg2 k16 w/y")?;
            }
            let (groups, tg) = if mu {
                ((w.rows.div_ceil(64), m.div_ceil(32), 1), (64, 1, 1))
            } else {
                ((w.rows.div_ceil(16), m.div_ceil(16), 1), (256, 1, 1))
            };
            pass.dispatch_at(
                &p,
                &[x.binding(), w.t.binding(), y.binding()],
                &[&u32_bytes(w.cols), &u32_bytes(w.rows), &u32_bytes(m)],
                Grid::Threadgroups { groups, threadgroup: tg },
            )?;
        }
        return Ok(());
    }

    // Fallback: group by uniform type if m <= max_rows, else gemm_bx / gemm.
    // Outside G13..G16, keep IQ4_XS on the 4-row GEMV / GEMM split so
    // matrix-unit GPUs do not change routes without measurements.
    let gemv_max = if w0.ty == GgmlType::Iq4Xs && !ctx.g16() {
        glm53::GEMV_MAX_ROWS
    } else {
        glm53::gemv_max_rows(w0.ty)
    };
    let gemv_takes = sets.iter().all(|(w, _)| gemv_takes_width(w.cols));
    if m <= gemv_max && gemv_takes {
        let mut i = 0;
        while i < sets.len() {
            let ty = sets[i].0.ty;
            let cols = sets[i].0.cols;
            let rb = sets[i].0.row_bytes;
            let mut j = i + 1;
            while j < sets.len()
                && j - i < 4
                && sets[j].0.ty == ty
                && sets[j].0.cols == cols
                && sets[j].0.row_bytes == rb
            {
                j += 1;
            }
            glm53::gemv_sets(ctx, pass, &sets[i..j], x_f32, m)?;
            i = j;
        }
        return Ok(());
    }
    for &(w, y) in sets {
        if ctx.matrix_units() && glm53::gemm_bx_takes(w) {
            glm53::gemm_bx(ctx, pass, w, x_bf16, y, m)?;
        } else {
            glm53::gemm(ctx, pass, w, x_f32, y, m)?;
        }
    }
    Ok(())
}

/// Whether the dedicated `K % 16 == 0` F16/BF16/F32 GEMM handles weight `w`
/// (widths not divisible by 64 that `glm53::gemm` rejects).
pub(crate) fn k16_takes(w: &glm53::QWeight) -> bool {
    matches!(w.ty, GgmlType::F16 | GgmlType::Bf16 | GgmlType::F32)
        && w.cols.is_multiple_of(16)
        && !w.cols.is_multiple_of(64)
}

/// Whether `glm53::gemv_sets` accepts a weight of width `cols`.
/// A GEMV row is 32-value tasks, a power of two of them below 32: the vision
/// tower's 768-wide rows are 24, so they take the GEMM instead.
fn gemv_takes_width(cols: usize) -> bool {
    if !cols.is_multiple_of(32) {
        return false;
    }
    let tasks = cols / 32;
    tasks >= 32 || tasks.is_power_of_two()
}

/// Whether `proj_sets` at row count `m` reads the F32 input tensor for weight `w`
/// rather than the BF16 input tensor.
pub fn needs_f32(w: &glm53::QWeight, m: usize, mu: bool) -> bool {
    if !mu {
        return true;
    }
    if k16_takes(w) {
        return false;
    }
    if (w.ty == GgmlType::Bf16 && w.cols.is_multiple_of(64))
        || (w.ty == GgmlType::Q8_0 && w.cols.is_multiple_of(32))
        || (w.ty == GgmlType::Q4K && w.cols.is_multiple_of(256))
    {
        return false;
    }
    let gemv_max = if w.ty == GgmlType::Iq4Xs {
        glm53::GEMV_MAX_ROWS
    } else {
        glm53::gemv_max_rows(w.ty)
    };
    (m <= gemv_max && gemv_takes_width(w.cols)) || !glm53::gemm_bx_takes(w)
}

/// Fused FFN `gelu_tanh(gate @ x) * (up @ x) -> out_bf16` (and optional `out_f32`).
/// Uses fused GEMM on BF16/Q8_0/Q4_K with MU when `out_f32` is not required, else
/// separate projections + [`geglu_bf16`].
#[allow(clippy::too_many_arguments)]
pub fn geglu_proj(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &glm53::QWeight,
    up: &glm53::QWeight,
    x_f32: &Tensor,
    x_bf16: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    gate_scratch: &Tensor,
    up_scratch: &Tensor,
    m: usize,
) -> Result<()> {
    geglu_proj_i8(
        ctx,
        pass,
        gate,
        up,
        x_f32,
        x_bf16,
        out_bf16,
        out_f32,
        gate_scratch,
        up_scratch,
        m,
        None,
    )
}

/// Like [`geglu_proj`], using the M5 pre-quantized zero-SMEM INT8 fused GeGLU
/// kernel when `i8_enabled(ctx)` and `i8_scratch` has enough capacity.
#[allow(clippy::too_many_arguments)]
pub fn geglu_proj_i8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &glm53::QWeight,
    up: &glm53::QWeight,
    x_f32: &Tensor,
    x_bf16: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    gate_scratch: &Tensor,
    up_scratch: &Tensor,
    m: usize,
    i8_scratch: Option<&Tensor>,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[x_f32], "eg2 geglu x_f32")?;
    check_bf16(&[x_bf16, out_bf16], "eg2 geglu bf16")?;
    ensure!(gate.rows == up.rows && gate.cols == up.cols);
    let ff = gate.rows;
    let k = gate.cols;
    ensure!(x_bf16.numel() >= m * k && out_bf16.numel() >= m * ff);

    if out_f32.is_none()
        && ctx.matrix_units()
        && gate.ty == up.ty
        && gate.row_bytes == up.row_bytes
    {
        if i8_enabled(ctx)
            && gate.ty == GgmlType::Q8_0
            && k.is_multiple_of(32)
            && m > 32
            && let Some(sc) = i8_scratch
            && i8_scratch_bindings(sc, m, k, false).is_some()
        {
            let (aq_b, am_b) = dispatch_quant_i8_b(ctx, pass, x_bf16, sc, m, k)?;
            #[cfg(target_os = "linux")]
            {
                crate::kernels::ensure_disjoint(
                    sc,
                    out_bf16,
                    "eg2 i8 geglu scratch/out",
                )?;
                crate::kernels::ensure_disjoint(
                    &gate.t,
                    out_bf16,
                    "eg2 i8 geglu gate/out",
                )?;
                crate::kernels::ensure_disjoint(
                    &up.t,
                    out_bf16,
                    "eg2 i8 geglu up/out",
                )?;
            }
            let p =
                ctx.pipeline("eg2_i8_geglu_q8_0_m32", SOURCE_GEMM, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &p,
                &[aq_b, am_b, gate.t.binding(), up.t.binding(), out_bf16.binding()],
                &[
                    &u32_bytes(k),
                    &u32_bytes(ff),
                    &u32_bytes(m),
                    &u32_bytes(gate.row_bytes),
                ],
                Grid::Threadgroups {
                    groups: (ff.div_ceil(64), m.div_ceil(32), 1),
                    threadgroup: (128, 1, 1),
                },
            );
        }

        let spec = match gate.ty {
            GgmlType::Bf16 if k.is_multiple_of(64) => Some(if m <= 16 {
                ("eg2_gemm_geglu_bf16_sk4", (ff.div_ceil(16), 1, 1), 128)
            } else if m <= 64 {
                ("eg2_gemm_geglu_bf16_m16", (ff.div_ceil(16), m.div_ceil(32), 1), 32)
            } else {
                ("eg2_gemm_geglu_bf16_m64", (ff.div_ceil(32), m.div_ceil(64), 1), 64)
            }),
            GgmlType::Q8_0 if k.is_multiple_of(32) => Some(if m <= 16 {
                ("eg2_gemm_geglu_q8_0_sk4", (ff.div_ceil(16), 1, 1), 128)
            } else if m <= 64 || !k.is_multiple_of(64) {
                ("eg2_gemm_geglu_q8_0_m16", (ff.div_ceil(16), m.div_ceil(32), 1), 32)
            } else {
                ("eg2_gemm_geglu_q8_0_m128", (ff.div_ceil(32), m.div_ceil(128), 1), 128)
            }),
            GgmlType::Q4K if k.is_multiple_of(256) => Some(if m <= 16 {
                ("eg2_gemm_geglu_q4_k_sk4", (ff.div_ceil(16), 1, 1), 128)
            } else if m <= 64 {
                ("eg2_gemm_geglu_q4_k_m16", (ff.div_ceil(16), m.div_ceil(32), 1), 32)
            } else {
                ("eg2_gemm_geglu_q4_k_m128", (ff.div_ceil(32), m.div_ceil(128), 1), 128)
            }),
            _ => None,
        };
        if let Some((name, groups, tg)) = spec {
            #[cfg(target_os = "linux")]
            {
                crate::kernels::ensure_disjoint(x_bf16, out_bf16, "eg2 geglu x/out")?;
                crate::kernels::ensure_disjoint(
                    &gate.t,
                    out_bf16,
                    "eg2 geglu gate/out",
                )?;
                crate::kernels::ensure_disjoint(&up.t, out_bf16, "eg2 geglu up/out")?;
            }
            let p = ctx.pipeline(name, SOURCE_GEMM, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &p,
                &[
                    x_bf16.binding(),
                    gate.t.binding(),
                    up.t.binding(),
                    out_bf16.binding(),
                ],
                &[
                    &u32_bytes(k),
                    &u32_bytes(ff),
                    &u32_bytes(m),
                    &u32_bytes(gate.row_bytes),
                ],
                Grid::Threadgroups { groups, threadgroup: (tg, 1, 1) },
            );
        }
    }

    proj_sets_i8(
        ctx,
        pass,
        x_f32,
        x_bf16,
        &[(gate, gate_scratch), (up, up_scratch)],
        m,
        i8_scratch,
    )?;
    pass.memory_barrier()?;
    geglu_bf16(ctx, pass, gate_scratch, up_scratch, out_bf16, out_f32, ff, m)
}

/// Fused PLE `gelu_tanh(inp_gate @ x) * inp_ple -> out_bf16` (and optional `out_f32`).
/// Uses fused GEMM on BF16/Q8_0/Q4_K with MU when `out_f32` is not required, else
/// projection + [`ple_gate_bf16`].
#[allow(clippy::too_many_arguments)]
pub fn ple_proj(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    inp_gate: &glm53::QWeight,
    x_f32: &Tensor,
    x_bf16: &Tensor,
    inp_ple: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    gate_scratch: &Tensor,
    m: usize,
) -> Result<()> {
    ple_proj_i8(
        ctx,
        pass,
        inp_gate,
        x_f32,
        x_bf16,
        inp_ple,
        out_bf16,
        out_f32,
        gate_scratch,
        m,
        None,
    )
}

/// Like [`ple_proj`], using the M5 pre-quantized zero-SMEM INT8 fused PLE
/// kernel when `i8_enabled(ctx)` and `i8_scratch` has enough capacity.
#[allow(clippy::too_many_arguments)]
pub fn ple_proj_i8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    inp_gate: &glm53::QWeight,
    x_f32: &Tensor,
    x_bf16: &Tensor,
    inp_ple: &Tensor,
    out_bf16: &Tensor,
    out_f32: Option<&Tensor>,
    gate_scratch: &Tensor,
    m: usize,
    i8_scratch: Option<&Tensor>,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    check_f32(&[x_f32, inp_ple], "eg2 ple x_f32/inp")?;
    check_bf16(&[x_bf16, out_bf16], "eg2 ple bf16")?;
    let ple = inp_gate.rows;
    let k = inp_gate.cols;
    ensure!(
        x_bf16.numel() >= m * k
            && inp_ple.numel() >= m * ple
            && out_bf16.numel() >= m * ple
    );

    if out_f32.is_none() && ctx.matrix_units() {
        if i8_enabled(ctx)
            && inp_gate.ty == GgmlType::Q8_0
            && k.is_multiple_of(32)
            && m > 64
            && let Some(sc) = i8_scratch
            && i8_scratch_bindings(sc, m, k, false).is_some()
        {
            let (aq_b, am_b) = dispatch_quant_i8_b(ctx, pass, x_bf16, sc, m, k)?;
            #[cfg(target_os = "linux")]
            {
                crate::kernels::ensure_disjoint(
                    sc,
                    out_bf16,
                    "eg2 i8 ple scratch/out",
                )?;
                crate::kernels::ensure_disjoint(
                    &inp_gate.t,
                    out_bf16,
                    "eg2 i8 ple w/out",
                )?;
                crate::kernels::ensure_disjoint(
                    inp_ple,
                    out_bf16,
                    "eg2 i8 ple inp/out",
                )?;
            }
            let p =
                ctx.pipeline("eg2_i8_ple_q8_0_m64", SOURCE_GEMM, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &p,
                &[
                    aq_b,
                    am_b,
                    inp_gate.t.binding(),
                    inp_ple.binding(),
                    out_bf16.binding(),
                ],
                &[
                    &u32_bytes(k),
                    &u32_bytes(ple),
                    &u32_bytes(m),
                    &u32_bytes(inp_gate.row_bytes),
                ],
                Grid::Threadgroups {
                    groups: (ple.div_ceil(64), m.div_ceil(64), 1),
                    threadgroup: (128, 1, 1),
                },
            );
        }

        let spec = match inp_gate.ty {
            GgmlType::Bf16 if k.is_multiple_of(64) => Some(if m <= 32 {
                ("eg2_gemm_ple_bf16_sk4", (ple.div_ceil(16), m.div_ceil(16), 1), 128)
            } else if m <= 64 {
                ("eg2_gemm_ple_bf16_m16", (ple.div_ceil(32), m.div_ceil(16), 1), 32)
            } else {
                ("eg2_gemm_ple_bf16_m64", (ple.div_ceil(64), m.div_ceil(64), 1), 128)
            }),
            GgmlType::Q8_0 if k.is_multiple_of(32) => Some(if m <= 32 {
                ("eg2_gemm_ple_q8_0_sk4", (ple.div_ceil(16), m.div_ceil(16), 1), 128)
            } else if m <= 64 || !k.is_multiple_of(64) {
                ("eg2_gemm_ple_q8_0_m16", (ple.div_ceil(32), m.div_ceil(16), 1), 32)
            } else {
                ("eg2_gemm_ple_q8_0_m128", (ple.div_ceil(64), m.div_ceil(128), 1), 128)
            }),
            GgmlType::Q4K if k.is_multiple_of(256) => Some(if m <= 32 {
                ("eg2_gemm_ple_q4_k_sk4", (ple.div_ceil(16), m.div_ceil(16), 1), 128)
            } else if m <= 64 {
                ("eg2_gemm_ple_q4_k_m64", (ple.div_ceil(64), m.div_ceil(64), 1), 128)
            } else {
                ("eg2_gemm_ple_q4_k_m128", (ple.div_ceil(64), m.div_ceil(128), 1), 128)
            }),
            _ => None,
        };
        if let Some((name, groups, tg)) = spec {
            #[cfg(target_os = "linux")]
            {
                crate::kernels::ensure_disjoint(x_bf16, out_bf16, "eg2 ple x/out")?;
                crate::kernels::ensure_disjoint(
                    &inp_gate.t,
                    out_bf16,
                    "eg2 ple w/out",
                )?;
                crate::kernels::ensure_disjoint(inp_ple, out_bf16, "eg2 ple inp/out")?;
            }
            let p = ctx.pipeline(name, SOURCE_GEMM, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &p,
                &[
                    x_bf16.binding(),
                    inp_gate.t.binding(),
                    inp_ple.binding(),
                    out_bf16.binding(),
                ],
                &[
                    &u32_bytes(k),
                    &u32_bytes(ple),
                    &u32_bytes(m),
                    &u32_bytes(inp_gate.row_bytes),
                ],
                Grid::Threadgroups { groups, threadgroup: (tg, 1, 1) },
            );
        }
    }

    proj_sets_i8(ctx, pass, x_f32, x_bf16, &[(inp_gate, gate_scratch)], m, i8_scratch)?;
    pass.memory_barrier()?;
    ple_gate_bf16(ctx, pass, gate_scratch, inp_ple, out_bf16, out_f32, ple, m)
}

/// Fused `per_layer_model_proj` + `inv_sqrt_h` + `per_layer_proj_norm` +
/// transpose into `[n_layer, m, 512]` F32 (eliminates `ple_raw` scratch and the
/// separate `ple_norm_transpose` pass). Returns `Ok(true)` if dispatched, or
/// `Ok(false)` when the caller should fall back to `proj_sets + ple_norm_transpose`.
#[allow(clippy::too_many_arguments)]
pub fn ple_model_proj(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &glm53::QWeight,
    x_bf16: &Tensor,
    norm_w: &Tensor,
    ple_out: &Tensor,
    n_layer: usize,
    ple_dim: usize,
    m: usize,
    inv_sqrt_h: f32,
    eps: f32,
) -> Result<bool> {
    if m == 0 || n_layer == 0 {
        return Ok(true);
    }
    if !ctx.matrix_units() || ple_dim != 512 || w.rows != n_layer * 512 {
        return Ok(false);
    }
    let name = match w.ty {
        GgmlType::Bf16 if w.cols.is_multiple_of(64) => "eg2_ple_model_proj_bf16",
        GgmlType::Q8_0 if w.cols.is_multiple_of(32) && m <= 64 => {
            "eg2_ple_model_proj_q8_0"
        }
        _ => return Ok(false),
    };
    check_bf16(&[x_bf16], "eg2 ple_mp x_bf16")?;
    check_f32(&[norm_w, ple_out], "eg2 ple_mp f32")?;
    ensure!(
        x_bf16.numel() >= m * w.cols
            && norm_w.numel() >= 512
            && ple_out.numel() >= n_layer * m * 512
    );
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint(x_bf16, ple_out, "eg2 ple_mp x/out")?;
        crate::kernels::ensure_disjoint(&w.t, ple_out, "eg2 ple_mp w/out")?;
        crate::kernels::ensure_disjoint(norm_w, ple_out, "eg2 ple_mp norm/out")?;
    }
    let p = ctx.pipeline(name, SOURCE_GEMM, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x_bf16.binding(), w.t.binding(), norm_w.binding(), ple_out.binding()],
        &[
            &u32_bytes(w.cols),
            &u32_bytes(m),
            &u32_bytes(w.row_bytes),
            &f32_bytes(inv_sqrt_h),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups {
            groups: (n_layer, m.div_ceil(16), 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    Ok(true)
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/embeddinggemma2.rs"]
mod tests;
