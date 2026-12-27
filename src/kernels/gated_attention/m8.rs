//! Split attention on 8x8x8 FP16 cooperative matrices. Check the device
//! limits before allocating scratch or selecting a split variant.

use super::*;

/// Workgroup threads of the 8x8x8 FP16 cooperative-matrix attention kernels
/// (`vulkan/inkling2_attn_m8.comp`).
pub(crate) const ATTN_M8_THREADS: usize = 128;
/// Exact workgroup shared-memory footprint (bytes) of `inkling2_attn_m8[_split]_rel_f32`:
/// `q_tile` (4096) + `kv_tile` (4096) + `s_tile` (4096) + `p_tile` (2048)
/// + `r_tile` (1024) + `row_max`/`row_sum`/`row_alpha`/`row_sink` (256) = 15616 B.
pub(crate) const ATTN_M8_SHARED_BYTES: usize = 15_616;

/// Pure capability and limits gate for the 8x8x8 FP16 cooperative-matrix
/// split-K FlashAttention kernels (`vulkan/inkling2_attn_m8.comp`).
pub(crate) fn attention_m8_split_eligible(
    matrix_units: bool,
    matrix8_f16: bool,
    max_workgroup_invocations: usize,
    max_workgroup_shared_memory: usize,
) -> bool {
    !matrix_units
        && matrix8_f16
        && max_workgroup_invocations >= ATTN_M8_THREADS
        && max_workgroup_shared_memory >= ATTN_M8_SHARED_BYTES
}

/// Whether this device runs the 8x8x8 FP16 cooperative-matrix split-K
/// FlashAttention kernels (`inkling2_attn_m8_split` / `inkling2_attn_m8_split_rel_f32`).
pub fn attention_m8_split_supported(ctx: &MetalContext) -> bool {
    cfg!(target_os = "linux")
        && attention_m8_split_eligible(
            ctx.matrix_units(),
            ctx.matrix8_f16(),
            ctx.max_workgroup_invocations(),
            ctx.max_workgroup_shared_memory(),
        )
}

/// 8x8x8 cooperative-matrix Split-K FlashAttention (`inkling2_attn_m8_split[_rel_f32]` +
/// `inkling2_attn_combine`, `head_dim = 128`) for decode and small-batch verify on GPUs
/// without 16x16 matrix units.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_m8_split_inner(
    deferred: Option<&mut usize>,
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rel_fused: Option<(&Tensor, &QWeight, Option<&Tensor>, f32)>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: Param<'_>,
    max_pos: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    ensure!(
        attention_m8_split_supported(ctx),
        "inkling2_attn_m8_split requires 8x8x8 FP16 cooperative matrices, >= 128 threads, and >= 15616 B shared memory"
    );
    ensure!(
        !is_swa || slots >= 64,
        "inkling2_attn_m8_split requires slots >= 64 for SWA"
    );
    ensure!(
        n_head.is_multiple_of(n_head_kv),
        "inkling2_attn_m8_split H={n_head} kvh={n_head_kv}"
    );
    let bk64 = rel_fused.is_some();
    if !is_swa
        && rows > 1
        && let Param::U32(p0_u32) = pos0
    {
        let p0 = p0_u32 as usize;
        let key0 = attn_mu_split_global_key(p0, bk64);
        if key0 != attn_mu_split_global_key(p0 + rows - 1, bk64) {
            let split_r = (1..rows)
                .find(|&r| attn_mu_split_global_key(p0 + r, bk64) != key0)
                .unwrap_or(rows);
            if split_r < rows {
                let hd = 128usize;
                let r1 = split_r;
                let r2 = rows - split_r;
                let q1 = q.view(0, &[r1, n_head * hd])?;
                let q2 = q.view(r1 * n_head * hd, &[r2, n_head * hd])?;
                let s1 = sinks.view(0, &[r1, n_head])?;
                let s2 = sinks.view(r1 * n_head, &[r2, n_head])?;
                let o1 = out.view(0, &[r1, n_head * hd])?;
                let o2 = out.view(r1 * n_head * hd, &[r2, n_head * hd])?;
                let g1 = gate.map(|g| g.view(0, &[r1, n_head * hd])).transpose()?;
                let g2 = gate
                    .map(|g| g.view(r1 * n_head * hd, &[r2, n_head * hd]))
                    .transpose()?;
                if let Some((rp, rb, rc, thr)) = rel_fused {
                    let rp1 = rp.view(0, &[r1, n_head * 16])?;
                    let rp2 = rp.view(r1 * n_head * 16, &[r2, n_head * 16])?;
                    attention_m8_split_inner(
                        None,
                        ctx,
                        pass,
                        &q1,
                        k_cache,
                        v_cache,
                        &rp1,
                        &s1,
                        partial,
                        &o1,
                        g1.as_ref(),
                        q_clip,
                        Some((&rp1, rb, rc, thr)),
                        r1,
                        n_head,
                        n_head_kv,
                        Param::U32(p0 as u32),
                        p0,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    )?;
                    pass.memory_barrier()?;
                    return attention_m8_split_inner(
                        None,
                        ctx,
                        pass,
                        &q2,
                        k_cache,
                        v_cache,
                        &rp2,
                        &s2,
                        partial,
                        &o2,
                        g2.as_ref(),
                        q_clip,
                        Some((&rp2, rb, rc, thr)),
                        r2,
                        n_head,
                        n_head_kv,
                        Param::U32((p0 + r1) as u32),
                        p0 + r1,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    );
                } else {
                    let rt1 = rel_table.view(0, &[r1, n_head * extent])?;
                    let rt2 =
                        rel_table.view(r1 * n_head * extent, &[r2, n_head * extent])?;
                    attention_m8_split_inner(
                        None,
                        ctx,
                        pass,
                        &q1,
                        k_cache,
                        v_cache,
                        &rt1,
                        &s1,
                        partial,
                        &o1,
                        g1.as_ref(),
                        q_clip,
                        None,
                        r1,
                        n_head,
                        n_head_kv,
                        Param::U32(p0 as u32),
                        p0,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    )?;
                    pass.memory_barrier()?;
                    return attention_m8_split_inner(
                        None,
                        ctx,
                        pass,
                        &q2,
                        k_cache,
                        v_cache,
                        &rt2,
                        &s2,
                        partial,
                        &o2,
                        g2.as_ref(),
                        q_clip,
                        None,
                        r2,
                        n_head,
                        n_head_kv,
                        Param::U32((p0 + r1) as u32),
                        p0 + r1,
                        slots,
                        is_swa,
                        window,
                        extent,
                        qk_clip,
                        log_floor,
                        log_alpha,
                    );
                }
            }
        }
    }
    let g = n_head / n_head_kv;
    let q_tiles = (rows * g).div_ceil(16);
    let (chunks, chunk_keys) =
        attn_mu_split_grid_ex(max_pos, rows, is_swa, window, bk64);
    if chunk_keys == 0 {
        let pos_u = match pos0 {
            Param::U32(v) => v as usize,
            _ => max_pos,
        };
        return attention_m8_inner(
            ctx, pass, q, k_cache, v_cache, rel_table, sinks, out, gate, q_clip,
            rel_fused, rows, n_head, n_head_kv, pos_u, slots, is_swa, window, extent,
            qk_clip, log_floor, log_alpha,
        );
    }
    let (kname, r_proj, rel_bias_t, rel_clip_t, rel_ty, rel_clip_thr) = match rel_fused
    {
        Some((rp, rb, rc, thr)) => {
            ensure!(
                rb.ty == GgmlType::F32,
                "attention_m8_split fused rel_bias requires F32, got {:?}",
                rb.ty
            );
            let kname = if rows * g <= 8 {
                if chunk_keys == 64 {
                    "inkling2_attn_m8_bq8_split_bk64_1_rel_f32"
                } else {
                    "inkling2_attn_m8_bq8_split_rel_f32"
                }
            } else if chunk_keys == 64 {
                "inkling2_attn_m8_split_bk64_1_rel_f32"
            } else {
                "inkling2_attn_m8_split_rel_f32"
            };
            (
                kname,
                rp,
                &rb.t,
                rc.unwrap_or(rp),
                0u32,
                if rc.is_some() { thr } else { 0.0 },
            )
        }
        None => {
            ("inkling2_attn_m8_split", rel_table, rel_table, rel_table, 3u32, 0.0f32)
        }
    };
    let format = kv_cache_format(k_cache, v_cache, n_head_kv)?;
    let p_split = ctx.pipeline(kv_kernel(kname, format)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_split,
        &[
            q.binding(),
            k_cache.binding(),
            v_cache.binding(),
            rel_table.binding(),
            sinks.binding(),
            partial.binding(),
            q_clip.unwrap_or(q).binding(),
            r_proj.binding(),
            rel_bias_t.binding(),
            rel_clip_t.binding(),
        ],
        &[
            Param::U32(n_head as u32),
            Param::U32(n_head_kv as u32),
            pos0,
            Param::U32(slots as u32),
            Param::U32(u32::from(is_swa)),
            Param::U32(window as u32),
            Param::U32(extent as u32),
            Param::U32(rows as u32),
            Param::U32(u32::from(q_clip.is_some())),
            Param::F32(qk_clip),
            Param::U32(log_floor as u32),
            Param::F32(log_alpha),
            Param::U32(chunks as u32),
            Param::U32(chunk_keys as u32),
            Param::U32(rel_ty),
            Param::F32(rel_clip_thr),
        ],
        Grid::Threadgroups {
            groups: (q_tiles, n_head_kv, chunks),
            threadgroup: (ATTN_M8_THREADS, 1, 1),
        },
    )?;
    if let Some(count) = deferred {
        *count = chunks;
        return Ok(());
    }
    pass.level_barrier(&[partial])?;
    dispatch_attn_combine::<true>(ctx, pass, partial, out, gate, rows, n_head, chunks)
}

#[allow(clippy::too_many_arguments)]
pub fn attention_m8_split(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    rel_table: &Tensor,
    sinks: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_m8_split_inner(
        None,
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        rel_table,
        sinks,
        partial,
        out,
        gate,
        q_clip,
        None,
        rows,
        n_head,
        n_head_kv,
        Param::U32(pos0 as u32),
        pos0,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        log_floor,
        log_alpha,
    )
}

/// [`attention_m8_split`] with fused `D == 16` relative-position bias (`r_proj`, `rel_bias`,
/// `rel_clip`, `rel_clip_thr`) computed on the fly — skips `inkling2_rel_bias`.
#[allow(clippy::too_many_arguments)]
pub fn attention_m8_split_rel(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    r_proj: &Tensor,
    rel_bias: &QWeight,
    rel_clip: Option<&Tensor>,
    sinks: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip_thr: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_m8_split_rel_dyn(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        r_proj,
        rel_bias,
        rel_clip,
        sinks,
        partial,
        out,
        gate,
        q_clip,
        rows,
        n_head,
        n_head_kv,
        Param::U32(pos0 as u32),
        pos0,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        rel_clip_thr,
        log_floor,
        log_alpha,
    )
}

/// Dynamic-`pos0` variant of [`attention_m8_split_rel`] for pre-encoded verify passes.
#[allow(clippy::too_many_arguments)]
pub fn attention_m8_split_rel_dyn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    r_proj: &Tensor,
    rel_bias: &QWeight,
    rel_clip: Option<&Tensor>,
    sinks: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    gate: Option<&Tensor>,
    q_clip: Option<&Tensor>,
    rows: usize,
    n_head: usize,
    n_head_kv: usize,
    pos0: Param<'_>,
    max_pos: usize,
    slots: usize,
    is_swa: bool,
    window: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip_thr: f32,
    log_floor: usize,
    log_alpha: f32,
) -> Result<()> {
    attention_m8_split_inner(
        None,
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        r_proj,
        sinks,
        partial,
        out,
        gate,
        q_clip,
        Some((r_proj, rel_bias, rel_clip, rel_clip_thr)),
        rows,
        n_head,
        n_head_kv,
        pos0,
        max_pos,
        slots,
        is_swa,
        window,
        extent,
        qk_clip,
        log_floor,
        log_alpha,
    )
}
