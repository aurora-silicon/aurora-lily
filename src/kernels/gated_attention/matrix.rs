//! Matrix-unit split attention. Verification and decode must agree on
//! the grid so that each query sees the same reduction order.

use super::*;

/// Split-K grid `(chunks, chunk_keys)` for [`attention_mu_split_inner`].
/// Returns `(1, 0)` when the non-split kernel should run.
pub fn attn_mu_split_grid(
    pos0: usize,
    rows: usize,
    is_swa: bool,
    window: usize,
) -> (usize, usize) {
    attn_mu_split_grid_ex(pos0, rows, is_swa, window, false)
}

/// Per-token global attention reduction key `(chunk_keys, use_s32_combine)` as a pure
/// function of a single token position `pos`, independent of verify batch size `rows`.
/// `chunk_keys == 0` means the non-split kernel runs (`bk64 == false` and short context);
/// `use_s32_combine` tracks the `chunks <= 32` combine kernel threshold (`16,383 -> 16,384`).
pub fn attn_mu_split_global_key(pos: usize, bk64: bool) -> (usize, bool) {
    let n = pos + 1;
    if bk64 && n <= 2048 {
        return (64, true);
    }
    if !bk64 && n <= 128 {
        return (0, true);
    }
    let min_chunk = if n <= 2048 {
        128
    } else if n <= 8192 {
        256
    } else {
        512
    };
    let ck = n.div_ceil(ATTN_SPLIT_MAX_CHUNKS).max(min_chunk).next_multiple_of(128);
    let chunks = n.div_ceil(ck).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    if !bk64 && chunks == 1 { (0, true) } else { (ck, chunks <= 32) }
}

/// Split-K grid `(chunks, chunk_keys)` for [`attention_mu_split_inner`], using
/// single-tile `BK = 64` chunks aligned to 64-key boundaries when `bk64` is true
/// so `decode(1)` and `verify(m)` compute bit-identical per-token attention.
pub fn attn_mu_split_grid_ex(
    pos0: usize,
    rows: usize,
    is_swa: bool,
    window: usize,
    bk64: bool,
) -> (usize, usize) {
    if !is_swa {
        let last_pos = pos0 + rows.saturating_sub(1);
        let (ck, _) = attn_mu_split_global_key(last_pos, bk64);
        if ck == 0 {
            return (1, 0);
        }
        let chunks = (last_pos + 1).div_ceil(ck).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
        return (chunks, ck);
    }
    if bk64 {
        // SWA aligns `base_k` down to a 64-key boundary; include +63 slack when `pos0 >= window`
        // so both static and dynamic-pos VerifyAhead grids cover every active 64-key bucket.
        let max_keys = if pos0 + 1 > window {
            (window + rows.saturating_sub(1) + 63).min(pos0 + rows).max(1)
        } else {
            (pos0 + rows).max(1)
        };
        if max_keys <= 2048 {
            let chunks = max_keys.div_ceil(64).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
            return (chunks, 64);
        }
    }
    let base_k = (pos0 + 1).saturating_sub(window);
    let max_keys = (pos0 + rows).saturating_sub(base_k).max(1);
    if max_keys <= 128 {
        return (1, 0);
    }
    let (align, min_chunk) = if max_keys <= 2048 {
        (128, 128)
    } else if max_keys <= 8192 {
        (128, 256)
    } else {
        (128, 512)
    };
    let chunk_keys =
        max_keys.div_ceil(ATTN_SPLIT_MAX_CHUNKS).max(min_chunk).next_multiple_of(align);
    let chunks = max_keys.div_ceil(chunk_keys).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    if chunks == 1 { (1, 0) } else { (chunks, chunk_keys) }
}

/// Matrix-unit Split-K FlashAttention (`inkling2_attn_mu_split` + `inkling2_attn_combine`,
/// `head_dim = 128`) for decode and small-batch verify (`rows >= 1`). Packs `rows * G` query heads
/// into `BQ = 16` cooperative-matrix tiles and splits keys across the grid Z dimension.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_mu_split_inner(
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
    ensure!(ctx.matrix_units(), "inkling2_attn_mu_split requires matrix units");
    ensure_f16_kv("inkling2_attn_mu_split", k_cache, v_cache)?;
    ensure!(
        !is_swa || slots >= 128,
        "inkling2_attn_mu_split requires slots >= 128 for SWA"
    );
    ensure!(
        n_head.is_multiple_of(n_head_kv),
        "inkling2_attn_mu_split H={n_head} kvh={n_head_kv}"
    );
    let bk64 = rel_fused.is_some();
    // If a global verify batch straddles a per-token reduction boundary (e.g. the
    // 2,048-key BK64 -> BK128 cutoff, 8,192-key chunk step, or 16,384-key 32->33 chunk
    // combine kernel switch), split the batch at the cutoff so every token uses the
    // exact same tile, chunk, and combine kernel as `decode(1)`.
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
                    attention_mu_split_inner(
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
                    return attention_mu_split_inner(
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
                    attention_mu_split_inner(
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
                    return attention_mu_split_inner(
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
        return attention_mu_inner::<true>(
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
                "attention_mu_split fused rel_bias requires F32, got {:?}",
                rb.ty
            );
            let kname = if chunk_keys == 64 {
                "inkling2_attn_mu_split_bk64_1_rel_f32"
            } else {
                "inkling2_attn_mu_split_rel_f32"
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
            ("inkling2_attn_mu_split", rel_table, rel_table, rel_table, 3u32, 0.0f32)
        }
    };
    let p_split = ctx.pipeline(kname, SOURCE, MslVersion::V3_1)?;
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
            threadgroup: (128, 1, 1),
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
pub fn attention_mu_split(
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
    attention_mu_split_inner(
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

/// [`attention_mu_split`] with fused `D == 16` relative-position bias (`r_proj`, `rel_bias`,
/// `rel_clip`, `rel_clip_thr`) computed on the fly in L1 cache — skips `inkling2_rel_bias`!
#[allow(clippy::too_many_arguments)]
pub fn attention_mu_split_rel(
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
    attention_mu_split_rel_dyn(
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

/// Dynamic-`pos0` variant of [`attention_mu_split_rel`] for pre-encoded verify passes.
#[allow(clippy::too_many_arguments)]
pub fn attention_mu_split_rel_dyn(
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
    attention_mu_split_inner(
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
