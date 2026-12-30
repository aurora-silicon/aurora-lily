//! Sink-free attention for Glimmer. The packed Q layout and tree masks
//! belong to this schedule. Linear runs can reuse the common split path.

use super::*;

/// Glimmer shares the 128-wide gated GQA kernels. Its shader variants
/// omit the implicit sink. An extent of zero disables relative bias.
fn gqa16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(target_os = "linux")
        && *ENABLED.get_or_init(|| {
            std::env::var_os("LILY_GLIMMER_GQA16").is_none_or(|v| v != "0")
                && std::env::var_os("LILY_G16_KERNELS").is_none_or(|v| v != "0")
        })
}

fn split_grid_gqa16(max_keys: usize) -> (usize, usize) {
    let min_chunk = if max_keys <= 4096 { 64 } else { 256 };
    let max_chunks = max_keys.div_ceil(min_chunk).clamp(1, ATTN_SPLIT_MAX_CHUNKS);
    aligned_split_grid::<64>(max_keys, max_chunks)
}

/// `u32` elements per verify row needed for pre-packed Ozaki `Q` tiles
/// (`2 KV heads * 512 uvec4 = 16 KB/row`).
pub(crate) const Q_PACK_U32_PER_ROW: usize = 2 * 512 * 4;

fn gqa16_max_r() -> usize {
    static MAX_R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_R.get_or_init(|| {
        match std::env::var("LILY_GLIMMER_GQA16_MAX_R").ok().as_deref() {
            Some("2") => 2,
            _ => 4,
        }
    })
}

/// Bytes per prefill row for pre-packed FP16 `Q` (`2 KV heads * 256 uvec4 = 8 KB/row`).
const PREFILL_Q_PACK_BYTES: usize = 2 * 256 * 16;

fn prefill_attn_r() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| match std::env::var("LILY_GLIMMER_PREFILL_R").ok().as_deref() {
        Some("0") | Some("1") => 1,
        _ => 4,
    })
}

/// Whether the 8x8 matrices of `glimmer_attn_m8.comp` do the attention. The result
/// of a row then depends on no other row of the pass.
pub(crate) fn small_matrices(ctx: &MetalContext) -> bool {
    cfg!(target_os = "linux")
        && !ctx.matrix_units()
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 128
        && ctx.max_workgroup_shared_memory() >= 17_408
}

/// Whether [`attention`] splits the keys of a prompt's rows, and so needs `partial`
/// for each of them. Both matrix paths reduce a prompt row in one group.
pub(crate) fn prompt_uses_partial(ctx: &MetalContext) -> bool {
    !ctx.matrix_units() && !small_matrices(ctx)
}

/// Keys of a decoded row to a group of `glimmer_attn_m8.comp`, and the most groups.
/// With all keys in one group, one row takes 1.21 ms a layer behind 32,768 tokens and
/// 4.78 behind 131,072, eight rows 2.20 and 8.70; so 0.35 and 1.24, 1.93 and 7.37
/// (G16G, 2026-12-28).
#[cfg(target_os = "linux")]
const SPAN: usize = 512;
#[cfg(target_os = "linux")]
const MOST: usize = 16;

/// Floats that [`attention_m8`] needs besides its output.
#[cfg(target_os = "linux")]
pub(crate) fn part_scratch(rows: usize, heads: usize) -> usize {
    rows * heads / 8 * MOST * 32 * 34
}

/// `inputs`: queries, keys, values, output, gate, the tree's paths, and scratch.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn attention_m8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kernel: &'static str,
    inputs: [&Tensor; 7],
    rows: usize,
    pos: usize,
    window: usize,
) -> Result<()> {
    const HEADS: usize = 32;
    let slots = inputs[1].shape()[0];
    let end = pos + rows;
    let keys = if window == 0 { end } else { end.min(window) };
    let (width, groups) = if kernel == "glimmer_attn_m8" {
        (32, 1)
    } else {
        ensure!(
            inputs[6].byte_len() >= 4 * part_scratch(rows, HEADS),
            "Glimmer attention scratch too small"
        );
        (128, (keys / SPAN).clamp(1, MOST))
    };
    let tree = kernel == "glimmer_attn_m8_tree";
    let params =
        [pos, rows, slots, window, HEADS / 8, 0, groups, SPAN, usize::from(tree)];
    let params = params.map(u32_bytes);
    let params: Vec<&[u8]> = params.iter().map(|p| p.as_slice()).collect();
    let run = |kernel, groups, width| {
        pass.dispatch_at(
            &ctx.pipeline(kernel, "", MslVersion::V3_1)?,
            &inputs.map(Tensor::binding),
            &params,
            Grid::Threadgroups {
                groups: (rows, HEADS / 8, groups),
                threadgroup: (width, 1, 1),
            },
        )
    };
    run(kernel, groups, width)?;
    if groups > 1 {
        pass.memory_barrier()?;
        run("glimmer_attn_m8_join", 1, 32)?;
    }
    Ok(())
}

/// `u32` elements per verify row for tree-masked Ozaki `Q` tiles
/// (`2 KV heads * 512 uvec4 = 16 KB/row`).
pub(crate) const TREE_Q_PACK_U32_PER_ROW: usize = 2 * 512 * 4;

/// Tree-masked global (`window == 0`) or local SWA (`window != 0`) attention
/// for 16-node SpecInfer verification (`glimmer_tree.comp`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_tree(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    gate: &Tensor,
    out: &Tensor,
    partial: &Tensor,
    q_pack: &Tensor,
    tree_depths: &Tensor,
    tree_masks: &Tensor,
    rows: usize,
    pos: usize,
    window: usize,
) -> Result<()> {
    let slots = k.shape()[0];
    ensure!((1..=16).contains(&rows), "glimmer_attention_tree rows={rows}");
    ensure!(
        if window == 0 { slots >= pos + rows } else { slots >= window + rows - 1 },
        "Glimmer tree cache too small"
    );
    ensure!(
        partial.numel() >= rows * 32 * ATTN_SPLIT_MAX_CHUNKS * 130,
        "Glimmer tree split scratch too small"
    );
    if small_matrices(ctx) && out.dtype() == DType::F32 {
        let inputs = [q, k, v, out, gate, tree_masks, partial];
        return attention_m8(
            ctx,
            pass,
            "glimmer_attn_m8_tree",
            inputs,
            rows,
            pos,
            window,
        );
    }
    if window == 0
        && out.dtype() == DType::F32
        && ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 256
        && gqa16_enabled()
    {
        ensure!(
            q_pack.numel() >= rows * TREE_Q_PACK_U32_PER_ROW,
            "Glimmer tree q_pack scratch too small"
        );
        let p_pack =
            ctx.pipeline("glimmer_attn_gqa16_tree_pack_q", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_pack,
            &[q.binding(), q_pack.binding()],
            &[&u32_bytes(rows)],
            Grid::Threadgroups { groups: (rows, 2, 1), threadgroup: (128, 1, 1) },
        )?;
        pass.level_barrier(&[q_pack])?;
        let max_keys = (pos + rows).max(1);
        let (chunks, chunk_keys) = split_grid_gqa16(max_keys);
        let p_split =
            ctx.pipeline("glimmer_attn_gqa16_tree_m4", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_split,
            &[
                q_pack.binding(),
                k.binding(),
                v.binding(),
                partial.binding(),
                out.binding(),
                gate.binding(),
                tree_masks.binding(),
            ],
            &[
                &u32_bytes(pos),
                &u32_bytes(chunks),
                &u32_bytes(chunk_keys),
                &u32_bytes(rows),
            ],
            Grid::Threadgroups {
                groups: (rows.div_ceil(4), 2, chunks),
                threadgroup: (256, 1, 1),
            },
        )?;
        if chunks == 1 {
            return Ok(());
        }
        pass.level_barrier(&[partial])?;
        dispatch_attn_combine::<false>(
            ctx,
            pass,
            partial,
            out,
            Some(gate),
            rows,
            32,
            chunks,
        )
    } else {
        let base_keys =
            if window != 0 { (pos + rows).min(window) } else { pos + rows }.max(1);
        let (base_chunks, mut chunk_keys) = split_grid(base_keys, 8 * rows);
        let max_span =
            if window == 0 { pos + rows } else { (pos + rows).min(window + rows - 1) }
                .max(1);
        let chunks = if max_span.div_ceil(chunk_keys) <= ATTN_SPLIT_MAX_CHUNKS {
            max_span.div_ceil(chunk_keys).max(base_chunks)
        } else {
            let (c, ck) = split_grid(max_span, 8 * rows);
            chunk_keys = ck;
            c
        };
        let p_split = ctx.pipeline("glimmer_attn_split_tree", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_split,
            &[
                q.binding(),
                k.binding(),
                v.binding(),
                partial.binding(),
                out.binding(),
                gate.binding(),
                tree_depths.binding(),
                tree_masks.binding(),
            ],
            &[
                &u32_bytes(pos),
                &u32_bytes(slots),
                &u32_bytes(window),
                &u32_bytes(chunks),
                &u32_bytes(chunk_keys),
            ],
            Grid::Threadgroups { groups: (chunks, 8, rows), threadgroup: (128, 1, 1) },
        )?;
        if chunks == 1 {
            return Ok(());
        }
        pass.level_barrier(&[partial])?;
        dispatch_attn_combine::<false>(
            ctx,
            pass,
            partial,
            out,
            Some(gate),
            rows,
            32,
            chunks,
        )
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    gate: &Tensor,
    out: &Tensor,
    partial: &Tensor,
    q_pack: &Tensor,
    rows: usize,
    pos: usize,
    window: usize,
    prompt: bool,
) -> Result<()> {
    let slots = k.shape()[0];
    ensure!(
        if window == 0 { slots >= pos + rows } else { slots >= window + rows - 1 },
        "Glimmer cache too small"
    );
    if small_matrices(ctx) && out.dtype() == DType::F32 {
        let kernel = if prompt { "glimmer_attn_m8" } else { "glimmer_attn_m8_few" };
        let inputs = [q, k, v, out, gate, gate, partial];
        return attention_m8(ctx, pass, kernel, inputs, rows, pos, window);
    }
    if prompt && ctx.matrix_units() {
        let prefill_r = prefill_attn_r();
        if window == 0
            && out.dtype() == DType::F32
            && ctx.matrix_units()
            && ctx.max_workgroup_invocations() >= 256
            && prefill_r >= 4
            && rows >= 4
            && partial.byte_len() >= rows * PREFILL_Q_PACK_BYTES
        {
            let p_pack =
                ctx.pipeline("glimmer_attn_mu_pack_q", "", MslVersion::V3_1)?;
            pass.dispatch_at(
                &p_pack,
                &[q.binding(), partial.binding()],
                &[&u32_bytes(rows)],
                Grid::Threadgroups { groups: (rows, 2, 1), threadgroup: (128, 1, 1) },
            )?;
            pass.level_barrier(&[partial])?;
            let p_attn = ctx.pipeline("glimmer_attn_mu_r4", "", MslVersion::V3_1)?;
            return pass.dispatch_at(
                &p_attn,
                &[
                    partial.binding(),
                    k.binding(),
                    v.binding(),
                    out.binding(),
                    gate.binding(),
                ],
                &[&u32_bytes(pos), &u32_bytes(rows)],
                Grid::Threadgroups {
                    groups: (rows.div_ceil(4), 2, 1),
                    threadgroup: (256, 1, 1),
                },
            );
        }
        attention_mu_inner::<false>(
            ctx,
            pass,
            q,
            k,
            v,
            q,
            q,
            out,
            Some(gate),
            None,
            None,
            rows,
            32,
            2,
            pos,
            slots,
            window != 0,
            window,
            0,
            0.,
            0,
            0.,
        )
    } else if window == 0
        && out.dtype() == DType::F32
        && ctx.matrix_units()
        && gqa16_enabled()
    {
        ensure!(
            partial.numel() >= rows * 32 * ATTN_SPLIT_MAX_CHUNKS * 130,
            "Glimmer split scratch too small"
        );
        ensure!(
            q_pack.numel() >= rows * Q_PACK_U32_PER_ROW,
            "Glimmer q_pack scratch too small"
        );
        let max_r =
            if ctx.max_workgroup_invocations() >= 256 { gqa16_max_r() } else { 2 };
        let (kernel, tile_r, tg) = if rows == 1 {
            ("glimmer_attn_gqa16_mu_m1", 1usize, 128usize)
        } else if max_r >= 4 && (rows.is_multiple_of(4) || rows % 4 == 3) {
            ("glimmer_attn_gqa16_mu_m4", 4usize, 256usize)
        } else {
            ("glimmer_attn_gqa16_mu_m2", 2usize, 128usize)
        };
        let p_pack = ctx.pipeline("glimmer_attn_gqa16_pack_q", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_pack,
            &[q.binding(), q_pack.binding()],
            &[&u32_bytes(rows)],
            Grid::Threadgroups { groups: (rows, 2, 1), threadgroup: (128, 1, 1) },
        )?;
        pass.level_barrier(&[q_pack])?;
        let tiles = rows.div_ceil(tile_r);
        let max_keys = (pos + rows).max(1);
        let (chunks, chunk_keys) = split_grid_gqa16(max_keys);
        let p_split = ctx.pipeline(kernel, "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &p_split,
            &[
                q_pack.binding(),
                k.binding(),
                v.binding(),
                partial.binding(),
                out.binding(),
                gate.binding(),
            ],
            &[
                &u32_bytes(pos),
                &u32_bytes(chunks),
                &u32_bytes(chunk_keys),
                &u32_bytes(rows),
            ],
            Grid::Threadgroups { groups: (tiles, 2, chunks), threadgroup: (tg, 1, 1) },
        )?;
        if chunks == 1 {
            return Ok(());
        }
        pass.level_barrier(&[partial])?;
        dispatch_attn_combine::<false>(
            ctx,
            pass,
            partial,
            out,
            Some(gate),
            rows,
            32,
            chunks,
        )
    } else {
        ensure!(
            partial.numel() >= rows * 32 * ATTN_SPLIT_MAX_CHUNKS * 130,
            "Glimmer split scratch too small"
        );
        attention_split_inner::<false>(
            None,
            ctx,
            pass,
            q,
            k,
            v,
            q,
            q,
            partial,
            out,
            Some(gate),
            None,
            None,
            rows,
            32,
            2,
            pos,
            slots,
            window != 0,
            window,
            0,
            0.,
            0,
            0.,
        )
    }
}

/// When verifying independent Glimmer requests, each row must reduce the
/// same groups of keys it would have summed during ordinary batch decode.
pub(crate) fn run_width(
    pos: usize,
    rows: usize,
    window: usize,
    matrix_units: bool,
) -> usize {
    if window == 0 && matrix_units && gqa16_enabled() {
        let plan = split_grid_gqa16(pos + rows);
        return if (1..=rows).all(|n| split_grid_gqa16(pos + n) == plan) {
            rows
        } else {
            1
        };
    }
    let groups = 32 / choose_g_step_max(32, 2, 4);
    let keys = |n: usize| if window == 0 { pos + n } else { (pos + n).min(window) };
    let plan = split_grid(keys(rows), groups * rows);
    if (1..=rows).all(|n| split_grid(keys(n), groups) == plan) { rows } else { 1 }
}
