//! DFlash2 parallel block-diffusion speculative drafter GPU kernels
//! (`vulkan/dflash2.comp`, `vulkan/dflash2_gemm.comp`).
//!
//! Covers auxiliary target-feature packing, GPU-side anchor+mask block ID
//! filling, grouped causal dynamic depthwise convolutions, sliding-ring KV
//! scatter with per-head RMSNorm and NeoX RoPE, split-K sliding-window +
//! causal-block GQA attention (`head_dim = 128`), exact two-phase row-wise
//! top-K selection (`K <= 16`), and the rank-256 bilinear candidate path
//! selector (both greedy and exact Leviathan–Chen sampled walks).

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::glm53::{QWeight, QWeightLayout};
use crate::kernels::sample::{DraftDists, SAMPLE_K_CAP};
use crate::kernels::{Arg, Pos, Rope};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// Maximum vocabulary elements scanned per workgroup in [`topk16_f32`] phase 1.
pub const TOPK_CHUNK: usize = 2048;

/// Number of phase-1 workgroups required for a vocabulary of `vocab` tokens.
pub fn topk_part_wgs(vocab: usize) -> usize {
    vocab.div_ceil(TOPK_CHUNK).max(1)
}

/// Maximum split-K chunks for [`attn_bf16`] given a sliding window.
pub const ATTN_SPLIT_CHUNKS: usize = 16;

/// Stride in F32 elements per `(row, head, chunk)` partial in [`attn_bf16`]:
/// 128 accumulator floats + `(m_max, l_sum)` + 2 pad floats for 16-byte
/// `F32x4` alignment on every chunk.
pub const ATTN_PARTIAL_STRIDE: usize = 132;

/// Number of `u32` words in one [`DFlash2AttnLaneDesc`] (16 words = 64 bytes).
pub const ATTN_LANE_DESC_U32S: usize = 16;

/// GPU-readable per-lane descriptor for batched DFlash2 QK-norm/RoPE and
/// split-K ring-KV attention (`dflash2_qk_norm_rope_batched_bf16`,
/// `dflash2_attn_split_batched_bf16`, `dflash2_attn_combine_batched_bf16`).
///
/// Exact 64-byte layout read by `src/kernels/vulkan/dflash2.comp`:
/// - `0..2`: `k_ring` 64-bit GPU device address (`lo`, `hi`)
/// - `2..4`: `v_ring` 64-bit GPU device address (`lo`, `hi`)
/// - `4`: `base_pos` (token position of row 0 in this lane's draft block)
/// - `5`: `rope_delta` (signed `i32` rotary position delta)
/// - `6`: `ring_slots` (physical capacity of this lane's KV ring for the layer)
/// - `7`: `window` (sliding-window key limit for the layer)
/// - `8`: `row_offset` (starting row in stacked `q`/`k`/`v`/`attn_out`)
/// - `9`: `row_count` (`M_lane`, active draft rows; `0` = inactive/empty lane)
/// - `10`: `chunks` (per-lane split-K chunk count in `1..=32`, or `0` if inactive)
/// - `11`: `partial_offset` (starting `f32` element index in shared `partial`)
/// - `12..16`: zero padding to 64-byte cache-line stride
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct DFlash2AttnLaneDesc {
    pub k_ring_lo: u32,
    pub k_ring_hi: u32,
    pub v_ring_lo: u32,
    pub v_ring_hi: u32,
    pub base_pos: u32,
    pub rope_delta: i32,
    pub ring_slots: u32,
    pub window: u32,
    pub row_offset: u32,
    pub row_count: u32,
    pub chunks: u32,
    pub partial_offset: u32,
    pub _pad: [u32; 4],
}

const _: () =
    assert!(std::mem::size_of::<DFlash2AttnLaneDesc>() == ATTN_LANE_DESC_U32S * 4);

impl DFlash2AttnLaneDesc {
    /// Builds an inactive (empty) lane descriptor (`row_count = 0, chunks = 0`).
    pub const fn inactive() -> Self {
        Self {
            k_ring_lo: 0,
            k_ring_hi: 0,
            v_ring_lo: 0,
            v_ring_hi: 0,
            base_pos: 0,
            rope_delta: 0,
            ring_slots: 0,
            window: 0,
            row_offset: 0,
            row_count: 0,
            chunks: 0,
            partial_offset: 0,
            _pad: [0; 4],
        }
    }

    /// Builds a validated active lane descriptor for one layer of one session.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        k_ring: &Tensor,
        v_ring: &Tensor,
        base_pos: usize,
        rope_delta: i64,
        ring_slots: usize,
        window: usize,
        row_offset: usize,
        row_count: usize,
        chunks: usize,
        partial_offset: usize,
        nkv: usize,
    ) -> Result<Self> {
        if row_count == 0 {
            return Ok(Self::inactive());
        }
        ensure!(
            k_ring.dtype() == DType::BF16 && v_ring.dtype() == DType::BF16,
            "DFlash2AttnLaneDesc expects BF16 KV rings"
        );
        ensure!(
            ring_slots > 0 && ring_slots >= window,
            "DFlash2AttnLaneDesc invalid ring_slots={ring_slots} window={window}"
        );
        ensure!(
            (1..=32).contains(&chunks),
            "DFlash2AttnLaneDesc chunks={chunks} outside 1..=32"
        );
        ensure!(
            k_ring.numel() >= ring_slots * nkv * 128
                && v_ring.numel() >= ring_slots * nkv * 128,
            "DFlash2AttnLaneDesc KV ring too small for ring_slots={ring_slots} nkv={nkv}"
        );
        ensure!(
            partial_offset.is_multiple_of(4),
            "DFlash2AttnLaneDesc partial_offset={partial_offset} must be 16-byte aligned (multiple of 4 f32)"
        );
        let (k_buf, k_off) = k_ring.binding();
        let (v_buf, v_off) = v_ring.binding();
        let k_addr = k_buf.address() + k_off as u64;
        let v_addr = v_buf.address() + v_off as u64;
        ensure!(
            k_addr.is_multiple_of(4) && v_addr.is_multiple_of(4),
            "DFlash2AttnLaneDesc KV ring addresses must be 4-byte aligned"
        );
        Ok(Self {
            k_ring_lo: k_addr as u32,
            k_ring_hi: (k_addr >> 32) as u32,
            v_ring_lo: v_addr as u32,
            v_ring_hi: (v_addr >> 32) as u32,
            base_pos: u32::try_from(base_pos)?,
            rope_delta: Rope::delta_i32(rope_delta)?,
            ring_slots: u32::try_from(ring_slots)?,
            window: u32::try_from(window)?,
            row_offset: u32::try_from(row_offset)?,
            row_count: u32::try_from(row_count)?,
            chunks: u32::try_from(chunks)?,
            partial_offset: u32::try_from(partial_offset)?,
            _pad: [0; 4],
        })
    }
}

/// Packs `dst_rows` rows of `src` (`BF16 [src_rows, H]`, starting at
/// `src_row_offset`) into slice `tap_idx` of `dst` (`BF16 [dst_rows, K * H]`).
#[allow(clippy::too_many_arguments)]
pub fn pack_aux_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    h: usize,
    k_taps: usize,
    tap_idx: usize,
    src_row_offset: usize,
    dst_rows: usize,
) -> Result<()> {
    ensure!(
        src.dtype() == DType::BF16 && dst.dtype() == DType::BF16,
        "pack_aux_bf16 expects BF16 tensors"
    );
    ensure!(h > 0 && h.is_multiple_of(2), "pack_aux_bf16 requires even H={h}");
    ensure!(tap_idx < k_taps, "tap_idx {tap_idx} >= k_taps {k_taps}");
    ensure!(dst_rows > 0, "pack_aux_bf16 requires dst_rows > 0");
    ensure!(
        src.numel() >= (src_row_offset + dst_rows) * h,
        "pack_aux_bf16 src too small"
    );
    ensure!(dst.numel() >= dst_rows * k_taps * h, "pack_aux_bf16 dst too small");
    let half_h = h / 2;
    let p = ctx.pipeline("dflash2_pack_aux_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[src.binding(), dst.binding()],
        &[
            Param::U32(half_h as u32),
            Param::U32(k_taps as u32),
            Param::U32(tap_idx as u32),
            Param::U32(src_row_offset as u32),
            Param::U32(dst_rows as u32),
        ],
        Grid::Threads {
            grid: (half_h, dst_rows, 1),
            threadgroup: (256.min(half_h), 1, 1),
        },
    )
}

/// Contracts a BF16 multi-stream hyper-connection tensor `src`
/// (`BF16 [src_rows, g, h]`) by averaging across its `g` streams and packs
/// `dst_rows` starting at `src_row_offset` into slice `tap_idx` of `dst`
/// (`BF16 [dst_rows, k_taps * h]`).
#[allow(clippy::too_many_arguments)]
pub fn pack_aux_hc_mean_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    h: usize,
    g: usize,
    k_taps: usize,
    tap_idx: usize,
    src_row_offset: usize,
    dst_rows: usize,
) -> Result<()> {
    ensure!(
        src.dtype() == DType::BF16 && dst.dtype() == DType::BF16,
        "pack_aux_hc_mean_bf16 expects BF16 tensors"
    );
    ensure!(h > 0 && g > 0, "pack_aux_hc_mean_bf16 requires h > 0, g > 0");
    ensure!(tap_idx < k_taps, "tap_idx {tap_idx} >= k_taps {k_taps}");
    ensure!(dst_rows > 0, "pack_aux_hc_mean_bf16 requires dst_rows > 0");
    ensure!(
        src.numel() >= (src_row_offset + dst_rows) * g * h,
        "pack_aux_hc_mean_bf16 src too small"
    );
    ensure!(
        dst.numel() >= dst_rows * k_taps * h,
        "pack_aux_hc_mean_bf16 dst too small"
    );
    let p = ctx.pipeline("dflash2_pack_aux_hc_mean_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[src.binding(), dst.binding()],
        &[
            Param::U32(h as u32),
            Param::U32(g as u32),
            Param::U32(k_taps as u32),
            Param::U32(tap_idx as u32),
            Param::U32(src_row_offset as u32),
            Param::U32(dst_rows as u32),
        ],
        Grid::Threads { grid: (h, dst_rows, 1), threadgroup: (256.min(h), 1, 1) },
    )
}

/// Contracts an F32 multi-stream hyper-connection tensor `src`
/// (`F32 [src_rows, g, h]`) by averaging across its `g` streams and packs
/// `dst_rows` starting at `src_row_offset` as BF16 into slice `tap_idx` of
/// `dst` (`BF16 [dst_rows, k_taps * h]`).
#[allow(clippy::too_many_arguments)]
pub fn pack_aux_hc_mean_f32_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    h: usize,
    g: usize,
    k_taps: usize,
    tap_idx: usize,
    src_row_offset: usize,
    dst_rows: usize,
) -> Result<()> {
    ensure!(
        src.dtype() == DType::F32 && dst.dtype() == DType::BF16,
        "pack_aux_hc_mean_f32_bf16 expects F32 src and BF16 dst"
    );
    ensure!(h > 0 && g > 0, "pack_aux_hc_mean_f32_bf16 requires h > 0, g > 0");
    ensure!(tap_idx < k_taps, "tap_idx {tap_idx} >= k_taps {k_taps}");
    ensure!(dst_rows > 0, "pack_aux_hc_mean_f32_bf16 requires dst_rows > 0");
    ensure!(
        src.numel() >= (src_row_offset + dst_rows) * g * h,
        "pack_aux_hc_mean_f32_bf16 src too small"
    );
    ensure!(
        dst.numel() >= dst_rows * k_taps * h,
        "pack_aux_hc_mean_f32_bf16 dst too small"
    );
    let p =
        ctx.pipeline("dflash2_pack_aux_hc_mean_f32_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[src.binding(), dst.binding()],
        &[
            Param::U32(h as u32),
            Param::U32(g as u32),
            Param::U32(k_taps as u32),
            Param::U32(tap_idx as u32),
            Param::U32(src_row_offset as u32),
            Param::U32(dst_rows as u32),
        ],
        Grid::Threads { grid: (h, dst_rows, 1), threadgroup: (256.min(h), 1, 1) },
    )
}

/// Extracts stream 0 of an F32 `[rows, g, h]` tensor into BF16 `[rows, h]`.
pub fn extract_stream0_f32_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    rows: usize,
    g: usize,
    h: usize,
) -> Result<()> {
    ensure!(
        src.dtype() == DType::F32 && dst.dtype() == DType::BF16,
        "extract_stream0_f32_bf16 expects F32 src and BF16 dst"
    );
    ensure!(rows > 0 && g > 0 && h > 0);
    ensure!(src.numel() >= rows * g * h && dst.numel() >= rows * h);
    let p =
        ctx.pipeline("dflash2_extract_stream0_f32_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[src.binding(), dst.binding()],
        &[Param::U32(h as u32), Param::U32(g as u32), Param::U32(rows as u32)],
        Grid::Threads { grid: (h, rows, 1), threadgroup: (256.min(h), 1, 1) },
    )
}

/// Widens `n` elements of `src` (`BF16`) into `dst` (`F32`).
pub fn cast_bf16_to_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    n: usize,
) -> Result<()> {
    ensure!(
        src.dtype() == DType::BF16 && dst.dtype() == DType::F32,
        "cast_bf16_to_f32 expects BF16 src and F32 dst"
    );
    ensure!(n > 0 && src.numel() >= n && dst.numel() >= n);
    let p = ctx.pipeline("dflash2_cast_bf16_to_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[src.binding(), dst.binding()],
        &[Param::U32(n as u32)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// Fills `out_ids[0..block_len]` with `[anchor, mask_id, ..., mask_id]`.
/// When `draws` is `Some(d)`, `anchor_or_idx` indexes into `d` on the GPU
/// (e.g. `draws[accepted]`); when `None`, `anchor_or_idx` is the anchor token
/// id directly.
#[allow(clippy::too_many_arguments)]
pub fn fill_block_ids_u32<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    draws: Option<&Tensor>,
    out_ids: &Tensor,
    anchor_or_idx: impl Into<Arg<'t>>,
    mask_id: u32,
    block_len: usize,
) -> Result<()> {
    ensure!(out_ids.dtype() == DType::U32 && out_ids.numel() >= block_len);
    ensure!(block_len >= 2, "DFlash2 block_len must be >= 2");
    let (draws_buf, from_draws, draws_len) = match draws {
        Some(d) => {
            ensure!(
                d.dtype() == DType::U32 && d.numel() > 0,
                "draws must be non-empty U32"
            );
            (d, 1u32, u32::try_from(d.numel())?)
        }
        None => (out_ids, 0u32, 0u32),
    };
    let anchor_or_idx = anchor_or_idx.into();
    let p = ctx.pipeline("dflash2_fill_block_ids_u32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[draws_buf.binding(), out_ids.binding()],
        &[
            anchor_or_idx.param(),
            Param::U32(mask_id),
            Param::U32(u32::try_from(block_len)?),
            Param::U32(from_draws),
            Param::U32(draws_len),
        ],
        Grid::Threads { grid: (block_len, 1, 1), threadgroup: (block_len, 1, 1) },
    )
}

/// Grouped dynamic causal depthwise convolution within each DFlash2 block.
///
/// Matches SGLang's `DFlashGroupedConv`:
/// `x`: `BF16 [rows, H]`, `delta`: `BF16 [rows, 2, taps, num_groups]`,
/// `base`: `BF16 [2, taps, H]`, `out`: `BF16 [rows, H]`.
#[allow(clippy::too_many_arguments)]
pub fn grouped_conv_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    delta: &Tensor,
    base: &Tensor,
    out: &Tensor,
    rows: usize,
    h: usize,
    group_size: usize,
    taps: usize,
    side: usize,
    block_size: usize,
) -> Result<()> {
    ensure!(
        x.dtype() == DType::BF16
            && delta.dtype() == DType::BF16
            && base.dtype() == DType::BF16
            && out.dtype() == DType::BF16,
        "grouped_conv_bf16 expects BF16 tensors"
    );
    ensure!(
        rows > 0 && h > 0 && group_size > 0 && h.is_multiple_of(group_size),
        "invalid grouped_conv dims rows={rows} h={h} group_size={group_size}"
    );
    ensure!(taps >= 1 && side <= 1 && block_size >= 1);
    let num_groups = h / group_size;
    ensure!(x.numel() >= rows * h && out.numel() >= rows * h);
    ensure!(delta.numel() >= rows * 2 * taps * num_groups);
    ensure!(base.numel() >= 2 * taps * h);
    let aligned4 = h.is_multiple_of(4)
        && group_size.is_multiple_of(4)
        && x.binding().1.is_multiple_of(4)
        && base.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4);
    let (p, grid) = if aligned4 {
        let h4 = h / 4;
        (
            ctx.pipeline("dflash2_grouped_conv_vec4_bf16", SOURCE, MslVersion::V3_1)?,
            Grid::Threads { grid: (h4, rows, 1), threadgroup: (32.min(h4), 1, 1) },
        )
    } else {
        (
            ctx.pipeline("dflash2_grouped_conv_bf16", SOURCE, MslVersion::V3_1)?,
            Grid::Threads { grid: (h, rows, 1), threadgroup: (256.min(h), 1, 1) },
        )
    };
    pass.dispatch_with(
        &p,
        &[x.binding(), delta.binding(), base.binding(), out.binding()],
        &[
            Param::U32(rows as u32),
            Param::U32(h as u32),
            Param::U32(num_groups as u32),
            Param::U32(group_size as u32),
            Param::U32(taps as u32),
            Param::U32(side as u32),
            Param::U32(block_size as u32),
        ],
        grid,
    )
}

/// Widest row [`conv_add_rmsnorm_bf16`] takes: 256 threads caching eight BF16
/// quads each. Callers run the separate conv, add and norm above it.
pub const CONV_ADD_RMSNORM_MAX_H: usize = 8192;

/// Fused side-1 grouped dynamic causal convolution + residual add (`x += conv`)
/// + RMSNorm (`w_bias = 0`) into `out_norm`, for `h <= CONV_ADD_RMSNORM_MAX_H`.
///
/// Rows wider than 4096 (Glimmer's 6656) take the `_wide` build of the same
/// shader, so narrower drafters keep their SPIR-V and register use.
/// The residual rounds as in the separate kernels; the normalized result may
/// differ from them by one BF16 ULP, because the squares sum in another order.
#[allow(clippy::too_many_arguments)]
pub fn conv_add_rmsnorm_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    y_in: &Tensor,
    delta: &Tensor,
    base: &Tensor,
    x_res: &Tensor,
    norm_w: &Tensor,
    out_norm: &Tensor,
    rows: usize,
    h: usize,
    group_size: usize,
    taps: usize,
    side: usize,
    block_size: usize,
    eps: f32,
) -> Result<()> {
    for t in [y_in, delta, base, x_res, norm_w, out_norm] {
        ensure!(t.dtype() == DType::BF16, "conv_add_rmsnorm_bf16 expects BF16 tensors");
    }
    ensure!(
        rows > 0
            && h > 0
            && h <= CONV_ADD_RMSNORM_MAX_H
            && group_size > 0
            && h.is_multiple_of(group_size),
        "invalid conv_add_rmsnorm dims rows={rows} h={h} group_size={group_size}"
    );
    ensure!(taps >= 1 && side <= 1 && block_size >= 1);
    let num_groups = h / group_size;
    ensure!(
        y_in.numel() >= rows * h
            && x_res.numel() >= rows * h
            && out_norm.numel() >= rows * h
            && norm_w.numel() >= h
    );
    ensure!(delta.numel() >= rows * 2 * taps * num_groups);
    ensure!(base.numel() >= 2 * taps * h);
    let aligned4 = h.is_multiple_of(4)
        && group_size.is_multiple_of(4)
        && y_in.binding().1.is_multiple_of(4)
        && base.binding().1.is_multiple_of(4)
        && x_res.binding().1.is_multiple_of(4)
        && norm_w.binding().1.is_multiple_of(4)
        && out_norm.binding().1.is_multiple_of(4);
    let kernel = match (aligned4, h > 4096) {
        (true, false) => "dflash2_conv_add_rmsnorm_vec4_bf16",
        (true, true) => "dflash2_conv_add_rmsnorm_vec4_wide_bf16",
        (false, false) => "dflash2_conv_add_rmsnorm_bf16",
        (false, true) => "dflash2_conv_add_rmsnorm_wide_bf16",
    };
    let p = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[
            y_in.binding(),
            delta.binding(),
            base.binding(),
            x_res.binding(),
            norm_w.binding(),
            out_norm.binding(),
        ],
        &[
            Param::U32(h as u32),
            Param::U32(num_groups as u32),
            Param::U32(group_size as u32),
            Param::U32(taps as u32),
            Param::U32(side as u32),
            Param::U32(block_size as u32),
            Param::F32(eps),
        ],
        Grid::Threadgroups { groups: (1, rows, 1), threadgroup: (256, 1, 1) },
    )
}

/// Applies per-head RMSNorm (`w_bias = 0`, `head_dim = 128`) and NeoX RoPE to
/// `k_in [max_rows, nkv, 128]`, scattering `k` and `v_in` into the sliding KV
/// ring `[ring_slots, nkv, 128]` at `(pos0 + r) % ring_slots` for
/// `r < valid_rows` (host constant or GPU-supplied `keep_rows`).
#[allow(clippy::too_many_arguments)]
pub fn kv_scatter_ring_bf16<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k_in: &Tensor,
    v_in: &Tensor,
    k_norm: &Tensor,
    k_ring: &Tensor,
    v_ring: &Tensor,
    max_rows: usize,
    valid_rows: impl Into<Arg<'t>>,
    pos0: usize,
    rope_delta: i64,
    nkv: usize,
    ring_slots: usize,
    eps: f32,
    theta: f32,
) -> Result<()> {
    ensure!(ring_slots > 0);
    ensure!(
        max_rows > 0 && max_rows <= ring_slots && nkv > 0,
        "kv_scatter_ring_bf16 invalid max_rows={max_rows} ring_slots={ring_slots} nkv={nkv}"
    );
    let pos0_u32 = u32::try_from(pos0)?;
    for t in [k_in, v_in, k_norm, k_ring, v_ring] {
        ensure!(t.dtype() == DType::BF16, "kv_scatter_ring_bf16 expects BF16");
    }
    ensure!(k_norm.numel() == 128, "kv_scatter_ring_bf16 requires head_dim = 128");
    ensure!(
        k_in.numel() >= max_rows * nkv * 128 && v_in.numel() >= max_rows * nkv * 128
    );
    ensure!(
        k_ring.numel() >= ring_slots * nkv * 128
            && v_ring.numel() >= ring_slots * nkv * 128
    );
    let delta_bytes = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let valid_rows = valid_rows.into();
    let p = ctx.pipeline("dflash2_kv_scatter_ring_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[
            k_in.binding(),
            v_in.binding(),
            k_norm.binding(),
            k_ring.binding(),
            v_ring.binding(),
        ],
        &[
            valid_rows.param(),
            Param::U32(pos0_u32),
            Param::Bytes(&delta_bytes),
            Param::U32(nkv as u32),
            Param::U32(ring_slots as u32),
            Param::F32(eps),
            Param::F32(theta),
        ],
        Grid::Threadgroups { groups: (nkv, max_rows, 1), threadgroup: (64, 1, 1) },
    )
}

/// Fused multi-layer (1..=5 layers) per-head RMSNorm + NeoX RoPE + KV ring
/// scatter. Expects `k_in` and `v_in` to hold `layers.len()` contiguous
/// `[max_rows, nkv, 128]` slices (all sharing `ring_slots`), saturating
/// `nkv * max_rows * layers.len()` workgroups in a single dispatch.
#[allow(clippy::too_many_arguments)]
pub fn kv_scatter_ring_multi_bf16<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k_in: &Tensor,
    v_in: &Tensor,
    layers: &[(&Tensor, &Tensor, &Tensor)],
    max_rows: usize,
    valid_rows: impl Into<Arg<'t>>,
    pos0: usize,
    rope_delta: i64,
    nkv: usize,
    ring_slots: usize,
    eps: f32,
    theta: f32,
) -> Result<()> {
    let n_layers = layers.len();
    ensure!(
        (1..=5).contains(&n_layers),
        "kv_scatter_ring_multi_bf16 expects 1..=5 layers, got {n_layers}"
    );
    ensure!(ring_slots > 0 && max_rows > 0 && max_rows <= ring_slots && nkv > 0);
    ensure!(
        k_in.dtype() == DType::BF16
            && v_in.dtype() == DType::BF16
            && k_in.binding().1.is_multiple_of(4)
            && v_in.binding().1.is_multiple_of(4),
        "kv_scatter_ring_multi_bf16 expects 4B-aligned BF16 k_in/v_in"
    );
    ensure!(
        k_in.numel() >= n_layers * max_rows * nkv * 128
            && v_in.numel() >= n_layers * max_rows * nkv * 128,
        "kv_scatter_ring_multi_bf16 k_in/v_in too small"
    );
    for &(kn, kr, vr) in layers {
        ensure!(
            kn.dtype() == DType::BF16
                && kr.dtype() == DType::BF16
                && vr.dtype() == DType::BF16
                && kr.binding().1.is_multiple_of(4)
                && vr.binding().1.is_multiple_of(4),
            "kv_scatter_ring_multi_bf16 expects 4B-aligned BF16 layer tensors"
        );
        ensure!(
            kn.numel() == 128,
            "kv_scatter_ring_multi_bf16 requires head_dim = 128"
        );
        ensure!(
            kr.numel() >= ring_slots * nkv * 128
                && vr.numel() >= ring_slots * nkv * 128,
            "kv_scatter_ring_multi_bf16 ring too small"
        );
    }
    let pos0_u32 = u32::try_from(pos0)?;
    let delta_bytes = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let valid_rows = valid_rows.into();
    let neg_2log2_over_128 = (-2.0 * (theta as f64).log2() / 128.0) as f32;

    let mut bindings = Vec::with_capacity(17);
    bindings.push(k_in.binding());
    bindings.push(v_in.binding());
    for i in 0..5 {
        bindings.push(layers.get(i).map_or(layers[0].0, |t| t.0).binding());
    }
    for i in 0..5 {
        bindings.push(layers.get(i).map_or(layers[0].1, |t| t.1).binding());
    }
    for i in 0..5 {
        bindings.push(layers.get(i).map_or(layers[0].2, |t| t.2).binding());
    }
    let p =
        ctx.pipeline("dflash2_kv_scatter_ring_multi_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &bindings,
        &[
            valid_rows.param(),
            Param::U32(pos0_u32),
            Param::Bytes(&delta_bytes),
            Param::U32(nkv as u32),
            Param::U32(max_rows as u32),
            Param::U32(ring_slots as u32),
            Param::F32(eps),
            Param::F32(neg_2log2_over_128),
            Param::U32(n_layers as u32),
        ],
        Grid::Threadgroups {
            groups: (nkv, max_rows, n_layers),
            threadgroup: (64, 1, 1),
        },
    )
}

/// In-place per-head RMSNorm (`w_bias = 0`, `head_dim = 128`) + NeoX RoPE on
/// draft block `q [rows, nq, 128]` and `k [rows, nkv, 128]` at
/// `base_pos + r + rope_delta`.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_bf16<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    rows: usize,
    base_pos: impl Into<Pos<'t>>,
    rope_delta: i64,
    nq: usize,
    nkv: usize,
    eps: f32,
    theta: f32,
) -> Result<()> {
    for t in [q, k, q_norm, k_norm] {
        ensure!(t.dtype() == DType::BF16, "qk_norm_rope_bf16 expects BF16");
    }
    ensure!(q_norm.numel() == 128 && k_norm.numel() == 128);
    ensure!(q.numel() >= rows * nq * 128 && k.numel() >= rows * nkv * 128);
    let base_pos = base_pos.into();
    let delta_bytes = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let p = ctx.pipeline("dflash2_qk_norm_rope_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[q.binding(), k.binding(), q_norm.binding(), k_norm.binding()],
        &[
            base_pos.param(),
            Param::Bytes(&delta_bytes),
            Param::U32(nq as u32),
            Param::U32(nkv as u32),
            Param::F32(eps),
            Param::F32(theta),
        ],
        Grid::Threadgroups { groups: (nq + nkv, rows, 1), threadgroup: (64, 1, 1) },
    )
}

/// Split-K sliding-window + causal or bidirectional block GQA attention
/// (`head_dim = 128`). Runs split + combine into `out [rows, nq, 128]` BF16
/// with a barrier between the two dispatches; leaves `out` ordered on return.
#[allow(clippy::too_many_arguments)]
pub fn attn_bf16<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_ring: &Tensor,
    v_ring: &Tensor,
    k_blk: &Tensor,
    v_blk: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    rows: usize,
    base_pos: impl Into<Pos<'t>>,
    nq: usize,
    nkv: usize,
    ring_slots: usize,
    window: usize,
    chunks: usize,
    is_causal: bool,
) -> Result<()> {
    ensure!(ring_slots > 0 && ring_slots >= window);
    ensure!(nq > 0 && nkv > 0 && nq.is_multiple_of(nkv));
    ensure!(rows > 0 && (1..=32).contains(&chunks));
    for t in [q, k_ring, v_ring, k_blk, v_blk, out] {
        ensure!(t.dtype() == DType::BF16, "attn_bf16 expects BF16");
    }
    ensure!(
        partial.dtype() == DType::F32
            && partial.numel() >= rows * nq * chunks * ATTN_PARTIAL_STRIDE
    );
    ensure!(
        q.numel() >= rows * nq * 128
            && k_ring.numel() >= ring_slots * nkv * 128
            && v_ring.numel() >= ring_slots * nkv * 128
            && k_blk.numel() >= rows * nkv * 128
            && v_blk.numel() >= rows * nkv * 128
            && out.numel() >= rows * nq * 128,
        "attn_bf16 tensor size mismatch"
    );
    let base_pos = base_pos.into();
    let scale = (128.0f32).powf(-0.5);
    let p_split = ctx.pipeline("dflash2_attn_split_bf16", SOURCE, MslVersion::V3_1)?;
    let slot5 = if chunks == 1 { out.binding() } else { partial.binding() };
    pass.dispatch_with(
        &p_split,
        &[
            q.binding(),
            k_ring.binding(),
            v_ring.binding(),
            k_blk.binding(),
            v_blk.binding(),
            slot5,
        ],
        &[
            base_pos.param(),
            Param::U32(rows as u32),
            Param::U32(nq as u32),
            Param::U32(nkv as u32),
            Param::U32(ring_slots as u32),
            Param::U32(window as u32),
            Param::U32(chunks as u32),
            Param::F32(scale),
            Param::U32(u32::from(is_causal)),
        ],
        Grid::Threadgroups { groups: (nkv, rows, chunks), threadgroup: (256, 1, 1) },
    )?;
    if chunks == 1 {
        return pass.level_barrier(&[out]);
    }
    pass.level_barrier(&[partial])?;
    let p_comb = ctx.pipeline("dflash2_attn_combine_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_comb,
        &[partial.binding(), out.binding()],
        &[Param::U32(rows as u32), Param::U32(nq as u32), Param::U32(chunks as u32)],
        Grid::Threadgroups { groups: (nq, rows, 1), threadgroup: (32, 1, 1) },
    )?;
    pass.level_barrier(&[out])
}

/// Grouped in-place per-head RMSNorm (`w_bias = 0`, `head_dim = 128`) + NeoX
/// RoPE across `num_lanes` concurrent draft blocks in one dispatch.
///
/// Each lane's `(base_pos, rope_delta, row_offset, row_count)` is read from
/// `lane_descs` (`U32 [num_lanes * ATTN_LANE_DESC_U32S]`); inactive lanes
/// (`row_count == 0`) are skipped without touching `q` or `k`.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_batched_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    lane_descs: &Tensor,
    num_lanes: usize,
    max_rows_per_lane: usize,
    nq: usize,
    nkv: usize,
    eps: f32,
    theta: f32,
) -> Result<()> {
    if num_lanes == 0 || max_rows_per_lane == 0 {
        return Ok(());
    }
    for t in [q, k, q_norm, k_norm] {
        ensure!(t.dtype() == DType::BF16, "qk_norm_rope_batched_bf16 expects BF16");
    }
    ensure!(
        lane_descs.dtype() == DType::U32
            && lane_descs.numel() >= num_lanes * ATTN_LANE_DESC_U32S,
        "qk_norm_rope_batched_bf16 lane_descs too small"
    );
    ensure!(q_norm.numel() == 128 && k_norm.numel() == 128);
    ensure!(nq > 0 && nkv > 0);
    ensure!(
        q.numel() >= max_rows_per_lane * nq * 128
            && k.numel() >= max_rows_per_lane * nkv * 128,
        "qk_norm_rope_batched_bf16 tensor size mismatch"
    );
    let p =
        ctx.pipeline("dflash2_qk_norm_rope_batched_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[
            q.binding(),
            k.binding(),
            q_norm.binding(),
            k_norm.binding(),
            lane_descs.binding(),
        ],
        &[
            Param::U32(nq as u32),
            Param::U32(nkv as u32),
            Param::F32(eps),
            Param::F32(theta),
        ],
        Grid::Threadgroups {
            groups: (nq + nkv, max_rows_per_lane, num_lanes),
            threadgroup: (64, 1, 1),
        },
    )
}

/// Grouped split-K sliding-window + causal/bidirectional block GQA attention
/// (`head_dim = 128`) across `num_lanes` concurrent sessions.
///
/// Launches one split dispatch across all lanes simultaneously using per-lane
/// KV ring addresses, positions, ring capacities, windows, row slices, split
/// counts, and disjoint `partial` offsets from `lane_descs`. Lanes with
/// `chunks == 1` write normalized BF16 directly into `out`; when
/// `max_chunks > 1`, a single barrier and one grouped combine dispatch reduce
/// all `chunks > 1` lanes into `out` in their exact per-lane FP32 order.
/// Leaves `out` ordered on return.
#[allow(clippy::too_many_arguments)]
pub fn attn_batched_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_blk: &Tensor,
    v_blk: &Tensor,
    partial: &Tensor,
    out: &Tensor,
    lane_descs: &Tensor,
    num_lanes: usize,
    max_rows_per_lane: usize,
    max_chunks: usize,
    nq: usize,
    nkv: usize,
    is_causal: bool,
) -> Result<()> {
    if num_lanes == 0 || max_rows_per_lane == 0 || max_chunks == 0 {
        return Ok(());
    }
    ensure!(nq > 0 && nkv > 0 && nq.is_multiple_of(nkv));
    ensure!(
        (1..=32).contains(&max_chunks),
        "attn_batched_bf16 max_chunks={max_chunks} outside 1..=32"
    );
    for t in [q, k_blk, v_blk, out] {
        ensure!(t.dtype() == DType::BF16, "attn_batched_bf16 expects BF16");
    }
    ensure!(partial.dtype() == DType::F32, "attn_batched_bf16 expects F32 partial");
    ensure!(
        lane_descs.dtype() == DType::U32
            && lane_descs.numel() >= num_lanes * ATTN_LANE_DESC_U32S,
        "attn_batched_bf16 lane_descs too small"
    );
    ensure!(
        q.numel() >= max_rows_per_lane * nq * 128
            && k_blk.numel() >= max_rows_per_lane * nkv * 128
            && v_blk.numel() >= max_rows_per_lane * nkv * 128
            && out.numel() >= max_rows_per_lane * nq * 128,
        "attn_batched_bf16 tensor size mismatch"
    );
    if max_chunks > 1 {
        ensure!(
            partial.numel() >= ATTN_PARTIAL_STRIDE,
            "attn_batched_bf16 partial buffer too small"
        );
    }

    let scale = (128.0f32).powf(-0.5);
    let p_split =
        ctx.pipeline("dflash2_attn_split_batched_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_split,
        &[
            q.binding(),
            k_blk.binding(),
            v_blk.binding(),
            partial.binding(),
            out.binding(),
            lane_descs.binding(),
        ],
        &[
            Param::U32(nq as u32),
            Param::U32(nkv as u32),
            Param::F32(scale),
            Param::U32(u32::from(is_causal)),
        ],
        Grid::Threadgroups {
            groups: (max_rows_per_lane, num_lanes * nkv, max_chunks),
            threadgroup: (256, 1, 1),
        },
    )?;
    if max_chunks == 1 {
        return pass.level_barrier(&[out]);
    }
    pass.level_barrier(&[partial])?;
    let p_comb =
        ctx.pipeline("dflash2_attn_combine_batched_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_comb,
        &[partial.binding(), out.binding(), lane_descs.binding()],
        &[Param::U32(nq as u32)],
        Grid::Threadgroups {
            groups: (nq, max_rows_per_lane, num_lanes),
            threadgroup: (32, 1, 1),
        },
    )?;
    pass.level_barrier(&[out])
}

/// Layout of the logits tensor passed to [`topk16_f32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopkLayout {
    /// Full `[rows, vocab]` row-major F32 logits.
    Full,
    /// Strided `[rows, vocab]` F32 logits where only `[0, low_end)` and
    /// `[high_start, vocab)` are populated (used by strided GGUF narrow head).
    StridedNarrow { low_end: usize, high_start: usize },
    /// Compact two-block F32 logits in one buffer: `[rows, low_end]` followed
    /// immediately by `[rows, vocab - high_start]` (used by Affine narrow head).
    CompactNarrow { low_end: usize, high_start: usize },
}

/// Exact two-phase row-wise top-K (`K <= 16`) over `logits`.
/// Leaves `cand_vals` and `cand_ids` ordered on return.
#[allow(clippy::too_many_arguments)]
pub fn topk16_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    part_vals: &Tensor,
    part_ids: &Tensor,
    cand_vals: &Tensor,
    cand_ids: &Tensor,
    rows: usize,
    vocab: usize,
    top_k: usize,
    layout: TopkLayout,
) -> Result<()> {
    ensure!(rows > 0 && vocab >= top_k && (1..=16).contains(&top_k));
    let (low_end, high_start, compact_rows) = match layout {
        TopkLayout::Full => (vocab, vocab, 0usize),
        TopkLayout::StridedNarrow { low_end, high_start } => {
            ensure!(
                low_end <= high_start && high_start <= vocab,
                "invalid topk16 strided range ({low_end}, {high_start}) for vocab={vocab}"
            );
            (low_end, high_start, 0usize)
        }
        TopkLayout::CompactNarrow { low_end, high_start } => {
            ensure!(
                low_end <= high_start && high_start <= vocab,
                "invalid topk16 compact range ({low_end}, {high_start}) for vocab={vocab}"
            );
            (low_end, high_start, rows)
        }
    };
    let active_cols = low_end + (vocab - high_start);
    ensure!(
        active_cols >= top_k,
        "topk16 layout ({low_end}, {high_start}) for vocab={vocab} has fewer than top_k={top_k} active ids"
    );
    let low_wgs = low_end.div_ceil(TOPK_CHUNK);
    let high_wgs = (vocab - high_start).div_ceil(TOPK_CHUNK);
    let part_wgs = (low_wgs + high_wgs).max(1);
    let n_cand = part_wgs * top_k;
    ensure!(
        n_cand <= 2048,
        "topk16_f32 merge supports at most 2048 partial candidates, got {n_cand} (vocab={vocab}, top_k={top_k})"
    );
    let need_logits = if compact_rows > 0 { rows * active_cols } else { rows * vocab };
    ensure!(logits.dtype() == DType::F32 && logits.numel() >= need_logits);
    ensure!(part_vals.dtype() == DType::F32 && part_vals.numel() >= rows * n_cand);
    ensure!(part_ids.dtype() == DType::U32 && part_ids.numel() >= rows * n_cand);
    ensure!(cand_vals.dtype() == DType::F32 && cand_vals.numel() >= rows * top_k);
    ensure!(cand_ids.dtype() == DType::U32 && cand_ids.numel() >= rows * top_k);

    let p_part = ctx.pipeline("dflash2_topk16_part_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_part,
        &[logits.binding(), part_vals.binding(), part_ids.binding()],
        &[
            Param::U32(vocab as u32),
            Param::U32(top_k as u32),
            Param::U32(low_end as u32),
            Param::U32(high_start as u32),
            Param::U32(compact_rows as u32),
        ],
        Grid::Threadgroups { groups: (part_wgs, rows, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[part_vals, part_ids])?;

    let p_merge = ctx.pipeline("dflash2_topk16_merge_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p_merge,
        &[
            part_vals.binding(),
            part_ids.binding(),
            cand_vals.binding(),
            cand_ids.binding(),
        ],
        &[Param::U32(n_cand as u32), Param::U32(top_k as u32)],
        Grid::Threadgroups { groups: (1, rows, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[cand_vals, cand_ids])
}

/// Bilinear candidate path selector (DFlash2 when `rank > 0`) or direct
/// candidate picker (DFlash v1 when `rank == 0`) with greedy/sampled draws.
/// Writes `out_tokens[0..num_pred]`, `out_probs[0..num_pred]` (top-1 candidate
/// softmax probability for `DRAFT_GATE`), and populates `dists` slots
/// `0..num_pred` for exact Leviathan–Chen target verification.
#[allow(clippy::too_many_arguments)]
pub fn selector_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cand_ids: &Tensor,
    cand_vals: &Tensor,
    codebooks: Option<(&Tensor, &Tensor, &Tensor)>,
    block_ids: &Tensor,
    out_tokens: &Tensor,
    out_probs: &Tensor,
    dists: &DraftDists,
    num_pred: usize,
    vocab_size: usize,
    rank: usize,
    top_k: usize,
    temperature: f32,
    sample_top_k: usize,
    sample_top_p: f32,
    sample_min_p: f32,
    output_mult: f32,
    softcap: f32,
    softcap_after: bool,
    seed: u64,
    step0: usize,
) -> Result<()> {
    ensure!(num_pred > 0 && vocab_size > 0 && rank <= 512 && (1..=32).contains(&top_k));
    ensure!(cand_ids.dtype() == DType::U32 && cand_ids.numel() >= num_pred * top_k);
    ensure!(cand_vals.dtype() == DType::F32 && cand_vals.numel() >= num_pred * top_k);
    let (h_proj, pred_cb, succ_cb, codebooks_q8) = if rank > 0 {
        let (hp, pc, sc) = codebooks.ok_or_else(|| {
            anyhow::anyhow!("selector_bf16 with rank={rank} requires codebooks")
        })?;
        ensure!(hp.dtype() == DType::BF16 && hp.numel() >= num_pred * rank);
        let q8 = match (pc.dtype(), sc.dtype()) {
            (DType::BF16, DType::BF16) => {
                ensure!(
                    pc.shape().len() == 2
                        && sc.shape() == pc.shape()
                        && pc.shape()[0] >= vocab_size
                        && pc.shape()[1] == rank,
                    "selector codebooks must both be BF16 [>={vocab_size}, {rank}], got {:?} and {:?}",
                    pc.shape(),
                    sc.shape()
                );
                false
            }
            (DType::I8, DType::I8) => {
                ensure!(
                    rank.is_multiple_of(32),
                    "Q8_0 selector codebooks require rank % 32 == 0, got {rank}"
                );
                let row_bytes = (rank / 32) * 34;
                ensure!(
                    pc.shape().len() == 2
                        && sc.shape() == pc.shape()
                        && pc.shape()[0] >= vocab_size
                        && pc.shape()[1] == row_bytes,
                    "Q8_0 selector codebooks must both be I8 [>={vocab_size}, {row_bytes}], got {:?} and {:?}",
                    pc.shape(),
                    sc.shape()
                );
                true
            }
            (a, b) => anyhow::bail!(
                "selector codebooks must both be BF16 or I8 (Q8_0), got {a:?} and {b:?}"
            ),
        };
        (hp, pc, sc, q8)
    } else {
        (cand_ids, cand_ids, cand_ids, false)
    };
    let sel_flags = u32::from(softcap_after) | (u32::from(codebooks_q8) << 1);
    let vocab_size_u32 = u32::try_from(vocab_size)?;
    ensure!(block_ids.dtype() == DType::U32 && block_ids.numel() >= 1);
    ensure!(out_tokens.dtype() == DType::U32 && out_tokens.numel() >= num_pred);
    ensure!(out_probs.dtype() == DType::F32 && out_probs.numel() >= num_pred);
    let (dist_ids, dist_probs, dist_counts) = dists.raw_buffers();
    ensure!(dist_counts.numel() >= num_pred);

    let seed_lo = seed as u32;
    let seed_hi = (seed >> 32) as u32;
    let p = ctx.pipeline("dflash2_selector_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[
            cand_ids.binding(),
            cand_vals.binding(),
            h_proj.binding(),
            pred_cb.binding(),
            succ_cb.binding(),
            block_ids.binding(),
            out_tokens.binding(),
            dist_ids.binding(),
            dist_probs.binding(),
            dist_counts.binding(),
            out_probs.binding(),
        ],
        &[
            Param::U32(num_pred as u32),
            Param::U32(rank as u32),
            Param::U32(top_k as u32),
            Param::F32(temperature),
            Param::F32(output_mult),
            Param::F32(softcap),
            Param::U32(seed_lo),
            Param::U32(seed_hi),
            Param::U32(step0 as u32),
            Param::U32(SAMPLE_K_CAP as u32),
            Param::U32(vocab_size_u32),
            Param::U32(u32::try_from(sample_top_k).unwrap_or(0)),
            Param::F32(sample_top_p),
            Param::F32(sample_min_p),
            Param::U32(sel_flags),
        ],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Builds a <=16-node Markov draft tree from DFlash2's top-16 candidates and
/// rank-256 bilinear transition codebooks (`glimmer_tree.comp`: `dflash2_tree_selector_bf16`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn tree_selector_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cand_ids: &Tensor,
    cand_vals: &Tensor,
    codebooks: Option<(&Tensor, &Tensor, &Tensor)>,
    anchor_buf: &Tensor,
    tree_tokens: &Tensor,
    tree_parents: &Tensor,
    tree_depths: &Tensor,
    tree_masks: &Tensor,
    tree_meta: &Tensor,
    out_logps: Option<&Tensor>,
    num_pred: usize,
    tree_budget: usize,
    vocab_size: usize,
    rank: usize,
    top_k: usize,
    output_mult: f32,
    softcap: f32,
    softcap_after: bool,
    min_logp: f32,
) -> Result<()> {
    ensure!((1..=15).contains(&num_pred), "tree_selector num_pred={num_pred}");
    ensure!((2..=16).contains(&tree_budget), "tree_selector budget={tree_budget}");
    ensure!((1..=16).contains(&top_k), "tree_selector top_k={top_k}");
    ensure!(rank <= 512, "tree_selector rank={rank} > 512");
    let vocab_size_u32 = u32::try_from(vocab_size)
        .map_err(|_| anyhow::anyhow!("vocab_size > u32::MAX"))?;
    let (h_proj, pred_cb, succ_cb) = match codebooks {
        Some((h, p, s)) => {
            ensure!(
                h.dtype() == DType::BF16 && h.numel() >= num_pred * rank,
                "tree_selector_bf16 requires BF16 h_proj with >= {} elements, got {:?} {:?}",
                num_pred * rank,
                h.dtype(),
                h.shape()
            );
            ensure!(
                p.dtype() == DType::BF16
                    && s.dtype() == DType::BF16
                    && p.shape().len() == 2
                    && s.shape() == p.shape()
                    && p.shape()[0] >= vocab_size
                    && p.shape()[1] == rank,
                "tree_selector_bf16 requires BF16 codebooks [>={vocab_size}, {rank}], got {:?} {:?} and {:?} {:?}",
                p.dtype(),
                p.shape(),
                s.dtype(),
                s.shape()
            );
            (h, p, s)
        }
        None => {
            ensure!(rank == 0, "tree_selector rank={rank} without codebooks");
            (cand_ids, cand_ids, cand_ids)
        }
    };
    let out_logps_addr: u64 = match out_logps {
        Some(lp) => {
            ensure!(
                lp.dtype() == DType::F32 && lp.numel() >= tree_budget,
                "tree_selector_bf16 out_logps must be F32 with >= {tree_budget} elements, got {:?} {:?}",
                lp.dtype(),
                lp.shape()
            );
            let (b, off) = lp.binding();
            b.address() + off as u64
        }
        None => 0,
    };
    let out_logps_bytes = out_logps_addr.to_ne_bytes();
    let p = ctx.pipeline("dflash2_tree_selector_bf16", "", MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[
            cand_ids.binding(),
            cand_vals.binding(),
            h_proj.binding(),
            pred_cb.binding(),
            succ_cb.binding(),
            anchor_buf.binding(),
            tree_tokens.binding(),
            tree_parents.binding(),
            tree_depths.binding(),
            tree_masks.binding(),
            tree_meta.binding(),
        ],
        &[
            Param::U32(num_pred as u32),
            Param::U32(tree_budget as u32),
            Param::U32(rank as u32),
            Param::U32(top_k as u32),
            Param::F32(output_mult),
            Param::F32(softcap),
            Param::U32(vocab_size_u32),
            Param::U32(u32::from(softcap_after)),
            Param::F32(min_logp),
            Param::Bytes(&out_logps_bytes),
        ],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// `y_s[i] = w_s x[i]` for the `m` rows of a draft block, up to four Q4_K
/// weights over one BF16 input `[m, K]`, on 8x8x8 BF16 cooperative matrices
/// (`vulkan/dflash2_gemm.comp`). Returns `false`, with nothing encoded, where
/// the row-exact GEMVs have to serve: another weight or output type, another
/// layout, fewer than five rows or more than eight, or a GPU without those
/// matrices.
///
/// Weights round to BF16 as in the prefill GEMMs, so results are not those of
/// [`qwen_gguf::gemv_sets`] to the bit. Only proposals may use it.
pub(crate) fn draft_gemm_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
) -> Result<bool> {
    let Some(&(w0, _)) = sets.first() else { return Ok(false) };
    let k = w0.cols;
    let weight_ok = |w: &QWeight| {
        w.ty == GgmlType::Q4K
            && w.cols == k
            && w.mlx.is_none()
            && w.layout == QWeightLayout::RowMajor
            && w.t.binding().1.is_multiple_of(16)
            && w.row_bytes.is_multiple_of(16)
    };
    if !cfg!(target_os = "linux")
        || !ctx.matrix8_bf16()
        || ctx.matrix_units()
        || sets.len() > 4
        || !(5..=8).contains(&m)
        || !k.is_multiple_of(256)
        || x.dtype() != DType::BF16
        || !x.binding().1.is_multiple_of(16)
        || !sets
            .iter()
            .all(|(w, y)| weight_ok(w) && matches!(y.dtype(), DType::BF16 | DType::F32))
    {
        return Ok(false);
    }
    dispatch_draft_sets(ctx, pass, x, sets, m, ("dflash2_gemm_q4_k", 32, 128))
}

/// Match the serial G16 GEMV reduction when packing short requests would
/// otherwise switch BF16 projections to a prefill GEMM. The wide kernel
/// assigns four inputs per subgroup and reuses them for two output columns
/// per lane. All subgroups in the workgroup read the same weight tile.
pub(crate) fn draft_bf16_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
) -> Result<bool> {
    use crate::kernels::qwen_gguf as qg;

    let Some(&(w0, _)) = sets.first() else { return Ok(false) };
    let k = w0.cols;
    if !(qg::GEMV_MAX_ROWS_WIDE + 1..=qg::GEMV_MAX_ROWS_CMAT).contains(&m)
        || sets.len() > 4
        || w0.ty != GgmlType::Bf16
        || !qg::use_g16_kernels(ctx)
        || x.dtype() != DType::BF16
        || !x.binding().1.is_multiple_of(4)
        || !sets.iter().all(|(w, y)| {
            w.ty == GgmlType::Bf16
                && w.cols == k
                && w.mlx.is_none()
                && w.lora.is_none()
                && w.layout == QWeightLayout::RowMajor
                && w.t.binding().1.is_multiple_of(4)
                && w.row_bytes.is_multiple_of(4)
                && matches!(y.dtype(), DType::BF16 | DType::F32)
        })
    {
        return Ok(false);
    }
    // Serial gguf_project_sets checks each projection before grouping. A
    // large Q must not hide split-K in K or V. Once grouped, the total
    // height selects G16 for short requests and determines the lane count.
    let n = sets.iter().map(|(w, _)| w.rows).sum::<usize>();
    if n < 32
        || !sets
            .iter()
            .all(|(w, _)| qg::gemv_supports_part(ctx, w, x, qg::GEMV_MAX_ROWS_WIDE))
    {
        return Ok(false);
    }
    let kernel = if k >= 512 && n <= 640 {
        ("dflash2_g16_bf16_narrow", 8, 256)
    } else {
        ("dflash2_g16_bf16", 8, 32 * m.div_ceil(4))
    };
    dispatch_draft_sets(ctx, pass, x, sets, m, kernel)
}

fn dispatch_draft_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
    (name, rows_per_group, threads): (&'static str, usize, usize),
) -> Result<bool> {
    let k = sets[0].0.cols;
    ensure!(x.numel() >= m * k, "draft GEMM input of {}", x.numel());
    let mut bf_mask = 0u32;
    let mut groups = 0;
    for (s, (w, y)) in sets.iter().enumerate() {
        ensure!(y.numel() >= m * w.rows, "draft GEMM output of {}", y.numel());
        bf_mask |= u32::from(y.dtype() == DType::BF16) << s;
        groups += w.rows.div_ceil(rows_per_group);
    }
    let mut bindings = vec![x.binding()];
    bindings.extend((0..4).map(|s| sets.get(s).map_or(x, |(w, _)| &w.t).binding()));
    bindings.extend((0..4).map(|s| sets.get(s).map_or(x, |(_, y)| *y).binding()));
    let mut params = vec![Param::U32(k as u32)];
    params.extend(
        (0..4).map(|s| Param::U32(sets.get(s).map_or(0, |(w, _)| w.row_bytes) as u32)),
    );
    params.extend(
        (0..4).map(|s| Param::U32(sets.get(s).map_or(0, |(w, _)| w.rows) as u32)),
    );
    params.extend([Param::U32(m as u32), Param::U32(bf_mask)]);
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &bindings,
        &params,
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (threads, 1, 1) },
    )?;
    Ok(true)
}

/// Coalesced NAX 16x16x16 BF16 cooperative-matrix GEMM over 1..=4 repacked
/// `Q8_0NaxTile16x32` weight sets sharing BF16 input `x` (`m = 1..=16`,
/// `K >= 32 && K % 32 == 0`, BF16 or F32 outputs). Returns `false` with
/// nothing encoded when ineligible (non-matrix-unit GPU, non-repacked weight,
/// `m > 16`, or unsupported dtype/alignment).
pub(crate) fn draft_cmat_q8_0_repacked_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
) -> Result<bool> {
    let Some(&(w0, _)) = sets.first() else { return Ok(false) };
    let k = w0.cols;
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || sets.len() > 4
        || !(1..=16).contains(&m)
        || k < 32
        || !k.is_multiple_of(32)
        || x.dtype() != DType::BF16
        || !x.binding().1.is_multiple_of(4)
        || u32::try_from(k).is_err()
        || m.checked_mul(k / 4).is_none_or(|n| n > i32::MAX as usize)
        || ctx.max_workgroup_invocations() < 128
    {
        return Ok(false);
    }
    let weight_ok = |w: &QWeight| {
        w.ty == GgmlType::Q8_0
            && w.layout == QWeightLayout::Q8_0NaxTile16x32
            && w.cols == k
            && w.mlx.is_none()
            && u32::try_from(w.rows).is_ok()
            && crate::kernels::glm53::repacked_q8_0_fits_u32(w)
    };
    if !sets
        .iter()
        .all(|(w, y)| weight_ok(w) && matches!(y.dtype(), DType::BF16 | DType::F32))
    {
        return Ok(false);
    }
    ensure!(x.numel() >= m * k, "draft repacked Q8_0 cmat input of {}", x.numel());
    let mut bf_mask = 0u32;
    let mut groups = 0usize;
    let mut total_rows = 0usize;
    for (s, (w, y)) in sets.iter().enumerate() {
        ensure!(
            y.numel() >= m * w.rows,
            "draft repacked Q8_0 cmat output of {}",
            y.numel()
        );
        bf_mask |= u32::from(y.dtype() == DType::BF16) << s;
        groups += w.rows.div_ceil(16);
        total_rows += w.rows;
    }
    let n_blocks = k / 32;
    // Choose Split-K strictly by shape so narrow projections (conv_proj N=512,
    // selector hidden_proj N=256, materialize k/v N=512..1024) saturate all
    // 80 M5 Ultra cores, medium projections (o_proj/down_proj/fc N=2048) hide
    // load latency, and wide projections (q/k/v N=2560, gate/up N=12288) keep
    // barrier overhead minimal.
    let (kernel_name, tg_threads) = if total_rows <= 1024
        && n_blocks >= 16
        && ctx.max_workgroup_invocations() >= 512
    {
        ("dflash2_cmat_q8_0_repacked_sk16", 512)
    } else if ((total_rows <= 2048 && n_blocks >= 64)
        || (total_rows <= 1024 && n_blocks >= 8))
        && ctx.max_workgroup_invocations() >= 256
    {
        ("dflash2_cmat_q8_0_repacked_sk8", 256)
    } else {
        ("dflash2_cmat_q8_0_repacked_sk4", 128)
    };

    let mut bindings = Vec::with_capacity(9);
    bindings.push(x.binding());
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x, |(w, _)| &w.t).binding());
    }
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x, |(_, y)| *y).binding());
    }
    let params = [
        Param::U32(k as u32),
        Param::U32(m as u32),
        Param::U32(n_blocks as u32),
        Param::U32(sets.first().map_or(0, |(w, _)| w.rows) as u32),
        Param::U32(sets.get(1).map_or(0, |(w, _)| w.rows) as u32),
        Param::U32(sets.get(2).map_or(0, |(w, _)| w.rows) as u32),
        Param::U32(sets.get(3).map_or(0, |(w, _)| w.rows) as u32),
        Param::U32(k as u32),
        Param::U32(0),
        Param::U32(bf_mask),
    ];
    let p = ctx.pipeline(kernel_name, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_with(
        &p,
        &bindings,
        &params,
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (tg_threads, 1, 1) },
    )?;
    Ok(true)
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/dflash2.rs"]
mod tests;
