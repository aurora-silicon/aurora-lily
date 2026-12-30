//! Qwen Sparse Attention: the lightning indexer (query prep, raw-key cache,
//! block keys, block scores, top-k block selection) and the split-K sparse
//! attention over the selected tokens.

use anyhow::{Result, ensure};

use crate::kernels::attention::{self, Kv, KvFormat};
use crate::kernels::{MROPE_SECTION, Pos, Rope, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";
const TG: usize = 256;
/// Largest split (attended tokens per threadgroup) of the sparse attention
/// kernel: its threadgroup arrays are sized for it.
pub const QSA_SPLIT_MAX: usize = 256;
/// Split for batched sub-batches (prefill), where the query count already
/// supplies the threadgroups.
pub const QSA_SPLIT_BATCHED: usize = 256;
/// Split for small batches (decode, verify): a single query with the
/// batched split is 18 threadgroups on a 40-core GPU.
pub const QSA_SPLIT_SMALL: usize = 64;
/// Smallest split allowed (`LILY_QSA_SPLIT`); the scratch is sized for it.
pub const QSA_SPLIT_MIN: usize = 32;
/// Batches up to this many rows take the small-batch split plan (matches
/// `GEMV_MAX_ROWS_WIDE` so speculative verify passes up to 7 drafts keep one
/// uniform split plan across `m = 1..=8`).
pub const QSA_SMALL_ROWS: usize = 8;
/// Query heads the split kernel folds per K/V pass (`QSA_HPP` in the shader).
pub const QSA_HEADS_PER_PASS: usize = 4;
/// Threads of the per-query selection threadgroup.
const SELECT_TG: usize = 512;
/// Indexer head dimension the kernels are written for.
pub const INDEXER_D: usize = 128;
/// Attention head dimension the sparse kernel is written for.
const ATTN_D: usize = 256;
/// Fewest rows of a raw-key ring: the deepest speculative rollback (256
/// verified rows and 15 drafts) and an open block fit several times over.
const RAW_KEY_RING_MIN: usize = 1024;

/// Rows of the raw-key ring of a session fed at most `chunk` tokens at once.
///
/// Raw indexer keys are read only until their block's key is pooled, so the
/// store is a ring: token `p` lives in row `p % rows`. Two chunks keep the
/// rows of the open block before a chunk clear of the chunk's own rows.
pub fn raw_key_ring_rows(chunk: usize) -> usize {
    (2 * chunk).max(RAW_KEY_RING_MIN).next_power_of_two()
}

/// The mask that takes a token position to its row of the raw-key ring
/// `keys`, for a pass that writes `rows` consecutive tokens. A pass may write
/// at most half the ring and a block may span at most the other half
/// ([`qsa_block_keys`]), so no pass overwrites the open block it completes.
pub(crate) fn raw_key_mask(keys: &Tensor, rows: usize) -> Result<u32> {
    ensure!(
        keys.shape().len() == 2
            && keys.shape()[1] == INDEXER_D
            && keys.dtype() == DType::BF16,
        "raw indexer keys must be BF16 [rows, {INDEXER_D}]"
    );
    let ring = keys.shape()[0];
    ensure!(ring.is_power_of_two(), "raw-key ring of {ring} rows");
    ensure!(2 * rows <= ring, "{rows} tokens do not fit a raw-key ring of {ring} rows");
    Ok(u32::try_from(ring - 1)?)
}

/// Where the raw keys of tokens `first .. first + n` lie in a ring of `ring`
/// rows: up to two `(ring row, offset from first, rows)` spans.
pub(crate) fn raw_key_spans(
    first: usize,
    n: usize,
    ring: usize,
) -> impl Iterator<Item = (usize, usize, usize)> {
    debug_assert!(n <= ring);
    let row = first % ring;
    let head = n.min(ring - row);
    [(row, 0, head), (0, head, n - head)].into_iter().filter(|span| span.2 > 0)
}

/// Complete blocks visible to a query at `pos` (its causal window is `pos+1`).
pub fn visible_blocks(pos: usize, ratio: usize) -> usize {
    (pos + 1) / ratio
}

/// Tokens a query at `pos` attends once `n_blocks` blocks were selected.
pub fn attended_tokens(pos: usize, ratio: usize, n_blocks: usize) -> usize {
    let tail_start = visible_blocks(pos, ratio) * ratio;
    n_blocks * ratio + (pos + 1 - tail_start)
}

/// Splits of `split` tokens the sparse kernel needs for the longest
/// possible selection.
pub fn sparse_splits(k_max: usize, ratio: usize, split: usize) -> usize {
    (k_max * ratio + ratio - 1).div_ceil(split)
}

/// How one [`qsa_attention`] dispatch is cut: `split` attended tokens per
/// threadgroup and `head_groups` threadgroups per KV head (each covering
/// [`QSA_HEADS_PER_PASS`] query heads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseSplitPlan {
    pub split: usize,
    pub head_groups: usize,
}

impl SparseSplitPlan {
    /// The plan for `qb` queries over a GQA group of `group` heads: small
    /// batches take the fine split and the head split (`LILY_QSA_SPLIT`
    /// overrides the token count, `LILY_QSA_HEAD_SPLIT=0` the head split),
    /// batched sub-batches keep one split of [`QSA_SPLIT_BATCHED`].
    pub fn for_rows(qb: usize, group: usize) -> Self {
        if qb > QSA_SMALL_ROWS {
            return Self { split: QSA_SPLIT_BATCHED, head_groups: 1 };
        }
        let k = crate::env_tuning::knobs();
        let head_groups =
            if k.qsa_head_split { group.div_ceil(QSA_HEADS_PER_PASS) } else { 1 };
        Self { split: k.qsa_split, head_groups }
    }

    pub fn splits(self, k_max: usize, ratio: usize) -> usize {
        sparse_splits(k_max, ratio, self.split)
    }
}

/// `(query, split)` slots the split scratch of a scratch for up to `qb`
/// queries must hold: the batched plan over all of them, or the finest
/// small-batch plan over a small batch, whichever is larger.
pub fn split_scratch_slots(qb: usize, k_max: usize, ratio: usize) -> usize {
    (qb * sparse_splits(k_max, ratio, QSA_SPLIT_BATCHED))
        .max(qb.min(QSA_SMALL_ROWS) * sparse_splits(k_max, ratio, QSA_SPLIT_MIN))
}

/// `q[m, h, :] = rope(rmsnorm(qk[m, h*D..]) * (1 + w))` for sequence index
/// `base_pos + m`, at the rotary position `rope` derives from it (see
/// [`crate::kernels::attention::rope_neox`]).
#[allow(clippy::too_many_arguments)]
pub fn qsa_prep_q<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qk: &Tensor,
    w: &Tensor,
    q: &Tensor,
    n_heads: usize,
    rot: usize,
    base_pos: impl Into<Pos<'t>>,
    theta: f32,
    eps: f32,
    rope: Rope<'_>,
) -> Result<()> {
    let base_pos = base_pos.into();
    let d = INDEXER_D;
    ensure!(
        qk.dtype() == DType::BF16 && qk.numel().is_multiple_of((n_heads + 1) * d),
        "qk must be BF16 [M, (NH+1)*D]"
    );
    let m = qk.numel() / ((n_heads + 1) * d);
    ensure!(
        w.numel() == d && w.dtype() == DType::BF16,
        "q norm weight must be BF16 [D]"
    );
    ensure!(
        q.numel() == m * n_heads * d && q.dtype() == DType::BF16,
        "q must be BF16 [M, NH, D]"
    );
    ensure!(rot.is_multiple_of(2) && rot <= d, "bad rotary dim {rot}");
    let grid =
        Grid::Threadgroups { groups: (m * n_heads, 1, 1), threadgroup: (d, 1, 1) };
    match rope {
        Rope::Delta(delta) => {
            let delta = Rope::delta_i32(delta)?.to_ne_bytes();
            let pipeline = ctx.pipeline("qsa_prep_q_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[qk.binding(), w.binding(), q.binding()],
                &[
                    Param::U32(d as u32),
                    Param::U32(n_heads as u32),
                    Param::U32(rot as u32),
                    base_pos.param(),
                    Param::F32(theta),
                    Param::F32(eps),
                    Param::Bytes(&delta),
                ],
                grid,
            )
        }
        Rope::Rows { positions, base } => {
            let pos_base =
                Rope::check_rows(positions, base, base_pos.min, base_pos.max, m)?;
            let pipeline =
                ctx.pipeline("qsa_prep_q_mrope_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[qk.binding(), w.binding(), q.binding(), positions.binding()],
                &[
                    Param::U32(d as u32),
                    Param::U32(n_heads as u32),
                    Param::U32(rot as u32),
                    base_pos.param(),
                    Param::F32(theta),
                    Param::F32(eps),
                    Param::U32(pos_base as u32),
                    Param::U32((3 * MROPE_SECTION[1]) as u32),
                    Param::U32((3 * MROPE_SECTION[2]) as u32),
                ],
                grid,
            )
        }
    }
}

/// Appends the raw indexer keys of `qk` (`[M, (NH+1)*D]`) to the ring `cache`
/// (`[raw_key_ring_rows, D]`).
pub fn qsa_scatter_keys<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qk: &Tensor,
    cache: &Tensor,
    n_heads: usize,
    base_pos: impl Into<Pos<'t>>,
) -> Result<()> {
    let base_pos = base_pos.into();
    let d = INDEXER_D;
    ensure!(
        qk.dtype() == DType::BF16 && qk.numel().is_multiple_of((n_heads + 1) * d),
        "qk must be BF16 [M, (NH+1)*D]"
    );
    let m = qk.numel() / ((n_heads + 1) * d);
    let ring_mask = raw_key_mask(cache, m)?;
    let pipeline = ctx.pipeline("qsa_scatter_keys_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[qk.binding(), cache.binding()],
        &[
            Param::U32(d as u32),
            Param::U32(n_heads as u32),
            base_pos.param(),
            Param::U32(ring_mask),
        ],
        Grid::Threads { grid: (d, m, 1), threadgroup: (d, 1, 1) },
    )
}

/// Builds block keys `first_block .. first_block + count` from the raw-key
/// ring, each roped at the rotary position `rope` derives from its first
/// token's sequence index `block * ratio`. Both bounds may be GPU-supplied
/// (bounded): the grid covers the largest count and threadgroups past the
/// actual count exit.
#[allow(clippy::too_many_arguments)]
pub fn qsa_block_keys<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: &Tensor,
    w: &Tensor,
    blocks: &Tensor,
    ratio: usize,
    first_block: impl Into<Pos<'t>>,
    count: impl Into<Pos<'t>>,
    rot: usize,
    theta: f32,
    eps: f32,
    rope: Rope<'_>,
) -> Result<()> {
    let (first_block, count) = (first_block.into(), count.into());
    if count.max == 0 {
        return Ok(());
    }
    let d = INDEXER_D;
    let ring_mask = raw_key_mask(cache, ratio)?;
    ensure!(
        blocks.shape().len() == 2
            && blocks.shape()[1] == d
            && blocks.dtype() == DType::BF16,
        "blocks must be BF16 [max_blocks, D]"
    );
    ensure!(
        count.max * ratio <= cache.shape()[0],
        "block keys read more rows than the raw-key ring holds"
    );
    ensure!(
        first_block.max + count.max <= blocks.shape()[0],
        "block key store overflow"
    );
    ensure!(
        w.numel() == d && w.dtype() == DType::BF16,
        "k norm weight must be BF16 [D]"
    );
    let grid = Grid::Threadgroups { groups: (count.max, 1, 1), threadgroup: (d, 1, 1) };
    match rope {
        Rope::Delta(delta) => {
            let delta = Rope::delta_i32(delta)?.to_ne_bytes();
            let pipeline =
                ctx.pipeline("qsa_block_keys_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.binding(), w.binding(), blocks.binding()],
                &[
                    Param::U32(d as u32),
                    Param::U32(ratio as u32),
                    first_block.param(),
                    Param::U32(rot as u32),
                    Param::F32(theta),
                    Param::F32(eps),
                    count.param(),
                    Param::Bytes(&delta),
                    Param::U32(ring_mask),
                ],
                grid,
            )
        }
        Rope::Rows { positions, base } => {
            // The last block's first token must have a position row; the
            // first block's must not lie before the buffer.
            let last_first_token = (first_block.max + count.max - 1) * ratio;
            let pos_base = Rope::check_rows(
                positions,
                base,
                first_block.min * ratio,
                last_first_token,
                1,
            )?;
            let pipeline =
                ctx.pipeline("qsa_block_keys_mrope_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.binding(), w.binding(), blocks.binding(), positions.binding()],
                &[
                    Param::U32(d as u32),
                    Param::U32(ratio as u32),
                    first_block.param(),
                    Param::U32(rot as u32),
                    Param::F32(theta),
                    Param::F32(eps),
                    count.param(),
                    Param::U32(pos_base as u32),
                    Param::U32((3 * MROPE_SECTION[1]) as u32),
                    Param::U32((3 * MROPE_SECTION[2]) as u32),
                    Param::U32(ring_mask),
                ],
                grid,
            )
        }
    }
}

/// Blocks per threadgroup of the tensor-op scores kernel (`QSA_SCORE_BN`).
const SCORE_NAX_BN: usize = 128;
/// Batches of at least this many queries score on the tensor ops; smaller
/// ones (decode, verify) keep the scalar kernel.
pub const SCORE_NAX_MIN_ROWS: usize = 16;

/// `LILY_QSA_SCORES`: `nax64` (default when `qb >= 64` on matrix-unit GPUs),
/// `nax16` (16-row matrix-unit kernel), or `scalar`.
#[inline]
fn score_route_nax() -> bool {
    crate::env_tuning::knobs().qsa_scores.allows_nax()
}

#[inline]
fn score_route_nax64() -> bool {
    crate::env_tuning::knobs().qsa_scores.allows_nax64()
}

/// `LILY_QSA_BALLOT=0` restores the legacy 4-pass 256-bin radix top-k select.
#[inline]
fn select_ballot_enabled() -> bool {
    crate::env_tuning::knobs().qsa_ballot
}

/// `LILY_QSA_Q8Q=1` opts into INT8-query sparse QSA attention on Q8 KV caches.
/// Default is off on G17D (measured 2026-12-24 on `ewb-m5u` Qwen4-35B-A3B:
/// `qsa_attn_split_q8q` via `dotPacked4x8EXT` was +20-25% slower than `q8`
/// and `qsa_attn_union_nax_q8q` was slower than `q8` while shifting the 16K
/// digest; keeping `q8` default also preserves bit-exact Q8==BF16 parity).
#[inline]
fn qsa_q8q_enabled() -> bool {
    crate::env_tuning::knobs().qsa_q8q
}

/// Whether QSA prefill should stage quantized KV into the BF16 staging buffer
/// before running [`qsa_attention_query`].
///
/// On 80-core M5 Ultra (`G17D`) with `KvFormat::Q8`, bypassing the full-cache
/// BF16 dequantization pass and reading Q8 directly inside
/// `qsa_attn_union_nax_q8` wins across 4K..32K prefill (`+0.42%` at 4K,
/// `+0.99%` at 8K, `+2.14%` / `-39.6 ms` at 16K, `+0.79%` at 32K, measured
/// 2026-12-25 on `ewb-m5u`) with bit-identical digests (`qsa_bf16_finite`
/// matches `kv_dequant_q8` bit for bit). `KvFormat::Q4` and `KvFormat::Nvfp4`
/// have no native tensor-op union kernel and must retain BF16 staging
/// (disabling it falls back to scalar `qsa_attn_split_{q4,nvfp4}`, regressing
/// 8K/16K prefill by `-15%` to `-32%`). `LILY_QSA_STAGE_BF16=1` / `=0`
/// explicitly overrides this default.
pub fn qsa_stage_bf16_default(ctx: &MetalContext, kv_format: KvFormat) -> bool {
    qsa_stage_bf16_for(
        ctx.is_m5_ultra(),
        kv_format,
        crate::env_tuning::knobs().qsa_stage_bf16,
    )
}

pub(crate) fn qsa_stage_bf16_for(
    is_m5_ultra: bool,
    kv_format: KvFormat,
    env_override: Option<bool>,
) -> bool {
    if let Some(force) = env_override {
        return force;
    }
    match kv_format {
        KvFormat::Bf16 => false,
        KvFormat::Q8 => !is_m5_ultra,
        KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => true,
    }
}

/// `scores[qi, b]` for every block visible to query `qi` at `base_pos + qi`;
/// `nb_max` is the score row stride (blocks visible to the last query).
#[allow(clippy::too_many_arguments)]
pub fn qsa_scores<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    blocks: &Tensor,
    scores: &Tensor,
    n_heads: usize,
    nb_max: usize,
    base_pos: impl Into<Pos<'t>>,
    ratio: usize,
) -> Result<()> {
    let base_pos = base_pos.into();
    let d = INDEXER_D;
    ensure!(n_heads <= 4, "scores kernel stages at most 4 indexer heads");
    ensure!(
        q.dtype() == DType::BF16 && q.numel().is_multiple_of(n_heads * d),
        "q must be BF16 [QB, NH, D]"
    );
    let qb = q.numel() / (n_heads * d);
    ensure!(
        nb_max > 0 && blocks.shape()[0] >= nb_max,
        "block keys shorter than nb_max"
    );
    ensure!(
        scores.numel() >= qb * nb_max && scores.dtype() == DType::F32,
        "scores must be F32 [QB, nb_max]"
    );
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    if cfg!(target_os = "linux")
        && ctx.matrix_units()
        && n_heads == 4
        && qb >= 64
        && score_route_nax64()
    {
        let q_tiles = qb.div_ceil(64);
        // One 32-block tile per workgroup maximizes parallelism across G17D
        // (80c) and G17C (40c) without reloading Q across loop steps.
        let steps = 1usize;
        let pipeline = ctx.pipeline("qsa_scores_nax_64", SOURCE, MslVersion::V4_0)?;
        return pass.dispatch_with(
            &pipeline,
            &[q.binding(), blocks.binding(), scores.binding()],
            &[
                Param::U32(nb_max as u32),
                base_pos.param(),
                Param::U32(ratio as u32),
                Param::F32(inv_sqrt_d),
                Param::U32(qb as u32),
                Param::U32(steps as u32),
            ],
            Grid::Threadgroups {
                groups: (nb_max.div_ceil(steps * 32), q_tiles, 1),
                threadgroup: (256, 1, 1),
            },
        );
    }
    if ctx.matrix_units()
        && n_heads == 4
        && qb >= SCORE_NAX_MIN_ROWS
        && score_route_nax()
    {
        let pipeline = ctx.pipeline("qsa_scores_nax", SOURCE, MslVersion::V4_0)?;
        return pass.dispatch_with(
            &pipeline,
            &[q.binding(), blocks.binding(), scores.binding()],
            &[
                Param::U32(nb_max as u32),
                base_pos.param(),
                Param::U32(ratio as u32),
                Param::F32(inv_sqrt_d),
                Param::U32(qb as u32),
            ],
            Grid::Threadgroups {
                groups: (nb_max.div_ceil(SCORE_NAX_BN), qb.div_ceil(16), 1),
                threadgroup: (128, 1, 1),
            },
        );
    }
    let pipeline = ctx.pipeline("qsa_scores_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[q.binding(), blocks.binding(), scores.binding()],
        &[
            Param::U32(d as u32),
            Param::U32(n_heads as u32),
            Param::U32(nb_max as u32),
            base_pos.param(),
            Param::U32(ratio as u32),
            Param::F32(inv_sqrt_d),
        ],
        Grid::Threadgroups {
            groups: (nb_max.div_ceil(TG), qb, 1),
            threadgroup: (TG, 1, 1),
        },
    )
}

/// Top-`k_max` visible blocks per query (ascending block order) into `sel`
/// (`U32 [QB, k_max]`) with counts in `n_sel` (`U32 [QB]`).
#[allow(clippy::too_many_arguments)]
pub fn qsa_select_blocks<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scores: &Tensor,
    sel: &Tensor,
    n_sel: &Tensor,
    qb: usize,
    nb_max: usize,
    base_pos: impl Into<Pos<'t>>,
    ratio: usize,
    k_max: usize,
) -> Result<()> {
    let base_pos = base_pos.into();
    ensure!(
        scores.numel() >= qb * nb_max && scores.dtype() == DType::F32,
        "scores must be F32 [QB, nb_max]"
    );
    ensure!(
        sel.numel() >= qb * k_max && sel.dtype() == DType::U32,
        "sel must be U32 [QB, k_max]"
    );
    ensure!(
        n_sel.numel() >= qb && n_sel.dtype() == DType::U32,
        "n_sel must be U32 [QB]"
    );
    let name = if cfg!(target_os = "linux")
        && (!select_ballot_enabled() || ctx.max_workgroup_shared_memory() < 16_464)
    {
        "qsa_select_blocks_legacy"
    } else {
        "qsa_select_blocks"
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[scores.binding(), sel.binding(), n_sel.binding()],
        &[
            Param::U32(nb_max as u32),
            base_pos.param(),
            Param::U32(ratio as u32),
            Param::U32(k_max as u32),
        ],
        Grid::Threadgroups { groups: (qb, 1, 1), threadgroup: (SELECT_TG, 1, 1) },
    )
}

/// Split scratch for [`qsa_attention`]: `partials` F32 with at least
/// `QB * NQ * splits * D` elements (indexed `[QB*NQ, splits, D]`), `stats`
/// F32 with at least `QB * NQ * splits * 2` (see [`split_scratch_slots`]).
pub struct SparseSplitScratch<'a> {
    pub partials: &'a Tensor,
    pub stats: &'a Tensor,
}

/// Sparse GQA attention of `qb` queries (`q`: `[QB, NQ, D]`, query `qi` at
/// position `base_pos + qi`) over their selected blocks plus tail, writing
/// `out` (`[QB, NQ, D]`), under the split plan for `qb` rows.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    sel: &Tensor,
    n_sel: &Tensor,
    out: &Tensor,
    scratch: &SparseSplitScratch<'_>,
    qb: usize,
    k_max: usize,
    ratio: usize,
    base_pos: impl Into<Pos<'t>>,
    scale: f32,
) -> Result<()> {
    let (k_cache, v_cache) = (k_cache.into(), v_cache.into());
    let kvh = k_cache.shape().0;
    ensure!(
        qb > 0 && q.numel().is_multiple_of(qb * ATTN_D),
        "q must be BF16 [QB, NQ, D]"
    );
    let nq = q.numel() / (qb * ATTN_D);
    ensure!(nq.is_multiple_of(kvh) && kvh > 0, "NQ {nq} not a multiple of KVH {kvh}");
    let plan = SparseSplitPlan::for_rows(qb, nq / kvh);
    qsa_attention_with(
        ctx, pass, q, k_cache, v_cache, sel, n_sel, out, scratch, qb, k_max, ratio,
        base_pos, scale, plan,
    )
}

/// [`qsa_attention`] with Qwen4's BF16 output gate folded into the
/// split-combine dispatch (`sdpa_decode_combine_bf16_gate[_bits]`), writing
/// directly to `gated_out` and eliminating the separate `sigmoid_mul_bf16`
/// dispatch and barrier (bit-identical to unfused).
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_bf16_gated<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    sel: &Tensor,
    n_sel: &Tensor,
    gate: &Tensor,
    gated_out: &Tensor,
    out_scratch: &Tensor,
    scratch: &SparseSplitScratch<'_>,
    qb: usize,
    k_max: usize,
    ratio: usize,
    base_pos: impl Into<Pos<'t>>,
    scale: f32,
) -> Result<()> {
    let (k_cache, v_cache) = (k_cache.into(), v_cache.into());
    let kvh = k_cache.shape().0;
    ensure!(
        qb > 0 && q.numel().is_multiple_of(qb * ATTN_D),
        "q must be BF16 [QB, NQ, D]"
    );
    let nq = q.numel() / (qb * ATTN_D);
    ensure!(nq.is_multiple_of(kvh) && kvh > 0, "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(
        gate.numel() == q.numel()
            && gate.dtype() == DType::BF16
            && gated_out.numel() == q.numel()
            && gated_out.dtype() == DType::BF16,
        "gate/gated_out must match q as BF16"
    );
    let plan = SparseSplitPlan::for_rows(qb, nq / kvh);
    #[cfg(target_os = "linux")]
    if ctx.max_workgroup_invocations() >= 256 {
        return qsa_attention_named_inner(
            ctx,
            pass,
            q,
            k_cache,
            v_cache,
            sel,
            n_sel,
            gated_out,
            Some(gate),
            scratch,
            qb,
            k_max,
            ratio,
            base_pos,
            scale,
            plan,
            None,
        );
    }
    qsa_attention_with(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        sel,
        n_sel,
        out_scratch,
        scratch,
        qb,
        k_max,
        ratio,
        base_pos,
        scale,
        plan,
    )?;
    pass.level_barrier(&[out_scratch])?;
    crate::kernels::elementwise::sigmoid_mul_bf16(
        ctx,
        pass,
        gate,
        out_scratch,
        gated_out,
    )
}

/// [`qsa_attention`] under an explicit split plan.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_with<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    sel: &Tensor,
    n_sel: &Tensor,
    out: &Tensor,
    scratch: &SparseSplitScratch<'_>,
    qb: usize,
    k_max: usize,
    ratio: usize,
    base_pos: impl Into<Pos<'t>>,
    scale: f32,
    plan: SparseSplitPlan,
) -> Result<()> {
    qsa_attention_named(
        ctx, pass, q, k_cache, v_cache, sel, n_sel, out, scratch, qb, k_max, ratio,
        base_pos, scale, plan, None,
    )
}

/// [`qsa_attention_with`] through the given `(split, combine)` kernel names
/// (timing variants share the shipped kernels' bindings and grids); `None`
/// takes the shipped ones.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_named<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    sel: &Tensor,
    n_sel: &Tensor,
    out: &Tensor,
    scratch: &SparseSplitScratch<'_>,
    qb: usize,
    k_max: usize,
    ratio: usize,
    base_pos: impl Into<Pos<'t>>,
    scale: f32,
    plan: SparseSplitPlan,
    names: Option<(&'static str, &'static str)>,
) -> Result<()> {
    qsa_attention_named_inner(
        ctx, pass, q, k_cache, v_cache, sel, n_sel, out, None, scratch, qb, k_max,
        ratio, base_pos, scale, plan, names,
    )
}

#[allow(clippy::too_many_arguments)]
fn qsa_attention_named_inner<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    sel: &Tensor,
    n_sel: &Tensor,
    out: &Tensor,
    bf16_gate: Option<&Tensor>,
    scratch: &SparseSplitScratch<'_>,
    qb: usize,
    k_max: usize,
    ratio: usize,
    base_pos: impl Into<Pos<'t>>,
    scale: f32,
    plan: SparseSplitPlan,
    names: Option<(&'static str, &'static str)>,
) -> Result<()> {
    let base_pos = base_pos.into();
    let (k_cache, v_cache) = (k_cache.into(), v_cache.into());
    let format = Kv::pair_format(&k_cache, &v_cache)?;
    // The timing variants read bf16 caches.
    ensure!(
        names.is_none() || format == KvFormat::Bf16,
        "named split kernels take bf16 caches"
    );
    let (kvh, max_seq, d) = k_cache.shape();
    ensure!(d == ATTN_D, "sparse attention is compiled for head dim {ATTN_D}, got {d}");
    ensure!(
        q.dtype() == DType::BF16 && q.numel().is_multiple_of(qb * d),
        "q must be BF16 [QB, NQ, D]"
    );
    let nq = q.numel() / (qb * d);
    ensure!(
        nq.is_multiple_of(kvh) && nq / kvh <= 32,
        "NQ {nq} not a small multiple of KVH {kvh}"
    );
    let group = nq / kvh;
    ensure!(out.numel() == q.numel() && out.dtype() == DType::BF16, "out must match q");
    ensure!(
        sel.numel() >= qb * k_max && sel.dtype() == DType::U32,
        "sel must be U32 [QB, k_max]"
    );
    ensure!(
        n_sel.numel() >= qb && n_sel.dtype() == DType::U32,
        "n_sel must be U32 [QB]"
    );
    ensure!(base_pos.max + qb <= max_seq, "queries exceed the cache");
    ensure!(
        (QSA_SPLIT_MIN..=QSA_SPLIT_MAX).contains(&plan.split)
            && plan.split.is_multiple_of(32),
        "split of {} tokens: the kernel takes 32..={QSA_SPLIT_MAX} in steps of 32",
        plan.split
    );
    ensure!(
        plan.head_groups == 1 || plan.head_groups == group.div_ceil(QSA_HEADS_PER_PASS),
        "{} head groups for a GQA group of {group}: 1 or ceil(group / {QSA_HEADS_PER_PASS})",
        plan.head_groups
    );
    let splits = plan.splits(k_max, ratio);
    ensure!(
        scratch.partials.numel() >= qb * nq * splits * d
            && scratch.partials.dtype() == DType::F32,
        "sparse partials scratch too small"
    );
    ensure!(
        scratch.stats.numel() >= qb * nq * splits * 2
            && scratch.stats.dtype() == DType::F32,
        "sparse stats scratch too small"
    );
    let combine = if bf16_gate.is_some() {
        if cfg!(target_os = "linux") && !ctx.matrix_units() {
            "sdpa_decode_combine_bf16_gate_bits"
        } else {
            "sdpa_decode_combine_bf16_gate"
        }
    } else if cfg!(target_os = "linux") && !ctx.matrix_units() {
        "sdpa_decode_combine_bits"
    } else {
        "sdpa_decode_combine"
    };
    let use_split_q8q = cfg!(target_os = "linux")
        && format == KvFormat::Q8
        && ctx.integer_dot_product()
        && ctx.shader_int8()
        && qsa_q8q_enabled();
    let (split_name, combine_name) = names.unwrap_or(match format {
        KvFormat::Bf16 => ("qsa_attn_split_bf16", combine),
        KvFormat::Q8 if use_split_q8q => ("qsa_attn_split_q8q", combine),
        KvFormat::Q8 => ("qsa_attn_split_q8", combine),
        KvFormat::Q4 => ("qsa_attn_split_q4", combine),
        KvFormat::Nvfp4 => ("qsa_attn_split_nvfp4", combine),
        KvFormat::Nvfp4H => ("qsa_attn_split_nvfp4h", combine),
    });
    let stage1 = ctx.pipeline(split_name, SOURCE, MslVersion::V3_1)?;
    let scales;
    let mut buffers =
        vec![q.binding(), k_cache.values.binding(), v_cache.values.binding()];
    if format != KvFormat::Bf16 {
        scales = [k_cache.scales()?, v_cache.scales()?];
        buffers.extend(scales.iter().map(|t| t.binding()));
    }
    buffers.extend(Kv::side_bindings(&k_cache, &v_cache));
    buffers.extend([
        sel.binding(),
        n_sel.binding(),
        scratch.partials.binding(),
        scratch.stats.binding(),
    ]);
    pass.dispatch_with(
        &stage1,
        &buffers,
        &[
            Param::U32(d as u32),
            Param::U32(max_seq as u32),
            Param::U32(group as u32),
            Param::U32(splits as u32),
            Param::U32(k_max as u32),
            Param::U32(ratio as u32),
            base_pos.param(),
            Param::F32(scale),
            Param::U32(nq as u32),
            Param::U32(plan.split as u32),
            Param::U32(plan.head_groups as u32),
        ],
        Grid::Threadgroups {
            groups: (kvh * plan.head_groups, splits, qb),
            threadgroup: (TG, 1, 1),
        },
    )?;
    pass.level_barrier(&[scratch.partials, scratch.stats])?;
    let combine = ctx.pipeline(combine_name, attention::SOURCE, MslVersion::V3_1)?;
    if let Some(gate) = bf16_gate {
        return pass.dispatch_at(
            &combine,
            &[
                scratch.partials.binding(),
                scratch.stats.binding(),
                gate.binding(),
                out.binding(),
            ],
            &[&u32_bytes(d), &u32_bytes(splits)],
            Grid::Threadgroups { groups: (qb * nq, 1, 1), threadgroup: (TG, 1, 1) },
        );
    }
    pass.dispatch_at(
        &combine,
        &[scratch.partials.binding(), scratch.stats.binding(), out.binding()],
        &[&u32_bytes(d), &u32_bytes(splits)],
        Grid::Threadgroups { groups: (qb * nq, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

// --- Sparse attention of a prefill sub-batch ---------------------------------------

/// How the batched path attends past the dense limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseAttnRoute {
    /// The per-query split kernel (`qsa_attn_split_bf16`).
    Split,
    /// The per-query tensor-op kernel over each query's own selection
    /// (`qsa_attn_gqa_nax`): one threadgroup per (query, KV head).
    Query,
}

impl SparseAttnRoute {
    /// `LILY_QSA_ROUTE`: `query` (the default, see docs/architecture.md) or
    /// `split` (the decode-style split kernel for every sub-batch).
    #[inline]
    pub fn from_env() -> Self {
        match crate::env_tuning::knobs().qsa_route {
            crate::env_tuning::QsaRouteMode::Query => Self::Query,
            crate::env_tuning::QsaRouteMode::Split => Self::Split,
        }
    }

    /// The route for a sub-batch of `rows` queries: batches under
    /// [`QSA_QUERY_MIN_ROWS`] (decode, the verify pass) keep the split
    /// kernel, whose splits fill the GPU where two threadgroups per query
    /// would not.
    pub fn for_rows(self, rows: usize) -> Self {
        match self {
            Self::Query if rows >= QSA_QUERY_MIN_ROWS => self,
            _ => Self::Split,
        }
    }
}

/// Sub-batches of at least this many queries take the per-query tensor-op
/// kernel.
pub const QSA_QUERY_MIN_ROWS: usize = 16;
/// Threads of the per-query attention threadgroup (two simdgroups, one per
/// half of the head dimension).
const QSA_GQA_THREADS: usize = 64;
/// Query heads a KV head's group may have: the kernel's tensor-op rows.
const QSA_GQA_ROWS: usize = 16;
/// Workgroup threads of the 8x8x8 cooperative-matrix per-query sparse
/// attention kernels (`vulkan/qsa_m8.comp`).
pub(crate) const QSA_M8_THREADS: usize = 256;
/// Shared-memory footprint (bytes) of `qsa_attn_union_nax[_q8]`:
/// `u_q_tile` (8192) + `u_s_tile` (8192) + `u_p_tile` (4096) + row stats /
/// merge ring buffers / step token arrays (1784) = 22,264 B (~21.7 KiB).
const QSA_UNION_SHARED_BYTES: usize = 22_264;
/// Exact workgroup shared-memory footprint (bytes) of `qsa_attn_gqa_m8[_q8]`:
/// `fa_q` (8*260*2 = 4160) + `fa_kv` (64*68*2 = 8704) + `fa_p` (8*68*2 = 1088)
/// + `fa_s` (8*64*4 = 2048) + `fa_sum`/`fa_corr` (64) + `fa_tok` (256)
///   = 16320 B.
pub(crate) const QSA_M8_SHARED_BYTES: usize = 16_320;

/// Pure capability and limits gate for the 8x8x8 BF16 cooperative-matrix
/// per-query sparse attention kernels (`vulkan/qsa_m8.comp`).
pub(crate) fn qsa_attention_m8_eligible(
    matrix_units: bool,
    matrix8_bf16: bool,
    max_workgroup_invocations: usize,
    max_workgroup_shared_memory: usize,
    subgroup_arithmetic_vote: bool,
) -> bool {
    !matrix_units
        && matrix8_bf16
        && max_workgroup_invocations >= QSA_M8_THREADS
        && max_workgroup_shared_memory >= QSA_M8_SHARED_BYTES
        && subgroup_arithmetic_vote
}

/// Whether this device runs the 8x8x8 cooperative-matrix per-query sparse
/// attention kernels (`qsa_attn_gqa_m8` / `qsa_attn_gqa_m8_q8`).
pub fn qsa_attention_m8_supported(ctx: &MetalContext) -> bool {
    cfg!(target_os = "linux")
        && qsa_attention_m8_eligible(
            ctx.matrix_units(),
            ctx.matrix8_bf16(),
            ctx.max_workgroup_invocations(),
            ctx.max_workgroup_shared_memory(),
            ctx.subgroup_arithmetic_vote(),
        )
}

/// Sparse GQA attention of `qb` queries (`q`: `[QB, NQ, D]`, query `qi` at
/// position `base_pos + qi`) over each query's own selected blocks plus its
/// tail (`sel`/`n_sel` from [`qsa_select_blocks`]), writing `out`: one
/// threadgroup per (query, KV head) with the group's query heads as the rows
/// of one tensor-op tile, K and V read from the cache into the operands.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_query<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    sel: &Tensor,
    n_sel: &Tensor,
    out: &Tensor,
    qb: usize,
    k_max: usize,
    ratio: usize,
    base_pos: impl Into<Pos<'t>>,
    scale: f32,
) -> Result<()> {
    let base_pos = base_pos.into();
    let (k_cache, v_cache) = (k_cache.into(), v_cache.into());
    let format = Kv::pair_format(&k_cache, &v_cache)?;
    let (kvh, max_seq, d) = k_cache.shape();
    ensure!(d == ATTN_D, "sparse attention is compiled for head dim {ATTN_D}, got {d}");
    ensure!(
        qb > 0 && q.dtype() == DType::BF16 && q.numel().is_multiple_of(qb * d),
        "q must be BF16 [QB, NQ, D]"
    );
    let nq = q.numel() / (qb * d);
    ensure!(
        nq > 0 && nq.is_multiple_of(kvh) && nq / kvh <= QSA_GQA_ROWS,
        "NQ {nq} over KVH {kvh}: the per-query kernel takes groups of 1..={QSA_GQA_ROWS}"
    );
    ensure!(out.numel() == q.numel() && out.dtype() == DType::BF16, "out must match q");
    ensure!(
        sel.numel() >= qb * k_max && sel.dtype() == DType::U32,
        "sel must be U32 [QB, k_max]"
    );
    ensure!(
        n_sel.numel() >= qb && n_sel.dtype() == DType::U32,
        "n_sel must be U32 [QB]"
    );
    ensure!(base_pos.max + qb <= max_seq, "queries exceed the cache");
    let group = nq / kvh;
    ensure!(
        !matches!(format, KvFormat::Nvfp4 | KvFormat::Nvfp4H | KvFormat::Q4),
        "qsa_attention_query expects bf16/q8 caches (stage q4/nvfp4 to bf16 or use qsa_attention)"
    );
    #[cfg(target_os = "linux")]
    {
        let kv_align = if format == KvFormat::Q8 { 8 } else { 16 };
        if qsa_attention_m8_supported(ctx)
            && q.binding().1.is_multiple_of(16)
            && out.binding().1.is_multiple_of(4)
            && k_cache.values.binding().1.is_multiple_of(kv_align)
            && v_cache.values.binding().1.is_multiple_of(kv_align)
            && (format == KvFormat::Bf16 || ctx.shader_int8())
        {
            let h_tiles = group.div_ceil(8);
            let name = match format {
                KvFormat::Bf16 => "qsa_attn_gqa_m8",
                KvFormat::Q8 => "qsa_attn_gqa_m8_q8",
                KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
                    unreachable!("q4/nvfp4 staged to bf16 or routed to split")
                }
            };
            let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
            let scales;
            let mut buffers =
                vec![q.binding(), k_cache.values.binding(), v_cache.values.binding()];
            if format == KvFormat::Q8 {
                scales = [k_cache.scales()?, v_cache.scales()?];
                buffers.extend(scales.iter().map(|t| t.binding()));
            }
            buffers.extend([sel.binding(), n_sel.binding(), out.binding()]);
            return pass.dispatch_with(
                &pipeline,
                &buffers,
                &[
                    Param::U32(max_seq as u32),
                    Param::U32(group as u32),
                    Param::U32(k_max as u32),
                    Param::U32(ratio as u32),
                    base_pos.param(),
                    Param::F32(scale),
                    Param::U32(nq as u32),
                ],
                Grid::Threadgroups {
                    groups: (kvh * h_tiles, qb, 1),
                    threadgroup: (QSA_M8_THREADS, 1, 1),
                },
            );
        }
    }
    let max_qt = (16 / group).clamp(1, 2);
    let env_qt: Option<usize> = crate::env_tuning::knobs().qsa_union_qtile;
    let use_union = cfg!(target_os = "linux")
        && ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 256
        && ctx.max_workgroup_shared_memory() >= QSA_UNION_SHARED_BYTES
        && qb >= 2
        && env_qt != Some(0);
    if use_union {
        let q_tile = env_qt.unwrap_or(max_qt).clamp(1, max_qt);
        let use_q8q = cfg!(target_os = "linux")
            && format == KvFormat::Q8
            && ctx.matrix16_int8()
            && qsa_q8q_enabled();
        let name = match format {
            KvFormat::Bf16 => "qsa_attn_union_nax",
            KvFormat::Q8 if use_q8q => "qsa_attn_union_nax_q8q",
            KvFormat::Q8 => "qsa_attn_union_nax_q8",
            KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
                unreachable!("q4/nvfp4 staged to bf16 or routed to split")
            }
        };
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V4_0)?;
        let scales;
        let mut buffers =
            vec![q.binding(), k_cache.values.binding(), v_cache.values.binding()];
        if format == KvFormat::Q8 {
            scales = [k_cache.scales()?, v_cache.scales()?];
            buffers.extend(scales.iter().map(|t| t.binding()));
        }
        buffers.extend([sel.binding(), n_sel.binding(), out.binding()]);
        return pass.dispatch_with(
            &pipeline,
            &buffers,
            &[
                Param::U32(max_seq as u32),
                Param::U32(group as u32),
                Param::U32(k_max as u32),
                Param::U32(ratio as u32),
                base_pos.param(),
                Param::F32(scale),
                Param::U32(nq as u32),
                Param::U32(qb as u32),
                Param::U32(q_tile as u32),
            ],
            Grid::Threadgroups {
                groups: (kvh, qb.div_ceil(q_tile), 1),
                threadgroup: (256, 1, 1),
            },
        );
    }
    let use_q8q = cfg!(target_os = "linux")
        && format == KvFormat::Q8
        && ctx.matrix16_int8()
        && qsa_q8q_enabled();
    let name = match format {
        KvFormat::Bf16 => "qsa_attn_gqa_nax",
        KvFormat::Q8 if use_q8q => "qsa_attn_gqa_nax_q8q",
        KvFormat::Q8 => "qsa_attn_gqa_nax_q8",
        KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
            unreachable!("q4/nvfp4 staged to bf16 or routed to split")
        }
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V4_0)?;
    let scales;
    let mut buffers =
        vec![q.binding(), k_cache.values.binding(), v_cache.values.binding()];
    if format == KvFormat::Q8 {
        scales = [k_cache.scales()?, v_cache.scales()?];
        buffers.extend(scales.iter().map(|t| t.binding()));
    }
    buffers.extend([sel.binding(), n_sel.binding(), out.binding()]);
    pass.dispatch_with(
        &pipeline,
        &buffers,
        &[
            Param::U32(max_seq as u32),
            Param::U32(group as u32),
            Param::U32(k_max as u32),
            Param::U32(ratio as u32),
            base_pos.param(),
            Param::F32(scale),
            Param::U32(nq as u32),
        ],
        Grid::Threadgroups {
            groups: (kvh, qb, 1),
            threadgroup: (QSA_GQA_THREADS, 1, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/qsa.rs"]
pub(crate) mod tests;
