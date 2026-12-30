//! The hardened NVFP4 attention K/V cache (`--kv-cache nvfp4h`, Qwen4).
//!
//! The rows are stored as in [`KvFormat::Nvfp4`] (E2M1 codes, one E4M3 scale
//! per 16 values), with three changes against the outliers that 4 bits
//! handle worst:
//!
//! - **Key mean.** Keys share a large common part. Its mean over the first
//!   [`KVH_RECENT`] rows after the sinks is taken out of every key before
//!   quantization, and its product with the query is added back to the score.
//! - **Hadamard rotation.** Each row is stored through a 256-point
//!   Walsh-Hadamard transform `H`, which spreads an outlier channel over all
//!   blocks. `H` is orthogonal, so `<q, k> = <H q, H k>`.
//! - **Rows kept in bf16.** The first [`KVH_SINK`] tokens (attention sinks)
//!   and a ring of the newest [`KVH_RECENT`].
//!
//! The additions live in one *side store* per cache whose size does not
//! depend on the context: a header, the mean, the bf16 rows.
//!
//! What keeps a session exact when it is cut back, forked, or saved:
//!
//! - Every row goes to the quantized store when it is written, also while the
//!   ring holds it. Nothing moves on eviction, and a ring row that a rejected
//!   draft overwrote is still there in 4 bits.
//! - `raw_start` in the header is the first row the ring holds without a gap.
//!   Writers keep it on the GPU, so a position that only the GPU knows works,
//!   and it travels with the side store in copies and files.
//! - The mean is fixed once row `KVH_SINK + KVH_RECENT - 1` is written. No
//!   row is read quantized before that, and any fixed mean is exact.
//! - The mean of the rotary dims is turned to the row's *sequence index*, by
//!   the writer and the reader alike, whatever position RoPE gave the key. An
//!   image prompt (3-axis positions, then an offset) therefore needs no
//!   per-row record. Its rotary mean is only smaller, as its keys add up less.

use anyhow::{Result, ensure};

use crate::kernels::Pos;
use crate::kernels::attention::{Kv, KvFormat};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// Head dim the kernels are written for: one subgroup of 32 holds a row.
pub const KVH_D: usize = 256;
/// First tokens of a sequence that stay in bf16.
pub const KVH_SINK: usize = 16;
/// Newest tokens that stay in bf16, and the rows the key mean is taken over.
pub const KVH_RECENT: usize = 256;
/// Rows after which the key mean is fixed.
pub const KVH_FREEZE: usize = KVH_SINK + KVH_RECENT;
/// Rotary dims of a key (Qwen4: a quarter of the head dim).
pub const KVH_ROT: usize = 64;

const HEADER_WORDS: usize = 16;
const HEADER_ROT: usize = 1;
const HEADER_THETA: usize = 2;
const HEADER_HEADS: usize = 3;

/// 32-bit words of the side store of one cache of `heads` K/V heads.
fn side_words(heads: usize) -> usize {
    HEADER_WORDS + heads * KVH_D + heads * KVH_FREEZE * KVH_D / 2
}

/// Bytes of the side store of one cache of `heads` K/V heads.
pub fn side_bytes(heads: usize) -> usize {
    side_words(heads) * DType::U32.size()
}

/// An empty side store, without a mean (a V cache).
pub(crate) fn side_zeros(ctx: &MetalContext, heads: usize, d: usize) -> Result<Tensor> {
    ensure!(d == KVH_D, "an nvfp4h cache needs head dim {KVH_D}, not {d}");
    let side = Tensor::zeros(ctx, &[1, side_words(heads)], DType::U32)?;
    write_header(&side, HEADER_HEADS, heads as u32)?;
    Ok(side)
}

/// Makes `side` the store of a K cache whose keys get RoPE over `rot` dims.
pub(crate) fn side_set_rope(side: &Tensor, rot: usize, theta: f32) -> Result<()> {
    ensure!(rot == KVH_ROT, "an nvfp4h cache needs {KVH_ROT} rotary dims, not {rot}");
    write_header(side, HEADER_ROT, rot as u32)?;
    write_header(side, HEADER_THETA, theta.to_bits())
}

fn write_header(side: &Tensor, word: usize, value: u32) -> Result<()> {
    side.view(word, &[1])?.write_bytes(&value.to_ne_bytes())
}

fn header_word(side: &Tensor, word: usize) -> u32 {
    let at = word * 4;
    let bytes = &side.contents()[at..at + 4];
    u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

pub(crate) fn check_side(side: &Tensor, heads: usize, d: usize) -> Result<()> {
    ensure!(
        d == KVH_D && side.dtype() == DType::U32 && side.numel() == side_words(heads),
        "nvfp4h side store {:?} {:?} does not fit {heads} heads of dim {d}",
        side.dtype(),
        side.shape()
    );
    Ok(())
}

/// The part of a write of rows `min..max + m` that goes before the freeze,
/// and whether the freeze can be due after it.
fn write_plan(min: usize, max: usize, m: usize) -> (usize, bool) {
    if min >= KVH_FREEZE {
        return (m, false);
    }
    (m.min(KVH_FREEZE - min), max + m >= KVH_FREEZE)
}

/// Appends rows at `pos` through `write(first_row, rows, pos)`, which encodes
/// one writer dispatch, and fixes the key mean in between when the rows pass
/// [`KVH_FREEZE`].
fn append<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: Kv<'_>,
    pos: Pos<'t>,
    m: usize,
    write: impl Fn(usize, usize, Pos<'t>) -> Result<()>,
) -> Result<()> {
    ensure!((1..=65535).contains(&m), "row count {m} exceeds the grid limit");
    ensure!(
        pos.arg.constant().is_some() || m == 1,
        "a GPU-supplied position needs a single row"
    );
    let (heads, max_seq, _) = cache.shape();
    ensure!(
        pos.max + m <= max_seq,
        "positions {}+{m} exceed max_seq {max_seq}",
        pos.max
    );
    let (before, freeze) = write_plan(pos.min, pos.max, m);
    write(0, before, pos)?;
    if freeze {
        let side = cache.side()?;
        // Also ends the level for rows of this cache written before.
        pass.level_barrier(&[side, cache.values])?;
        let pipeline = ctx.pipeline("kv_freeze_nvfp4h", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_with(
            &pipeline,
            &[cache.values.binding(), cache.scales()?.binding(), side.binding()],
            &[Param::U32(max_seq as u32), pos.param(), Param::U32(before as u32)],
            Grid::Threadgroups { groups: (heads, 1, 1), threadgroup: (256, 1, 1) },
        )?;
        pass.level_barrier(&[side, cache.values])?;
    }
    if before < m {
        write(before, m - before, pos.offset(before)?)?;
    }
    Ok(())
}

/// [`crate::kernels::attention::scatter_kv`] for an nvfp4h cache: `rows` are
/// `[M, KVH, D]` bf16, keys after RoPE.
pub(crate) fn scatter<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: Kv<'_>,
    rows: &Tensor,
    pos: Pos<'t>,
) -> Result<()> {
    ensure!(cache.format()? == KvFormat::Nvfp4H, "not an nvfp4h cache");
    let (heads, max_seq, d) = cache.shape();
    let m = rows.numel() / (heads * d);
    let pipeline = ctx.pipeline("kv_scatter_nvfp4h", SOURCE, MslVersion::V3_1)?;
    append(ctx, pass, cache, pos, m, |first, n, pos| {
        pass.dispatch_with(
            &pipeline,
            &[
                cache.values.binding(),
                cache.scales()?.binding(),
                cache.side()?.binding(),
                rows.view(first * heads * d, &[n, heads, d])?.binding(),
            ],
            &[Param::U32(max_seq as u32), pos.param()],
            Grid::Threadgroups { groups: (heads, n, 1), threadgroup: (32, 1, 1) },
        )
    })
}

/// [`crate::kernels::attention::k_norm_rope_scatter_decode`] for an nvfp4h
/// cache, for any number of rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn k_norm_rope_scatter<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k: &Tensor,
    w: &Tensor,
    cache: Kv<'_>,
    rot: usize,
    pos: Pos<'t>,
    theta: f32,
    eps: f32,
    rope_delta: i32,
) -> Result<()> {
    ensure!(cache.format()? == KvFormat::Nvfp4H, "not an nvfp4h cache");
    let side = cache.side()?;
    ensure!(
        header_word(side, HEADER_ROT) as usize == rot
            && header_word(side, HEADER_THETA) == theta.to_bits(),
        "the nvfp4h key cache was made for another RoPE"
    );
    let (heads, max_seq, d) = cache.shape();
    let m = k.numel() / (heads * d);
    let pipeline =
        ctx.pipeline("k_norm_rope_scatter_nvfp4h", SOURCE, MslVersion::V3_1)?;
    append(ctx, pass, cache, pos, m, |first, n, pos| {
        pass.dispatch_with(
            &pipeline,
            &[
                cache.values.binding(),
                cache.scales()?.binding(),
                side.binding(),
                k.view(first * heads * d, &[n, heads, d])?.binding(),
                w.binding(),
            ],
            &[
                Param::U32(max_seq as u32),
                pos.param(),
                Param::F32(eps),
                Param::U32(rope_delta as u32),
            ],
            Grid::Threadgroups { groups: (heads, n, 1), threadgroup: (32, 1, 1) },
        )
    })
}

/// Rows `0..len` of an nvfp4h cache as bf16 into `out` (`[KVH, out_cap, D]`,
/// `out_cap >= len`), the staging the matrix kernels read. `len` may not pass
/// the last row written.
pub fn kv_dequant_nvfp4h<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
) -> Result<()> {
    let cache = cache.into();
    ensure!(cache.format()? == KvFormat::Nvfp4H, "dequantizing a cache not nvfp4h");
    let (heads, max_seq, d) = cache.shape();
    ensure!(
        out.dtype() == DType::BF16
            && out.shape().len() == 3
            && out.shape()[0] == heads
            && out.shape()[2] == d,
        "staging {:?} {:?} does not fit the cache",
        out.dtype(),
        out.shape()
    );
    let out_cap = out.shape()[1];
    ensure!(
        len <= out_cap && len <= max_seq && len <= 65535,
        "dequantizing {len} rows into a staging of {out_cap} from a cache of {max_seq}"
    );
    if len == 0 {
        return Ok(());
    }
    let pipeline = ctx.pipeline("kv_dequant_nvfp4h", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[
            cache.values.binding(),
            cache.scales()?.binding(),
            cache.side()?.binding(),
            out.binding(),
        ],
        &[Param::U32(max_seq as u32), Param::U32(out_cap as u32)],
        Grid::Threadgroups { groups: (heads, len, 1), threadgroup: (32, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/kv_nvfp4h.rs"]
mod tests;
