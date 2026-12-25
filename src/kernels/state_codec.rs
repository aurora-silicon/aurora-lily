//! INT8 block-32 codec for cached GDN recurrent states (Splash `StateCodec`).
//!
//! Each GDN layer's running FP32 state holds `rows` value rows (across all
//! value heads) of `columns` key dimensions (`columns % 32 == 0`). Cached in
//! [`CachedStates::Int8`] form, each layer stores:
//! - `rows * columns` signed INT8 codes, row by row
//! - `rows * (columns / 32)` BF16 scale words (little-endian `u16`) right
//!   after the codes, at `scales_offset = rows * columns`.
//!
//! For `GDN_HEAD_DIM = 128`, each layer drops from `512 * rows` bytes (FP32)
//! to `136 * rows` bytes (INT8 + BF16 scales), a 3.76x memory and disk-tier
//! reduction. Arithmetic matches Splash `runtime/metal/kernels/common/state_codec.h`:
//! block scale is `bf16_rne(amax / 127.0)` (or quiet NaN `0x7FC0` when any
//! element in the 32-value block is Inf/NaN), and codes are
//! `clamp(round_ties_even(x / bf16_value(scale)), -127, 127)`.
//!
//! The server checks at start that a live state encoded here and a snapshot
//! encoded on the GPU are the same bytes. Vulkan lets a division be off by
//! 2.5 ULP, so `state_codec.comp` corrects its rounded quotient by the
//! remainder. The correctly rounded division here needs no correction: a scale
//! has 8 significant bits, so no quotient is rounded onto or across a tie.

use anyhow::{Result, ensure};

use crate::metal::{Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

/// Values sharing one BF16 scale in a cached GDN recurrent state row.
pub const STATE_CODEC_BLOCK: usize = 32;

/// Values handled by one thread of the codec GPU kernels (half a block).
pub const STATE_CODEC_THREAD_VALUES: usize = 16;

/// Quiet BF16 NaN stored as a block scale whenever any value in the block is
/// Inf or NaN.
pub const STATE_CODEC_NAN_SCALE: u16 = 0x7FC0;

const SOURCE: &str = "";
const TG: usize = 256;

/// Storage format for cached GDN recurrent-state checkpoints (`--cached-states`,
/// overridden by `LILY_CACHED_STATES`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CachedStates {
    /// Uncompressed FP32 recurrent-state snapshots (pre-StateCodec format).
    Exact,
    /// Block-32 INT8 codes with BF16 scales (~3.76x smaller than FP32).
    #[default]
    Int8,
}

impl CachedStates {
    /// The name `--cached-states` and `LILY_CACHED_STATES` accept.
    pub fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Int8 => "int8",
        }
    }

    /// Reads `LILY_CACHED_STATES` (`exact` or `int8`) if set.
    pub fn from_env() -> Result<Option<Self>> {
        std::env::var("LILY_CACHED_STATES").ok().map(|v| v.parse()).transpose()
    }
}

impl std::str::FromStr for CachedStates {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "exact" => Ok(Self::Exact),
            "int8" => Ok(Self::Int8),
            other => {
                anyhow::bail!("unknown cached states format {other:?} (exact or int8)")
            }
        }
    }
}

/// Byte offset of the BF16 scale array inside one encoded layer.
pub const fn state_codec_scales_offset(rows: usize, columns: usize) -> usize {
    rows * columns
}

/// Total byte length of one encoded layer (`rows * columns` INT8 codes plus
/// `rows * (columns / 32) * 2` BF16 scale bytes).
pub const fn state_codec_layer_bytes(rows: usize, columns: usize) -> usize {
    state_codec_scales_offset(rows, columns) + rows * (columns / STATE_CODEC_BLOCK) * 2
}

/// Shape description for encoding/decoding `layers` GDN recurrent states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateCodecShape {
    pub layers: usize,
    pub rows: usize,
    pub columns: usize,
    pub state_layer_bytes: usize,
    pub codes_layer_bytes: usize,
}

impl StateCodecShape {
    /// Tightly packed shape for `layers` layers of FP32 `[rows, columns]`.
    pub const fn packed(layers: usize, rows: usize, columns: usize) -> Self {
        Self {
            layers,
            rows,
            columns,
            state_layer_bytes: rows * columns * std::mem::size_of::<f32>(),
            codes_layer_bytes: state_codec_layer_bytes(rows, columns),
        }
    }

    pub const fn state_bytes(&self) -> usize {
        self.rows * self.columns * std::mem::size_of::<f32>()
    }

    pub const fn codes_bytes(&self) -> usize {
        state_codec_layer_bytes(self.rows, self.columns)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.layers > 0
                && self.rows > 0
                && self.columns > 0
                && self.columns.is_multiple_of(STATE_CODEC_BLOCK),
            "invalid state codec shape: layers={}, rows={}, columns={}",
            self.layers,
            self.rows,
            self.columns
        );
        ensure!(
            self.state_layer_bytes >= self.state_bytes()
                && self.codes_layer_bytes >= self.codes_bytes(),
            "state codec layer stride too small: state {} < {} or codes {} < {}",
            self.state_layer_bytes,
            self.state_bytes(),
            self.codes_layer_bytes,
            self.codes_bytes()
        );
        Ok(())
    }
}

fn encode_params(shape: &StateCodecShape) -> [u8; 32] {
    let threads_per_layer = (shape.rows * shape.columns) / STATE_CODEC_THREAD_VALUES;
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&(shape.state_layer_bytes as u64).to_le_bytes());
    out[8..16].copy_from_slice(&(shape.codes_layer_bytes as u64).to_le_bytes());
    out[16..24].copy_from_slice(
        &(state_codec_scales_offset(shape.rows, shape.columns) as u64).to_le_bytes(),
    );
    out[24..28].copy_from_slice(&(threads_per_layer as u32).to_le_bytes());
    out
}

/// Rounds `f` to BF16 bits using round-to-nearest-even (matching `common.glsl`).
#[inline]
pub fn bf16_bits_rne(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return (u >> 16) as u16;
    }
    let r = u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1);
    (r >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// CPU reference: quantizes a single FP32 layer `[rows, columns]` into its
/// packed INT8 + BF16-scale byte representation.
pub fn quantize_f32_to_codec_bytes(
    values: &[f32],
    rows: usize,
    columns: usize,
) -> Result<Vec<u8>> {
    ensure!(
        columns > 0 && columns.is_multiple_of(STATE_CODEC_BLOCK),
        "columns {columns} must be a positive multiple of {STATE_CODEC_BLOCK}"
    );
    ensure!(
        values.len() == rows * columns,
        "expected {} values for [{rows}, {columns}], got {}",
        rows * columns,
        values.len()
    );
    let mut out = vec![0u8; state_codec_layer_bytes(rows, columns)];
    quantize_f32_into_codec_bytes(values, rows, columns, &mut out)?;
    Ok(out)
}

/// CPU reference: quantizes a single FP32 layer into a pre-allocated slice.
pub fn quantize_f32_into_codec_bytes(
    values: &[f32],
    rows: usize,
    columns: usize,
    out: &mut [u8],
) -> Result<()> {
    ensure!(
        columns > 0 && columns.is_multiple_of(STATE_CODEC_BLOCK),
        "columns {columns} must be a positive multiple of {STATE_CODEC_BLOCK}"
    );
    let n = rows * columns;
    let scales_off = state_codec_scales_offset(rows, columns);
    let total = state_codec_layer_bytes(rows, columns);
    ensure!(values.len() == n, "expected {n} values, got {}", values.len());
    ensure!(out.len() == total, "expected {total} output bytes, got {}", out.len());

    let (codes, scales) = out.split_at_mut(scales_off);
    for (block_idx, chunk) in values.chunks_exact(STATE_CODEC_BLOCK).enumerate() {
        let mut amax = 0u32;
        for &v in chunk {
            amax = amax.max(v.to_bits() & 0x7FFF_FFFF);
        }
        let scale_bits = if amax < 0x7F80_0000 {
            bf16_bits_rne(f32::from_bits(amax) * (1.0 / 127.0))
        } else {
            STATE_CODEC_NAN_SCALE
        };
        let wide = bf16_bits_to_f32(scale_bits);
        let code_dst = &mut codes
            [block_idx * STATE_CODEC_BLOCK..(block_idx + 1) * STATE_CODEC_BLOCK];
        if amax < 0x7F80_0000 && wide > 0.0 {
            for (dst, &v) in code_dst.iter_mut().zip(chunk) {
                let q = (v / wide).round_ties_even().clamp(-127.0, 127.0) as i8;
                *dst = q as u8;
            }
        } else {
            code_dst.fill(0);
        }
        scales[block_idx * 2..block_idx * 2 + 2]
            .copy_from_slice(&scale_bits.to_le_bytes());
    }
    Ok(())
}

/// CPU helper: quantizes raw little-endian FP32 bytes (e.g. from a live
/// `Tensor::raw_bytes()`) without allocating an intermediate `Vec<f32>`.
pub fn quantize_f32_bytes_to_codec_bytes(
    raw_f32: &[u8],
    rows: usize,
    columns: usize,
) -> Result<Vec<u8>> {
    ensure!(
        columns > 0 && columns.is_multiple_of(STATE_CODEC_BLOCK),
        "columns {columns} must be a positive multiple of {STATE_CODEC_BLOCK}"
    );
    let n = rows * columns;
    ensure!(
        raw_f32.len() == n * 4,
        "expected {} raw f32 bytes, got {}",
        n * 4,
        raw_f32.len()
    );
    let scales_off = state_codec_scales_offset(rows, columns);
    let mut out = vec![0u8; state_codec_layer_bytes(rows, columns)];
    let (codes, scales) = out.split_at_mut(scales_off);
    for (block_idx, chunk) in raw_f32.chunks_exact(STATE_CODEC_BLOCK * 4).enumerate() {
        let mut amax = 0u32;
        for b in chunk.chunks_exact(4) {
            let u = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            amax = amax.max(u & 0x7FFF_FFFF);
        }
        let scale_bits = if amax < 0x7F80_0000 {
            bf16_bits_rne(f32::from_bits(amax) * (1.0 / 127.0))
        } else {
            STATE_CODEC_NAN_SCALE
        };
        let wide = bf16_bits_to_f32(scale_bits);
        let code_dst = &mut codes
            [block_idx * STATE_CODEC_BLOCK..(block_idx + 1) * STATE_CODEC_BLOCK];
        if amax < 0x7F80_0000 && wide > 0.0 {
            for (dst, b) in code_dst.iter_mut().zip(chunk.chunks_exact(4)) {
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let q = (v / wide).round_ties_even().clamp(-127.0, 127.0) as i8;
                *dst = q as u8;
            }
        } else {
            code_dst.fill(0);
        }
        scales[block_idx * 2..block_idx * 2 + 2]
            .copy_from_slice(&scale_bits.to_le_bytes());
    }
    Ok(out)
}

/// CPU reference: dequantizes one packed INT8 + BF16-scale layer back to FP32.
pub fn dequantize_codec_bytes_to_f32(
    encoded: &[u8],
    rows: usize,
    columns: usize,
) -> Result<Vec<f32>> {
    ensure!(
        columns > 0 && columns.is_multiple_of(STATE_CODEC_BLOCK),
        "columns {columns} must be a positive multiple of {STATE_CODEC_BLOCK}"
    );
    let scales_off = state_codec_scales_offset(rows, columns);
    let total = state_codec_layer_bytes(rows, columns);
    ensure!(
        encoded.len() == total,
        "expected {total} encoded bytes, got {}",
        encoded.len()
    );
    let (codes, scales) = encoded.split_at(scales_off);
    let mut out = vec![0.0f32; rows * columns];
    for (block_idx, (dst, src)) in out
        .chunks_exact_mut(STATE_CODEC_BLOCK)
        .zip(codes.chunks_exact(STATE_CODEC_BLOCK))
        .enumerate()
    {
        let scale_bits =
            u16::from_le_bytes([scales[block_idx * 2], scales[block_idx * 2 + 1]]);
        if (scale_bits & 0x7F80) == 0x7F80 {
            dst.fill(f32::from_bits(0x7FC0_0000));
            continue;
        }
        let scale = bf16_bits_to_f32(scale_bits);
        for (o, &c) in dst.iter_mut().zip(src) {
            *o = (c as i8 as f32) * scale;
        }
    }
    Ok(out)
}

/// Quantizes `layers` contiguous/strided FP32 recurrent-state layers into
/// `codes` in a single GPU dispatch.
pub fn quantize_f32_layers(
    ctx: &MetalContext,
    state: &Tensor,
    codes: &Tensor,
    shape: StateCodecShape,
) -> Result<()> {
    shape.validate()?;
    let need_state = (shape.layers - 1) * shape.state_layer_bytes + shape.state_bytes();
    let need_codes = (shape.layers - 1) * shape.codes_layer_bytes + shape.codes_bytes();
    ensure!(
        state.byte_len() >= need_state && codes.byte_len() >= need_codes,
        "state_codec buffer too small"
    );
    let params_bytes = encode_params(&shape);
    let params = Tensor::from_bytes(ctx, &params_bytes, &[32], DType::I8)?;
    let threads_per_layer = (shape.rows * shape.columns) / STATE_CODEC_THREAD_VALUES;
    let pipeline = ctx.pipeline("state_quantize_f32", SOURCE, MslVersion::V3_1)?;
    let pass = ctx.begin()?;
    pass.dispatch_with(
        &pipeline,
        &[state.binding(), codes.binding(), params.binding()],
        &[] as &[Param<'_>],
        Grid::Threadgroups {
            groups: (threads_per_layer.div_ceil(TG), shape.layers, 1),
            threadgroup: (TG, 1, 1),
        },
    )?;
    pass.commit_wait()
}

/// Dequantizes `layers` contiguous/strided encoded layers back into FP32 in a
/// single GPU dispatch.
pub fn dequantize_f32_layers(
    ctx: &MetalContext,
    codes: &Tensor,
    state: &Tensor,
    shape: StateCodecShape,
) -> Result<()> {
    shape.validate()?;
    let need_state = (shape.layers - 1) * shape.state_layer_bytes + shape.state_bytes();
    let need_codes = (shape.layers - 1) * shape.codes_layer_bytes + shape.codes_bytes();
    ensure!(
        state.byte_len() >= need_state && codes.byte_len() >= need_codes,
        "state_codec buffer too small"
    );
    let params_bytes = encode_params(&shape);
    let params = Tensor::from_bytes(ctx, &params_bytes, &[32], DType::I8)?;
    let threads_per_layer = (shape.rows * shape.columns) / STATE_CODEC_THREAD_VALUES;
    let pipeline = ctx.pipeline("state_dequantize_f32", SOURCE, MslVersion::V3_1)?;
    let pass = ctx.begin()?;
    pass.dispatch_with(
        &pipeline,
        &[codes.binding(), state.binding(), params.binding()],
        &[] as &[Param<'_>],
        Grid::Threadgroups {
            groups: (threads_per_layer.div_ceil(TG), shape.layers, 1),
            threadgroup: (TG, 1, 1),
        },
    )?;
    pass.commit_wait()
}

/// Quantizes `states.len()` separate FP32 GDN layer tensors into one contiguous
/// packed `codes` tensor (`states.len() * state_codec_layer_bytes(rows, cols)`)
/// in a single GPU dispatch.
pub fn quantize_f32_ptrs(
    ctx: &MetalContext,
    states: &[&Tensor],
    codes: &Tensor,
    rows: usize,
    columns: usize,
) -> Result<()> {
    let shape = StateCodecShape::packed(states.len(), rows, columns);
    shape.validate()?;
    ensure!(
        codes.byte_len() >= shape.layers * shape.codes_layer_bytes,
        "state_codec codes buffer too small: {} < {}",
        codes.byte_len(),
        shape.layers * shape.codes_layer_bytes
    );
    let mut ptr_bytes = Vec::with_capacity(states.len() * 8);
    for t in states {
        ensure!(
            t.dtype() == DType::F32 && t.byte_len() == shape.state_bytes(),
            "state_codec expects FP32 state of {} bytes, got {:?} {} bytes",
            shape.state_bytes(),
            t.dtype(),
            t.byte_len()
        );
        let (buf, off) = t.binding();
        ptr_bytes.extend_from_slice(&(buf.address() + off as u64).to_le_bytes());
    }
    let ptrs = Tensor::from_bytes(ctx, &ptr_bytes, &[ptr_bytes.len()], DType::I8)?;
    let params_bytes = encode_params(&shape);
    let params = Tensor::from_bytes(ctx, &params_bytes, &[32], DType::I8)?;
    let threads_per_layer = (rows * columns) / STATE_CODEC_THREAD_VALUES;
    let pipeline = ctx.pipeline("state_quantize_f32_ptrs", SOURCE, MslVersion::V3_1)?;
    let pass = ctx.begin()?;
    pass.dispatch_with(
        &pipeline,
        &[ptrs.binding(), codes.binding(), params.binding()],
        &[] as &[Param<'_>],
        Grid::Threadgroups {
            groups: (threads_per_layer.div_ceil(TG), shape.layers, 1),
            threadgroup: (TG, 1, 1),
        },
    )?;
    pass.commit_wait()
}

/// Dequantizes one contiguous packed `codes` tensor back into `states.len()`
/// separate FP32 GDN layer tensors in a single GPU dispatch.
pub fn dequantize_f32_ptrs(
    ctx: &MetalContext,
    codes: &Tensor,
    states: &[&Tensor],
    rows: usize,
    columns: usize,
) -> Result<()> {
    let shape = StateCodecShape::packed(states.len(), rows, columns);
    shape.validate()?;
    ensure!(
        codes.byte_len() >= shape.layers * shape.codes_layer_bytes,
        "state_codec codes buffer too small: {} < {}",
        codes.byte_len(),
        shape.layers * shape.codes_layer_bytes
    );
    let mut ptr_bytes = Vec::with_capacity(states.len() * 8);
    for t in states {
        ensure!(
            t.dtype() == DType::F32 && t.byte_len() == shape.state_bytes(),
            "state_codec expects FP32 state of {} bytes, got {:?} {} bytes",
            shape.state_bytes(),
            t.dtype(),
            t.byte_len()
        );
        let (buf, off) = t.binding();
        ptr_bytes.extend_from_slice(&(buf.address() + off as u64).to_le_bytes());
    }
    let ptrs = Tensor::from_bytes(ctx, &ptr_bytes, &[ptr_bytes.len()], DType::I8)?;
    let params_bytes = encode_params(&shape);
    let params = Tensor::from_bytes(ctx, &params_bytes, &[32], DType::I8)?;
    let threads_per_layer = (rows * columns) / STATE_CODEC_THREAD_VALUES;
    let pipeline =
        ctx.pipeline("state_dequantize_f32_ptrs", SOURCE, MslVersion::V3_1)?;
    let pass = ctx.begin()?;
    pass.dispatch_with(
        &pipeline,
        &[codes.binding(), ptrs.binding(), params.binding()],
        &[] as &[Param<'_>],
        Grid::Threadgroups {
            groups: (threads_per_layer.div_ceil(TG), shape.layers, 1),
            threadgroup: (TG, 1, 1),
        },
    )?;
    pass.commit_wait()
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/state_codec.rs"]
mod tests;
