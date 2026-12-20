//! Zero-copy Borealis <-> ANE surface layout conversion and activation kernels
//! (`vulkan/ane_interop.comp`).

use anyhow::{Context, Result, anyhow, ensure};

use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, GpuBuffer, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// GLSL only (`src/kernels/vulkan/ane_interop.comp`).
const SOURCE: &str = "";

fn checked_u32(val: usize, name: &str) -> Result<usize> {
    u32::try_from(val)
        .with_context(|| format!("ANE interop {name}={val} exceeds u32::MAX"))?;
    Ok(val)
}

fn checked_mul(a: usize, b: usize, ctx: &str) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| anyhow!("ANE interop overflow in {ctx} ({a} * {b})"))
}

fn checked_add(a: usize, b: usize, ctx: &str) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| anyhow!("ANE interop overflow in {ctx} ({a} + {b})"))
}

/// Packs row-major F32 `src` (`[m, channels]`) into an imported ANE FP16 surface
/// `dst` (`[1, channels, 1, chunk_m]` with `row_stride_bytes`-aligned channel rows).
pub fn pack_f32_to_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &GpuBuffer,
    m: usize,
    channels: usize,
    row_stride_bytes: usize,
) -> Result<()> {
    ensure!(m > 0 && channels > 0, "ane_pack_f32_to_f16 empty shape [{m}, {channels}]");
    checked_u32(m, "m")?;
    checked_u32(channels, "channels")?;
    ensure!(
        src.dtype() == DType::F32,
        "ane_pack_f32_to_f16 expects F32 src, got {:?}",
        src.dtype()
    );
    let src_elems = checked_mul(m, channels, "pack src elems")?;
    ensure!(
        src.numel() >= src_elems,
        "ane_pack_f32_to_f16 src too small: {} < {src_elems}",
        src.numel()
    );
    let min_row_bytes = checked_mul(2, m, "pack min row bytes")?;
    let dst_bytes = checked_mul(channels, row_stride_bytes, "pack dst bytes")?;
    ensure!(
        row_stride_bytes.is_multiple_of(2)
            && row_stride_bytes >= min_row_bytes
            && dst.length() >= dst_bytes,
        "ane_pack_f32_to_f16 dst surface too small (len {}, need {dst_bytes})",
        dst.length()
    );
    let row_stride_u16 = checked_u32(row_stride_bytes / 2, "row_stride_u16")?;
    let pipeline = ctx.pipeline("ane_pack_f32_to_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), (dst, 0)],
        &[&u32_bytes(m), &u32_bytes(channels), &u32_bytes(row_stride_u16)],
        Grid::Threadgroups {
            groups: (channels.div_ceil(32), m.div_ceil(32), 1),
            threadgroup: (8, 32, 1),
        },
    )
}

/// Computes `dst[c, r] = fp16(silu(gate[c, r]) * up[up_ch_offset + c, r])`
/// directly between imported ANE FP16 surfaces with zero transpose.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &GpuBuffer,
    gate_stride_bytes: usize,
    up: &GpuBuffer,
    up_stride_bytes: usize,
    up_ch_offset: usize,
    dst: &GpuBuffer,
    dst_stride_bytes: usize,
    m: usize,
    ff: usize,
) -> Result<()> {
    ensure!(m > 0 && ff > 0, "ane_swiglu_f16 empty shape [{m}, {ff}]");
    checked_u32(m, "m")?;
    checked_u32(ff, "ff")?;
    checked_u32(up_ch_offset, "up_ch_offset")?;
    let min_row_bytes = checked_mul(2, m, "swiglu min row bytes")?;
    ensure!(
        gate_stride_bytes.is_multiple_of(2)
            && up_stride_bytes.is_multiple_of(2)
            && dst_stride_bytes.is_multiple_of(2)
            && gate_stride_bytes >= min_row_bytes
            && up_stride_bytes >= min_row_bytes
            && dst_stride_bytes >= min_row_bytes,
        "ane_swiglu_f16 invalid row strides"
    );
    let gate_bytes = checked_mul(ff, gate_stride_bytes, "swiglu gate bytes")?;
    let up_ch_end = checked_add(up_ch_offset, ff, "swiglu up channel end")?;
    let up_bytes = checked_mul(up_ch_end, up_stride_bytes, "swiglu up bytes")?;
    let dst_bytes = checked_mul(ff, dst_stride_bytes, "swiglu dst bytes")?;
    ensure!(
        gate.length() >= gate_bytes
            && up.length() >= up_bytes
            && dst.length() >= dst_bytes,
        "ane_swiglu_f16 surface buffer too small"
    );
    let gate_u16 = checked_u32(gate_stride_bytes / 2, "gate_stride_u16")?;
    let up_u16 = checked_u32(up_stride_bytes / 2, "up_stride_u16")?;
    let dst_u16 = checked_u32(dst_stride_bytes / 2, "dst_stride_u16")?;
    let pipeline = ctx.pipeline("ane_swiglu_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[(gate, 0), (up, 0), (dst, 0)],
        &[
            &u32_bytes(gate_u16),
            &u32_bytes(up_u16),
            &u32_bytes(up_ch_offset),
            &u32_bytes(dst_u16),
        ],
        Grid::Threads { grid: (m, ff, 1), threadgroup: (32, 8, 1) },
    )
}

/// Computes `dst[c, r] = fp16(gelu_erf(src[c, r]))` directly between imported
/// ANE FP16 surfaces with zero transpose.
#[allow(clippy::too_many_arguments)]
pub fn gelu_erf_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &GpuBuffer,
    src_stride_bytes: usize,
    dst: &GpuBuffer,
    dst_stride_bytes: usize,
    m: usize,
    channels: usize,
) -> Result<()> {
    ensure!(m > 0 && channels > 0, "ane_gelu_erf_f16 empty shape [{m}, {channels}]");
    checked_u32(m, "m")?;
    checked_u32(channels, "channels")?;
    let min_row_bytes = checked_mul(2, m, "gelu min row bytes")?;
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && dst_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= min_row_bytes
            && dst_stride_bytes >= min_row_bytes,
        "ane_gelu_erf_f16 invalid row strides"
    );
    let src_bytes = checked_mul(channels, src_stride_bytes, "gelu src bytes")?;
    let dst_bytes = checked_mul(channels, dst_stride_bytes, "gelu dst bytes")?;
    ensure!(
        src.length() >= src_bytes && dst.length() >= dst_bytes,
        "ane_gelu_erf_f16 surface buffer too small"
    );
    let src_u16 = checked_u32(src_stride_bytes / 2, "src_stride_u16")?;
    let dst_u16 = checked_u32(dst_stride_bytes / 2, "dst_stride_u16")?;
    let pipeline = ctx.pipeline("ane_gelu_erf_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[(src, 0), (dst, 0)],
        &[&u32_bytes(src_u16), &u32_bytes(dst_u16)],
        Grid::Threads { grid: (m, channels, 1), threadgroup: (32, 8, 1) },
    )
}

/// Unpacks channels `ch_offset..ch_offset + out_channels` from an imported ANE
/// FP16 surface `src` (`[1, total_c, 1, chunk_m]`) into row-major F32 `dst`
/// (`[m, out_channels]`).
#[allow(clippy::too_many_arguments)]
pub fn unpack_f16_to_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &GpuBuffer,
    src_stride_bytes: usize,
    ch_offset: usize,
    dst: &Tensor,
    m: usize,
    out_channels: usize,
) -> Result<()> {
    ensure!(
        m > 0 && out_channels > 0,
        "ane_unpack_f16_to_f32 empty shape [{m}, {out_channels}]"
    );
    checked_u32(m, "m")?;
    checked_u32(out_channels, "out_channels")?;
    checked_u32(ch_offset, "ch_offset")?;
    ensure!(
        dst.dtype() == DType::F32,
        "ane_unpack_f16_to_f32 expects F32 dst, got {:?}",
        dst.dtype()
    );
    let dst_elems = checked_mul(m, out_channels, "unpack dst elems")?;
    ensure!(
        dst.numel() >= dst_elems,
        "ane_unpack_f16_to_f32 dst too small: {} < {dst_elems}",
        dst.numel()
    );
    let min_row_bytes = checked_mul(2, m, "unpack min row bytes")?;
    let ch_end = checked_add(ch_offset, out_channels, "unpack channel end")?;
    let src_bytes = checked_mul(ch_end, src_stride_bytes, "unpack src bytes")?;
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= min_row_bytes
            && src.length() >= src_bytes,
        "ane_unpack_f16_to_f32 src surface too small (len {}, need {src_bytes})",
        src.length()
    );
    let src_stride_u16 = checked_u32(src_stride_bytes / 2, "src_stride_u16")?;
    let pipeline = ctx.pipeline("ane_unpack_f16_to_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[(src, 0), dst.binding()],
        &[
            &u32_bytes(m),
            &u32_bytes(out_channels),
            &u32_bytes(src_stride_u16),
            &u32_bytes(ch_offset),
        ],
        Grid::Threadgroups {
            groups: (m.div_ceil(32), out_channels.div_ceil(32), 1),
            threadgroup: (8, 32, 1),
        },
    )
}

/// Unpacks channels `ch_offset..ch_offset + out_channels` from an imported ANE
/// FP16 surface `src` (`[1, total_c, 1, chunk_m]`) and accumulates into
/// row-major F32 `dst` (`[m, out_channels]`) in place:
/// `dst[r, c] += float(src[ch_offset + c, r])`.
#[allow(clippy::too_many_arguments)]
pub fn unpack_add_f16_to_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &GpuBuffer,
    src_stride_bytes: usize,
    ch_offset: usize,
    dst: &Tensor,
    m: usize,
    out_channels: usize,
) -> Result<()> {
    ensure!(
        m > 0 && out_channels > 0,
        "ane_unpack_add_f16_to_f32 empty shape [{m}, {out_channels}]"
    );
    checked_u32(m, "m")?;
    checked_u32(out_channels, "out_channels")?;
    checked_u32(ch_offset, "ch_offset")?;
    ensure!(
        dst.dtype() == DType::F32,
        "ane_unpack_add_f16_to_f32 expects F32 dst, got {:?}",
        dst.dtype()
    );
    let dst_elems = checked_mul(m, out_channels, "unpack_add dst elems")?;
    ensure!(
        dst.numel() >= dst_elems,
        "ane_unpack_add_f16_to_f32 dst too small: {} < {dst_elems}",
        dst.numel()
    );
    let min_row_bytes = checked_mul(2, m, "unpack_add min row bytes")?;
    let ch_end = checked_add(ch_offset, out_channels, "unpack_add channel end")?;
    let src_bytes = checked_mul(ch_end, src_stride_bytes, "unpack_add src bytes")?;
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= min_row_bytes
            && src.length() >= src_bytes,
        "ane_unpack_add_f16_to_f32 src surface too small (len {}, need {src_bytes})",
        src.length()
    );
    let src_stride_u16 = checked_u32(src_stride_bytes / 2, "src_stride_u16")?;
    let pipeline =
        ctx.pipeline("ane_unpack_add_f16_to_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[(src, 0), dst.binding()],
        &[
            &u32_bytes(m),
            &u32_bytes(out_channels),
            &u32_bytes(src_stride_u16),
            &u32_bytes(ch_offset),
        ],
        Grid::Threadgroups {
            groups: (m.div_ceil(32), out_channels.div_ceil(32), 1),
            threadgroup: (8, 32, 1),
        },
    )
}

/// Packs row-major BF16 `src` (`[m, channels]`) into an imported ANE FP16
/// surface `dst` (`[1, channels, 1, chunk_m]` with `row_stride_bytes`-aligned
/// channel rows).
pub fn pack_bf16_to_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &GpuBuffer,
    m: usize,
    channels: usize,
    row_stride_bytes: usize,
) -> Result<()> {
    ensure!(
        m > 0 && channels > 0,
        "ane_pack_bf16_to_f16 empty shape [{m}, {channels}]"
    );
    checked_u32(m, "m")?;
    checked_u32(channels, "channels")?;
    ensure!(
        src.dtype() == DType::BF16,
        "ane_pack_bf16_to_f16 expects BF16 src, got {:?}",
        src.dtype()
    );
    let src_elems = checked_mul(m, channels, "pack bf16 src elems")?;
    ensure!(
        src.numel() >= src_elems,
        "ane_pack_bf16_to_f16 src too small: {} < {src_elems}",
        src.numel()
    );
    let min_row_bytes = checked_mul(2, m, "pack bf16 min row bytes")?;
    let dst_bytes = checked_mul(channels, row_stride_bytes, "pack bf16 dst bytes")?;
    ensure!(
        row_stride_bytes.is_multiple_of(2)
            && row_stride_bytes >= min_row_bytes
            && dst.length() >= dst_bytes,
        "ane_pack_bf16_to_f16 dst surface too small (len {}, need {dst_bytes})",
        dst.length()
    );
    let row_stride_u16 = checked_u32(row_stride_bytes / 2, "row_stride_u16")?;
    let pipeline = ctx.pipeline("ane_pack_bf16_to_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), (dst, 0)],
        &[&u32_bytes(m), &u32_bytes(channels), &u32_bytes(row_stride_u16)],
        Grid::Threadgroups {
            groups: (channels.div_ceil(32), m.div_ceil(32), 1),
            threadgroup: (8, 32, 1),
        },
    )
}

/// Unpacks channels `ch_offset..ch_offset + out_channels` from an imported ANE
/// FP16 surface `src` (`[1, total_c, 1, chunk_m]`) into row-major BF16 `dst`
/// (`[m, out_channels]`).
#[allow(clippy::too_many_arguments)]
pub fn unpack_f16_to_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &GpuBuffer,
    src_stride_bytes: usize,
    ch_offset: usize,
    dst: &Tensor,
    m: usize,
    out_channels: usize,
) -> Result<()> {
    ensure!(
        m > 0 && out_channels > 0,
        "ane_unpack_f16_to_bf16 empty shape [{m}, {out_channels}]"
    );
    checked_u32(m, "m")?;
    checked_u32(out_channels, "out_channels")?;
    checked_u32(ch_offset, "ch_offset")?;
    ensure!(
        dst.dtype() == DType::BF16,
        "ane_unpack_f16_to_bf16 expects BF16 dst, got {:?}",
        dst.dtype()
    );
    let dst_elems = checked_mul(m, out_channels, "unpack bf16 dst elems")?;
    ensure!(
        dst.numel() >= dst_elems,
        "ane_unpack_f16_to_bf16 dst too small: {} < {dst_elems}",
        dst.numel()
    );
    let min_row_bytes = checked_mul(2, m, "unpack bf16 min row bytes")?;
    let ch_end = checked_add(ch_offset, out_channels, "unpack bf16 channel end")?;
    let src_bytes = checked_mul(ch_end, src_stride_bytes, "unpack bf16 src bytes")?;
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= min_row_bytes
            && src.length() >= src_bytes,
        "ane_unpack_f16_to_bf16 src surface too small (len {}, need {src_bytes})",
        src.length()
    );
    let src_stride_u16 = checked_u32(src_stride_bytes / 2, "src_stride_u16")?;
    let pipeline = ctx.pipeline("ane_unpack_f16_to_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[(src, 0), dst.binding()],
        &[
            &u32_bytes(m),
            &u32_bytes(out_channels),
            &u32_bytes(src_stride_u16),
            &u32_bytes(ch_offset),
        ],
        Grid::Threadgroups {
            groups: (m.div_ceil(32), out_channels.div_ceil(32), 1),
            threadgroup: (8, 32, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/ane.rs"]
mod tests;
