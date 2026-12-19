//! Pure-Rust H16/H17 dense linear (`conv1x1`) and multi-op subgraph HWX compiler
//! for Linux `accel/ane`.
//!
//! Compiles dense `[M, K] -> [M, N]` linear projections (`Y = X W^T + b`, lowered
//! to 1x1 dense convolutions `[1, K, 1, M] -> [1, N, 1, M]`) as well as fused
//! SwiGLU FFN and GELU-ERF MLP subgraphs directly into Mach-O `.hwx` containers
//! accepted by `drivers/accel/ane/ane_h16_hwx.c` and
//! [`crate::ane::build_sections_from_hwx`], with no external toolchain.
//!
//! Supports FP16, native signed INT8, and native signed INT4 weights with
//! per-tensor or per-channel FP16 scales and optional FP16 bias, automatically
//! splitting wide `N` across multiple NE tasks when single-task channel coverage
//! or 64 KiB per-group kernel chunk limits are exceeded.
//!
//! Portions of the multi-op subgraph lowering, NE LUT table layout, PE2 tiling
//! restrictions, memory planning, monotone synchronization fixpoint, and
//! whole-program S5 hazard verifier are ported from `aurora-silicon/vane` at
//! revision `370e1bea69cdc10672404e9f64a9f49d3629209f` (`Vane/Graph.lean`,
//! `Vane/Lut.lean`, `Vane/Pe.lean`, `Vane/Backend/MemoryPlan.lean`,
//! `Vane/Backend/SyncAndEmit.lean`, `Vane/Verify.lean`), used under the MIT
//! License:
//!
//!   MIT License
//!
//!   Copyright (c) 2026 Bartosz Nitka
//!
//!   Permission is hereby granted, free of charge, to any person obtaining a copy
//!   of this software and associated documentation files (the "Software"), to deal
//!   in the Software without restriction, including without limitation the rights
//!   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//!   copies of the Software, and to permit persons to whom the Software is
//!   furnished to do so, subject to the following conditions:
//!
//!   The above copyright notice and this permission notice shall be included in all
//!   copies or substantial portions of the Software.
//!
//!   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//!   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//!   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//!   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//!   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//!   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//!   SOFTWARE.

use anyhow::{Result, anyhow, bail, ensure};
use half::f16;

use crate::ane::{DRM_ANE_CHIP_H16, DRM_ANE_CHIP_H17, DRM_ANE_H16_SURFACES_MAX};

/// Container, alignment, and task-stream bounds enforced by the Linux `accel/ane`
/// ABI v3 validator (`aurora-silicon/linux`: `drivers/accel/ane/ane_h16_hwx.c`,
/// `ane_h16_tasks.c`, and `ane_h16_program.c`), plus clean-room conservative
/// tiling bounds for single-stage conv1x1 emission:
///
/// Hardware DMA cache-line alignment in bytes for surface row strides and kernel chunks.
pub const DMA_LINE_BYTES: usize = 64;
/// Hardware page / segment VM alignment (16 KiB, `ane_h16_hwx.c`).
pub const PAGE_SIZE: usize = 0x4000;
/// Maximum HWX container file size accepted by `ane_h16_hwx.c` (257 MiB).
pub const MAX_HWX_BYTES: usize = 0x1010_0000;
/// Maximum single segment VM size enforced by `ane_h16_hwx.c` (256 MiB).
const MAX_SEGMENT_VM_BYTES: usize = 0x1000_0000;
/// Maximum total non-guard VM size across segments enforced by `ane_h16_hwx.c` (512 MiB).
const MAX_NON_GUARD_VM_BYTES: usize = 0x2000_0000;
/// Maximum `__TEXT,__text` task stream size enforced by `ane_h16_hwx.c` (384 KiB).
const MAX_TEXT_BYTES: usize = 0x60000;
/// Size of `__TEXT,__const` (16 KiB of zero bytes, `ane_h16_hwx.c`).
const TEXT_CONST_BYTES: usize = 0x4000;
/// Conservative on-chip L2 SRAM tiling budget (2 MiB) used by this emitter to
/// keep generated single-stage conv1x1 input/output tiles within SRAM without
/// spilling; hardware-observed policy bound, not a kernel ABI limit.
const L2_CAPACITY_BYTES: usize = 0x20_0000;
/// Maximum byte length of one NE group's kernel chunk (64 KiB, `ane_h16_tasks.c`).
const MAX_KERNEL_CHUNK_BYTES: usize = 0x10000;
/// Maximum number of output-split tasks (8-bit stage index field, 1..=255).
const MAX_SPLIT_TASKS: usize = 255;

const HWX_MAGIC: u32 = 0xbeefface;
const HWX_CPU_TYPE: u32 = 0x80;
const HWX_FILE_TYPE: u32 = 2;
const HWX_HEADER_FLAGS: u32 = 0x200000;

const LC_SYMTAB: u32 = 2;
const LC_DESCRIPTOR: u32 = 4;
const LC_IDENT: u32 = 8;
const LC_SEGMENT_64: u32 = 0x19;
const LC_BUF_REF: u32 = 0x40;

const DESC_SUBTYPE_TENSOR: u32 = 3;
const DESC_SUBTYPE_PROGRAM: u32 = 4;
const PROG_DESC_LINEAR_SIZE: usize = 0x8a0;
const PROG_DESC_SCRATCH_SIZE: usize = 0x8c0;
const BAR_TABLE_OFFSET_SLOT6: usize = 0x70;

const FP16_ONE_BITS: u32 = 0x3c00;
const LUT_TABLE_BYTES: usize = 128;
const MAX_QUANT_SCALE_PEXP: usize = 30;
const MAX_QUANT_BIAS_SHIFT: usize = 15;

const WKIND_INT8: u32 = 1;
const WKIND_INT4: u32 = 5;

/// Canonical 16-byte signed 4-bit two's-complement decode table for `int4`.
const INT4_DECODE_TABLE: [u8; 16] =
    [0, 1, 2, 3, 4, 5, 6, 7, 248, 249, 250, 251, 252, 253, 254, 255];

/// Supported ANE hardware generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AneTarget {
    H16,
    H17,
}

#[derive(Clone, Copy, Debug)]
struct TargetProfile {
    name: &'static str,
    cpu_subtype: u32,
    default_prologue: u32,
    require_tight_end: bool,
    fvmlib_use_span_size: bool,
    task_header4_base: u32,
    task_header4_edge_bits: u32,
    target_cfg: u32,
    ne_cfg: u32,
    res_dep_code: u32,
    direct_mode_uses_fat: bool,
    conv1x1_cout_shift_bonus: usize,
    replicate_kernel_chunk_slots: bool,
    pe_forbid_k5_last_strip_24: bool,
}

impl TargetProfile {
    fn direct_threshold(&self, fat: usize, sh_max: usize) -> usize {
        let base = if self.direct_mode_uses_fat { 128usize << fat } else { 128usize };
        base >> sh_max
    }

    fn conv1x1_max_cout(&self, f: usize, ocg: usize) -> usize {
        1usize << (f + ocg + self.conv1x1_cout_shift_bonus)
    }
}

impl AneTarget {
    /// Resolves an `AneTarget` from `DRM_IOCTL_ANE_GET_CAPS.chip_family`.
    pub fn from_chip_family(chip_family: u32) -> Result<Self> {
        match chip_family {
            DRM_ANE_CHIP_H16 => Ok(Self::H16),
            DRM_ANE_CHIP_H17 => Ok(Self::H17),
            other => {
                bail!("unsupported ANE chip family H{other} (expected H16 or H17)")
            }
        }
    }

    pub fn chip_family(self) -> u32 {
        match self {
            Self::H16 => DRM_ANE_CHIP_H16,
            Self::H17 => DRM_ANE_CHIP_H17,
        }
    }

    pub fn cpu_subtype(self) -> u32 {
        self.profile().cpu_subtype
    }

    /// Per-architecture HWX container and NE task-descriptor constants matching
    /// the Linux `accel/ane` ABI v3 validator (`ane_h16_hwx.c` / `ane_h16_tasks.c`
    /// for `cpu_subtype`, prologue mode, and descriptor layout) and clean-room
    /// hardware-verified H16/H17 task-header/NE configuration encodings.
    fn profile(self) -> TargetProfile {
        match self {
            Self::H16 => TargetProfile {
                name: "h16",
                cpu_subtype: 7,
                default_prologue: 1,
                require_tight_end: true,
                fvmlib_use_span_size: false,
                task_header4_base: 0x00ff_f820,
                task_header4_edge_bits: 0x0000_0040,
                target_cfg: 0x0010_0000,
                ne_cfg: 0x0000_0082,
                res_dep_code: 0x31,
                direct_mode_uses_fat: false,
                conv1x1_cout_shift_bonus: 0,
                replicate_kernel_chunk_slots: true,
                pe_forbid_k5_last_strip_24: true,
            },
            Self::H17 => TargetProfile {
                name: "h17",
                cpu_subtype: 9,
                default_prologue: 0,
                require_tight_end: false,
                fvmlib_use_span_size: true,
                task_header4_base: 0x00ff_f800,
                task_header4_edge_bits: 0x0000_0060,
                target_cfg: 0x0020_0000,
                ne_cfg: 0x1000_0082,
                res_dep_code: 0x21,
                direct_mode_uses_fat: true,
                conv1x1_cout_shift_bonus: 1,
                replicate_kernel_chunk_slots: false,
                pe_forbid_k5_last_strip_24: false,
            },
        }
    }
}

/// Weight numeric format encoded into the compiled HWX kernel section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearQuant {
    Fp16,
    Int8,
    Int4,
}

impl LinearQuant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
        }
    }
}

/// Compiled linear layer artifact ready to load via [`crate::ane::AneH16Program::load`].
#[derive(Clone, Debug)]
pub struct CompiledLinear {
    pub target: AneTarget,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub quant: LinearQuant,
    pub slices: Vec<usize>,
    pub has_bias: bool,
    pub direct: bool,
    pub l2_use_bytes: usize,
    pub kernel_bytes: usize,
    pub in_surface_bytes: usize,
    pub out_surface_bytes: usize,
    pub hwx: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Surface layout helpers: row-major [M, C] <-> ANE [1, C, 1, M] (64B row stride)
// ---------------------------------------------------------------------------

const fn align_up(n: usize, align: usize) -> usize {
    let rem = n % align;
    if rem == 0 { n } else { n + (align - rem) }
}

const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

fn ceil_log2(n: usize) -> usize {
    if n <= 1 { 0 } else { (usize::BITS - (n - 1).leading_zeros()) as usize }
}

/// Byte stride between adjacent channels of an FP16 `[1, C, 1, M]` ANE surface.
pub const fn surface_row_stride(m: usize) -> usize {
    align_up(2 * m, DMA_LINE_BYTES)
}

/// Active payload span in bytes of an FP16 `[1, C, 1, M]` ANE surface.
pub const fn surface_span_bytes(channels: usize, m: usize) -> usize {
    channels * surface_row_stride(m)
}

/// 16 KiB-rounded allocation size in bytes of an FP16 `[1, C, 1, M]` ANE surface.
pub const fn surface_alloc_bytes(channels: usize, m: usize) -> usize {
    align_up(surface_span_bytes(channels, m), PAGE_SIZE)
}

/// Packs row-major `[M, C]` IEEE-754 FP16 elements (`u16` bits) into ANE's
/// 64-byte row-strided `[1, C, 1, M]` surface layout, zero-filling stride and
/// page padding bytes.
pub fn pack_fp16_surface(
    src_row_major: &[u16],
    m: usize,
    channels: usize,
    dst: &mut [u8],
) -> Result<()> {
    let expected_elems = m
        .checked_mul(channels)
        .ok_or_else(|| anyhow!("surface element count overflow ({m} x {channels})"))?;
    ensure!(
        src_row_major.len() == expected_elems,
        "pack_fp16_surface: src len {} != M*C ({expected_elems})",
        src_row_major.len()
    );
    let row_stride = surface_row_stride(m);
    let span = channels
        .checked_mul(row_stride)
        .ok_or_else(|| anyhow!("surface span overflow"))?;
    ensure!(
        dst.len() >= span,
        "pack_fp16_surface: dst len {} < surface span {span}",
        dst.len()
    );
    dst.fill(0);
    for c in 0..channels {
        let base = c * row_stride;
        for row in 0..m {
            let bits = src_row_major[row * channels + c].to_le_bytes();
            dst[base + 2 * row] = bits[0];
            dst[base + 2 * row + 1] = bits[1];
        }
    }
    Ok(())
}

/// Unpacks ANE's 64-byte row-strided `[1, C, 1, M]` FP16 surface layout into
/// row-major `[M, C]` IEEE-754 FP16 elements (`u16` bits).
pub fn unpack_fp16_surface(
    src: &[u8],
    m: usize,
    channels: usize,
    dst_row_major: &mut [u16],
) -> Result<()> {
    let expected_elems = m
        .checked_mul(channels)
        .ok_or_else(|| anyhow!("surface element count overflow ({m} x {channels})"))?;
    ensure!(
        dst_row_major.len() == expected_elems,
        "unpack_fp16_surface: dst len {} != M*C ({expected_elems})",
        dst_row_major.len()
    );
    let row_stride = surface_row_stride(m);
    let span = channels
        .checked_mul(row_stride)
        .ok_or_else(|| anyhow!("surface span overflow"))?;
    ensure!(
        src.len() >= span,
        "unpack_fp16_surface: src len {} < surface span {span}",
        src.len()
    );
    for c in 0..channels {
        let base = c * row_stride;
        for row in 0..m {
            let lo = src[base + 2 * row];
            let hi = src[base + 2 * row + 1];
            dst_row_major[row * channels + c] = u16::from_le_bytes([lo, hi]);
        }
    }
    Ok(())
}

/// Symmetric per-channel absmax quantization of row-major `[N, K]` f32 weights to signed INT8.
pub fn quantize_weights_per_channel_int8(
    weights_f32: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<i8>, Vec<f32>)> {
    quantize_weights_per_channel(weights_f32, n, k, 127)
}

/// Symmetric per-channel absmax quantization of row-major `[N, K]` f32 weights to signed INT4 (`[-7, 7]`).
pub fn quantize_weights_per_channel_int4(
    weights_f32: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<i8>, Vec<f32>)> {
    quantize_weights_per_channel(weights_f32, n, k, 7)
}

fn quantize_weights_per_channel(
    weights_f32: &[f32],
    n: usize,
    k: usize,
    qmax: i32,
) -> Result<(Vec<i8>, Vec<f32>)> {
    let total = n
        .checked_mul(k)
        .ok_or_else(|| anyhow!("weight element count overflow ({n} x {k})"))?;
    ensure!(
        weights_f32.len() == total,
        "weight f32 len {} != N*K ({total})",
        weights_f32.len()
    );
    let mut codes = vec![0i8; total];
    let mut scales = vec![0.0f32; n];
    for o in 0..n {
        let row = &weights_f32[o * k..(o + 1) * k];
        let mut amax = 0.0f32;
        for &v in row {
            ensure!(v.is_finite(), "weight[{o}] contains non-finite value {v}");
            amax = amax.max(v.abs());
        }
        let scale = if amax > 0.0 { amax / (qmax as f32) } else { 1.0 / (qmax as f32) };
        scales[o] = scale;
        let inv = 1.0 / scale;
        let dst = &mut codes[o * k..(o + 1) * k];
        for i in 0..k {
            let q = (row[i] * inv).round().clamp(-(qmax as f32), qmax as f32) as i32;
            dst[i] = q as i8;
        }
    }
    Ok((codes, scales))
}

// ---------------------------------------------------------------------------
// Hardware register addresses and constants (1x1 dense NE conv)
// ---------------------------------------------------------------------------

const REG_WIN: usize = 0x0004;
const REG_HIN: usize = 0x0008;
const REG_CIN: usize = 0x000c;
const REG_WOUT: usize = 0x0014;
const REG_HOUT: usize = 0x0018;
const REG_COUT: usize = 0x001c;
const REG_BATCH_N: usize = 0x0024;
const REG_CONV_CFG: usize = 0x0028;
const REG_DW_GROUPS: usize = 0x0030;
const REG_TH: usize = 0x0034;
const REG_NE_COMMON: usize = 0x003c;
const REG_PE_COMMON: usize = 0x003c;
const REG_NE_TILE: usize = 0x0040;
const REG_PE_TILE: usize = 0x0044;
const REG_PE_BCAST: usize = 0x0048;
const REG_TARGET_CFG: usize = 0x004c;

const REG_SRC1_CFG: usize = 0x4104;
const REG_SRC2_CFG: usize = 0x4108;
const REG_SRC1_BASE: usize = 0x4110;
const REG_SRC1_CHAN_STRIDE: usize = 0x4114;
const REG_SRC1_ROW_STRIDE: usize = 0x4118;
const REG_SRC1_ROW_BYTES_A: usize = 0x411c;
const REG_SRC1_ROW_BYTES_B: usize = 0x4120;
const REG_SRC2_BASE: usize = 0x4124;
const REG_SRC2_CHAN_STRIDE: usize = 0x4128;
const REG_SRC2_ROW_STRIDE: usize = 0x412c;
const REG_SRC2_ROW_BYTES_A: usize = 0x4130;
const REG_SRC2_ROW_BYTES_B: usize = 0x4134;
const REG_RES_CFG: usize = 0x4148;
const REG_RES_BASE: usize = 0x414c;
const REG_RES_CHAN_STRIDE: usize = 0x4150;
const REG_RES_ROW_STRIDE: usize = 0x4154;
const REG_RES_ROW_BYTES_A: usize = 0x4158;
const REG_RES_ROW_BYTES_B: usize = 0x415c;

const REG_PE_OP: usize = 0x4500;

const REG_NE_CFG: usize = 0x4900;
const REG_NE_OP: usize = 0x4904;
const REG_SCALAR_BIAS: usize = 0x490c;
const REG_NE_SCALE: usize = 0x4910;

const REG_SRC1_DEP: usize = 0x4d00;
const REG_SRC2_DEP: usize = 0x4d04;
const REG_SRC1_DMA_CFG: usize = 0x4d08;
const REG_SRC2_DMA_CFG: usize = 0x4d0c;
const REG_SRC1_BASE_LO: usize = 0x4d10;
const REG_SRC1_DMA_ROW_STRIDE: usize = 0x4d18;
const REG_SRC1_DMA_PLANE_STRIDE: usize = 0x4d1c;
const REG_SRC2_BASE_LO: usize = 0x4d28;
const REG_SRC2_DMA_ROW_STRIDE: usize = 0x4d30;
const REG_SRC2_DMA_PLANE_STRIDE: usize = 0x4d34;
const REG_SRC1_FMT: usize = 0x4d68;
const REG_SRC2_FMT: usize = 0x4d6c;

const REG_RES_DEP: usize = 0x5100;
const REG_RES_BASE_LO: usize = 0x5108;
const REG_RES_DMA_ROW_STRIDE: usize = 0x5110;
const REG_RES_DMA_PLANE_STRIDE: usize = 0x5114;
const REG_RES_FMT: usize = 0x5138;

const REG_KERNEL_STAGE: usize = 0x5500;
const REG_KERNEL_BASE_LO: usize = 0x5510;
const fn reg_chunk_slot(s: usize) -> usize {
    0x5520 + 4 * s
}
const fn reg_chunk_offset(s: usize) -> usize {
    0x5560 + 4 * s
}
const fn reg_chunk_size(s: usize) -> usize {
    0x55a0 + 4 * s
}
const REG_LUT_CFG: usize = 0x5610;
const REG_LUT_SIZE: usize = 0x5614;
const REG_LUT_BASE_LO: usize = 0x5618;

const REG_OUT0: usize = 0x5900;
const REG_OUT1: usize = 0x5904;
const REG_OUT2: usize = 0x5908;
const REG_OUT3: usize = 0x5918;
const REG_OUT4: usize = 0x5928;
const REG_OUT5: usize = 0x592c;

const PORT_MODE_L2: u32 = 0;
const PORT_MODE_DMA: u32 = 2;
const CFG_HANDOFF_NE: u32 = 1 << 2;
const CFG_HANDOFF_PE: u32 = 1 << 3;
const CFG_WAIT_NE4: u32 = 1 << 4;
const CFG_WAIT_NE5: u32 = 1 << 5;
const CFG_DMA_FLAG: u32 = 1 << 6;
const CFG_WAIT_PE20: u32 = 1 << 20;
const CFG_WAIT_PE22: u32 = 1 << 22;
const CFG_FIRST_TASK_MASK: u32 =
    CFG_WAIT_NE4 | CFG_WAIT_NE5 | CFG_WAIT_PE20 | CFG_WAIT_PE22;

const SRC2_CFG_VALUE: u32 = CFG_FIRST_TASK_MASK | (1 << 8);
const SRC1_DMA_CFG_VALUE: u32 = 0x0000_00ce;
const SRC_FMT_WORD_P1: u32 = (1 << 24) | 0x002031;
const RES_FMT_WORD_P1: u32 = (1 << 24) | 0x302031;
const SRC_DEP_CODE_DMA: u32 = 0x21;
const RES_DEP_SCRATCH_FLAGS: u32 = 0xc0;
const NE_ACT_CFG_VALUE: u32 = 0x0001_0082;
const KERNEL_STAGE_NO_KERN_VALUE: u32 = 0x0000_0080;
const PE_COMMON_TWO_SRC_VALUE: u32 = 0x0000_0030;
const PE_OP_MUL_VALUE: u32 = 0x0008_0004;

const OUT0_VALUE: u32 = 0x0000_0012;
const OUT1_VALUE: u32 = 0x00a0_00a0;
const OUT2_FORM_VALUE: u32 = 0xe0;
const OUT3_VALUE: u32 = 0x0000_0000;
const OUT4_VALUE: u32 = 0x007f_0000;
const OUT5_VALUE: u32 = 0x2001_0701;

const BAR_SLOT_SCRATCH: u8 = 3;
const BAR_SLOT_CONFIG_ZERO: u8 = 4;
const BAR_SLOT_INPUT: u8 = 6;
const BAR_SLOT_OUTPUT: u8 = 7;
const BAR_SLOT_KERNEL: u8 = 8;

const ALLOWED_REG_BLOCKS: [(usize, usize); 9] = [
    (0x0000, 0x005c),
    (0x4100, 0x41a4),
    (0x44d0, 0x44d4),
    (0x4500, 0x453c),
    (0x4900, 0x4930),
    (0x4d00, 0x4e44),
    (0x5100, 0x5154),
    (0x5500, 0x5620),
    (0x5900, 0x5930),
];

fn is_allowed_reg_word(word_idx: usize) -> bool {
    let addr = word_idx * 4;
    ALLOWED_REG_BLOCKS.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

// ---------------------------------------------------------------------------
// 1x1 dense tiling geometry and deterministic tile chooser
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Conv1x1Shape {
    h: usize,
    w: usize,
    cin: usize,
    cout: usize,
}

#[derive(Clone, Copy, Debug)]
struct Tiling {
    log_ne: usize,
    f: usize,
    fat: usize,
    ocg: usize,
    sh_pref: usize,
    sh_max: usize,
    tile_height: usize,
}

impl Tiling {
    fn wu(self) -> usize {
        self.log_ne - self.f - self.fat
    }

    fn strip_width(self) -> usize {
        (128usize << self.fat) >> self.sh_pref
    }
}

/// Output channel blocks `(o0, count)` assigned to NE group `g` (`0 <= g < 2^f`).
fn group_output_blocks(
    cout: usize,
    f: usize,
    ocg: usize,
    g: usize,
) -> Vec<(usize, usize)> {
    let groups = 1usize << f;
    let blk = 1usize << ocg;
    let round = groups * blk;
    let full = cout / round;
    let rem = cout % round;
    let mut blocks = Vec::with_capacity(full + usize::from(rem > 0));
    for r in 0..full {
        blocks.push((r * round + g * blk, blk));
    }
    if rem > 0 {
        let base = rem / groups;
        let extra = rem % groups;
        let last_size = base + usize::from(g < extra);
        let last_start = g * base + g.min(extra);
        if last_size > 0 {
            blocks.push((full * round + last_start, last_size));
        }
    }
    blocks
}

fn src_px_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    align_up(sh.w, 8).min(t.strip_width().max(32))
}

fn chs_bytes_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    2 * src_px_1x1(sh, t)
}

fn dchs_bytes_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    2 * align_up(sh.w, 8).min(t.strip_width().max(32))
}

fn src_row_stride_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    sh.cin * chs_bytes_1x1(sh, t)
}

fn res_row_stride_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    sh.cout * dchs_bytes_1x1(sh, t)
}

fn is_direct_1x1(target: AneTarget, sh: Conv1x1Shape, t: Tiling) -> bool {
    target.profile().direct_threshold(t.fat, t.sh_max) >= sh.w.min(32)
}

fn src_l2_bytes_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    t.tile_height.min(sh.h) * src_row_stride_1x1(sh, t)
}

fn res_base_bytes_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    align_up(src_l2_bytes_1x1(sh, t), DMA_LINE_BYTES)
}

fn direct_res_l2_bytes_1x1(t: Tiling) -> usize {
    // Direct-mode output staging holds 2^ocg channels per NE across all
    // 2^log_ne (= 2^(f + fat + wu)) neural engines, 512 B per channel strip.
    (1usize << (t.f + t.ocg + t.fat + t.wu())) * 512
}

fn res_l2_bytes_1x1(target: AneTarget, sh: Conv1x1Shape, t: Tiling) -> usize {
    if is_direct_1x1(target, sh, t) {
        direct_res_l2_bytes_1x1(t)
    } else {
        t.tile_height.min(sh.h) * res_row_stride_1x1(sh, t)
    }
}

fn l2_use_bytes_1x1(target: AneTarget, sh: Conv1x1Shape, t: Tiling) -> usize {
    res_base_bytes_1x1(sh, t) + res_l2_bytes_1x1(target, sh, t)
}

fn first_div(wd: usize, base: usize) -> usize {
    for i in 0..6 {
        let d = base >> i;
        if d > 0 && wd.is_multiple_of(d) {
            return i;
        }
    }
    6
}

fn cover(w_aligned: usize, strip_w: usize, base: usize) -> usize {
    if strip_w == 0 || w_aligned == 0 {
        6
    } else if w_aligned <= strip_w {
        4.min(first_div(w_aligned, base))
    } else {
        let full_div = first_div(strip_w, base);
        let rem = w_aligned % strip_w;
        let mx = if rem == 0 { full_div } else { full_div.max(first_div(rem, base)) };
        4.min(mx)
    }
}

fn cover_min(w: usize, strip_w: usize, fat: usize) -> usize {
    let wu_base = 128usize << fat;
    let c8 = cover(align_up(w, 8), strip_w, wu_base);
    let c16 = cover(align_up(w, 16), strip_w, wu_base);
    let c32 = cover(align_up(w, 32), strip_w, wu_base);
    let c64 = cover(align_up(w, 64), strip_w, wu_base);
    c8.min(c16).min(c32.min(c64))
}

fn validate_conv1x1_shape(sh: Conv1x1Shape) -> Result<()> {
    ensure!((1..=65535).contains(&sh.h), "invalid H={}: must be in 1..=65535", sh.h);
    ensure!((1..=65535).contains(&sh.w), "invalid M/W={}: must be in 1..=65535", sh.w);
    ensure!(
        sh.cin >= 1 && sh.cin <= u32::MAX as usize,
        "invalid K/Cin={}: must be in 1..=u32::MAX",
        sh.cin
    );
    ensure!(
        sh.cout >= 1 && sh.cout <= u32::MAX as usize,
        "invalid N/Cout={}: must be in 1..=u32::MAX",
        sh.cout
    );
    Ok(())
}

fn choose_conv1x1_ocg(target: AneTarget, cout: usize, f: usize) -> Option<usize> {
    let prof = target.profile();
    let need = ceil_div(cout, 1usize << f);
    let ocg1 = ceil_log2(need);
    if ocg1 <= 4 {
        Some(ocg1)
    } else if cout <= prof.conv1x1_max_cout(f, 4) {
        Some(4)
    } else {
        None
    }
}

fn max_tile_height_1x1(target: AneTarget, sh: Conv1x1Shape, probe: Tiling) -> usize {
    let src_row = src_row_stride_1x1(sh, probe);
    let direct = is_direct_1x1(target, sh, probe);
    let th_bound = if direct {
        let res_bytes = res_l2_bytes_1x1(target, sh, probe);
        if res_bytes >= L2_CAPACITY_BYTES || src_row == 0 {
            0
        } else {
            sh.h.min((L2_CAPACITY_BYTES - res_bytes) / src_row)
        }
    } else {
        let per_row = src_row + res_row_stride_1x1(sh, probe);
        L2_CAPACITY_BYTES.checked_div(per_row).map_or(0, |q| sh.h.min(q))
    };
    for dec in 0..4 {
        if th_bound > dec {
            let th = th_bound - dec;
            if th >= 1 {
                let cand = Tiling { tile_height: th, ..probe };
                if l2_use_bytes_1x1(target, sh, cand) <= L2_CAPACITY_BYTES {
                    return th;
                }
            }
        }
    }
    0
}

#[derive(Clone, Copy, Debug)]
enum ChunkSizing {
    Fp16 { bias_in_kernel: bool, extra_lut_bytes: usize },
    Quant { w_kind: u32, w_width: usize, per_lane_scale: bool, bias_in_kernel: bool },
}

fn packed_byte_count(width: usize, count: usize) -> usize {
    (count * width).div_ceil(8)
}

fn quant_table_bytes(w_kind: u32) -> usize {
    if w_kind == WKIND_INT4 { DMA_LINE_BYTES } else { 0 }
}

fn group_chunk_bytes_1x1(
    sh: Conv1x1Shape,
    t: Tiling,
    g: usize,
    sizing: ChunkSizing,
) -> usize {
    let blocks = group_output_blocks(sh.cout, t.f, t.ocg, g);
    if blocks.is_empty() {
        return 0;
    }
    match sizing {
        ChunkSizing::Fp16 { bias_in_kernel, extra_lut_bytes } => {
            let words_per_out = sh.cin + usize::from(bias_in_kernel);
            let group_outs: usize = blocks.iter().map(|&(_, n)| n).sum();
            align_up(extra_lut_bytes + 2 * group_outs * words_per_out, DMA_LINE_BYTES)
        }
        ChunkSizing::Quant { w_kind, w_width, per_lane_scale, bias_in_kernel } => {
            let mut body = quant_table_bytes(w_kind);
            for &(_, n) in &blocks {
                if per_lane_scale {
                    body += 2 * n;
                }
                if bias_in_kernel {
                    body += 2 * n;
                }
                body += packed_byte_count(w_width, sh.cin * n);
            }
            align_up(body, DMA_LINE_BYTES)
        }
    }
}

fn validate_tiling_1x1(
    target: AneTarget,
    sh: Conv1x1Shape,
    t: Tiling,
    sizing: ChunkSizing,
) -> Result<()> {
    validate_conv1x1_shape(sh)?;
    ensure!(t.log_ne <= 4, "log_ne {} > 4", t.log_ne);
    ensure!(t.fat <= 1, "fat {} > 1", t.fat);
    ensure!(t.f + t.fat <= t.log_ne, "f + fat > log_ne");
    ensure!(t.wu() <= 3, "WU {} > 3", t.wu());
    ensure!(t.ocg <= 4, "ocg {} > 4", t.ocg);
    let max_cout = target.profile().conv1x1_max_cout(t.f, t.ocg);
    ensure!(
        sh.cout <= max_cout,
        "Cout {} exceeds {} coverage {max_cout}",
        sh.cout,
        target.profile().name
    );
    let strip_w = t.strip_width();
    ensure!((8..=256).contains(&strip_w), "strip width {strip_w} outside 8..=256");
    ensure!(t.sh_pref <= t.sh_max && t.sh_max <= 4, "invalid shift bounds");
    ensure!(t.tile_height >= 1 && t.tile_height <= sh.h, "invalid tileHeight");
    let max_f = 4.min(ceil_log2(sh.cout));
    ensure!(t.f <= max_f, "f {} > max_f {max_f}", t.f);
    ensure!(cover_min(sh.w, strip_w, t.fat) <= t.sh_max, "coverMin exceeds shMax");
    let l2 = l2_use_bytes_1x1(target, sh, t);
    ensure!(l2 <= L2_CAPACITY_BYTES, "L2 footprint {l2} > {L2_CAPACITY_BYTES}");
    let groups = 1usize << t.f;
    for g in 0..groups {
        let sz = group_chunk_bytes_1x1(sh, t, g, sizing);
        ensure!(sz <= MAX_KERNEL_CHUNK_BYTES, "group {g} chunk {sz}B exceeds 64 KiB");
    }
    Ok(())
}

fn choose_tiling_1x1(
    target: AneTarget,
    sh: Conv1x1Shape,
    sizing: ChunkSizing,
) -> Result<Tiling> {
    validate_conv1x1_shape(sh)?;
    let max_f = 4.min(ceil_log2(sh.cout));
    for log_ne in (0..=4).rev() {
        for fat in 0..=1 {
            for f in (0..=max_f).rev() {
                if f + fat > log_ne || (log_ne - f - fat) > 3 {
                    continue;
                }
                let Some(ocg) = choose_conv1x1_ocg(target, sh.cout, f) else {
                    continue;
                };
                for sh_pref in 0..=4 {
                    let strip_w = (128usize << fat) >> sh_pref;
                    if !(8..=256).contains(&strip_w) {
                        continue;
                    }
                    let c_min = cover_min(sh.w, strip_w, fat);
                    let sh_max_start = sh_pref.max(c_min);
                    if sh_max_start > 4 {
                        continue;
                    }
                    for sh_max in sh_max_start..=4 {
                        let probe = Tiling {
                            log_ne,
                            f,
                            fat,
                            ocg,
                            sh_pref,
                            sh_max,
                            tile_height: 1,
                        };
                        let max_th = max_tile_height_1x1(target, sh, probe);
                        if max_th >= 1 {
                            if max_th < sh.h {
                                let bal_th = sh.h.div_ceil(sh.h.div_ceil(max_th));
                                if bal_th >= 1 && bal_th < max_th {
                                    let bal_cand =
                                        Tiling { tile_height: bal_th, ..probe };
                                    if validate_tiling_1x1(target, sh, bal_cand, sizing)
                                        .is_ok()
                                    {
                                        return Ok(bal_cand);
                                    }
                                }
                            }
                            let cand = Tiling { tile_height: max_th, ..probe };
                            if validate_tiling_1x1(target, sh, cand, sizing).is_ok() {
                                return Ok(cand);
                            }
                        }
                    }
                }
            }
        }
    }
    bail!(
        "no legal {} tiling found for 1x1 dense shape (H={}, W={}, Cin={}, Cout={})",
        target.profile().name,
        sh.h,
        sh.w,
        sh.cin,
        sh.cout
    )
}

fn choose_output_slices<F>(
    target: AneTarget,
    h: usize,
    w: usize,
    cin: usize,
    cout: usize,
    mut sizing_for_dc: F,
) -> Result<Vec<usize>>
where
    F: FnMut(usize) -> ChunkSizing,
{
    let full = Conv1x1Shape { h, w, cin, cout };
    validate_conv1x1_shape(full)?;
    let mut can_fit = |dc: usize| -> bool {
        let sh = Conv1x1Shape { h, w, cin, cout: dc };
        choose_tiling_1x1(target, sh, sizing_for_dc(dc)).is_ok()
    };

    if can_fit(cout) {
        return Ok(vec![cout]);
    }

    let max_single = (cout - 1).min(target.profile().conv1x1_max_cout(4, 4));
    ensure!(
        max_single > 0,
        "no legal {} output-channel split for ({h}x{w}, {cin}->{cout})",
        target.profile().name
    );

    for align_step in [32usize, 16, 8, 1] {
        let top = (max_single / align_step) * align_step;
        let count = top / align_step;
        for i in 0..count {
            let s = top - i * align_step;
            if s == 0 || s >= cout {
                continue;
            }
            let num_slices = ceil_div(cout, s);
            if num_slices > MAX_SPLIT_TASKS {
                continue;
            }
            let rem = cout % s;
            if can_fit(s) && (rem == 0 || can_fit(rem)) {
                let mut slices = vec![s; cout / s];
                if rem > 0 {
                    slices.push(rem);
                }
                return Ok(slices);
            }
        }
    }

    bail!(
        "no legal {} output-channel split for ({h}x{w}, {cin}->{cout})",
        target.profile().name
    )
}

// ---------------------------------------------------------------------------
// Kernel chunk packers (FP16 and quantized INT8 / INT4)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct KernelChunkSlot {
    slot: usize,
    offset: usize,
    size: usize,
}

struct PackedFp16Kernel {
    bytes: Vec<u8>,
    slots: Vec<KernelChunkSlot>,
    bias_in_kernel: bool,
    scalar_bias_bits: u16,
    has_lut: bool,
}

fn pack_fp16_kernel(
    target: AneTarget,
    sh: Conv1x1Shape,
    tiling: Tiling,
    weights: &[u16],
    bias: Option<&[u16]>,
    fused_lut: Option<&[u8; LUT_TABLE_BYTES]>,
) -> Result<PackedFp16Kernel> {
    let expected_w =
        sh.cout.checked_mul(sh.cin).ok_or_else(|| anyhow!("weight size overflow"))?;
    ensure!(
        weights.len() == expected_w,
        "weights len {} != expected {expected_w} (N={} * K={})",
        weights.len(),
        sh.cout,
        sh.cin
    );
    if let Some(b) = bias {
        ensure!(b.len() == sh.cout, "bias len {} != N={}", b.len(), sh.cout);
    }

    let scalar_bias_mode = sh.cout == 1;
    let bias_in_kernel = bias.is_some() && !scalar_bias_mode;
    let scalar_bias_bits = if scalar_bias_mode {
        bias.and_then(|b| b.first().copied()).unwrap_or(0)
    } else {
        0
    };
    let extra_lut_bytes = if fused_lut.is_some() { LUT_TABLE_BYTES } else { 0 };
    let sizing = ChunkSizing::Fp16 { bias_in_kernel, extra_lut_bytes };

    validate_tiling_1x1(target, sh, tiling, sizing)?;

    let groups = 1usize << tiling.f;
    let rep = (1usize << tiling.log_ne) >> tiling.f;
    ensure!(rep > 0 && groups * rep <= 16, "invalid chunk replication geometry");

    let mut slot_chunks: Vec<(usize, Vec<u8>)> = Vec::with_capacity(16);
    let mut total_bytes = 0usize;

    for g in 0..groups {
        let blocks = group_output_blocks(sh.cout, tiling.f, tiling.ocg, g);
        if blocks.is_empty() {
            continue;
        }
        let est = group_chunk_bytes_1x1(sh, tiling, g, sizing);
        let mut chunk = Vec::with_capacity(est);
        if let Some(lut) = fused_lut {
            chunk.extend_from_slice(lut);
        }
        for &(o0, n) in &blocks {
            if bias_in_kernel && let Some(b) = bias {
                for k in 0..n {
                    chunk.extend_from_slice(&b[o0 + k].to_le_bytes());
                }
            }
            for ci in 0..sh.cin {
                for k in 0..n {
                    let o = o0 + k;
                    chunk.extend_from_slice(&weights[o * sh.cin + ci].to_le_bytes());
                }
            }
        }
        let padded = align_up(chunk.len(), DMA_LINE_BYTES);
        chunk.resize(padded, 0);
        ensure!(
            chunk.len() <= MAX_KERNEL_CHUNK_BYTES,
            "FP16 kernel group {g} chunk {}B exceeds 64 KiB",
            chunk.len()
        );
        if target.profile().replicate_kernel_chunk_slots {
            for j in 0..rep {
                let s = g * rep + j;
                ensure!(s < 16, "chunk slot {s} >= 16");
                total_bytes += chunk.len();
                slot_chunks.push((s, chunk.clone()));
            }
        } else {
            let s = g * rep;
            ensure!(s < 16, "chunk slot {s} >= 16");
            total_bytes += chunk.len();
            slot_chunks.push((s, chunk));
        }
    }
    ensure!(!slot_chunks.is_empty() && total_bytes > 0, "empty packed kernel");

    let mut bytes = Vec::with_capacity(total_bytes);
    let mut slots = Vec::with_capacity(slot_chunks.len());
    for (s, chunk) in slot_chunks {
        let offset = bytes.len();
        let size = chunk.len();
        bytes.extend_from_slice(&chunk);
        slots.push(KernelChunkSlot { slot: s, offset, size });
    }

    Ok(PackedFp16Kernel {
        bytes,
        slots,
        bias_in_kernel,
        scalar_bias_bits,
        has_lut: fused_lut.is_some(),
    })
}

#[derive(Clone, Copy, Debug)]
struct QuantFormatSpec {
    w_kind: u32,
    w_width: usize,
}

impl QuantFormatSpec {
    const INT8: Self = Self { w_kind: WKIND_INT8, w_width: 8 };
    const INT4: Self = Self { w_kind: WKIND_INT4, w_width: 4 };
}

struct PackedQuantKernel {
    bytes: Vec<u8>,
    slots: Vec<KernelChunkSlot>,
    fmt: QuantFormatSpec,
    per_lane_scale: bool,
    bias_in_kernel: bool,
    tensor_scale_fp16: u16,
    scale_pexp: usize,
    bias_shift: usize,
}

fn f16_is_finite(h: u16) -> bool {
    (h & 0x7c00) != 0x7c00
}

fn float_to_f16_canonical_zero(v: f64) -> u16 {
    let h = f16::from_f64(v).to_bits();
    if h == 0x8000 { 0x0000 } else { h }
}

fn f16_to_f64(h: u16) -> f64 {
    f64::from(f16::from_bits(h).to_f32())
}

fn ldexp_f64(x: f64, e: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    x * 2.0f64.powi(e)
}

fn compute_pexp(scales: &[f32]) -> usize {
    let Some(&first) = scales.first() else {
        return 0;
    };
    let mut min_scale = f64::from(first);
    for &s in &scales[1..] {
        let sf = f64::from(s);
        if sf < min_scale {
            min_scale = sf;
        }
    }
    let threshold = ldexp_f64(1.0, -16);
    for e in 0..=MAX_QUANT_SCALE_PEXP {
        if ldexp_f64(min_scale, e as i32) >= threshold {
            return e;
        }
    }
    MAX_QUANT_SCALE_PEXP
}

fn compute_bias_shift(eff_scales: &[f64], biases: &[f64]) -> usize {
    if biases.is_empty() || eff_scales.is_empty() {
        return 0;
    }
    let mut max_ratio = 0.0f64;
    for (o, &b) in biases.iter().enumerate() {
        let s = if eff_scales.len() == 1 { eff_scales[0] } else { eff_scales[o] };
        if s > 0.0 {
            let r = (b / s).abs();
            if r > max_ratio {
                max_ratio = r;
            }
        }
    }
    for shift in 0..=MAX_QUANT_BIAS_SHIFT {
        if ldexp_f64(max_ratio, -(shift as i32)) < 32768.0 {
            return shift;
        }
    }
    MAX_QUANT_BIAS_SHIFT
}

fn pack_quant_kernel(
    target: AneTarget,
    sh: Conv1x1Shape,
    tiling: Tiling,
    fmt: QuantFormatSpec,
    codes: &[i8],
    scales: &[f32],
    bias: Option<&[u16]>,
) -> Result<PackedQuantKernel> {
    let expected_codes = sh
        .cout
        .checked_mul(sh.cin)
        .ok_or_else(|| anyhow!("quant code count overflow"))?;
    ensure!(
        codes.len() == expected_codes,
        "quant codes len {} != expected {expected_codes}",
        codes.len()
    );
    ensure!(
        scales.len() == 1 || scales.len() == sh.cout,
        "quant scales len {} must be 1 or N={}",
        scales.len(),
        sh.cout
    );
    for (i, &s) in scales.iter().enumerate() {
        ensure!(
            s.is_finite() && s > 0.0,
            "quant scale[{i}]={s} must be finite and strictly positive"
        );
    }
    if fmt.w_width == 4 {
        for (i, &c) in codes.iter().enumerate() {
            ensure!(
                (-8..=7).contains(&c),
                "int4 code[{i}]={c} outside signed [-8, 7] range"
            );
        }
    }
    if let Some(b) = bias {
        ensure!(b.len() == sh.cout, "bias len {} != N={}", b.len(), sh.cout);
    }

    let per_lane_scale = scales.len() > 1 && sh.cout > 1;
    let bias_in_kernel = bias.is_some();
    let sizing = ChunkSizing::Quant {
        w_kind: fmt.w_kind,
        w_width: fmt.w_width,
        per_lane_scale,
        bias_in_kernel,
    };
    validate_tiling_1x1(target, sh, tiling, sizing)?;

    let scale_pexp = compute_pexp(scales);
    let mut stored_scales = Vec::with_capacity(sh.cout);
    let mut eff_scales = Vec::with_capacity(sh.cout);
    for o in 0..sh.cout {
        let raw_s = f64::from(if scales.len() == 1 { scales[0] } else { scales[o] });
        let h = float_to_f16_canonical_zero(ldexp_f64(raw_s, scale_pexp as i32));
        ensure!(
            f16_is_finite(h) && h != 0 && (h & 0x8000) == 0,
            "quant scale[{o}]={raw_s} with pexp={scale_pexp} is not finite positive fp16 ({h:#x})"
        );
        stored_scales.push(h);
        eff_scales.push(ldexp_f64(f16_to_f64(h), -(scale_pexp as i32)));
    }
    let tensor_scale_fp16 = if per_lane_scale { 0 } else { stored_scales[0] };

    let (bias_shift, folded_biases) = match bias {
        None => (0usize, Vec::new()),
        Some(b) => {
            let mut b_f64 = Vec::with_capacity(sh.cout);
            for (o, &h) in b.iter().enumerate() {
                ensure!(f16_is_finite(h), "bias[{o}] ({h:#x}) is not finite fp16");
                b_f64.push(f16_to_f64(h));
            }
            let b_shift = compute_bias_shift(&eff_scales, &b_f64);
            let mut folded = Vec::with_capacity(sh.cout);
            for o in 0..sh.cout {
                let ratio = b_f64[o] / eff_scales[o];
                let h =
                    float_to_f16_canonical_zero(ldexp_f64(ratio, -(b_shift as i32)));
                ensure!(f16_is_finite(h), "folded bias[{o}] overflows finite fp16");
                folded.push(h);
            }
            (b_shift, folded)
        }
    };

    let groups = 1usize << tiling.f;
    let rep = (1usize << tiling.log_ne) >> tiling.f;
    ensure!(rep > 0 && groups * rep <= 16, "invalid chunk replication geometry");

    let mut slot_chunks: Vec<(usize, Vec<u8>)> = Vec::with_capacity(16);
    let mut total_bytes = 0usize;

    for g in 0..groups {
        let blocks = group_output_blocks(sh.cout, tiling.f, tiling.ocg, g);
        if blocks.is_empty() {
            continue;
        }
        let est = group_chunk_bytes_1x1(sh, tiling, g, sizing);
        let mut chunk = Vec::with_capacity(est);
        if fmt.w_kind == WKIND_INT4 {
            chunk.extend_from_slice(&INT4_DECODE_TABLE);
            chunk.resize(DMA_LINE_BYTES, 0);
        }
        for &(o0, n) in &blocks {
            if per_lane_scale {
                for k in 0..n {
                    chunk.extend_from_slice(&stored_scales[o0 + k].to_le_bytes());
                }
            }
            if bias_in_kernel {
                for k in 0..n {
                    chunk.extend_from_slice(&folded_biases[o0 + k].to_le_bytes());
                }
            }
            if fmt.w_width == 8 {
                for ci in 0..sh.cin {
                    for k in 0..n {
                        let o = o0 + k;
                        chunk.push(codes[o * sh.cin + ci] as u8);
                    }
                }
            } else {
                // LSB-first 4-bit nibble packing over `(ci, k)` lane-fastest order.
                let mut have_lo = false;
                let mut lo_nib = 0u8;
                for ci in 0..sh.cin {
                    for k in 0..n {
                        let o = o0 + k;
                        let nib = (codes[o * sh.cin + ci] as u8) & 0x0f;
                        if !have_lo {
                            lo_nib = nib;
                            have_lo = true;
                        } else {
                            chunk.push(lo_nib | (nib << 4));
                            have_lo = false;
                        }
                    }
                }
                if have_lo {
                    chunk.push(lo_nib);
                }
            }
        }
        let padded = align_up(chunk.len(), DMA_LINE_BYTES);
        chunk.resize(padded, 0);
        ensure!(
            chunk.len() <= MAX_KERNEL_CHUNK_BYTES,
            "quant kernel group {g} chunk {}B exceeds 64 KiB",
            chunk.len()
        );
        if target.profile().replicate_kernel_chunk_slots {
            for j in 0..rep {
                let s = g * rep + j;
                ensure!(s < 16, "chunk slot {s} >= 16");
                total_bytes += chunk.len();
                slot_chunks.push((s, chunk.clone()));
            }
        } else {
            let s = g * rep;
            ensure!(s < 16, "chunk slot {s} >= 16");
            total_bytes += chunk.len();
            slot_chunks.push((s, chunk));
        }
    }
    ensure!(!slot_chunks.is_empty() && total_bytes > 0, "empty packed quant kernel");

    let mut bytes = Vec::with_capacity(total_bytes);
    let mut slots = Vec::with_capacity(slot_chunks.len());
    for (s, chunk) in slot_chunks {
        let offset = bytes.len();
        let size = chunk.len();
        bytes.extend_from_slice(&chunk);
        slots.push(KernelChunkSlot { slot: s, offset, size });
    }

    Ok(PackedQuantKernel {
        bytes,
        slots,
        fmt,
        per_lane_scale,
        bias_in_kernel,
        tensor_scale_fp16,
        scale_pexp,
        bias_shift,
    })
}

// ---------------------------------------------------------------------------
// Task register lowering and task stream encoding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct RegWrite {
    byte_addr: usize,
    value: u32,
}

#[derive(Clone, Debug)]
struct BarRegWrite {
    base_byte_addr: usize,
    bar_slot: u8,
    values: Vec<u32>,
}

#[derive(Clone, Debug)]
enum RegRecord {
    Sequential { base_word: u16, bar_slot: Option<u8>, values: Vec<u32> },
    Bitmask { base_word: u16, mask: u16, values: Vec<u32> },
}

struct TaskDesc {
    task_id: usize,
    log_ne: usize,
    /// Explicit `header[8]` `ene` field (`Some(0)` for PE tasks, `None` -> `log_ne + 1`).
    ene_override: Option<usize>,
    /// `header[7]` 64 KiB live-L2 block mask (forced 0 on `is_last`).
    live_l2_mask: u32,
    is_first: bool,
    is_last: bool,
    plain_writes: Vec<RegWrite>,
    bar_writes: Vec<BarRegWrite>,
    /// `(bar_rec_index, payload_word_index)` entries needing a `__KERN_0` relocation.
    kernel_relocs: Vec<(usize, usize)>,
}

fn u32_checked(n: usize, label: &str) -> Result<u32> {
    u32::try_from(n).map_err(|_| anyhow!("{label}: value {n} overflows u32"))
}

fn pack_plain_writes(writes: &[RegWrite]) -> Result<Vec<RegRecord>> {
    for w in writes {
        ensure!(w.byte_addr.is_multiple_of(4), "unaligned reg addr {:#x}", w.byte_addr);
        let word = w.byte_addr / 4;
        ensure!(word <= 0x7fff, "reg word {word:#x} exceeds 15 bits");
        ensure!(
            is_allowed_reg_word(word),
            "reg addr {:#x} outside allowed blocks",
            w.byte_addr
        );
    }
    let mut sorted = writes.to_vec();
    sorted.sort_by_key(|w| w.byte_addr);
    for pair in sorted.windows(2) {
        ensure!(
            pair[0].byte_addr != pair[1].byte_addr,
            "duplicate register write at {:#x}",
            pair[0].byte_addr
        );
    }

    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < sorted.len() {
        let base_word = sorted[idx].byte_addr / 4;
        let mut seq_len = 1usize;
        while idx + seq_len < sorted.len() && seq_len < 64 {
            if sorted[idx + seq_len].byte_addr / 4 == base_word + seq_len {
                seq_len += 1;
            } else {
                break;
            }
        }
        let mut bm_len = 1usize;
        while idx + bm_len < sorted.len() {
            if sorted[idx + bm_len].byte_addr / 4 <= base_word + 16 {
                bm_len += 1;
            } else {
                break;
            }
        }
        if bm_len > seq_len {
            let mut mask = 0u16;
            let mut vals = Vec::with_capacity(bm_len);
            vals.push(sorted[idx].value);
            for k in 1..bm_len {
                let w = sorted[idx + k].byte_addr / 4;
                mask |= 1u16 << (w - base_word - 1);
                vals.push(sorted[idx + k].value);
            }
            out.push(RegRecord::Bitmask {
                base_word: base_word as u16,
                mask,
                values: vals,
            });
            idx += bm_len;
        } else {
            let vals = sorted[idx..idx + seq_len].iter().map(|w| w.value).collect();
            out.push(RegRecord::Sequential {
                base_word: base_word as u16,
                bar_slot: None,
                values: vals,
            });
            idx += seq_len;
        }
    }
    Ok(out)
}

fn encode_reg_record(rec: &RegRecord) -> Result<(u32, &[u32])> {
    match rec {
        RegRecord::Sequential { base_word, bar_slot, values } => {
            ensure!(*base_word <= 0x7fff, "sequential base exceeds 15 bits");
            ensure!(
                !values.is_empty() && values.len() <= 64,
                "sequential value count {} outside 1..=64",
                values.len()
            );
            for i in 0..values.len() {
                ensure!(
                    is_allowed_reg_word(usize::from(*base_word) + i),
                    "sequential reg word out of allowed blocks"
                );
            }
            let bar_bits = match bar_slot {
                None => 0u32,
                Some(slot) => {
                    ensure!(*slot <= 63, "BAR slot {slot} > 63");
                    (1u32 << 29) | (u32::from(*slot) << 23)
                }
            };
            let count_field = (((values.len() - 1) as u32) & 0x3f) << 15;
            let hdr = bar_bits | count_field | u32::from(*base_word);
            Ok((hdr, values.as_slice()))
        }
        RegRecord::Bitmask { base_word, mask, values } => {
            ensure!(*base_word <= 0x7fff, "bitmask base exceeds 15 bits");
            let expected = 1 + mask.count_ones() as usize;
            ensure!(values.len() == expected, "bitmask count mismatch");
            ensure!(
                is_allowed_reg_word(usize::from(*base_word)),
                "bitmask base out of allowed blocks"
            );
            for bit in 0..16 {
                if ((mask >> bit) & 1) == 1 {
                    ensure!(
                        is_allowed_reg_word(usize::from(*base_word) + bit + 1),
                        "bitmask target out of allowed blocks"
                    );
                }
            }
            let hdr = (1u32 << 31) | (u32::from(*mask) << 15) | u32::from(*base_word);
            Ok((hdr, values.as_slice()))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_task_header(
    target: AneTarget,
    task_id: usize,
    total_words: usize,
    ene: usize,
    live_l2_mask: u32,
    is_first: bool,
    is_last: bool,
) -> Result<[u32; 9]> {
    ensure!(task_id <= 0xffff, "taskId {task_id} > 0xffff");
    ensure!(ene <= 5, "ene {ene} > 5");
    ensure!(
        (9..=0x7ff).contains(&total_words),
        "task total words {total_words} outside 9..=0x7ff"
    );
    let prof = target.profile();
    let w0 = (task_id as u32) | (((total_words as u32) & 0x7ff) << 16);
    let w2 = (if is_first { 0x68 } else { 0 }) | (if is_last { 1 << 26 } else { 0 });
    let w4 = prof.task_header4_base
        | (if is_first { 0x8 } else { 0 })
        | (if is_first || is_last { prof.task_header4_edge_bits } else { 0 });
    let w7 = if is_last { 0 } else { live_l2_mask };
    let w8 = 1 | (if is_last { 8 } else { 0 }) | ((ene as u32) << 16);
    Ok([w0, 0, w2, 0, w4, 0, 0, w7, w8])
}

struct EncodedTaskStream {
    bytes: Vec<u8>,
    task_count: u32,
    record_count: u32,
    reloc_offsets: Vec<u32>,
}

fn encode_tasks(target: AneTarget, tasks: &[TaskDesc]) -> Result<EncodedTaskStream> {
    ensure!(!tasks.is_empty(), "program must contain at least 1 task");
    let prof = target.profile();
    let mut out = Vec::with_capacity(16 + tasks.len() * 256);
    out.extend_from_slice(&prof.default_prologue.to_le_bytes());
    out.resize(16, 0);

    let mut total_records = 0usize;
    let mut total_record_limit = 0usize;
    let mut reloc_offsets = Vec::with_capacity(tasks.len());

    for (ti, td) in tasks.iter().enumerate() {
        let mut bar_addrs = Vec::new();
        let mut bar_recs = Vec::with_capacity(td.bar_writes.len());
        for br in &td.bar_writes {
            ensure!(br.base_byte_addr.is_multiple_of(4), "unaligned BAR reg addr");
            ensure!(!br.values.is_empty() && br.values.len() <= 64, "invalid BAR len");
            let base_word = br.base_byte_addr / 4;
            ensure!(base_word <= 0x7fff, "BAR base word exceeds 15 bits");
            for i in 0..br.values.len() {
                let addr = br.base_byte_addr + 4 * i;
                ensure!(!bar_addrs.contains(&addr), "duplicate BAR addr {addr:#x}");
                bar_addrs.push(addr);
            }
            bar_recs.push(RegRecord::Sequential {
                base_word: base_word as u16,
                bar_slot: Some(br.bar_slot),
                values: br.values.clone(),
            });
        }
        for pw in &td.plain_writes {
            ensure!(
                !bar_addrs.contains(&pw.byte_addr),
                "register {:#x} written by both plain and BAR records",
                pw.byte_addr
            );
        }
        let plain_recs = pack_plain_writes(&td.plain_writes)?;
        let plain_count = plain_recs.len();
        let mut all_recs = plain_recs;
        all_recs.extend(bar_recs);

        let rec_words: usize = all_recs
            .iter()
            .map(|r| match r {
                RegRecord::Sequential { values, .. }
                | RegRecord::Bitmask { values, .. } => 1 + values.len(),
            })
            .sum();
        let total_words = 9 + rec_words;
        let ene = match td.ene_override {
            Some(e) => e,
            None => {
                ensure!(td.log_ne <= 4, "logNE {} > 4", td.log_ne);
                td.log_ne + 1
            }
        };
        let hdr = encode_task_header(
            target,
            td.task_id,
            total_words,
            ene,
            td.live_l2_mask,
            td.is_first,
            td.is_last,
        )?;
        for w in hdr {
            out.extend_from_slice(&w.to_le_bytes());
        }

        let rec_start = out.len();
        for (ri, rec) in all_recs.iter().enumerate() {
            let (rec_hdr, vals) = encode_reg_record(rec)?;
            out.extend_from_slice(&rec_hdr.to_le_bytes());
            for (pi, &v) in vals.iter().enumerate() {
                let payload_off = out.len();
                for &(bar_idx, word_idx) in &td.kernel_relocs {
                    if ri == plain_count + bar_idx && pi == word_idx {
                        reloc_offsets
                            .push(u32_checked(payload_off, "reloc patchOffset")?);
                    }
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
            total_records += 1;
        }
        let task_end = out.len();
        total_record_limit += (task_end - rec_start) / 8;

        let is_last_task = ti + 1 == tasks.len();
        if !is_last_task {
            let padded = align_up(out.len(), 16);
            out.resize(padded, 0);
        } else if prof.require_tight_end {
            debug_assert_eq!(out.len(), task_end);
        }
    }

    ensure!(
        out.len() >= 16 && out.len() <= MAX_TEXT_BYTES && out.len().is_multiple_of(4),
        "encoded task stream size {} outside valid bounds",
        out.len()
    );
    ensure!(
        total_records >= 1 && total_records <= total_record_limit,
        "task stream record count {total_records} outside 1..={total_record_limit}"
    );
    let expected_relocs: usize = tasks.iter().map(|t| t.kernel_relocs.len()).sum();
    ensure!(
        reloc_offsets.len() == expected_relocs,
        "resolved {} relocations != expected {expected_relocs}",
        reloc_offsets.len()
    );

    Ok(EncodedTaskStream {
        bytes: out,
        task_count: u32_checked(tasks.len(), "task_count")?,
        record_count: u32_checked(total_records, "record_count")?,
        reloc_offsets,
    })
}

fn encode_conv_cfg_1x1() -> u32 {
    // kw=1, kh=1, sx=1, sy=1, pl=0, pt=0, hx=1, vy=1
    1 | (1 << 6) | (1 << 13) | (1 << 15) | (1 << 28) | (1 << 30)
}

fn encode_ne_common(t: Tiling) -> u32 {
    ((t.sh_pref as u32) << 8)
        | ((t.sh_pref as u32) << 12)
        | ((t.sh_max as u32) << 16)
        | ((t.f as u32) << 19)
}

fn encode_ne_tile(t: Tiling) -> u32 {
    (t.ocg as u32) | ((t.fat as u32) << 3) | ((t.wu() as u32) << 4)
}

fn encode_src1_cfg(is_first: bool, wait_ne5: bool) -> u32 {
    PORT_MODE_DMA
        | CFG_DMA_FLAG
        | (1 << 8)
        | if is_first { CFG_FIRST_TASK_MASK } else { 0 }
        | if wait_ne5 { CFG_WAIT_NE5 } else { 0 }
}

fn encode_res_cfg(is_first: bool, direct: bool) -> u32 {
    PORT_MODE_DMA
        | (u32::from(direct) << 3)
        | CFG_DMA_FLAG
        | (1 << 8)
        | if is_first { CFG_FIRST_TASK_MASK } else { 0 }
}

fn encode_chunk_slot(enable: bool, task_id: u32) -> u32 {
    u32::from(enable) | (1 << 5) | (task_id << 16)
}

fn encode_kernel_stage(is_last: bool, stage: u32) -> u32 {
    (1 << 6) | (u32::from(is_last) << 7) | (1 << 9) | (stage << 16)
}

#[allow(clippy::too_many_arguments)]
fn lower_linear_task_fp16(
    target: AneTarget,
    sh: Conv1x1Shape,
    tiling: Tiling,
    packed: &PackedFp16Kernel,
    task_id: usize,
    total_tasks: usize,
    kern_base_off: usize,
    out_off: usize,
    wait_ne5: bool,
    [input_bar, output_bar, kernel_bar]: [u8; 3],
) -> Result<TaskDesc> {
    let is_first = task_id == 0;
    let is_last = task_id + 1 == total_tasks;
    let direct = is_direct_1x1(target, sh, tiling);
    let chs = chs_bytes_1x1(sh, tiling);
    let dchs = dchs_bytes_1x1(sh, tiling);
    let src_row = src_row_stride_1x1(sh, tiling);
    let res_row = res_row_stride_1x1(sh, tiling);
    let res_base = res_base_bytes_1x1(sh, tiling);
    let row_stride = align_up(2 * sh.w, DMA_LINE_BYTES);
    let plane_stride = sh.h * row_stride;

    let prof = target.profile();
    let tid = u32_checked(task_id, "taskId")?;
    let w_ne_op = 0x0010_3c00 | (u32::from(packed.bias_in_kernel) << 4);

    let mut plain = vec![
        RegWrite { byte_addr: REG_WIN, value: u32_checked(sh.w, "Win")? },
        RegWrite { byte_addr: REG_HIN, value: u32_checked(sh.h, "Hin")? },
        RegWrite { byte_addr: REG_CIN, value: u32_checked(sh.cin, "Cin")? },
        RegWrite { byte_addr: REG_WOUT, value: u32_checked(sh.w, "Wout")? },
        RegWrite { byte_addr: REG_HOUT, value: u32_checked(sh.h, "Hout")? },
        RegWrite { byte_addr: REG_COUT, value: u32_checked(sh.cout, "Cout")? },
        RegWrite { byte_addr: REG_CONV_CFG, value: encode_conv_cfg_1x1() },
        RegWrite { byte_addr: REG_TH, value: u32_checked(tiling.tile_height, "TH")? },
        RegWrite { byte_addr: REG_NE_COMMON, value: encode_ne_common(tiling) },
        RegWrite { byte_addr: REG_NE_TILE, value: encode_ne_tile(tiling) },
        RegWrite { byte_addr: REG_TARGET_CFG, value: prof.target_cfg },
        RegWrite {
            byte_addr: REG_SRC1_CFG,
            value: encode_src1_cfg(is_first, wait_ne5),
        },
        RegWrite { byte_addr: REG_SRC1_BASE, value: 0 },
        RegWrite {
            byte_addr: REG_SRC1_CHAN_STRIDE,
            value: u32_checked(chs, "src1ChanStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_STRIDE,
            value: u32_checked(src_row, "src1RowStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_BYTES_A,
            value: u32_checked(sh.cin * chs, "src1RowBytesA")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_BYTES_B,
            value: u32_checked(sh.cin * chs, "src1RowBytesB")?,
        },
        RegWrite { byte_addr: REG_RES_CFG, value: encode_res_cfg(is_first, direct) },
        RegWrite { byte_addr: REG_RES_BASE, value: u32_checked(res_base, "resBase")? },
        RegWrite { byte_addr: REG_NE_CFG, value: prof.ne_cfg },
        RegWrite { byte_addr: REG_NE_OP, value: w_ne_op },
        RegWrite { byte_addr: REG_NE_SCALE, value: FP16_ONE_BITS },
        RegWrite { byte_addr: REG_SRC1_DMA_CFG, value: SRC1_DMA_CFG_VALUE },
        RegWrite {
            byte_addr: REG_SRC1_DMA_ROW_STRIDE,
            value: u32_checked(row_stride, "src1DmaRowStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_DMA_PLANE_STRIDE,
            value: u32_checked(plane_stride, "src1DmaPlaneStride")?,
        },
        RegWrite { byte_addr: REG_SRC1_FMT, value: SRC_FMT_WORD_P1 },
        RegWrite {
            byte_addr: REG_RES_DMA_ROW_STRIDE,
            value: u32_checked(row_stride, "resDmaRowStride")?,
        },
        RegWrite {
            byte_addr: REG_RES_DMA_PLANE_STRIDE,
            value: u32_checked(plane_stride, "resDmaPlaneStride")?,
        },
        RegWrite { byte_addr: REG_RES_FMT, value: RES_FMT_WORD_P1 },
        RegWrite {
            byte_addr: REG_KERNEL_STAGE,
            value: encode_kernel_stage(is_last, u32_checked(task_id + 1, "stage")?),
        },
    ];

    if is_first {
        plain.push(RegWrite { byte_addr: REG_SRC2_CFG, value: SRC2_CFG_VALUE });
    }
    if !direct {
        let res_row_bytes = u32_checked(sh.cout * dchs, "resRowBytes")?;
        plain.push(RegWrite {
            byte_addr: REG_RES_CHAN_STRIDE,
            value: u32_checked(dchs, "resChanStride")?,
        });
        plain.push(RegWrite {
            byte_addr: REG_RES_ROW_STRIDE,
            value: u32_checked(res_row, "resRowStride")?,
        });
        plain.push(RegWrite { byte_addr: REG_RES_ROW_BYTES_A, value: res_row_bytes });
        plain.push(RegWrite { byte_addr: REG_RES_ROW_BYTES_B, value: res_row_bytes });
    }
    if sh.cout == 1 {
        plain.push(RegWrite {
            byte_addr: REG_SCALAR_BIAS,
            value: u32::from(packed.scalar_bias_bits),
        });
    }

    let slot_on = encode_chunk_slot(true, tid);
    let slot_off = encode_chunk_slot(false, tid);
    for s in 0..16 {
        if let Some(cs) = packed.slots.iter().find(|cs| cs.slot == s) {
            plain.push(RegWrite { byte_addr: reg_chunk_slot(s), value: slot_on });
            plain.push(RegWrite {
                byte_addr: reg_chunk_offset(s),
                value: u32_checked(cs.offset, "chunkOffset")?,
            });
            plain.push(RegWrite {
                byte_addr: reg_chunk_size(s),
                value: u32_checked(cs.size, "chunkSize")?,
            });
        } else if !is_first {
            plain.push(RegWrite { byte_addr: reg_chunk_slot(s), value: slot_off });
        }
    }

    if is_last {
        plain.push(RegWrite { byte_addr: REG_OUT0, value: OUT0_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT1, value: OUT1_VALUE });
        plain.push(RegWrite {
            byte_addr: REG_OUT2,
            value: OUT2_FORM_VALUE | (tid << 16),
        });
        plain.push(RegWrite { byte_addr: REG_OUT3, value: OUT3_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT4, value: OUT4_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT5, value: OUT5_VALUE });
    }

    let w_src1_dep = if !is_first && wait_ne5 {
        encode_src_dep_multi(tid, 1, 0)
    } else {
        SRC_DEP_CODE_DMA | (tid << 16)
    };
    let w_res_dep = prof.res_dep_code | (tid << 16) | (u32::from(direct) << 24);
    let bar_writes = vec![
        BarRegWrite {
            base_byte_addr: REG_KERNEL_BASE_LO,
            bar_slot: kernel_bar,
            values: vec![u32_checked(kern_base_off, "kernelBaseLo")?, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_SRC1_BASE_LO,
            bar_slot: input_bar,
            values: vec![0, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_RES_BASE_LO,
            bar_slot: output_bar,
            values: vec![u32_checked(out_off, "resBaseLo")?, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_SRC1_DEP,
            bar_slot: BAR_SLOT_CONFIG_ZERO,
            values: vec![w_src1_dep],
        },
        BarRegWrite {
            base_byte_addr: REG_RES_DEP,
            bar_slot: BAR_SLOT_CONFIG_ZERO,
            values: vec![w_res_dep],
        },
    ];

    Ok(TaskDesc {
        task_id,
        log_ne: tiling.log_ne,
        ene_override: None,
        live_l2_mask: 0,
        is_first,
        is_last,
        plain_writes: plain,
        bar_writes,
        kernel_relocs: vec![(0, 0)],
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_linear_task_quant(
    target: AneTarget,
    sh: Conv1x1Shape,
    tiling: Tiling,
    packed: &PackedQuantKernel,
    task_id: usize,
    total_tasks: usize,
    kern_base_off: usize,
    out_off: usize,
    wait_ne5: bool,
) -> Result<TaskDesc> {
    let is_first = task_id == 0;
    let is_last = task_id + 1 == total_tasks;
    let direct = is_direct_1x1(target, sh, tiling);
    let chs = chs_bytes_1x1(sh, tiling);
    let dchs = dchs_bytes_1x1(sh, tiling);
    let src_row = src_row_stride_1x1(sh, tiling);
    let res_row = res_row_stride_1x1(sh, tiling);
    let res_base = res_base_bytes_1x1(sh, tiling);
    let row_stride = align_up(2 * sh.w, DMA_LINE_BYTES);
    let plane_stride = sh.h * row_stride;

    let prof = target.profile();
    let tid = u32_checked(task_id, "taskId")?;
    let h17_flag = u32::from(target == AneTarget::H17);
    let w_ne_cfg = (packed.fmt.w_kind & 0xf)
        | (((packed.fmt.w_width as u32) & 0xf) << 4)
        | (h17_flag << 28);
    let w_ne_op = (u32::from(packed.bias_in_kernel) << 4)
        | (u32::from(packed.per_lane_scale) << 14)
        | (1 << 20);
    let w_ne_scale = u32::from(packed.tensor_scale_fp16)
        | (u32_checked(packed.scale_pexp, "scalePexp")? << 16);
    let w_scalar_bias = u32_checked(packed.bias_shift, "biasShift")? << 16;

    let mut plain = vec![
        RegWrite { byte_addr: REG_WIN, value: u32_checked(sh.w, "Win")? },
        RegWrite { byte_addr: REG_HIN, value: u32_checked(sh.h, "Hin")? },
        RegWrite { byte_addr: REG_CIN, value: u32_checked(sh.cin, "Cin")? },
        RegWrite { byte_addr: REG_WOUT, value: u32_checked(sh.w, "Wout")? },
        RegWrite { byte_addr: REG_HOUT, value: u32_checked(sh.h, "Hout")? },
        RegWrite { byte_addr: REG_COUT, value: u32_checked(sh.cout, "Cout")? },
        RegWrite { byte_addr: REG_CONV_CFG, value: encode_conv_cfg_1x1() },
        RegWrite { byte_addr: REG_TH, value: u32_checked(tiling.tile_height, "TH")? },
        RegWrite { byte_addr: REG_NE_COMMON, value: encode_ne_common(tiling) },
        RegWrite { byte_addr: REG_NE_TILE, value: encode_ne_tile(tiling) },
        RegWrite { byte_addr: REG_TARGET_CFG, value: prof.target_cfg },
        RegWrite {
            byte_addr: REG_SRC1_CFG,
            value: encode_src1_cfg(is_first, wait_ne5),
        },
        RegWrite { byte_addr: REG_SRC1_BASE, value: 0 },
        RegWrite {
            byte_addr: REG_SRC1_CHAN_STRIDE,
            value: u32_checked(chs, "src1ChanStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_STRIDE,
            value: u32_checked(src_row, "src1RowStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_BYTES_A,
            value: u32_checked(sh.cin * chs, "src1RowBytesA")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_BYTES_B,
            value: u32_checked(sh.cin * chs, "src1RowBytesB")?,
        },
        RegWrite { byte_addr: REG_RES_CFG, value: encode_res_cfg(is_first, direct) },
        RegWrite { byte_addr: REG_RES_BASE, value: u32_checked(res_base, "resBase")? },
        RegWrite { byte_addr: REG_NE_CFG, value: w_ne_cfg },
        RegWrite { byte_addr: REG_NE_OP, value: w_ne_op },
        RegWrite { byte_addr: REG_SCALAR_BIAS, value: w_scalar_bias },
        RegWrite { byte_addr: REG_NE_SCALE, value: w_ne_scale },
        RegWrite { byte_addr: REG_SRC1_DMA_CFG, value: SRC1_DMA_CFG_VALUE },
        RegWrite {
            byte_addr: REG_SRC1_DMA_ROW_STRIDE,
            value: u32_checked(row_stride, "src1DmaRowStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_DMA_PLANE_STRIDE,
            value: u32_checked(plane_stride, "src1DmaPlaneStride")?,
        },
        RegWrite { byte_addr: REG_SRC1_FMT, value: SRC_FMT_WORD_P1 },
        RegWrite {
            byte_addr: REG_RES_DMA_ROW_STRIDE,
            value: u32_checked(row_stride, "resDmaRowStride")?,
        },
        RegWrite {
            byte_addr: REG_RES_DMA_PLANE_STRIDE,
            value: u32_checked(plane_stride, "resDmaPlaneStride")?,
        },
        RegWrite { byte_addr: REG_RES_FMT, value: RES_FMT_WORD_P1 },
        RegWrite {
            byte_addr: REG_KERNEL_STAGE,
            value: encode_kernel_stage(is_last, u32_checked(task_id + 1, "stage")?),
        },
    ];

    if is_first {
        plain.push(RegWrite { byte_addr: REG_SRC2_CFG, value: SRC2_CFG_VALUE });
    }
    if !direct {
        let res_row_bytes = u32_checked(sh.cout * dchs, "resRowBytes")?;
        plain.push(RegWrite {
            byte_addr: REG_RES_CHAN_STRIDE,
            value: u32_checked(dchs, "resChanStride")?,
        });
        plain.push(RegWrite {
            byte_addr: REG_RES_ROW_STRIDE,
            value: u32_checked(res_row, "resRowStride")?,
        });
        plain.push(RegWrite { byte_addr: REG_RES_ROW_BYTES_A, value: res_row_bytes });
        plain.push(RegWrite { byte_addr: REG_RES_ROW_BYTES_B, value: res_row_bytes });
    }

    let slot_on = encode_chunk_slot(true, tid);
    let slot_off = encode_chunk_slot(false, tid);
    for s in 0..16 {
        if let Some(cs) = packed.slots.iter().find(|cs| cs.slot == s) {
            plain.push(RegWrite { byte_addr: reg_chunk_slot(s), value: slot_on });
            plain.push(RegWrite {
                byte_addr: reg_chunk_offset(s),
                value: u32_checked(cs.offset, "chunkOffset")?,
            });
            plain.push(RegWrite {
                byte_addr: reg_chunk_size(s),
                value: u32_checked(cs.size, "chunkSize")?,
            });
        } else if !is_first {
            plain.push(RegWrite { byte_addr: reg_chunk_slot(s), value: slot_off });
        }
    }

    if is_last {
        plain.push(RegWrite { byte_addr: REG_OUT0, value: OUT0_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT1, value: OUT1_VALUE });
        plain.push(RegWrite {
            byte_addr: REG_OUT2,
            value: OUT2_FORM_VALUE | (tid << 16),
        });
        plain.push(RegWrite { byte_addr: REG_OUT3, value: OUT3_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT4, value: OUT4_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT5, value: OUT5_VALUE });
    }

    let w_src1_dep = if !is_first && wait_ne5 {
        encode_src_dep_multi(tid, 1, 0)
    } else {
        SRC_DEP_CODE_DMA | (tid << 16)
    };
    let w_res_dep = prof.res_dep_code | (tid << 16) | (u32::from(direct) << 24);
    let bar_writes = vec![
        BarRegWrite {
            base_byte_addr: REG_KERNEL_BASE_LO,
            bar_slot: BAR_SLOT_KERNEL,
            values: vec![u32_checked(kern_base_off, "kernelBaseLo")?, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_SRC1_BASE_LO,
            bar_slot: BAR_SLOT_INPUT,
            values: vec![0, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_RES_BASE_LO,
            bar_slot: BAR_SLOT_OUTPUT,
            values: vec![u32_checked(out_off, "resBaseLo")?, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_SRC1_DEP,
            bar_slot: BAR_SLOT_CONFIG_ZERO,
            values: vec![w_src1_dep],
        },
        BarRegWrite {
            base_byte_addr: REG_RES_DEP,
            bar_slot: BAR_SLOT_CONFIG_ZERO,
            values: vec![w_res_dep],
        },
    ];

    Ok(TaskDesc {
        task_id,
        log_ne: tiling.log_ne,
        ene_override: None,
        live_l2_mask: 0,
        is_first,
        is_last,
        plain_writes: plain,
        bar_writes,
        kernel_relocs: vec![(0, 0)],
    })
}

// ---------------------------------------------------------------------------
// Mach-O HWX container emitter
// ---------------------------------------------------------------------------

struct SurfaceSpec {
    short_name: String,
    symbol_name: String,
    direction: u32,
    channels: u32,
    height: u32,
    width: u32,
    row_stride: u64,
    plane_stride: u64,
    batch_stride: u64,
    section_size: u64,
    alloc_size: u64,
}

fn make_fp16_surface(
    target: AneTarget,
    short_name: &str,
    symbol_name: &str,
    direction: u32,
    channels: usize,
    height: usize,
    width: usize,
) -> Result<SurfaceSpec> {
    let row_stride = align_up(2 * width, DMA_LINE_BYTES);
    let plane_stride = height
        .checked_mul(row_stride)
        .ok_or_else(|| anyhow!("surface planeStride overflow"))?;
    let batch_stride = channels
        .checked_mul(plane_stride)
        .ok_or_else(|| anyhow!("surface batchStride overflow"))?;
    ensure!(
        (1..=MAX_SEGMENT_VM_BYTES).contains(&batch_stride),
        "surface '{short_name}' span {batch_stride} outside 1..=256 MiB"
    );
    let alloc = align_up(batch_stride, PAGE_SIZE);
    let sect_size =
        if target.profile().fvmlib_use_span_size { batch_stride } else { alloc };
    Ok(SurfaceSpec {
        short_name: short_name.to_owned(),
        symbol_name: symbol_name.to_owned(),
        direction,
        channels: u32_checked(channels, "surface channels")?,
        height: u32_checked(height, "surface height")?,
        width: u32_checked(width, "surface width")?,
        row_stride: row_stride as u64,
        plane_stride: plane_stride as u64,
        batch_stride: batch_stride as u64,
        section_size: sect_size as u64,
        alloc_size: alloc as u64,
    })
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn push_fixed_ascii(out: &mut Vec<u8>, s: &str, width: usize) -> Result<()> {
    let bytes = s.as_bytes();
    ensure!(bytes.len() < width, "string '{s}' exceeds fixed width {width}");
    out.extend_from_slice(bytes);
    out.resize(out.len() + width - bytes.len(), 0);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_segment_header(
    out: &mut Vec<u8>,
    seg_name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    prot: u32,
    nsects: u32,
    flags: u32,
) -> Result<()> {
    let cmdsize = 72u32 + nsects * 80;
    push_u32(out, LC_SEGMENT_64);
    push_u32(out, cmdsize);
    push_fixed_ascii(out, seg_name, 16)?;
    push_u64(out, vmaddr);
    push_u64(out, vmsize);
    push_u64(out, fileoff);
    push_u64(out, filesize);
    push_u32(out, prot);
    push_u32(out, prot);
    push_u32(out, nsects);
    push_u32(out, flags);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_section_header(
    out: &mut Vec<u8>,
    sect_name: &str,
    seg_name: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    reloff: u32,
    nreloc: u32,
    flags: u32,
) -> Result<()> {
    push_fixed_ascii(out, sect_name, 16)?;
    push_fixed_ascii(out, seg_name, 16)?;
    push_u64(out, addr);
    push_u64(out, size);
    push_u32(out, offset);
    push_u32(out, align);
    push_u32(out, reloff);
    push_u32(out, nreloc);
    push_u32(out, flags);
    out.resize(out.len() + 12, 0);
    Ok(())
}

fn build_buffer_ref(addr: u64, short_name: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(32);
    push_u32(&mut buf, LC_BUF_REF);
    push_u32(&mut buf, 32);
    push_u64(&mut buf, 0x18);
    push_u64(&mut buf, addr);
    push_fixed_ascii(&mut buf, short_name, 8)?;
    Ok(buf)
}

fn build_tensor_descriptor(s: &SurfaceSpec) -> Result<Vec<u8>> {
    let sym = s.symbol_name.as_bytes();
    let short = s.short_name.as_bytes();
    ensure!(!sym.is_empty() && sym.len() <= 255, "invalid symbol_name len");
    ensure!(!short.is_empty() && short.len() <= 7, "invalid short_name len");
    let short_off = 0xd3d + sym.len() + 1;
    let cmdsize = align_up(short_off + short.len() + 1, 8).max(0xd48);
    ensure!(cmdsize <= 0x4000, "tensor descriptor cmdsize exceeds 16 KiB");

    let mut buf = vec![0u8; cmdsize];
    put_u32(&mut buf, 0x00, LC_DESCRIPTOR);
    put_u32(&mut buf, 0x04, cmdsize as u32);
    put_u32(&mut buf, 0x08, DESC_SUBTYPE_TENSOR);
    put_u32(&mut buf, 0x0c, 0x34a);
    put_u32(&mut buf, 0x10, 3);
    put_u32(&mut buf, 0x14, s.direction);
    put_u32(&mut buf, 0x18, 0xd38);
    put_u32(&mut buf, 0x20, 0xd3d);
    put_u32(&mut buf, 0x24, 5); // fp16
    put_u32(&mut buf, 0x28, 1); // N = 1
    put_u32(&mut buf, 0x2c, s.channels);
    put_u32(&mut buf, 0x30, s.height);
    put_u32(&mut buf, 0x34, s.width);
    put_u32(&mut buf, 0x38, 1);
    put_u64(&mut buf, 0x50, s.batch_stride);
    put_u64(&mut buf, 0x58, s.plane_stride);
    put_u64(&mut buf, 0x60, s.row_stride);
    put_u64(&mut buf, 0x68, 2); // element size = 2 bytes (fp16)
    put_u64(&mut buf, 0x70, s.batch_stride);
    put_u32(&mut buf, 0x78, 1);
    put_u32(&mut buf, 0x7c, short_off as u32);
    put_u64(&mut buf, 0x80, s.batch_stride);
    buf[0xd38..0xd3c].copy_from_slice(b"main");
    buf[0xd3d..0xd3d + sym.len()].copy_from_slice(sym);
    buf[short_off..short_off + short.len()].copy_from_slice(short);
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn build_program_descriptor(
    text_addr: u64,
    const_addr: u64,
    scratch_addr: Option<u64>,
    surface_addrs: &[u64],
    kernel_addr: u64,
    text_words: u32,
    task_count: u32,
    record_count: u32,
    work_hint: u32,
    scratch_usable: Option<u32>,
) -> Vec<u8> {
    let has_scratch = scratch_addr.is_some();
    let cmdsize =
        if has_scratch { PROG_DESC_SCRATCH_SIZE } else { PROG_DESC_LINEAR_SIZE };
    let mut buf = vec![0u8; cmdsize];
    put_u32(&mut buf, 0x00, LC_DESCRIPTOR);
    put_u32(&mut buf, 0x04, cmdsize as u32);
    put_u32(&mut buf, 0x08, DESC_SUBTYPE_PROGRAM);
    put_u32(&mut buf, 0x0c, if has_scratch { 0x22a } else { 0x222 });
    put_u64(&mut buf, 0x10, text_addr);
    put_u64(&mut buf, 0x20, const_addr);
    if let Some(sc_addr) = scratch_addr {
        // BAR slot 3 at +0x40
        put_u64(&mut buf, 0x40, sc_addr);
    }

    // Surface BARs start at 6 in descriptor order. The kernel follows them.
    for (i, addr) in surface_addrs.iter().copied().chain([kernel_addr]).enumerate() {
        put_u64(&mut buf, BAR_TABLE_OFFSET_SLOT6 + 16 * i, addr);
    }

    put_u64(&mut buf, 0x810, text_addr);
    put_u32(&mut buf, 0x820, 4);
    put_u32(&mut buf, 0x824, text_words);
    put_u32(&mut buf, 0x830, task_count);
    put_u32(&mut buf, 0x838, u32::MAX);
    put_u32(&mut buf, 0x83c, u32::MAX);
    put_u32(&mut buf, 0x844, 0xffff);
    put_u32(&mut buf, 0x848, if has_scratch { 0x8b8 } else { 0x898 });
    let usable_val = scratch_usable.unwrap_or(0);
    if has_scratch {
        put_u32(&mut buf, 0x858, usable_val);
    }
    put_u32(&mut buf, 0x860, record_count);
    put_u32(&mut buf, 0x868, 4); // trailer_bar
    if !has_scratch {
        put_u32(&mut buf, 0x870, 2); // trailer record count (perf + work_hint)
        put_u32(&mut buf, 0x878, 7);
        put_u32(&mut buf, 0x87c, 8);
        put_u32(&mut buf, 0x880, 0x461c_4000); // 10000.0f
        put_u32(&mut buf, 0x888, 9);
        put_u32(&mut buf, 0x88c, 8);
        put_u32(&mut buf, 0x890, work_hint);
        buf[0x898..0x89c].copy_from_slice(b"main");
    } else {
        put_u32(&mut buf, 0x870, 4); // scratch_usable + scratch_cfg + perf + work_hint
        put_u32(&mut buf, 0x878, 2);
        put_u32(&mut buf, 0x87c, 8);
        put_u32(&mut buf, 0x880, usable_val);
        put_u32(&mut buf, 0x888, 3);
        put_u32(&mut buf, 0x88c, 8);
        put_u32(&mut buf, 0x890, 0x0802_0004);
        put_u32(&mut buf, 0x894, 8);
        put_u32(&mut buf, 0x898, 7);
        put_u32(&mut buf, 0x89c, 8);
        put_u32(&mut buf, 0x8a0, 0x461c_4000); // 10000.0f
        put_u32(&mut buf, 0x8a8, 9);
        put_u32(&mut buf, 0x8ac, 8);
        put_u32(&mut buf, 0x8b0, work_hint);
        buf[0x8b8..0x8bc].copy_from_slice(b"main");
    }
    buf
}

fn build_ident_command(ident: &str) -> Result<Vec<u8>> {
    let bytes = ident.as_bytes();
    let cmdsize = align_up(8 + bytes.len() + 1, 8);
    ensure!(cmdsize > 8 && cmdsize <= 4096, "invalid LC_IDENT size");
    let mut buf = vec![0u8; cmdsize];
    put_u32(&mut buf, 0, LC_IDENT);
    put_u32(&mut buf, 4, cmdsize as u32);
    buf[8..8 + bytes.len()].copy_from_slice(bytes);
    Ok(buf)
}

fn emit_hwx(
    target: AneTarget,
    surfaces: &[SurfaceSpec],
    kernel_bytes: &[u8],
    scratch_bytes: Option<usize>,
    tasks: &[TaskDesc],
) -> Result<Vec<u8>> {
    ensure!(
        !kernel_bytes.is_empty() && kernel_bytes.len() <= MAX_SEGMENT_VM_BYTES,
        "kernel size {} outside 1..=256 MiB",
        kernel_bytes.len()
    );
    ensure!(
        (2..=DRM_ANE_H16_SURFACES_MAX).contains(&surfaces.len()),
        "invalid HWX surface count"
    );
    let scratch_plan = match scratch_bytes {
        None | Some(0) => None,
        Some(sc_bytes) => {
            ensure!(
                sc_bytes <= MAX_SEGMENT_VM_BYTES,
                "scratch size {sc_bytes} exceeds 256 MiB"
            );
            let sc_vm = align_up(sc_bytes, PAGE_SIZE);
            ensure!(
                sc_vm <= MAX_SEGMENT_VM_BYTES,
                "scratch vmsize {sc_vm} exceeds 256 MiB"
            );
            Some((sc_bytes, sc_vm, u32_checked(sc_bytes, "scratch usable")?))
        }
    };
    let enc_text = encode_tasks(target, tasks)?;

    // VM layout: __PAGEZERO (0..0x4000), __DATA?, __TEXT, __KERN_0, __FVMLIB per surface.
    let mut vm_cursor = PAGE_SIZE as u64;
    let mut next_ordinal = 1u32;
    let mut scratch_vm_addr = None;
    let mut scratch_vm_size = 0usize;
    if let Some((_, sc_vm, _)) = scratch_plan {
        scratch_vm_addr = Some(vm_cursor);
        scratch_vm_size = sc_vm;
        vm_cursor += sc_vm as u64;
        next_ordinal += 1; // 1 = __bss
    }

    let text_vm_addr = vm_cursor;
    let const_rel_off = align_up(enc_text.bytes.len(), DMA_LINE_BYTES);
    let text_file_size = const_rel_off + TEXT_CONST_BYTES;
    let text_vm_size = align_up(text_file_size, PAGE_SIZE);
    ensure!(text_vm_size <= MAX_SEGMENT_VM_BYTES, "__TEXT vmsize exceeds 256 MiB");
    let const_vm_addr = text_vm_addr + const_rel_off as u64;
    vm_cursor += text_vm_size as u64;
    next_ordinal += 2; // __text, __const

    let kern_vm_addr = vm_cursor;
    let kern_ordinal = next_ordinal;
    let kern_vm_size = align_up(kernel_bytes.len(), PAGE_SIZE);
    ensure!(kern_vm_size <= MAX_SEGMENT_VM_BYTES, "__KERN_0 vmsize exceeds 256 MiB");
    vm_cursor += kern_vm_size as u64;
    next_ordinal += 1;

    let mut surf_vm_addrs = Vec::with_capacity(surfaces.len());
    let first_surface = next_ordinal as u8;
    let mut total_surf_vm = 0usize;
    for surface in surfaces {
        surf_vm_addrs.push(vm_cursor);
        vm_cursor += surface.alloc_size;
        total_surf_vm += surface.alloc_size as usize;
    }
    let non_guard_vm = scratch_vm_size + text_vm_size + kern_vm_size + total_surf_vm;
    ensure!(
        non_guard_vm <= MAX_NON_GUARD_VM_BYTES,
        "total non-guard VM size {non_guard_vm} exceeds 512 MiB"
    );

    let work_hint = total_surf_vm.min(u32::MAX as usize) as u32;
    let prog_desc = build_program_descriptor(
        text_vm_addr,
        const_vm_addr,
        scratch_vm_addr,
        &surf_vm_addrs,
        kern_vm_addr,
        (enc_text.bytes.len() / 4) as u32,
        enc_text.task_count,
        enc_text.record_count,
        work_hint,
        scratch_plan.map(|(_, _, u)| u),
    );
    let mut buf_refs = Vec::with_capacity(surfaces.len());
    let mut tensor_descs = Vec::with_capacity(surfaces.len());
    for (addr, surf) in surf_vm_addrs.iter().zip(surfaces) {
        buf_refs.push(build_buffer_ref(*addr, &surf.short_name)?);
        tensor_descs.push(build_tensor_descriptor(surf)?);
    }
    let ident_cmd = build_ident_command("lily")?;

    // Segments: __PAGEZERO (0 sects), __DATA? (1), __TEXT (2), __KERN_0 (1), __FVMLIB (1 each)
    let has_scratch = scratch_plan.is_some();
    let seg_cmd_bytes = 72
        + if has_scratch { 72 + 80 } else { 0 }
        + (72 + 2 * 80)
        + (72 + 80)
        + surfaces.len() * (72 + 80);
    let sizeofcmds = seg_cmd_bytes
        + 24
        + buf_refs.iter().map(Vec::len).sum::<usize>()
        + tensor_descs.iter().map(Vec::len).sum::<usize>()
        + prog_desc.len()
        + ident_cmd.len();
    // Each surface adds a segment, a buffer reference and a tensor descriptor.
    let ncmds = 6 + u32::from(has_scratch) + 3 * surfaces.len() as u32;
    let header_end = 32 + sizeofcmds;
    let text_file_off = align_up(header_end, PAGE_SIZE);
    let text_file_end = text_file_off + text_file_size;
    let kern_file_off = align_up(text_file_end, PAGE_SIZE);
    let after_kern = kern_file_off + kernel_bytes.len();
    let rel_base = align_up(after_kern, 8);
    let reloff = if enc_text.reloc_offsets.is_empty() { 0 } else { rel_base };
    let after_rel = rel_base + enc_text.reloc_offsets.len() * 8;

    let mut strtab = vec![0u8];
    let mut sym_entries = Vec::with_capacity(surfaces.len() * 16);
    for i in 0..surfaces.len() {
        let strx = u32_checked(strtab.len(), "strx")?;
        strtab.extend_from_slice(surfaces[i].short_name.as_bytes());
        strtab.push(0);
        push_u32(&mut sym_entries, strx);
        sym_entries.push(0x0f);
        sym_entries.push(first_surface + i as u8);
        sym_entries.extend_from_slice(&0u16.to_le_bytes());
        push_u64(&mut sym_entries, surf_vm_addrs[i]);
    }
    let symoff = after_rel;
    let stroff = symoff + sym_entries.len();
    let total_file_size = stroff + strtab.len();
    ensure!(
        total_file_size <= MAX_HWX_BYTES,
        "emitted HWX size {total_file_size} exceeds maximum {MAX_HWX_BYTES}"
    );

    let mut out = Vec::with_capacity(total_file_size);
    push_u32(&mut out, HWX_MAGIC);
    push_u32(&mut out, HWX_CPU_TYPE);
    push_u32(&mut out, target.cpu_subtype());
    push_u32(&mut out, HWX_FILE_TYPE);
    push_u32(&mut out, ncmds);
    push_u32(&mut out, u32_checked(sizeofcmds, "sizeofcmds")?);
    push_u32(&mut out, HWX_HEADER_FLAGS);
    push_u32(&mut out, 0);

    // 1. __PAGEZERO
    push_segment_header(&mut out, "__PAGEZERO", 0, PAGE_SIZE as u64, 0, 0, 0, 0, 4)?;

    // 2. __DATA (optional scratch, emitted before __TEXT)
    if let (Some(sc_addr), Some((sc_bytes, sc_vm, _))) = (scratch_vm_addr, scratch_plan)
    {
        push_segment_header(&mut out, "__DATA", sc_addr, sc_vm as u64, 0, 0, 3, 1, 4)?;
        push_section_header(
            &mut out,
            "__bss",
            "__DATA",
            sc_addr,
            sc_bytes as u64,
            0,
            14,
            0,
            0,
            0x25,
        )?;
    }

    // 3. __TEXT
    let text_seg_flags = if has_scratch { 4 } else { 0 };
    let text_sect_flags = if enc_text.reloc_offsets.is_empty() { 0x28 } else { 0x128 };
    push_segment_header(
        &mut out,
        "__TEXT",
        text_vm_addr,
        text_vm_size as u64,
        text_file_off as u64,
        text_file_size as u64,
        5,
        2,
        text_seg_flags,
    )?;
    push_section_header(
        &mut out,
        "__text",
        "__TEXT",
        text_vm_addr,
        enc_text.bytes.len() as u64,
        u32_checked(text_file_off, "text_file_off")?,
        4,
        u32_checked(reloff, "reloff")?,
        u32_checked(enc_text.reloc_offsets.len(), "nreloc")?,
        text_sect_flags,
    )?;
    push_section_header(
        &mut out,
        "__const",
        "__TEXT",
        const_vm_addr,
        TEXT_CONST_BYTES as u64,
        u32_checked(text_file_off + const_rel_off, "const_file_off")?,
        6,
        0,
        0,
        0x26,
    )?;

    // 3. __KERN_0
    push_segment_header(
        &mut out,
        "__KERN_0",
        kern_vm_addr,
        kern_vm_size as u64,
        kern_file_off as u64,
        kernel_bytes.len() as u64,
        1,
        1,
        4,
    )?;
    push_section_header(
        &mut out,
        "__kern_0",
        "__KERN_0",
        kern_vm_addr,
        kernel_bytes.len() as u64,
        u32_checked(kern_file_off, "kern_file_off")?,
        6,
        0,
        0,
        0x26,
    )?;

    // 4. __FVMLIB surfaces
    for i in 0..surfaces.len() {
        let s = &surfaces[i];
        let (sect_name, sect_flags) =
            if s.direction == 1 { ("__const", 0x21) } else { ("__data", 0x23) };
        push_segment_header(
            &mut out,
            "__FVMLIB",
            surf_vm_addrs[i],
            s.alloc_size,
            0,
            0,
            s.direction,
            1,
            6,
        )?;
        push_section_header(
            &mut out,
            sect_name,
            "__FVMLIB",
            surf_vm_addrs[i],
            s.section_size,
            0,
            14,
            0,
            0,
            sect_flags,
        )?;
    }

    // 5. LC_SYMTAB
    push_u32(&mut out, LC_SYMTAB);
    push_u32(&mut out, 24);
    push_u32(&mut out, u32_checked(symoff, "symoff")?);
    push_u32(&mut out, surfaces.len() as u32);
    push_u32(&mut out, u32_checked(stroff, "stroff")?);
    push_u32(&mut out, u32_checked(strtab.len(), "strsize")?);

    // 6. Buffer refs, tensor descriptors, program descriptor, ident
    for br in &buf_refs {
        out.extend_from_slice(br);
    }
    for td in &tensor_descs {
        out.extend_from_slice(td);
    }
    out.extend_from_slice(&prog_desc);
    out.extend_from_slice(&ident_cmd);
    ensure!(out.len() == header_end, "internal HWX header length mismatch");

    // File payloads
    out.resize(text_file_off, 0);
    out.extend_from_slice(&enc_text.bytes);
    out.resize(text_file_off + text_file_size, 0);

    out.resize(kern_file_off, 0);
    out.extend_from_slice(kernel_bytes);

    if !enc_text.reloc_offsets.is_empty() {
        out.resize(reloff, 0);
        let reloc_info = (7u32 << 24) | (kern_ordinal & 0x00ff_ffff);
        for &patch in &enc_text.reloc_offsets {
            push_u32(&mut out, patch);
            push_u32(&mut out, reloc_info);
        }
    }

    out.resize(symoff, 0);
    out.extend_from_slice(&sym_entries);
    out.extend_from_slice(&strtab);
    ensure!(out.len() == total_file_size, "internal HWX file length mismatch");

    Ok(out)
}

// ---------------------------------------------------------------------------
// Public entry points: FP16, INT8, and INT4 dense linear compilers
// ---------------------------------------------------------------------------

/// Compiles a dense FP16 linear projection `Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])`
/// into an H16 or H17 `.hwx` container.
///
/// `weights_f16` holds `N * K` IEEE-754 FP16 values in `[N, K]` row-major order.
pub fn compile_linear_fp16(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    weights_f16: &[u16],
    bias_f16: Option<&[u16]>,
) -> Result<CompiledLinear> {
    let projection =
        Fp16Projection { input: 0, channels: n, weights: weights_f16, bias: bias_f16 };
    compile_fp16_projections(target_chip, m, &[k], &[projection])
}

/// Each output selects one input. Several projections can read a surface
/// without repacking the same activation or launching separate programs.
pub(crate) struct Fp16Projection<'a> {
    pub input: usize,
    pub channels: usize,
    pub weights: &'a [u16],
    pub bias: Option<&'a [u16]>,
}

/// Inputs precede outputs in HWX order. K and N report aggregate channels
/// across each direction. All slices share a single task and hazard sequence.
pub(crate) fn compile_fp16_projections(
    target_chip: u32,
    m: usize,
    inputs: &[usize],
    outputs: &[Fp16Projection<'_>],
) -> Result<CompiledLinear> {
    let target = AneTarget::from_chip_family(target_chip)?;
    let count = inputs.len() + outputs.len();
    ensure!(
        !inputs.is_empty() && !outputs.is_empty() && count <= DRM_ANE_H16_SURFACES_MAX,
        "invalid FP16 projection surface counts"
    );
    ensure!((1..=65535).contains(&m), "invalid M/W={m}");
    let mut surfaces = Vec::with_capacity(count);
    for (i, &k) in inputs.iter().enumerate() {
        let name = if i == 0 { "x".to_owned() } else { format!("x{i}") };
        ensure!(outputs.iter().any(|p| p.input == i), "unused input {i}");
        surfaces.push(make_fp16_surface(
            target,
            &name,
            &format!("input_{name}"),
            1,
            k,
            1,
            m,
        )?);
    }
    let mut tasks = Vec::new();
    for (i, p) in outputs.iter().enumerate() {
        let k =
            *inputs.get(p.input).ok_or_else(|| anyhow!("invalid input {}", p.input))?;
        let n = p.channels;
        let expected_w = n.checked_mul(k).ok_or_else(|| anyhow!("N*K overflow"))?;
        ensure!(
            p.weights.len() == expected_w,
            "weights_f16 len {} != N*K ({expected_w})",
            p.weights.len()
        );
        if let Some(b) = p.bias {
            ensure!(b.len() == n, "bias_f16 len {} != N ({n})", b.len());
        }
        let name = if i == 0 { "y".to_owned() } else { format!("y{i}") };
        surfaces.push(make_fp16_surface(
            target,
            &name,
            &format!("output_{name}"),
            2,
            n,
            1,
            m,
        )?);
        let slices =
            choose_output_slices(target, 1, m, k, n, |dc| ChunkSizing::Fp16 {
                bias_in_kernel: p.bias.is_some() && dc > 1,
                extra_lut_bytes: 0,
            })?;
        ensure!(
            tasks.len() + slices.len() <= MAX_SPLIT_TASKS,
            "too many FP16 projection tasks"
        );
        let mut c0 = 0;
        for dc in slices {
            tasks.push((i, c0, dc));
            c0 += dc;
        }
    }

    let out_plane_stride = surface_row_stride(m);
    let mut task_descs = Vec::with_capacity(tasks.len());
    let mut peak_l2 = 0usize;
    let mut all_direct = true;
    let mut kern_buf = Vec::new();
    for (i, &(output, c0, dc)) in tasks.iter().enumerate() {
        let p = &outputs[output];
        let k = inputs[p.input];
        let sh_i = Conv1x1Shape { h: 1, w: m, cin: k, cout: dc };
        let w_slice = &p.weights[c0 * k..(c0 + dc) * k];
        let b_slice = p.bias.map(|b| &b[c0..c0 + dc]);
        let has_bias = p.bias.is_some();
        let sizing = ChunkSizing::Fp16 {
            bias_in_kernel: has_bias && dc > 1,
            extra_lut_bytes: 0,
        };
        let t_i = choose_tiling_1x1(target, sh_i, sizing)?;
        let packed_i = pack_fp16_kernel(target, sh_i, t_i, w_slice, b_slice, None)?;

        let kern_off = align_up(kern_buf.len(), DMA_LINE_BYTES);
        ensure!(
            kern_off + packed_i.bytes.len() <= MAX_SEGMENT_VM_BYTES,
            "FP16 kernel exceeds 256 MiB"
        );
        kern_buf.resize(kern_off, 0);
        kern_buf.extend_from_slice(&packed_i.bytes);

        let res_lo = res_base_bytes_1x1(sh_i, t_i);
        let res_hi = res_lo + res_l2_bytes_1x1(target, sh_i, t_i);
        peak_l2 = peak_l2.max(res_hi);
        if !is_direct_1x1(target, sh_i, t_i) {
            all_direct = false;
        }
        // Consecutive linear slices share L2 `Src1Stage` (base 0) and
        // `ResStage` (`res_base`), so slices `i > 0` emit `src1_wait_ne5` +
        // `0x4d00 depKind=1, depDist=0` per M4/M5 Phase A2 / #191 ordering.
        let haz = i > 0;

        let out_off = c0 * out_plane_stride;
        let td = lower_linear_task_fp16(
            target,
            sh_i,
            t_i,
            &packed_i,
            i,
            tasks.len(),
            kern_off,
            out_off,
            haz,
            [
                BAR_SLOT_INPUT + p.input as u8,
                BAR_SLOT_INPUT + (inputs.len() + output) as u8,
                BAR_SLOT_INPUT + count as u8,
            ],
        )?;
        task_descs.push(td);
    }
    let in_surface_bytes =
        surfaces[..inputs.len()].iter().map(|s| s.alloc_size as usize).sum();
    let out_surface_bytes =
        surfaces[inputs.len()..].iter().map(|s| s.alloc_size as usize).sum();
    let hwx = emit_hwx(target, &surfaces, &kern_buf, None, &task_descs)?;
    Ok(CompiledLinear {
        target,
        m,
        k: inputs.iter().sum(),
        n: outputs.iter().map(|p| p.channels).sum(),
        quant: LinearQuant::Fp16,
        slices: tasks.iter().map(|t| t.2).collect(),
        has_bias: outputs.iter().any(|p| p.bias.is_some()),
        direct: all_direct,
        l2_use_bytes: peak_l2,
        kernel_bytes: kern_buf.len(),
        in_surface_bytes,
        out_surface_bytes,
        hwx,
    })
}

/// Compiles a native signed INT8 dense linear projection with per-tensor (`scales.len() == 1`)
/// or per-channel (`scales.len() == n`) positive scales and optional FP16 bias.
pub fn compile_linear_int8(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    codes: &[i8],
    scales: &[f32],
    bias_f16: Option<&[u16]>,
) -> Result<CompiledLinear> {
    compile_linear_quant(
        target_chip,
        m,
        k,
        n,
        LinearQuant::Int8,
        QuantFormatSpec::INT8,
        codes,
        scales,
        bias_f16,
    )
}

/// Compiles a native signed INT4 (`codes[i] in -8..=7`) dense linear projection with
/// per-tensor (`scales.len() == 1`) or per-channel (`scales.len() == n`) positive scales
/// and optional FP16 bias.
pub fn compile_linear_int4(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    codes: &[i8],
    scales: &[f32],
    bias_f16: Option<&[u16]>,
) -> Result<CompiledLinear> {
    compile_linear_quant(
        target_chip,
        m,
        k,
        n,
        LinearQuant::Int4,
        QuantFormatSpec::INT4,
        codes,
        scales,
        bias_f16,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_linear_quant(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    quant: LinearQuant,
    fmt: QuantFormatSpec,
    codes: &[i8],
    scales: &[f32],
    bias_f16: Option<&[u16]>,
) -> Result<CompiledLinear> {
    let target = AneTarget::from_chip_family(target_chip)?;
    let full = Conv1x1Shape { h: 1, w: m, cin: k, cout: n };
    validate_conv1x1_shape(full)?;
    let expected_codes = n.checked_mul(k).ok_or_else(|| anyhow!("N*K overflow"))?;
    ensure!(
        codes.len() == expected_codes,
        "quant codes len {} != N*K ({expected_codes})",
        codes.len()
    );
    ensure!(
        scales.len() == 1 || scales.len() == n,
        "quant scales len {} must be 1 or N ({n})",
        scales.len()
    );
    if let Some(b) = bias_f16 {
        ensure!(b.len() == n, "bias_f16 len {} != N ({n})", b.len());
    }

    let has_bias = bias_f16.is_some();
    let per_channel_scales = scales.len() > 1;
    let slices = choose_output_slices(target, 1, m, k, n, |dc| ChunkSizing::Quant {
        w_kind: fmt.w_kind,
        w_width: fmt.w_width,
        per_lane_scale: per_channel_scales && dc > 1,
        bias_in_kernel: has_bias,
    })?;

    let out_plane_stride = surface_row_stride(m);
    let mut packed_slices = Vec::with_capacity(slices.len());
    let mut task_descs = Vec::with_capacity(slices.len());
    let mut peak_l2 = 0usize;
    let mut all_direct = true;
    let mut total_kern_bytes = 0usize;
    let mut c0 = 0usize;

    for (i, &dc) in slices.iter().enumerate() {
        let sh_i = Conv1x1Shape { h: 1, w: m, cin: k, cout: dc };
        let c_slice = &codes[c0 * k..(c0 + dc) * k];
        let s_slice = if per_channel_scales { &scales[c0..c0 + dc] } else { scales };
        let b_slice = bias_f16.map(|b| &b[c0..c0 + dc]);
        let sizing = ChunkSizing::Quant {
            w_kind: fmt.w_kind,
            w_width: fmt.w_width,
            per_lane_scale: per_channel_scales && dc > 1,
            bias_in_kernel: has_bias,
        };
        let t_i = choose_tiling_1x1(target, sh_i, sizing)?;
        let packed_i =
            pack_quant_kernel(target, sh_i, t_i, fmt, c_slice, s_slice, b_slice)?;

        let kern_off = align_up(total_kern_bytes, DMA_LINE_BYTES);
        total_kern_bytes = kern_off + packed_i.bytes.len();

        let res_lo = res_base_bytes_1x1(sh_i, t_i);
        let res_hi = res_lo + res_l2_bytes_1x1(target, sh_i, t_i);
        peak_l2 = peak_l2.max(res_hi);
        if !is_direct_1x1(target, sh_i, t_i) {
            all_direct = false;
        }
        // Consecutive linear slices share L2 `Src1Stage` (base 0) and
        // `ResStage` (`res_base`), so slices `i > 0` emit `src1_wait_ne5` +
        // `0x4d00 depKind=1, depDist=0` per M4/M5 Phase A2 / #191 ordering.
        let haz = i > 0;

        let out_off = c0 * out_plane_stride;
        let td = lower_linear_task_quant(
            target,
            sh_i,
            t_i,
            &packed_i,
            i,
            slices.len(),
            kern_off,
            out_off,
            haz,
        )?;
        packed_slices.push((kern_off, packed_i.bytes));
        task_descs.push(td);
        c0 += dc;
    }

    let mut kern_buf = vec![0u8; total_kern_bytes];
    for (kern_off, bytes) in packed_slices {
        kern_buf[kern_off..kern_off + bytes.len()].copy_from_slice(&bytes);
    }

    let in_surf = make_fp16_surface(target, "x", "input_x", 1, k, 1, m)?;
    let out_surf = make_fp16_surface(target, "y", "output_y", 2, n, 1, m)?;
    let in_surface_bytes = in_surf.alloc_size as usize;
    let out_surface_bytes = out_surf.alloc_size as usize;
    let hwx = emit_hwx(target, &[in_surf, out_surf], &kern_buf, None, &task_descs)?;

    Ok(CompiledLinear {
        target,
        m,
        k,
        n,
        quant,
        slices,
        has_bias,
        direct: all_direct,
        l2_use_bytes: peak_l2,
        kernel_bytes: kern_buf.len(),
        in_surface_bytes,
        out_surface_bytes,
        hwx,
    })
}

// ---------------------------------------------------------------------------
// Multi-op ANE subgraph compiler (128B NE LUT, PE binary ops, L2/DRAM graph)
// ---------------------------------------------------------------------------

/// Hardware 128-byte Neural Engine LUT activation kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutKind {
    Gelu,
    GeluTanh,
    Silu,
}

fn erf_approx_f64(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7, well below FP16 precision).
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-a * a).exp())
}

/// Builds the exact 128-byte (64-word) hardware Neural Engine LUT table for
/// `kind` (`Gelu` or `Silu`), matching the symmetric `mode = 0x0011` grid layout.
pub fn build_lut_table(kind: LutKind) -> [u8; LUT_TABLE_BYTES] {
    const F16_POS_ZERO: u16 = 0x0000;
    const F16_POS_ONE: u16 = 0x3c00;
    const F16_POS_INF: u16 = 0x7c00;

    let mut words = [0u16; 64];
    match kind {
        LutKind::Gelu => {
            let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
            words[0] = float_to_f16_canonical_zero(-4.0); // lo
            words[1] = F16_POS_INF; // hi
            words[2] = F16_POS_ZERO; // outLo
            words[3] = F16_POS_INF; // outHi
            for i in 0..33 {
                let u = (i as f64 - 16.0) / 4.0;
                let y = 0.5 * u * (1.0 + erf_approx_f64(u * inv_sqrt2));
                words[4 + i] = float_to_f16_canonical_zero(y);
            }
            words[37] = F16_POS_ZERO; // ls
            words[38] = F16_POS_ZERO; // li
            words[39] = F16_POS_ONE; // rs
            words[40] = F16_POS_ZERO; // ri
            words[41] = 2; // k
            words[42] = 0x0011; // mode
        }
        LutKind::GeluTanh => {
            // PyTorch / Gemma tanh-approximation GELU (`ggml_gelu_f32`).
            const SQRT_2_OVER_PI: f64 = 0.79788456080286535587989211986876;
            words[0] = float_to_f16_canonical_zero(-4.0); // lo
            words[1] = F16_POS_INF; // hi
            words[2] = F16_POS_ZERO; // outLo
            words[3] = F16_POS_INF; // outHi
            for i in 0..33 {
                let u = (i as f64 - 16.0) / 4.0;
                let y = 0.5
                    * u
                    * (1.0 + (SQRT_2_OVER_PI * u * (1.0 + 0.044715 * u * u)).tanh());
                words[4 + i] = float_to_f16_canonical_zero(y);
            }
            words[37] = F16_POS_ZERO; // ls
            words[38] = F16_POS_ZERO; // li
            words[39] = F16_POS_ONE; // rs
            words[40] = F16_POS_ZERO; // ri
            words[41] = 2; // k
            words[42] = 0x0011; // mode
        }
        LutKind::Silu => {
            words[0] = float_to_f16_canonical_zero(-8.0); // lo
            words[1] = F16_POS_INF; // hi
            words[2] = F16_POS_ZERO; // outLo
            words[3] = F16_POS_INF; // outHi
            for i in 0..33 {
                let u = (i as f64 - 16.0) / 2.0;
                let y = u / (1.0 + (-u).exp());
                words[4 + i] = float_to_f16_canonical_zero(y);
            }
            words[37] = F16_POS_ZERO; // ls
            words[38] = F16_POS_ZERO; // li
            words[39] = F16_POS_ONE; // rs
            words[40] = F16_POS_ZERO; // ri
            words[41] = 1; // k
            words[42] = 0x0011; // mode
        }
    }

    let mut out = [0u8; LUT_TABLE_BYTES];
    for (i, &w) in words.iter().enumerate() {
        let le = w.to_le_bytes();
        out[2 * i] = le[0];
        out[2 * i + 1] = le[1];
    }
    out
}

/// Weight matrix input for multi-op ANE subgraph compilers.
#[derive(Clone, Copy)]
pub enum WeightMatrix<'a> {
    Fp16 { weights: &'a [u16], bias: Option<&'a [u16]> },
    Int8 { codes: &'a [i8], scales: &'a [f32], bias: Option<&'a [u16]> },
    Int4 { codes: &'a [i8], scales: &'a [f32], bias: Option<&'a [u16]> },
}

impl<'a> WeightMatrix<'a> {
    fn quant(self) -> LinearQuant {
        match self {
            Self::Fp16 { .. } => LinearQuant::Fp16,
            Self::Int8 { .. } => LinearQuant::Int8,
            Self::Int4 { .. } => LinearQuant::Int4,
        }
    }

    fn validate(self, n: usize, k: usize, label: &str) -> Result<()> {
        let expected = n
            .checked_mul(k)
            .ok_or_else(|| anyhow!("{label}: N*K overflow ({n} x {k})"))?;
        match self {
            Self::Fp16 { weights, bias } => {
                ensure!(
                    weights.len() == expected,
                    "{label}: fp16 weights len {} != {expected}",
                    weights.len()
                );
                if let Some(b) = bias {
                    ensure!(b.len() == n, "{label}: bias len {} != {n}", b.len());
                }
            }
            Self::Int8 { codes, scales, bias } | Self::Int4 { codes, scales, bias } => {
                ensure!(
                    codes.len() == expected,
                    "{label}: quant codes len {} != {expected}",
                    codes.len()
                );
                ensure!(
                    scales.len() == 1 || scales.len() == n,
                    "{label}: quant scales len {} must be 1 or {n}",
                    scales.len()
                );
                if let Some(b) = bias {
                    ensure!(b.len() == n, "{label}: bias len {} != {n}", b.len());
                }
            }
        }
        Ok(())
    }

    fn chunk_sizing(self, dc: usize, extra_lut_bytes: usize) -> ChunkSizing {
        match self {
            Self::Fp16 { bias, .. } => ChunkSizing::Fp16 {
                bias_in_kernel: bias.is_some() && dc > 1,
                extra_lut_bytes,
            },
            Self::Int8 { scales, bias, .. } => ChunkSizing::Quant {
                w_kind: WKIND_INT8,
                w_width: 8,
                per_lane_scale: scales.len() > 1 && dc > 1,
                bias_in_kernel: bias.is_some(),
            },
            Self::Int4 { scales, bias, .. } => ChunkSizing::Quant {
                w_kind: WKIND_INT4,
                w_width: 4,
                per_lane_scale: scales.len() > 1 && dc > 1,
                bias_in_kernel: bias.is_some(),
            },
        }
    }

    fn slice_rows(self, c0: usize, dc: usize, k: usize) -> Self {
        match self {
            Self::Fp16 { weights, bias } => Self::Fp16 {
                weights: &weights[c0 * k..(c0 + dc) * k],
                bias: bias.map(|b| &b[c0..c0 + dc]),
            },
            Self::Int8 { codes, scales, bias } => Self::Int8 {
                codes: &codes[c0 * k..(c0 + dc) * k],
                scales: if scales.len() > 1 { &scales[c0..c0 + dc] } else { scales },
                bias: bias.map(|b| &b[c0..c0 + dc]),
            },
            Self::Int4 { codes, scales, bias } => Self::Int4 {
                codes: &codes[c0 * k..(c0 + dc) * k],
                scales: if scales.len() > 1 { &scales[c0..c0 + dc] } else { scales },
                bias: bias.map(|b| &b[c0..c0 + dc]),
            },
        }
    }
}

/// Compiled multi-op ANE subgraph artifact ready to load via
/// [`crate::ane::AneH16Program::load`].
#[derive(Clone, Debug)]
pub struct CompiledSubgraph {
    pub target: AneTarget,
    pub m: usize,
    pub in_channels: usize,
    pub mid_channels: usize,
    pub out_channels: usize,
    pub quant: LinearQuant,
    pub task_count: usize,
    pub l2_peak_bytes: usize,
    pub scratch_bytes: usize,
    pub kernel_bytes: usize,
    pub in_surface_bytes: usize,
    pub out_surface_bytes: usize,
    pub hwx: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Engine {
    Ne,
    Pe,
}

#[derive(Clone, Copy, Debug)]
struct L2Range {
    base: usize,
    bytes: usize,
}

impl L2Range {
    fn hi(self) -> usize {
        self.base + self.bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PortLoc {
    SurfaceIn,
    SurfaceOut { byte_off: usize },
    L2 { base: usize, bytes: usize },
    Scratch { byte_off: usize },
}

impl PortLoc {
    fn is_l2(self) -> bool {
        matches!(self, Self::L2 { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum L2AccessRole {
    Src1Stage,
    Src2Stage,
    Src1L2,
    Src2L2,
    ResStage,
    ResL2,
}

#[derive(Clone, Copy, Debug)]
struct L2Access {
    lo: usize,
    hi: usize,
    is_write: bool,
    role: L2AccessRole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DramResource {
    SurfaceIn,
    SurfaceOut,
    Scratch,
    Kernel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DramPort {
    Src1Dma,
    Src2Dma,
    ResDma,
    Kernel,
    Lut,
}

#[derive(Clone, Copy, Debug)]
struct DramAccess {
    resource: DramResource,
    lo: usize,
    hi: usize,
    is_write: bool,
    port: DramPort,
}

#[derive(Clone, Copy, Debug, Default)]
struct TaskSync {
    src1_wait_ne5: bool,
    src1_wait_pe22: bool,
    src1_handoff_ne: bool,
    src1_handoff_pe: bool,
    src2_wait_ne5: bool,
    src2_wait_pe22: bool,
    src2_handoff_ne: bool,
    src2_handoff_pe: bool,
    src1_dep_kind: u32,
    src1_dep_dist: u32,
    src2_dep_kind: u32,
    src2_dep_dist: u32,
    has_src1_dma: bool,
    has_src2_dma: bool,
}

fn intervals_overlap(lo1: usize, hi1: usize, lo2: usize, hi2: usize) -> bool {
    lo1 < hi2 && lo2 < hi1
}

fn l2_resident_bytes(c: usize, h: usize, w: usize) -> usize {
    let chs = 2 * align_up(w, 8);
    let row = c * chs;
    align_up(h * row, DMA_LINE_BYTES)
}

fn l2_block_mask(lo: usize, hi: usize) -> u32 {
    if lo >= hi {
        return 0;
    }
    let b0 = lo / 0x10000;
    let b1 = ((hi - 1) / 0x10000).min(31);
    let mut mask = 0u32;
    for b in b0..=b1 {
        if b < 32 {
            mask |= 1u32 << b;
        }
    }
    mask
}

fn max_end_of_ranges(rs: &[L2Range]) -> usize {
    rs.iter().map(|r| r.hi()).max().unwrap_or(0)
}

fn find_free_l2_offset(occupied: &[L2Range], bytes: usize) -> Option<usize> {
    let aligned = align_up(bytes, DMA_LINE_BYTES);
    let mut cands = Vec::with_capacity(occupied.len() + 1);
    cands.push(0usize);
    for r in occupied {
        cands.push(r.hi());
    }
    cands.sort_unstable();
    cands.dedup();
    for off in cands {
        if off + aligned <= L2_CAPACITY_BYTES
            && occupied.iter().all(|r| r.hi() <= off || off + aligned <= r.base)
        {
            return Some(off);
        }
    }
    None
}

fn place_temp_l2_buffers(occupied: &[L2Range], sizes: &[usize]) -> Option<Vec<usize>> {
    let mut occ = occupied.to_vec();
    let mut offs = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        let aligned = align_up(sz, DMA_LINE_BYTES);
        let off = find_free_l2_offset(&occ, aligned)?;
        offs.push(off);
        occ.push(L2Range { base: off, bytes: aligned });
    }
    Some(offs)
}

#[derive(Clone, Copy, Debug)]
struct ConvL2Plan {
    tiling: Tiling,
    direct: bool,
    src_stage_base: usize,
    res_stage_base: usize,
    l2_peak: usize,
}

fn conv_stage_bases_for_th(
    target: AneTarget,
    sh: Conv1x1Shape,
    probe: Tiling,
    src_is_l2: bool,
    res_is_l2: bool,
    occupied: &[L2Range],
    th: usize,
) -> Option<(usize, usize, usize)> {
    let cand = Tiling { tile_height: th, ..probe };
    let src_sz = if src_is_l2 { 0 } else { src_l2_bytes_1x1(sh, cand) };
    let res_sz = if res_is_l2 { 0 } else { res_l2_bytes_1x1(target, sh, cand) };
    let src_aligned = align_up(src_sz, DMA_LINE_BYTES);
    let res_aligned = align_up(res_sz, DMA_LINE_BYTES);
    match (src_is_l2, res_is_l2) {
        (true, true) => Some((0, 0, max_end_of_ranges(occupied))),
        (false, true) => place_temp_l2_buffers(occupied, &[src_sz]).map(|offs| {
            let peak = max_end_of_ranges(occupied).max(offs[0] + src_aligned);
            (offs[0], 0, peak)
        }),
        (true, false) => place_temp_l2_buffers(occupied, &[res_sz]).map(|offs| {
            let peak = max_end_of_ranges(occupied).max(offs[0] + res_aligned);
            (0, offs[0], peak)
        }),
        (false, false) => {
            place_temp_l2_buffers(occupied, &[src_sz, res_sz]).map(|offs| {
                let peak = max_end_of_ranges(occupied)
                    .max(offs[0] + src_aligned)
                    .max(offs[1] + res_aligned);
                (offs[0], offs[1], peak)
            })
        }
    }
}

fn max_conv_th_for_occupied(
    target: AneTarget,
    sh: Conv1x1Shape,
    probe: Tiling,
    src_is_l2: bool,
    res_is_l2: bool,
    occupied: &[L2Range],
) -> Option<(usize, usize, usize, usize)> {
    let ho = sh.h;
    if ho == 0 {
        return None;
    }
    if let Some((sb, rb, pk)) =
        conv_stage_bases_for_th(target, sh, probe, src_is_l2, res_is_l2, occupied, ho)
    {
        return Some((ho, sb, rb, pk));
    }
    if ho <= 1 {
        return None;
    }
    let mut lo = 1usize;
    let mut hi = ho - 1;
    let mut best: Option<(usize, usize, usize, usize)> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if let Some((sb, rb, pk)) = conv_stage_bases_for_th(
            target, sh, probe, src_is_l2, res_is_l2, occupied, mid,
        ) {
            best = Some((mid, sb, rb, pk));
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    if let Some((max_th, _, _, _)) = best
        && max_th > 0
        && max_th < ho
    {
        let bal_th = ho.div_ceil(ho.div_ceil(max_th));
        if bal_th >= 1
            && bal_th < max_th
            && let Some((sb, rb, pk)) = conv_stage_bases_for_th(
                target, sh, probe, src_is_l2, res_is_l2, occupied, bal_th,
            )
        {
            return Some((bal_th, sb, rb, pk));
        }
    }
    best
}

fn choose_conv_tiling_with_l2(
    target: AneTarget,
    sh: Conv1x1Shape,
    sizing: ChunkSizing,
    src_is_l2: bool,
    res_is_l2: bool,
    occupied: &[L2Range],
) -> Result<ConvL2Plan> {
    validate_conv1x1_shape(sh)?;
    let max_f = 4.min(ceil_log2(sh.cout));
    for log_ne in (0..=4).rev() {
        for fat in 0..=1 {
            for f in (0..=max_f).rev() {
                if f + fat > log_ne || (log_ne - f - fat) > 3 {
                    continue;
                }
                let Some(ocg) = choose_conv1x1_ocg(target, sh.cout, f) else {
                    continue;
                };
                for sh_pref in 0..=4 {
                    let strip_w = (128usize << fat) >> sh_pref;
                    if !(8..=256).contains(&strip_w) {
                        continue;
                    }
                    let c_min = cover_min(sh.w, strip_w, fat);
                    let sh_max_start = sh_pref.max(c_min);
                    if sh_max_start > 4 {
                        continue;
                    }
                    for sh_max in sh_max_start..=4 {
                        let probe = Tiling {
                            log_ne,
                            f,
                            fat,
                            ocg,
                            sh_pref,
                            sh_max,
                            tile_height: 1,
                        };
                        let groups = 1usize << f;
                        let chunks_ok = (0..groups).all(|g| {
                            group_chunk_bytes_1x1(sh, probe, g, sizing)
                                <= MAX_KERNEL_CHUNK_BYTES
                        });
                        if !chunks_ok {
                            continue;
                        }
                        if let Some((th, src_stage_base, res_stage_base, l2_peak)) =
                            max_conv_th_for_occupied(
                                target, sh, probe, src_is_l2, res_is_l2, occupied,
                            )
                        {
                            let cand = Tiling { tile_height: th, ..probe };
                            let direct = if res_is_l2 {
                                false
                            } else {
                                is_direct_1x1(target, sh, cand)
                            };
                            return Ok(ConvL2Plan {
                                tiling: cand,
                                direct,
                                src_stage_base,
                                res_stage_base,
                                l2_peak,
                            });
                        }
                    }
                }
            }
        }
    }
    bail!(
        "no legal {} conv1x1 L2 tiling fits for (H={}, W={}, Cin={}, Cout={})",
        target.profile().name,
        sh.h,
        sh.w,
        sh.cin,
        sh.cout
    )
}

#[derive(Clone, Copy, Debug)]
struct NeActL2Plan {
    sh_pref: usize,
    sh_max: usize,
    tile_height: usize,
    direct: bool,
    src_stage_base: usize,
    res_stage_base: usize,
    l2_peak: usize,
}

impl NeActL2Plan {
    fn strip_width(self) -> usize {
        128usize >> self.sh_pref
    }
}

fn ne_act_is_direct(target: AneTarget, w: usize, sh_max: usize) -> bool {
    target.profile().direct_threshold(0, sh_max) >= w.min(32)
}

fn choose_ne_act_tiling_with_l2(
    target: AneTarget,
    c: usize,
    h: usize,
    w: usize,
    src_is_l2: bool,
    res_is_l2: bool,
    occupied: &[L2Range],
) -> Result<NeActL2Plan> {
    for sh_pref in 0..=4 {
        let strip_w = 128usize >> sh_pref;
        let direct =
            if res_is_l2 { false } else { ne_act_is_direct(target, w, sh_pref) };
        let row = 2 * align_up(w, 8).min(strip_w);
        let src_sz = if src_is_l2 { 0 } else { h * c * row };
        let drow = 2 * align_up(w, 8).min(strip_w.max(32));
        let res_sz = if res_is_l2 {
            0
        } else if direct {
            512
        } else {
            h * c * drow
        };
        let placed = match (src_is_l2, res_is_l2) {
            (true, true) => Some((0, 0, max_end_of_ranges(occupied))),
            (false, true) => place_temp_l2_buffers(occupied, &[src_sz]).map(|offs| {
                (offs[0], 0, max_end_of_ranges(occupied).max(offs[0] + src_sz))
            }),
            (true, false) => place_temp_l2_buffers(occupied, &[res_sz]).map(|offs| {
                (0, offs[0], max_end_of_ranges(occupied).max(offs[0] + res_sz))
            }),
            (false, false) => {
                place_temp_l2_buffers(occupied, &[src_sz, res_sz]).map(|offs| {
                    let peak = max_end_of_ranges(occupied)
                        .max(offs[0] + src_sz)
                        .max(offs[1] + res_sz);
                    (offs[0], offs[1], peak)
                })
            }
        };
        if let Some((src_stage_base, res_stage_base, l2_peak)) = placed {
            return Ok(NeActL2Plan {
                sh_pref,
                sh_max: sh_pref,
                tile_height: h,
                direct,
                src_stage_base,
                res_stage_base,
                l2_peak,
            });
        }
    }
    bail!(
        "no legal {} NE LUT tiling fits L2 budget for ({c}x{h}x{w})",
        target.profile().name
    )
}

#[derive(Clone, Copy, Debug)]
struct Pe2L2Plan {
    k: usize,
    tile_height: usize,
    direct: bool,
    src1_stage_base: usize,
    src2_stage_base: usize,
    res_stage_base: usize,
    l2_peak: usize,
}

// Ported from aurora-silicon/vane@fdc23a62965053a698b3a0cf23840d7dbaa89a76
// (`Vane/Pe.lean`: `peIsDirect`, including the H16 k=5 last-strip-24 direct-write
// restriction).
fn pe_is_direct(target: AneTarget, out_w: usize, k: usize) -> bool {
    let strip_w = 1usize << k;
    if out_w > strip_w && !strip_w.is_multiple_of(32) {
        false
    } else if target.profile().pe_forbid_k5_last_strip_24 {
        let r = align_up(out_w, 8);
        let last_strip = if r == 0 { 0 } else { r - 32 * ((r - 1) / 32) };
        !(k == 5 && r > 32 && last_strip == 24)
    } else {
        true
    }
}

fn pe_direct_res_bytes(out_c: usize, drow: usize, th: usize) -> usize {
    align_up((out_c * drow * th).min(4 * drow * th).max(2048), DMA_LINE_BYTES)
}

fn choose_pe2_tiling_with_l2(
    target: AneTarget,
    c: usize,
    h: usize,
    w: usize,
    src1_is_l2: bool,
    src2_is_l2: bool,
    res_is_l2: bool,
    occupied: &[L2Range],
) -> Result<Pe2L2Plan> {
    let out_w_aligned = align_up(w, 8);
    let mut best: Option<(Pe2L2Plan, usize, usize, usize)> = None;
    for k in (5..=8).rev() {
        let strip_w = 1usize << k;
        let eff_strip_w = strip_w.max(32);
        let direct = if res_is_l2 { false } else { pe_is_direct(target, w, k) };
        let row = 2 * align_up(w, 8).min(eff_strip_w);
        let sz1 = if src1_is_l2 { 0 } else { h * c * row };
        let sz2 = if src2_is_l2 { 0 } else { h * c * row };
        let sz_res = if res_is_l2 {
            0
        } else if direct {
            pe_direct_res_bytes(c, row, h)
        } else {
            h * c * row
        };

        let mut occ = occupied.to_vec();
        let mut b1 = 0usize;
        let mut b2 = 0usize;
        let mut br = 0usize;
        let mut peak = max_end_of_ranges(occupied);
        let mut ok = true;
        if !src1_is_l2 {
            if let Some(off) = find_free_l2_offset(&occ, sz1) {
                b1 = off;
                peak = peak.max(off + sz1);
                occ.push(L2Range { base: off, bytes: align_up(sz1, DMA_LINE_BYTES) });
            } else {
                ok = false;
            }
        }
        if ok && !src2_is_l2 {
            if let Some(off) = find_free_l2_offset(&occ, sz2) {
                b2 = off;
                peak = peak.max(off + sz2);
                occ.push(L2Range { base: off, bytes: align_up(sz2, DMA_LINE_BYTES) });
            } else {
                ok = false;
            }
        }
        if ok && !res_is_l2 {
            if let Some(off) = find_free_l2_offset(&occ, sz_res) {
                br = off;
                peak = peak.max(off + sz_res);
            } else {
                ok = false;
            }
        }
        if ok {
            let strips = ceil_div(out_w_aligned, strip_w);
            let area = strip_w * h;
            let plan = Pe2L2Plan {
                k,
                tile_height: h,
                direct,
                src1_stage_base: b1,
                src2_stage_base: b2,
                res_stage_base: br,
                l2_peak: peak,
            };
            let better = match best {
                None => true,
                Some((bp, b_strips, b_area, b_sw)) => {
                    if plan.direct != bp.direct {
                        plan.direct
                    } else if strips != b_strips {
                        strips < b_strips
                    } else if area != b_area {
                        area > b_area
                    } else {
                        strip_w < b_sw
                    }
                }
            };
            if better {
                best = Some((plan, strips, area, strip_w));
            }
        }
    }
    best.map(|(p, _, _, _)| p).ok_or_else(|| {
        anyhow!(
            "no legal {} PE2 tiling fits L2 budget for ({c}x{h}x{w})",
            target.profile().name
        )
    })
}

enum PreTaskOp {
    ConvFp16 {
        sh: Conv1x1Shape,
        plan: ConvL2Plan,
        packed: PackedFp16Kernel,
        kern_base_off: usize,
    },
    ConvQuant {
        sh: Conv1x1Shape,
        plan: ConvL2Plan,
        packed: PackedQuantKernel,
        kern_base_off: usize,
    },
    NeLut {
        c: usize,
        h: usize,
        w: usize,
        plan: NeActL2Plan,
        lut_kern_off: usize,
    },
    PeMul {
        c: usize,
        h: usize,
        w: usize,
        plan: Pe2L2Plan,
    },
}

struct PreTask {
    task_id: usize,
    engine: Engine,
    src1_loc: PortLoc,
    src1_producer: Option<usize>,
    src2_loc: Option<PortLoc>,
    res_loc: PortLoc,
    live_l2_mask: u32,
    l2_accesses: Vec<L2Access>,
    dram_accesses: Vec<DramAccess>,
    op: PreTaskOp,
}

impl PreTask {
    fn has_src1_dma(&self) -> bool {
        !self.src1_loc.is_l2()
    }

    fn has_src2_dma(&self) -> bool {
        self.src2_loc.is_some_and(|l| !l.is_l2())
    }
}

fn reach_table<F>(n: usize, step: F) -> Vec<Vec<bool>>
where
    F: Fn(usize, usize) -> bool,
{
    let mut tbl = vec![vec![false; n]; n];
    for m in 0..n {
        for k in 0..m {
            let mut ok = step(k, m);
            if !ok {
                for j in (k + 1)..m {
                    if step(j, m) && tbl[j][k] {
                        ok = true;
                        break;
                    }
                }
            }
            tbl[m][k] = ok;
        }
    }
    tbl
}

fn src1_dram_reads_from_write(tj: &PreTask, ti: &PreTask) -> bool {
    ti.dram_accesses.iter().any(|b| {
        b.port == DramPort::Src1Dma
            && tj.dram_accesses.iter().any(|a| {
                a.is_write
                    && a.resource == b.resource
                    && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
            })
    })
}

fn latest_engine_arrays(tasks: &[PreTask]) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let n = tasks.len();
    let mut latest_ne = Vec::with_capacity(n);
    let mut latest_pe = Vec::with_capacity(n);
    let mut last_ne = None;
    let mut last_pe = None;
    for (i, t) in tasks.iter().enumerate() {
        latest_ne.push(last_ne);
        latest_pe.push(last_pe);
        match t.engine {
            Engine::Ne => last_ne = Some(i),
            Engine::Pe => last_pe = Some(i),
        }
    }
    (latest_ne, latest_pe)
}

/// Independent transitive-closure happens-before reachability tables matching
/// `aurora-silicon/vane@370e1be` (`Vane/Verify.lean`: `stepHB`, `stepHBL`,
/// `buildHBReachTables`).
///
/// Whole-task DRAM-drain happens-before (`hb_tbl`) is established only by
/// explicit `0x4104` (`src1`) wait bits (`src1_wait_ne5`, `src1_wait_pe22`).
/// L2-only happens-before (`hbl_tbl`) additionally includes PE->PE program
/// order (`po_pe`), excluding NE->NE `po_ne` which does not hold tail-first
/// L2 reads on M4/M5 silicon.
fn build_hb_tables(
    tasks: &[PreTask],
    syncs: &[TaskSync],
) -> (Vec<Vec<bool>>, Vec<Vec<bool>>, Vec<Option<usize>>, Vec<Option<usize>>) {
    let n = tasks.len();
    let (latest_ne, latest_pe) = latest_engine_arrays(tasks);

    let hb_step = |j: usize, i: usize| -> bool {
        if !(j < i && i < n) {
            return false;
        }
        let tj = &tasks[j];
        let si = &syncs[i];
        let w5 = tj.engine == Engine::Ne && si.src1_wait_ne5;
        let w_pe =
            tj.engine == Engine::Pe && latest_pe[i] == Some(j) && si.src1_wait_pe22;
        w5 || w_pe
    };

    let hbl_step = |j: usize, i: usize| -> bool {
        if !(j < i && i < n) {
            return false;
        }
        hb_step(j, i) || (tasks[i].engine == Engine::Pe && latest_pe[i] == Some(j))
    };

    let hb_tbl = reach_table(n, hb_step);
    let hbl_tbl = reach_table(n, hbl_step);
    (hb_tbl, hbl_tbl, latest_ne, latest_pe)
}

/// Fast O(N^2) transitive-closure rebuild of `(hb_tbl, hbl_tbl)` matching
/// [`build_hb_tables`] using a running union of reachable predecessors over
/// prior NE tasks (`Vane/Backend/SyncAndEmit.lean`: `rebuildHBReachTablesFast`).
fn rebuild_hb_tables_fast(
    tasks: &[PreTask],
    latest_pe: &[Option<usize>],
    syncs: &[TaskSync],
) -> (Vec<Vec<bool>>, Vec<Vec<bool>>) {
    let n = tasks.len();
    let mut hb_tbl: Vec<Vec<bool>> = Vec::with_capacity(n);
    let mut hbl_tbl: Vec<Vec<bool>> = Vec::with_capacity(n);
    let mut hb_ne_union = vec![false; n];
    let mut hbl_ne_union = vec![false; n];

    for r in 0..n {
        let sr = &syncs[r];
        let is_pe = tasks[r].engine == Engine::Pe;
        let lp = latest_pe[r];

        let mut hb_row =
            if sr.src1_wait_ne5 { hb_ne_union.clone() } else { vec![false; n] };
        if sr.src1_wait_pe22
            && let Some(lp_idx) = lp
        {
            let lp_row = &hb_tbl[lp_idx];
            hb_row[lp_idx] = true;
            for k in 0..lp_idx {
                if lp_row[k] {
                    hb_row[k] = true;
                }
            }
        }

        let mut hbl_row =
            if sr.src1_wait_ne5 { hbl_ne_union.clone() } else { vec![false; n] };
        if (sr.src1_wait_pe22 || is_pe)
            && let Some(lp_idx) = lp
        {
            let lp_row = &hbl_tbl[lp_idx];
            hbl_row[lp_idx] = true;
            for k in 0..lp_idx {
                if lp_row[k] {
                    hbl_row[k] = true;
                }
            }
        }

        if tasks[r].engine == Engine::Ne {
            hb_ne_union[r] = true;
            hbl_ne_union[r] = true;
            for k in 0..r {
                if hb_row[k] {
                    hb_ne_union[k] = true;
                }
                if hbl_row[k] {
                    hbl_ne_union[k] = true;
                }
            }
        }

        hb_tbl.push(hb_row);
        hbl_tbl.push(hbl_row);
    }

    (hb_tbl, hbl_tbl)
}

fn v_ne_src1_barrier(
    tasks: &[PreTask],
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    k: usize,
    i: usize,
) -> bool {
    let ti = &tasks[i];
    let si = &syncs[i];
    ti.engine == Engine::Ne
        && si.has_src1_dma
        && si.src1_dep_kind == 1
        && si.src1_dep_dist == 0
        && (k == i - 1 || hb_tbl[i - 1][k])
}

fn v_dram_raw_kind(
    tasks: &[PreTask],
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    k: usize,
    i: usize,
) -> bool {
    let ti = &tasks[i];
    let si = &syncs[i];
    ti.engine != Engine::Ne
        && si.has_src1_dma
        && (si.src1_dep_kind == 1 || si.src1_dep_kind == 2)
        && si.src1_dep_dist == 0
        && src1_dram_reads_from_write(&tasks[i - 1], ti)
        && (k == i - 1 || hb_tbl[i - 1][k])
}

fn v_src2_kind(
    tasks: &[PreTask],
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    k: usize,
    i: usize,
) -> bool {
    let si = &syncs[i];
    tasks[i - 1].engine == Engine::Pe
        && si.has_src2_dma
        && (si.src2_dep_kind == 1 || si.src2_dep_kind == 2)
        && si.src2_dep_dist == 0
        && (k == i - 1 || hb_tbl[i - 1][k])
}

fn v_src1_wait22(
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    latest_pe: Option<usize>,
    k: usize,
    i: usize,
) -> bool {
    syncs[i].src1_wait_pe22 && latest_pe.is_some_and(|j| k == j || hb_tbl[j][k])
}

fn v_src1_wait5(
    tasks: &[PreTask],
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    k: usize,
    i: usize,
) -> bool {
    syncs[i].src1_wait_ne5
        && (tasks[k].engine == Engine::Ne
            || (0..i)
                .any(|j| tasks[j].engine == Engine::Ne && (k == j || hb_tbl[j][k])))
}

fn v_src2_wait22(
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    latest_pe: Option<usize>,
    k: usize,
    i: usize,
) -> bool {
    syncs[i].src2_wait_pe22 && latest_pe.is_some_and(|j| k == j || hb_tbl[j][k])
}

fn v_src2_wait5(
    tasks: &[PreTask],
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    k: usize,
    i: usize,
) -> bool {
    syncs[i].src2_wait_ne5
        && (tasks[k].engine == Engine::Ne
            || (0..i)
                .any(|j| tasks[j].engine == Engine::Ne && (k == j || hb_tbl[j][k])))
}

#[allow(clippy::too_many_arguments)]
fn v_l2_pair_ordered(
    tasks: &[PreTask],
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    hbl_tbl: &[Vec<bool>],
    latest_pe: Option<usize>,
    k: usize,
    i: usize,
    a: L2Access,
    b: L2Access,
) -> bool {
    let ti = &tasks[i];
    let si = &syncs[i];
    let res_needs_r = a.role == L2AccessRole::ResStage;
    let handoff3 = a.is_write
        && a.role == L2AccessRole::ResL2
        && !res_needs_r
        && b.role == L2AccessRole::Src1L2
        && si.src1_handoff_pe
        && latest_pe.is_some_and(|j| k == j || hbl_tbl[j][k]);
    if ti.engine == Engine::Pe
        && (b.role == L2AccessRole::Src2Stage || b.role == L2AccessRole::Src2L2)
    {
        v_src2_wait22(syncs, hb_tbl, latest_pe, k, i)
            || v_src2_wait5(tasks, syncs, hb_tbl, k, i)
            || v_src2_kind(tasks, syncs, hb_tbl, k, i)
    } else if ti.engine == Engine::Ne
        && si.has_src1_dma
        && b.role != L2AccessRole::ResStage
        && b.role != L2AccessRole::ResL2
    {
        if b.role == L2AccessRole::Src1Stage && res_needs_r {
            (v_src1_wait5(tasks, syncs, hb_tbl, k, i)
                || v_src1_wait22(syncs, hb_tbl, latest_pe, k, i))
                && v_ne_src1_barrier(tasks, syncs, hb_tbl, k, i)
        } else {
            v_ne_src1_barrier(tasks, syncs, hb_tbl, k, i)
        }
    } else if b.role == L2AccessRole::Src1Stage && res_needs_r {
        v_src1_wait5(tasks, syncs, hb_tbl, k, i)
            || v_src1_wait22(syncs, hb_tbl, latest_pe, k, i)
    } else if res_needs_r {
        hb_tbl[i][k]
    } else {
        hbl_tbl[i][k] || handoff3
    }
}

#[allow(clippy::too_many_arguments)]
fn v_dram_pair_ordered(
    tasks: &[PreTask],
    syncs: &[TaskSync],
    hb_tbl: &[Vec<bool>],
    latest_pe: Option<usize>,
    k: usize,
    i: usize,
    a: DramAccess,
    b: DramAccess,
) -> bool {
    let ti = &tasks[i];
    let si = &syncs[i];
    if ti.engine == Engine::Ne && b.port == DramPort::Src1Dma {
        a.is_write && v_ne_src1_barrier(tasks, syncs, hb_tbl, k, i)
    } else if ti.engine == Engine::Pe && b.port == DramPort::Src2Dma {
        v_src2_kind(tasks, syncs, hb_tbl, k, i)
            || v_src2_wait22(syncs, hb_tbl, latest_pe, k, i)
            || v_src2_wait5(tasks, syncs, hb_tbl, k, i)
    } else if ti.engine == Engine::Ne && si.has_src1_dma && b.port != DramPort::ResDma {
        v_ne_src1_barrier(tasks, syncs, hb_tbl, k, i)
    } else if a.is_write && !b.is_write {
        hb_tbl[i][k] || v_dram_raw_kind(tasks, syncs, hb_tbl, k, i)
    } else {
        hb_tbl[i][k]
    }
}

fn latest_engine_before(tasks: &[PreTask], eng: Engine, i: usize) -> Option<usize> {
    (0..i).rev().find(|&j| tasks[j].engine == eng)
}

fn latest_scratch_writer_before(
    tasks: &[PreTask],
    i: usize,
    lo: usize,
    hi: usize,
) -> Option<usize> {
    (0..i).rev().find(|&j| {
        tasks[j].dram_accesses.iter().any(|a| {
            a.resource == DramResource::Scratch
                && a.is_write
                && intervals_overlap(a.lo, a.hi, lo, hi)
        })
    })
}

fn set_src1_wait(s: &mut TaskSync, eng: Engine) -> bool {
    match eng {
        Engine::Ne => {
            if !s.src1_wait_ne5 {
                s.src1_wait_ne5 = true;
                s.src1_handoff_ne = false;
                true
            } else {
                false
            }
        }
        Engine::Pe => {
            if !s.src1_wait_pe22 {
                s.src1_wait_pe22 = true;
                s.src1_handoff_pe = false;
                true
            } else {
                false
            }
        }
    }
}

fn set_src2_wait(s: &mut TaskSync, eng: Engine) -> bool {
    match eng {
        Engine::Ne => {
            if !s.src2_wait_ne5 {
                s.src2_wait_ne5 = true;
                true
            } else {
                false
            }
        }
        Engine::Pe => {
            if !s.src2_wait_pe22 {
                s.src2_wait_pe22 = true;
                true
            } else {
                false
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_apply_wait(
    tasks: &[PreTask],
    latest_pe: &[Option<usize>],
    is_src2: bool,
    k: usize,
    target: usize,
    eng: Engine,
    syncs: &mut [TaskSync],
    hb_tbl: &mut Vec<Vec<bool>>,
    hbl_tbl: &mut Vec<Vec<bool>>,
    changed: &mut bool,
) {
    let mut hb_dirty = false;
    let ch = if is_src2 {
        set_src2_wait(&mut syncs[target], eng)
    } else {
        set_src1_wait(&mut syncs[target], eng)
    };
    if ch {
        *changed = true;
        if !is_src2 {
            hb_dirty = true;
        }
    }
    if eng == Engine::Pe {
        // Without `po_pe` in `stepHB`, establishing `HB(k, target)` from an
        // earlier PE task `k < latest_pe[target]` requires chaining `0x4104`
        // bit 22 across every intermediate PE task until `hb_eq(k, cur)` holds.
        let mut cur = latest_pe[target];
        for _ in 0..tasks.len() {
            match cur {
                Some(c) if k < c && !(k == c || hb_tbl[c][k]) => {
                    if set_src1_wait(&mut syncs[c], Engine::Pe) {
                        *changed = true;
                        hb_dirty = true;
                    }
                    cur = latest_pe[c];
                }
                _ => break,
            }
        }
    }
    if hb_dirty {
        let (new_hb, new_hbl) = rebuild_hb_tables_fast(tasks, latest_pe, syncs);
        *hb_tbl = new_hb;
        *hbl_tbl = new_hbl;
    }
}

/// Monotone fixpoint synchronization solver computing exact multi-task wait,
/// L2 handoff, and BAR-3 scratch dependency bits.
///
/// Ported from `aurora-silicon/vane@370e1bea69cdc10672404e9f64a9f49d3629209f`
/// (`Vane/Backend/SyncAndEmit.lean`: `computeSynchronization` / `syncStep`,
/// MIT License, Copyright (c) 2026 Bartosz Nitka — full notice at top of file).
fn compute_synchronization(tasks: &[PreTask]) -> Vec<TaskSync> {
    let n = tasks.len();
    let mut syncs: Vec<TaskSync> = tasks
        .iter()
        .map(|t| TaskSync {
            has_src1_dma: t.has_src1_dma(),
            has_src2_dma: t.has_src2_dma(),
            ..TaskSync::default()
        })
        .collect();

    // Seed L2 handoff bits (PE->PE only) or explicit `src1_wait_ne5` on NE
    // L2 producers (`handoff_ne` / bit 2 does not hold tail-first L2 reads on
    // M4/M5 silicon).
    for i in 1..n {
        if tasks[i].src1_loc.is_l2()
            && let Some(prod) = tasks[i].src1_producer
        {
            let prod_eng = tasks[prod].engine;
            if prod_eng == Engine::Ne {
                syncs[i].src1_wait_ne5 = true;
            } else if prod_eng == Engine::Pe
                && latest_engine_before(tasks, Engine::Pe, i) == Some(prod)
            {
                syncs[i].src1_handoff_pe = true;
            }
        }
    }

    // Seed BAR 3 DRAM-scratch read coherence on PE tasks reading scratch.
    for i in 1..n {
        if tasks[i].engine == Engine::Pe {
            for b in &tasks[i].dram_accesses {
                if b.resource == DramResource::Scratch
                    && !b.is_write
                    && let Some(j) = latest_scratch_writer_before(tasks, i, b.lo, b.hi)
                {
                    let dist = (i - j - 1).min(15) as u32;
                    if b.port == DramPort::Src1Dma {
                        syncs[i].src1_dep_kind = 2;
                        syncs[i].src1_dep_dist = dist;
                    } else if b.port == DramPort::Src2Dma {
                        syncs[i].src2_dep_kind = 2;
                        syncs[i].src2_dep_dist = dist;
                    }
                }
            }
        }
    }

    let (_, latest_pe) = latest_engine_arrays(tasks);
    let (mut hb_tbl, mut hbl_tbl) = rebuild_hb_tables_fast(tasks, &latest_pe, &syncs);

    let max_iters = 8 * n + 2;
    for _ in 0..max_iters {
        let mut changed = false;

        for i in 1..n {
            let ti = &tasks[i];
            let l_pe = latest_pe[i];

            for k in (0..i).rev() {
                let tk = &tasks[k];

                // 1. DRAM conflicts
                for &a in &tk.dram_accesses {
                    for &b in &ti.dram_accesses {
                        if a.resource == b.resource
                            && (a.is_write || b.is_write)
                            && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
                            && !v_dram_pair_ordered(
                                tasks, &syncs, &hb_tbl, l_pe, k, i, a, b,
                            )
                        {
                            if ti.engine == Engine::Ne
                                && (b.port == DramPort::Src1Dma
                                    || (syncs[i].has_src1_dma
                                        && b.port != DramPort::ResDma))
                            {
                                if syncs[i].src1_dep_kind != 1
                                    || syncs[i].src1_dep_dist != 0
                                {
                                    syncs[i].src1_dep_kind = 1;
                                    syncs[i].src1_dep_dist = 0;
                                    changed = true;
                                }
                                if !(k == i - 1 || hb_tbl[i - 1][k]) {
                                    sync_apply_wait(
                                        tasks,
                                        &latest_pe,
                                        false,
                                        k,
                                        i - 1,
                                        tk.engine,
                                        &mut syncs,
                                        &mut hb_tbl,
                                        &mut hbl_tbl,
                                        &mut changed,
                                    );
                                } else {
                                    sync_apply_wait(
                                        tasks,
                                        &latest_pe,
                                        false,
                                        k,
                                        i,
                                        tk.engine,
                                        &mut syncs,
                                        &mut hb_tbl,
                                        &mut hbl_tbl,
                                        &mut changed,
                                    );
                                }
                            } else if ti.engine == Engine::Pe
                                && b.port == DramPort::Src2Dma
                            {
                                sync_apply_wait(
                                    tasks,
                                    &latest_pe,
                                    true,
                                    k,
                                    i,
                                    tk.engine,
                                    &mut syncs,
                                    &mut hb_tbl,
                                    &mut hbl_tbl,
                                    &mut changed,
                                );
                            } else {
                                sync_apply_wait(
                                    tasks,
                                    &latest_pe,
                                    false,
                                    k,
                                    i,
                                    tk.engine,
                                    &mut syncs,
                                    &mut hb_tbl,
                                    &mut hbl_tbl,
                                    &mut changed,
                                );
                            }
                        }
                    }
                }

                // 2. L2 conflicts
                for &a in &tk.l2_accesses {
                    for &b in &ti.l2_accesses {
                        if (a.is_write || b.is_write)
                            && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
                            && !v_l2_pair_ordered(
                                tasks, &syncs, &hb_tbl, &hbl_tbl, l_pe, k, i, a, b,
                            )
                        {
                            if ti.engine == Engine::Pe
                                && (b.role == L2AccessRole::Src2Stage
                                    || b.role == L2AccessRole::Src2L2)
                            {
                                sync_apply_wait(
                                    tasks,
                                    &latest_pe,
                                    true,
                                    k,
                                    i,
                                    tk.engine,
                                    &mut syncs,
                                    &mut hb_tbl,
                                    &mut hbl_tbl,
                                    &mut changed,
                                );
                            } else if ti.engine == Engine::Ne
                                && syncs[i].has_src1_dma
                                && b.role != L2AccessRole::ResStage
                                && b.role != L2AccessRole::ResL2
                            {
                                if syncs[i].src1_dep_kind != 1
                                    || syncs[i].src1_dep_dist != 0
                                {
                                    syncs[i].src1_dep_kind = 1;
                                    syncs[i].src1_dep_dist = 0;
                                    changed = true;
                                }
                                if !(k == i - 1 || hb_tbl[i - 1][k]) {
                                    sync_apply_wait(
                                        tasks,
                                        &latest_pe,
                                        false,
                                        k,
                                        i - 1,
                                        tk.engine,
                                        &mut syncs,
                                        &mut hb_tbl,
                                        &mut hbl_tbl,
                                        &mut changed,
                                    );
                                }
                                let res_needs_r = a.role == L2AccessRole::ResStage;
                                if b.role == L2AccessRole::Src1Stage && res_needs_r {
                                    sync_apply_wait(
                                        tasks,
                                        &latest_pe,
                                        false,
                                        k,
                                        i,
                                        tk.engine,
                                        &mut syncs,
                                        &mut hb_tbl,
                                        &mut hbl_tbl,
                                        &mut changed,
                                    );
                                }
                            } else {
                                sync_apply_wait(
                                    tasks,
                                    &latest_pe,
                                    false,
                                    k,
                                    i,
                                    tk.engine,
                                    &mut syncs,
                                    &mut hb_tbl,
                                    &mut hbl_tbl,
                                    &mut changed,
                                );
                            }
                        }
                    }
                }
            }
        }

        if !changed {
            break;
        }
    }

    // Clear redundant handoff bits when stronger whole-task wait bits are set.
    for s in &mut syncs {
        if s.src1_wait_ne5 {
            s.src1_handoff_ne = false;
        }
        if s.src1_wait_pe22 {
            s.src1_handoff_pe = false;
        }
        if s.src2_wait_ne5 {
            s.src2_handoff_ne = false;
        }
        if s.src2_wait_pe22 {
            s.src2_handoff_pe = false;
        }
    }

    syncs
}

/// Independent whole-program S5 hazard, L2-liveness, and scratch-integrity verifier.
///
/// Ported from `aurora-silicon/vane@370e1bea69cdc10672404e9f64a9f49d3629209f`
/// (`Vane/Verify.lean`: `verifyProgramHazards`, MIT License, Copyright (c) 2026
/// Bartosz Nitka — full notice at top of file).
fn verify_program_hazards(tasks: &[PreTask], syncs: &[TaskSync]) -> Result<()> {
    let n = tasks.len();
    ensure!(
        n >= 1 && n <= MAX_SPLIT_TASKS,
        "task count {n} outside 1..={MAX_SPLIT_TASKS}"
    );

    // Phase 0: intra-task L2 & scratch bounds + disjointness.
    for t in tasks {
        for a in &t.l2_accesses {
            ensure!(a.lo < a.hi, "task {}: empty L2 access", t.task_id);
            ensure!(
                a.lo.is_multiple_of(DMA_LINE_BYTES),
                "task {}: unaligned L2 base {:#x}",
                t.task_id,
                a.lo
            );
            ensure!(
                a.hi <= L2_CAPACITY_BYTES,
                "task {}: L2 access [{:#x}, {:#x}) exceeds 2 MiB",
                t.task_id,
                a.lo,
                a.hi
            );
        }
        for i in 0..t.l2_accesses.len() {
            for j in (i + 1)..t.l2_accesses.len() {
                let a = t.l2_accesses[i];
                let b = t.l2_accesses[j];
                if (a.is_write || b.is_write)
                    && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
                {
                    bail!(
                        "task {}: overlapping intra-task L2 ranges [{:#x},{:#x}) and [{:#x},{:#x})",
                        t.task_id,
                        a.lo,
                        a.hi,
                        b.lo,
                        b.hi
                    );
                }
            }
        }
        for a in &t.dram_accesses {
            ensure!(a.lo < a.hi, "task {}: empty DRAM access", t.task_id);
        }
        for i in 0..t.dram_accesses.len() {
            for j in (i + 1)..t.dram_accesses.len() {
                let a = t.dram_accesses[i];
                let b = t.dram_accesses[j];
                if a.resource == DramResource::Scratch
                    && b.resource == DramResource::Scratch
                    && (a.is_write || b.is_write)
                    && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
                {
                    bail!(
                        "task {}: overlapping intra-task scratch ranges [{:#x},{:#x}) and [{:#x},{:#x})",
                        t.task_id,
                        a.lo,
                        a.hi,
                        b.lo,
                        b.hi
                    );
                }
            }
        }
    }

    // Phase 1: live L2-resident integrity & header[7] liveL2Mask verification.
    let mut res_l2_spans: Vec<(usize, usize, usize, Option<usize>)> = Vec::new();
    for (i, t) in tasks.iter().enumerate() {
        for a in &t.l2_accesses {
            if a.role == L2AccessRole::ResL2 {
                res_l2_spans.push((i, a.lo, a.hi, None));
            }
        }
    }
    for (i, ti) in tasks.iter().enumerate() {
        for b in &ti.l2_accesses {
            if b.role == L2AccessRole::Src1L2 || b.role == L2AccessRole::Src2L2 {
                let mut latest: Option<(usize, L2Access)> = None;
                for (k, tk) in tasks[..i].iter().enumerate() {
                    for &a in &tk.l2_accesses {
                        if a.is_write && intervals_overlap(a.lo, a.hi, b.lo, b.hi) {
                            latest = Some((k, a));
                        }
                    }
                }
                let Some((p, a)) = latest else {
                    bail!("S5 L2 integrity: task {i} L2 read has no prior L2 producer");
                };
                ensure!(
                    a.role == L2AccessRole::ResL2 && a.lo == b.lo && a.hi == b.hi,
                    "S5 L2 integrity: task {i} L2 read [{:#x},{:#x}) overwritten by task {p}",
                    b.lo,
                    b.hi
                );
                for span in &mut res_l2_spans {
                    if span.0 == p && span.1 == a.lo && span.2 == a.hi {
                        span.3 = Some(span.3.map_or(i, |prev| prev.max(i)));
                    }
                }
            }
        }
    }
    let mut live_intervals = Vec::with_capacity(res_l2_spans.len());
    for (rp, rlo, rhi, last_c) in res_l2_spans {
        let last_c = last_c.ok_or_else(|| {
            anyhow!("S5 L2 dead write: task {rp} ResL2 has no consumer")
        })?;
        live_intervals.push((rp, rlo, rhi, last_c));
    }
    if n > 1 {
        for i in 0..(n - 1) {
            let mut exp_mask = 0u32;
            for &(rp, rlo, rhi, last_c) in &live_intervals {
                if rp <= i && i <= last_c {
                    exp_mask |= l2_block_mask(rlo, rhi);
                }
            }
            ensure!(
                tasks[i].live_l2_mask == exp_mask,
                "S5 liveL2Mask mismatch on task {i}: got {:#x}, expected {:#x}",
                tasks[i].live_l2_mask,
                exp_mask
            );
        }
    }
    ensure!(tasks[n - 1].live_l2_mask == 0, "S5 liveL2Mask must be 0 on final task");

    // Phase 2: pairwise inter-task L2 & DRAM hazard verification.
    let (hb_tbl, hbl_tbl, _latest_ne, latest_pe) = build_hb_tables(tasks, syncs);
    for i in 1..n {
        let ti = &tasks[i];
        let si = &syncs[i];
        let l_pe = latest_pe[i];

        for k in 0..i {
            let tk = &tasks[k];

            for &a in &tk.l2_accesses {
                for &b in &ti.l2_accesses {
                    if (a.is_write || b.is_write)
                        && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
                    {
                        let ordered = v_l2_pair_ordered(
                            tasks, syncs, &hb_tbl, &hbl_tbl, l_pe, k, i, a, b,
                        );
                        ensure!(
                            ordered,
                            "S5 L2 hazard between task {k} [{:#x},{:#x}) and task {i} [{:#x},{:#x})",
                            a.lo,
                            a.hi,
                            b.lo,
                            b.hi
                        );
                    }
                }
            }

            for &a in &tk.dram_accesses {
                for &b in &ti.dram_accesses {
                    if a.resource == b.resource
                        && (a.is_write || b.is_write)
                        && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
                    {
                        let ordered = v_dram_pair_ordered(
                            tasks, syncs, &hb_tbl, l_pe, k, i, a, b,
                        );
                        ensure!(
                            ordered,
                            "S5 DRAM hazard between task {k} [{:#x},{:#x}) and task {i} [{:#x},{:#x})",
                            a.lo,
                            a.hi,
                            b.lo,
                            b.hi
                        );
                        if a.resource == DramResource::Scratch
                            && a.is_write
                            && !b.is_write
                        {
                            if b.port == DramPort::Src1Dma {
                                ensure!(
                                    si.src1_dep_kind == 1 || si.src1_dep_kind == 2,
                                    "S5 scratch coherence: task {i} src1 depKind={} invalid",
                                    si.src1_dep_kind
                                );
                            }
                            if b.port == DramPort::Src2Dma {
                                ensure!(
                                    si.src2_dep_kind == 1 || si.src2_dep_kind == 2,
                                    "S5 scratch coherence: task {i} src2 depKind={} invalid",
                                    si.src2_dep_kind
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // Phase 3: BAR 3 scratch read full-coverage integrity and depDist freshness.
    for (i, ti) in tasks.iter().enumerate() {
        let si = &syncs[i];
        for b in &ti.dram_accesses {
            if b.resource == DramResource::Scratch && !b.is_write {
                if b.port == DramPort::Src1Dma {
                    ensure!(
                        si.src1_dep_kind == 1 || si.src1_dep_kind == 2,
                        "S5 scratch read task {i} missing src1 depKind"
                    );
                }
                if b.port == DramPort::Src2Dma {
                    ensure!(
                        si.src2_dep_kind == 1 || si.src2_dep_kind == 2,
                        "S5 scratch read task {i} missing src2 depKind"
                    );
                }
                let mut prior_writers: Vec<(usize, usize, usize)> = Vec::new();
                for (p, tk) in tasks[..i].iter().enumerate() {
                    for a in &tk.dram_accesses {
                        if a.resource == DramResource::Scratch
                            && a.port == DramPort::ResDma
                            && a.is_write
                            && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
                        {
                            prior_writers.push((p, a.lo, a.hi));
                        }
                    }
                }
                ensure!(
                    !prior_writers.is_empty(),
                    "S5 scratch integrity: task {i} read [{:#x},{:#x}) has no prior overlapping ResDma writer",
                    b.lo,
                    b.hi
                );
                let mut ivs: Vec<(usize, usize)> =
                    prior_writers.iter().map(|&(_, lo, hi)| (lo, hi)).collect();
                ivs.sort_by_key(|&(lo, _)| lo);
                let mut cur = b.lo;
                for (lo, hi) in ivs {
                    if lo <= cur {
                        cur = cur.max(hi);
                    }
                }
                ensure!(
                    cur >= b.hi,
                    "S5 scratch integrity: task {i} read [{:#x},{:#x}) uncovered past {cur:#x}",
                    b.lo,
                    b.hi
                );
                for &(p, _, _) in &prior_writers {
                    if b.port == DramPort::Src1Dma {
                        let d = si.src1_dep_dist as usize;
                        ensure!(
                            d < i && p <= i - 1 - d,
                            "S5 scratch coherence: task {i} src1Dma has stale src1_dep_dist={d} vs overlapping writer task {p}"
                        );
                    }
                    if b.port == DramPort::Src2Dma {
                        let d = si.src2_dep_dist as usize;
                        ensure!(
                            d < i && p <= i - 1 - d,
                            "S5 scratch coherence: task {i} src2Dma has stale src2_dep_dist={d} vs overlapping writer task {p}"
                        );
                    }
                }
            }
        }
    }

    Ok(())
}

fn encode_src_port_cfg_multi(
    is_first: bool,
    is_l2: bool,
    wait_ne5: bool,
    wait_pe22: bool,
    handoff_ne: bool,
    handoff_pe: bool,
) -> u32 {
    (if is_l2 { PORT_MODE_L2 } else { PORT_MODE_DMA })
        | (if !is_first && is_l2 && handoff_ne { CFG_HANDOFF_NE } else { 0 })
        | (if !is_first && is_l2 && handoff_pe { CFG_HANDOFF_PE } else { 0 })
        | (if is_first { CFG_FIRST_TASK_MASK } else { 0 })
        | (if wait_ne5 { CFG_WAIT_NE5 } else { 0 })
        | (if wait_pe22 { CFG_WAIT_PE22 } else { 0 })
        | (if is_l2 { 0 } else { CFG_DMA_FLAG })
        | (1 << 8)
}

fn encode_res_port_cfg_multi(is_first: bool, is_l2: bool, direct: bool) -> u32 {
    (if is_l2 { PORT_MODE_L2 } else { PORT_MODE_DMA })
        | (if !is_l2 && direct { 1 << 3 } else { 0 })
        | (if is_first { CFG_FIRST_TASK_MASK } else { 0 })
        | CFG_DMA_FLAG
        | (1 << 8)
}

fn encode_src_dep_multi(task_id: u32, dep_kind: u32, dep_dist: u32) -> u32 {
    SRC_DEP_CODE_DMA
        | ((task_id & 0xff) << 16)
        | ((dep_dist & 0xf) << 24)
        | ((dep_kind & 0x3) << 28)
}

fn push_output_stage_writes(plain: &mut Vec<RegWrite>, tid: u32) {
    plain.push(RegWrite { byte_addr: REG_OUT0, value: OUT0_VALUE });
    plain.push(RegWrite { byte_addr: REG_OUT1, value: OUT1_VALUE });
    plain.push(RegWrite { byte_addr: REG_OUT2, value: OUT2_FORM_VALUE | (tid << 16) });
    plain.push(RegWrite { byte_addr: REG_OUT3, value: OUT3_VALUE });
    plain.push(RegWrite { byte_addr: REG_OUT4, value: OUT4_VALUE });
    plain.push(RegWrite { byte_addr: REG_OUT5, value: OUT5_VALUE });
}

fn lower_pre_task(
    target: AneTarget,
    total_tasks: usize,
    pt: &PreTask,
    sync: &TaskSync,
) -> Result<TaskDesc> {
    let task_id = pt.task_id;
    let is_first = task_id == 0;
    let is_last = task_id + 1 == total_tasks;
    let tid = u32_checked(task_id, "taskId")?;
    let prof = target.profile();

    let w_src1_cfg = encode_src_port_cfg_multi(
        is_first,
        pt.src1_loc.is_l2(),
        sync.src1_wait_ne5,
        sync.src1_wait_pe22,
        sync.src1_handoff_ne,
        sync.src1_handoff_pe,
    );

    match &pt.op {
        PreTaskOp::ConvFp16 { sh, plan, packed, kern_base_off } => {
            let t = plan.tiling;
            let direct = plan.direct;
            let chs = chs_bytes_1x1(*sh, t);
            let dchs = dchs_bytes_1x1(*sh, t);
            let src_row = src_row_stride_1x1(*sh, t);
            let res_row = res_row_stride_1x1(*sh, t);
            let dma_row = align_up(2 * sh.w, DMA_LINE_BYTES);
            let dma_plane = sh.h * dma_row;

            let w_ne_op = 0x0010_3c00
                | (u32::from(packed.bias_in_kernel) << 4)
                | (u32::from(packed.has_lut) << 17);
            let mut plain = vec![
                RegWrite { byte_addr: REG_WIN, value: u32_checked(sh.w, "Win")? },
                RegWrite { byte_addr: REG_HIN, value: u32_checked(sh.h, "Hin")? },
                RegWrite { byte_addr: REG_CIN, value: u32_checked(sh.cin, "Cin")? },
                RegWrite { byte_addr: REG_WOUT, value: u32_checked(sh.w, "Wout")? },
                RegWrite { byte_addr: REG_HOUT, value: u32_checked(sh.h, "Hout")? },
                RegWrite { byte_addr: REG_COUT, value: u32_checked(sh.cout, "Cout")? },
                RegWrite { byte_addr: REG_CONV_CFG, value: encode_conv_cfg_1x1() },
                RegWrite {
                    byte_addr: REG_TH,
                    value: u32_checked(t.tile_height, "TH")?,
                },
                RegWrite { byte_addr: REG_NE_COMMON, value: encode_ne_common(t) },
                RegWrite { byte_addr: REG_NE_TILE, value: encode_ne_tile(t) },
                RegWrite { byte_addr: REG_TARGET_CFG, value: prof.target_cfg },
                RegWrite { byte_addr: REG_SRC1_CFG, value: w_src1_cfg },
                RegWrite {
                    byte_addr: REG_RES_CFG,
                    value: encode_res_port_cfg_multi(
                        is_first,
                        pt.res_loc.is_l2(),
                        direct,
                    ),
                },
                RegWrite { byte_addr: REG_NE_CFG, value: prof.ne_cfg },
                RegWrite { byte_addr: REG_NE_OP, value: w_ne_op },
                RegWrite { byte_addr: REG_NE_SCALE, value: FP16_ONE_BITS },
                RegWrite {
                    byte_addr: REG_KERNEL_STAGE,
                    value: encode_kernel_stage(
                        is_last,
                        u32_checked(task_id + 1, "stage")?,
                    ),
                },
            ];
            if is_first {
                plain.push(RegWrite { byte_addr: REG_SRC2_CFG, value: SRC2_CFG_VALUE });
            }
            if sh.cout == 1 {
                plain.push(RegWrite {
                    byte_addr: REG_SCALAR_BIAS,
                    value: u32::from(packed.scalar_bias_bits),
                });
            }

            let mut bar_writes = vec![BarRegWrite {
                base_byte_addr: REG_KERNEL_BASE_LO,
                bar_slot: BAR_SLOT_KERNEL,
                values: vec![u32_checked(*kern_base_off, "kernelBaseLo")?, 0],
            }];

            // Src1
            match pt.src1_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(sh.w, 8);
                    let l2_row = sh.cin * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_BASE,
                        value: u32_checked(base, "src1Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "src1ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_STRIDE,
                        value: u32_checked(l2_row, "src1RowStride")?,
                    });
                }
                PortLoc::SurfaceIn | PortLoc::Scratch { .. } => {
                    let (slot, off) = match pt.src1_loc {
                        PortLoc::SurfaceIn => (BAR_SLOT_INPUT, 0usize),
                        PortLoc::Scratch { byte_off } => (BAR_SLOT_SCRATCH, byte_off),
                        _ => unreachable!(),
                    };
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_BASE,
                        value: u32_checked(plan.src_stage_base, "src1Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_CHAN_STRIDE,
                        value: u32_checked(chs, "src1ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_STRIDE,
                        value: u32_checked(src_row, "src1RowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_BYTES_A,
                        value: u32_checked(sh.cin * chs, "src1RowBytesA")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_BYTES_B,
                        value: u32_checked(sh.cin * chs, "src1RowBytesB")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_CFG,
                        value: SRC1_DMA_CFG_VALUE,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "src1DmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "src1DmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_FMT,
                        value: SRC_FMT_WORD_P1,
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC1_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(off, "src1BaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC1_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![encode_src_dep_multi(
                            tid,
                            sync.src1_dep_kind,
                            sync.src1_dep_dist,
                        )],
                    });
                }
                PortLoc::SurfaceOut { .. } => {
                    bail!("conv src1 cannot read output surface")
                }
            }

            // Res
            match pt.res_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(sh.w, 8);
                    let l2_row = sh.cout * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_RES_BASE,
                        value: u32_checked(base, "resBase")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "resChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_ROW_STRIDE,
                        value: u32_checked(l2_row, "resRowStride")?,
                    });
                }
                PortLoc::SurfaceOut { byte_off } | PortLoc::Scratch { byte_off } => {
                    let (slot, dep_code) = match pt.res_loc {
                        PortLoc::SurfaceOut { .. } => {
                            (BAR_SLOT_OUTPUT, prof.res_dep_code)
                        }
                        PortLoc::Scratch { .. } => (
                            BAR_SLOT_SCRATCH,
                            prof.res_dep_code | RES_DEP_SCRATCH_FLAGS,
                        ),
                        _ => unreachable!(),
                    };
                    plain.push(RegWrite {
                        byte_addr: REG_RES_BASE,
                        value: u32_checked(plan.res_stage_base, "resBase")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "resDmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "resDmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_FMT,
                        value: RES_FMT_WORD_P1,
                    });
                    if !direct {
                        let res_row_bytes = u32_checked(sh.cout * dchs, "resRowBytes")?;
                        plain.push(RegWrite {
                            byte_addr: REG_RES_CHAN_STRIDE,
                            value: u32_checked(dchs, "resChanStride")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_STRIDE,
                            value: u32_checked(res_row, "resRowStride")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_BYTES_A,
                            value: res_row_bytes,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_BYTES_B,
                            value: res_row_bytes,
                        });
                    }
                    let w_res_dep = dep_code | (tid << 16) | (u32::from(direct) << 24);
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_RES_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(byte_off, "resBaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_RES_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![w_res_dep],
                    });
                }
                PortLoc::SurfaceIn => bail!("conv res cannot write input surface"),
            }

            let slot_on = encode_chunk_slot(true, tid);
            let slot_off = encode_chunk_slot(false, tid);
            for s in 0..16 {
                if let Some(cs) = packed.slots.iter().find(|cs| cs.slot == s) {
                    plain.push(RegWrite {
                        byte_addr: reg_chunk_slot(s),
                        value: slot_on,
                    });
                    plain.push(RegWrite {
                        byte_addr: reg_chunk_offset(s),
                        value: u32_checked(cs.offset, "chunkOffset")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: reg_chunk_size(s),
                        value: u32_checked(cs.size, "chunkSize")?,
                    });
                } else if !is_first {
                    plain.push(RegWrite {
                        byte_addr: reg_chunk_slot(s),
                        value: slot_off,
                    });
                }
            }
            if is_last {
                push_output_stage_writes(&mut plain, tid);
            }
            Ok(TaskDesc {
                task_id,
                log_ne: t.log_ne,
                ene_override: Some(t.log_ne + 1),
                live_l2_mask: pt.live_l2_mask,
                is_first,
                is_last,
                plain_writes: plain,
                bar_writes,
                kernel_relocs: vec![(0, 0)],
            })
        }

        PreTaskOp::ConvQuant { sh, plan, packed, kern_base_off } => {
            let t = plan.tiling;
            let direct = plan.direct;
            let chs = chs_bytes_1x1(*sh, t);
            let dchs = dchs_bytes_1x1(*sh, t);
            let src_row = src_row_stride_1x1(*sh, t);
            let res_row = res_row_stride_1x1(*sh, t);
            let dma_row = align_up(2 * sh.w, DMA_LINE_BYTES);
            let dma_plane = sh.h * dma_row;

            let h17_flag = u32::from(target == AneTarget::H17);
            let w_ne_cfg = (packed.fmt.w_kind & 0xf)
                | (((packed.fmt.w_width as u32) & 0xf) << 4)
                | (h17_flag << 28);
            let w_ne_op = (u32::from(packed.bias_in_kernel) << 4)
                | (u32::from(packed.per_lane_scale) << 14)
                | (1 << 20);
            let w_ne_scale = u32::from(packed.tensor_scale_fp16)
                | (u32_checked(packed.scale_pexp, "scalePexp")? << 16);
            let w_scalar_bias = u32_checked(packed.bias_shift, "biasShift")? << 16;

            let mut plain = vec![
                RegWrite { byte_addr: REG_WIN, value: u32_checked(sh.w, "Win")? },
                RegWrite { byte_addr: REG_HIN, value: u32_checked(sh.h, "Hin")? },
                RegWrite { byte_addr: REG_CIN, value: u32_checked(sh.cin, "Cin")? },
                RegWrite { byte_addr: REG_WOUT, value: u32_checked(sh.w, "Wout")? },
                RegWrite { byte_addr: REG_HOUT, value: u32_checked(sh.h, "Hout")? },
                RegWrite { byte_addr: REG_COUT, value: u32_checked(sh.cout, "Cout")? },
                RegWrite { byte_addr: REG_CONV_CFG, value: encode_conv_cfg_1x1() },
                RegWrite {
                    byte_addr: REG_TH,
                    value: u32_checked(t.tile_height, "TH")?,
                },
                RegWrite { byte_addr: REG_NE_COMMON, value: encode_ne_common(t) },
                RegWrite { byte_addr: REG_NE_TILE, value: encode_ne_tile(t) },
                RegWrite { byte_addr: REG_TARGET_CFG, value: prof.target_cfg },
                RegWrite { byte_addr: REG_SRC1_CFG, value: w_src1_cfg },
                RegWrite {
                    byte_addr: REG_RES_CFG,
                    value: encode_res_port_cfg_multi(
                        is_first,
                        pt.res_loc.is_l2(),
                        direct,
                    ),
                },
                RegWrite { byte_addr: REG_NE_CFG, value: w_ne_cfg },
                RegWrite { byte_addr: REG_NE_OP, value: w_ne_op },
                RegWrite { byte_addr: REG_SCALAR_BIAS, value: w_scalar_bias },
                RegWrite { byte_addr: REG_NE_SCALE, value: w_ne_scale },
                RegWrite {
                    byte_addr: REG_KERNEL_STAGE,
                    value: encode_kernel_stage(
                        is_last,
                        u32_checked(task_id + 1, "stage")?,
                    ),
                },
            ];
            if is_first {
                plain.push(RegWrite { byte_addr: REG_SRC2_CFG, value: SRC2_CFG_VALUE });
            }

            let mut bar_writes = vec![BarRegWrite {
                base_byte_addr: REG_KERNEL_BASE_LO,
                bar_slot: BAR_SLOT_KERNEL,
                values: vec![u32_checked(*kern_base_off, "kernelBaseLo")?, 0],
            }];

            // Src1
            match pt.src1_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(sh.w, 8);
                    let l2_row = sh.cin * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_BASE,
                        value: u32_checked(base, "src1Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "src1ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_STRIDE,
                        value: u32_checked(l2_row, "src1RowStride")?,
                    });
                }
                PortLoc::SurfaceIn | PortLoc::Scratch { .. } => {
                    let (slot, off) = match pt.src1_loc {
                        PortLoc::SurfaceIn => (BAR_SLOT_INPUT, 0usize),
                        PortLoc::Scratch { byte_off } => (BAR_SLOT_SCRATCH, byte_off),
                        _ => unreachable!(),
                    };
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_BASE,
                        value: u32_checked(plan.src_stage_base, "src1Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_CHAN_STRIDE,
                        value: u32_checked(chs, "src1ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_STRIDE,
                        value: u32_checked(src_row, "src1RowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_BYTES_A,
                        value: u32_checked(sh.cin * chs, "src1RowBytesA")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_BYTES_B,
                        value: u32_checked(sh.cin * chs, "src1RowBytesB")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_CFG,
                        value: SRC1_DMA_CFG_VALUE,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "src1DmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "src1DmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_FMT,
                        value: SRC_FMT_WORD_P1,
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC1_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(off, "src1BaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC1_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![encode_src_dep_multi(
                            tid,
                            sync.src1_dep_kind,
                            sync.src1_dep_dist,
                        )],
                    });
                }
                PortLoc::SurfaceOut { .. } => {
                    bail!("conv src1 cannot read output surface")
                }
            }

            // Res
            match pt.res_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(sh.w, 8);
                    let l2_row = sh.cout * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_RES_BASE,
                        value: u32_checked(base, "resBase")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "resChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_ROW_STRIDE,
                        value: u32_checked(l2_row, "resRowStride")?,
                    });
                }
                PortLoc::SurfaceOut { byte_off } | PortLoc::Scratch { byte_off } => {
                    let (slot, dep_code) = match pt.res_loc {
                        PortLoc::SurfaceOut { .. } => {
                            (BAR_SLOT_OUTPUT, prof.res_dep_code)
                        }
                        PortLoc::Scratch { .. } => (
                            BAR_SLOT_SCRATCH,
                            prof.res_dep_code | RES_DEP_SCRATCH_FLAGS,
                        ),
                        _ => unreachable!(),
                    };
                    plain.push(RegWrite {
                        byte_addr: REG_RES_BASE,
                        value: u32_checked(plan.res_stage_base, "resBase")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "resDmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "resDmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_FMT,
                        value: RES_FMT_WORD_P1,
                    });
                    if !direct {
                        let res_row_bytes = u32_checked(sh.cout * dchs, "resRowBytes")?;
                        plain.push(RegWrite {
                            byte_addr: REG_RES_CHAN_STRIDE,
                            value: u32_checked(dchs, "resChanStride")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_STRIDE,
                            value: u32_checked(res_row, "resRowStride")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_BYTES_A,
                            value: res_row_bytes,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_BYTES_B,
                            value: res_row_bytes,
                        });
                    }
                    let w_res_dep = dep_code | (tid << 16) | (u32::from(direct) << 24);
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_RES_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(byte_off, "resBaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_RES_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![w_res_dep],
                    });
                }
                PortLoc::SurfaceIn => bail!("conv res cannot write input surface"),
            }

            let slot_on = encode_chunk_slot(true, tid);
            let slot_off = encode_chunk_slot(false, tid);
            for s in 0..16 {
                if let Some(cs) = packed.slots.iter().find(|cs| cs.slot == s) {
                    plain.push(RegWrite {
                        byte_addr: reg_chunk_slot(s),
                        value: slot_on,
                    });
                    plain.push(RegWrite {
                        byte_addr: reg_chunk_offset(s),
                        value: u32_checked(cs.offset, "chunkOffset")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: reg_chunk_size(s),
                        value: u32_checked(cs.size, "chunkSize")?,
                    });
                } else if !is_first {
                    plain.push(RegWrite {
                        byte_addr: reg_chunk_slot(s),
                        value: slot_off,
                    });
                }
            }
            if is_last {
                push_output_stage_writes(&mut plain, tid);
            }
            Ok(TaskDesc {
                task_id,
                log_ne: t.log_ne,
                ene_override: Some(t.log_ne + 1),
                live_l2_mask: pt.live_l2_mask,
                is_first,
                is_last,
                plain_writes: plain,
                bar_writes,
                kernel_relocs: vec![(0, 0)],
            })
        }

        PreTaskOp::NeLut { c, h, w, plan, lut_kern_off } => {
            let strip_w = plan.strip_width();
            let direct = plan.direct;
            let dma_row = align_up(2 * *w, DMA_LINE_BYTES);
            let dma_plane = *h * dma_row;

            let w_ne_common = ((plan.sh_pref as u32) << 8)
                | ((plan.sh_pref as u32) << 12)
                | ((plan.sh_max as u32) << 16);
            // noShift = 1 (bit 2), relu = 0, lut = 1 (bit 17), base = 0x0010_3c08
            let w_ne_act_op = 0x0010_3c08 | (1 << 2) | (1 << 17);
            let w_lut_cfg = encode_chunk_slot(true, tid);
            let mut plain = vec![
                RegWrite { byte_addr: REG_WIN, value: u32_checked(*w, "W")? },
                RegWrite { byte_addr: REG_HIN, value: u32_checked(*h, "H")? },
                RegWrite { byte_addr: REG_CIN, value: u32_checked(*c, "C")? },
                RegWrite { byte_addr: REG_WOUT, value: u32_checked(*w, "W")? },
                RegWrite { byte_addr: REG_HOUT, value: u32_checked(*h, "H")? },
                RegWrite { byte_addr: REG_COUT, value: u32_checked(*c, "C")? },
                RegWrite { byte_addr: REG_BATCH_N, value: 1 },
                RegWrite { byte_addr: REG_DW_GROUPS, value: 0x0001_4000 },
                RegWrite {
                    byte_addr: REG_TH,
                    value: u32_checked(plan.tile_height, "TH")?,
                },
                RegWrite { byte_addr: REG_NE_COMMON, value: w_ne_common },
                RegWrite { byte_addr: REG_NE_TILE, value: 0 }, // ocg=0, fat=0, wu=0
                RegWrite { byte_addr: REG_TARGET_CFG, value: prof.target_cfg },
                RegWrite { byte_addr: REG_SRC1_CFG, value: w_src1_cfg },
                RegWrite {
                    byte_addr: REG_RES_CFG,
                    value: encode_res_port_cfg_multi(
                        is_first,
                        pt.res_loc.is_l2(),
                        direct,
                    ),
                },
                RegWrite { byte_addr: REG_NE_CFG, value: NE_ACT_CFG_VALUE },
                RegWrite { byte_addr: REG_NE_OP, value: w_ne_act_op },
                RegWrite { byte_addr: REG_NE_SCALE, value: FP16_ONE_BITS },
                RegWrite {
                    byte_addr: REG_KERNEL_STAGE,
                    value: encode_kernel_stage(
                        is_last,
                        u32_checked(task_id + 1, "stage")?,
                    ),
                },
                RegWrite { byte_addr: REG_LUT_CFG, value: w_lut_cfg },
                RegWrite { byte_addr: REG_LUT_SIZE, value: LUT_TABLE_BYTES as u32 },
            ];
            if is_first {
                plain.push(RegWrite { byte_addr: REG_SRC2_CFG, value: SRC2_CFG_VALUE });
            }

            let mut bar_writes = vec![BarRegWrite {
                base_byte_addr: REG_LUT_BASE_LO,
                bar_slot: BAR_SLOT_KERNEL,
                values: vec![u32_checked(*lut_kern_off, "lutBaseLo")?, 0],
            }];

            // Src1
            match pt.src1_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(*w, 8);
                    let l2_row = *c * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_BASE,
                        value: u32_checked(base, "src1Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "src1ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_STRIDE,
                        value: u32_checked(l2_row, "src1RowStride")?,
                    });
                }
                PortLoc::SurfaceIn | PortLoc::Scratch { .. } => {
                    let (slot, off) = match pt.src1_loc {
                        PortLoc::SurfaceIn => (BAR_SLOT_INPUT, 0usize),
                        PortLoc::Scratch { byte_off } => (BAR_SLOT_SCRATCH, byte_off),
                        _ => unreachable!(),
                    };
                    let row = 2 * align_up(*w, 8).min(strip_w);
                    let u = *c * row;
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_BASE,
                        value: u32_checked(plan.src_stage_base, "src1Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_CHAN_STRIDE,
                        value: u32_checked(row, "src1ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_STRIDE,
                        value: u32_checked(u, "src1RowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_BYTES_A,
                        value: u32_checked(u, "src1RowBytesA")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_BYTES_B,
                        value: u32_checked(u, "src1RowBytesB")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_CFG,
                        value: SRC1_DMA_CFG_VALUE,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "src1DmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "src1DmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_FMT,
                        value: SRC_FMT_WORD_P1,
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC1_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(off, "src1BaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC1_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![encode_src_dep_multi(
                            tid,
                            sync.src1_dep_kind,
                            sync.src1_dep_dist,
                        )],
                    });
                }
                PortLoc::SurfaceOut { .. } => {
                    bail!("NE LUT src1 cannot read output surface")
                }
            }

            // Res
            match pt.res_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(*w, 8);
                    let l2_row = *c * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_RES_BASE,
                        value: u32_checked(base, "resBase")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "resChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_ROW_STRIDE,
                        value: u32_checked(l2_row, "resRowStride")?,
                    });
                }
                PortLoc::SurfaceOut { byte_off } | PortLoc::Scratch { byte_off } => {
                    let (slot, dep_code) = match pt.res_loc {
                        PortLoc::SurfaceOut { .. } => {
                            (BAR_SLOT_OUTPUT, prof.res_dep_code)
                        }
                        PortLoc::Scratch { .. } => (
                            BAR_SLOT_SCRATCH,
                            prof.res_dep_code | RES_DEP_SCRATCH_FLAGS,
                        ),
                        _ => unreachable!(),
                    };
                    plain.push(RegWrite {
                        byte_addr: REG_RES_BASE,
                        value: u32_checked(plan.res_stage_base, "resBase")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "resDmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "resDmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_FMT,
                        value: RES_FMT_WORD_P1,
                    });
                    if !direct {
                        let drow = 2 * align_up(*w, 8).min(strip_w.max(32));
                        let du = *c * drow;
                        plain.push(RegWrite {
                            byte_addr: REG_RES_CHAN_STRIDE,
                            value: u32_checked(drow, "resChanStride")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_STRIDE,
                            value: u32_checked(du, "resRowStride")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_BYTES_A,
                            value: u32_checked(du, "resRowBytesA")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_BYTES_B,
                            value: u32_checked(du, "resRowBytesB")?,
                        });
                    }
                    let w_res_dep = dep_code | (tid << 16) | (u32::from(direct) << 24);
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_RES_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(byte_off, "resBaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_RES_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![w_res_dep],
                    });
                }
                PortLoc::SurfaceIn => bail!("NE LUT res cannot write input surface"),
            }

            if is_last {
                push_output_stage_writes(&mut plain, tid);
            }
            Ok(TaskDesc {
                task_id,
                log_ne: 0,
                ene_override: Some(1),
                live_l2_mask: pt.live_l2_mask,
                is_first,
                is_last,
                plain_writes: plain,
                bar_writes,
                kernel_relocs: vec![(0, 0)],
            })
        }

        PreTaskOp::PeMul { c, h, w, plan } => {
            let strip_w = 1usize << plan.k;
            let th = plan.tile_height;
            let m_tile = (8 - plan.k).min(ceil_log2(th));
            let s2_loc = pt
                .src2_loc
                .ok_or_else(|| anyhow!("PE2 mul task {task_id} missing src2"))?;
            let w_src2_cfg = encode_src_port_cfg_multi(
                is_first,
                s2_loc.is_l2(),
                sync.src2_wait_ne5,
                sync.src2_wait_pe22,
                sync.src2_handoff_ne,
                sync.src2_handoff_pe,
            );
            let direct = plan.direct;
            let dma_row = align_up(2 * *w, DMA_LINE_BYTES);
            let dma_plane = *h * dma_row;

            let mut plain = vec![
                RegWrite { byte_addr: REG_WIN, value: u32_checked(*w, "W")? },
                RegWrite { byte_addr: REG_HIN, value: u32_checked(*h, "H")? },
                RegWrite { byte_addr: REG_CIN, value: u32_checked(*c, "C")? },
                RegWrite { byte_addr: REG_WOUT, value: u32_checked(*w, "W")? },
                RegWrite { byte_addr: REG_HOUT, value: u32_checked(*h, "H")? },
                RegWrite { byte_addr: REG_COUT, value: u32_checked(*c, "C")? },
                RegWrite { byte_addr: REG_BATCH_N, value: 1 },
                RegWrite { byte_addr: REG_TH, value: u32_checked(th, "TH")? },
                RegWrite { byte_addr: REG_PE_COMMON, value: PE_COMMON_TWO_SRC_VALUE },
                RegWrite {
                    byte_addr: REG_PE_TILE,
                    value: (plan.k as u32) | ((m_tile as u32) << 4),
                },
                RegWrite { byte_addr: REG_PE_BCAST, value: 0 },
                RegWrite { byte_addr: REG_TARGET_CFG, value: 0 },
                RegWrite { byte_addr: REG_SRC1_CFG, value: w_src1_cfg },
                RegWrite { byte_addr: REG_SRC2_CFG, value: w_src2_cfg },
                RegWrite {
                    byte_addr: REG_RES_CFG,
                    value: encode_res_port_cfg_multi(
                        is_first,
                        pt.res_loc.is_l2(),
                        direct,
                    ),
                },
                RegWrite { byte_addr: REG_PE_OP, value: PE_OP_MUL_VALUE },
            ];
            let mut bar_writes = Vec::new();

            // Src1
            match pt.src1_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(*w, 8);
                    let l2_row = *c * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_BASE,
                        value: u32_checked(base, "src1Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "src1ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_STRIDE,
                        value: u32_checked(l2_row, "src1RowStride")?,
                    });
                }
                PortLoc::SurfaceIn | PortLoc::Scratch { .. } => {
                    let (slot, off) = match pt.src1_loc {
                        PortLoc::SurfaceIn => (BAR_SLOT_INPUT, 0usize),
                        PortLoc::Scratch { byte_off } => (BAR_SLOT_SCRATCH, byte_off),
                        _ => unreachable!(),
                    };
                    let row1 = 2 * align_up(*w, 8).min(strip_w.max(32));
                    let u1 = *c * row1;
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_BASE,
                        value: u32_checked(plan.src1_stage_base, "src1Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_CHAN_STRIDE,
                        value: u32_checked(row1, "src1ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_STRIDE,
                        value: u32_checked(u1, "src1RowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_BYTES_A,
                        value: u32_checked(u1, "src1RowBytesA")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_ROW_BYTES_B,
                        value: u32_checked(u1, "src1RowBytesB")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_CFG,
                        value: SRC1_DMA_CFG_VALUE,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "src1DmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "src1DmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC1_FMT,
                        value: SRC_FMT_WORD_P1,
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC1_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(off, "src1BaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC1_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![encode_src_dep_multi(
                            tid,
                            sync.src1_dep_kind,
                            sync.src1_dep_dist,
                        )],
                    });
                }
                PortLoc::SurfaceOut { .. } => {
                    bail!("PE src1 cannot read output surface")
                }
            }

            // Src2
            match s2_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(*w, 8);
                    let l2_row = *c * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_BASE,
                        value: u32_checked(base, "src2Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "src2ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_ROW_STRIDE,
                        value: u32_checked(l2_row, "src2RowStride")?,
                    });
                }
                PortLoc::SurfaceIn | PortLoc::Scratch { .. } => {
                    let (slot, off) = match s2_loc {
                        PortLoc::SurfaceIn => (BAR_SLOT_INPUT, 0usize),
                        PortLoc::Scratch { byte_off } => (BAR_SLOT_SCRATCH, byte_off),
                        _ => unreachable!(),
                    };
                    let row2 = 2 * align_up(*w, 8).min(strip_w.max(32));
                    let u2 = *c * row2;
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_BASE,
                        value: u32_checked(plan.src2_stage_base, "src2Base")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_CHAN_STRIDE,
                        value: u32_checked(row2, "src2ChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_ROW_STRIDE,
                        value: u32_checked(u2, "src2RowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_ROW_BYTES_A,
                        value: u32_checked(u2, "src2RowBytesA")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_ROW_BYTES_B,
                        value: u32_checked(u2, "src2RowBytesB")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_DMA_CFG,
                        value: SRC1_DMA_CFG_VALUE,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "src2DmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "src2DmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_SRC2_FMT,
                        value: SRC_FMT_WORD_P1,
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC2_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(off, "src2BaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_SRC2_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![encode_src_dep_multi(
                            tid,
                            sync.src2_dep_kind,
                            sync.src2_dep_dist,
                        )],
                    });
                }
                PortLoc::SurfaceOut { .. } => {
                    bail!("PE src2 cannot read output surface")
                }
            }

            // Res
            match pt.res_loc {
                PortLoc::L2 { base, .. } => {
                    let l2_chs = 2 * align_up(*w, 8);
                    let l2_row = *c * l2_chs;
                    plain.push(RegWrite {
                        byte_addr: REG_RES_BASE,
                        value: u32_checked(base, "resBase")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_CHAN_STRIDE,
                        value: u32_checked(l2_chs, "resChanStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_ROW_STRIDE,
                        value: u32_checked(l2_row, "resRowStride")?,
                    });
                }
                PortLoc::SurfaceOut { byte_off } | PortLoc::Scratch { byte_off } => {
                    let (slot, dep_code) = match pt.res_loc {
                        PortLoc::SurfaceOut { .. } => {
                            (BAR_SLOT_OUTPUT, prof.res_dep_code)
                        }
                        PortLoc::Scratch { .. } => (
                            BAR_SLOT_SCRATCH,
                            prof.res_dep_code | RES_DEP_SCRATCH_FLAGS,
                        ),
                        _ => unreachable!(),
                    };
                    plain.push(RegWrite {
                        byte_addr: REG_RES_BASE,
                        value: u32_checked(plan.res_stage_base, "resBase")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_DMA_ROW_STRIDE,
                        value: u32_checked(dma_row, "resDmaRowStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_DMA_PLANE_STRIDE,
                        value: u32_checked(dma_plane, "resDmaPlaneStride")?,
                    });
                    plain.push(RegWrite {
                        byte_addr: REG_RES_FMT,
                        value: RES_FMT_WORD_P1,
                    });
                    if !direct {
                        let drow = 2 * align_up(*w, 8).min(strip_w.max(32));
                        let du = *c * drow;
                        plain.push(RegWrite {
                            byte_addr: REG_RES_CHAN_STRIDE,
                            value: u32_checked(drow, "resChanStride")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_STRIDE,
                            value: u32_checked(du, "resRowStride")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_BYTES_A,
                            value: u32_checked(du, "resRowBytesA")?,
                        });
                        plain.push(RegWrite {
                            byte_addr: REG_RES_ROW_BYTES_B,
                            value: u32_checked(du, "resRowBytesB")?,
                        });
                    }
                    let w_res_dep = dep_code | (tid << 16) | (u32::from(direct) << 24);
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_RES_BASE_LO,
                        bar_slot: slot,
                        values: vec![u32_checked(byte_off, "resBaseLo")?, 0],
                    });
                    bar_writes.push(BarRegWrite {
                        base_byte_addr: REG_RES_DEP,
                        bar_slot: BAR_SLOT_CONFIG_ZERO,
                        values: vec![w_res_dep],
                    });
                }
                PortLoc::SurfaceIn => bail!("PE res cannot write input surface"),
            }

            if is_last {
                plain.push(RegWrite {
                    byte_addr: REG_KERNEL_STAGE,
                    value: KERNEL_STAGE_NO_KERN_VALUE,
                });
                push_output_stage_writes(&mut plain, tid);
            }
            Ok(TaskDesc {
                task_id,
                log_ne: 0,
                ene_override: Some(0),
                live_l2_mask: pt.live_l2_mask,
                is_first,
                is_last,
                plain_writes: plain,
                bar_writes,
                kernel_relocs: Vec::new(),
            })
        }
    }
}

fn pack_weight_slice_for_conv(
    target: AneTarget,
    sh: Conv1x1Shape,
    plan: ConvL2Plan,
    w: WeightMatrix<'_>,
    fused_lut: Option<&[u8; LUT_TABLE_BYTES]>,
    kern_buf: &mut Vec<u8>,
) -> Result<(PreTaskOp, Vec<DramAccess>)> {
    let aligned_off = align_up(kern_buf.len(), DMA_LINE_BYTES);
    kern_buf.resize(aligned_off, 0);
    let kern_base_off = kern_buf.len();

    match w {
        WeightMatrix::Fp16 { weights, bias } => {
            let packed =
                pack_fp16_kernel(target, sh, plan.tiling, weights, bias, fused_lut)?;
            kern_buf.extend_from_slice(&packed.bytes);
            let dram_accs = packed
                .slots
                .iter()
                .map(|cs| DramAccess {
                    resource: DramResource::Kernel,
                    lo: kern_base_off + cs.offset,
                    hi: kern_base_off + cs.offset + cs.size,
                    is_write: false,
                    port: DramPort::Kernel,
                })
                .collect();
            Ok((PreTaskOp::ConvFp16 { sh, plan, packed, kern_base_off }, dram_accs))
        }
        WeightMatrix::Int8 { codes, scales, bias } => {
            ensure!(fused_lut.is_none(), "fused LUT is not supported on INT8 conv1x1");
            let packed = pack_quant_kernel(
                target,
                sh,
                plan.tiling,
                QuantFormatSpec::INT8,
                codes,
                scales,
                bias,
            )?;
            kern_buf.extend_from_slice(&packed.bytes);
            let dram_accs = packed
                .slots
                .iter()
                .map(|cs| DramAccess {
                    resource: DramResource::Kernel,
                    lo: kern_base_off + cs.offset,
                    hi: kern_base_off + cs.offset + cs.size,
                    is_write: false,
                    port: DramPort::Kernel,
                })
                .collect();
            Ok((PreTaskOp::ConvQuant { sh, plan, packed, kern_base_off }, dram_accs))
        }
        WeightMatrix::Int4 { codes, scales, bias } => {
            ensure!(fused_lut.is_none(), "fused LUT is not supported on INT4 conv1x1");
            let packed = pack_quant_kernel(
                target,
                sh,
                plan.tiling,
                QuantFormatSpec::INT4,
                codes,
                scales,
                bias,
            )?;
            kern_buf.extend_from_slice(&packed.bytes);
            let dram_accs = packed
                .slots
                .iter()
                .map(|cs| DramAccess {
                    resource: DramResource::Kernel,
                    lo: kern_base_off + cs.offset,
                    hi: kern_base_off + cs.offset + cs.size,
                    is_write: false,
                    port: DramPort::Kernel,
                })
                .collect();
            Ok((PreTaskOp::ConvQuant { sh, plan, packed, kern_base_off }, dram_accs))
        }
    }
}

fn push_conv_accesses(
    sh: Conv1x1Shape,
    plan: ConvL2Plan,
    src1_loc: PortLoc,
    res_loc: PortLoc,
    mut dram_accs: Vec<DramAccess>,
) -> (Vec<L2Access>, Vec<DramAccess>) {
    let mut l2_accs = Vec::new();
    let row_stride = align_up(2 * sh.w, DMA_LINE_BYTES);
    match src1_loc {
        PortLoc::L2 { base, bytes } => {
            l2_accs.push(L2Access {
                lo: base,
                hi: base + bytes,
                is_write: false,
                role: L2AccessRole::Src1L2,
            });
        }
        PortLoc::SurfaceIn => {
            let sz = src_l2_bytes_1x1(sh, plan.tiling);
            l2_accs.push(L2Access {
                lo: plan.src_stage_base,
                hi: plan.src_stage_base + sz,
                is_write: true,
                role: L2AccessRole::Src1Stage,
            });
            dram_accs.push(DramAccess {
                resource: DramResource::SurfaceIn,
                lo: 0,
                hi: sh.cin * sh.h * row_stride,
                is_write: false,
                port: DramPort::Src1Dma,
            });
        }
        PortLoc::Scratch { byte_off } => {
            let sz = src_l2_bytes_1x1(sh, plan.tiling);
            l2_accs.push(L2Access {
                lo: plan.src_stage_base,
                hi: plan.src_stage_base + sz,
                is_write: true,
                role: L2AccessRole::Src1Stage,
            });
            dram_accs.push(DramAccess {
                resource: DramResource::Scratch,
                lo: byte_off,
                hi: byte_off + sh.cin * sh.h * row_stride,
                is_write: false,
                port: DramPort::Src1Dma,
            });
        }
        PortLoc::SurfaceOut { .. } => {}
    }

    match res_loc {
        PortLoc::L2 { base, bytes } => {
            l2_accs.push(L2Access {
                lo: base,
                hi: base + bytes,
                is_write: true,
                role: L2AccessRole::ResL2,
            });
        }
        PortLoc::Scratch { byte_off } => {
            let sz = if plan.direct {
                direct_res_l2_bytes_1x1(plan.tiling)
            } else {
                plan.tiling.tile_height * res_row_stride_1x1(sh, plan.tiling)
            };
            l2_accs.push(L2Access {
                lo: plan.res_stage_base,
                hi: plan.res_stage_base + sz,
                is_write: true,
                role: L2AccessRole::ResStage,
            });
            dram_accs.push(DramAccess {
                resource: DramResource::Scratch,
                lo: byte_off,
                hi: byte_off + sh.cout * sh.h * row_stride,
                is_write: true,
                port: DramPort::ResDma,
            });
        }
        PortLoc::SurfaceOut { byte_off } => {
            let sz = if plan.direct {
                direct_res_l2_bytes_1x1(plan.tiling)
            } else {
                plan.tiling.tile_height * res_row_stride_1x1(sh, plan.tiling)
            };
            l2_accs.push(L2Access {
                lo: plan.res_stage_base,
                hi: plan.res_stage_base + sz,
                is_write: true,
                role: L2AccessRole::ResStage,
            });
            dram_accs.push(DramAccess {
                resource: DramResource::SurfaceOut,
                lo: byte_off,
                hi: byte_off + sh.cout * sh.h * row_stride,
                is_write: true,
                port: DramPort::ResDma,
            });
        }
        PortLoc::SurfaceIn => {}
    }
    (l2_accs, dram_accs)
}

fn conv_plan_of_task(pt: &PreTask) -> Option<(Conv1x1Shape, ConvL2Plan)> {
    match &pt.op {
        PreTaskOp::ConvFp16 { sh, plan, .. }
        | PreTaskOp::ConvQuant { sh, plan, .. } => Some((*sh, *plan)),
        PreTaskOp::NeLut { .. } | PreTaskOp::PeMul { .. } => None,
    }
}

fn task_has_raw_dep_on(earlier: &PreTask, later: &PreTask) -> bool {
    let l2_raw = earlier.l2_accesses.iter().any(|a| {
        a.role == L2AccessRole::ResL2
            && later
                .l2_accesses
                .iter()
                .any(|b| !b.is_write && intervals_overlap(a.lo, a.hi, b.lo, b.hi))
    });
    if l2_raw {
        return true;
    }
    earlier.dram_accesses.iter().any(|a| {
        a.is_write
            && later.dram_accesses.iter().any(|b| {
                !b.is_write
                    && a.resource == b.resource
                    && intervals_overlap(a.lo, a.hi, b.lo, b.hi)
            })
    })
}

/// Rotates temporary L2 staging (`Src1Stage` + `ResStage`) into strictly
/// disjoint banks across maximal consecutive independent NE conv runs (splitting
/// on any L2 or DRAM RAW dependency inside the run) ONLY when the entire run
/// fits inside 2 MiB L2 SRAM without wrap-around.
///
/// Ported from `aurora-silicon/vane@370e1bea69cdc10672404e9f64a9f49d3629209f`
/// (`Vane/Backend/MemoryPlan.lean`, commit `82b4505`, MIT License).
fn rotate_disjoint_ne_conv_runs(
    target: AneTarget,
    pre_tasks: &mut [PreTask],
    res_l2_spans: &[(usize, usize, usize, Option<usize>)],
    peak_l2: &mut usize,
) {
    let n = pre_tasks.len();
    let mut task_live_ranges: Vec<Vec<L2Range>> = Vec::with_capacity(n);
    for (t, pt) in pre_tasks.iter().enumerate() {
        let mut live = Vec::new();
        for &(rp, rlo, rhi, last_c) in res_l2_spans {
            if let Some(lc) = last_c
                && rp <= t
                && t <= lc
            {
                live.push(L2Range { base: rlo, bytes: rhi - rlo });
            }
        }
        for a in &pt.l2_accesses {
            if matches!(
                a.role,
                L2AccessRole::Src1L2 | L2AccessRole::Src2L2 | L2AccessRole::ResL2
            ) {
                live.push(L2Range { base: a.lo, bytes: a.hi - a.lo });
            }
        }
        task_live_ranges.push(live);
    }

    let is_rot_ne_conv = |j: usize, tasks: &[PreTask]| -> bool {
        // Rotate consecutive independent NE conv runs whose outputs stage to
        // DRAM (`Scratch` or `SurfaceOut`), e.g. FFN `down` slices and FP16
        // fused GELU `up` slices. L2-resident ping-pong producers (`res_is_l2`)
        // already respect reserved dual-bank L2 slots and must not place
        // `Src1Stage` into the alternate ping-pong bank.
        conv_plan_of_task(&tasks[j]).is_some() && !tasks[j].res_loc.is_l2()
    };

    let mut run_start = 0usize;
    while run_start < n {
        if !is_rot_ne_conv(run_start, pre_tasks) {
            run_start += 1;
            continue;
        }
        let mut run_end = run_start + 1;
        while run_end < n && is_rot_ne_conv(run_end, pre_tasks) {
            let has_raw = (run_start..run_end)
                .any(|k| task_has_raw_dep_on(&pre_tasks[k], &pre_tasks[run_end]));
            if has_raw {
                break;
            }
            run_end += 1;
        }

        if run_end - run_start >= 2 {
            let mut run_live: Vec<L2Range> = Vec::new();
            for live in &task_live_ranges[run_start..run_end] {
                run_live.extend_from_slice(live);
            }
            let mut used_temp: Vec<L2Range> = Vec::new();
            let mut rotated: Vec<(usize, usize, usize)> =
                Vec::with_capacity(run_end - run_start);
            let mut all_fit = true;

            for j in run_start..run_end {
                let (sh, plan) = conv_plan_of_task(&pre_tasks[j]).unwrap();
                let s_l2 = pre_tasks[j].src1_loc.is_l2();
                let r_l2 = pre_tasks[j].res_loc.is_l2();
                let mut occ = Vec::with_capacity(used_temp.len() + run_live.len());
                occ.extend_from_slice(&used_temp);
                occ.extend_from_slice(&run_live);

                if let Some((sb, rb, _)) = conv_stage_bases_for_th(
                    target,
                    sh,
                    plan.tiling,
                    s_l2,
                    r_l2,
                    &occ,
                    plan.tiling.tile_height,
                ) {
                    let src_sz = if s_l2 {
                        0
                    } else {
                        align_up(src_l2_bytes_1x1(sh, plan.tiling), DMA_LINE_BYTES)
                    };
                    let res_sz = if r_l2 {
                        0
                    } else {
                        align_up(
                            res_l2_bytes_1x1(target, sh, plan.tiling),
                            DMA_LINE_BYTES,
                        )
                    };
                    let pk = max_end_of_ranges(&task_live_ranges[j])
                        .max(if s_l2 { 0 } else { sb + src_sz })
                        .max(if r_l2 { 0 } else { rb + res_sz });
                    if !s_l2 {
                        used_temp.push(L2Range { base: sb, bytes: src_sz });
                    }
                    if !r_l2 {
                        used_temp.push(L2Range { base: rb, bytes: res_sz });
                    }
                    rotated.push((sb, rb, pk));
                } else {
                    all_fit = false;
                    break;
                }
            }

            if all_fit {
                for (offset, &(sb, rb, pk)) in rotated.iter().enumerate() {
                    let pt = &mut pre_tasks[run_start + offset];
                    match &mut pt.op {
                        PreTaskOp::ConvFp16 { plan, .. }
                        | PreTaskOp::ConvQuant { plan, .. } => {
                            plan.src_stage_base = sb;
                            plan.res_stage_base = rb;
                            plan.l2_peak = pk;
                        }
                        PreTaskOp::NeLut { .. } | PreTaskOp::PeMul { .. } => {}
                    }
                    for a in &mut pt.l2_accesses {
                        match a.role {
                            L2AccessRole::Src1Stage => {
                                let len = a.hi - a.lo;
                                a.lo = sb;
                                a.hi = sb + len;
                            }
                            L2AccessRole::ResStage => {
                                let len = a.hi - a.lo;
                                a.lo = rb;
                                a.hi = rb + len;
                            }
                            _ => {}
                        }
                    }
                    *peak_l2 = (*peak_l2).max(pk);
                }
            }
        }

        run_start = run_end;
    }
}

fn finalize_subgraph(
    target: AneTarget,
    m: usize,
    in_channels: usize,
    mid_channels: usize,
    out_channels: usize,
    quant: LinearQuant,
    scratch_bytes: usize,
    mut peak_l2: usize,
    kern_buf: &[u8],
    mut pre_tasks: Vec<PreTask>,
) -> Result<CompiledSubgraph> {
    let n = pre_tasks.len();
    ensure!(
        n >= 1 && n <= MAX_SPLIT_TASKS,
        "subgraph task count {n} outside 1..={MAX_SPLIT_TASKS}"
    );

    // Compute exact header[7] liveL2Mask from ResL2 producer -> last consumer spans.
    let mut res_l2_spans: Vec<(usize, usize, usize, Option<usize>)> = Vec::new();
    for (i, t) in pre_tasks.iter().enumerate() {
        for a in &t.l2_accesses {
            if a.role == L2AccessRole::ResL2 {
                res_l2_spans.push((i, a.lo, a.hi, None));
            }
        }
    }
    for (i, ti) in pre_tasks.iter().enumerate() {
        for b in &ti.l2_accesses {
            if b.role == L2AccessRole::Src1L2 || b.role == L2AccessRole::Src2L2 {
                let mut latest_p = None;
                for (k, tk) in pre_tasks[..i].iter().enumerate() {
                    for a in &tk.l2_accesses {
                        if a.is_write && intervals_overlap(a.lo, a.hi, b.lo, b.hi) {
                            latest_p = Some((k, a.lo, a.hi));
                        }
                    }
                }
                if let Some((p, lo, hi)) = latest_p {
                    for span in &mut res_l2_spans {
                        if span.0 == p && span.1 == lo && span.2 == hi {
                            span.3 = Some(span.3.map_or(i, |prev| prev.max(i)));
                        }
                    }
                }
            }
        }
    }
    for i in 0..n {
        if i + 1 == n {
            pre_tasks[i].live_l2_mask = 0;
        } else {
            let mut mask = 0u32;
            for &(rp, rlo, rhi, last_c) in &res_l2_spans {
                if let Some(lc) = last_c
                    && rp <= i
                    && i <= lc
                {
                    mask |= l2_block_mask(rlo, rhi);
                }
            }
            pre_tasks[i].live_l2_mask = mask;
        }
    }

    rotate_disjoint_ne_conv_runs(target, &mut pre_tasks, &res_l2_spans, &mut peak_l2);

    let syncs = compute_synchronization(&pre_tasks);
    verify_program_hazards(&pre_tasks, &syncs)?;

    let mut task_descs = Vec::with_capacity(n);
    for i in 0..n {
        task_descs.push(lower_pre_task(target, n, &pre_tasks[i], &syncs[i])?);
    }

    let in_surf = make_fp16_surface(target, "x", "input_x", 1, in_channels, 1, m)?;
    let out_surf = make_fp16_surface(target, "y", "output_y", 2, out_channels, 1, m)?;
    let in_surface_bytes = in_surf.alloc_size as usize;
    let out_surface_bytes = out_surf.alloc_size as usize;
    let hwx = emit_hwx(
        target,
        &[in_surf, out_surf],
        kern_buf,
        (scratch_bytes > 0).then_some(scratch_bytes),
        &task_descs,
    )?;

    Ok(CompiledSubgraph {
        target,
        m,
        in_channels,
        mid_channels,
        out_channels,
        quant,
        task_count: n,
        l2_peak_bytes: peak_l2,
        scratch_bytes,
        kernel_bytes: kern_buf.len(),
        in_surface_bytes,
        out_surface_bytes,
        hwx,
    })
}

/// Chooses contiguous output-channel slices `dc` for a SwiGLU FFN `ff` stage so
/// each slice's `gate`, `silu`, `up`, and `PE mul` chain cleanly inside L2 SRAM
/// while staying within the 255-task hardware kernel-stage limit.
fn choose_swiglu_ff_slices(
    target: AneTarget,
    m: usize,
    hidden: usize,
    ff: usize,
    gate: WeightMatrix<'_>,
    up: WeightMatrix<'_>,
    tasks_per_slice: usize,
    down_tasks: usize,
) -> Result<(Vec<usize>, bool)> {
    let fuse_lut_bytes =
        if gate.quant() == LinearQuant::Fp16 { LUT_TABLE_BYTES } else { 0 };
    let max_single = ff.min(target.profile().conv1x1_max_cout(4, 4));
    ensure!(max_single > 0, "no legal SwiGLU slice width for ff={ff}");

    let can_fit_slice = |dc: usize, ping_pong: bool| -> bool {
        let l2_sz = l2_resident_bytes(dc, 1, m);
        let banks = if ping_pong { 2 } else { 1 };
        let total_slots = 2 * banks * l2_sz;
        if total_slots >= L2_CAPACITY_BYTES {
            return false;
        }
        let occ_all = [L2Range { base: 0, bytes: total_slots }];
        let sh = Conv1x1Shape { h: 1, w: m, cin: hidden, cout: dc };
        let gate_ok = choose_conv_tiling_with_l2(
            target,
            sh,
            gate.chunk_sizing(dc, fuse_lut_bytes),
            false,
            true,
            &occ_all,
        )
        .is_ok();
        let up_ok = choose_conv_tiling_with_l2(
            target,
            sh,
            up.chunk_sizing(dc, 0),
            false,
            true,
            &occ_all,
        )
        .is_ok();
        let lut_ok = if gate.quant() == LinearQuant::Fp16 {
            true
        } else {
            choose_ne_act_tiling_with_l2(target, dc, 1, m, true, true, &occ_all).is_ok()
        };
        let pe_ok =
            choose_pe2_tiling_with_l2(target, dc, 1, m, true, true, false, &occ_all)
                .is_ok();
        gate_ok && up_ok && lut_ok && pe_ok
    };

    // Try ping-pong (double-buffered L2 for PE/NE overlap) first, then single-bank L2.
    for ping_pong in [true, false] {
        // First check if the entire ff fits in a single slice (no ping-pong needed).
        if ff <= max_single
            && tasks_per_slice + down_tasks <= MAX_SPLIT_TASKS
            && can_fit_slice(ff, false)
        {
            return Ok((vec![ff], false));
        }
        for align_step in [32usize, 16, 8, 1] {
            let top = (max_single / align_step) * align_step;
            let count = top / align_step;
            for i in 0..count {
                let s = top - i * align_step;
                if s == 0 || s >= ff {
                    continue;
                }
                let num_slices = ceil_div(ff, s);
                if num_slices * tasks_per_slice + down_tasks > MAX_SPLIT_TASKS {
                    continue;
                }
                let rem = ff % s;
                if can_fit_slice(s, ping_pong)
                    && (rem == 0 || can_fit_slice(rem, ping_pong))
                {
                    let mut slices = vec![s; ff / s];
                    if rem > 0 {
                        slices.push(rem);
                    }
                    let use_pp = ping_pong && slices.len() > 1;
                    return Ok((slices, use_pp));
                }
            }
        }
    }

    bail!(
        "no legal {} fused SwiGLU FFN tiling fits within L2 and {MAX_SPLIT_TASKS}-task limit (M={m}, hidden={hidden}, ff={ff})",
        target.profile().name
    )
}

/// Compiles an entire SwiGLU FFN subgraph
/// `Y[M, hidden] = (SiLU(X @ W_gate^T) * (X @ W_up^T)) @ W_down^T`
/// into a single multi-task H16/H17 `.hwx` program.
///
/// Channel slices of `gate -> SiLU -> up -> PE mul` chain entirely in on-chip
/// 2 MiB L2 SRAM, writing only the final `[M, ff]` SwiGLU product to `__DATA,__bss`
/// scratch for `down`, eliminating GPU SwiGLU passes and intermediate GPU<->ANE
/// transfers.
pub fn compile_swiglu_ffn(
    target_chip: u32,
    m: usize,
    hidden: usize,
    ff: usize,
    gate: WeightMatrix<'_>,
    up: WeightMatrix<'_>,
    down: WeightMatrix<'_>,
) -> Result<CompiledSubgraph> {
    compile_gated_ffn(target_chip, m, hidden, ff, gate, up, down, LutKind::Silu)
}

/// Compiles a full dense GeGLU FFN subgraph (`Y = (GELU_tanh(X @ W_gate^T) *
/// (X @ W_up^T)) @ W_down^T`) into a single ABI v3 `.hwx` program.
#[allow(clippy::too_many_arguments)]
pub fn compile_geglu_ffn(
    target_chip: u32,
    m: usize,
    hidden: usize,
    ff: usize,
    gate: WeightMatrix<'_>,
    up: WeightMatrix<'_>,
    down: WeightMatrix<'_>,
) -> Result<CompiledSubgraph> {
    compile_gated_ffn(target_chip, m, hidden, ff, gate, up, down, LutKind::GeluTanh)
}

#[allow(clippy::too_many_arguments)]
fn compile_gated_ffn(
    target_chip: u32,
    m: usize,
    hidden: usize,
    ff: usize,
    gate: WeightMatrix<'_>,
    up: WeightMatrix<'_>,
    down: WeightMatrix<'_>,
    act: LutKind,
) -> Result<CompiledSubgraph> {
    let target = AneTarget::from_chip_family(target_chip)?;
    ensure!(
        gate.quant() == up.quant() && up.quant() == down.quant(),
        "compile_gated_ffn requires matching weight quantizations"
    );
    gate.validate(ff, hidden, "gated_ffn.gate")?;
    up.validate(ff, hidden, "gated_ffn.up")?;
    down.validate(hidden, ff, "gated_ffn.down")?;
    validate_conv1x1_shape(Conv1x1Shape { h: 1, w: m, cin: hidden, cout: ff })?;
    validate_conv1x1_shape(Conv1x1Shape { h: 1, w: m, cin: ff, cout: hidden })?;

    let quant = gate.quant();
    let is_fp16 = quant == LinearQuant::Fp16;
    let tasks_per_slice = if is_fp16 { 3 } else { 4 };

    let down_slices =
        choose_output_slices(target, 1, m, ff, hidden, |dc| down.chunk_sizing(dc, 0))?;
    let (ff_slices, ping_pong) = choose_swiglu_ff_slices(
        target,
        m,
        hidden,
        ff,
        gate,
        up,
        tasks_per_slice,
        down_slices.len(),
    )?;

    let silu_lut = build_lut_table(act);
    let mut kern_buf = Vec::new();
    let silu_lut_off = if !is_fp16 {
        let off = kern_buf.len();
        kern_buf.extend_from_slice(&silu_lut);
        Some(off)
    } else {
        None
    };

    let row_stride = surface_row_stride(m);
    let scratch_bytes = align_up(ff * row_stride, DMA_LINE_BYTES);
    let max_dc = ff_slices.iter().copied().max().unwrap_or(1);
    let bank_slot_bytes = l2_resident_bytes(max_dc, 1, m);
    let banks = if ping_pong { 2 } else { 1 };
    let reserved_l2_top = 2 * banks * bank_slot_bytes;
    let reserved_l2 = [L2Range { base: 0, bytes: reserved_l2_top }];

    let total_tasks = ff_slices.len() * tasks_per_slice + down_slices.len();
    let mut pre_tasks = Vec::with_capacity(total_tasks);
    let mut peak_l2 = reserved_l2_top;
    let mut c0 = 0usize;

    for (si, &dc) in ff_slices.iter().enumerate() {
        let bank = if ping_pong { si % 2 } else { 0 };
        let slot_a = bank * 2 * bank_slot_bytes;
        let slot_b = slot_a + bank_slot_bytes;
        let slice_l2_bytes = l2_resident_bytes(dc, 1, m);
        let sh = Conv1x1Shape { h: 1, w: m, cin: hidden, cout: dc };

        let gate_w = gate.slice_rows(c0, dc, hidden);
        let up_w = up.slice_rows(c0, dc, hidden);

        let silu_tid;
        if is_fp16 {
            // 1. gate + fused SiLU LUT -> L2[slot_b]
            let tid_gate = pre_tasks.len();
            let plan = choose_conv_tiling_with_l2(
                target,
                sh,
                gate.chunk_sizing(dc, LUT_TABLE_BYTES),
                false,
                true,
                &reserved_l2,
            )?;
            peak_l2 = peak_l2.max(plan.l2_peak);
            let res_loc = PortLoc::L2 { base: slot_b, bytes: slice_l2_bytes };
            let (op, dram_k) = pack_weight_slice_for_conv(
                target,
                sh,
                plan,
                gate_w,
                Some(&silu_lut),
                &mut kern_buf,
            )?;
            let (l2_accs, dram_accs) =
                push_conv_accesses(sh, plan, PortLoc::SurfaceIn, res_loc, dram_k);
            pre_tasks.push(PreTask {
                task_id: tid_gate,
                engine: Engine::Ne,
                src1_loc: PortLoc::SurfaceIn,
                src1_producer: None,
                src2_loc: None,
                res_loc,
                live_l2_mask: 0,
                l2_accesses: l2_accs,
                dram_accesses: dram_accs,
                op,
            });
            silu_tid = tid_gate;
        } else {
            // 1. gate -> L2[slot_a]
            let tid_gate = pre_tasks.len();
            let plan_g = choose_conv_tiling_with_l2(
                target,
                sh,
                gate.chunk_sizing(dc, 0),
                false,
                true,
                &reserved_l2,
            )?;
            peak_l2 = peak_l2.max(plan_g.l2_peak);
            let gate_res = PortLoc::L2 { base: slot_a, bytes: slice_l2_bytes };
            let (op_g, dram_kg) = pack_weight_slice_for_conv(
                target,
                sh,
                plan_g,
                gate_w,
                None,
                &mut kern_buf,
            )?;
            let (l2_g, dram_g) =
                push_conv_accesses(sh, plan_g, PortLoc::SurfaceIn, gate_res, dram_kg);
            pre_tasks.push(PreTask {
                task_id: tid_gate,
                engine: Engine::Ne,
                src1_loc: PortLoc::SurfaceIn,
                src1_producer: None,
                src2_loc: None,
                res_loc: gate_res,
                live_l2_mask: 0,
                l2_accesses: l2_g,
                dram_accesses: dram_g,
                op: op_g,
            });

            // 2. standalone NE SiLU LUT: L2[slot_a] -> L2[slot_b]
            let tid_silu = pre_tasks.len();
            let plan_s = choose_ne_act_tiling_with_l2(
                target,
                dc,
                1,
                m,
                true,
                true,
                &reserved_l2,
            )?;
            peak_l2 = peak_l2.max(plan_s.l2_peak);
            let lut_off = silu_lut_off.unwrap();
            let silu_res = PortLoc::L2 { base: slot_b, bytes: slice_l2_bytes };
            pre_tasks.push(PreTask {
                task_id: tid_silu,
                engine: Engine::Ne,
                src1_loc: gate_res,
                src1_producer: Some(tid_gate),
                src2_loc: None,
                res_loc: silu_res,
                live_l2_mask: 0,
                l2_accesses: vec![
                    L2Access {
                        lo: slot_a,
                        hi: slot_a + slice_l2_bytes,
                        is_write: false,
                        role: L2AccessRole::Src1L2,
                    },
                    L2Access {
                        lo: slot_b,
                        hi: slot_b + slice_l2_bytes,
                        is_write: true,
                        role: L2AccessRole::ResL2,
                    },
                ],
                dram_accesses: vec![DramAccess {
                    resource: DramResource::Kernel,
                    lo: lut_off,
                    hi: lut_off + LUT_TABLE_BYTES,
                    is_write: false,
                    port: DramPort::Lut,
                }],
                op: PreTaskOp::NeLut {
                    c: dc,
                    h: 1,
                    w: m,
                    plan: plan_s,
                    lut_kern_off: lut_off,
                },
            });
            silu_tid = tid_silu;
        }

        // 3. up -> L2[slot_a]
        let tid_up = pre_tasks.len();
        let plan_u = choose_conv_tiling_with_l2(
            target,
            sh,
            up.chunk_sizing(dc, 0),
            false,
            true,
            &reserved_l2,
        )?;
        peak_l2 = peak_l2.max(plan_u.l2_peak);
        let up_res = PortLoc::L2 { base: slot_a, bytes: slice_l2_bytes };
        let (op_u, dram_ku) =
            pack_weight_slice_for_conv(target, sh, plan_u, up_w, None, &mut kern_buf)?;
        let (l2_u, dram_u) =
            push_conv_accesses(sh, plan_u, PortLoc::SurfaceIn, up_res, dram_ku);
        pre_tasks.push(PreTask {
            task_id: tid_up,
            engine: Engine::Ne,
            src1_loc: PortLoc::SurfaceIn,
            src1_producer: None,
            src2_loc: None,
            res_loc: up_res,
            live_l2_mask: 0,
            l2_accesses: l2_u,
            dram_accesses: dram_u,
            op: op_u,
        });

        // 4. PE binary mul: L2[slot_b] * L2[slot_a] -> Scratch[c0 * row_stride]
        let tid_mul = pre_tasks.len();
        let plan_m = choose_pe2_tiling_with_l2(
            target,
            dc,
            1,
            m,
            true,
            true,
            false,
            &reserved_l2,
        )?;
        peak_l2 = peak_l2.max(plan_m.l2_peak);
        let silu_loc = PortLoc::L2 { base: slot_b, bytes: slice_l2_bytes };
        let scratch_off = c0 * row_stride;
        let strip_w = 1usize << plan_m.k;
        let drow = 2 * align_up(m, 8).min(strip_w.max(32));
        let res_stage_sz = if plan_m.direct {
            pe_direct_res_bytes(dc, drow, plan_m.tile_height)
        } else {
            plan_m.tile_height * dc * drow
        };
        pre_tasks.push(PreTask {
            task_id: tid_mul,
            engine: Engine::Pe,
            src1_loc: silu_loc,
            src1_producer: Some(silu_tid),
            src2_loc: Some(up_res),
            res_loc: PortLoc::Scratch { byte_off: scratch_off },
            live_l2_mask: 0,
            l2_accesses: vec![
                L2Access {
                    lo: slot_b,
                    hi: slot_b + slice_l2_bytes,
                    is_write: false,
                    role: L2AccessRole::Src1L2,
                },
                L2Access {
                    lo: slot_a,
                    hi: slot_a + slice_l2_bytes,
                    is_write: false,
                    role: L2AccessRole::Src2L2,
                },
                L2Access {
                    lo: plan_m.res_stage_base,
                    hi: plan_m.res_stage_base + res_stage_sz,
                    is_write: true,
                    role: L2AccessRole::ResStage,
                },
            ],
            dram_accesses: vec![DramAccess {
                resource: DramResource::Scratch,
                lo: scratch_off,
                hi: scratch_off + dc * row_stride,
                is_write: true,
                port: DramPort::ResDma,
            }],
            op: PreTaskOp::PeMul { c: dc, h: 1, w: m, plan: plan_m },
        });

        c0 += dc;
    }

    // 5. down slices: Scratch[0 .. ff*row_stride] -> SurfaceOut[c0_d * row_stride]
    let mut c0_d = 0usize;
    for &dc in &down_slices {
        let tid_down = pre_tasks.len();
        let sh = Conv1x1Shape { h: 1, w: m, cin: ff, cout: dc };
        let down_w = down.slice_rows(c0_d, dc, ff);
        let plan_d = choose_conv_tiling_with_l2(
            target,
            sh,
            down.chunk_sizing(dc, 0),
            false,
            false,
            &[],
        )?;
        peak_l2 = peak_l2.max(plan_d.l2_peak);
        let src_loc = PortLoc::Scratch { byte_off: 0 };
        let res_loc = PortLoc::SurfaceOut { byte_off: c0_d * row_stride };
        let (op_d, dram_kd) = pack_weight_slice_for_conv(
            target,
            sh,
            plan_d,
            down_w,
            None,
            &mut kern_buf,
        )?;
        let (l2_d, dram_d) = push_conv_accesses(sh, plan_d, src_loc, res_loc, dram_kd);
        pre_tasks.push(PreTask {
            task_id: tid_down,
            engine: Engine::Ne,
            src1_loc: src_loc,
            src1_producer: None,
            src2_loc: None,
            res_loc,
            live_l2_mask: 0,
            l2_accesses: l2_d,
            dram_accesses: dram_d,
            op: op_d,
        });
        c0_d += dc;
    }

    finalize_subgraph(
        target,
        m,
        hidden,
        ff,
        hidden,
        quant,
        scratch_bytes,
        peak_l2,
        &kern_buf,
        pre_tasks,
    )
}

/// Compiles an entire GELU-ERF MLP subgraph
/// `Y[M, out_c] = GELU(X @ W_up^T + b_up) @ W_down^T + b_down`
/// into a single multi-task H16/H17 `.hwx` program.
///
/// For FP16 weights, `.gelu` is fused directly into `W_up`'s Neural Engine LUT
/// epilogue. For INT8/INT4 weights, each `W_up` slice chains in on-chip L2 SRAM
/// into a standalone NE `.gelu` LUT task before writing to `__DATA,__bss` scratch.
pub fn compile_gelu_mlp(
    target_chip: u32,
    m: usize,
    in_c: usize,
    mid_c: usize,
    out_c: usize,
    up: WeightMatrix<'_>,
    down: WeightMatrix<'_>,
) -> Result<CompiledSubgraph> {
    let target = AneTarget::from_chip_family(target_chip)?;
    ensure!(
        up.quant() == down.quant(),
        "compile_gelu_mlp requires matching weight quantizations"
    );
    up.validate(mid_c, in_c, "gelu_mlp.up")?;
    down.validate(out_c, mid_c, "gelu_mlp.down")?;
    validate_conv1x1_shape(Conv1x1Shape { h: 1, w: m, cin: in_c, cout: mid_c })?;
    validate_conv1x1_shape(Conv1x1Shape { h: 1, w: m, cin: mid_c, cout: out_c })?;

    let quant = up.quant();
    let is_fp16 = quant == LinearQuant::Fp16;
    let gelu_lut = build_lut_table(LutKind::Gelu);

    let down_slices = choose_output_slices(target, 1, m, mid_c, out_c, |dc| {
        down.chunk_sizing(dc, 0)
    })?;
    let up_slices = if is_fp16 {
        choose_output_slices(target, 1, m, in_c, mid_c, |dc| {
            up.chunk_sizing(dc, LUT_TABLE_BYTES)
        })?
    } else {
        // Choose up slices whose output fits in L2 SRAM alongside src1 staging.
        let max_single = mid_c.min(target.profile().conv1x1_max_cout(4, 4));
        let can_fit = |dc: usize| -> bool {
            let l2_sz = l2_resident_bytes(dc, 1, m);
            if l2_sz >= L2_CAPACITY_BYTES {
                return false;
            }
            let occ = [L2Range { base: 0, bytes: l2_sz }];
            let sh = Conv1x1Shape { h: 1, w: m, cin: in_c, cout: dc };
            choose_conv_tiling_with_l2(
                target,
                sh,
                up.chunk_sizing(dc, 0),
                false,
                true,
                &occ,
            )
            .is_ok()
                && choose_ne_act_tiling_with_l2(target, dc, 1, m, true, false, &occ)
                    .is_ok()
        };
        if mid_c <= max_single
            && 2 + down_slices.len() <= MAX_SPLIT_TASKS
            && can_fit(mid_c)
        {
            vec![mid_c]
        } else {
            let mut chosen = None;
            'outer: for align_step in [32usize, 16, 8, 1] {
                let top = (max_single / align_step) * align_step;
                let count = top / align_step;
                for i in 0..count {
                    let s = top - i * align_step;
                    if s == 0 || s >= mid_c {
                        continue;
                    }
                    let ns = ceil_div(mid_c, s);
                    if ns * 2 + down_slices.len() > MAX_SPLIT_TASKS {
                        continue;
                    }
                    let rem = mid_c % s;
                    if can_fit(s) && (rem == 0 || can_fit(rem)) {
                        let mut v = vec![s; mid_c / s];
                        if rem > 0 {
                            v.push(rem);
                        }
                        chosen = Some(v);
                        break 'outer;
                    }
                }
            }
            chosen.ok_or_else(|| {
                anyhow!(
                    "no legal {} quantized GELU MLP slice width for ({in_c}->{mid_c}->{out_c}, M={m})",
                    target.profile().name
                )
            })?
        }
    };

    let tasks_per_up = if is_fp16 { 1 } else { 2 };
    ensure!(
        up_slices.len() * tasks_per_up + down_slices.len() <= MAX_SPLIT_TASKS,
        "GELU MLP task count {} exceeds {MAX_SPLIT_TASKS}",
        up_slices.len() * tasks_per_up + down_slices.len()
    );

    let mut kern_buf = Vec::new();
    let gelu_lut_off = if !is_fp16 {
        let off = kern_buf.len();
        kern_buf.extend_from_slice(&gelu_lut);
        Some(off)
    } else {
        None
    };

    let row_stride = surface_row_stride(m);
    let scratch_bytes = align_up(mid_c * row_stride, DMA_LINE_BYTES);
    let mut pre_tasks =
        Vec::with_capacity(up_slices.len() * tasks_per_up + down_slices.len());
    let mut peak_l2 = 0usize;
    let mut c0 = 0usize;

    for &dc in &up_slices {
        let sh = Conv1x1Shape { h: 1, w: m, cin: in_c, cout: dc };
        let up_w = up.slice_rows(c0, dc, in_c);
        if is_fp16 {
            let tid_up = pre_tasks.len();
            let plan = choose_conv_tiling_with_l2(
                target,
                sh,
                up.chunk_sizing(dc, LUT_TABLE_BYTES),
                false,
                false,
                &[],
            )?;
            peak_l2 = peak_l2.max(plan.l2_peak);
            let res_loc = PortLoc::Scratch { byte_off: c0 * row_stride };
            let (op, dram_k) = pack_weight_slice_for_conv(
                target,
                sh,
                plan,
                up_w,
                Some(&gelu_lut),
                &mut kern_buf,
            )?;
            let (l2_accs, dram_accs) =
                push_conv_accesses(sh, plan, PortLoc::SurfaceIn, res_loc, dram_k);
            pre_tasks.push(PreTask {
                task_id: tid_up,
                engine: Engine::Ne,
                src1_loc: PortLoc::SurfaceIn,
                src1_producer: None,
                src2_loc: None,
                res_loc,
                live_l2_mask: 0,
                l2_accesses: l2_accs,
                dram_accesses: dram_accs,
                op,
            });
        } else {
            let slice_l2 = l2_resident_bytes(dc, 1, m);
            let occ = [L2Range { base: 0, bytes: slice_l2 }];
            let tid_up = pre_tasks.len();
            let plan_u = choose_conv_tiling_with_l2(
                target,
                sh,
                up.chunk_sizing(dc, 0),
                false,
                true,
                &occ,
            )?;
            peak_l2 = peak_l2.max(plan_u.l2_peak);
            let up_res = PortLoc::L2 { base: 0, bytes: slice_l2 };
            let (op_u, dram_ku) = pack_weight_slice_for_conv(
                target,
                sh,
                plan_u,
                up_w,
                None,
                &mut kern_buf,
            )?;
            let (l2_u, dram_u) =
                push_conv_accesses(sh, plan_u, PortLoc::SurfaceIn, up_res, dram_ku);
            pre_tasks.push(PreTask {
                task_id: tid_up,
                engine: Engine::Ne,
                src1_loc: PortLoc::SurfaceIn,
                src1_producer: None,
                src2_loc: None,
                res_loc: up_res,
                live_l2_mask: 0,
                l2_accesses: l2_u,
                dram_accesses: dram_u,
                op: op_u,
            });

            let tid_gelu = pre_tasks.len();
            let plan_g =
                choose_ne_act_tiling_with_l2(target, dc, 1, m, true, false, &occ)?;
            peak_l2 = peak_l2.max(plan_g.l2_peak);
            let lut_off = gelu_lut_off.unwrap();
            let scratch_off = c0 * row_stride;
            let strip_w = plan_g.strip_width();
            let drow = 2 * align_up(m, 8).min(strip_w.max(32));
            let res_sz =
                if plan_g.direct { 512 } else { plan_g.tile_height * dc * drow };
            pre_tasks.push(PreTask {
                task_id: tid_gelu,
                engine: Engine::Ne,
                src1_loc: up_res,
                src1_producer: Some(tid_up),
                src2_loc: None,
                res_loc: PortLoc::Scratch { byte_off: scratch_off },
                live_l2_mask: 0,
                l2_accesses: vec![
                    L2Access {
                        lo: 0,
                        hi: slice_l2,
                        is_write: false,
                        role: L2AccessRole::Src1L2,
                    },
                    L2Access {
                        lo: plan_g.res_stage_base,
                        hi: plan_g.res_stage_base + res_sz,
                        is_write: true,
                        role: L2AccessRole::ResStage,
                    },
                ],
                dram_accesses: vec![
                    DramAccess {
                        resource: DramResource::Kernel,
                        lo: lut_off,
                        hi: lut_off + LUT_TABLE_BYTES,
                        is_write: false,
                        port: DramPort::Lut,
                    },
                    DramAccess {
                        resource: DramResource::Scratch,
                        lo: scratch_off,
                        hi: scratch_off + dc * row_stride,
                        is_write: true,
                        port: DramPort::ResDma,
                    },
                ],
                op: PreTaskOp::NeLut {
                    c: dc,
                    h: 1,
                    w: m,
                    plan: plan_g,
                    lut_kern_off: lut_off,
                },
            });
        }
        c0 += dc;
    }

    let mut c0_d = 0usize;
    for &dc in &down_slices {
        let tid_down = pre_tasks.len();
        let sh = Conv1x1Shape { h: 1, w: m, cin: mid_c, cout: dc };
        let down_w = down.slice_rows(c0_d, dc, mid_c);
        let plan_d = choose_conv_tiling_with_l2(
            target,
            sh,
            down.chunk_sizing(dc, 0),
            false,
            false,
            &[],
        )?;
        peak_l2 = peak_l2.max(plan_d.l2_peak);
        let src_loc = PortLoc::Scratch { byte_off: 0 };
        let res_loc = PortLoc::SurfaceOut { byte_off: c0_d * row_stride };
        let (op_d, dram_kd) = pack_weight_slice_for_conv(
            target,
            sh,
            plan_d,
            down_w,
            None,
            &mut kern_buf,
        )?;
        let (l2_d, dram_d) = push_conv_accesses(sh, plan_d, src_loc, res_loc, dram_kd);
        pre_tasks.push(PreTask {
            task_id: tid_down,
            engine: Engine::Ne,
            src1_loc: src_loc,
            src1_producer: None,
            src2_loc: None,
            res_loc,
            live_l2_mask: 0,
            l2_accesses: l2_d,
            dram_accesses: dram_d,
            op: op_d,
        });
        c0_d += dc;
    }

    finalize_subgraph(
        target,
        m,
        in_c,
        mid_c,
        out_c,
        quant,
        scratch_bytes,
        peak_l2,
        &kern_buf,
        pre_tasks,
    )
}

#[cfg(test)]
#[path = "../tests/unit/ane_hwx.rs"]
mod tests;
