//! RoPE, KV-cache updates, and scaled dot-product attention.

use anyhow::{Result, ensure};

use crate::kernels::{MROPE_SECTION, Pos, Rope, kv_nvfp4h, u32_bytes};
use crate::metal::{ComputePass, GpuBuffer, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

#[cfg(target_os = "linux")]
type BufferBinding<'a> = (&'a crate::metal::GpuBuffer, usize);

/// Whether the ordered shared-max split-K attention merge kernel is enabled
/// (default ON; opt-out via `LILY_ATTN_MERGE_OPT=0` for A/B debugging on NAX
/// GPUs where `bfloat_kernels(ctx)` is true; non-NAX GPUs always use the
/// ordered `_bits` path).
#[cfg(target_os = "linux")]
fn attn_merge_opt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_ATTN_MERGE_OPT").ok().as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Whether 256-dim split-K combine uses the 64-thread vectorized `F32x4`
/// kernel (`sdpa_decode_combine_256*`). Default (`auto`) selects `vec4_64`
/// for `nq > 128` (`m >= 9` on 16-head models, 1.28-1.49x over legacy on
/// 80-core M5 Ultra) and 256-thread `sdpa_decode_combine*` for `nq <= 128`
/// (`m = 1..=8`, 1.10-1.37x over legacy). Set `LILY_ATTN_MERGE_VEC4=1` to
/// force `vec4_64` or `0` to disable it.
#[cfg(target_os = "linux")]
fn attn_merge_use_vec4(nq: usize) -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| {
        match std::env::var("LILY_ATTN_MERGE_VEC4").ok().as_deref() {
            Some("1" | "true" | "on" | "yes") => Some(true),
            Some("0" | "false" | "off" | "no") => Some(false),
            _ => None,
        }
    }) {
        Some(forced) => forced,
        None => nq > 128,
    }
}

#[derive(Clone, Copy)]
enum DecodeCombine<'a> {
    Plain,
    Bf16Gate(&'a Tensor),
    F32Gate(&'a Tensor),
}

/// Dispatches the split-K decode/verify combine stage (ordered shared-max,
/// strictly ascending split accumulation, vectorized `F32x4` for `D == 256`
/// when buffers are 4-byte aligned, or legacy serial scan when
/// `LILY_ATTN_MERGE_OPT=0`).
#[allow(clippy::too_many_arguments)]
fn dispatch_sdpa_decode_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    partials: &Tensor,
    stats: &Tensor,
    out: &Tensor,
    combine: DecodeCombine<'_>,
    nq: usize,
    d: usize,
    splits: usize,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    let (name, tg_x) = {
        let opt = attn_merge_opt_enabled();
        let vec4_ok = opt
            && attn_merge_use_vec4(nq)
            && d == 256
            && out.binding().1.is_multiple_of(4)
            && match combine {
                DecodeCombine::Plain => true,
                DecodeCombine::Bf16Gate(g) | DecodeCombine::F32Gate(g) => {
                    g.binding().1.is_multiple_of(4)
                }
            };
        if vec4_ok {
            let k = match combine {
                DecodeCombine::Plain => {
                    bits(ctx, "sdpa_decode_combine_256", "sdpa_decode_combine_256_bits")
                }
                DecodeCombine::Bf16Gate(_) => bits(
                    ctx,
                    "sdpa_decode_combine_256_bf16_gate",
                    "sdpa_decode_combine_256_bf16_gate_bits",
                ),
                DecodeCombine::F32Gate(_) => bits(
                    ctx,
                    "sdpa_decode_combine_256_gate",
                    "sdpa_decode_combine_256_gate_bits",
                ),
            };
            (k, 64usize)
        } else if !opt && bfloat_kernels(ctx) {
            let k = match combine {
                DecodeCombine::Plain => "sdpa_decode_combine_legacy",
                DecodeCombine::Bf16Gate(_) => "sdpa_decode_combine_bf16_gate_legacy",
                DecodeCombine::F32Gate(_) => "sdpa_decode_combine_gate_legacy",
            };
            (k, 256usize)
        } else {
            let k = match combine {
                DecodeCombine::Plain => {
                    bits(ctx, "sdpa_decode_combine", "sdpa_decode_combine_bits")
                }
                DecodeCombine::Bf16Gate(_) => bits(
                    ctx,
                    "sdpa_decode_combine_bf16_gate",
                    "sdpa_decode_combine_bf16_gate_bits",
                ),
                DecodeCombine::F32Gate(_) => bits(
                    ctx,
                    "sdpa_decode_combine_gate",
                    "sdpa_decode_combine_gate_bits",
                ),
            };
            (k, 256usize)
        }
    };
    #[cfg(not(target_os = "linux"))]
    let (name, tg_x) = {
        let k = match combine {
            DecodeCombine::Plain => {
                bits(ctx, "sdpa_decode_combine", "sdpa_decode_combine_bits")
            }
            DecodeCombine::Bf16Gate(_) => bits(
                ctx,
                "sdpa_decode_combine_bf16_gate",
                "sdpa_decode_combine_bf16_gate_bits",
            ),
            DecodeCombine::F32Gate(_) => {
                bits(ctx, "sdpa_decode_combine_gate", "sdpa_decode_combine_gate_bits")
            }
        };
        (k, 256usize)
    };
    let stage2 = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let grid = Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (tg_x, 1, 1) };
    match combine {
        DecodeCombine::Plain => pass.dispatch_at(
            &stage2,
            &[partials.binding(), stats.binding(), out.binding()],
            &[&u32_bytes(d), &u32_bytes(splits)],
            grid,
        ),
        DecodeCombine::Bf16Gate(g) | DecodeCombine::F32Gate(g) => pass.dispatch_at(
            &stage2,
            &[partials.binding(), stats.binding(), g.binding(), out.binding()],
            &[&u32_bytes(d), &u32_bytes(splits)],
            grid,
        ),
    }
}

/// Fused producer-side attention output gate (`sigmoid_mul_bf16(gate, attn_o)`)
/// and Splash-rule dynamic INT8 `MatB_i8` activation quantization with SoA F32
/// `(sx_b, qs_b)` row sums into `scratch`.
///
/// Bit-identical to `sigmoid_mul_bf16(gate, attn_o, attn_gated)` followed by
/// `quant::quant_bf16_to_i8_g32_b_qs(attn_gated, scratch)`, eliminating the
/// intermediate BF16 round-trip, standalone quantize dispatch, and cross-die
/// barrier before `o_proj` (`gemm_q{4,8}_nt_nax_i8_m128`).
#[cfg(target_os = "linux")]
pub fn attn_gate_mul_to_i8_g32_b_qs<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    attn_o: &Tensor,
    scratch: &'a Tensor,
    m: usize,
    k: usize,
) -> Result<(BufferBinding<'a>, BufferBinding<'a>, BufferBinding<'a>)> {
    ensure!(ctx.shader_int8(), "attn_gate_mul_to_i8_g32_b_qs requires shaderInt8");
    ensure!(
        gate.dtype() == DType::BF16 && attn_o.dtype() == DType::BF16,
        "attn_gate_mul_to_i8_g32_b_qs expects BF16 gate and attn_o"
    );
    ensure!(
        m > 0 && k > 0 && k.is_multiple_of(32),
        "attn_gate_mul_to_i8_g32_b_qs requires m > 0 and k % 32 == 0 (got {m}x{k})"
    );
    ensure!(
        gate.numel() == m * k && attn_o.numel() == m * k,
        "attn_gate_mul_to_i8_g32_b_qs shape mismatch: gate={} attn_o={} expected {}",
        gate.numel(),
        attn_o.numel(),
        m * k
    );
    ensure!(
        gate.binding().1.is_multiple_of(4)
            && attn_o.binding().1.is_multiple_of(4)
            && scratch.binding().1.is_multiple_of(4),
        "attn_gate_mul_to_i8_g32_b_qs requires 4-byte aligned gate, attn_o, and scratch"
    );
    let (aq_b, sx_b, qs_b) = crate::kernels::quant::i8_b_qs_bindings(scratch, m, k)?;
    let pipe =
        ctx.pipeline("attn_gate_mul_to_i8_g32_b_qs", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipe,
        &[gate.binding(), attn_o.binding(), aq_b, sx_b, qs_b],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (k / 32, m.div_ceil(16), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    Ok((aq_b, sx_b, qs_b))
}

/// Group-64 variant of [`attn_gate_mul_to_i8_g32_b_qs`] for affine weights with
/// `GS >= 64`: bit-identical to `sigmoid_mul_bf16(gate, attn_o, attn_gated)`
/// followed by `quant::quant_bf16_to_i8_g64_b_qs(attn_gated, scratch)`, feeding
/// `gemm_q{4,8}_nt_nax_i8_g64_m128` via `quant::gemm_quant_i8_sets_prequantized`.
#[cfg(target_os = "linux")]
pub fn attn_gate_mul_to_i8_g64_b_qs<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    attn_o: &Tensor,
    scratch: &'a Tensor,
    m: usize,
    k: usize,
) -> Result<(BufferBinding<'a>, BufferBinding<'a>, BufferBinding<'a>)> {
    ensure!(ctx.shader_int8(), "attn_gate_mul_to_i8_g64_b_qs requires shaderInt8");
    ensure!(
        gate.dtype() == DType::BF16 && attn_o.dtype() == DType::BF16,
        "attn_gate_mul_to_i8_g64_b_qs expects BF16 gate and attn_o"
    );
    ensure!(
        m > 0 && k > 0 && k.is_multiple_of(64),
        "attn_gate_mul_to_i8_g64_b_qs requires m > 0 and k % 64 == 0 (got {m}x{k})"
    );
    ensure!(
        gate.numel() == m * k && attn_o.numel() == m * k,
        "attn_gate_mul_to_i8_g64_b_qs shape mismatch: gate={} attn_o={} expected {}",
        gate.numel(),
        attn_o.numel(),
        m * k
    );
    ensure!(
        gate.binding().1.is_multiple_of(4)
            && attn_o.binding().1.is_multiple_of(4)
            && scratch.binding().1.is_multiple_of(4),
        "attn_gate_mul_to_i8_g64_b_qs requires 4-byte aligned gate, attn_o, and scratch"
    );
    let (aq_b, sx_b, qs_b) =
        crate::kernels::quant::i8_b_qs_g64_bindings(scratch, m, k)?;
    let pipe =
        ctx.pipeline("attn_gate_mul_to_i8_g64_b_qs", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipe,
        &[gate.binding(), attn_o.binding(), aq_b, sx_b, qs_b],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (k / 64, m.div_ceil(16), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    Ok((aq_b, sx_b, qs_b))
}

/// Hard kernel limit; checkpoint and CLI limits may be lower.
pub const MAX_SEQ: usize = 262144;

/// Attention Metal source shared with compile tests.
pub const SOURCE: &str = "";

// Head dimension compiled into the tensor-ops kernel.
const FA_D: usize = 256;

// Maximum score row held by the single-pass decoder.
const DECODE_MONO_MAX_T: usize = 4096;

/// Cache positions per split-K chunk.
pub const SDPA_SPLIT: usize = 256;

/// Context length at which split decode folds four query heads per threadgroup.
pub const GQA_FOLD_MIN_CONTEXT: usize = 8192;

const SDPA_MLX_BLOCKS: usize = 128;
const SDPA_FIXED_BLOCK_CROSSOVER: usize = 32768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SdpaSplitRoute {
    PerHead,
    Gqa,
    FixedBlock,
}

#[allow(clippy::too_many_arguments)]
fn sdpa_split_route(
    len: usize,
    d: usize,
    group: usize,
    nq: usize,
    kvh: usize,
    gqa_fold_min_context: usize,
    fixed_block_min_context: usize,
) -> SdpaSplitRoute {
    let exact_model_shape = d == 256 && group == 8 && nq == kvh * group;
    if len >= fixed_block_min_context && exact_model_shape {
        SdpaSplitRoute::FixedBlock
    } else if len >= gqa_fold_min_context
        && d == 256
        && (1..=8).contains(&group)
        && group.is_multiple_of(4)
        && nq == kvh * group
    {
        SdpaSplitRoute::Gqa
    } else {
        SdpaSplitRoute::PerHead
    }
}

/// Values per q8 scale (llama.cpp's q8_0 block): one half scale per 32
/// consecutive values of a cache row.
pub const KV_Q8_GROUP: usize = 32;

/// Values per affine Q4 group (`q4_gs32`): 32 unsigned 4-bit codes (16 packed
/// bytes, low nibble even dim, high nibble odd dim) plus one f16 scale and one
/// f16 minimum (4 bytes) = 20 bytes per 32 values (`0.625 B/elem`).
pub const KV_Q4_GROUP: usize = 32;

/// Largest finite magnitude representable in binary16 scales and minimums for
/// [`KvFormat::Q4`].
pub const Q4_SCALE_MAX: f32 = 65504.0;

/// Binary16 quiet NaN marker written into both `scale` and `min` of a
/// [`KvFormat::Q4`] group when any input in the group is non-finite.
pub const Q4_NAN_F16: u16 = 0x7E00;

/// Values per NVFP4 scale (Qwen4 QAT KV cache / Splash kv_nvfp4): 16 E2M1 codes
/// (8 packed bytes) and 1 E4M3 scale byte = 9 bytes per 16 consecutive values.
pub const KV_NVFP4_GROUP: usize = 16;

/// E4M3 NaN marker stored as a block's scale byte when any input in the block
/// is non-finite (Inf or NaN).
pub const NVFP4_NAN_SCALE: u8 = 0x7F;

/// Element format of the attention K/V caches (`--kv-cache`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    /// bf16 values, what the model computes.
    Bf16,
    /// Signed bytes with one f16 scale per [`KV_Q8_GROUP`] values (q8_0):
    /// 1.0625 bytes a value instead of 2. The default: the same speed, 40 %
    /// less cache memory, a teacher-forced KL of 2e-3 to 4e-3 against bf16
    /// (docs/architecture.md, "The 8-bit K/V cache").
    #[default]
    Q8,
    /// Affine 4-bit unsigned codes `[0..15]` (two per byte, low nibble even
    /// dim, high nibble odd dim) with one f16 scale and one f16 min per
    /// [`KV_Q4_GROUP`] values (`q4_gs32`): 20 bytes per 32 values (0.625 B/val,
    /// 1.7x smaller than q8, 3.2x smaller than bf16), shared across all
    /// full-attention models using [`KvCache`].
    Q4,
    /// NVFP4 block-16 packed E2M1 values (two per byte, low nibble even dim,
    /// high nibble odd dim) with one E4M3 scale byte per [`KV_NVFP4_GROUP`]
    /// values: 9 bytes per 16 values (0.5625 B/val, ~1.9x smaller than q8,
    /// ~3.6x smaller than bf16), matching Qwen4's native QAT KV format.
    Nvfp4,
    /// [`Self::Nvfp4`] with the key mean taken out, rows Hadamard-rotated,
    /// and the first and newest rows also in bf16
    /// ([`crate::kernels::kv_nvfp4h`]). Qwen4 only.
    Nvfp4H,
}

impl KvFormat {
    /// Bytes one `d`-wide cache row (one token, one KV head) takes.
    pub fn row_bytes(self, d: usize) -> usize {
        match self {
            Self::Bf16 => d * DType::BF16.size(),
            Self::Q8 => d * DType::I8.size() + d / KV_Q8_GROUP * DType::F16.size(),
            Self::Q4 => d / 2 + 2 * (d / KV_Q4_GROUP) * DType::F16.size(),
            Self::Nvfp4 | Self::Nvfp4H => d / 2 + d / KV_NVFP4_GROUP,
        }
    }

    /// Bytes one cache of `heads` K/V heads takes whatever its capacity.
    pub fn fixed_bytes(self, heads: usize) -> usize {
        match self {
            Self::Nvfp4H => kv_nvfp4h::side_bytes(heads),
            Self::Bf16 | Self::Q8 | Self::Q4 | Self::Nvfp4 => 0,
        }
    }

    /// The name `--kv-cache` takes and logs show.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::Nvfp4 => "nvfp4",
            Self::Nvfp4H => "nvfp4h",
        }
    }
}

impl std::str::FromStr for KvFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "q8" => Ok(Self::Q8),
            "q4" => Ok(Self::Q4),
            "nvfp4" => Ok(Self::Nvfp4),
            "nvfp4h" => Ok(Self::Nvfp4H),
            other => {
                anyhow::bail!(
                    "unknown KV cache format {other:?} (bf16, q8, q4, nvfp4, or nvfp4h)"
                )
            }
        }
    }
}

/// CPU reference: converts a finite FP32 value clamped to
/// `[-Q4_SCALE_MAX, Q4_SCALE_MAX]` into signed binary16 RNE bits,
/// canonicalizing `-0.0` to `+0.0`.
pub fn q4_f32_to_f16_rne_signed(x: f32) -> u16 {
    let clamped = x.clamp(-Q4_SCALE_MAX, Q4_SCALE_MAX);
    let bits = half::f16::from_f32(clamped).to_bits();
    if (bits & 0x7FFF) == 0 { 0 } else { bits }
}

/// CPU reference: widens signed binary16 bits to FP32.
pub fn q4_f16_bits_to_f32_signed(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// CPU reference: quantizes one 32-value BF16 block into 16 packed code bytes
/// (dim `2j` low nibble, `2j+1` high nibble) and `[scale_f16_bits, min_f16_bits]`.
/// Matches `q4_common.glsl::q4_quantize_lane` bit-for-bit.
pub fn q4_quantize_block_bf16(
    bits: &[u16; KV_Q4_GROUP],
) -> ([u8; KV_Q4_GROUP / 2], [u16; 2]) {
    if bits.iter().any(|&b| (b & 0x7F80) == 0x7F80) {
        return ([0u8; KV_Q4_GROUP / 2], [Q4_NAN_F16, Q4_NAN_F16]);
    }
    let vals: [f32; KV_Q4_GROUP] = bits.map(|b| f32::from_bits((b as u32) << 16));
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &x in &vals {
        if x < lo {
            lo = x;
        }
        if x > hi {
            hi = x;
        }
    }
    let min_bits = q4_f32_to_f16_rne_signed(lo);
    let min_h = q4_f16_bits_to_f32_signed(min_bits);
    let span = (hi - min_h).max(0.0);
    let step = (span / 15.0).min(Q4_SCALE_MAX);
    let scale_bits = q4_f32_to_f16_rne_signed(step);
    let scale_h = q4_f16_bits_to_f32_signed(scale_bits);
    let inv = if scale_h != 0.0 { 1.0 / scale_h } else { 0.0 };
    let mut packed = [0u8; KV_Q4_GROUP / 2];
    for j in 0..(KV_Q4_GROUP / 2) {
        let c0 = ((vals[2 * j] - min_h) * inv).round_ties_even().clamp(0.0, 15.0) as u8;
        let c1 =
            ((vals[2 * j + 1] - min_h) * inv).round_ties_even().clamp(0.0, 15.0) as u8;
        packed[j] = c0 | (c1 << 4);
    }
    (packed, [scale_bits, min_bits])
}

/// CPU reference: dequantizes one affine Q4 block into 32 FP32 values.
pub fn q4_dequantize_block_f32(
    codes: &[u8; KV_Q4_GROUP / 2],
    params: [u16; 2],
) -> [f32; KV_Q4_GROUP] {
    if (params[0] & 0x7FFF) > 0x7C00 {
        return [f32::from_bits(0x7FC0_0000); KV_Q4_GROUP];
    }
    let scale = q4_f16_bits_to_f32_signed(params[0]);
    let min = q4_f16_bits_to_f32_signed(params[1]);
    let mut out = [0.0f32; KV_Q4_GROUP];
    for j in 0..(KV_Q4_GROUP / 2) {
        out[2 * j] = ((codes[j] & 0xF) as f32).mul_add(scale, min);
        out[2 * j + 1] = ((codes[j] >> 4) as f32).mul_add(scale, min);
    }
    out
}

/// CPU reference: dequantizes one affine Q4 block into 32 BF16 bit patterns.
pub fn q4_dequantize_block_bf16(
    codes: &[u8; KV_Q4_GROUP / 2],
    params: [u16; 2],
) -> [u16; KV_Q4_GROUP] {
    if (params[0] & 0x7FFF) > 0x7C00 {
        return [0x7FC0u16; KV_Q4_GROUP];
    }
    q4_dequantize_block_f32(codes, params).map(|v| half::bf16::from_f32(v).to_bits())
}

/// CPU reference: computes the E4M3 scale rounded-to-nearest-even from a block's
/// maximum magnitude `amax`. Returns `(scale_f32, e4m3_byte)`.
pub fn nvfp4_f32_to_e4m3_rne(amax: f32) -> (f32, u8) {
    let y = (amax * (1.0 / 6.0)).clamp(2f32.powi(-9), 448.0);
    let exponent = (y.to_bits() >> 23).max(121) - 3;
    let quantum = f32::from_bits(exponent << 23);
    let inverse = f32::from_bits((254 - exponent) << 23);
    let scale = (y * inverse).round_ties_even() * quantum;
    let u = scale.to_bits();
    let byte = if u < (121u32 << 23) {
        (scale * 512.0).round_ties_even() as u8
    } else {
        let e = ((u >> 23) - 120) as u8;
        let m = ((u >> 20) & 7) as u8;
        (e << 3) | m
    };
    (scale, byte)
}

/// CPU reference: decodes an unsigned E4M3 scale byte to FP32; `0x7F` maps to NaN.
pub fn nvfp4_e4m3_to_f32(byte: u8) -> f32 {
    let b = byte & 0x7F;
    if b == NVFP4_NAN_SCALE {
        return f32::from_bits(0x7FC0_0000);
    }
    let e = (b >> 3) as u32;
    let m = (b & 7) as u32;
    if e == 0 {
        (m as f32) * 2f32.powi(-9)
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    }
}

/// CPU reference: encodes a single BF16 value (as raw bits) to its 4-bit E2M1
/// code at `scale`, using round-to-nearest-even at midpoints
/// `{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}`.
pub fn nvfp4_encode_code(bf16_bits: u16, scale: f32) -> u8 {
    let mag = f32::from_bits((bf16_bits as u32) << 16).abs();
    const MIDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
    let mut code = 0u8;
    for (m, &mid) in MIDS.iter().enumerate() {
        let threshold = mid * scale;
        let gt = if m % 2 == 1 { mag >= threshold } else { mag > threshold };
        code += u8::from(gt);
    }
    if code != 0 && (bf16_bits & 0x8000) != 0 { code | 8 } else { code }
}

/// CPU reference: decodes a 4-bit E2M1 code at `scale`.
pub fn nvfp4_decode_code(code: u8, scale: f32) -> f32 {
    const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = MAGS[(code & 7) as usize];
    let val = if (code & 8) != 0 { -mag } else { mag };
    val * scale
}

/// CPU reference: quantizes one 16-value BF16 block into 8 packed code bytes
/// (dim `2j` low nibble, `2j+1` high nibble) and 1 E4M3 scale byte.
pub fn nvfp4_quantize_block_bf16(
    bits: &[u16; KV_NVFP4_GROUP],
) -> ([u8; KV_NVFP4_GROUP / 2], u8) {
    let mut amax = 0.0f32;
    let mut nonfinite = false;
    for &b in bits {
        if (b & 0x7F80) == 0x7F80 {
            nonfinite = true;
        } else {
            let v = f32::from_bits((b as u32) << 16).abs();
            if v > amax {
                amax = v;
            }
        }
    }
    let (scale, scale_byte) = if nonfinite {
        (f32::from_bits(0x7FC0_0000), NVFP4_NAN_SCALE)
    } else {
        nvfp4_f32_to_e4m3_rne(amax)
    };
    let mut packed = [0u8; KV_NVFP4_GROUP / 2];
    for j in 0..(KV_NVFP4_GROUP / 2) {
        let lo = if nonfinite { 0 } else { nvfp4_encode_code(bits[2 * j], scale) };
        let hi = if nonfinite { 0 } else { nvfp4_encode_code(bits[2 * j + 1], scale) };
        packed[j] = lo | (hi << 4);
    }
    (packed, scale_byte)
}

/// CPU reference: dequantizes one NVFP4 block into 16 FP32 values.
pub fn nvfp4_dequantize_block_f32(
    codes: &[u8; KV_NVFP4_GROUP / 2],
    scale_byte: u8,
) -> [f32; KV_NVFP4_GROUP] {
    if (scale_byte & 0x7F) == NVFP4_NAN_SCALE {
        return [f32::from_bits(0x7FC0_0000); KV_NVFP4_GROUP];
    }
    let scale = nvfp4_e4m3_to_f32(scale_byte);
    let mut out = [0.0f32; KV_NVFP4_GROUP];
    for j in 0..(KV_NVFP4_GROUP / 2) {
        out[2 * j] = nvfp4_decode_code(codes[j] & 0xF, scale);
        out[2 * j + 1] = nvfp4_decode_code(codes[j] >> 4, scale);
    }
    out
}

/// CPU reference: dequantizes one NVFP4 block into 16 BF16 bit patterns.
pub fn nvfp4_dequantize_block_bf16(
    codes: &[u8; KV_NVFP4_GROUP / 2],
    scale_byte: u8,
) -> [u16; KV_NVFP4_GROUP] {
    if (scale_byte & 0x7F) == NVFP4_NAN_SCALE {
        return [0x7FC0u16; KV_NVFP4_GROUP];
    }
    let vals = nvfp4_dequantize_block_f32(codes, scale_byte);
    vals.map(|v| half::bf16::from_f32(v).to_bits())
}

/// One attention K or V cache, `[KVH, capacity, D]`: bf16 values, or int8
/// values with their `[KVH, capacity, D / 32]` f16 scales ([`KvFormat::Q8`]).
#[derive(Clone)]
pub struct KvCache {
    pub values: Tensor,
    pub scales: Option<Tensor>,
    /// The side store of [`KvFormat::Nvfp4H`].
    pub side: Option<Box<Tensor>>,
}

impl KvCache {
    pub fn zeros(
        ctx: &MetalContext,
        format: KvFormat,
        heads: usize,
        capacity: usize,
        d: usize,
    ) -> Result<Self> {
        Ok(match format {
            KvFormat::Bf16 => Self {
                values: Tensor::zeros(ctx, &[heads, capacity, d], DType::BF16)?,
                scales: None,
                side: None,
            },
            KvFormat::Q8 => {
                ensure!(
                    d.is_multiple_of(KV_Q8_GROUP),
                    "a q8 cache needs a head dim divisible by {KV_Q8_GROUP}, not {d}"
                );
                Self {
                    values: Tensor::zeros(ctx, &[heads, capacity, d], DType::I8)?,
                    scales: Some(Tensor::zeros(
                        ctx,
                        &[heads, capacity, d / KV_Q8_GROUP],
                        DType::F16,
                    )?),
                    side: None,
                }
            }
            KvFormat::Q4 => {
                ensure!(
                    d.is_multiple_of(KV_Q4_GROUP),
                    "a q4 cache needs a head dim divisible by {KV_Q4_GROUP}, not {d}"
                );
                Self {
                    values: Tensor::zeros(ctx, &[heads, capacity, d / 2], DType::I8)?,
                    scales: Some(Tensor::zeros(
                        ctx,
                        &[heads, capacity, 2 * (d / KV_Q4_GROUP)],
                        DType::F16,
                    )?),
                    side: None,
                }
            }
            KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
                ensure!(
                    d.is_multiple_of(KV_NVFP4_GROUP),
                    "an nvfp4 cache needs a head dim divisible by {KV_NVFP4_GROUP}, not {d}"
                );
                Self {
                    values: Tensor::zeros(ctx, &[heads, capacity, d / 2], DType::I8)?,
                    scales: Some(Tensor::zeros(
                        ctx,
                        &[heads, capacity, d / KV_NVFP4_GROUP],
                        DType::I8,
                    )?),
                    side: (format == KvFormat::Nvfp4H)
                        .then(|| kv_nvfp4h::side_zeros(ctx, heads, d).map(Box::new))
                        .transpose()?,
                }
            }
        })
    }

    /// Makes this the K cache of keys with RoPE over `rot` dims, which the
    /// key mean of [`KvFormat::Nvfp4H`] needs. The other formats ignore it.
    pub fn for_keys(self, rot: usize, theta: f32) -> Result<Self> {
        if let Some(side) = &self.side {
            kv_nvfp4h::side_set_rope(side, rot, theta)?;
        }
        Ok(self)
    }

    /// The tensors holding the cache, values first.
    pub fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        std::iter::once(&self.values)
            .chain(self.scales.as_ref())
            .chain(self.side.as_deref())
    }

    pub fn bytes(&self) -> usize {
        self.tensors().map(Tensor::byte_len).sum()
    }

    /// The borrowed form the kernels take.
    pub fn kv(&self) -> Kv<'_> {
        Kv {
            values: &self.values,
            scales: self.scales.as_ref(),
            side: self.side.as_deref(),
        }
    }
}

/// A K or V cache as the kernels take it: a bf16 tensor converts into one
/// (`&Tensor` callers stay as they were), a [`KvCache`] through
/// [`KvCache::kv`].
#[derive(Clone, Copy)]
pub struct Kv<'t> {
    pub values: &'t Tensor,
    pub scales: Option<&'t Tensor>,
    pub side: Option<&'t Tensor>,
}

impl<'t> From<&'t Tensor> for Kv<'t> {
    fn from(values: &'t Tensor) -> Self {
        Self { values, scales: None, side: None }
    }
}

impl<'t> From<&'t KvCache> for Kv<'t> {
    fn from(cache: &'t KvCache) -> Self {
        cache.kv()
    }
}

impl<'t> Kv<'t> {
    /// `(KVH, capacity, D)` (logical head dim `D`, including packed Q4/NVFP4 caches).
    pub fn shape(&self) -> (usize, usize, usize) {
        let s = self.values.shape();
        let is_packed4 = self.values.dtype() == DType::I8
            && self.scales.is_some_and(|sc| {
                sc.dtype() == DType::I8
                    || (sc.dtype() == DType::F16
                        && sc.shape().len() == 3
                        && s[2] == sc.shape()[2] * 8)
            });
        (s[0], s[1], if is_packed4 { s[2] * 2 } else { s[2] })
    }

    /// The format, after checking the tensors are a well-formed cache of it:
    /// every kernel taking a cache calls this, so q8/q4/nvfp4 bytes are never
    /// read as bf16 or the other way round.
    pub fn format(&self) -> Result<KvFormat> {
        ensure!(self.values.shape().len() == 3, "a K/V cache is [KVH, capacity, D]");
        let s = self.values.shape();
        let (heads, capacity, cols) = (s[0], s[1], s[2]);
        ensure!(
            self.side.is_none()
                || self.scales.is_some_and(|scales| scales.dtype() == DType::I8),
            "a side store on a cache that is not nvfp4h"
        );
        match (self.values.dtype(), self.scales) {
            (DType::BF16, None) => Ok(KvFormat::Bf16),
            (DType::I8, Some(scales)) if scales.dtype() == DType::F16 => {
                if cols > 0
                    && cols.is_multiple_of(KV_Q8_GROUP)
                    && scales.shape() == [heads, capacity, cols / KV_Q8_GROUP]
                {
                    Ok(KvFormat::Q8)
                } else {
                    let d = cols * 2;
                    ensure!(
                        d > 0
                            && d.is_multiple_of(KV_Q4_GROUP)
                            && scales.shape()
                                == [heads, capacity, 2 * (d / KV_Q4_GROUP)],
                        "q8/q4 cache scales {:?} {:?} do not match values {:?}",
                        scales.dtype(),
                        scales.shape(),
                        self.values.shape()
                    );
                    Ok(KvFormat::Q4)
                }
            }
            (DType::I8, Some(scales)) if scales.dtype() == DType::I8 => {
                let d = cols * 2;
                ensure!(
                    d.is_multiple_of(KV_NVFP4_GROUP)
                        && scales.shape() == [heads, capacity, d / KV_NVFP4_GROUP],
                    "nvfp4 cache scales {:?} {:?} do not match values {:?}",
                    scales.dtype(),
                    scales.shape(),
                    self.values.shape()
                );
                match self.side {
                    Some(side) => {
                        kv_nvfp4h::check_side(side, heads, d)?;
                        Ok(KvFormat::Nvfp4H)
                    }
                    None => Ok(KvFormat::Nvfp4),
                }
            }
            (dtype, scales) => anyhow::bail!(
                "not a K/V cache: {dtype:?} values with{} scales",
                if scales.is_some() { "" } else { "out" }
            ),
        }
    }

    /// The format both caches share (same shape too).
    pub(crate) fn pair_format(k: &Self, v: &Self) -> Result<KvFormat> {
        let (fk, fv) = (k.format()?, v.format()?);
        ensure!(
            fk == fv && k.shape() == v.shape(),
            "k/v caches of different shape or format"
        );
        Ok(fk)
    }

    pub(crate) fn scales(&self) -> Result<&'t Tensor> {
        self.scales.ok_or_else(|| anyhow::anyhow!("a q8 cache without scales"))
    }

    pub(crate) fn side(&self) -> Result<&'t Tensor> {
        self.side
            .ok_or_else(|| anyhow::anyhow!("an nvfp4h cache without its side store"))
    }

    /// The side stores of a K/V pair as the kernels bind them: none, or both.
    pub(crate) fn side_bindings<'k>(
        k: &Kv<'k>,
        v: &Kv<'k>,
    ) -> impl Iterator<Item = (&'k GpuBuffer, usize)> {
        [k.side, v.side].into_iter().flatten().map(Tensor::binding)
    }
}

/// Scratch rows [`sdpa_decode_split64`] needs for its splits up to
/// `capacity_tokens` (at least [`sdpa_split_scratch_splits`]'s, which
/// covers its fallback).
pub fn sdpa_split64_scratch_splits(capacity_tokens: usize) -> usize {
    capacity_tokens
        .min(GQA_FOLD_MIN_CONTEXT)
        .div_ceil(SDPA_SPLIT64)
        .max(sdpa_split_scratch_splits(capacity_tokens))
}

/// Scratch rows required for a context capacity.
pub fn sdpa_split_scratch_splits(capacity_tokens: usize) -> usize {
    capacity_tokens
        .min(SDPA_FIXED_BLOCK_CROSSOVER)
        .div_ceil(SDPA_SPLIT)
        .max(
            usize::from(capacity_tokens >= SDPA_FIXED_BLOCK_CROSSOVER)
                * SDPA_MLX_BLOCKS,
        )
        .max(1)
}

/// In-place partial NeoX RoPE over `[M, heads, D]`; token `m` is sequence
/// index `base_pos + m` (decode is the M=1 case) and rotates at the position
/// `rope` derives from it: the index plus a delta (the scalar kernel, text
/// and generated tokens), or its own 3-axis position under the interleaved
/// M-RoPE (the `_mrope` variant, prefill rows of a prompt with an image).
#[allow(clippy::too_many_arguments)]
pub fn rope_neox<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    heads: usize,
    rot: usize,
    base_pos: impl Into<Pos<'t>>,
    theta: f32,
    rope: Rope<'_>,
) -> Result<()> {
    let base_pos = base_pos.into();
    let d = *x.shape().last().ok_or_else(|| anyhow::anyhow!("rope on 0-d tensor"))?;
    ensure!(x.numel().is_multiple_of(heads * d), "x not a multiple of heads*D");
    let m = x.numel() / (heads * d);
    ensure!(rot.is_multiple_of(2) && rot <= d, "rotary dim {rot} invalid for D {d}");
    let pairs = heads * rot / 2;
    let grid =
        Grid::Threads { grid: (pairs, m, 1), threadgroup: (256.min(pairs), 1, 1) };
    match rope {
        Rope::Delta(delta) => {
            let delta = Rope::delta_i32(delta)?.to_ne_bytes();
            let pipeline = ctx.pipeline("rope_neox_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[x.binding()],
                &[
                    Param::U32(d as u32),
                    Param::U32(rot as u32),
                    base_pos.param(),
                    Param::F32(theta),
                    Param::U32((heads * d) as u32),
                    Param::Bytes(&delta),
                ],
                grid,
            )
        }
        Rope::Rows { positions, base } => {
            let pos_base =
                Rope::check_rows(positions, base, base_pos.min, base_pos.max, m)?;
            let pipeline =
                ctx.pipeline("rope_neox_mrope_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[x.binding(), positions.binding()],
                &[
                    Param::U32(d as u32),
                    Param::U32(rot as u32),
                    base_pos.param(),
                    Param::F32(theta),
                    Param::U32((heads * d) as u32),
                    Param::U32(pos_base as u32),
                    Param::U32((3 * MROPE_SECTION[1]) as u32),
                    Param::U32((3 * MROPE_SECTION[2]) as u32),
                ],
                grid,
            )
        }
    }
}

/// In-place partial traditional (adjacent-pair) RoPE over `[m, heads, D]`.
/// Token `r` rotates at position `base_pos + r`, pairing `(2 * j, 2 * j + 1)`
/// for `j in 0..rot / 2`.
#[allow(clippy::too_many_arguments)]
pub fn rope_traditional(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    heads: usize,
    rot: usize,
    base_pos: usize,
    theta: f32,
) -> Result<()> {
    ensure!(x.dtype() == DType::BF16, "rope_traditional expects BF16");
    ensure!(heads > 0, "rope_traditional expects heads > 0");
    let d = *x.shape().last().ok_or_else(|| anyhow::anyhow!("rope on 0-d tensor"))?;
    ensure!(
        d > 0 && x.numel().is_multiple_of(heads * d),
        "x not a multiple of heads*D"
    );
    let m = x.numel() / (heads * d);
    ensure!(m > 0, "rope_traditional expects non-empty x");
    ensure!(rot.is_multiple_of(2) && rot <= d, "rotary dim {rot} invalid for D {d}");
    if rot == 0 {
        return Ok(());
    }
    let pairs = heads * rot / 2;
    let grid =
        Grid::Threads { grid: (pairs, m, 1), threadgroup: (256.min(pairs), 1, 1) };
    let pipeline = ctx.pipeline("rope_traditional_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[x.binding()],
        &[
            Param::U32(d as u32),
            Param::U32(rot as u32),
            Param::U32(base_pos as u32),
            Param::F32(theta),
            Param::U32((heads * d) as u32),
        ],
        grid,
    )
}

/// Splits Qwen3.5's per-head-interleaved q_proj output (`[H, 2D]`, each head
/// `[q | gate]`) into `q` and `gate` (`[H, D]` each).
pub fn split_q_gate(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    q: &Tensor,
    gate: &Tensor,
) -> Result<()> {
    let n = q.numel();
    ensure!(gate.numel() == n && qg.numel() == 2 * n, "split_q_gate size mismatch");
    let d = *q.shape().last().ok_or_else(|| anyhow::anyhow!("0-d q"))?;
    let pipeline = ctx.pipeline("split_q_gate_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[qg.binding(), q.binding(), gate.binding()],
        &[&u32_bytes(d)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// Appends M tokens' per-head bf16 rows (`[M, KVH, D]`) into `cache`
/// (`[KVH, max_seq, D]`) at positions `base_pos..base_pos + M`, quantized
/// when the cache is q8.
pub fn scatter_kv<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: impl Into<Kv<'c>>,
    rows: &Tensor,
    base_pos: impl Into<Pos<'t>>,
) -> Result<()> {
    let base_pos = base_pos.into();
    let cache = cache.into();
    let format = cache.format()?;
    let (kvh, max_seq, d) = cache.shape();
    ensure!(rows.dtype() == DType::BF16, "K/V rows must be BF16");
    ensure!(
        rows.numel().is_multiple_of(kvh * d),
        "rows numel {} not [M, KVH, D]",
        rows.numel()
    );
    let m = rows.numel() / (kvh * d);
    ensure!(
        base_pos.max + m <= max_seq,
        "positions {}+{m} exceed max_seq {max_seq}",
        base_pos.max
    );
    let params = [
        Param::U32(d as u32),
        Param::U32(max_seq as u32),
        base_pos.param(),
        Param::U32(kvh as u32),
    ];
    let grid = Grid::Threads { grid: (m * kvh * d, 1, 1), threadgroup: (256, 1, 1) };
    match format {
        KvFormat::Bf16 => {
            let name = bits(ctx, "scatter_kv_bf16", "scatter_kv_bf16_bits");
            let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.values.binding(), rows.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Q8 => {
            let pipeline = ctx.pipeline("scatter_kv_q8", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.values.binding(), cache.scales()?.binding(), rows.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Q4 => {
            let pipeline = ctx.pipeline("scatter_kv_q4", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.values.binding(), cache.scales()?.binding(), rows.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Nvfp4 => {
            let pipeline =
                ctx.pipeline("scatter_kv_nvfp4", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.values.binding(), cache.scales()?.binding(), rows.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Nvfp4H => kv_nvfp4h::scatter(ctx, pass, cache, rows, base_pos),
    }
}

/// Decode-step Q prep: RMSNorm, the q/gate split and RoPE at rotary position
/// `pos + rope_delta` (`pos` is the sequence index).
#[allow(clippy::too_many_arguments)]
pub fn q_norm_rope_split_decode(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    w: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    let delta = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let d = *q.shape().last().ok_or_else(|| anyhow::anyhow!("0-d q"))?;
    let heads = q.numel() / d;
    ensure!(d == 256, "decode fused Q prep requires D=256");
    ensure!(rot <= d && rot.is_multiple_of(2), "bad rotary dim {rot}");
    ensure!(qg.numel() == 2 * q.numel(), "qg size mismatch");
    ensure!(gate.numel() == q.numel(), "gate size mismatch");
    ensure!(w.numel() == d, "Q norm weight size mismatch");
    for tensor in [qg, w, q, gate] {
        ensure!(tensor.dtype() == DType::BF16, "fused Q prep requires BF16");
    }
    let pipeline =
        ctx.pipeline("q_norm_rope_split_decode_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[qg.binding(), w.binding(), q.binding(), gate.binding()],
        &[
            &u32_bytes(d),
            &u32_bytes(rot),
            &u32_bytes(pos),
            &theta.to_ne_bytes(),
            &eps.to_ne_bytes(),
            &delta,
        ],
        Grid::Threadgroups { groups: (heads, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Decode-step K prep: RMSNorm, RoPE at rotary position `pos + rope_delta`
/// and the scatter into cache slot `pos` (the sequence index).
#[allow(clippy::too_many_arguments)]
pub fn k_norm_rope_scatter_decode<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k: &Tensor,
    w: &Tensor,
    cache: impl Into<Kv<'c>>,
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    let delta = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let cache = cache.into();
    let format = cache.format()?;
    let (heads, max_seq, d) = cache.shape();
    ensure!(d == 256, "decode fused K prep requires D=256");
    ensure!(rot <= d && rot.is_multiple_of(2), "bad rotary dim {rot}");
    ensure!(k.numel() == heads * d, "K row size mismatch");
    ensure!(w.numel() == d, "K norm weight size mismatch");
    ensure!(pos < max_seq, "position {pos} exceeds cache {max_seq}");
    for tensor in [k, w] {
        ensure!(tensor.dtype() == DType::BF16, "fused K prep requires BF16");
    }
    let params: [&[u8]; 7] = [
        &u32_bytes(d),
        &u32_bytes(rot),
        &u32_bytes(pos),
        &theta.to_ne_bytes(),
        &eps.to_ne_bytes(),
        &u32_bytes(max_seq),
        &delta,
    ];
    let grid = Grid::Threadgroups { groups: (heads, 1, 1), threadgroup: (256, 1, 1) };
    match format {
        KvFormat::Bf16 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_bf16",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &pipeline,
                &[k.binding(), w.binding(), cache.values.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Q8 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_q8",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Q4 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_q4",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Nvfp4 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_nvfp4",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Nvfp4H => kv_nvfp4h::k_norm_rope_scatter(
            ctx,
            pass,
            k,
            w,
            cache,
            rot,
            pos.into(),
            theta,
            eps,
            Rope::delta_i32(rope_delta)?,
        ),
    }
}

/// Multi-row Q prep on Vulkan: splits `qg` (`[M, NQ, 2*D]`) into `q` and
/// `gate` (`[M, NQ, D]`), RMSNorms `q`, and applies NeoX RoPE at
/// `pos + row + rope_delta` in a single dispatch (`groups = (NQ, M, 1)`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn q_norm_rope_split_rows<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    w: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    rot: usize,
    pos: impl Into<Pos<'t>>,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    let pos = pos.into();
    let delta = Rope::delta_i32(rope_delta)?;
    ensure!(q.shape().len() == 3, "q must be [M, NQ, D]");
    let (m, heads, d) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    ensure!(d == 256, "fused Q prep requires D=256");
    ensure!(m > 0 && m <= 65535, "row count {m} exceeds grid.y limit");
    ensure!(rot <= d && rot.is_multiple_of(2), "bad rotary dim {rot}");
    ensure!(qg.numel() == 2 * q.numel(), "qg size mismatch");
    ensure!(gate.numel() == q.numel(), "gate size mismatch");
    ensure!(w.numel() == d, "Q norm weight size mismatch");
    for tensor in [qg, w, q, gate] {
        ensure!(tensor.dtype() == DType::BF16, "fused Q prep requires BF16");
    }
    let pipeline =
        ctx.pipeline("q_norm_rope_split_decode_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[qg.binding(), w.binding(), q.binding(), gate.binding()],
        &[
            Param::U32(d as u32),
            Param::U32(rot as u32),
            pos.param(),
            Param::F32(theta),
            Param::F32(eps),
            Param::U32(delta as u32),
        ],
        Grid::Threadgroups { groups: (heads, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Multi-row K prep on Vulkan: RMSNorms `k` (`[M, KVH, D]`), applies NeoX RoPE
/// at `pos + row + rope_delta`, and scatters directly into cache slots
/// `pos..pos + M` in a single dispatch (`groups = (KVH, M, 1)`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn k_norm_rope_scatter_rows<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k: &Tensor,
    w: &Tensor,
    cache: impl Into<Kv<'c>>,
    rot: usize,
    pos: impl Into<Pos<'t>>,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    let pos = pos.into();
    let delta = Rope::delta_i32(rope_delta)?;
    let cache = cache.into();
    let format = cache.format()?;
    let (heads, max_seq, d) = cache.shape();
    ensure!(d == 256, "fused K prep requires D=256");
    ensure!(k.numel().is_multiple_of(heads * d), "K shape mismatch");
    let m = k.numel() / (heads * d);
    ensure!(m > 0 && m <= 65535, "row count {m} exceeds grid.y limit");
    ensure!(rot <= d && rot.is_multiple_of(2), "bad rotary dim {rot}");
    ensure!(w.numel() == d, "K norm weight size mismatch");
    ensure!(
        pos.max + m <= max_seq,
        "position {} + {m} exceeds cache {max_seq}",
        pos.max
    );
    for tensor in [k, w] {
        ensure!(tensor.dtype() == DType::BF16, "fused K prep requires BF16");
    }
    let params = [
        Param::U32(d as u32),
        Param::U32(rot as u32),
        pos.param(),
        Param::F32(theta),
        Param::F32(eps),
        Param::U32(max_seq as u32),
        Param::U32(delta as u32),
    ];
    let grid = Grid::Threadgroups { groups: (heads, m, 1), threadgroup: (256, 1, 1) };
    match format {
        KvFormat::Bf16 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_bf16",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_with(
                &pipeline,
                &[k.binding(), w.binding(), cache.values.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Q8 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_q8",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_with(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Q4 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_q4",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_with(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Nvfp4 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_nvfp4",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_with(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Nvfp4H => kv_nvfp4h::k_norm_rope_scatter(
            ctx, pass, k, w, cache, rot, pos, theta, eps, delta,
        ),
    }
}

/// Fused Q/K/V + QSA indexer prep on Vulkan for `D == 256` Q8 KV caches.
/// Combines `q_norm_rope_split_rows`, `k_norm_rope_scatter_rows`,
/// `scatter_kv` (V), `qsa_prep_q`, and `qsa_scatter_keys` into one dispatch.
/// Returns `Ok(false)` if the inputs do not match the fused kernel's shape or
/// format so the caller falls back to the separate dispatches.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn attn_qkv_qsa_prep_q8<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    q_norm: &Tensor,
    q_out: &Tensor,
    gate_out: &Tensor,
    k_new: &Tensor,
    k_norm: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_new: &Tensor,
    v_cache: impl Into<Kv<'c>>,
    idx_qk: &Tensor,
    idx_q_norm: &Tensor,
    idx_q_out: &Tensor,
    idx_keys: &Tensor,
    nq: usize,
    n_idx: usize,
    rot: usize,
    pos: impl Into<Pos<'t>>,
    m: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<bool> {
    let k_cache = k_cache.into();
    let v_cache = v_cache.into();
    if k_cache.format()? != KvFormat::Q8 || v_cache.format()? != KvFormat::Q8 {
        return Ok(false);
    }
    let (nkv, max_seq, d) = k_cache.shape();
    let idx_d = idx_q_norm.numel();
    if d != 256
        || v_cache.shape() != (nkv, max_seq, d)
        || idx_d == 0
        || idx_d > 256
        || !idx_d.is_multiple_of(32)
        || rot > idx_d
        || !rot.is_multiple_of(2)
        || m == 0
        || m > 65535
        || ctx.max_workgroup_invocations() < 256
    {
        return Ok(false);
    }
    let pos = pos.into();
    let delta = Rope::delta_i32(rope_delta)?;
    ensure!(
        pos.max + m <= max_seq,
        "position {} + {m} exceeds cache {max_seq}",
        pos.max
    );
    ensure!(qg.numel() == m * nq * 2 * d, "qg size mismatch");
    ensure!(q_out.numel() == m * nq * d, "q_out size mismatch");
    ensure!(gate_out.numel() == m * nq * d, "gate_out size mismatch");
    ensure!(q_norm.numel() == d && k_norm.numel() == d, "QK norm weight size mismatch");
    ensure!(
        k_new.numel() == m * nkv * d && v_new.numel() == m * nkv * d,
        "KV row size mismatch"
    );
    ensure!(idx_qk.numel() == m * (n_idx + 1) * idx_d, "idx_qk size mismatch");
    ensure!(idx_q_out.numel() == m * n_idx * idx_d, "idx_q_out size mismatch");
    for tensor in [
        qg, q_norm, q_out, gate_out, k_new, k_norm, v_new, idx_qk, idx_q_norm,
        idx_q_out, idx_keys,
    ] {
        if tensor.dtype() != DType::BF16 {
            return Ok(false);
        }
    }
    ensure!(idx_keys.shape().last() == Some(&idx_d), "idx_keys row size mismatch");
    let ring_mask = crate::kernels::qsa::raw_key_mask(idx_keys, m)?;
    let pipeline = ctx.pipeline("attn_qkv_qsa_prep_q8", SOURCE, MslVersion::V3_1)?;
    let groups_x = nq + 2 * nkv + n_idx + 1;
    pass.dispatch_with(
        &pipeline,
        &[
            qg.binding(),
            q_norm.binding(),
            q_out.binding(),
            gate_out.binding(),
            k_new.binding(),
            k_norm.binding(),
            k_cache.values.binding(),
            k_cache.scales()?.binding(),
            v_new.binding(),
            v_cache.values.binding(),
            v_cache.scales()?.binding(),
            idx_qk.binding(),
            idx_q_norm.binding(),
            idx_q_out.binding(),
            idx_keys.binding(),
        ],
        &[
            Param::U32(d as u32),
            Param::U32(idx_d as u32),
            Param::U32(rot as u32),
            pos.param(),
            Param::F32(theta),
            Param::F32(eps),
            Param::U32(max_seq as u32),
            Param::U32(delta as u32),
            Param::U32(nq as u32),
            Param::U32(nkv as u32),
            Param::U32(n_idx as u32),
            Param::U32(ring_mask),
        ],
        Grid::Threadgroups { groups: (groups_x, m, 1), threadgroup: (256, 1, 1) },
    )?;
    Ok(true)
}

/// Dequantizes rows `0..len` of a q8 cache into the bf16 `out`
/// (`[KVH, out_cap, D]`, `out_cap >= len`): the staging the dense tensor-op
/// prefill reads in q8 mode (its window never passes the indexer's dense
/// limit, so the staging stays small).
pub fn kv_dequant_q8<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
) -> Result<()> {
    let cache = cache.into();
    ensure!(cache.format()? == KvFormat::Q8, "dequantizing a cache that is not q8");
    let (kvh, max_seq, d) = cache.shape();
    ensure!(
        out.dtype() == DType::BF16
            && out.shape().len() == 3
            && out.shape()[0] == kvh
            && out.shape()[2] == d,
        "staging {:?} {:?} does not fit the cache {:?}",
        out.dtype(),
        out.shape(),
        cache.values.shape()
    );
    let out_cap = out.shape()[1];
    ensure!(
        len <= out_cap && len <= max_seq,
        "dequantizing {len} rows into a staging of {out_cap} from a cache of {max_seq}"
    );
    if len == 0 {
        return Ok(());
    }
    let pipeline = ctx.pipeline("kv_dequant_q8", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[cache.values.binding(), cache.scales()?.binding(), out.binding()],
        &[&u32_bytes(d), &u32_bytes(max_seq), &u32_bytes(len), &u32_bytes(out_cap)],
        Grid::Threads { grid: (kvh * len * d, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Dequantizes rows `0..len` of an NVFP4 block-16 cache into the bf16 `out`
/// (`[KVH, out_cap, D]`, `out_cap >= len`).
pub fn kv_dequant_nvfp4<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
) -> Result<()> {
    let cache = cache.into();
    ensure!(
        cache.format()? == KvFormat::Nvfp4,
        "dequantizing a cache that is not nvfp4"
    );
    let (kvh, max_seq, d) = cache.shape();
    ensure!(
        out.dtype() == DType::BF16
            && out.shape().len() == 3
            && out.shape()[0] == kvh
            && out.shape()[2] == d,
        "staging {:?} {:?} does not fit the cache {:?}",
        out.dtype(),
        out.shape(),
        cache.values.shape()
    );
    let out_cap = out.shape()[1];
    ensure!(
        len <= out_cap && len <= max_seq,
        "dequantizing {len} rows into a staging of {out_cap} from a cache of {max_seq}"
    );
    if len == 0 {
        return Ok(());
    }
    let pipeline = ctx.pipeline("kv_dequant_nvfp4", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[cache.values.binding(), cache.scales()?.binding(), out.binding()],
        &[&u32_bytes(d), &u32_bytes(max_seq), &u32_bytes(len), &u32_bytes(out_cap)],
        Grid::Threads { grid: (kvh * len * d, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Dequantizes rows `0..len` of an affine Q4 block-32 cache into the bf16 `out`
/// (`[KVH, out_cap, D]`, `out_cap >= len`).
pub fn kv_dequant_q4<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
) -> Result<()> {
    let cache = cache.into();
    ensure!(cache.format()? == KvFormat::Q4, "dequantizing a cache that is not q4");
    let (kvh, max_seq, d) = cache.shape();
    ensure!(
        out.dtype() == DType::BF16
            && out.shape().len() == 3
            && out.shape()[0] == kvh
            && out.shape()[2] == d,
        "staging {:?} {:?} does not fit the cache {:?}",
        out.dtype(),
        out.shape(),
        cache.values.shape()
    );
    let out_cap = out.shape()[1];
    ensure!(
        len <= out_cap && len <= max_seq,
        "dequantizing {len} rows into a staging of {out_cap} from a cache of {max_seq}"
    );
    if len == 0 {
        return Ok(());
    }
    let pipeline = ctx.pipeline("kv_dequant_q4", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[cache.values.binding(), cache.scales()?.binding(), out.binding()],
        &[&u32_bytes(d), &u32_bytes(max_seq), &u32_bytes(len), &u32_bytes(out_cap)],
        Grid::Threads { grid: (kvh * len * d, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// `typed`, a kernel over bfloat values, or `bits`, its variant over bfloat
/// bits (common.glsl's `_bits` kernels: the same results bit for bit), where
/// the device does not enable the bfloat type (without matrix units: an M4).
pub(crate) fn bits(
    ctx: &MetalContext,
    typed: &'static str,
    bits: &'static str,
) -> &'static str {
    if bfloat_kernels(ctx) { typed } else { bits }
}

/// Whether the device runs the bfloat kernels (it has matrix units, and a
/// test has not forced the `_bits` variants).
fn bfloat_kernels(ctx: &MetalContext) -> bool {
    #[cfg(test)]
    if FORCE_BITS.with(std::cell::Cell::get) {
        return false;
    }
    ctx.matrix_units()
}

/// Splits [`sdpa_decode_split64`]'s scratch needs for contexts of up to
/// `capacity_tokens` keys on a device without the bfloat kernels: every
/// length takes the split kernel there (the other routes read bfloat
/// values), 64 keys a split. 4 096 splits for the kernels' 262 144 keys,
/// 96 MiB of partials for 24 query heads of 256.
pub fn sdpa_split64_bits_scratch_splits(capacity_tokens: usize) -> usize {
    capacity_tokens.div_ceil(SDPA_SPLIT64).max(1)
}

/// Splits a model's [`sdpa_decode_split64`] scratch holds for every context
/// up to the kernels' [`MAX_SEQ`], for `nq` query heads over `kvh` key heads
/// of `d`. Without the bfloat kernels: [`sdpa_split64_bits_scratch_splits`].
/// With them, contexts past the split kernel's take [`sdpa_decode`]'s
/// routes: the fixed block's 128 splits (Qwen3.6's eight query heads a key
/// head), or else one split per 256 keys, as many as the longest context
/// needs (Agnes 3.0 Flash's six: 1 024 splits, 24 MiB for 24 heads of 256).
pub fn sdpa_decode_scratch_splits(
    ctx: &MetalContext,
    nq: usize,
    kvh: usize,
    d: usize,
) -> usize {
    if !ctx.matrix_units() {
        return sdpa_split64_bits_scratch_splits(MAX_SEQ);
    }
    decode_scratch_splits_with_matrix_units(nq, kvh, d)
}

fn decode_scratch_splits_with_matrix_units(nq: usize, kvh: usize, d: usize) -> usize {
    let base = sdpa_split_scratch_splits(MAX_SEQ);
    let longest = sdpa_split_route(
        MAX_SEQ,
        d,
        nq / kvh.max(1),
        nq,
        kvh,
        GQA_FOLD_MIN_CONTEXT,
        SDPA_FIXED_BLOCK_CROSSOVER,
    );
    if longest == SdpaSplitRoute::FixedBlock {
        base
    } else {
        base.max(MAX_SEQ.div_ceil(SDPA_SPLIT))
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: [`bits`] takes the `_bits` variant on any device, so a device
    /// with matrix units can compare the two.
    pub(crate) static FORCE_BITS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Causal prefill SDPA: `q`/`out` are `[M, NQ, D]`; token `m` attends to cache
/// positions `0..base_len + m + 1` (the chunk's own K/V must already be
/// scattered). Without 16x16 matrix units, `sdpa_prefill_m8` handles chunks of
/// `m >= 32` with `base_len + m >= 256` when 8x8x8 BF16 cooperative matrices
/// and the required workgroup/shared-memory/subgroup limits are supported,
/// `sdpa_prefill_tiled` (2 query rows x 4 keys, zero shared memory) handles
/// smaller multi-row chunks, and `sdpa_prefill_rows` handles single-row chunks.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_prefill<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
) -> Result<()> {
    let base_len = base_len.into();
    let mut kernel = sdpa_prefill_kernel(ctx);
    let m_rows = q.shape().first().copied().unwrap_or(0);
    if kernel == SDPA_PREFILL_ROWS_KERNEL {
        if sdpa_prefill_m8_eligible(
            ctx.matrix_units(),
            ctx.matrix8_bf16() && ctx.matrix8_f16(),
            ctx.max_workgroup_invocations(),
            ctx.max_workgroup_shared_memory(),
            ctx.subgroup_arithmetic_vote(),
            m_rows,
            base_len.max,
        ) && q.binding().1.is_multiple_of(4)
            && k_cache.binding().1.is_multiple_of(4)
            && v_cache.binding().1.is_multiple_of(4)
        {
            kernel = SDPA_PREFILL_M8_KERNEL;
        } else if m_rows >= SDPA_PREFILL_TILED_MIN_ROWS {
            kernel = SDPA_PREFILL_TILED_KERNEL;
        }
    }
    sdpa_prefill_with(ctx, pass, kernel, q, k_cache, v_cache, out, base_len, scale)
}

/// [`sdpa_prefill`] with the kernel named (the tests' reference kernel takes
/// the shipped one's arguments).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_prefill_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kernel: &'static str,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    out: &Tensor,
    base_len: Pos<'_>,
    scale: f32,
) -> Result<()> {
    ensure!(
        Kv::pair_format(&k_cache.into(), &v_cache.into())? == KvFormat::Bf16,
        "the dense prefill kernel reads bf16 caches (stage a q8 one with kv_dequant_q8)"
    );
    let (kvh, max_seq, d) =
        (k_cache.shape()[0], k_cache.shape()[1], k_cache.shape()[2]);
    ensure!(q.shape().len() == 3 && q.shape()[2] == d, "q must be [M, NQ, D]");
    let (m, nq) = (q.shape()[0], q.shape()[1]);
    ensure!(out.numel() == q.numel(), "out shape mismatch");
    ensure!(nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(d <= 256, "head dim {d} > 256 unsupported");
    ensure!(
        base_len.max + m <= max_seq && max_seq <= MAX_SEQ,
        "chunk exceeds kernel MAX_SEQ"
    );
    ensure!(v_cache.shape() == k_cache.shape(), "k/v cache shape mismatch");
    // Prefill requires the Metal 4 tensor-ops path.
    let fa_d = if kernel == SDPA_PREFILL_D128_KERNEL { 128 } else { FA_D };
    ensure!(
        d == fa_d,
        "head dim {d} is not the compiled flash-attention head dim {fa_d} of {kernel}"
    );
    if kernel == SDPA_PREFILL_ROWS_KERNEL {
        let group = nq / kvh;
        ensure!(group <= 8, "{group} query heads a key head (the rows kernel takes 8)");
        let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_with(
            &pipeline,
            &[q.binding(), k_cache.binding(), v_cache.binding(), out.binding()],
            &[
                Param::U32(max_seq as u32),
                base_len.param(),
                Param::U32(m as u32),
                Param::U32(nq as u32),
                Param::U32(group as u32),
                Param::F32(scale),
            ],
            Grid::Threadgroups { groups: (m, kvh, 1), threadgroup: (32 * group, 1, 1) },
        );
    }
    if kernel == SDPA_PREFILL_M8_KERNEL {
        let group = nq / kvh;
        let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_with(
            &pipeline,
            &[q.binding(), k_cache.binding(), v_cache.binding(), out.binding()],
            &[
                Param::U32(max_seq as u32),
                base_len.param(),
                Param::U32(m as u32),
                Param::U32(nq as u32),
                Param::U32(group as u32),
                Param::F32(scale),
            ],
            Grid::Threadgroups {
                groups: (m.div_ceil(32), nq, 1),
                threadgroup: (256, 1, 1),
            },
        );
    }
    if kernel == SDPA_PREFILL_TILED_KERNEL {
        let group = nq / kvh;
        ensure!(
            group <= 8,
            "{group} query heads a key head (the tiled kernel takes 8)"
        );
        let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_with(
            &pipeline,
            &[q.binding(), k_cache.binding(), v_cache.binding(), out.binding()],
            &[
                Param::U32(max_seq as u32),
                base_len.param(),
                Param::U32(m as u32),
                Param::U32(nq as u32),
                Param::U32(group as u32),
                Param::F32(scale),
            ],
            Grid::Threadgroups {
                groups: (m.div_ceil(2), kvh, 1),
                threadgroup: (32 * group, 1, 1),
            },
        );
    }
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V4_0)?;
    let head_fast_desc = kernel == SDPA_PREFILL_KERNEL
        || kernel == SDPA_PREFILL_K64_KERNEL
        || kernel == SDPA_PREFILL_D128_KERNEL;
    // The head-dim-128 tile is two subgroups (attention.comp).
    let threads =
        if kernel == SDPA_PREFILL_D128_KERNEL { 64 } else { SDPA_PREFILL_THREADS };
    let groups = if head_fast_desc {
        (nq, m.div_ceil(SDPA_PREFILL_BQ), 1)
    } else {
        (m.div_ceil(SDPA_PREFILL_BQ), nq, 1)
    };
    pass.dispatch_with(
        &pipeline,
        &[q.binding(), k_cache.binding(), v_cache.binding(), out.binding()],
        &[
            Param::U32(max_seq as u32),
            base_len.param(),
            Param::U32(m as u32),
            Param::U32(nq as u32),
            Param::U32((nq / kvh) as u32),
            Param::F32(scale),
            Param::U32(1), // parallel softmax
            Param::U32(if head_fast_desc { 2 } else { 0 }), // descending head-fastest query blocks
        ],
        Grid::Threadgroups {
            // Geometry must match the selected query tile and simdgroup count.
            groups,
            threadgroup: (threads, 1, 1),
        },
    )
}

const SDPA_PREFILL_KERNEL: &str = "sdpa_prefill_nax_qdev128";
/// MAT_K64 16-byte K-load prefill flash-attention kernel on 16x16x16 matrix units.
pub(crate) const SDPA_PREFILL_K64_KERNEL: &str = "sdpa_prefill_nax_k64";
/// [`SDPA_PREFILL_K64_KERNEL`] for head dim 128 (two subgroups, 64-key tiles).
pub(crate) const SDPA_PREFILL_D128_KERNEL: &str = "sdpa_prefill_nax_k64_d128";

/// Whether [`sdpa_prefill_d128`] runs on this device (16x16x16 matrix units).
/// `LILY_FA_D128=0` keeps head-dim-128 prompts on one decode kernel per row
/// (A/B).
pub fn sdpa_prefill_d128_supported(ctx: &MetalContext) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::kernels::linear::env_flag_default_on("LILY_FA_D128"))
        && ctx.matrix_units()
        && ctx.has_kernel(SDPA_PREFILL_D128_KERNEL)
}

/// [`sdpa_prefill`] for head dim 128 over bf16 caches, on the matrix units
/// (Nemotron-H's attention layers, which otherwise run one decode kernel per
/// prompt row). Check [`sdpa_prefill_d128_supported`] first.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_prefill_d128<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
) -> Result<()> {
    ensure!(
        sdpa_prefill_d128_supported(ctx),
        "head-dim-128 prefill needs matrix units"
    );
    sdpa_prefill_with(
        ctx,
        pass,
        SDPA_PREFILL_D128_KERNEL,
        q,
        k_cache,
        v_cache,
        out,
        base_len.into(),
        scale,
    )
}
/// Prompt attention without matrix units (attention.comp's
/// `sdpa_prefill_rows`): its own geometry, the same arguments.
pub(crate) const SDPA_PREFILL_ROWS_KERNEL: &str = "sdpa_prefill_rows";
/// Register-tiled causal prompt attention without matrix units (attention.comp's
/// `sdpa_prefill_tiled`): zero shared memory, 2 query rows x 4 keys per step.
pub(crate) const SDPA_PREFILL_TILED_KERNEL: &str = "sdpa_prefill_tiled";
/// Cooperative-matrix 8x8x8 BF16 -> F32 causal flash-attention prefill
/// (`vulkan/attention_m8.comp`): BQ=32, BK=64, 256 threads.
pub(crate) const SDPA_PREFILL_M8_KERNEL: &str = "sdpa_prefill_m8";
/// Query token count `m` threshold where [`sdpa_prefill_rows`] upgrades to
/// [`SDPA_PREFILL_TILED_KERNEL`].
pub(crate) const SDPA_PREFILL_TILED_MIN_ROWS: usize = 2;
/// Query token count `m` threshold where non-matrix-unit GPUs with 8x8x8 BF16
/// cooperative matrices upgrade to [`SDPA_PREFILL_M8_KERNEL`] (at least one
/// full 32-row query tile).
pub(crate) const SDPA_PREFILL_M8_MIN_ROWS: usize = 32;
/// Total sequence context (`base + m`) threshold where [`SDPA_PREFILL_M8_KERNEL`]
/// overtakes [`SDPA_PREFILL_TILED_KERNEL`] (four 64-key blocks).
pub(crate) const SDPA_PREFILL_M8_MIN_CTX: usize = 256;
/// Fixed workgroup invocation count required by [`SDPA_PREFILL_M8_KERNEL`].
pub(crate) const SDPA_PREFILL_M8_THREADS: usize = 256;
/// Exact workgroup shared-memory footprint (bytes) of [`SDPA_PREFILL_M8_KERNEL`]:
/// `fa_qp` (32*72*2 = 4608) + `fa_kv` (64*72*2 = 9216) + `fa_s` (32*64*4 = 8192)
/// + `fa_sum`/`fa_corr` (2*32*4 = 256) = 22272 B.
pub(crate) const SDPA_PREFILL_M8_SHARED_BYTES: usize = 22_272;

/// Pure capability and geometry gate for upgrading `sdpa_prefill_rows` to
/// [`SDPA_PREFILL_M8_KERNEL`] without exceeding Vulkan 1.3 device limits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_prefill_m8_eligible(
    matrix_units: bool,
    matrix8_bf16: bool,
    max_workgroup_invocations: usize,
    max_workgroup_shared_memory: usize,
    subgroup_arithmetic_vote: bool,
    m_rows: usize,
    base_max: usize,
) -> bool {
    !matrix_units
        && matrix8_bf16
        && max_workgroup_invocations >= SDPA_PREFILL_M8_THREADS
        && max_workgroup_shared_memory >= SDPA_PREFILL_M8_SHARED_BYTES
        && subgroup_arithmetic_vote
        && m_rows >= SDPA_PREFILL_M8_MIN_ROWS
        && base_max.saturating_add(m_rows) >= SDPA_PREFILL_M8_MIN_CTX
}
/// The same tile with the scores in registers (attention_cm2.comp), on
/// VK_NV_cooperative_matrix2's conversions, reductions and per-element
/// operations; same arguments and geometry.
#[cfg(target_os = "linux")]
const SDPA_PREFILL_CM2_KERNEL: &str = "sdpa_prefill_cm2";

/// The kernel [`sdpa_prefill`] dispatches: the hand-built
/// [`SDPA_PREFILL_KERNEL`], or with `LILY_VK_PREFILL_CM2=1`
/// [`SDPA_PREFILL_CM2_KERNEL`] where the device has the operations it needs
/// (and the build compiled it). The latter is 1 to 4% faster per dispatch
/// but no faster end to end (lily-bench, 4096-token prompt: 1993 tok/s
/// either way, 2026-11-11), and its rounding changes the output, so it is
/// off by default.
pub(crate) fn sdpa_prefill_kernel(ctx: &MetalContext) -> &'static str {
    if !ctx.matrix_units() {
        return SDPA_PREFILL_ROWS_KERNEL;
    }
    #[cfg(target_os = "linux")]
    {
        static ALLOWED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allowed = *ALLOWED.get_or_init(|| {
            std::env::var("LILY_VK_PREFILL_CM2").is_ok_and(|v| v == "1")
        });
        if allowed
            && ctx.cooperative_matrix_register_ops()
            && ctx.has_kernel(SDPA_PREFILL_CM2_KERNEL)
        {
            return SDPA_PREFILL_CM2_KERNEL;
        }
        static K64_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let k64_on = *K64_ON.get_or_init(|| {
            !matches!(
                std::env::var("LILY_FA_K64").ok().as_deref(),
                Some("0") | Some("false") | Some("no")
            )
        });
        if k64_on && ctx.has_kernel(SDPA_PREFILL_K64_KERNEL) {
            return SDPA_PREFILL_K64_KERNEL;
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = ctx;
    SDPA_PREFILL_KERNEL
}
const SDPA_PREFILL_BQ: usize = 16;
const SDPA_PREFILL_THREADS: usize = 128;

/// Keys per split of [`sdpa_rows_split`] (`FA_BK` in attention.comp).
const SDPA_ROWS_SPLIT_KEYS: usize = 128;
/// Keys per split of [`sdpa_rows_split_q8`] (non-matrix-unit Q8 split-K path).
const SDPA_ROWS_SPLIT_Q8_KEYS: usize = 64;
/// Rows [`sdpa_rows_split`] takes: one query tile.
pub const SDPA_ROWS_SPLIT_MAX_ROWS: usize = SDPA_PREFILL_BQ;

/// F32 elements of the scratch [`sdpa_rows_split`] needs for `m` rows of
/// `nq` heads of dim `d` at most `max_len` positions after the chunk.
pub fn sdpa_rows_split_scratch_numel(
    m: usize,
    nq: usize,
    d: usize,
    max_len: usize,
) -> usize {
    m * nq * max_len.div_ceil(SDPA_ROWS_SPLIT_KEYS) * (d + 2)
}

/// F32 elements of the scratch [`sdpa_rows_split_q8`] needs for `m` rows of
/// `nq` heads of dim `d` at most `max_len` positions after the chunk.
#[cfg(target_os = "linux")]
pub fn sdpa_rows_split_q8_scratch_numel(
    m: usize,
    nq: usize,
    d: usize,
    max_len: usize,
) -> usize {
    m * nq * max_len.div_ceil(SDPA_ROWS_SPLIT_Q8_KEYS) * (d + 2)
}

/// [`sdpa_prefill`] for a chunk of at most [`SDPA_ROWS_SPLIT_MAX_ROWS`] rows
/// (the verify pass of speculative decode) with the keys split across
/// threadgroups, 128 to each, and a combine level: the prefill kernel walks
/// a head's key tiles one after another in one threadgroup, which at a few
/// rows is its whole time. `scratch` is F32 of at least
/// [`sdpa_rows_split_scratch_numel`] for `base_len.max + m`. Equal to the
/// prefill kernel's result up to rounding (each tile's probabilities are
/// rounded against its own maxima), not bit for bit. Vulkan only.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn dispatch_rows_split_combine<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scratch: &Tensor,
    gate: Option<&Tensor>,
    out: &Tensor,
    base_len: Pos<'t>,
    m: usize,
    nq: usize,
    d: usize,
    splits: usize,
    bits_split_keys: Option<usize>,
) -> Result<()> {
    let (kernel, version) = match (gate.is_some(), bits_split_keys.is_some()) {
        (false, false) => ("sdpa_rows_split_combine", MslVersion::V4_0),
        (true, false) => ("sdpa_rows_split_combine_bf16_gate", MslVersion::V4_0),
        (false, true) => ("sdpa_rows_split_combine_bits", MslVersion::V3_1),
        (true, true) => ("sdpa_rows_split_combine_bf16_gate_bits", MslVersion::V3_1),
    };
    let combine = ctx.pipeline(kernel, SOURCE, version)?;
    let grid = Grid::Threadgroups { groups: (nq, m, 1), threadgroup: (d / 4, 1, 1) };
    let mut params = vec![
        base_len.param(),
        Param::U32(m as u32),
        Param::U32(nq as u32),
        Param::U32(splits as u32),
    ];
    if let Some(sk) = bits_split_keys {
        params.push(Param::U32(sk as u32));
    }
    if let Some(g) = gate {
        ensure!(
            g.numel() == out.numel()
                && g.dtype() == DType::BF16
                && g.binding().1.is_multiple_of(4),
            "gated rows split combine requires 4-byte aligned BF16 gate matching out"
        );
        pass.dispatch_with(
            &combine,
            &[scratch.binding(), g.binding(), out.binding()],
            &params,
            grid,
        )
    } else {
        pass.dispatch_with(&combine, &[scratch.binding(), out.binding()], &params, grid)
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn sdpa_rows_split_inner<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    gate: Option<&Tensor>,
    out: &Tensor,
    base_len: Pos<'t>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    ensure!(
        Kv::pair_format(&k_cache.into(), &v_cache.into())? == KvFormat::Bf16,
        "the split rows kernel reads bf16 caches (stage a q8 one with kv_dequant_q8)"
    );
    let (kvh, max_seq, d) =
        (k_cache.shape()[0], k_cache.shape()[1], k_cache.shape()[2]);
    ensure!(q.shape().len() == 3 && q.shape()[2] == d, "q must be [M, NQ, D]");
    let (m, nq) = (q.shape()[0], q.shape()[1]);
    ensure!(
        (1..=SDPA_ROWS_SPLIT_MAX_ROWS).contains(&m),
        "rows {m} outside 1..={SDPA_ROWS_SPLIT_MAX_ROWS}"
    );
    ensure!(
        out.numel() == q.numel() && out.dtype() == DType::BF16,
        "out shape mismatch"
    );
    ensure!(out.binding().1.is_multiple_of(4), "out must be 4-byte aligned");
    ensure!(nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(
        d == FA_D,
        "head dim {d} is not the compiled flash-attention head dim {FA_D}"
    );
    ensure!(
        base_len.max + m <= max_seq && max_seq <= MAX_SEQ,
        "chunk exceeds kernel MAX_SEQ"
    );
    ensure!(v_cache.shape() == k_cache.shape(), "k/v cache shape mismatch");
    let max_len = base_len.max + m;
    let splits = max_len.div_ceil(SDPA_ROWS_SPLIT_KEYS);
    ensure!(
        scratch.dtype() == DType::F32
            && scratch.numel() >= sdpa_rows_split_scratch_numel(m, nq, d, max_len),
        "split rows scratch too small"
    );
    let tiles = ctx.pipeline("sdpa_rows_split_nax", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_with(
        &tiles,
        &[q.binding(), k_cache.binding(), v_cache.binding(), scratch.binding()],
        &[
            Param::U32(max_seq as u32),
            base_len.param(),
            Param::U32(m as u32),
            Param::U32(nq as u32),
            Param::U32((nq / kvh) as u32),
            Param::F32(scale),
            Param::U32(splits as u32),
            Param::U32(0),
        ],
        Grid::Threadgroups {
            // A tile's rows are a key head's query heads' rows.
            groups: (splits, kvh, (m * (nq / kvh)).div_ceil(SDPA_PREFILL_BQ)),
            threadgroup: (SDPA_PREFILL_THREADS, 1, 1),
        },
    )?;
    pass.level_barrier(&[scratch])?;
    dispatch_rows_split_combine(
        ctx, pass, scratch, gate, out, base_len, m, nq, d, splits, None,
    )
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_inner(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        None,
        out,
        base_len.into(),
        scale,
        scratch,
    )
}

/// [`sdpa_rows_split`] with Qwen4's BF16 output gate folded directly into
/// `sdpa_rows_split_combine_bf16_gate`, eliminating the standalone
/// `sigmoid_mul_bf16` dispatch and barrier (bit-identical to unfused).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split_bf16_gated<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    gate: &Tensor,
    gated_out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_inner(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        Some(gate),
        gated_out,
        base_len.into(),
        scale,
        scratch,
    )
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn sdpa_rows_split_quant_inner<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_kv: Kv<'c>,
    v_kv: Kv<'c>,
    gate: Option<&Tensor>,
    out: &Tensor,
    base_len: Pos<'t>,
    scale: f32,
    scratch: &Tensor,
    expected_fmt: KvFormat,
    kernel_name: &'static str,
) -> Result<()> {
    ensure!(
        Kv::pair_format(&k_kv, &v_kv)? == expected_fmt,
        "{kernel_name} expects {expected_fmt:?} caches"
    );
    let (kvh, max_seq, d) = k_kv.shape();
    ensure!(q.shape().len() == 3 && q.shape()[2] == d, "q must be [M, NQ, D]");
    let (m, nq) = (q.shape()[0], q.shape()[1]);
    ensure!(
        (1..=SDPA_ROWS_SPLIT_MAX_ROWS).contains(&m),
        "rows {m} outside 1..={SDPA_ROWS_SPLIT_MAX_ROWS}"
    );
    ensure!(
        out.numel() == q.numel() && out.dtype() == DType::BF16,
        "out shape mismatch"
    );
    ensure!(out.binding().1.is_multiple_of(4), "out must be 4-byte aligned");
    ensure!(nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    let group = nq / kvh;
    ensure!(
        32 * group <= ctx.max_workgroup_invocations(),
        "GQA group {group} exceeds workgroup limit"
    );
    ensure!(
        d == FA_D,
        "head dim {d} is not the compiled flash-attention head dim {FA_D}"
    );
    ensure!(
        base_len.max + m <= max_seq && max_seq <= MAX_SEQ,
        "chunk exceeds kernel MAX_SEQ"
    );
    let max_len = base_len.max + m;
    let splits = max_len.div_ceil(SDPA_ROWS_SPLIT_Q8_KEYS);
    ensure!(
        scratch.dtype() == DType::F32
            && scratch.numel() >= sdpa_rows_split_q8_scratch_numel(m, nq, d, max_len),
        "{kernel_name} scratch too small"
    );
    let (ks, vs) = (
        k_kv.scales
            .ok_or_else(|| anyhow::anyhow!("{kernel_name} k cache missing scales"))?,
        v_kv.scales
            .ok_or_else(|| anyhow::anyhow!("{kernel_name} v cache missing scales"))?,
    );
    let tiles = ctx.pipeline(kernel_name, SOURCE, MslVersion::V3_1)?;
    let mut buffers = vec![
        q.binding(),
        k_kv.values.binding(),
        ks.binding(),
        v_kv.values.binding(),
        vs.binding(),
        scratch.binding(),
    ];
    buffers.extend(Kv::side_bindings(&k_kv, &v_kv));
    pass.dispatch_with(
        &tiles,
        &buffers,
        &[
            Param::U32(max_seq as u32),
            base_len.param(),
            Param::U32(m as u32),
            Param::U32(nq as u32),
            Param::U32(group as u32),
            Param::F32(scale),
            Param::U32(splits as u32),
        ],
        Grid::Threadgroups {
            groups: (splits, kvh, m.div_ceil(2)),
            threadgroup: (32 * group, 1, 1),
        },
    )?;
    pass.level_barrier(&[scratch])?;
    dispatch_rows_split_combine(
        ctx,
        pass,
        scratch,
        gate,
        out,
        base_len,
        m,
        nq,
        d,
        splits,
        Some(SDPA_ROWS_SPLIT_Q8_KEYS),
    )
}

/// Non-matrix-unit split-K causal attention over Q8 KV caches for small batches
/// (`1..=SDPA_ROWS_SPLIT_MAX_ROWS`, `D = 256`): splits keys into 64-key tiles
/// across threadgroups and reads Q8 caches directly without `kv_dequant_q8`,
/// then combines via `sdpa_rows_split_combine_bits`. Vulkan only.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split_q8<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_quant_inner(
        ctx,
        pass,
        q,
        k_cache.into(),
        v_cache.into(),
        None,
        out,
        base_len.into(),
        scale,
        scratch,
        KvFormat::Q8,
        "sdpa_rows_split_q8",
    )
}

/// [`sdpa_rows_split_q8`] with Qwen4's BF16 output gate folded into
/// `sdpa_rows_split_combine_bf16_gate_bits`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split_q8_bf16_gated<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    gate: &Tensor,
    gated_out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_quant_inner(
        ctx,
        pass,
        q,
        k_cache.into(),
        v_cache.into(),
        Some(gate),
        gated_out,
        base_len.into(),
        scale,
        scratch,
        KvFormat::Q8,
        "sdpa_rows_split_q8",
    )
}

/// Non-matrix-unit split-K causal attention over NVFP4 KV caches for small batches
/// (`1..=SDPA_ROWS_SPLIT_MAX_ROWS`, `D = 256`). Vulkan only.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split_nvfp4<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_quant_inner(
        ctx,
        pass,
        q,
        k_cache.into(),
        v_cache.into(),
        None,
        out,
        base_len.into(),
        scale,
        scratch,
        KvFormat::Nvfp4,
        "sdpa_rows_split_nvfp4",
    )
}

/// [`sdpa_rows_split_nvfp4`] with Qwen4's BF16 output gate folded into
/// `sdpa_rows_split_combine_bf16_gate_bits`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split_nvfp4_bf16_gated<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    gate: &Tensor,
    gated_out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_quant_inner(
        ctx,
        pass,
        q,
        k_cache.into(),
        v_cache.into(),
        Some(gate),
        gated_out,
        base_len.into(),
        scale,
        scratch,
        KvFormat::Nvfp4,
        "sdpa_rows_split_nvfp4",
    )
}

/// [`sdpa_rows_split_nvfp4`] over [`KvFormat::Nvfp4H`] caches, with Qwen4's
/// BF16 output gate folded into the combine when `gate` is given.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split_nvfp4h<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    gate: Option<&Tensor>,
    out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_quant_inner(
        ctx,
        pass,
        q,
        k_cache.into(),
        v_cache.into(),
        gate,
        out,
        base_len.into(),
        scale,
        scratch,
        KvFormat::Nvfp4H,
        "sdpa_rows_split_nvfp4h",
    )
}

/// Non-matrix-unit split-K causal attention over affine Q4 block-32 KV caches
/// for small batches (`1..=SDPA_ROWS_SPLIT_MAX_ROWS`, `D = 256`). Vulkan only.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split_q4<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_quant_inner(
        ctx,
        pass,
        q,
        k_cache.into(),
        v_cache.into(),
        None,
        out,
        base_len.into(),
        scale,
        scratch,
        KvFormat::Q4,
        "sdpa_rows_split_q4",
    )
}

/// [`sdpa_rows_split_q4`] with Qwen4's BF16 output gate folded into
/// `sdpa_rows_split_combine_bf16_gate_bits`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_rows_split_q4_bf16_gated<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    gate: &Tensor,
    gated_out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    sdpa_rows_split_quant_inner(
        ctx,
        pass,
        q,
        k_cache.into(),
        v_cache.into(),
        Some(gate),
        gated_out,
        base_len.into(),
        scale,
        scratch,
        KvFormat::Q4,
        "sdpa_rows_split_q4",
    )
}

/// Single-token SDPA over `len` cached positions with GQA head mapping. A
/// q8 cache always takes the split kernel (one split at most 256 positions)
/// and needs its scratch; it covers the lengths dense decode reaches, those
/// below [`GQA_FOLD_MIN_CONTEXT`] (the indexer's dense limit is 2 051).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    sdpa_decode_inner(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        out,
        len,
        scale,
        split_scratch,
        GQA_FOLD_MIN_CONTEXT,
        SDPA_FIXED_BLOCK_CROSSOVER,
    )
}

#[allow(clippy::too_many_arguments)]
fn sdpa_decode_inner<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: Option<(&Tensor, &Tensor)>,
    gqa_fold_min_context: usize,
    fixed_block_min_context: usize,
) -> Result<()> {
    let (k_kv, v_kv) = (k_cache.into(), v_cache.into());
    let format = Kv::pair_format(&k_kv, &v_kv)?;
    let (kvh, max_seq, d) = k_kv.shape();
    let nq = q.numel() / d;
    ensure!(q.numel() == nq * d && out.numel() == nq * d, "q/out shape mismatch");
    ensure!(nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(d <= 256, "head dim {d} > 256 unsupported");
    ensure!(len <= max_seq && max_seq <= MAX_SEQ, "len {len} exceeds kernel MAX_SEQ");
    if format == KvFormat::Q8 {
        return sdpa_decode_q8(
            ctx,
            pass,
            q,
            k_kv,
            v_kv,
            out,
            len,
            scale,
            split_scratch,
        );
    }
    if matches!(format, KvFormat::Nvfp4 | KvFormat::Nvfp4H) {
        return sdpa_decode_nvfp4(
            ctx,
            pass,
            q,
            k_kv,
            v_kv,
            out,
            len,
            scale,
            split_scratch,
        );
    }
    if format == KvFormat::Q4 {
        return sdpa_decode_q4(
            ctx,
            pass,
            q,
            k_kv,
            v_kv,
            out,
            len,
            scale,
            split_scratch,
        );
    }
    let (k_cache, v_cache) = (k_kv.values, v_kv.values);
    let group = nq / kvh;
    // Split long contexts to expose more threadgroups.
    let split = len > SDPA_SPLIT;
    // Four-head folding requires contiguous GQA groups, D=256, and group <= 8
    // divisible by four.
    let route = sdpa_split_route(
        len,
        d,
        group,
        nq,
        kvh,
        gqa_fold_min_context,
        fixed_block_min_context,
    );
    let fixed_block = route == SdpaSplitRoute::FixedBlock;
    let gqa = route == SdpaSplitRoute::Gqa;
    if split && let Some((partials, stats)) = split_scratch {
        let splits =
            if fixed_block { SDPA_MLX_BLOCKS } else { len.div_ceil(SDPA_SPLIT) };
        ensure!(
            partials.numel() >= nq * splits * d && partials.dtype() == DType::F32,
            "split partials scratch too small"
        );
        ensure!(
            stats.numel() >= nq * splits * 2 && stats.dtype() == DType::F32,
            "split stats scratch too small"
        );

        if fixed_block {
            let stage1 =
                ctx.pipeline("sdpa_decode_mlx_b128h2r2", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &stage1,
                &[
                    q.binding(),
                    k_cache.binding(),
                    v_cache.binding(),
                    partials.binding(),
                    stats.binding(),
                ],
                &[
                    &u32_bytes(d),
                    &u32_bytes(max_seq),
                    &u32_bytes(len),
                    &u32_bytes(splits),
                    &u32_bytes(group),
                    &scale.to_ne_bytes(),
                    &u32_bytes(0),
                ],
                Grid::Threadgroups {
                    groups: (kvh, splits, 1),
                    threadgroup: (32 * (group / 2), 1, 1),
                },
            )?;
        } else {
            let name = if gqa {
                "sdpa_decode_split_gqa_h4u_bf16"
            } else {
                "sdpa_decode_split_bf16"
            };
            let stage1 = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
            let groups_x = if gqa { kvh * (group / 4).max(1) } else { nq };
            let bindings = [
                q.binding(),
                k_cache.binding(),
                v_cache.binding(),
                partials.binding(),
                stats.binding(),
            ];
            let grid = Grid::Threadgroups {
                groups: (groups_x, splits, 1),
                threadgroup: (256, 1, 1),
            };
            if gqa {
                pass.dispatch_at(
                    &stage1,
                    &bindings,
                    &[
                        &u32_bytes(d),
                        &u32_bytes(max_seq),
                        &u32_bytes(len),
                        &u32_bytes(splits),
                        &u32_bytes(group),
                        &scale.to_ne_bytes(),
                        &u32_bytes(SDPA_SPLIT),
                    ],
                    grid,
                )?;
            } else {
                pass.dispatch_at(
                    &stage1,
                    &bindings,
                    &[
                        &u32_bytes(d),
                        &u32_bytes(max_seq),
                        &u32_bytes(len),
                        &u32_bytes(splits),
                        &u32_bytes(group),
                        &scale.to_ne_bytes(),
                    ],
                    grid,
                )?;
            }
        }

        // The combine pass consumes stage-one partials.
        pass.level_barrier(&[partials, stats])?;
        return dispatch_sdpa_decode_combine(
            ctx,
            pass,
            partials,
            stats,
            out,
            DecodeCombine::Plain,
            nq,
            d,
            splits,
        );
    }
    // The single-pass kernel stores the full score row in threadgroup memory.
    ensure!(
        len <= DECODE_MONO_MAX_T,
        "the mono SDPA decode path caps context at {DECODE_MONO_MAX_T} tokens (this \
         request is at {len}); it holds a whole score row in threadgroup memory. \
         The split path handles longer contexts and needs its scratch buffers"
    );
    let pipeline = ctx.pipeline("sdpa_decode_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[q.binding(), k_cache.binding(), v_cache.binding(), out.binding()],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(len),
            &u32_bytes(nq / kvh),
            &scale.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Keys a split of [`sdpa_decode_split64`] takes.
pub const SDPA_SPLIT64: usize = 64;

/// [`sdpa_decode`] over bf16 caches through the per-head split kernel with
/// splits of [`SDPA_SPLIT64`] keys (`sdpa_decode_split64_bf16`, then the
/// combine), for any context past one split whose partials fit the scratch;
/// other cases take [`sdpa_decode`]. Qwen3.6's decode: a 256-key split's
/// subgroups walk 32 rounds of dependent loads, ~40 us a level at any
/// context.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_split64<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: (&Tensor, &Tensor),
) -> Result<()> {
    let (k_kv, v_kv) = (k_cache.into(), v_cache.into());
    let format = Kv::pair_format(&k_kv, &v_kv)?;
    let (kvh, max_seq, d) = k_kv.shape();
    let nq = q.numel() / d;
    let splits = len.div_ceil(SDPA_SPLIT64);
    let (partials, stats) = split_scratch;
    let fits = partials.numel() >= nq * splits * d && stats.numel() >= nq * splits * 2;
    // Checked for every route before anything is dispatched.
    ensure!(q.numel() == nq * d && out.numel() == nq * d, "q/out shape mismatch");
    ensure!(kvh > 0 && nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(len <= max_seq && max_seq <= MAX_SEQ, "len {len} exceeds kernel MAX_SEQ");
    // A q4 cache supports every head dim divisible by 32 (<= 256) and every
    // context length up to MAX_SEQ: 1-pass up to 256 keys, split64 while it
    // fits, split256 next, and fixed-128 strided splits for ultra-long context.
    if format == KvFormat::Q4 {
        return sdpa_decode_q4(
            ctx,
            pass,
            q,
            k_kv,
            v_kv,
            out,
            len,
            scale,
            Some(split_scratch),
        );
    }
    // A q8/nvfp4 cache (Qwen3.8/Qwen4's) takes its quantized kernel at 64 keys a split.
    if matches!(format, KvFormat::Q8 | KvFormat::Nvfp4 | KvFormat::Nvfp4H)
        && len > SDPA_SPLIT64
        && fits
        && d == 256
        && len < GQA_FOLD_MIN_CONTEXT
    {
        let kernel = match format {
            KvFormat::Q8 => "sdpa_decode_split64_q8",
            KvFormat::Nvfp4 => "sdpa_decode_split64_nvfp4",
            KvFormat::Nvfp4H => "sdpa_decode_split64_nvfp4h",
            KvFormat::Bf16 | KvFormat::Q4 => unreachable!(),
        };
        return sdpa_decode_q8_split(
            ctx,
            pass,
            q,
            k_kv,
            v_kv,
            out,
            len,
            scale,
            split_scratch,
            SDPA_SPLIT64,
            kernel,
        );
    }
    // Short contexts take sdpa_decode's kernels, which read bfloat values;
    // without matrix units (no bfloat type) the split kernel's `_bits`
    // variant takes them too, as one split, and long ones as many splits as
    // they need (the caller's scratch: `sdpa_split64_bits_scratch_splits`).
    let short = len <= SDPA_SPLIT64 && bfloat_kernels(ctx);
    if format != KvFormat::Bf16 || short || !fits || d > 256 {
        return sdpa_decode(
            ctx,
            pass,
            q,
            k_kv,
            v_kv,
            out,
            len,
            scale,
            Some(split_scratch),
        );
    }
    ensure!(
        partials.dtype() == DType::F32 && stats.dtype() == DType::F32,
        "split scratch of {:?}",
        partials.dtype()
    );
    let group = nq / kvh;
    let stage1 = ctx.pipeline(
        bits(ctx, "sdpa_decode_split64_bf16", "sdpa_decode_split64_bf16_bits"),
        SOURCE,
        MslVersion::V3_1,
    )?;
    pass.dispatch_at(
        &stage1,
        &[
            q.binding(),
            k_kv.values.binding(),
            v_kv.values.binding(),
            partials.binding(),
            stats.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(len),
            &u32_bytes(splits),
            &u32_bytes(group),
            &scale.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (nq, splits, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[partials, stats])?;
    dispatch_sdpa_decode_combine(
        ctx,
        pass,
        partials,
        stats,
        out,
        DecodeCombine::Plain,
        nq,
        d,
        splits,
    )
}

/// A run of causal queries sharing the decode kernel and split count.
/// `len` includes the last row. The grid's Z dimension indexes the rows.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn sdpa_decode_q8_gated_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: Kv<'_>,
    v: Kv<'_>,
    gate: &Tensor,
    gated_out: &Tensor,
    len: usize,
    rows: usize,
    scale: f32,
    split_scratch: (&Tensor, &Tensor),
) -> Result<()> {
    let format = Kv::pair_format(&k, &v)?;
    let (kvh, max_seq, d) = k.shape();
    let nq = q.numel() / (rows * d);
    if len <= SDPA_SPLIT {
        let name = match (format, rows == 1) {
            (KvFormat::Q8, true) => "sdpa_decode_single_q8_gate",
            (KvFormat::Q8, false) => "sdpa_verify_single_q8_gate",
            (KvFormat::Q4, true) => "sdpa_decode_single_q4_gate",
            (KvFormat::Q4, false) => "sdpa_verify_single_q4_gate",
            (KvFormat::Nvfp4, true) => "sdpa_decode_single_nvfp4_gate",
            (KvFormat::Nvfp4, false) => "sdpa_verify_single_nvfp4_gate",
            (KvFormat::Nvfp4H, true) => "sdpa_decode_single_nvfp4h_gate",
            (KvFormat::Nvfp4H, false) => "sdpa_verify_single_nvfp4h_gate",
            (KvFormat::Bf16, _) => anyhow::bail!("expected quantized KV cache"),
        };
        let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        let mut buffers = vec![
            q.binding(),
            k.values.binding(),
            k.scales()?.binding(),
            v.values.binding(),
            v.scales()?.binding(),
            gate.binding(),
            gated_out.binding(),
        ];
        buffers.extend(Kv::side_bindings(&k, &v));
        return pass.dispatch_at(
            &p,
            &buffers,
            &[
                &u32_bytes(d),
                &u32_bytes(max_seq),
                &u32_bytes(len),
                &u32_bytes(nq / kvh),
                &scale.to_ne_bytes(),
            ],
            Grid::Threadgroups { groups: (nq, 1, rows), threadgroup: (256, 1, 1) },
        );
    }
    if format == KvFormat::Q4 && rows == 1 {
        let (partials, stats) = split_scratch;
        let max_splits = (partials.numel() / (nq * d)).min(stats.numel() / (nq * 2));
        let (kernel, splits, is_fixed128) = q4_split_plan(len, max_splits)?;
        return sdpa_decode_q4_two_pass(
            ctx,
            pass,
            q,
            k,
            v,
            gated_out,
            DecodeCombine::Bf16Gate(gate),
            len,
            scale,
            split_scratch,
            kernel,
            splits,
            is_fixed128,
        );
    }
    let kernel = match (format, rows == 1) {
        (KvFormat::Q8, true) => "sdpa_decode_split64_q8",
        (KvFormat::Q8, false) => "sdpa_verify_split64_q8",
        (KvFormat::Q4, false) => "sdpa_verify_split64_q4",
        (KvFormat::Q4, true) => unreachable!("handled above"),
        (KvFormat::Nvfp4, true) => "sdpa_decode_split64_nvfp4",
        (KvFormat::Nvfp4, false) => "sdpa_verify_split64_nvfp4",
        (KvFormat::Nvfp4H, true) => "sdpa_decode_split64_nvfp4h",
        (KvFormat::Nvfp4H, false) => "sdpa_verify_split64_nvfp4h",
        (KvFormat::Bf16, _) => anyhow::bail!("expected quantized KV cache"),
    };
    sdpa_decode_q8_split_inner(
        ctx,
        pass,
        q,
        k,
        v,
        gated_out,
        Some(gate),
        len,
        rows,
        scale,
        split_scratch,
        SDPA_SPLIT64,
        kernel,
    )
}

/// Chunks of [`sdpa_verify_q8_gated`] as `(start, rows, len)`, where `len`
/// is the last row's causal length. Only the single/split-kernel boundary
/// (`len <= SDPA_SPLIT`) splits a batch: the split kernel takes every row's
/// own causal prefix through its Z dimension and writes empty splits for
/// the shorter rows, so rows past the boundary share one stage-1 dispatch
/// and one combine barrier regardless of 64-key split boundaries.
#[cfg(target_os = "linux")]
fn verify_chunk_plan(pos: usize, m: usize) -> Vec<(usize, usize, usize)> {
    if m == 0 {
        return Vec::new();
    }
    if pos + m <= SDPA_SPLIT {
        return vec![(0, m, pos + m)];
    }
    if pos + 1 > SDPA_SPLIT {
        return vec![(0, m, pos + m)];
    }
    // Straddling the single-kernel boundary: rows up to `SDPA_SPLIT` take
    // the single kernel, the rest the split kernel.
    let first_rows = SDPA_SPLIT - pos;
    vec![(0, first_rows, SDPA_SPLIT), (first_rows, m - first_rows, pos + m)]
}

/// Verify with the same Q8/NVFP4 dequantization, reduction order and gate as
/// single-token decode. Split a batch only where decode changes its tiling
/// (the single/split-kernel boundary at `SDPA_SPLIT` keys).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn sdpa_verify_q8_gated<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    gate: &Tensor,
    out: &Tensor,
    pos: usize,
    scale: f32,
    scratch: &Tensor,
) -> Result<()> {
    let (k, v) = (k_cache.into(), v_cache.into());
    let (kvh, max_seq, d) = k.shape();
    let format = Kv::pair_format(&k, &v)?;
    ensure!(
        matches!(
            format,
            KvFormat::Q8 | KvFormat::Nvfp4 | KvFormat::Nvfp4H | KvFormat::Q4
        ) && (d == 256
            || (format == KvFormat::Q4
                && d > 0
                && d <= 256
                && d.is_multiple_of(KV_Q4_GROUP))),
        "expected Q8/NVFP4 (D=256) or Q4 (D<=256, multiple of {KV_Q4_GROUP}) KV"
    );
    ensure!(q.shape().len() == 3 && q.shape()[2] == d, "expected [M, NQ, D]");
    let (m, nq) = (q.shape()[0], q.shape()[1]);
    ensure!(
        m > 0
            && kvh > 0
            && nq.is_multiple_of(kvh)
            && pos + m <= max_seq
            && pos + m < GQA_FOLD_MIN_CONTEXT,
        "invalid Q8 verify dimensions"
    );
    ensure!(
        [q, gate, out]
            .iter()
            .all(|t| t.dtype() == DType::BF16 && t.numel() == m * nq * d),
        "expected BF16 Q/gate/output"
    );
    let mut offset = 0;
    for (start, rows, len) in verify_chunk_plan(pos, m) {
        let n =
            if len <= SDPA_SPLIT { 0 } else { rows * nq * len.div_ceil(SDPA_SPLIT64) };
        let view = |t: &Tensor| t.view(start * nq * d, &[rows, nq, d]);
        sdpa_decode_q8_gated_rows(
            ctx,
            pass,
            &view(q)?,
            k,
            v,
            &view(gate)?,
            &view(out)?,
            len,
            rows,
            scale,
            (
                &scratch.view(offset, &[n * d])?,
                &scratch.view(offset + n * d, &[n * 2])?,
            ),
        )?;
        offset += n * (d + 2);
    }
    Ok(())
}

/// [`sdpa_decode_split64`] with Qwen4's BF16 output gate
/// `bf16(bf16(attn) / (1 + exp(-bf16(gate))))` folded into the split-combine
/// dispatch (`sdpa_decode_combine_bf16_gate[_bits]`), writing directly to
/// `gated_out` and eliminating the separate `sigmoid_mul_bf16` dispatch and
/// barrier (bit-identical to unfused). Falls back to [`sdpa_decode_split64`] +
/// `sigmoid_mul_bf16` through `out_scratch` when the split path does not apply.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_split64_bf16_gated<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    gate: &Tensor,
    gated_out: &Tensor,
    out_scratch: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: (&Tensor, &Tensor),
) -> Result<()> {
    let (k_kv, v_kv) = (k_cache.into(), v_cache.into());
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    let format = Kv::pair_format(&k_kv, &v_kv)?;
    let (kvh, max_seq, d) = k_kv.shape();
    let nq = q.numel() / d;
    ensure!(
        q.numel() == nq * d
            && gate.numel() == nq * d
            && gated_out.numel() == nq * d
            && out_scratch.numel() == nq * d,
        "q/gate/out shape mismatch"
    );
    ensure!(
        gate.dtype() == DType::BF16
            && gated_out.dtype() == DType::BF16
            && out_scratch.dtype() == DType::BF16,
        "gate/out must be BF16"
    );
    ensure!(kvh > 0 && nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(len > 0, "decode over an empty cache");
    ensure!(len <= max_seq && max_seq <= MAX_SEQ, "len {len} exceeds kernel MAX_SEQ");
    #[cfg(target_os = "linux")]
    if ctx.max_workgroup_invocations() >= 256 {
        let (partials, stats) = split_scratch;
        let splits = len.div_ceil(SDPA_SPLIT64);
        let fits =
            partials.numel() >= nq * splits * d && stats.numel() >= nq * splits * 2;
        if format == KvFormat::Q4 && d > 0 && d <= 256 && d.is_multiple_of(KV_Q4_GROUP)
        {
            return sdpa_decode_q8_gated_rows(
                ctx,
                pass,
                q,
                k_kv,
                v_kv,
                gate,
                gated_out,
                len,
                1,
                scale,
                split_scratch,
            );
        }
        if matches!(format, KvFormat::Q8 | KvFormat::Nvfp4 | KvFormat::Nvfp4H)
            && d == 256
            && len < GQA_FOLD_MIN_CONTEXT
            && (len <= SDPA_SPLIT || fits)
        {
            return sdpa_decode_q8_gated_rows(
                ctx,
                pass,
                q,
                k_kv,
                v_kv,
                gate,
                gated_out,
                len,
                1,
                scale,
                split_scratch,
            );
        }
        let short = len <= SDPA_SPLIT64 && bfloat_kernels(ctx);
        if format == KvFormat::Bf16 && !short && fits && d <= 256 {
            ensure!(
                partials.dtype() == DType::F32 && stats.dtype() == DType::F32,
                "split scratch of {:?}",
                partials.dtype()
            );
            let group = nq / kvh;
            let stage1 = ctx.pipeline(
                bits(ctx, "sdpa_decode_split64_bf16", "sdpa_decode_split64_bf16_bits"),
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &stage1,
                &[
                    q.binding(),
                    k_kv.values.binding(),
                    v_kv.values.binding(),
                    partials.binding(),
                    stats.binding(),
                ],
                &[
                    &u32_bytes(d),
                    &u32_bytes(max_seq),
                    &u32_bytes(len),
                    &u32_bytes(splits),
                    &u32_bytes(group),
                    &scale.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (nq, splits, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
            pass.level_barrier(&[partials, stats])?;
            return dispatch_sdpa_decode_combine(
                ctx,
                pass,
                partials,
                stats,
                gated_out,
                DecodeCombine::Bf16Gate(gate),
                nq,
                d,
                splits,
            );
        }
    }
    sdpa_decode_split64(
        ctx,
        pass,
        q,
        k_kv,
        v_kv,
        out_scratch,
        len,
        scale,
        split_scratch,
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

/// [`sdpa_decode_split64_bf16_gated`] over `m` independent decode rows, running
/// all qualifying BF16 split stage-1 dispatches behind a single level barrier
/// before all stage-2 fused combine+gate dispatches (bit-identical to per-row
/// calls with `m`x fewer barriers).
///
/// Each row reads/writes its own disjoint per-slot slice of `split_partials`,
/// `split_stats`, and `out_scratch` at offset `r * *_per_slot`. Falls back to
/// per-row [`sdpa_decode_split64_bf16_gated`] off Linux, when
/// `max_workgroup_invocations() < 256`, or when any row does not qualify for
/// the BF16 split64 gated path.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_split64_bf16_gated_rows<'c, F>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    caches: F,
    gate: &Tensor,
    gated_out: &Tensor,
    out_scratch: &Tensor,
    out_scratch_stride: usize,
    scale: f32,
    split_partials: &Tensor,
    split_partials_per_slot: usize,
    split_stats: &Tensor,
    split_stats_per_slot: usize,
) -> Result<()>
where
    F: Fn(usize) -> Result<(Kv<'c>, Kv<'c>, usize)>,
{
    ensure!(q.shape().len() == 3, "expected q shape [m, nq, d], got {:?}", q.shape());
    let (m, nq, d) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    ensure!(m >= 1 && nq > 0 && d > 0, "empty attention batch/heads/dim");
    ensure!(
        q.numel() == m * nq * d
            && gate.numel() == m * nq * d
            && gated_out.numel() == m * nq * d
            && out_scratch_stride >= nq * d
            && out_scratch.numel() >= m * out_scratch_stride,
        "q/gate/out shape mismatch"
    );
    ensure!(
        gate.dtype() == DType::BF16
            && gated_out.dtype() == DType::BF16
            && out_scratch.dtype() == DType::BF16,
        "gate/out must be BF16"
    );
    ensure!(
        split_partials.numel() >= m * split_partials_per_slot
            && split_stats.numel() >= m * split_stats_per_slot,
        "split scratch too small for {m} rows"
    );

    let mut rows = Vec::with_capacity(m);
    #[cfg(target_os = "linux")]
    let mut all_bf16_fast = ctx.max_workgroup_invocations() >= 256
        && d <= 256
        && split_partials.dtype() == DType::F32
        && split_stats.dtype() == DType::F32;
    #[cfg(target_os = "linux")]
    let mut all_q4_fast = ctx.max_workgroup_invocations() >= 256
        && d > 0
        && d <= 256
        && d.is_multiple_of(KV_Q4_GROUP)
        && split_partials.dtype() == DType::F32
        && split_stats.dtype() == DType::F32;
    #[cfg(target_os = "linux")]
    let bfloat = all_bf16_fast && bfloat_kernels(ctx);
    #[cfg(target_os = "linux")]
    let max_slot_splits =
        (split_partials_per_slot / (nq * d)).min(split_stats_per_slot / (nq * 2));
    for r in 0..m {
        let (k_kv, v_kv, len) = caches(r)?;
        #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
        let format = Kv::pair_format(&k_kv, &v_kv)?;
        let (kvh, max_seq, kd) = k_kv.shape();
        ensure!(kd == d, "row {r} head dim {kd} does not match q dim {d}");
        ensure!(
            kvh > 0 && nq.is_multiple_of(kvh),
            "NQ {nq} not a multiple of KVH {kvh}"
        );
        ensure!(len > 0, "decode over an empty cache");
        ensure!(
            len <= max_seq && max_seq <= MAX_SEQ,
            "len {len} exceeds kernel MAX_SEQ"
        );
        #[cfg(target_os = "linux")]
        if all_bf16_fast {
            let splits = len.div_ceil(SDPA_SPLIT64);
            let short = len <= SDPA_SPLIT64 && bfloat;
            all_bf16_fast = format == KvFormat::Bf16
                && !short
                && split_partials_per_slot >= nq * splits * d
                && split_stats_per_slot >= nq * splits * 2;
        }
        #[cfg(target_os = "linux")]
        if all_q4_fast {
            all_q4_fast = format == KvFormat::Q4
                && (len <= SDPA_SPLIT || q4_split_plan(len, max_slot_splits).is_ok());
        }
        rows.push((k_kv, v_kv, len));
    }

    #[cfg(target_os = "linux")]
    if all_q4_fast {
        let mut split_rows: Vec<(usize, usize)> = Vec::new();
        for (r, &(k_kv, v_kv, len)) in rows.iter().enumerate() {
            let (kvh, max_seq, _) = k_kv.shape();
            let group = nq / kvh;
            let q_r = q.view(r * nq * d, &[nq, d])?;
            if len <= SDPA_SPLIT {
                let g_r = gate.view(r * nq * d, &[nq, d])?;
                let o_r = gated_out.view(r * nq * d, &[nq, d])?;
                let p = ctx.pipeline(
                    "sdpa_decode_single_q4_gate",
                    SOURCE,
                    MslVersion::V3_1,
                )?;
                pass.dispatch_at(
                    &p,
                    &[
                        q_r.binding(),
                        k_kv.values.binding(),
                        k_kv.scales()?.binding(),
                        v_kv.values.binding(),
                        v_kv.scales()?.binding(),
                        g_r.binding(),
                        o_r.binding(),
                    ],
                    &[
                        &u32_bytes(d),
                        &u32_bytes(max_seq),
                        &u32_bytes(len),
                        &u32_bytes(group),
                        &scale.to_ne_bytes(),
                    ],
                    Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (256, 1, 1) },
                )?;
            } else {
                let (kernel, splits, is_fixed128) =
                    q4_split_plan(len, max_slot_splits)?;
                let sp_r = split_partials
                    .view(r * split_partials_per_slot, &[split_partials_per_slot])?;
                let ss_r = split_stats
                    .view(r * split_stats_per_slot, &[split_stats_per_slot])?;
                let stage1 = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
                let tg_x = if is_fixed128 { 32 } else { 256 };
                pass.dispatch_at(
                    &stage1,
                    &[
                        q_r.binding(),
                        k_kv.values.binding(),
                        k_kv.scales()?.binding(),
                        v_kv.values.binding(),
                        v_kv.scales()?.binding(),
                        sp_r.binding(),
                        ss_r.binding(),
                    ],
                    &[
                        &u32_bytes(d),
                        &u32_bytes(max_seq),
                        &u32_bytes(len),
                        &u32_bytes(splits),
                        &u32_bytes(group),
                        &scale.to_ne_bytes(),
                    ],
                    Grid::Threadgroups {
                        groups: (nq, splits, 1),
                        threadgroup: (tg_x, 1, 1),
                    },
                )?;
                split_rows.push((r, splits));
            }
        }
        if !split_rows.is_empty() {
            pass.level_barrier(&[split_partials, split_stats])?;
            for (r, splits) in split_rows {
                let sp_r = split_partials
                    .view(r * split_partials_per_slot, &[split_partials_per_slot])?;
                let ss_r = split_stats
                    .view(r * split_stats_per_slot, &[split_stats_per_slot])?;
                let g_r = gate.view(r * nq * d, &[nq, d])?;
                let o_r = gated_out.view(r * nq * d, &[nq, d])?;
                dispatch_sdpa_decode_combine(
                    ctx,
                    pass,
                    &sp_r,
                    &ss_r,
                    &o_r,
                    DecodeCombine::Bf16Gate(&g_r),
                    nq,
                    d,
                    splits,
                )?;
            }
        }
        return Ok(());
    }

    #[cfg(target_os = "linux")]
    if all_bf16_fast {
        let stage1 = ctx.pipeline(
            bits(ctx, "sdpa_decode_split64_bf16", "sdpa_decode_split64_bf16_bits"),
            SOURCE,
            MslVersion::V3_1,
        )?;
        for (r, &(k_kv, v_kv, len)) in rows.iter().enumerate() {
            let (kvh, max_seq, _) = k_kv.shape();
            let splits = len.div_ceil(SDPA_SPLIT64);
            let group = nq / kvh;
            let q_r = q.view(r * nq * d, &[nq, d])?;
            let sp_r = split_partials
                .view(r * split_partials_per_slot, &[split_partials_per_slot])?;
            let ss_r =
                split_stats.view(r * split_stats_per_slot, &[split_stats_per_slot])?;
            pass.dispatch_at(
                &stage1,
                &[
                    q_r.binding(),
                    k_kv.values.binding(),
                    v_kv.values.binding(),
                    sp_r.binding(),
                    ss_r.binding(),
                ],
                &[
                    &u32_bytes(d),
                    &u32_bytes(max_seq),
                    &u32_bytes(len),
                    &u32_bytes(splits),
                    &u32_bytes(group),
                    &scale.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (nq, splits, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
        }
        pass.level_barrier(&[split_partials, split_stats])?;
        for (r, &(_, _, len)) in rows.iter().enumerate() {
            let splits = len.div_ceil(SDPA_SPLIT64);
            let sp_r = split_partials
                .view(r * split_partials_per_slot, &[split_partials_per_slot])?;
            let ss_r =
                split_stats.view(r * split_stats_per_slot, &[split_stats_per_slot])?;
            let g_r = gate.view(r * nq * d, &[nq, d])?;
            let o_r = gated_out.view(r * nq * d, &[nq, d])?;
            dispatch_sdpa_decode_combine(
                ctx,
                pass,
                &sp_r,
                &ss_r,
                &o_r,
                DecodeCombine::Bf16Gate(&g_r),
                nq,
                d,
                splits,
            )?;
        }
        return Ok(());
    }

    for (r, &(k_kv, v_kv, len)) in rows.iter().enumerate() {
        let q_r = q.view(r * nq * d, &[nq, d])?;
        let g_r = gate.view(r * nq * d, &[nq, d])?;
        let o_r = gated_out.view(r * nq * d, &[nq, d])?;
        let out_sc_r = out_scratch.view(r * out_scratch_stride, &[nq, d])?;
        let sp_r = split_partials
            .view(r * split_partials_per_slot, &[split_partials_per_slot])?;
        let ss_r =
            split_stats.view(r * split_stats_per_slot, &[split_stats_per_slot])?;
        sdpa_decode_split64_bf16_gated(
            ctx,
            pass,
            &q_r,
            k_kv,
            v_kv,
            &g_r,
            &o_r,
            &out_sc_r,
            len,
            scale,
            (&sp_r, &ss_r),
        )?;
    }
    Ok(())
}

/// [`sdpa_decode_split64`] with Qwen3.6's output gate `bf16(attn) * sigmoid(gate)`
/// folded into the split-combine dispatch (`sdpa_decode_combine_gate[_bits]`),
/// writing F32 directly to `y` and eliminating the separate `qwen36_attn_gate`
/// dispatch and barrier. Falls back to [`sdpa_decode_split64`] + `attn_gate`
/// through `out_scratch` when the split path does not apply.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_split64_gated<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    qg: &Tensor,
    y: &Tensor,
    out_scratch: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: (&Tensor, &Tensor),
) -> Result<()> {
    let (k_kv, v_kv) = (k_cache.into(), v_cache.into());
    let format = Kv::pair_format(&k_kv, &v_kv)?;
    let (kvh, max_seq, d) = k_kv.shape();
    let nq = q.numel() / d;
    ensure!(
        q.numel() == nq * d && out_scratch.numel() == nq * d,
        "q/out shape mismatch"
    );
    ensure!(
        out_scratch.dtype() == DType::BF16,
        "out_scratch must be BF16, got {:?}",
        out_scratch.dtype()
    );
    ensure!(y.numel() == nq * d && y.dtype() == DType::F32, "gated output shape/dtype");
    ensure!(qg.numel() >= nq * 2 * d && qg.dtype() == DType::F32, "qg shape/dtype");
    ensure!(kvh > 0 && nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(len > 0, "decode over an empty cache");
    ensure!(len <= max_seq && max_seq <= MAX_SEQ, "len {len} exceeds kernel MAX_SEQ");
    let (partials, stats) = split_scratch;
    let splits = len.div_ceil(SDPA_SPLIT64);
    let fits = partials.numel() >= nq * splits * d && stats.numel() >= nq * splits * 2;
    // Match `sdpa_decode_split64`'s routing: on matrix-unit devices, short
    // contexts (`len <= SDPA_SPLIT64`) take single-pass `sdpa_decode_bf16`
    // rather than splitting, so the fused path stays bit-identical on every GPU.
    if format == KvFormat::Q4 && d == 256 {
        let max_splits = (partials.numel() / (nq * d)).min(stats.numel() / (nq * 2));
        if let Ok((kernel, splits_q4, is_fixed128)) = q4_split_plan(len, max_splits) {
            return sdpa_decode_q4_two_pass(
                ctx,
                pass,
                q,
                k_kv,
                v_kv,
                y,
                DecodeCombine::F32Gate(qg),
                len,
                scale,
                split_scratch,
                kernel,
                splits_q4,
                is_fixed128,
            );
        }
    }
    let short = len <= SDPA_SPLIT64 && bfloat_kernels(ctx);
    if format == KvFormat::Bf16 && !short && fits && d == 256 {
        ensure!(
            partials.dtype() == DType::F32 && stats.dtype() == DType::F32,
            "split scratch of {:?}",
            partials.dtype()
        );
        let group = nq / kvh;
        let stage1 = ctx.pipeline(
            bits(ctx, "sdpa_decode_split64_bf16", "sdpa_decode_split64_bf16_bits"),
            SOURCE,
            MslVersion::V3_1,
        )?;
        pass.dispatch_at(
            &stage1,
            &[
                q.binding(),
                k_kv.values.binding(),
                v_kv.values.binding(),
                partials.binding(),
                stats.binding(),
            ],
            &[
                &u32_bytes(d),
                &u32_bytes(max_seq),
                &u32_bytes(len),
                &u32_bytes(splits),
                &u32_bytes(group),
                &scale.to_ne_bytes(),
            ],
            Grid::Threadgroups { groups: (nq, splits, 1), threadgroup: (256, 1, 1) },
        )?;
        pass.level_barrier(&[partials, stats])?;
        return dispatch_sdpa_decode_combine(
            ctx,
            pass,
            partials,
            stats,
            y,
            DecodeCombine::F32Gate(qg),
            nq,
            d,
            splits,
        );
    }
    sdpa_decode_split64(
        ctx,
        pass,
        q,
        k_kv,
        v_kv,
        out_scratch,
        len,
        scale,
        split_scratch,
    )?;
    pass.memory_barrier()?;
    crate::kernels::qwen36::attn_gate(ctx, pass, out_scratch, qg, y, 1, nq)
}

/// [`sdpa_decode_split64_gated`] over `m` consecutive verify rows at lengths
/// `pos0 + 1 ..= pos0 + m`. When the split scratch has room for all `m` rows
/// simultaneously (every context up to 64K at `m=4`, zero extra VRAM), all `m`
/// split dispatches run concurrently behind a single barrier before all `m`
/// fused combine+gate dispatches, producing bit-identical results with `m`x
/// fewer barriers.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_split64_gated_batch<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    qg: &Tensor,
    y: &Tensor,
    out_scratch: &Tensor,
    pos0: usize,
    m: usize,
    scale: f32,
    split_scratch: (&Tensor, &Tensor),
) -> Result<()> {
    let (k_kv, v_kv) = (k_cache.into(), v_cache.into());
    sdpa_decode_split64_gated_rows(
        ctx,
        pass,
        q,
        |r| Ok((k_kv, v_kv, pos0 + r + 1)),
        qg,
        y,
        out_scratch,
        m,
        scale,
        split_scratch,
    )
}

/// The same two dispatch levels for independent sessions. Each cache has
/// its own stride and live length. Size scratch slices by the longest row,
/// but combine exactly the splits that each row's first stage wrote.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_decode_split64_gated_rows<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    cache: impl Fn(usize) -> Result<(Kv<'c>, Kv<'c>, usize)>,
    qg: &Tensor,
    y: &Tensor,
    out_scratch: &Tensor,
    m: usize,
    scale: f32,
    split_scratch: (&Tensor, &Tensor),
) -> Result<()> {
    ensure!(m > 0, "empty attention batch");
    let (k, v, first) = cache(0)?;
    let format = Kv::pair_format(&k, &v)?;
    let (kvh, capacity, d) = k.shape();
    ensure!(
        d > 0 && first > 0 && first <= capacity && capacity <= MAX_SEQ,
        "invalid first attention row"
    );
    let nq = q.numel() / (m * d);
    ensure!(
        q.numel() == m * nq * d && kvh > 0 && nq.is_multiple_of(kvh),
        "batch q shape mismatch"
    );
    let (mut shortest, mut longest) = (first, first);
    for r in 1..m {
        let (k, v, len) = cache(r)?;
        let row_format = Kv::pair_format(&k, &v)?;
        let (heads, capacity, dim) = k.shape();
        ensure!(
            row_format == format
                && heads == kvh
                && dim == d
                && len > 0
                && len <= capacity
                && capacity <= MAX_SEQ,
            "incompatible attention row {r}"
        );
        shortest = shortest.min(len);
        longest = longest.max(len);
    }
    let (partials, stats) = split_scratch;
    let max_splits = longest.div_ceil(SDPA_SPLIT64);
    let any_short = shortest <= SDPA_SPLIT64 && bfloat_kernels(ctx);
    let fits_all = partials.numel() >= m * nq * max_splits * d
        && stats.numel() >= m * nq * max_splits * 2;
    if m > 1 && format == KvFormat::Bf16 && !any_short && fits_all && d == 256 {
        ensure!(
            partials.dtype() == DType::F32 && stats.dtype() == DType::F32,
            "split scratch of {:?}",
            partials.dtype()
        );
        let group = nq / kvh;
        let stage1 = ctx.pipeline(
            bits(ctx, "sdpa_decode_split64_bf16", "sdpa_decode_split64_bf16_bits"),
            SOURCE,
            MslVersion::V3_1,
        )?;
        let p_stride = nq * max_splits * d;
        let s_stride = nq * max_splits * 2;
        for r in 0..m {
            let (k_kv, v_kv, len) = cache(r)?;
            let (_, max_seq, _) = k_kv.shape();
            let splits = len.div_ceil(SDPA_SPLIT64);
            let qr = q.view(r * nq * d, &[nq, d])?;
            let pr = partials.view(r * p_stride, &[nq * splits * d])?;
            let sr = stats.view(r * s_stride, &[nq * splits * 2])?;
            pass.dispatch_at(
                &stage1,
                &[
                    qr.binding(),
                    k_kv.values.binding(),
                    v_kv.values.binding(),
                    pr.binding(),
                    sr.binding(),
                ],
                &[
                    &u32_bytes(d),
                    &u32_bytes(max_seq),
                    &u32_bytes(len),
                    &u32_bytes(splits),
                    &u32_bytes(group),
                    &scale.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (nq, splits, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
        }
        pass.level_barrier(&[partials, stats])?;
        for r in 0..m {
            let (_, _, len) = cache(r)?;
            let splits = len.div_ceil(SDPA_SPLIT64);
            let pr = partials.view(r * p_stride, &[nq * splits * d])?;
            let sr = stats.view(r * s_stride, &[nq * splits * 2])?;
            let qgr = qg.view(r * nq * 2 * d, &[nq * 2 * d])?;
            let yr = y.view(r * nq * d, &[nq * d])?;
            dispatch_sdpa_decode_combine(
                ctx,
                pass,
                &pr,
                &sr,
                &yr,
                DecodeCombine::F32Gate(&qgr),
                nq,
                d,
                splits,
            )?;
        }
        return Ok(());
    }
    for r in 0..m {
        if r > 0 {
            pass.memory_barrier()?;
        }
        let qr = q.view(r * nq * d, &[nq, d])?;
        let qgr = qg.view(r * nq * 2 * d, &[nq * 2 * d])?;
        let yr = y.view(r * nq * d, &[nq * d])?;
        let or = out_scratch.view(r * nq * d, &[nq, d])?;
        let (k_kv, v_kv, len) = cache(r)?;
        sdpa_decode_split64_gated(
            ctx,
            pass,
            &qr,
            k_kv,
            v_kv,
            &qgr,
            &yr,
            &or,
            len,
            scale,
            split_scratch,
        )?;
    }
    Ok(())
}

/// [`sdpa_decode`] over a q8 cache: the per-head split kernel for every
/// length (one split up to 256 positions), then the combine.
#[allow(clippy::too_many_arguments)]
fn sdpa_decode_q8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: Kv<'_>,
    v: Kv<'_>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    let (_, _, d) = k.shape();
    ensure!(d == 256, "the q8 decode kernel is written for D=256, not {d}");
    // The folded and fixed-block routes have no q8 kernel: dense decode
    // never reaches their lengths with this model (a checkpoint with a
    // bigger indexer budget would, and fails here instead of reading q8
    // bytes as bf16).
    ensure!(
        len < GQA_FOLD_MIN_CONTEXT,
        "q8 dense decode covers lengths below {GQA_FOLD_MIN_CONTEXT}, not {len}"
    );
    ensure!(len > 0, "decode over an empty cache");
    let Some(split_scratch) = split_scratch else {
        anyhow::bail!("q8 decode needs the split scratch")
    };
    sdpa_decode_q8_split(
        ctx,
        pass,
        q,
        k,
        v,
        out,
        len,
        scale,
        split_scratch,
        SDPA_SPLIT,
        "sdpa_decode_split_q8",
    )
}

#[allow(clippy::too_many_arguments)]
fn sdpa_decode_nvfp4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: Kv<'_>,
    v: Kv<'_>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    let (_, _, d) = k.shape();
    ensure!(d == 256, "the nvfp4 decode kernel is written for D=256, not {d}");
    ensure!(
        len < GQA_FOLD_MIN_CONTEXT,
        "nvfp4 dense decode covers lengths below {GQA_FOLD_MIN_CONTEXT}, not {len}"
    );
    ensure!(len > 0, "decode over an empty cache");
    let Some(split_scratch) = split_scratch else {
        anyhow::bail!("nvfp4 decode needs the split scratch")
    };
    sdpa_decode_q8_split(
        ctx,
        pass,
        q,
        k,
        v,
        out,
        len,
        scale,
        split_scratch,
        SDPA_SPLIT,
        if k.side.is_some() {
            "sdpa_decode_split_nvfp4h"
        } else {
            "sdpa_decode_split_nvfp4"
        },
    )
}

/// Chooses the stage-1 Q4 split kernel `(name, splits, is_fixed128)` that fits
/// within `max_splits` scratch slots: 64-key splits first, then 256-key splits,
/// then fixed 128 strided splits for arbitrary contexts up to [`MAX_SEQ`].
fn q4_split_plan(len: usize, max_splits: usize) -> Result<(&'static str, usize, bool)> {
    let splits64 = len.div_ceil(SDPA_SPLIT64);
    if splits64 <= max_splits {
        return Ok(("sdpa_decode_split64_q4", splits64, false));
    }
    let splits256 = len.div_ceil(SDPA_SPLIT);
    if splits256 <= max_splits {
        return Ok(("sdpa_decode_split_q4", splits256, false));
    }
    if SDPA_MLX_BLOCKS <= max_splits {
        return Ok(("sdpa_decode_fixed128_q4", SDPA_MLX_BLOCKS, true));
    }
    anyhow::bail!(
        "q4 decode split scratch too small: {max_splits} splits available for len={len}"
    )
}

/// Runs stage-1 Q4 split decode (`split64`, `split`, or `fixed128`) followed by
/// the shared combine (optionally folding a BF16 or F32 output gate).
#[allow(clippy::too_many_arguments)]
fn sdpa_decode_q4_two_pass(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: Kv<'_>,
    v: Kv<'_>,
    out: &Tensor,
    combine: DecodeCombine<'_>,
    len: usize,
    scale: f32,
    (partials, stats): (&Tensor, &Tensor),
    kernel: &'static str,
    splits: usize,
    is_fixed128: bool,
) -> Result<()> {
    let (kvh, max_seq, d) = k.shape();
    let nq = q.numel() / d;
    ensure!(
        d > 0 && d <= 256 && d.is_multiple_of(KV_Q4_GROUP),
        "q4 decode requires 0 < D <= 256 divisible by {KV_Q4_GROUP}, not {d}"
    );
    ensure!(len > 0 && len <= max_seq && max_seq <= MAX_SEQ, "invalid q4 len {len}");
    ensure!(
        partials.numel() >= nq * splits * d && partials.dtype() == DType::F32,
        "q4 split partials scratch too small"
    );
    ensure!(
        stats.numel() >= nq * splits * 2 && stats.dtype() == DType::F32,
        "q4 split stats scratch too small"
    );
    let stage1 = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    let tg_x = if is_fixed128 { 32 } else { 256 };
    pass.dispatch_at(
        &stage1,
        &[
            q.binding(),
            k.values.binding(),
            k.scales()?.binding(),
            v.values.binding(),
            v.scales()?.binding(),
            partials.binding(),
            stats.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(len),
            &u32_bytes(splits),
            &u32_bytes(nq / kvh),
            &scale.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (nq, splits, 1), threadgroup: (tg_x, 1, 1) },
    )?;
    pass.level_barrier(&[partials, stats])?;
    dispatch_sdpa_decode_combine(
        ctx, pass, partials, stats, out, combine, nq, d, splits,
    )
}

/// [`sdpa_decode`] over an affine Q4 block-32 cache: 1-pass up to 256 keys
/// (zero scratch), or fused 2-pass (`split64`, `split256`, or `fixed128`) for
/// arbitrary contexts up to [`MAX_SEQ`] and any `D <= 256` divisible by 32.
#[allow(clippy::too_many_arguments)]
fn sdpa_decode_q4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: Kv<'_>,
    v: Kv<'_>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    let (kvh, max_seq, d) = k.shape();
    let nq = q.numel() / d;
    ensure!(
        d > 0 && d <= 256 && d.is_multiple_of(KV_Q4_GROUP),
        "the q4 decode kernel requires 0 < D <= 256 divisible by {KV_Q4_GROUP}, not {d}"
    );
    ensure!(len > 0, "decode over an empty cache");
    if len <= SDPA_SPLIT {
        let pipeline =
            ctx.pipeline("sdpa_decode_single_q4", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[
                q.binding(),
                k.values.binding(),
                k.scales()?.binding(),
                v.values.binding(),
                v.scales()?.binding(),
                out.binding(),
            ],
            &[
                &u32_bytes(d),
                &u32_bytes(max_seq),
                &u32_bytes(len),
                &u32_bytes(nq / kvh),
                &scale.to_ne_bytes(),
            ],
            Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (256, 1, 1) },
        );
    }
    let Some((partials, stats)) = split_scratch else {
        anyhow::bail!("q4 decode past {SDPA_SPLIT} keys needs split scratch")
    };
    let max_splits = (partials.numel() / (nq * d)).min(stats.numel() / (nq * 2));
    let (kernel, splits, is_fixed128) = q4_split_plan(len, max_splits)?;
    sdpa_decode_q4_two_pass(
        ctx,
        pass,
        q,
        k,
        v,
        out,
        DecodeCombine::Plain,
        len,
        scale,
        (partials, stats),
        kernel,
        splits,
        is_fixed128,
    )
}

/// [`sdpa_decode_q8`] with splits of `split` keys through the kernel of
/// that split (`sdpa_decode_split_q8`: 256, `sdpa_decode_split64_q8`: 64).
#[allow(clippy::too_many_arguments)]
fn sdpa_decode_q8_split(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: Kv<'_>,
    v: Kv<'_>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: (&Tensor, &Tensor),
    split: usize,
    kernel: &'static str,
) -> Result<()> {
    sdpa_decode_q8_split_inner(
        ctx,
        pass,
        q,
        k,
        v,
        out,
        None,
        len,
        1,
        scale,
        split_scratch,
        split,
        kernel,
    )
}

#[allow(clippy::too_many_arguments)]
fn sdpa_decode_q8_split_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: Kv<'_>,
    v: Kv<'_>,
    out: &Tensor,
    bf16_gate: Option<&Tensor>,
    len: usize,
    rows: usize,
    scale: f32,
    (partials, stats): (&Tensor, &Tensor),
    split: usize,
    kernel: &'static str,
) -> Result<()> {
    let (kvh, max_seq, d) = k.shape();
    let nq = q.numel() / d;
    let format = Kv::pair_format(&k, &v)?;
    if format == KvFormat::Q4 {
        ensure!(
            d > 0 && d <= 256 && d.is_multiple_of(KV_Q4_GROUP),
            "the q4 decode kernel requires 0 < D <= 256 divisible by {KV_Q4_GROUP}, not {d}"
        );
    } else {
        ensure!(d == 256, "the q8 decode kernel is written for D=256, not {d}");
    }
    ensure!(len > 0, "decode over an empty cache");
    ensure!(q.numel() == nq * d && out.numel() == nq * d, "q/out shape mismatch");
    ensure!(kvh > 0 && nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(len <= max_seq && max_seq <= MAX_SEQ, "len {len} exceeds kernel MAX_SEQ");
    ensure!(v.shape() == (kvh, max_seq, d), "k/v cache shapes differ");
    let splits = len.div_ceil(split);
    ensure!(
        partials.numel() >= nq * splits * d && partials.dtype() == DType::F32,
        "split partials scratch too small"
    );
    ensure!(
        stats.numel() >= nq * splits * 2 && stats.dtype() == DType::F32,
        "split stats scratch too small"
    );
    let stage1 = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    let mut buffers = vec![
        q.binding(),
        k.values.binding(),
        k.scales()?.binding(),
        v.values.binding(),
        v.scales()?.binding(),
        partials.binding(),
        stats.binding(),
    ];
    buffers.extend(Kv::side_bindings(&k, &v));
    pass.dispatch_at(
        &stage1,
        &buffers,
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(len),
            &u32_bytes(splits),
            &u32_bytes(nq / rows / kvh),
            &scale.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (nq / rows, splits, rows),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.level_barrier(&[partials, stats])?;
    let combine = match bf16_gate {
        Some(gate) => DecodeCombine::Bf16Gate(gate),
        None => DecodeCombine::Plain,
    };
    dispatch_sdpa_decode_combine(
        ctx, pass, partials, stats, out, combine, nq, d, splits,
    )
}

/// Causal GQA SDPA over BF16 K/V caches (`[kvh, max_seq, D]`) with arbitrary
/// `m >= 1`, `D <= 256`, optional `sliding_window`, and optional
/// `logit_softcap` (`cap * tanh(clamp(s / cap, -20.0, 20.0))` when `cap > 0`).
/// Uses streaming online softmax with no context-length shared-memory cap.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_masked_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &KvCache,
    v_cache: &KvCache,
    out: &Tensor,
    base_pos: usize,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> Result<()> {
    let kv_fmt = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    ensure!(
        kv_fmt == KvFormat::Bf16,
        "sdpa_masked_bf16 expects KvFormat::Bf16, got {kv_fmt:?}"
    );
    let (kvh, max_seq, d) = k_cache.kv().shape();
    ensure!(d > 0 && d <= 256, "sdpa_masked_bf16 expects 0 < D <= 256, got {d}");
    ensure!(
        q.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "sdpa_masked_bf16 expects BF16 q and out"
    );
    ensure!(
        q.shape().len() == 3 && out.shape() == q.shape(),
        "sdpa_masked_bf16 expects matching [m, nq, D] q and out"
    );
    let (m, nq, qd) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    ensure!(
        m > 0 && nq > 0 && qd == d,
        "sdpa_masked_bf16 q shape {:?} incompatible with cache D={d}",
        q.shape()
    );
    ensure!(kvh > 0 && nq.is_multiple_of(kvh), "nq {nq} not a multiple of kvh {kvh}");
    let end = base_pos
        .checked_add(m)
        .ok_or_else(|| anyhow::anyhow!("sdpa_masked_bf16 position overflow"))?;
    ensure!(end <= max_seq, "positions {base_pos}+{m} exceed max_seq {max_seq}");
    ensure!(
        nq <= 65535 && m <= 65535,
        "sdpa_masked_bf16 grid ({nq}, {m}) exceeds limit"
    );
    let window = sliding_window.unwrap_or(0);
    let window_u32 = if window >= max_seq { 0 } else { window };
    let cap = logit_softcap.unwrap_or(0.0);
    let pipeline = ctx.pipeline("sdpa_masked_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            k_cache.values.binding(),
            v_cache.values.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(base_pos),
            &u32_bytes(nq),
            &u32_bytes(nq / kvh),
            &scale.to_ne_bytes(),
            &u32_bytes(window_u32),
            &cap.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (nq, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Causal GQA SDPA over affine Q4 block-32 K/V caches (`[kvh, max_seq, D]`)
/// with arbitrary `m >= 1`, `D <= 256` divisible by 32, optional
/// `sliding_window`, and optional `logit_softcap`.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_masked_q4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &KvCache,
    v_cache: &KvCache,
    out: &Tensor,
    base_pos: usize,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> Result<()> {
    let kv_fmt = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    ensure!(
        kv_fmt == KvFormat::Q4,
        "sdpa_masked_q4 expects KvFormat::Q4, got {kv_fmt:?}"
    );
    let (kvh, max_seq, d) = k_cache.kv().shape();
    ensure!(
        d > 0 && d <= 256 && d.is_multiple_of(KV_Q4_GROUP),
        "sdpa_masked_q4 expects 0 < D <= 256 divisible by {KV_Q4_GROUP}, got {d}"
    );
    ensure!(
        q.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "sdpa_masked_q4 expects BF16 q and out"
    );
    ensure!(
        q.shape().len() == 3 && out.shape() == q.shape(),
        "sdpa_masked_q4 expects matching [m, nq, D] q and out"
    );
    let (m, nq, qd) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    ensure!(
        m > 0 && nq > 0 && qd == d,
        "sdpa_masked_q4 q shape {:?} incompatible with cache D={d}",
        q.shape()
    );
    ensure!(kvh > 0 && nq.is_multiple_of(kvh), "nq {nq} not a multiple of kvh {kvh}");
    let end = base_pos
        .checked_add(m)
        .ok_or_else(|| anyhow::anyhow!("sdpa_masked_q4 position overflow"))?;
    ensure!(end <= max_seq, "positions {base_pos}+{m} exceed max_seq {max_seq}");
    ensure!(nq <= 65535 && m <= 65535, "sdpa_masked_q4 grid ({nq}, {m}) exceeds limit");
    let window = sliding_window.unwrap_or(0);
    let window_u32 = if window >= max_seq { 0 } else { window };
    let cap = logit_softcap.unwrap_or(0.0);
    let pipeline = ctx.pipeline("sdpa_masked_q4", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            k_cache.values.binding(),
            k_cache.kv().scales()?.binding(),
            v_cache.values.binding(),
            v_cache.kv().scales()?.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(base_pos),
            &u32_bytes(nq),
            &u32_bytes(nq / kvh),
            &scale.to_ne_bytes(),
            &u32_bytes(window_u32),
            &cap.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (nq, m, 1), threadgroup: (256, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/attention.rs"]
pub(crate) mod tests;
