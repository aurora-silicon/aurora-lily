//! GLM 5.3 Flash kernels (`vulkan/glm53.comp`): GEMV over GGUF blocks with
//! f32 activations, routed experts, the router, hyper-connections, Kimi delta
//! attention, the DSA latent cache and attention, the pooled indexer.
//! The CPU reference is `crate::glm53::reference`.

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::grouped_moe::{GroupTiles, Grouping};
#[cfg(target_os = "linux")]
use crate::kernels::linear::env_opt_rows_124;
use crate::kernels::linear::{
    ActDType, CmatKquantRawMode, GpuCaps, LinearDispatchKey, aligned_offset,
    cmat_q4_k_enabled, cmat_q8_0_enabled, env_usize_min1, g16_kernels_enabled,
    gemv_max_rows_gguf, glm53_cmat_bf16_enabled, kquant_raw_layout,
    q8_ozaki_enabled as linear_q8_ozaki_enabled, q8_repack_use_sk4,
    repack_q4k_enabled as linear_repack_q4k_enabled,
    repack_q8_enabled as linear_repack_q8_enabled, repacked_q4_k_fits_i32,
    repacked_q8_0_fits_i32, u16_weight_fits_i32, vec_rows_fit_i32,
};
use crate::kernels::moe_dispatch::{
    grouped_max_tiles, pair_row_shift, select_r128_tile,
};
use crate::kernels::projection::{row_chunks, with_outputs};
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// The kernels are GLSL only so far: on macOS the Metal versions remain to
/// be written, and `ctx.pipeline` with this empty source fails there.
const SOURCE: &str = "";

/// Rows of activations a GEMV takes at once.
pub const GEMV_MAX_ROWS: usize = 4;

/// Rows a wide GEMV takes at once (single weight read for verify passes and
/// draft blocks up to 8 rows: Q8_0, F16, BF16, F32, Q4_K, Q5_K, Q6_K, Q2_K,
/// IQ2_XXS, and IQ4_XS on G13..G16); other types take [`GEMV_MAX_ROWS`].
pub const GEMV_MAX_ROWS_WIDE: usize = 8;

/// Rows a Linux matrix-unit wide-verify or cooperative-matrix GEMV takes in
/// a single weight read (`g16_gemv_q8_0_r1_m1..16` and Q4_K/Q8_0/BF16 `cmat`,
/// matching `VERIFY = 16` packed verify batches).
pub const GEMV_MAX_ROWS_VERIFY: usize = 16;

/// Rows a GEMV over weights of `ty` takes at once.
pub fn gemv_max_rows(ty: GgmlType) -> usize {
    gemv_max_rows_gguf(ty)
}

/// Storage layout of a [`QWeight`] tensor on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum QWeightLayout {
    /// Standard GGUF row-major block layout.
    #[default]
    RowMajor,
    /// NAX 16x32 tile-repacked `Q8_0`: `[ceil(rows / 16), cols / 32]` tiles of
    /// 544 bytes (`32 * uvec4` lane-ordered signed `int8` weights for `MatB`
    /// followed by `16 * u16` `f16` block scales). Zero extra bytes when
    /// `rows % 16 == 0`.
    Q8_0NaxTile16x32,
    /// NAX 16x32 tile-repacked `Q4_K`: `[ceil(rows / 16), cols / 32]` tiles of
    /// 320 bytes (one 32-element Q4_K sub-block across 16 output rows:
    /// `32 * uvec2` lane-ordered 4-bit nibbles for `MatB` followed by
    /// `16 * f16x2` pre-decoded `(d_eff, m_eff)` pairs). Uses ~11% extra bytes
    /// over raw `Q4_K` (320 vs 288 bytes per 16x32 tile when `rows % 16 == 0`).
    Q4KNaxTile16x32,
}

/// Whether load-time `Q8_0` NAX-tile repacking is enabled (CLI flag or
/// `LILY_REPACK_Q8=1`).
pub fn repack_q8_enabled(flag: bool) -> bool {
    linear_repack_q8_enabled(flag)
}

/// Whether load-time `Q4_K` NAX-tile repacking is enabled (CLI flag or
/// `LILY_REPACK_Q4K=1`).
pub fn repack_q4k_enabled(flag: bool) -> bool {
    linear_repack_q4k_enabled(flag)
}

/// Byte size of a `Q8_0NaxTile16x32` weight buffer for `rows` x `cols`.
pub fn repack_q8_0_nax_tile_bytes(cols: usize, rows: usize) -> Result<usize> {
    ensure!(
        cols >= 32 && cols.is_multiple_of(32),
        "repacked Q8_0 requires cols >= 32 and cols % 32 == 0, got {cols}"
    );
    let n_tiles = rows.div_ceil(16);
    let n_blocks = cols / 32;
    n_tiles
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(544))
        .ok_or_else(|| anyhow::anyhow!("repacked Q8_0 size overflow for {rows}x{cols}"))
}

/// Byte size of a `Q4KNaxTile16x32` weight buffer for `rows` x `cols`.
pub fn repack_q4_k_nax_tile_bytes(cols: usize, rows: usize) -> Result<usize> {
    ensure!(
        cols >= 256 && cols.is_multiple_of(256),
        "repacked Q4_K requires cols >= 256 and cols % 256 == 0, got {cols}"
    );
    let n_tiles = rows.div_ceil(16);
    let n_blocks = cols / 32;
    n_tiles
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(320))
        .ok_or_else(|| anyhow::anyhow!("repacked Q4_K size overflow for {rows}x{cols}"))
}

/// A GGUF weight on the GPU: `rows` rows of `cols` values of `ty`, read in
/// place (`t` is a byte view, I8, over the mapped file or a test upload) or
/// repacked at load time (`layout == QWeightLayout::Q8_0NaxTile16x32`).
#[derive(Clone)]
pub struct QWeight {
    pub t: Tensor,
    pub ty: GgmlType,
    pub cols: usize,
    pub rows: usize,
    pub row_bytes: usize,
    pub layout: QWeightLayout,
    /// Native MLX/oMLX packed weight (`None` for GGUF weights).
    pub mlx: Option<crate::weights::QuantWeights>,
    /// Optional runtime LoRA adapter (`None` when `--lora` is not passed).
    pub lora: Option<crate::lora::LoraAttachment>,
}

impl QWeight {
    pub fn new(t: Tensor, ty: GgmlType, cols: usize, rows: usize) -> Result<Self> {
        let row_bytes = ty.row_bytes(cols)?;
        ensure!(
            t.byte_len() >= rows * row_bytes,
            "{} bytes hold no {rows} rows of {cols} {ty:?}",
            t.byte_len()
        );
        Ok(Self {
            t,
            ty,
            cols,
            rows,
            row_bytes,
            layout: QWeightLayout::RowMajor,
            mlx: None,
            lora: None,
        })
    }

    /// Wraps a native MLX/oMLX [`QuantWeights`](crate::weights::QuantWeights)
    /// tensor (affine `bits ∈ {2, 3, 4, 5, 6, 8}` or OCP MXFP8 `gs = 32`) so it
    /// can execute directly through Lily's F32-graph kernel dispatchers with
    /// zero GGUF repacking.
    ///
    /// Leaves the GGUF byte view empty (`t = codes.view(0, &[0])`, `row_bytes = 0`)
    /// so any unguarded GGUF kernel immediately fails validation instead of
    /// reading packed MLX codes as raw F32 words.
    pub fn from_mlx(qw: crate::weights::QuantWeights) -> Result<Self> {
        let (rows, cols) = crate::kernels::mlx_f32::quant_dims(&qw)?;
        let empty = qw.codes.view(0, &[0])?;
        let lora = qw.lora.clone();
        Ok(Self {
            t: empty,
            ty: GgmlType::F32,
            cols,
            rows,
            row_bytes: 0,
            layout: QWeightLayout::RowMajor,
            mlx: Some(qw),
            lora,
        })
    }

    /// Wraps a `Q8_0NaxTile16x32` repacked GPU tensor (16-byte aligned).
    pub fn new_repacked_q8_0(t: Tensor, cols: usize, rows: usize) -> Result<Self> {
        let need = repack_q8_0_nax_tile_bytes(cols, rows)?;
        ensure!(
            t.byte_len() >= need,
            "{} bytes hold no repacked Q8_0 {rows}x{cols} (need {need})",
            t.byte_len()
        );
        ensure!(
            t.binding().1.is_multiple_of(16),
            "repacked Q8_0 buffer must be 16-byte aligned"
        );
        let row_bytes = GgmlType::Q8_0.row_bytes(cols)?;
        Ok(Self {
            t,
            ty: GgmlType::Q8_0,
            cols,
            rows,
            row_bytes,
            layout: QWeightLayout::Q8_0NaxTile16x32,
            mlx: None,
            lora: None,
        })
    }

    /// Wraps a `Q4KNaxTile16x32` repacked GPU tensor (16-byte aligned).
    pub fn new_repacked_q4_k(t: Tensor, cols: usize, rows: usize) -> Result<Self> {
        let need = repack_q4_k_nax_tile_bytes(cols, rows)?;
        ensure!(
            t.byte_len() >= need,
            "{} bytes hold no repacked Q4_K {rows}x{cols} (need {need})",
            t.byte_len()
        );
        ensure!(
            t.binding().1.is_multiple_of(16),
            "repacked Q4_K buffer must be 16-byte aligned"
        );
        let row_bytes = GgmlType::Q4K.row_bytes(cols)?;
        Ok(Self {
            t,
            ty: GgmlType::Q4K,
            cols,
            rows,
            row_bytes,
            layout: QWeightLayout::Q4KNaxTile16x32,
            mlx: None,
            lora: None,
        })
    }

    /// Uploads raw blocks (tests).
    pub fn from_bytes(
        ctx: &MetalContext,
        bytes: &[u8],
        ty: GgmlType,
        cols: usize,
        rows: usize,
    ) -> Result<Self> {
        Self::new(
            Tensor::from_bytes(ctx, bytes, &[bytes.len()], DType::I8)?,
            ty,
            cols,
            rows,
        )
    }
}

/// The two-weight-rows BF16 GEMV of `m` (2 to 8) activation rows.
fn gemv_bf16_r2_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 7] = [
        "glm53_gemv_bf16_r2_m2",
        "glm53_gemv_bf16_r2_m3",
        "glm53_gemv_bf16_r2_m4",
        "glm53_gemv_bf16_r2_m5",
        "glm53_gemv_bf16_r2_m6",
        "glm53_gemv_bf16_r2_m7",
        "glm53_gemv_bf16_r2_m8",
    ];
    ensure!((2..=8).contains(&m), "two-row BF16 GEMV of {m} rows");
    Ok(NAMES[m - 2])
}

/// Multi-input two-weight-rows BF16 GEMV of `m` (1 to 8) activation rows.
fn gemv_bf16_x3_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 8] = [
        "glm53_gemv_bf16_x3_m1",
        "glm53_gemv_bf16_x3_m2",
        "glm53_gemv_bf16_x3_m3",
        "glm53_gemv_bf16_x3_m4",
        "glm53_gemv_bf16_x3_m5",
        "glm53_gemv_bf16_x3_m6",
        "glm53_gemv_bf16_x3_m7",
        "glm53_gemv_bf16_x3_m8",
    ];
    ensure!((1..=8).contains(&m), "multi-input BF16 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// The two-weight-rows Q8_0 GEMV of `m` (1 to 8) activation rows.
fn gemv_r2_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 8] = [
        "glm53_gemv_q8_0_r2_m1",
        "glm53_gemv_q8_0_r2_m2",
        "glm53_gemv_q8_0_r2_m3",
        "glm53_gemv_q8_0_r2_m4",
        "glm53_gemv_q8_0_r2_m5",
        "glm53_gemv_q8_0_r2_m6",
        "glm53_gemv_q8_0_r2_m7",
        "glm53_gemv_q8_0_r2_m8",
    ];
    ensure!((1..=8).contains(&m), "two-row GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// Selects the `shaderInt8` Q8_0 GEMV kernel family (`LILY_GLM53_Q8_MODE`:
/// `base`, `r1`, `r4`, or `r2`). Unset defaults to `base` for `m <= 4`
/// (measured faster on M5 Max Gemma-4 and GLM-5.3 decode) and `r4` for `m > 4`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Q8GemvMode {
    R1,
    R4,
    R2,
    Base,
}

fn glm53_q8_gemv_mode(m: usize) -> Q8GemvMode {
    static OVERRIDE: std::sync::OnceLock<Option<Q8GemvMode>> =
        std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("LILY_GLM53_Q8_MODE").ok().as_deref() {
            None | Some("") => None,
            Some("r1") => Some(Q8GemvMode::R1),
            Some("r4") => Some(Q8GemvMode::R4),
            Some("r2") => Some(Q8GemvMode::R2),
            Some("base") => Some(Q8GemvMode::Base),
            Some(other) => {
                eprintln!(
                    "LILY_GLM53_Q8_MODE={other}: unknown value (expected r1, r4, r2, or base), using default"
                );
                None
            }
        }
    });
    ov.unwrap_or(if m <= 4 { Q8GemvMode::Base } else { Q8GemvMode::R4 })
}

/// Hardware `shaderInt8` one-weight-row-per-subgroup Q8_0 GEMV of `m` (1 to
/// 4) activation rows.
fn gemv_q8_0_r1_i8_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; GEMV_MAX_ROWS] = [
        "glm53_gemv_q8_0_r1_i8_m1",
        "glm53_gemv_q8_0_r1_i8_m2",
        "glm53_gemv_q8_0_r1_i8_m3",
        "glm53_gemv_q8_0_r1_i8_m4",
    ];
    ensure!((1..=GEMV_MAX_ROWS).contains(&m), "one-row int8 Q8_0 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// Hardware `shaderInt8` two-weight-rows Q8_0 GEMV of `m` (1 to 8) activation rows.
fn gemv_r2_i8_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 8] = [
        "glm53_gemv_q8_0_r2_i8_m1",
        "glm53_gemv_q8_0_r2_i8_m2",
        "glm53_gemv_q8_0_r2_i8_m3",
        "glm53_gemv_q8_0_r2_i8_m4",
        "glm53_gemv_q8_0_r2_i8_m5",
        "glm53_gemv_q8_0_r2_i8_m6",
        "glm53_gemv_q8_0_r2_i8_m7",
        "glm53_gemv_q8_0_r2_i8_m8",
    ];
    ensure!((1..=8).contains(&m), "two-row int8 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// Hardware `shaderInt8` four-weight-rows Q8_0 GEMV of `m` (1 to 8) activation rows.
fn gemv_q8_0_r4_i8_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 8] = [
        "glm53_gemv_q8_0_r4_i8_m1",
        "glm53_gemv_q8_0_r4_i8_m2",
        "glm53_gemv_q8_0_r4_i8_m3",
        "glm53_gemv_q8_0_r4_i8_m4",
        "glm53_gemv_q8_0_r4_i8_m5",
        "glm53_gemv_q8_0_r4_i8_m6",
        "glm53_gemv_q8_0_r4_i8_m7",
        "glm53_gemv_q8_0_r4_i8_m8",
    ];
    ensure!((1..=8).contains(&m), "four-row int8 Q8_0 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// Streaming two-weight-rows F16 GEMV of `m` (1 to 8) activation rows.
fn gemv_f16_r2_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 8] = [
        "glm53_gemv_f16_r2_m1",
        "glm53_gemv_f16_r2_m2",
        "glm53_gemv_f16_r2_m3",
        "glm53_gemv_f16_r2_m4",
        "glm53_gemv_f16_r2_m5",
        "glm53_gemv_f16_r2_m6",
        "glm53_gemv_f16_r2_m7",
        "glm53_gemv_f16_r2_m8",
    ];
    ensure!((1..=8).contains(&m), "two-row F16 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// The generic `glm53_gemv_*` kernel of a type and row count (`m` in
/// `1..=generic_gemv_max_rows(ty)`: the count is a compile-time constant of
/// each kernel). IQ4_XS takes `m = 5..=8` only through `g16_gemv_iq4_xs_m*`
/// on G13..G16 and chunks to `<= 4` rows elsewhere.
fn gemv_name(ty: GgmlType, m: usize) -> Result<&'static str> {
    macro_rules! rows {
        ($t:literal) => {
            [
                concat!("glm53_gemv_", $t, "_m1"),
                concat!("glm53_gemv_", $t, "_m2"),
                concat!("glm53_gemv_", $t, "_m3"),
                concat!("glm53_gemv_", $t, "_m4"),
            ]
        };
    }
    macro_rules! wide_rows {
        ($t:literal) => {
            [
                concat!("glm53_gemv_", $t, "_m5"),
                concat!("glm53_gemv_", $t, "_m6"),
                concat!("glm53_gemv_", $t, "_m7"),
                concat!("glm53_gemv_", $t, "_m8"),
            ]
        };
    }
    const NAMES: [[&str; GEMV_MAX_ROWS]; 20] = [
        rows!("q8_0"),
        rows!("q4_k"),
        rows!("q2_k"),
        rows!("iq2_xxs"),
        rows!("bf16"),
        rows!("f32"),
        rows!("f16"),
        rows!("q4_0"),
        rows!("q5_k"),
        rows!("q6_k"),
        rows!("iq4_nl"),
        rows!("iq2_s"),
        rows!("mxfp4"),
        rows!("nvfp4"),
        rows!("q2_0"),
        rows!("iq2_xs"),
        rows!("iq3_xxs"),
        rows!("iq1_s"),
        rows!("iq4_xs"),
        rows!("iq1_m"),
    ];
    if m > GEMV_MAX_ROWS {
        const WIDE: [[&str; 4]; 9] = [
            wide_rows!("q8_0"),
            wide_rows!("f16"),
            wide_rows!("bf16"),
            wide_rows!("f32"),
            wide_rows!("q4_k"),
            wide_rows!("q5_k"),
            wide_rows!("q6_k"),
            wide_rows!("q2_k"),
            wide_rows!("iq2_xxs"),
        ];
        ensure!(m <= gemv_max_rows(ty), "GEMV of {m} rows over {ty:?}");
        let t = match ty {
            GgmlType::Q8_0 => 0,
            GgmlType::F16 => 1,
            GgmlType::Bf16 => 2,
            GgmlType::F32 => 3,
            GgmlType::Q4K => 4,
            GgmlType::Q5K => 5,
            GgmlType::Q6K => 6,
            GgmlType::Q2K => 7,
            GgmlType::Iq2Xxs => 8,
            // IQ4_XS takes eight rows only through `g16_gemv_iq4_xs_m*`;
            // elsewhere `gemv_dispatch` chunks it to four rows.
            _ => anyhow::bail!("no {m}-row glm53_gemv over {ty:?}"),
        };
        return Ok(WIDE[t][m - GEMV_MAX_ROWS - 1]);
    }
    ensure!((1..=GEMV_MAX_ROWS).contains(&m), "GEMV of {m} rows");
    let t = match ty {
        GgmlType::Q8_0 => 0,
        GgmlType::Q4K => 1,
        GgmlType::Q2K => 2,
        GgmlType::Iq2Xxs => 3,
        GgmlType::Bf16 => 4,
        GgmlType::F32 => 5,
        GgmlType::F16 => 6,
        GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            anyhow::bail!("no GEMV over {ty:?}")
        }
        GgmlType::Q4_0 => 7,
        GgmlType::Q5K => 8,
        GgmlType::Q6K => 9,
        GgmlType::Iq4Nl => 10,
        GgmlType::Iq2S => 11,
        GgmlType::Mxfp4 => 12,
        GgmlType::Nvfp4 => 13,
        GgmlType::Q2_0 => 14,
        GgmlType::Iq2Xs => 15,
        GgmlType::Iq3Xxs => 16,
        GgmlType::Iq1S => 17,
        GgmlType::Iq4Xs => 18,
        GgmlType::Iq1M => 19,
    };
    Ok(NAMES[t][m - 1])
}

fn g16_wide_enabled() -> bool {
    g16_kernels_enabled()
}

fn cmat_bf16_dispatch_enabled() -> bool {
    glm53_cmat_bf16_enabled()
}

fn cmat_q4_k_dispatch_enabled() -> bool {
    cmat_q4_k_enabled()
}

fn cmat_q8_0_dispatch_enabled() -> bool {
    cmat_q8_0_enabled()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmatQ8F32Mode {
    /// `LILY_GLM53_CMAT_Q8_F32=0` (or `LILY_CMAT_Q8_0=0`): keep legacy `r2` /
    /// `r4` / BF16 `cmat_q8_0` and Ozaki-only `WideVerify`.
    Off,
    /// `LILY_GLM53_CMAT_Q8_F32=m9`: route only `Standard` Q8_0 at `m = 9..=16`
    /// through `glm53_cmat_q8_0_f32_*`, keeping `m = 1..=8` and `R2` on scalar.
    M9,
    /// Default (`1`, `m5`, or unset): route `Standard` and `R2` Q8_0
    /// (`rows >= cmat_q8_0_f32_min_rows()`, default `512`, override via
    /// `LILY_GLM53_CMAT_Q8_MIN_ROWS`) through `glm53_cmat_q8_0_f32_*`
    /// for `m = 5..=16`, keeping `m = 1..=4` on peak-bandwidth scalar decode
    /// (`528–653 GB/s` on M5 Max); leave `WideVerify` on `LILY_Q8_OZAKI` / `r1`.
    M5,
    /// `LILY_GLM53_CMAT_Q8_F32=all`: route `Standard` and `R2` Q8_0 through
    /// `glm53_cmat_q8_0_f32_*` across all `m = 1..=16`.
    All,
    /// `LILY_GLM53_CMAT_Q8_F32=verify`: like `M5`, and also route `WideVerify`
    /// Q8_0 (`cols >= 1024`, any `rows >= 1`, `m = 5..=16`) through
    /// `glm53_cmat_q8_0_f32_*` for A/B testing against PR #213's Ozaki kernel.
    Verify,
}

fn cmat_q8_0_f32_mode() -> CmatQ8F32Mode {
    static MODE: std::sync::OnceLock<CmatQ8F32Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if !cmat_q8_0_dispatch_enabled() {
            return CmatQ8F32Mode::Off;
        }
        match std::env::var("LILY_GLM53_CMAT_Q8_F32").ok().as_deref() {
            Some("0") => CmatQ8F32Mode::Off,
            Some("m9") => CmatQ8F32Mode::M9,
            Some("all") => CmatQ8F32Mode::All,
            Some("verify") => CmatQ8F32Mode::Verify,
            _ => CmatQ8F32Mode::M5,
        }
    })
}

#[cfg(test)]
fn cmat_q8_0_f32_enabled() -> bool {
    cfg!(target_os = "linux") && cmat_q8_0_f32_mode() != CmatQ8F32Mode::Off
}

fn cmat_q8_0_f32_min_m(mode: GemvMode) -> Option<usize> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    match (cmat_q8_0_f32_mode(), mode) {
        (CmatQ8F32Mode::Off, _) => None,
        (CmatQ8F32Mode::M9, GemvMode::Standard) => Some(GEMV_MAX_ROWS_WIDE + 1),
        (CmatQ8F32Mode::M9, _) => None,
        (CmatQ8F32Mode::M5, GemvMode::Standard | GemvMode::R2) => Some(5),
        (CmatQ8F32Mode::M5, GemvMode::WideVerify) => None,
        (CmatQ8F32Mode::All, GemvMode::Standard | GemvMode::R2) => Some(1),
        (CmatQ8F32Mode::All, GemvMode::WideVerify) => None,
        (CmatQ8F32Mode::Verify, _) => Some(5),
    }
}

fn cmat_q4_k_raw_mode() -> CmatKquantRawMode {
    static MODE: std::sync::OnceLock<CmatKquantRawMode> = std::sync::OnceLock::new();
    // Measured on M5 Max (2026-12-20): `raw_sk8` beats scalar `g16_gemv_q4_k_r4_m*`
    // on every shape at `m >= 8` (1.20x-3.52x at m=8, 2.31x-6.91x at m=16) and
    // beats legacy `cmat_q4_k_n16_sk4` by up to 1.71x, whereas scalar wins large
    // shapes (`5120x5120`, `15360x5120`, `5120x17408`) at `m <= 5`.
    *MODE.get_or_init(|| {
        CmatKquantRawMode::from_env(
            "LILY_GLM53_CMAT_Q4K_RAW",
            cmat_q4_k_dispatch_enabled(),
            CmatKquantRawMode::M8,
        )
    })
}

fn cmat_q5_k_raw_mode() -> CmatKquantRawMode {
    static MODE: std::sync::OnceLock<CmatKquantRawMode> = std::sync::OnceLock::new();
    // Measured on M5 Max (2026-12-20): `raw_sk8` beats both scalar (1.34x-1.70x)
    // and Gemma-4 `q8x` (1.08x-1.23x) at `m >= 8` (2.0x-3.36x at m=16).
    *MODE.get_or_init(|| {
        CmatKquantRawMode::from_env(
            "LILY_GLM53_CMAT_Q5K_RAW",
            true,
            CmatKquantRawMode::M8,
        )
    })
}

fn cmat_q6_k_raw_mode() -> CmatKquantRawMode {
    static MODE: std::sync::OnceLock<CmatKquantRawMode> = std::sync::OnceLock::new();
    // Measured on M5 Max (2026-12-20): `raw_sk8` beats scalar on every shape
    // from `m = 4` upward (1.23x-1.31x at m=5, 1.83x-2.14x at m=8, 3.62x-4.11x
    // at m=16).
    *MODE.get_or_init(|| {
        CmatKquantRawMode::from_env(
            "LILY_GLM53_CMAT_Q6K_RAW",
            true,
            CmatKquantRawMode::M5,
        )
    })
}

fn cmat_kquant_raw_mode(ty: GgmlType) -> CmatKquantRawMode {
    match ty {
        GgmlType::Q4K => cmat_q4_k_raw_mode(),
        GgmlType::Q5K => cmat_q5_k_raw_mode(),
        GgmlType::Q6K => cmat_q6_k_raw_mode(),
        _ => CmatKquantRawMode::Off,
    }
}

fn cmat_kquant_raw_min_m(ty: GgmlType, mode: GemvMode) -> Option<usize> {
    if !cfg!(target_os = "linux") || mode != GemvMode::Standard {
        return None;
    }
    cmat_kquant_raw_mode(ty).min_m()
}

fn cmat_kquant_raw_layout(ty: GgmlType) -> Option<(usize, usize)> {
    kquant_raw_layout(ty).map(|(_, block_bytes, align)| (block_bytes, align))
}

fn cmat_kquant_raw_variant(ty: GgmlType, _rows: usize, cols: usize) -> CmatKernel {
    // Strictly per-weight selection so grouped and standalone dispatches run
    // the exact same kernel and pairwise Split-K reduction order. Measured on
    // M5 Max (2026-12-20): `sk8` beats `sk4` across all tested `cols >= 512`
    // shapes for Q4_K, Q5_K, and Q6_K (up to 1.6x on smaller-N matrices), while
    // `cols == 256` only has 1 superblock (4 Q4/Q5 pairs) so `sk4` avoids 4
    // idle subgroups.
    let sk4 = cols < 512;
    let name = match (ty, sk4) {
        (GgmlType::Q4K, true) => "glm53_cmat_q4_k_raw_n16_sk4",
        (GgmlType::Q4K, false) => "glm53_cmat_q4_k_raw_n16_sk8",
        (GgmlType::Q5K, true) => "glm53_cmat_q5_k_raw_n16_sk4",
        (GgmlType::Q5K, false) => "glm53_cmat_q5_k_raw_n16_sk8",
        (GgmlType::Q6K, true) => "glm53_cmat_q6_k_raw_n16_sk4",
        (GgmlType::Q6K, false) => "glm53_cmat_q6_k_raw_n16_sk8",
        _ => unreachable!("unsupported raw cmat k-quant type {ty:?}"),
    };
    CmatKernel { name, rows_per_wg: 16, tg: if sk4 { 128 } else { 256 } }
}

const CMAT_KQUANT_RAW_DISPATCH_MIN_ROWS: usize = 512;

fn cmat_kquant_raw_weight_ok(
    w: &QWeight,
    ty: GgmlType,
    k: usize,
    min_rows: usize,
) -> bool {
    let Some((block_bytes, align)) = cmat_kquant_raw_layout(ty) else {
        return false;
    };
    w.ty == ty
        && w.rows >= min_rows
        && w.cols == k
        && k >= 256
        && k.is_multiple_of(256)
        && (k / 256).checked_mul(block_bytes) == Some(w.row_bytes)
        && w.t.binding().1.is_multiple_of(align)
        && cmat_quant_fits_u16(w)
        && u32::try_from(w.rows).is_ok()
}

fn cmat_kquant_raw_max_rows_ok(
    ctx: &MetalContext,
    w: &QWeight,
    mode: GemvMode,
) -> bool {
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || cmat_kquant_raw_min_m(w.ty, mode).is_none()
    {
        return false;
    }
    cmat_kquant_raw_weight_ok(w, w.ty, w.cols, CMAT_KQUANT_RAW_DISPATCH_MIN_ROWS)
        && u32::try_from(w.cols).is_ok()
        && u32::try_from(w.row_bytes).is_ok()
        && ctx.max_workgroup_invocations()
            >= cmat_kquant_raw_variant(w.ty, w.rows, w.cols).tg
}

/// Whether `gemma4::model::proj_q8` should bypass `q8x` so the entire `Q5_K`
/// projection set runs through `glm53_cmat_q5_k_raw_n16_*` from F32 inputs.
/// Bypasses when `LILY_GLM53_CMAT_Q5K_RAW` is `m8` (default), `m5`, `m3`, or
/// `all`; `0`/`off` and `m9` keep `q8x` for `m <= 8`.
pub fn cmat_q5_k_raw_takes(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> bool {
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || sets.is_empty()
        || !aligned_offset(x, 4)
    {
        return false;
    }
    let mode = cmat_q5_k_raw_mode();
    if !matches!(
        mode,
        CmatKquantRawMode::M8
            | CmatKquantRawMode::M5
            | CmatKquantRawMode::M3
            | CmatKquantRawMode::All
    ) {
        return false;
    }
    let Some(min_m) = mode.min_m() else {
        return false;
    };
    if !(min_m..=GEMV_MAX_ROWS_VERIFY).contains(&m) {
        return false;
    }
    let cols = sets[0].0.cols;
    if u32::try_from(cols).is_err()
        || u32::try_from(sets[0].0.row_bytes).is_err()
        || !vec_rows_fit_i32(m, cols, 4)
    {
        return false;
    }
    sets.iter().all(|(w, _)| {
        cmat_kquant_raw_weight_ok(
            w,
            GgmlType::Q5K,
            cols,
            CMAT_KQUANT_RAW_DISPATCH_MIN_ROWS,
        ) && ctx.max_workgroup_invocations()
            >= cmat_kquant_raw_variant(GgmlType::Q5K, w.rows, w.cols).tg
    })
}

fn cmat_q8_0_f32_variant(rows: usize, cols: usize) -> CmatKernel {
    // Select strictly by each weight's own `(rows, cols)` (never by `m` or by
    // aggregate multi-set width) so standalone and grouped dispatches always
    // run the exact same kernel and pairwise Split-K reduction order.
    // On M5 Max, `sk8` beats `sk4` by 17–19% for deep `cols >= 4096` (and small
    // `rows < 1024`), while `sk4` beats `sk8` by ~6% for wide `K = 1024..2048`.
    if rows >= 1024 && cols < 4096 {
        CmatKernel { name: "glm53_cmat_q8_0_f32_n16_sk4", rows_per_wg: 16, tg: 128 }
    } else {
        CmatKernel { name: "glm53_cmat_q8_0_f32_n16_sk8", rows_per_wg: 16, tg: 256 }
    }
}

fn cmat_q8_0_f32_weight_ok(w: &QWeight, k: usize, min_rows: usize) -> bool {
    w.mlx.is_none()
        && w.ty == GgmlType::Q8_0
        && w.layout == QWeightLayout::RowMajor
        && w.rows >= min_rows
        && w.cols == k
        && k >= 32
        && k.is_multiple_of(32)
        && (k / 32).checked_mul(34) == Some(w.row_bytes)
        && w.t.binding().1.is_multiple_of(2)
        && cmat_quant_fits_u16(w)
        && u32::try_from(w.rows).is_ok()
}

const CMAT_Q8_0_F32_DEFAULT_MIN_ROWS: usize = 512;

fn cmat_q8_0_f32_min_rows() -> usize {
    static MIN_ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_ROWS.get_or_init(|| {
        env_usize_min1("LILY_GLM53_CMAT_Q8_MIN_ROWS", CMAT_Q8_0_F32_DEFAULT_MIN_ROWS)
    })
}

/// Ensures repacked `Q8_0NaxTile16x32` 32-bit `uvec2` indices stay within
/// signed 32-bit range (`i32::MAX`, ~17 GiB per tensor).
pub(crate) fn repacked_q8_0_fits_u32(w: &QWeight) -> bool {
    repacked_q8_0_fits_i32(w.rows, w.cols)
}

/// Ensures repacked `Q4KNaxTile16x32` 32-bit `uvec2` indices stay within
/// signed 32-bit range (`i32::MAX`, ~17 GiB per tensor).
pub(crate) fn repacked_q4_k_fits_u32(w: &QWeight) -> bool {
    repacked_q4_k_fits_i32(w.rows, w.cols)
}

fn cmat_q8_0_repacked_f32_variant(
    _rows: usize,
    _cols: usize,
    m: usize,
    mode: GemvMode,
) -> CmatKernel {
    if m == 1 && mode == GemvMode::Standard {
        return CmatKernel {
            name: "glm53_gemv_q8_0_repacked_m1_sk4",
            rows_per_wg: 16,
            tg: 128,
        };
    }
    if q8_repack_use_sk4() {
        CmatKernel {
            name: "glm53_cmat_q8_0_repacked_f32_n16_sk4",
            rows_per_wg: 16,
            tg: 128,
        }
    } else {
        CmatKernel {
            name: "glm53_cmat_q8_0_repacked_f32_n16_sk8",
            rows_per_wg: 16,
            tg: 256,
        }
    }
}

/// CPU reference repacker from raw GGUF `Q8_0` (`[rows, cols]`) to
/// `Q8_0NaxTile16x32` 544-byte tiles.
pub fn repack_q8_0_nax_tile_cpu(
    raw: &[u8],
    cols: usize,
    rows: usize,
) -> Result<Vec<u8>> {
    let row_bytes = GgmlType::Q8_0.row_bytes(cols)?;
    ensure!(
        raw.len() >= rows * row_bytes,
        "raw Q8_0 len {} < {rows} * {row_bytes}",
        raw.len()
    );
    let out_bytes = repack_q8_0_nax_tile_bytes(cols, rows)?;
    let mut out = vec![0u8; out_bytes];
    let n_tiles = rows.div_ceil(16);
    let n_blocks = cols / 32;
    for nt in 0..n_tiles {
        for blk in 0..n_blocks {
            let tile_base = (nt * n_blocks + blk) * 544;
            for lane in 0..32usize {
                let lane_row = (lane & 6) | ((lane >> 1) & 8);
                let lane_col = ((lane & 1) << 2) | (lane & 8);
                let q_dst = tile_base + lane * 16;
                for c in 0..4usize {
                    let r = nt * 16 + lane_col + c;
                    if r < rows {
                        let b = r * row_bytes + blk * 34;
                        out[q_dst + c] = raw[b + 2 + lane_row];
                        out[q_dst + 4 + c] = raw[b + 2 + lane_row + 1];
                        out[q_dst + 8 + c] = raw[b + 2 + 16 + lane_row];
                        out[q_dst + 12 + c] = raw[b + 2 + 16 + lane_row + 1];
                    }
                }
            }
            let d_dst = tile_base + 512;
            for r_in in 0..16usize {
                let r = nt * 16 + r_in;
                if r < rows {
                    let b = r * row_bytes + blk * 34;
                    out[d_dst + 2 * r_in] = raw[b];
                    out[d_dst + 2 * r_in + 1] = raw[b + 1];
                }
            }
        }
    }
    Ok(out)
}

/// Repacks a row-major `Q8_0` [`QWeight`] into an existing 16-byte-aligned
/// `dst_t` slice (at least [`repack_q8_0_nax_tile_bytes`] bytes) on `pass`.
pub fn repack_q8_0_nax_tile_into(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &QWeight,
    dst_t: Tensor,
) -> Result<QWeight> {
    ensure!(
        src.ty == GgmlType::Q8_0 && src.layout == QWeightLayout::RowMajor,
        "repack_q8_0_nax_tile requires row-major Q8_0, got {:?} {:?}",
        src.ty,
        src.layout
    );
    ensure!(
        src.cols >= 32
            && src.cols.is_multiple_of(32)
            && (src.cols / 32).checked_mul(34) == Some(src.row_bytes),
        "repack_q8_0_nax_tile incompatible Q8_0 row layout"
    );
    ensure!(
        src.t.binding().1.is_multiple_of(2),
        "repack_q8_0_nax_tile source must be 2-byte aligned"
    );
    ensure!(
        u32::try_from(src.rows).is_ok()
            && u32::try_from(src.cols).is_ok()
            && u32::try_from(src.row_bytes).is_ok(),
        "repack_q8_0_nax_tile dimensions exceed u32"
    );
    let mut dst = QWeight::new_repacked_q8_0(dst_t, src.cols, src.rows)?;
    dst.lora = src.lora.clone();
    let pipeline =
        ctx.pipeline("glm53_repack_q8_0_nax16x32", SOURCE, MslVersion::V3_1)?;
    let n_blocks = src.cols / 32;
    let n_tiles = src.rows.div_ceil(16);
    pass.dispatch_at(
        &pipeline,
        &[src.t.binding(), dst.t.binding()],
        &[&u32_bytes(src.rows), &u32_bytes(src.cols), &u32_bytes(src.row_bytes)],
        Grid::Threadgroups { groups: (n_blocks, n_tiles, 1), threadgroup: (32, 1, 1) },
    )?;
    Ok(dst)
}

/// Repacks a row-major `Q8_0` [`QWeight`] into a freshly allocated
/// `Q8_0NaxTile16x32` GPU weight on `pass`.
pub fn repack_q8_0_nax_tile(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &QWeight,
) -> Result<QWeight> {
    let out_bytes = repack_q8_0_nax_tile_bytes(src.cols, src.rows)?;
    let buf = ctx.new_buffer_uninit(out_bytes)?;
    let dst_t = Tensor::from_buffer(buf, &[out_bytes], DType::I8)?;
    repack_q8_0_nax_tile_into(ctx, pass, src, dst_t)
}

/// CPU reference repacker from raw GGUF `Q4_K` (`[rows, cols]`) to
/// `Q4KNaxTile16x32` 320-byte tiles (mirrors `glm53_repack_q4_k_nax16x32`).
pub fn repack_q4_k_nax_tile_cpu(
    raw: &[u8],
    cols: usize,
    rows: usize,
) -> Result<Vec<u8>> {
    let row_bytes = GgmlType::Q4K.row_bytes(cols)?;
    ensure!(
        raw.len() >= rows * row_bytes,
        "raw Q4_K len {} < {rows} * {row_bytes}",
        raw.len()
    );
    let out_bytes = repack_q4_k_nax_tile_bytes(cols, rows)?;
    let mut out = vec![0u8; out_bytes];
    let n_tiles = rows.div_ceil(16);
    let n_blocks = cols / 32;
    let f16 = |b: &[u8], at: usize| -> f32 {
        half::f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
    };
    for nt in 0..n_tiles {
        for blk in 0..n_blocks {
            let tile_base = (nt * n_blocks + blk) * 320;
            let j = blk & 7;
            let sb = blk >> 3;
            let shift = (j & 1) * 4;
            let qoff = 16 + ((j >> 1) * 32);
            for lane in 0..32usize {
                let lane_row = (lane & 6) | ((lane >> 1) & 8);
                let lane_col = ((lane & 1) << 2) | (lane & 8);
                let mut word = [0u32; 2];
                let mut de = [0f32; 4];
                let mut me = [0f32; 4];
                for c in 0..4usize {
                    let r = nt * 16 + lane_col + c;
                    if r < rows {
                        let b = r * row_bytes + sb * 144;
                        let (sc, mn) =
                            crate::gguf::q4_k_scale_min(j, &raw[b + 4..b + 16]);
                        de[c] = f16(raw, b) * f32::from(sc);
                        me[c] = f16(raw, b + 2) * f32::from(mn);
                        for (h, packed) in word.iter_mut().enumerate() {
                            let l0 = lane_row + h * 16;
                            let n_lo = (raw[b + qoff + l0] >> shift) & 15;
                            let n_hi = (raw[b + qoff + l0 + 1] >> shift) & 15;
                            *packed |= u32::from(n_lo) << ((c >> 1) * 8 + (c & 1) * 4);
                            *packed |=
                                u32::from(n_hi) << (16 + (c >> 1) * 8 + (c & 1) * 4);
                        }
                    }
                }
                let dst = tile_base + lane * 8;
                out[dst..dst + 4].copy_from_slice(&word[0].to_le_bytes());
                out[dst + 4..dst + 8].copy_from_slice(&word[1].to_le_bytes());
                if lane_row == 0 {
                    // f16x2 (d_eff, m_eff) pairs, two rows per uvec2 slot.
                    let sdst = tile_base + 256 + (lane_col / 2) * 8;
                    for k in 0..2usize {
                        let lo = u32::from(half::f16::from_f32(de[2 * k]).to_bits())
                            | (u32::from(half::f16::from_f32(me[2 * k]).to_bits())
                                << 16);
                        let hi =
                            u32::from(half::f16::from_f32(de[2 * k + 1]).to_bits())
                                | (u32::from(
                                    half::f16::from_f32(me[2 * k + 1]).to_bits(),
                                ) << 16);
                        out[sdst + k * 8..sdst + k * 8 + 4]
                            .copy_from_slice(&lo.to_le_bytes());
                        out[sdst + k * 8 + 4..sdst + k * 8 + 8]
                            .copy_from_slice(&hi.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Repacks a row-major `Q4_K` [`QWeight`] into an existing 16-byte-aligned
/// `dst_t` slice (at least [`repack_q4_k_nax_tile_bytes`] bytes) on `pass`.
pub fn repack_q4_k_nax_tile_into(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &QWeight,
    dst_t: Tensor,
) -> Result<QWeight> {
    ensure!(
        src.ty == GgmlType::Q4K && src.layout == QWeightLayout::RowMajor,
        "repack_q4_k_nax_tile requires row-major Q4_K, got {:?} {:?}",
        src.ty,
        src.layout
    );
    ensure!(
        src.cols >= 256
            && src.cols.is_multiple_of(256)
            && (src.cols / 256).checked_mul(144) == Some(src.row_bytes),
        "repack_q4_k_nax_tile incompatible Q4_K row layout"
    );
    ensure!(
        src.t.binding().1.is_multiple_of(2),
        "repack_q4_k_nax_tile source must be 2-byte aligned"
    );
    ensure!(
        u32::try_from(src.rows).is_ok()
            && u32::try_from(src.cols).is_ok()
            && u32::try_from(src.row_bytes).is_ok(),
        "repack_q4_k_nax_tile dimensions exceed u32"
    );
    let mut dst = QWeight::new_repacked_q4_k(dst_t, src.cols, src.rows)?;
    dst.lora = src.lora.clone();
    let pipeline =
        ctx.pipeline("glm53_repack_q4_k_nax16x32", SOURCE, MslVersion::V3_1)?;
    let n_blocks = src.cols / 32;
    let n_tiles = src.rows.div_ceil(16);
    pass.dispatch_at(
        &pipeline,
        &[src.t.binding(), dst.t.binding()],
        &[&u32_bytes(src.rows), &u32_bytes(src.cols), &u32_bytes(src.row_bytes)],
        Grid::Threadgroups { groups: (n_blocks, n_tiles, 1), threadgroup: (32, 1, 1) },
    )?;
    Ok(dst)
}

/// Repacks a row-major `Q4_K` [`QWeight`] into a freshly allocated
/// `Q4KNaxTile16x32` GPU weight on `pass`.
pub fn repack_q4_k_nax_tile(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &QWeight,
) -> Result<QWeight> {
    let out_bytes = repack_q4_k_nax_tile_bytes(src.cols, src.rows)?;
    let buf = ctx.new_buffer_uninit(out_bytes)?;
    let dst_t = Tensor::from_buffer(buf, &[out_bytes], DType::I8)?;
    repack_q4_k_nax_tile_into(ctx, pass, src, dst_t)
}

/// Minimum scratch bytes for raw K-quant (`Q4_K` / `Q5_K` / `Q6_K`) F32-I/O
/// INT8 NAX prefill (`glm53_quant_f32_to_i8_g32_a_qs_m32` +
/// `glm53_i8_{q4_k,q5_k,q6_k}_sets_*`): `aq_a` codes plus 256-byte-aligned
/// `am_a` (`sx`) and `qs_a` (`qsum`) F32 buffers.
#[cfg(target_os = "linux")]
pub(crate) fn i8_kquant_scratch_bytes(m: usize, k: usize) -> Option<usize> {
    if !k.is_multiple_of(32) || m == 0 || k == 0 {
        return None;
    }
    let m_pad = m.div_ceil(16).checked_mul(16)?;
    let aq_bytes = m_pad.checked_mul(k)?;
    let am_off = aq_bytes.checked_add(255)? & !255;
    let meta_bytes = m_pad.checked_mul(k / 32)?.checked_mul(4)?;
    let qs_off = am_off.checked_add(meta_bytes)?.checked_add(255)? & !255;
    qs_off.checked_add(meta_bytes)
}

/// Whether `w` can execute through the raw K-quant F32-I/O INT8 NAX kernels
/// in `glm53_kquant_i8.comp` (`Q4_K`, `Q5_K`, or `Q6_K`, row-major,
/// `K >= 256 && K % 256 == 0`, 2-byte aligned).
#[cfg(target_os = "linux")]
pub(crate) fn i8_kquant_raw_takes(w: &QWeight) -> bool {
    w.mlx.is_none()
        && w.layout == QWeightLayout::RowMajor
        && matches!(w.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
        && w.cols >= 256
        && w.cols.is_multiple_of(256)
        && w.ty.row_bytes(w.cols).ok() == Some(w.row_bytes)
        && w.t.binding().1.is_multiple_of(2)
        && u32::try_from(w.rows).is_ok()
        && u32::try_from(w.cols).is_ok()
        && u32::try_from(w.row_bytes).is_ok()
}

/// Quantizes F32 `x_f32 [m, k]` once via `glm53_quant_f32_to_i8_g32_a_qs_m32`
/// into `scratch` and dispatches raw `Q4_K` / `Q5_K` / `Q6_K` weights (in
/// compatible groups of up to 4 sets) through `glm53_kquant_i8.comp`, writing
/// F32 outputs.
///
/// Requires `ctx.matrix16_int8()`, `m >= 16`, `k >= 256 && k % 256 == 0`,
/// `scratch` aligned to 16 bytes with at least
/// [`i8_kquant_scratch_bytes`]`(m, k)` bytes, and `x_f32` aligned to 4 bytes.
#[cfg(target_os = "linux")]
pub(crate) fn dispatch_i8_kquant_raw_sets_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    scratch: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
) -> Result<()> {
    ensure!(!sets.is_empty(), "i8 kquant raw sets empty");
    ensure!(
        ctx.matrix16_int8(),
        "i8 kquant raw GEMM requires 16x16x16 INT8 cooperative matrices"
    );
    let k = sets[0].0.cols;
    ensure!(m >= 16, "i8 kquant raw GEMM requires m >= 16, got {m}");
    ensure!(
        k >= 256 && k.is_multiple_of(256),
        "i8 kquant raw GEMM requires K % 256 == 0, got {k}"
    );
    ensure!(
        x_f32.dtype() == DType::F32
            && x_f32.numel() >= m * k
            && aligned_offset(x_f32, 4),
        "i8 kquant raw F32 input invalid"
    );
    let need = i8_kquant_scratch_bytes(m, k)
        .ok_or_else(|| anyhow::anyhow!("invalid i8 kquant scratch shape {m}x{k}"))?;
    ensure!(
        scratch.byte_len() >= need && aligned_offset(scratch, 16),
        "i8 kquant scratch {} (aligned={}) insufficient for {need}",
        scratch.byte_len(),
        aligned_offset(scratch, 16)
    );
    let m16 = m.div_ceil(16);
    let k32 = k / 32;
    ensure!(
        m16.checked_mul(k32)
            .and_then(|v| v.checked_mul(32))
            .is_some_and(|v| v <= i32::MAX as usize),
        "i8 kquant tile index overflow for {m}x{k}"
    );
    crate::kernels::ensure_disjoint(x_f32, scratch, "glm53 quant_i8_kq x/scratch")?;
    let m_pad = m16 * 16;
    let am_off = (m_pad * k + 255) & !255;
    let meta_bytes = m_pad * k32 * 4;
    let qs_off = (am_off + meta_bytes + 255) & !255;
    let (sbuf, sbase) = scratch.binding();
    let aq = (sbuf, sbase);
    let am = (sbuf, sbase + am_off);
    let qs = (sbuf, sbase + qs_off);

    let q_pipe =
        ctx.pipeline("glm53_quant_f32_to_i8_g32_a_qs_m32", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &q_pipe,
        &[x_f32.binding(), aq, am, qs],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (k32, m.div_ceil(32), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    let use_m16 = m <= 16;
    let (tile_n, groups_y, tg) = if use_m16 {
        (16usize, m16, 32usize)
    } else {
        (64usize, m.div_ceil(64), 128usize)
    };
    for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
        if !sets.iter().any(|&(w, _)| w.ty == ty) {
            continue;
        }
        let name = match (ty, use_m16) {
            (GgmlType::Q4K, false) => "glm53_i8_q4_k_sets_m64n64",
            (GgmlType::Q4K, true) => "glm53_i8_q4_k_sets_m16",
            (GgmlType::Q5K, false) => "glm53_i8_q5_k_sets_m64n64",
            (GgmlType::Q5K, true) => "glm53_i8_q5_k_sets_m16",
            (GgmlType::Q6K, false) => "glm53_i8_q6_k_sets_m64n64",
            (GgmlType::Q6K, true) => "glm53_i8_q6_k_sets_m16",
            _ => continue,
        };
        let gemm_pipe = ctx.pipeline(name, SOURCE, MslVersion::V4_0)?;
        let matching: Vec<(&QWeight, &Tensor)> =
            sets.iter().copied().filter(|&(w, _)| w.ty == ty).collect();
        let row_bytes = matching[0].0.row_bytes;
        for chunk in matching.chunks(4) {
            let w0b = chunk[0].0.t.binding();
            let y0b = chunk[0].1.binding();
            let mut w_binds = [w0b; 4];
            let mut y_binds = [y0b; 4];
            let mut ns = [0usize; 4];
            let mut groups_x = 0usize;
            for (s, &(w, y)) in chunk.iter().enumerate() {
                ensure!(
                    i8_kquant_raw_takes(w) && w.cols == k && w.row_bytes == row_bytes,
                    "i8 kquant raw weight mismatch for {ty:?}"
                );
                check_f32(&[y])?;
                ensure!(
                    y.numel() >= m * w.rows && aligned_offset(y, 4),
                    "i8 kquant raw output invalid"
                );
                crate::kernels::ensure_disjoint(scratch, y, "i8 kquant raw scratch/y")?;
                crate::kernels::ensure_disjoint(&w.t, y, "i8 kquant raw w/y")?;
                w_binds[s] = w.t.binding();
                y_binds[s] = y.binding();
                ns[s] = w.rows;
                groups_x += w.rows.div_ceil(tile_n);
            }
            let params = [
                &u32_bytes(k)[..],
                &u32_bytes(m),
                &u32_bytes(ns[0]),
                &u32_bytes(ns[1]),
                &u32_bytes(ns[2]),
                &u32_bytes(ns[3]),
                &u32_bytes(row_bytes),
            ];
            pass.dispatch_at(
                &gemm_pipe,
                &[
                    aq, am, qs, w_binds[0], w_binds[1], w_binds[2], w_binds[3],
                    y_binds[0], y_binds[1], y_binds[2], y_binds[3],
                ],
                &params,
                Grid::Threadgroups {
                    groups: (groups_x, groups_y, 1),
                    threadgroup: (tg, 1, 1),
                },
            )?;
        }
    }
    Ok(())
}

fn cmat_q8_0_f32_max_rows_ok(ctx: &MetalContext, w: &QWeight, mode: GemvMode) -> bool {
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || cmat_q8_0_f32_min_m(mode).is_none()
    {
        return false;
    }
    let (min_rows, min_cols) = match mode {
        GemvMode::WideVerify => (1usize, 1024usize),
        GemvMode::R2 | GemvMode::Standard => (cmat_q8_0_f32_min_rows(), 32usize),
    };
    w.cols >= min_cols
        && cmat_q8_0_f32_weight_ok(w, w.cols, min_rows)
        && u32::try_from(w.cols).is_ok()
        && u32::try_from(w.row_bytes).is_ok()
        && ctx.max_workgroup_invocations() >= cmat_q8_0_f32_variant(w.rows, w.cols).tg
}

/// On Apple G13..G16 (`ctx.g16()`) or Linux matrix-unit GPUs for wide Q4_K and Q8_0,
/// the `gemv_g16.comp` kernel of a type, row count, width and activation layout,
/// plus `(rows_per_tg, threads_per_tg)`; `None` keeps `glm53_gemv`.
fn g16_gemv_name(
    ctx: &MetalContext,
    ty: GgmlType,
    cols: usize,
    m: usize,
    max_rows: usize,
    layout: GemvLayout,
    mode: GemvMode,
) -> Option<(&'static str, usize, usize)> {
    let GemvLayout { x_group, x_row_stride, .. } = layout;
    if cfg!(target_os = "linux")
        && ctx.matrix_units()
        && g16_wide_enabled()
        && x_row_stride.is_multiple_of(4)
        && GEMV_MAX_ROWS_VERIFY
            .checked_mul(x_row_stride / 4)
            .and_then(|v| v.checked_add(12))
            .and_then(|v| i32::try_from(v).ok())
            .is_some()
    {
        if ty == GgmlType::Q8_0
            && mode == GemvMode::WideVerify
            && cols >= 1024
            && cols.is_multiple_of(32)
            && (1..=GEMV_MAX_ROWS_VERIFY).contains(&m)
        {
            const Q8_0: [&str; GEMV_MAX_ROWS_VERIFY] = [
                "g16_gemv_q8_0_r1_m1",
                "g16_gemv_q8_0_r1_m2",
                "g16_gemv_q8_0_r1_m3",
                "g16_gemv_q8_0_r1_m4",
                "g16_gemv_q8_0_r1_m5",
                "g16_gemv_q8_0_r1_m6",
                "g16_gemv_q8_0_r1_m7",
                "g16_gemv_q8_0_r1_m8",
                "g16_gemv_q8_0_r1_m9",
                "g16_gemv_q8_0_r1_m10",
                "g16_gemv_q8_0_r1_m11",
                "g16_gemv_q8_0_r1_m12",
                "g16_gemv_q8_0_r1_m13",
                "g16_gemv_q8_0_r1_m14",
                "g16_gemv_q8_0_r1_m15",
                "g16_gemv_q8_0_r1_m16",
            ];
            let (rows_per_tg, threads_per_tg) =
                if m <= 4 { (8, 128) } else { (16, 256) };
            return Some((Q8_0[m - 1], rows_per_tg, threads_per_tg));
        }
        if ty == GgmlType::Q4K
            && cols.is_multiple_of(256)
            && (1..=GEMV_MAX_ROWS_WIDE).contains(&m)
            && (x_group >= max_rows || x_group.is_multiple_of(4))
        {
            const Q4K: [&str; GEMV_MAX_ROWS_WIDE] = [
                "g16_gemv_q4_k_r4_m1",
                "g16_gemv_q4_k_r4_m2",
                "g16_gemv_q4_k_r4_m3",
                "g16_gemv_q4_k_r4_m4",
                "g16_gemv_q4_k_r4_m5",
                "g16_gemv_q4_k_r4_m6",
                "g16_gemv_q4_k_r4_m7",
                "g16_gemv_q4_k_r4_m8",
            ];
            return Some((Q4K[m - 1], 16, 32));
        }
    }
    if !ctx.g16() {
        return None;
    }
    if ty == GgmlType::Iq4Xs {
        return g16_gemv_iq4_xs(cols, m, max_rows, layout);
    }
    if m > GEMV_MAX_ROWS {
        return g16_gemv_wide(ty, cols, m, max_rows, layout);
    }
    let (names, rows_per_tg, threads_per_tg) = match ty {
        GgmlType::Q4K if cols.is_multiple_of(256) => (
            [
                "g16_gemv_q4_k_m1",
                "g16_gemv_q4_k_m2",
                "g16_gemv_q4_k_m3",
                "g16_gemv_q4_k_m4",
            ],
            64,
            128,
        ),
        GgmlType::Q5K if cols.is_multiple_of(256) => (
            [
                "g16_gemv_q5_k_m1",
                "g16_gemv_q5_k_m2",
                "g16_gemv_q5_k_m3",
                "g16_gemv_q5_k_m4",
            ],
            32,
            128,
        ),
        GgmlType::Q6K if cols.is_multiple_of(256) => (
            [
                "g16_gemv_q6_k_m1",
                "g16_gemv_q6_k_m2",
                "g16_gemv_q6_k_m3",
                "g16_gemv_q6_k_m4",
            ],
            32,
            128,
        ),
        GgmlType::Q4_0 if cols >= 1024 && cols.is_multiple_of(32) => (
            [
                "g16_gemv_q4_0_m1",
                "g16_gemv_q4_0_m2",
                "g16_gemv_q4_0_m3",
                "g16_gemv_q4_0_m4",
            ],
            64,
            128,
        ),
        GgmlType::Q8_0 if cols >= 1024 && cols.is_multiple_of(32) => (
            [
                "g16_gemv_q8_0_m1",
                "g16_gemv_q8_0_m2",
                "g16_gemv_q8_0_m3",
                "g16_gemv_q8_0_m4",
            ],
            32,
            128,
        ),
        _ => return None,
    };
    // Every row count's kernel or none: a verify pass's rows must sum as
    // plain decode's row does. The kernel steps between activation rows in
    // vec4s (x_row_stride / 4): a layout of another stride takes glm53_gemv,
    // at m = 1 too.
    (m <= names.len()
        && (x_group >= max_rows || x_group.is_multiple_of(4))
        && x_row_stride.is_multiple_of(4))
    .then(|| (names[m - 1], rows_per_tg, threads_per_tg))
}

/// The G13..G16 Q8_0 and Q6_K GEMVs of `m = 5..=8` rows (128 threads), with
/// their rows a threadgroup: one weight read for a verify round, where two
/// four-row calls read the weights twice. Each row sums as in the `m1..4`
/// kernels. Q8_0 weights of 2048 rows or more take four rows a thread
/// (`g16_gemv_q8_0_r4_m*`, 64 a threadgroup); narrower ones keep two
/// (`g16_gemv_q8_0_m*`) so that enough threadgroups run.
fn g16_gemv_wide(
    ty: GgmlType,
    cols: usize,
    m: usize,
    max_rows: usize,
    layout: GemvLayout,
) -> Option<(&'static str, usize, usize)> {
    const Q8_0: [&str; 4] = [
        "g16_gemv_q8_0_m5",
        "g16_gemv_q8_0_m6",
        "g16_gemv_q8_0_m7",
        "g16_gemv_q8_0_m8",
    ];
    const Q8_0_R4: [&str; 4] = [
        "g16_gemv_q8_0_r4_m5",
        "g16_gemv_q8_0_r4_m6",
        "g16_gemv_q8_0_r4_m7",
        "g16_gemv_q8_0_r4_m8",
    ];
    const Q6_K: [&str; 4] = [
        "g16_gemv_q6_k_m5",
        "g16_gemv_q6_k_m6",
        "g16_gemv_q6_k_m7",
        "g16_gemv_q6_k_m8",
    ];
    let (names, rows_per_tg) = match ty {
        GgmlType::Q8_0 if cols >= 1024 && cols.is_multiple_of(32) => {
            if max_rows >= 2048 { (Q8_0_R4, 64) } else { (Q8_0, 32) }
        }
        GgmlType::Q6K if cols.is_multiple_of(256) => (Q6_K, 32),
        _ => return None,
    };
    let GemvLayout { x_group, x_row_stride, .. } = layout;
    // Activation rows step in vec4s; the last row's index must stay a
    // signed 32-bit SPIR-V index.
    let x_index_fits = GEMV_MAX_ROWS_WIDE
        .checked_mul(x_row_stride / 4)
        .and_then(|v| v.checked_add(8))
        .and_then(|v| i32::try_from(v).ok())
        .is_some();
    ((GEMV_MAX_ROWS + 1..=GEMV_MAX_ROWS_WIDE).contains(&m)
        && (x_group >= max_rows || x_group.is_multiple_of(4))
        && x_row_stride.is_multiple_of(4)
        && x_index_fits)
        .then(|| (names[m - GEMV_MAX_ROWS - 1], rows_per_tg, 128))
}

/// The G13..G16 IQ4_XS GEMV (`g16_gemv_iq4_xs_m1..8`, 128 threads) of `m`
/// rows, with its rows a threadgroup: one weight read for every row count
/// up to [`GEMV_MAX_ROWS_WIDE`] (an LM head read once a verify round). Rows
/// a thread (16 times the rows a threadgroup) follow the kernel's
/// `IQ4XS_R`; each row sums in one order at any of them.
fn g16_gemv_iq4_xs(
    cols: usize,
    m: usize,
    max_rows: usize,
    layout: GemvLayout,
) -> Option<(&'static str, usize, usize)> {
    const IQ4_XS: [(&str, usize); GEMV_MAX_ROWS_WIDE] = [
        ("g16_gemv_iq4_xs_m1", 64),
        ("g16_gemv_iq4_xs_m2", 64),
        ("g16_gemv_iq4_xs_m3", 32),
        ("g16_gemv_iq4_xs_m4", 32),
        ("g16_gemv_iq4_xs_m5", 32),
        ("g16_gemv_iq4_xs_m6", 64),
        ("g16_gemv_iq4_xs_m7", 64),
        ("g16_gemv_iq4_xs_m8", 64),
    ];
    let GemvLayout { x_group, x_row_stride, .. } = layout;
    // Activation rows step in vec4s; the last row's index must stay a
    // signed 32-bit SPIR-V index.
    let x_index_fits = GEMV_MAX_ROWS_WIDE
        .checked_mul(x_row_stride / 4)
        .and_then(|v| v.checked_add(8))
        .and_then(|v| i32::try_from(v).ok())
        .is_some();
    ((1..=GEMV_MAX_ROWS_WIDE).contains(&m)
        && cols.is_multiple_of(256)
        && (x_group >= max_rows || x_group.is_multiple_of(4))
        && x_row_stride.is_multiple_of(4)
        && x_index_fits)
        .then(|| (IQ4_XS[m - 1].0, IQ4_XS[m - 1].1, 128))
}

/// Rows the generic `glm53_gemv_*` kernels of `ty` take at once. IQ4_XS
/// takes eight rows only through `g16_gemv_iq4_xs_m*`; without it,
/// `gemv_dispatch` runs four-row chunks, each row summed as at one row.
fn generic_gemv_max_rows(ty: GgmlType) -> usize {
    if gemv_name(ty, GEMV_MAX_ROWS_WIDE).is_ok() {
        GEMV_MAX_ROWS_WIDE
    } else {
        GEMV_MAX_ROWS
    }
}

/// Optional env override for Linux `glm53_moe_down_q2_k` rows per subgroup
/// (`LILY_GLM53_MOE_DOWN_Q2K_R`: `1`, `2`, or `4`; unknown warns and forces `1`).
#[cfg(target_os = "linux")]
fn moe_down_q2_k_env() -> Option<usize> {
    static R: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *R.get_or_init(|| env_opt_rows_124("LILY_GLM53_MOE_DOWN_Q2K_R"))
}

/// Optional env override for Linux `glm53_moe_gate_up_iq2_xxs_xh` rows per
/// subgroup (`LILY_GLM53_MOE_GU_IQ2_R`: `1`, `2`, or `4`; unknown warns and
/// forces `1`).
#[cfg(target_os = "linux")]
fn moe_gu_iq2_env() -> Option<usize> {
    static R: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *R.get_or_init(|| env_opt_rows_124("LILY_GLM53_MOE_GU_IQ2_R"))
}

/// Selects rows per subgroup for Linux `glm53_moe_down_q2_k`:
/// - Non-matrix GPUs (M4/M1): `r4` for all `m >= 1` (`1.23x-1.32x` on M4,
///   `3.32x-3.57x` on M1, bit-exact, 2026-12-20).
/// - Matrix-unit GPUs (M5 Max): `r4` for `m >= 2` (`1.14x-1.19x` up to
///   `546 GB/s` at `m = 6, 8`), keeping `r1` at `m == 1` where `GLM-5.3-Flash-Q2`
///   `d=0` was ~0.8% faster on `r1` (`42.25` vs `41.9 tok/s`, 2026-12-20).
#[cfg(target_os = "linux")]
fn moe_down_q2_k_r(ctx: &MetalContext, m: usize) -> usize {
    moe_down_q2_k_env()
        .unwrap_or_else(|| if !ctx.matrix_units() || m >= 2 { 4 } else { 1 })
}

/// Selects rows per subgroup for Linux `glm53_moe_gate_up_iq2_xxs_xh`:
/// - Non-matrix GPUs (M4/M1): `r2` for all `m >= 1` (`1.57x-1.85x` on M4,
///   `1.17x` on M1, bit-exact, 2026-12-20).
/// - Matrix-unit GPUs (M5 Max): `r2` for `m >= 2` (`1.12x-1.13x` up to
///   `521 GB/s` at `m = 6, 8`), keeping `r1` at `m == 1` (`0.96x` at `m = 1`,
///   2026-12-20).
#[cfg(target_os = "linux")]
fn moe_gu_iq2_r(ctx: &MetalContext, m: usize) -> usize {
    moe_gu_iq2_env().unwrap_or_else(
        || {
            if !ctx.matrix_units() || m >= 2 { 2 } else { 1 }
        },
    )
}

#[cfg(target_os = "linux")]
fn moe_down_q2_k_kernel(r: usize) -> (&'static str, usize) {
    match r {
        2 => ("glm53_moe_down_q2_k_r2", 2),
        4 => ("glm53_moe_down_q2_k_r4", 4),
        _ => ("glm53_moe_down_q2_k", 1),
    }
}

#[cfg(target_os = "linux")]
fn moe_gu_iq2_xh_kernel(r: usize) -> (&'static str, usize) {
    match r {
        2 => ("glm53_moe_gate_up_iq2_xxs_xh_r2", 2),
        4 => ("glm53_moe_gate_up_iq2_xxs_xh_r4", 4),
        _ => ("glm53_moe_gate_up_iq2_xxs_xh", 1),
    }
}

fn moe_name(gate_up: bool, ty: GgmlType) -> Result<&'static str> {
    Ok(match (gate_up, ty) {
        (true, GgmlType::Iq2Xxs) => "glm53_moe_gate_up_iq2_xxs",
        (true, GgmlType::Q4K) => "glm53_moe_gate_up_q4_k",
        (true, GgmlType::Q2K) => "glm53_moe_gate_up_q2_k",
        (true, GgmlType::Q8_0) => "glm53_moe_gate_up_q8_0",
        (false, GgmlType::Q8_0) => "glm53_moe_down_q8_0",
        (false, GgmlType::Q2K) => "glm53_moe_down_q2_k",
        (false, GgmlType::Q4K) => "glm53_moe_down_q4_k",
        (false, GgmlType::Iq2Xxs) => "glm53_moe_down_iq2_xxs",
        _ => anyhow::bail!("no GLM expert kernel for {ty:?}"),
    })
}

fn check_f32(ts: &[&Tensor]) -> Result<()> {
    for t in ts {
        ensure!(
            t.dtype() == DType::F32,
            "GLM kernels take f32 tensors, got {:?}",
            t.dtype()
        );
    }
    Ok(())
}

/// The GEMV's layout of its activations and outputs beyond the plain
/// `y[i] = W x[i]`.
#[derive(Clone, Copy)]
pub struct GemvLayout {
    /// Output rows that share one input vector (per-head projections); the
    /// input of row `n` is vector `n / x_group` of the activation row.
    pub x_group: usize,
    /// f32 elements between activation rows.
    pub x_row_stride: usize,
    /// f32 elements between output rows.
    pub y_row_stride: usize,
}

/// `y[i][n] = w[n] . x[i]` for `i < m` (`m <= gemv_max_rows(w.ty)`), `x` rows
/// of `w.cols`.
pub fn gemv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    let layout =
        GemvLayout { x_group: w.rows, x_row_stride: w.cols, y_row_stride: w.rows };
    gemv_with(ctx, pass, w, x, y, m, layout)
}

/// [`gemv`] with an explicit activation/output layout.
pub fn gemv_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    gemv_dispatch(ctx, pass, &[(w, y)], x, m, l, GemvMode::Standard)
}

/// Choose the reduction for the whole workload. Switching it on the
/// current row count would let a verification row disagree with decode.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GemvMode {
    Standard,
    /// DeepSeek's paired Q8_0 kernel for 1024-column weights.
    R2,
    /// Share Q8_0 activation loads across four weight rows on matrix units.
    WideVerify,
}

/// Minimum rows per weight for routing F32-input BF16 projections in
/// `gemv_dispatch` through `glm53_cmat_bf16_*`. Keeping this at 1024 preserves
/// full F32 activation precision for narrow projections and MoE routers
/// (e.g., GLM 5.3's 288-expert router, Qwen's 256/512-expert routers) while
/// accelerating every wide dense/attention/FFN/LM-head BF16 projection.
const CMAT_BF16_DISPATCH_MIN_ROWS: usize = 1024;
const CMAT_Q4K_DISPATCH_MIN_ROWS: usize = 512;
const CMAT_Q8_0_DISPATCH_MIN_ROWS: usize = 1024;
const CMAT_WIDE_ROWS_THRESHOLD: usize = 16384;

/// Ensures `cmat_quant` 32-bit `u16`-element weight indices stay within signed
/// 32-bit range (`i32::MAX`, ~4.29 GiB per tensor; SPIR-V `OpAccessChain`
/// treats 32-bit array indices as signed).
fn cmat_quant_fits_u16(w: &QWeight) -> bool {
    w.mlx.is_none() && u16_weight_fits_i32(w.rows, w.row_bytes)
}

impl GemvMode {
    /// Maximum activation rows a single dispatch handles for `w` under `self`.
    /// When `LILY_GLM53_CMAT_Q8_F32` is enabled on Linux matrix-unit GPUs,
    /// `Standard` and `R2` promote eligible Q8_0
    /// (`rows >= LILY_GLM53_CMAT_Q8_MIN_ROWS` (default `512`), `cols % 32 == 0`)
    /// to `glm53_cmat_q8_0_f32_*` across `m = 1..=16`
    /// (`WideVerify` joins under `LILY_GLM53_CMAT_Q8_F32=verify`, otherwise
    /// stays on `LILY_Q8_OZAKI` / exact-F32 `r1`; `=m9` restricts F32 cmat to
    /// `Standard` `m = 9..=16`). `Standard` also promotes eligible `Q4_K`,
    /// `Q5_K`, and `Q6_K` (`rows >= 512`, `cols % 256 == 0`) to single-MMA
    /// raw-integer BF16 `glm53_cmat_q{4,5,6}_k_raw_n16_*` up to `m = 16`.
    pub(crate) fn max_rows_for(self, ctx: &MetalContext, w: &QWeight) -> usize {
        if w.mlx.is_some()
            || w.layout == QWeightLayout::Q8_0NaxTile16x32
            || w.layout == QWeightLayout::Q4KNaxTile16x32
        {
            return GEMV_MAX_ROWS_VERIFY;
        }
        if cmat_q8_0_f32_max_rows_ok(ctx, w, self)
            || cmat_kquant_raw_max_rows_ok(ctx, w, self)
        {
            return GEMV_MAX_ROWS_VERIFY;
        }
        if self == Self::R2 {
            return gemv_max_rows(w.ty);
        }
        if self == Self::WideVerify
            && cfg!(target_os = "linux")
            && ctx.matrix_units()
            && g16_wide_enabled()
            && w.ty == GgmlType::Q8_0
            && w.cols >= 1024
            && w.cols.is_multiple_of(32)
        {
            return GEMV_MAX_ROWS_VERIFY;
        }
        if cfg!(target_os = "linux")
            && ctx.matrix_units()
            && ctx.max_workgroup_invocations() >= 128
        {
            if cmat_q4_k_dispatch_enabled()
                && w.ty == GgmlType::Q4K
                && w.cols.is_multiple_of(256)
                && w.row_bytes == (w.cols / 256) * 144
                && w.rows >= CMAT_Q4K_DISPATCH_MIN_ROWS
                && cmat_quant_fits_u16(w)
            {
                return GEMV_MAX_ROWS_VERIFY;
            }
            if cmat_q8_0_dispatch_enabled()
                && w.ty == GgmlType::Q8_0
                && w.cols.is_multiple_of(32)
                && w.row_bytes == (w.cols / 32) * 34
                && w.rows >= CMAT_Q8_0_DISPATCH_MIN_ROWS
                && cmat_quant_fits_u16(w)
            {
                return GEMV_MAX_ROWS_VERIFY;
            }
            if cmat_bf16_dispatch_enabled()
                && w.ty == GgmlType::Bf16
                && w.cols.is_multiple_of(64)
                && w.row_bytes == w.cols * 2
                && w.rows >= CMAT_BF16_DISPATCH_MIN_ROWS
            {
                return GEMV_MAX_ROWS_VERIFY;
            }
        }
        gemv_max_rows(w.ty)
    }

    pub(crate) fn sets(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
    ) -> Result<()> {
        let rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
        let cols = sets.first().map_or(0, |(w, _)| w.cols);
        let l =
            GemvLayout { x_group: rows.max(1), x_row_stride: cols, y_row_stride: 0 };
        gemv_dispatch(ctx, pass, sets, x, m, l, self)
    }
}

/// One dispatch of up to four GEMVs of one weight type and width over the
/// same input `x` (`m` rows): `y_s[i] = w_s x[i]`. On this driver
/// dispatches of one dependency level run one after another, so a level's
/// projections are best one dispatch.
pub fn gemv_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    GemvMode::Standard.sets(ctx, pass, sets, x, m)
}

/// [`gemv_sets`], taking for Q8_0 weights of rows of 1 024 values the
/// kernel with two weight rows a subgroup (each
/// activation load serves both; DeepSeek V4's verify and draft rows, and
/// its decode rows so that a row computes the same in any run).
pub fn gemv_sets_r2(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    GemvMode::R2.sets(ctx, pass, sets, x, m)
}

/// [`gemv_with`] with [`gemv_sets_r2`]'s kernel choice.
pub fn gemv_with_r2(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    gemv_dispatch(ctx, pass, &[(w, y)], x, m, l, GemvMode::R2)
}

/// Direct-load FP16 cooperative-matrix `Q4_0` GEMM for small-batch `m` in `1..=16`
/// (up to 4 `Q4_0` weight matrices sharing F32 `x`, `K % 32 == 0`).
/// Uses native FP16 `coopMatMulAdd` with F32 accumulators (for speculative drafters
/// such as Inkling 2 DSpark where slight FP16 input rounding does not affect target
/// verification parity). Requires `ctx.matrix_units()` and `256 <= ctx.max_workgroup_invocations()`.
pub fn gemv_cmat_q4_0_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "gemv_cmat_q4_0_sets requires matrix units");
    ensure!(
        256 <= ctx.max_workgroup_invocations(),
        "gemv_cmat_q4_0_sets requires max_workgroup_invocations >= 256"
    );
    ensure!((1..=4).contains(&sets.len()), "cmat_q4_0 of {} sets", sets.len());
    ensure!((1..=16).contains(&m), "cmat_q4_0 of {m} rows");
    check_f32(&[x])?;
    let w0 = sets[0].0;
    ensure!(
        w0.ty == GgmlType::Q4_0,
        "cmat_q4_0 requires Q4_0 weights, got {:?}",
        w0.ty
    );
    ensure!(
        w0.cols.is_multiple_of(32),
        "cmat_q4_0 row of {} values (requires multiple of 32)",
        w0.cols
    );
    ensure!(x.numel() >= m * w0.cols, "cmat_q4_0 input of {} values", x.numel());
    let mut groups = 0usize;
    let mut max_rows = 0usize;
    for &(w, y) in sets {
        ensure!(
            w.ty == GgmlType::Q4_0 && w.cols == w0.cols && w.row_bytes == w0.row_bytes,
            "cmat_q4_0 sets of different types or widths"
        );
        check_f32(&[y])?;
        ensure!(y.numel() >= m * w.rows, "cmat_q4_0 output of {}", y.numel());
        max_rows = max_rows.max(w.rows);
        groups += w.rows.div_ceil(16);
    }
    ensure!(
        max_rows.saturating_mul(w0.row_bytes / 2) < (1usize << 31),
        "cmat_q4_0 weight offset exceeds u32 halfword range"
    );
    let xb = x.binding();
    let mut bindings = [xb; 9];
    for (s, &(w, y)) in sets.iter().enumerate() {
        bindings[1 + s] = w.t.binding();
        bindings[5 + s] = y.binding();
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    let pipeline =
        ctx.pipeline("glm53_cmat_q4_0_n16_sk8_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[
            &u32_bytes(w0.cols),
            &u32_bytes(m),
            &u32_bytes(w0.row_bytes),
            &rows(0),
            &rows(1),
            &rows(2),
            &rows(3),
            &u32_bytes(max_rows.max(1)),
            &u32_bytes(w0.cols),
            &u32_bytes(0),
        ],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Runtime toggle for Ozaki FP32-accurate NAX Q8_0 wide-verify GEMV.
fn q8_ozaki_enabled() -> bool {
    cfg!(target_os = "linux") && linear_q8_ozaki_enabled()
}

/// Ozaki FP32-accurate cooperative-matrix Q8_0 GEMV for `m` in `1..=16`,
/// `K % 32 == 0`, and `1..=4` Q8_0 weight sets sharing F32 `x`.
/// Exact `int8` B in `float16_t`, 22-bit Ozaki `ma_hi + ma_lo * 2^-11` on `x`,
/// and exact per-block IEEE F32 `d_f16` scaling. Bit-exact across `m` in `1..=16`.
pub fn gemv_cmat_q8_0_ozaki_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "gemv_cmat_q8_0_ozaki_sets requires matrix units");
    ensure!((1..=4).contains(&sets.len()), "cmat_q8_0_ozaki of {} sets", sets.len());
    ensure!((1..=16).contains(&m), "cmat_q8_0_ozaki of {m} rows");
    check_f32(&[x])?;
    let w0 = sets[0].0;
    ensure!(
        w0.ty == GgmlType::Q8_0 && w0.cols >= 32 && w0.cols.is_multiple_of(32),
        "cmat_q8_0_ozaki requires Q8_0 weights with K % 32 == 0, got {:?} K={}",
        w0.ty,
        w0.cols
    );
    ensure!(x.numel() >= m * w0.cols, "cmat_q8_0_ozaki input of {} values", x.numel());
    let mut groups = 0usize;
    let mut max_rows = 0usize;
    for &(w, y) in sets {
        ensure!(
            w.ty == GgmlType::Q8_0 && w.cols == w0.cols && w.row_bytes == w0.row_bytes,
            "cmat_q8_0_ozaki sets of different types or widths"
        );
        check_f32(&[y])?;
        ensure!(y.numel() >= m * w.rows, "cmat_q8_0_ozaki output of {}", y.numel());
        max_rows = max_rows.max(w.rows);
        groups += w.rows.div_ceil(16);
    }
    ensure!(
        max_rows.saturating_mul(w0.row_bytes / 2) < (1usize << 31),
        "cmat_q8_0_ozaki weight offset exceeds i32 halfword range"
    );
    let xb = x.binding();
    let mut bindings = [xb; 9];
    for (s, &(w, y)) in sets.iter().enumerate() {
        bindings[1 + s] = w.t.binding();
        bindings[5 + s] = y.binding();
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    let pipeline =
        ctx.pipeline("glm53_cmat_q8_0_ozaki_n16_sk8_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[
            &u32_bytes(w0.cols),
            &u32_bytes(m),
            &u32_bytes(w0.row_bytes),
            &rows(0),
            &rows(1),
            &rows(2),
            &rows(3),
            &u32_bytes(max_rows.max(1)),
            &u32_bytes(w0.cols),
            &u32_bytes(0),
        ],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (256, 1, 1) },
    )
}

#[derive(Clone, Copy)]
struct CmatKernel {
    name: &'static str,
    rows_per_wg: usize,
    tg: usize,
}

fn cmat_quant_kernel(ty: GgmlType) -> Result<CmatKernel> {
    // M5 Max measurements showed `n16_sk4` (16 rows/WG, SK=4, low GPRs) beats
    // `n32_sg4` by +30-40% even at N=32768..151936 (268 GB/s Q4_K, 433 GB/s Q8_0),
    // so all widths route through `n16_sk4`.
    let (name, rows_per_wg, tg) = match ty {
        GgmlType::Q4K => ("glm53_cmat_q4_k_n16_sk4", 16usize, 128usize),
        GgmlType::Q8_0 => ("glm53_cmat_q8_0_n16_sk4", 16usize, 128usize),
        _ => anyhow::bail!("no cmat_quant kernel for {ty:?}"),
    };
    Ok(CmatKernel { name, rows_per_wg, tg })
}

fn cmat_bf16_kernel(is_bf16: bool, rows: usize) -> CmatKernel {
    let (name, rows_per_wg, tg) = if is_bf16 {
        if rows >= CMAT_WIDE_ROWS_THRESHOLD {
            ("glm53_cmat_bf16_bx_n32_sg4", 128usize, 128usize)
        } else if rows >= 1024 {
            ("glm53_cmat_bf16_bx_n16_sk4", 16usize, 128usize)
        } else {
            ("glm53_cmat_bf16_bx_n16_sk8", 16usize, 256usize)
        }
    } else if rows >= CMAT_WIDE_ROWS_THRESHOLD {
        ("glm53_cmat_bf16_n32_sg4", 128usize, 128usize)
    } else if rows >= 1024 {
        ("glm53_cmat_bf16_n16_sk4", 16usize, 128usize)
    } else {
        ("glm53_cmat_bf16_n16_sk8", 16usize, 256usize)
    };
    CmatKernel { name, rows_per_wg, tg }
}

fn gemv_cmat_quant_group(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kernel: CmatKernel,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    let w0 = sets[0].0;
    let xb = x.binding();
    let mut bindings = [xb; 9];
    let mut groups = 0usize;
    for (s, &(w, y)) in sets.iter().enumerate() {
        bindings[1 + s] = w.t.binding();
        bindings[5 + s] = y.binding();
        groups += w.rows.div_ceil(kernel.rows_per_wg);
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    let pipeline = ctx.pipeline(kernel.name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[
            &u32_bytes(w0.cols),
            &u32_bytes(m),
            &u32_bytes(w0.row_bytes),
            &rows(0),
            &rows(1),
            &rows(2),
            &rows(3),
            &u32_bytes(l.x_row_stride),
            &u32_bytes(l.y_row_stride),
        ],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (kernel.tg, 1, 1) },
    )
}

fn gemv_cmat_quant_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ty: GgmlType,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    check_cmat_quant_sets(ctx, ty, sets, x, m, l)?;
    gemv_cmat_quant_group(ctx, pass, cmat_quant_kernel(ty)?, sets, x, m, l)
}

fn check_cmat_quant_sets(
    ctx: &MetalContext,
    ty: GgmlType,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "cmat_quant requires matrix units");
    ensure!(
        ctx.max_workgroup_invocations() >= 128,
        "cmat_quant requires max_workgroup_invocations >= 128"
    );
    ensure!((1..=4).contains(&sets.len()), "cmat_quant of {} sets", sets.len());
    ensure!((1..=GEMV_MAX_ROWS_VERIFY).contains(&m), "cmat_quant of {m} rows");
    check_f32(&[x])?;
    let w0 = sets[0].0;
    ensure!(
        u32::try_from(w0.cols).is_ok()
            && u32::try_from(w0.row_bytes).is_ok()
            && u32::try_from(l.x_row_stride).is_ok()
            && u32::try_from(l.y_row_stride).is_ok()
            && sets.iter().all(|(w, _)| u32::try_from(w.rows).is_ok()),
        "cmat_quant layout exceeds u32 kernel parameter range"
    );
    let (block_vals, block_bytes) = match ty {
        GgmlType::Q4K => (256usize, 144usize),
        GgmlType::Q8_0 => (32usize, 34usize),
        _ => anyhow::bail!("cmat_quant unsupported type {ty:?}"),
    };
    ensure!(
        w0.ty == ty
            && w0.cols.is_multiple_of(block_vals)
            && w0.row_bytes == (w0.cols / block_vals) * block_bytes,
        "cmat_quant incompatible weight layout for {ty:?}: cols={}, row_bytes={}",
        w0.cols,
        w0.row_bytes
    );
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    ensure!(
        l.x_group >= max_rows
            && l.x_row_stride >= w0.cols
            && l.x_row_stride.is_multiple_of(4)
            && m.checked_mul(l.x_row_stride / 4)
                .and_then(|v| i32::try_from(v).ok())
                .is_some(),
        "cmat_quant unsupported activation layout"
    );
    ensure!(x.binding().1.is_multiple_of(4), "cmat_quant x must be 4-byte aligned");
    let min_x = (m - 1)
        .checked_mul(l.x_row_stride)
        .and_then(|v| v.checked_add(w0.cols))
        .ok_or_else(|| anyhow::anyhow!("cmat_quant input size overflow"))?;
    ensure!(x.numel() >= min_x, "cmat_quant input of {} values", x.numel());
    for &(w, y) in sets {
        ensure!(
            w.ty == ty && w.cols == w0.cols && w.row_bytes == w0.row_bytes,
            "cmat_quant sets of different types or widths"
        );
        ensure!(
            w.t.binding().1.is_multiple_of(4),
            "cmat_quant weight must be 4-byte aligned"
        );
        ensure!(
            cmat_quant_fits_u16(w),
            "cmat_quant weight offset exceeds signed 32-bit u16-element range"
        );
        check_f32(&[y])?;
        let stride = if l.y_row_stride == 0 { w.rows } else { l.y_row_stride };
        ensure!(
            l.y_row_stride == 0 || l.y_row_stride >= w.rows,
            "cmat_quant y_row_stride {} < rows {}",
            l.y_row_stride,
            w.rows
        );
        let min_y = (m - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(w.rows))
            .ok_or_else(|| anyhow::anyhow!("cmat_quant output size overflow"))?;
        ensure!(y.numel() >= min_y, "cmat_quant output of {}", y.numel());
    }
    Ok(())
}

/// The ordinary Glimmer Q/K/V/gate group splits into a direct Q/gate
/// dispatch and two scalar K/V dispatches of just 32 subgroups each at
/// m = 16. Tile both scalar projections over activation pairs in one grid.
/// Only Q and gate use the optional BF16 scratch. K and V always read x.
/// Vulkan device setup guarantees a fixed 32-lane subgroup for each
/// workgroup here. The 512 independent subgroups reread weights more
/// often but avoid splitting the dot products or using extra scratch.
#[cfg(target_os = "linux")]
pub(crate) fn try_tiled_q4_k_kv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    q_gate_scratch: Option<&Tensor>,
) -> Result<bool> {
    let &[q, (k, ky), (v, vy), gate] = sets else { return Ok(false) };
    let cols = q.0.cols;
    if m != 16
        || !g16_wide_enabled()
        || gate.0.cols != cols
        || gate.0.rows != q.0.rows
        || ![q.0, gate.0]
            .iter()
            .all(|w| cmat_quant_path(ctx, w, x, m) == Some(CmatQuantPath::Q4KLegacy))
        || ![k, v].iter().all(|w| {
            w.rows == 256
                && w.cols == cols
                && w.ty == GgmlType::Q4K
                && w.layout == QWeightLayout::RowMajor
                && w.row_bytes == q.0.row_bytes
                && w.t.binding().1.is_multiple_of(4)
                && cmat_quant_fits_u16(w)
        })
    {
        return Ok(false);
    }
    let layout = GemvLayout { x_group: q.0.rows, x_row_stride: cols, y_row_stride: 0 };
    check_cmat_quant_sets(ctx, GgmlType::Q4K, sets, x, m, layout)?;
    let kv = ctx.pipeline("g16_gemv_q4_k_kv_r2_m2", SOURCE, MslVersion::V3_1)?;
    let wide = [q, gate];
    let packed = match q_gate_scratch {
        Some(s) => try_packed_q4_k_verify(ctx, pass, &wide, x, s, m)?,
        None => false,
    };
    if !packed {
        let direct = cmat_quant_kernel(GgmlType::Q4K)?;
        gemv_cmat_quant_group(ctx, pass, direct, &wide, x, m, layout)?;
    }
    pass.dispatch_at(
        &kv,
        &[x.binding(), k.t.binding(), v.t.binding(), ky.binding(), vy.binding()],
        &[&u32_bytes(cols)],
        Grid::Threadgroups { groups: (256 / 8, m / 2, 2), threadgroup: (32, 1, 1) },
    )?;
    Ok(true)
}

/// Both Glimmer tree heads project the base weight without a LoRA pass.
/// Leave the output barrier to the caller so the assistant can still
/// schedule its independent hidden projection alongside these logits.
#[cfg(target_os = "linux")]
pub(crate) fn glimmer_tree_head(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    weight: &QWeight,
    x: &Tensor,
    logits: &Tensor,
    m: usize,
    scratch: Option<&Tensor>,
) -> Result<()> {
    let sets = [(weight, logits)];
    if let Some(s) = scratch
        && try_packed_q4_k_verify(ctx, pass, &sets, x, s, m)?
    {
        return Ok(());
    }
    GemvMode::WideVerify.sets_chunked(ctx, pass, &sets, x, m)
}

/// ContextCopy and packed linear verification bypass the tree executor,
/// but their wide projections have exactly the same reduction. Never use
/// the packed BF16 operand in Standard mode, where raw K-quant kernels can
/// keep more weight precision. The caller owns LoRA and output ordering.
#[cfg(target_os = "linux")]
pub(crate) fn try_glimmer_verify(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[GemvSet<'_>],
    x: &Tensor,
    scratch: &Tensor,
    m: usize,
    mode: GemvMode,
) -> Result<bool> {
    if mode != GemvMode::WideVerify
        || !(GEMV_MAX_ROWS_WIDE + 1..=GEMV_MAX_ROWS_VERIFY).contains(&m)
    {
        return Ok(false);
    }
    let knobs = crate::env_tuning::knobs();
    let packed = knobs.glimmer_pack_verify.then_some(scratch);
    if knobs.glimmer_tile_kv && try_tiled_q4_k_kv(ctx, pass, sets, x, m, packed)? {
        return Ok(true);
    }
    Ok(knobs.glimmer_pack_verify
        && try_packed_q4_k_verify(ctx, pass, sets, x, scratch, m)?)
}

/// The linear target head shares the wide tree projection. Preserve
/// the original direct path for Standard mode and narrow groups.
pub(crate) fn glimmer_head(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    head: GemvSet<'_>,
    x: &Tensor,
    scratch: &Tensor,
    m: usize,
    mode: GemvMode,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    let _ = scratch;
    #[cfg(target_os = "linux")]
    if mode == GemvMode::WideVerify
        && (GEMV_MAX_ROWS_WIDE + 1..=GEMV_MAX_ROWS_VERIFY).contains(&m)
    {
        let packed = crate::env_tuning::knobs().glimmer_pack_verify.then_some(scratch);
        return glimmer_tree_head(ctx, pass, head.0, x, head.1, m, packed);
    }
    mode.sets_chunked(ctx, pass, &[head], x, m)
}

/// Pack the same BF16 matrix operand once for all output tiles of a wide
/// Glimmer verify projection. Leave narrow rows, mixed layouts and non-Q4_K
/// weights on their existing paths, including the exact F32 scalar reduction.
#[cfg(target_os = "linux")]
pub(crate) fn try_packed_q4_k_verify(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    scratch: &Tensor,
    m: usize,
) -> Result<bool> {
    let Some(&(first, _)) = sets.first() else { return Ok(false) };
    let k = first.cols;
    if !(GEMV_MAX_ROWS_WIDE + 1..=GEMV_MAX_ROWS_VERIFY).contains(&m)
        || k > 64 * u16::MAX as usize
        || scratch.dtype() != DType::BF16
        || !aligned_offset(scratch, 16)
        || scratch.numel() < 16 * k
        || !sets.iter().all(|(w, _)| {
            w.cols == k
                && cmat_quant_path(ctx, w, x, m) == Some(CmatQuantPath::Q4KLegacy)
        })
    {
        return Ok(false);
    }
    let layout = GemvLayout {
        x_group: sets.iter().map(|(w, _)| w.rows).max().unwrap_or(1),
        x_row_stride: k,
        y_row_stride: 0,
    };
    check_cmat_quant_sets(ctx, GgmlType::Q4K, sets, x, m, layout)?;
    let pack = ctx.pipeline("glm53_cmat_pack_a", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pack,
        &[x.binding(), scratch.binding()],
        &[&u32_bytes(k), &u32_bytes(m)],
        Grid::Threadgroups { groups: (k / 64, 1, 1), threadgroup: (128, 1, 1) },
    )?;
    pass.level_barrier(&[scratch])?;
    let kernel =
        CmatKernel { name: "glm53_cmat_q4_k_bx_n16_sk4", rows_per_wg: 16, tg: 128 };
    gemv_cmat_quant_group(ctx, pass, kernel, sets, scratch, m, layout)?;
    Ok(true)
}

/// Direct-load cooperative-matrix `Q4_K` GEMV/small-batch GEMM for `m` in
/// `1..=16`, `K % 256 == 0`, and `1..=4` `Q4_K` weight matrices sharing F32 `x`.
/// Requires `ctx.matrix_units()`. Bit-exact across `m` in `1..=16`.
pub fn gemv_cmat_q4_k_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let cols = sets.first().map_or(0, |(w, _)| w.cols);
    let l =
        GemvLayout { x_group: max_rows.max(1), x_row_stride: cols, y_row_stride: 0 };
    gemv_cmat_quant_sets(ctx, pass, GgmlType::Q4K, sets, x, m, l)
}

/// Direct-load cooperative-matrix `Q8_0` GEMV/small-batch GEMM for `m` in
/// `1..=16`, `K % 32 == 0`, and `1..=4` `Q8_0` weight matrices sharing F32 `x`.
/// Requires `ctx.matrix_units()`. Bit-exact across `m` in `1..=16`.
pub fn gemv_cmat_q8_0_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let cols = sets.first().map_or(0, |(w, _)| w.cols);
    let l =
        GemvLayout { x_group: max_rows.max(1), x_row_stride: cols, y_row_stride: 0 };
    gemv_cmat_quant_sets(ctx, pass, GgmlType::Q8_0, sets, x, m, l)
}

/// F32-accurate cooperative-matrix `Q8_0` GEMV/small-batch GEMM (`sk4` for
/// `rows >= 1024 && cols < 4096`, `sk8` for `rows < 1024 || cols >= 4096`) for
/// `m` in `1..=16`, `K >= 32`, `K % 32 == 0`, and `1..=4` `Q8_0` weight sets
/// sharing F32 `x`. Auto-dispatch uses `LILY_GLM53_CMAT_Q8_MIN_ROWS` (default
/// `512`) for `Standard` and `R2`.
/// Uses 22-bit Ozaki FP16 activation splitting, exact signed `int8` weights in
/// `float16_t`, exact per-block IEEE F32 scaling, split half-block loads, and
/// a fixed pairwise Split-K reduction tree. Validates all sets up front and
/// partitions by per-weight variant so standalone and grouped sets produce
/// bit-identical results across `m = 1..=16`.
pub fn gemv_cmat_q8_0_f32_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let cols = sets.first().map_or(0, |(w, _)| w.cols);
    let l =
        GemvLayout { x_group: max_rows.max(1), x_row_stride: cols, y_row_stride: 0 };
    gemv_cmat_q8_0_f32_sets_with_layout(ctx, pass, sets, x, m, l)
}

fn gemv_cmat_q8_0_f32_sets_with_layout(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "cmat_q8_0_f32 requires matrix units");
    ensure!((1..=4).contains(&sets.len()), "cmat_q8_0_f32 of {} sets", sets.len());
    ensure!((1..=GEMV_MAX_ROWS_VERIFY).contains(&m), "cmat_q8_0_f32 of {m} rows");
    check_f32(&[x])?;
    let w0 = sets[0].0;
    ensure!(
        u32::try_from(w0.cols).is_ok()
            && u32::try_from(w0.row_bytes).is_ok()
            && u32::try_from(l.x_row_stride).is_ok()
            && u32::try_from(l.y_row_stride).is_ok(),
        "cmat_q8_0_f32 layout exceeds u32 kernel parameter range"
    );
    ensure!(
        w0.ty == GgmlType::Q8_0
            && w0.cols >= 32
            && w0.cols.is_multiple_of(32)
            && (w0.cols / 32).checked_mul(34) == Some(w0.row_bytes),
        "cmat_q8_0_f32 incompatible weight layout: ty={:?}, cols={}, row_bytes={}",
        w0.ty,
        w0.cols,
        w0.row_bytes
    );
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    ensure!(
        l.x_group >= max_rows
            && l.x_row_stride >= w0.cols
            && l.x_row_stride.is_multiple_of(4)
            && m.checked_mul(l.x_row_stride / 4)
                .and_then(|v| i32::try_from(v).ok())
                .is_some(),
        "cmat_q8_0_f32 unsupported activation layout"
    );
    ensure!(x.binding().1.is_multiple_of(4), "cmat_q8_0_f32 x must be 4-byte aligned");
    let min_x = (m - 1)
        .checked_mul(l.x_row_stride)
        .and_then(|v| v.checked_add(w0.cols))
        .ok_or_else(|| anyhow::anyhow!("cmat_q8_0_f32 input size overflow"))?;
    ensure!(x.numel() >= min_x, "cmat_q8_0_f32 input of {} values", x.numel());
    for &(w, y) in sets {
        ensure!(
            cmat_q8_0_f32_weight_ok(w, w0.cols, 1) && w.row_bytes == w0.row_bytes,
            "cmat_q8_0_f32 incompatible or mismatched set weight"
        );
        ensure!(
            ctx.max_workgroup_invocations() >= cmat_q8_0_f32_variant(w.rows, w.cols).tg,
            "cmat_q8_0_f32 requires max_workgroup_invocations >= {}",
            cmat_q8_0_f32_variant(w.rows, w.cols).tg
        );
        check_f32(&[y])?;
        let stride = if l.y_row_stride == 0 { w.rows } else { l.y_row_stride };
        ensure!(
            l.y_row_stride == 0 || l.y_row_stride >= w.rows,
            "cmat_q8_0_f32 y_row_stride {} < rows {}",
            l.y_row_stride,
            w.rows
        );
        let min_y = (m - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(w.rows))
            .ok_or_else(|| anyhow::anyhow!("cmat_q8_0_f32 output size overflow"))?;
        ensure!(y.numel() >= min_y, "cmat_q8_0_f32 output of {}", y.numel());
    }
    let first = cmat_q8_0_f32_variant(w0.rows, w0.cols);
    if sets
        .iter()
        .all(|(w, _)| cmat_q8_0_f32_variant(w.rows, w.cols).name == first.name)
    {
        return gemv_cmat_quant_group(ctx, pass, first, sets, x, m, l);
    }
    // Partition by per-weight variant so mixed-row-count calls match standalone
    // dispatches bit-for-bit.
    let mut dispatched = [false; 4];
    for i in 0..sets.len() {
        if dispatched[i] {
            continue;
        }
        let var = cmat_q8_0_f32_variant(sets[i].0.rows, sets[i].0.cols);
        let mut batch: Vec<GemvSet<'_>> = Vec::with_capacity(sets.len());
        for j in i..sets.len() {
            if !dispatched[j]
                && cmat_q8_0_f32_variant(sets[j].0.rows, sets[j].0.cols).name
                    == var.name
            {
                dispatched[j] = true;
                batch.push(sets[j]);
            }
        }
        gemv_cmat_quant_group(ctx, pass, var, &batch, x, m, l)?;
    }
    Ok(())
}

/// Pure-FP32 M=1 GEMV over `Q4KNaxTile16x32` repacked weights
/// (`glm53_gemv_q4_k_repacked_m1_sk4`, 1..=4 sets). Rows `m > 1` dispatch
/// the M=1 kernel once per activation row (row-invariant results, weight
/// streamed per row), which keeps decode on the fast path without a
/// multi-row repacked kernel.
pub fn gemv_q4_k_repacked_sets_with_layout(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "q4_k repacked GEMV requires matrix units");
    ensure!((1..=4).contains(&sets.len()), "q4_k repacked GEMV of {} sets", sets.len());
    ensure!((1..=GEMV_MAX_ROWS_VERIFY).contains(&m), "q4_k repacked GEMV of {m} rows");
    check_f32(&[x])?;
    let w0 = sets[0].0;
    ensure!(
        w0.ty == GgmlType::Q4K
            && w0.layout == QWeightLayout::Q4KNaxTile16x32
            && w0.cols >= 256
            && w0.cols.is_multiple_of(256),
        "q4_k repacked GEMV requires repacked Q4_K weights"
    );
    ensure!(
        l.x_row_stride == w0.cols && l.y_row_stride == 0,
        "q4_k repacked GEMV requires packed x (stride == cols) and packed y"
    );
    ensure!(
        x.binding().1.is_multiple_of(4),
        "q4_k repacked GEMV x must be 4-byte aligned"
    );
    ensure!(
        ctx.max_workgroup_invocations() >= 128,
        "q4_k repacked GEMV exceeds max_workgroup_invocations"
    );
    for &(w, y) in sets {
        ensure!(
            w.ty == GgmlType::Q4K
                && w.layout == QWeightLayout::Q4KNaxTile16x32
                && w.cols == w0.cols
                && w.t.binding().1.is_multiple_of(16)
                && repacked_q4_k_fits_u32(w)
                && u32::try_from(w.rows).is_ok(),
            "q4_k repacked GEMV incompatible weight"
        );
        check_f32(&[y])?;
        ensure!(
            y.numel() >= (m - 1) * w.rows + w.rows,
            "q4_k repacked GEMV output of {}",
            y.numel()
        );
    }
    ensure!(x.numel() >= m * w0.cols, "q4_k repacked GEMV input of {}", x.numel());
    let kernel = CmatKernel {
        name: "glm53_gemv_q4_k_repacked_m1_sk4",
        rows_per_wg: 16,
        tg: 128,
    };
    for off in 0..m {
        let xv = x.view(off * w0.cols, &[w0.cols])?;
        let mut row_sets: Vec<(&QWeight, &Tensor)> = Vec::with_capacity(sets.len());
        let mut ys: Vec<Tensor> = Vec::with_capacity(sets.len());
        for &(w, y) in sets {
            ys.push(y.view(off * w.rows, &[w.rows])?);
        }
        for ((w, _), yv) in sets.iter().zip(&ys) {
            row_sets.push((*w, yv));
        }
        gemv_cmat_quant_group(ctx, pass, kernel, &row_sets, &xv, 1, l)?;
    }
    Ok(())
}

/// Ozaki FP32-accurate cooperative-matrix GEMV over `Q8_0NaxTile16x32` repacked
/// weights (`m` in `1..=16`, `K % 32 == 0`, `1..=4` weight sets sharing F32 `x`).
/// Bit-identical arithmetic to [`gemv_cmat_q8_0_f32_sets`], using 2 coalesced
/// vector loads (`U32x4 + U32x2`) per 32-K block instead of 12 scalar `U16` loads.
pub fn gemv_cmat_q8_0_repacked_f32_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let cols = sets.first().map_or(0, |(w, _)| w.cols);
    let l =
        GemvLayout { x_group: max_rows.max(1), x_row_stride: cols, y_row_stride: 0 };
    gemv_cmat_q8_0_repacked_f32_sets_with_layout(
        ctx,
        pass,
        sets,
        x,
        m,
        l,
        GemvMode::WideVerify,
    )
}

fn gemv_cmat_q8_0_repacked_f32_sets_with_layout(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
    mode: GemvMode,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "cmat_q8_0_repacked_f32 requires matrix units");
    ensure!(
        (1..=4).contains(&sets.len()),
        "cmat_q8_0_repacked_f32 of {} sets",
        sets.len()
    );
    ensure!(
        (1..=GEMV_MAX_ROWS_VERIFY).contains(&m),
        "cmat_q8_0_repacked_f32 of {m} rows"
    );
    check_f32(&[x])?;
    let w0 = sets[0].0;
    ensure!(
        w0.ty == GgmlType::Q8_0
            && w0.layout == QWeightLayout::Q8_0NaxTile16x32
            && w0.cols >= 32
            && w0.cols.is_multiple_of(32),
        "cmat_q8_0_repacked_f32 requires repacked Q8_0 weights"
    );
    ensure!(
        u32::try_from(w0.cols).is_ok()
            && u32::try_from(l.x_row_stride).is_ok()
            && u32::try_from(l.y_row_stride).is_ok(),
        "cmat_q8_0_repacked_f32 layout exceeds u32"
    );
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    ensure!(
        l.x_group >= max_rows
            && l.x_row_stride >= w0.cols
            && l.x_row_stride.is_multiple_of(4)
            && m.checked_mul(l.x_row_stride / 4)
                .and_then(|v| i32::try_from(v).ok())
                .is_some(),
        "cmat_q8_0_repacked_f32 unsupported activation layout"
    );
    ensure!(
        x.binding().1.is_multiple_of(4),
        "cmat_q8_0_repacked_f32 x must be 4-byte aligned"
    );
    let min_x = (m - 1)
        .checked_mul(l.x_row_stride)
        .and_then(|v| v.checked_add(w0.cols))
        .ok_or_else(|| anyhow::anyhow!("cmat_q8_0_repacked_f32 input size overflow"))?;
    ensure!(x.numel() >= min_x, "cmat_q8_0_repacked_f32 input of {} values", x.numel());
    for &(w, y) in sets {
        ensure!(
            w.ty == GgmlType::Q8_0
                && w.layout == QWeightLayout::Q8_0NaxTile16x32
                && w.cols == w0.cols
                && w.t.binding().1.is_multiple_of(16)
                && repacked_q8_0_fits_u32(w)
                && u32::try_from(w.rows).is_ok(),
            "cmat_q8_0_repacked_f32 incompatible weight"
        );
        ensure!(
            ctx.max_workgroup_invocations()
                >= cmat_q8_0_repacked_f32_variant(w.rows, w.cols, m, mode).tg,
            "cmat_q8_0_repacked_f32 exceeds max_workgroup_invocations"
        );
        check_f32(&[y])?;
        let stride = if l.y_row_stride == 0 { w.rows } else { l.y_row_stride };
        ensure!(
            l.y_row_stride == 0 || l.y_row_stride >= w.rows,
            "cmat_q8_0_repacked_f32 y_row_stride {} < rows {}",
            l.y_row_stride,
            w.rows
        );
        let min_y = (m - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(w.rows))
            .ok_or_else(|| {
                anyhow::anyhow!("cmat_q8_0_repacked_f32 output size overflow")
            })?;
        ensure!(y.numel() >= min_y, "cmat_q8_0_repacked_f32 output of {}", y.numel());
    }
    let first = cmat_q8_0_repacked_f32_variant(w0.rows, w0.cols, m, mode);
    if sets.iter().all(|(w, _)| {
        cmat_q8_0_repacked_f32_variant(w.rows, w.cols, m, mode).name == first.name
    }) {
        return gemv_cmat_quant_group(ctx, pass, first, sets, x, m, l);
    }
    let mut dispatched = [false; 4];
    for i in 0..sets.len() {
        if dispatched[i] {
            continue;
        }
        let var =
            cmat_q8_0_repacked_f32_variant(sets[i].0.rows, sets[i].0.cols, m, mode);
        let mut batch: Vec<GemvSet<'_>> = Vec::with_capacity(sets.len());
        for j in i..sets.len() {
            if !dispatched[j]
                && cmat_q8_0_repacked_f32_variant(
                    sets[j].0.rows,
                    sets[j].0.cols,
                    m,
                    mode,
                )
                .name
                    == var.name
            {
                dispatched[j] = true;
                batch.push(sets[j]);
            }
        }
        gemv_cmat_quant_group(ctx, pass, var, &batch, x, m, l)?;
    }
    Ok(())
}

struct CmatQ8F32Split<'a> {
    eligible: Vec<GemvSet<'a>>,
    rest: Vec<GemvSet<'a>>,
}

#[allow(clippy::too_many_arguments)]
fn cmat_q8_0_f32_partition<'a>(
    ctx: &MetalContext,
    w0: &QWeight,
    sets: &[GemvSet<'a>],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
    max_rows: usize,
    mode: GemvMode,
) -> Option<CmatQ8F32Split<'a>> {
    let min_m = cmat_q8_0_f32_min_m(mode)?;
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || !(min_m..=GEMV_MAX_ROWS_VERIFY).contains(&m)
        || w0.ty != GgmlType::Q8_0
    {
        return None;
    }
    let (min_rows, min_cols) = match mode {
        GemvMode::WideVerify => (1usize, 1024usize),
        GemvMode::R2 | GemvMode::Standard => (cmat_q8_0_f32_min_rows(), 32usize),
    };
    if w0.cols < min_cols
        || !w0.cols.is_multiple_of(32)
        || (w0.cols / 32).checked_mul(34) != Some(w0.row_bytes)
        || l.x_group < max_rows
        || l.x_row_stride < w0.cols
        || !l.x_row_stride.is_multiple_of(4)
        || m.checked_mul(l.x_row_stride / 4)
            .and_then(|v| i32::try_from(v).ok())
            .is_none()
        || !aligned_offset(x, 4)
        || !(l.y_row_stride == 0 || sets.iter().all(|(w, _)| l.y_row_stride >= w.rows))
    {
        return None;
    }
    let mut eligible = Vec::with_capacity(sets.len());
    let mut rest = Vec::new();
    for &(w, y) in sets {
        if cmat_q8_0_f32_weight_ok(w, w0.cols, min_rows)
            && w.row_bytes == w0.row_bytes
            && ctx.max_workgroup_invocations()
                >= cmat_q8_0_f32_variant(w.rows, w.cols).tg
        {
            eligible.push((w, y));
        } else {
            rest.push((w, y));
        }
    }
    if eligible.is_empty() {
        return None;
    }
    Some(CmatQ8F32Split { eligible, rest })
}

struct CmatKquantRawSplit<'a> {
    ty: GgmlType,
    eligible: Vec<GemvSet<'a>>,
    rest: Vec<GemvSet<'a>>,
}

/// Single-MMA raw-integer BF16 cooperative-matrix `Q4_K` GEMV/small-batch GEMM
/// (`sk4` for `rows >= 1024 && cols < 4096`, else `sk8`) for `m` in `1..=16`.
pub fn gemv_cmat_q4_k_raw_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let cols = sets.first().map_or(0, |(w, _)| w.cols);
    let l =
        GemvLayout { x_group: max_rows.max(1), x_row_stride: cols, y_row_stride: 0 };
    gemv_cmat_q4_k_raw_sets_with_layout(ctx, pass, sets, x, m, l)
}

/// [`gemv_cmat_q4_k_raw_sets`] with an explicit activation/output layout.
pub fn gemv_cmat_q4_k_raw_sets_with_layout(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    gemv_cmat_kquant_raw_sets_with_layout(ctx, pass, GgmlType::Q4K, sets, x, m, l)
}

/// Single-MMA raw-integer BF16 cooperative-matrix `Q5_K` GEMV/small-batch GEMM
/// (`sk4` for `rows >= 1024 && cols < 4096`, else `sk8`) for `m` in `1..=16`.
pub fn gemv_cmat_q5_k_raw_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let cols = sets.first().map_or(0, |(w, _)| w.cols);
    let l =
        GemvLayout { x_group: max_rows.max(1), x_row_stride: cols, y_row_stride: 0 };
    gemv_cmat_q5_k_raw_sets_with_layout(ctx, pass, sets, x, m, l)
}

/// [`gemv_cmat_q5_k_raw_sets`] with an explicit activation/output layout.
pub fn gemv_cmat_q5_k_raw_sets_with_layout(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    gemv_cmat_kquant_raw_sets_with_layout(ctx, pass, GgmlType::Q5K, sets, x, m, l)
}

/// Single-MMA raw-integer BF16 cooperative-matrix `Q6_K` GEMV/small-batch GEMM
/// (`sk4` for `rows >= 1024 && cols < 4096`, else `sk8`) for `m` in `1..=16`.
pub fn gemv_cmat_q6_k_raw_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let cols = sets.first().map_or(0, |(w, _)| w.cols);
    let l =
        GemvLayout { x_group: max_rows.max(1), x_row_stride: cols, y_row_stride: 0 };
    gemv_cmat_q6_k_raw_sets_with_layout(ctx, pass, sets, x, m, l)
}

/// [`gemv_cmat_q6_k_raw_sets`] with an explicit activation/output layout.
pub fn gemv_cmat_q6_k_raw_sets_with_layout(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    gemv_cmat_kquant_raw_sets_with_layout(ctx, pass, GgmlType::Q6K, sets, x, m, l)
}

fn gemv_cmat_kquant_raw_sets_with_layout(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ty: GgmlType,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    let Some((block_bytes, _align)) = cmat_kquant_raw_layout(ty) else {
        anyhow::bail!("cmat_kquant_raw unsupported type {ty:?}");
    };
    ensure!(ctx.matrix_units(), "cmat_kquant_raw requires matrix units");
    ensure!((1..=4).contains(&sets.len()), "cmat_kquant_raw of {} sets", sets.len());
    ensure!((1..=GEMV_MAX_ROWS_VERIFY).contains(&m), "cmat_kquant_raw of {m} rows");
    check_f32(&[x])?;
    let w0 = sets[0].0;
    ensure!(
        u32::try_from(w0.cols).is_ok()
            && u32::try_from(w0.row_bytes).is_ok()
            && u32::try_from(l.x_row_stride).is_ok()
            && u32::try_from(l.y_row_stride).is_ok(),
        "cmat_kquant_raw layout exceeds u32 kernel parameter range"
    );
    ensure!(
        w0.ty == ty
            && w0.cols >= 256
            && w0.cols.is_multiple_of(256)
            && (w0.cols / 256).checked_mul(block_bytes) == Some(w0.row_bytes),
        "cmat_kquant_raw incompatible weight layout: ty={:?}, cols={}, row_bytes={}",
        w0.ty,
        w0.cols,
        w0.row_bytes
    );
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    ensure!(
        l.x_group >= max_rows
            && l.x_row_stride >= w0.cols
            && l.x_row_stride.is_multiple_of(4)
            && m.checked_mul(l.x_row_stride / 4)
                .and_then(|v| i32::try_from(v).ok())
                .is_some(),
        "cmat_kquant_raw unsupported activation layout"
    );
    ensure!(
        x.binding().1.is_multiple_of(4),
        "cmat_kquant_raw x must be 4-byte aligned"
    );
    let min_x = (m - 1)
        .checked_mul(l.x_row_stride)
        .and_then(|v| v.checked_add(w0.cols))
        .ok_or_else(|| anyhow::anyhow!("cmat_kquant_raw input size overflow"))?;
    ensure!(x.numel() >= min_x, "cmat_kquant_raw input of {} values", x.numel());
    for &(w, y) in sets {
        ensure!(
            cmat_kquant_raw_weight_ok(w, ty, w0.cols, 1) && w.row_bytes == w0.row_bytes,
            "cmat_kquant_raw incompatible or mismatched set weight"
        );
        let var = cmat_kquant_raw_variant(ty, w.rows, w.cols);
        ensure!(
            ctx.max_workgroup_invocations() >= var.tg,
            "cmat_kquant_raw requires max_workgroup_invocations >= {}",
            var.tg
        );
        check_f32(&[y])?;
        let stride = if l.y_row_stride == 0 { w.rows } else { l.y_row_stride };
        ensure!(
            l.y_row_stride == 0 || l.y_row_stride >= w.rows,
            "cmat_kquant_raw y_row_stride {} < rows {}",
            l.y_row_stride,
            w.rows
        );
        let min_y = (m - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(w.rows))
            .ok_or_else(|| anyhow::anyhow!("cmat_kquant_raw output size overflow"))?;
        ensure!(y.numel() >= min_y, "cmat_kquant_raw output of {}", y.numel());
    }
    let first = cmat_kquant_raw_variant(ty, w0.rows, w0.cols);
    if sets
        .iter()
        .all(|(w, _)| cmat_kquant_raw_variant(ty, w.rows, w.cols).name == first.name)
    {
        return gemv_cmat_quant_group(ctx, pass, first, sets, x, m, l);
    }
    // Partition by per-weight variant so mixed-row-count calls match standalone
    // dispatches bit-for-bit.
    let mut dispatched = [false; 4];
    for i in 0..sets.len() {
        if dispatched[i] {
            continue;
        }
        let var = cmat_kquant_raw_variant(ty, sets[i].0.rows, sets[i].0.cols);
        let mut batch: Vec<GemvSet<'_>> = Vec::with_capacity(sets.len());
        for j in i..sets.len() {
            if !dispatched[j]
                && cmat_kquant_raw_variant(ty, sets[j].0.rows, sets[j].0.cols).name
                    == var.name
            {
                dispatched[j] = true;
                batch.push(sets[j]);
            }
        }
        gemv_cmat_quant_group(ctx, pass, var, &batch, x, m, l)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmat_kquant_raw_partition<'a>(
    ctx: &MetalContext,
    w0: &QWeight,
    sets: &[GemvSet<'a>],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
    max_rows: usize,
    mode: GemvMode,
) -> Option<CmatKquantRawSplit<'a>> {
    let min_m = cmat_kquant_raw_min_m(w0.ty, mode)?;
    let (block_bytes, _align) = cmat_kquant_raw_layout(w0.ty)?;
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || !(min_m..=GEMV_MAX_ROWS_VERIFY).contains(&m)
        || w0.cols < 256
        || !w0.cols.is_multiple_of(256)
        || (w0.cols / 256).checked_mul(block_bytes) != Some(w0.row_bytes)
        || l.x_group < max_rows
        || l.x_row_stride < w0.cols
        || !l.x_row_stride.is_multiple_of(4)
        || m.checked_mul(l.x_row_stride / 4)
            .and_then(|v| i32::try_from(v).ok())
            .is_none()
        || !aligned_offset(x, 4)
        || !(l.y_row_stride == 0 || sets.iter().all(|(w, _)| l.y_row_stride >= w.rows))
    {
        return None;
    }
    let mut eligible = Vec::with_capacity(sets.len());
    let mut rest = Vec::new();
    for &(w, y) in sets {
        if cmat_kquant_raw_weight_ok(
            w,
            w0.ty,
            w0.cols,
            CMAT_KQUANT_RAW_DISPATCH_MIN_ROWS,
        ) && w.row_bytes == w0.row_bytes
            && ctx.max_workgroup_invocations()
                >= cmat_kquant_raw_variant(w0.ty, w.rows, w.cols).tg
        {
            eligible.push((w, y));
        } else {
            rest.push((w, y));
        }
    }
    if eligible.is_empty() {
        return None;
    }
    Some(CmatKquantRawSplit { ty: w0.ty, eligible, rest })
}

type GemvSet<'a> = (&'a QWeight, &'a Tensor);

struct CmatQuantSplit<'a> {
    ty: GgmlType,
    eligible: Vec<GemvSet<'a>>,
    rest: Vec<GemvSet<'a>>,
}

/// Selected direct-load NAX cooperative-matrix kernel family for short prompt
/// / continuation batches (`gemv_limit < m <= GEMV_MAX_ROWS_VERIFY`) in
/// `ProjectionRows::project`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CmatQuantPath {
    Q5KRaw,
    Q6KRaw,
    Q4KLegacy,
    Q8_0RepackedF32,
    Q8_0F32,
    Q8_0Legacy,
}

impl CmatQuantPath {
    pub(crate) const ALL: [Self; 6] = [
        Self::Q5KRaw,
        Self::Q6KRaw,
        Self::Q4KLegacy,
        Self::Q8_0RepackedF32,
        Self::Q8_0F32,
        Self::Q8_0Legacy,
    ];

    pub(crate) fn dispatch(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
    ) -> Result<()> {
        match self {
            Self::Q5KRaw => gemv_cmat_q5_k_raw_sets(ctx, pass, sets, x, m),
            Self::Q6KRaw => gemv_cmat_q6_k_raw_sets(ctx, pass, sets, x, m),
            Self::Q4KLegacy => gemv_cmat_q4_k_sets(ctx, pass, sets, x, m),
            Self::Q8_0RepackedF32 => {
                gemv_cmat_q8_0_repacked_f32_sets(ctx, pass, sets, x, m)
            }
            Self::Q8_0F32 => gemv_cmat_q8_0_f32_sets(ctx, pass, sets, x, m),
            Self::Q8_0Legacy => gemv_cmat_q8_0_sets(ctx, pass, sets, x, m),
        }
    }
}

/// Selects the direct-load NAX cooperative-matrix path for a single dense
/// quantized projection `w` with contiguous F32 input `x` and `m` in
/// `1..=GEMV_MAX_ROWS_VERIFY` (used by `ProjectionRows::project` for short
/// prompts `m > gemv_limit && m <= 16`).
pub(crate) fn cmat_quant_path(
    ctx: &MetalContext,
    w: &QWeight,
    x: &Tensor,
    m: usize,
) -> Option<CmatQuantPath> {
    if x.dtype() != DType::F32 {
        return None;
    }
    let caps = GpuCaps::from_ctx(ctx);
    let key = LinearDispatchKey::new(w.ty, w.layout, ActDType::F32, m, caps);
    if !key.gpu_caps.is_linux
        || !key.gpu_caps.matrix_units
        || !(1..=GEMV_MAX_ROWS_VERIFY).contains(&key.m)
        || !aligned_offset(x, 4)
        || u32::try_from(w.cols).is_err()
        || u32::try_from(w.row_bytes).is_err()
        || u32::try_from(w.rows).is_err()
        || !vec_rows_fit_i32(key.m, w.cols, 4)
    {
        return None;
    }
    if key.is_repacked_q8_0() {
        let variant =
            cmat_q8_0_repacked_f32_variant(w.rows, w.cols, m, GemvMode::WideVerify);
        return (key.weight_dtype == GgmlType::Q8_0
            && w.cols >= 32
            && w.cols.is_multiple_of(32)
            && w.t.binding().1.is_multiple_of(16)
            && repacked_q8_0_fits_u32(w)
            && key.gpu_caps.max_wg >= variant.tg)
            .then_some(CmatQuantPath::Q8_0RepackedF32);
    }
    if !key.is_row_major() {
        return None;
    }
    match key.weight_dtype {
        GgmlType::Q4K => {
            // Keep short-prompt Q4_K on `cmat_q4_k_n16_sk4` (`Q4KLegacy`), which
            // avoids `sum(x)` shuffles and runs 7.3% faster than `raw_sk8` on
            // wide Agnes-3.0-Flash-Q4_K `p=12` prompts (176.2 vs 163.4 tok/s on
            // M5 Max, 2026-12-20).
            if cmat_q4_k_dispatch_enabled()
                && ctx.max_workgroup_invocations() >= 128
                && w.rows >= CMAT_Q4K_DISPATCH_MIN_ROWS
                && w.cols >= 256
                && w.cols.is_multiple_of(256)
                && w.row_bytes == (w.cols / 256) * 144
                && w.t.binding().1.is_multiple_of(4)
                && cmat_quant_fits_u16(w)
            {
                Some(CmatQuantPath::Q4KLegacy)
            } else {
                None
            }
        }
        GgmlType::Q5K => (cmat_q5_k_raw_mode() != CmatKquantRawMode::Off
            && cmat_kquant_raw_weight_ok(
                w,
                GgmlType::Q5K,
                w.cols,
                CMAT_KQUANT_RAW_DISPATCH_MIN_ROWS,
            )
            && ctx.max_workgroup_invocations()
                >= cmat_kquant_raw_variant(GgmlType::Q5K, w.rows, w.cols).tg)
            .then_some(CmatQuantPath::Q5KRaw),
        GgmlType::Q6K => (cmat_q6_k_raw_mode() != CmatKquantRawMode::Off
            && cmat_kquant_raw_weight_ok(
                w,
                GgmlType::Q6K,
                w.cols,
                CMAT_KQUANT_RAW_DISPATCH_MIN_ROWS,
            )
            && ctx.max_workgroup_invocations()
                >= cmat_kquant_raw_variant(GgmlType::Q6K, w.rows, w.cols).tg)
            .then_some(CmatQuantPath::Q6KRaw),
        GgmlType::Q8_0 => {
            if !cmat_q8_0_dispatch_enabled() {
                return None;
            }
            if w.rows >= CMAT_Q8_0_DISPATCH_MIN_ROWS
                && ctx.max_workgroup_invocations() >= 128
                && w.cols >= 32
                && w.cols.is_multiple_of(32)
                && w.row_bytes == (w.cols / 32) * 34
                && w.t.binding().1.is_multiple_of(4)
                && cmat_quant_fits_u16(w)
            {
                Some(CmatQuantPath::Q8_0Legacy)
            } else if cmat_q8_0_f32_mode() != CmatQ8F32Mode::Off
                && cmat_q8_0_f32_weight_ok(w, w.cols, cmat_q8_0_f32_min_rows())
                && ctx.max_workgroup_invocations()
                    >= cmat_q8_0_f32_variant(w.rows, w.cols).tg
            {
                Some(CmatQuantPath::Q8_0F32)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn cmat_quant_partition<'a>(
    ctx: &MetalContext,
    sets: &[GemvSet<'a>],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
    max_rows: usize,
    mode: GemvMode,
) -> Option<CmatQuantSplit<'a>> {
    // Only take NAX `cmat` inside `gemv_dispatch` for wide batches (`m = 9..=16`),
    // where `cmat_*_n16_sk4` beats chunked scalar `r4` by 2.0-3.8x. Keeping
    // `m = 1..=8` on exact F32 scalar `r4` preserves peak 342-597 GB/s decode
    // and speculative-verify throughput plus bit-exact `m = 1..=8` invariance.
    // Under `GemvMode::WideVerify`, Q8_0 with `cols >= 1024` already runs the
    // exact-F32 1-row/thread `g16_gemv_q8_0_r1_m1..16` kernel across all
    // `m = 1..=16`, so preserve that path without switching precision at m = 9.
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 128
        || mode == GemvMode::R2
        || !(GEMV_MAX_ROWS_WIDE + 1..=GEMV_MAX_ROWS_VERIFY).contains(&m)
    {
        return None;
    }
    let w0 = sets.first()?.0;
    let (ty, block_vals, block_bytes, min_rows) = match w0.ty {
        GgmlType::Q4K if cmat_q4_k_dispatch_enabled() => {
            (GgmlType::Q4K, 256usize, 144usize, CMAT_Q4K_DISPATCH_MIN_ROWS)
        }
        GgmlType::Q8_0
            if cmat_q8_0_dispatch_enabled()
                && !(mode == GemvMode::WideVerify
                    && g16_wide_enabled()
                    && w0.cols >= 1024) =>
        {
            (GgmlType::Q8_0, 32usize, 34usize, CMAT_Q8_0_DISPATCH_MIN_ROWS)
        }
        _ => return None,
    };
    if !w0.cols.is_multiple_of(block_vals)
        || w0.row_bytes != (w0.cols / block_vals) * block_bytes
        || l.x_group < max_rows
        || l.x_row_stride < w0.cols
        || !l.x_row_stride.is_multiple_of(4)
        || m.checked_mul(l.x_row_stride / 4)
            .and_then(|v| i32::try_from(v).ok())
            .is_none()
        || !aligned_offset(x, 4)
        || !(l.y_row_stride == 0 || sets.iter().all(|(w, _)| l.y_row_stride >= w.rows))
    {
        return None;
    }
    let mut eligible = Vec::with_capacity(sets.len());
    let mut rest = Vec::new();
    for &(w, y) in sets {
        if w.ty == ty
            && w.rows >= min_rows
            && w.cols == w0.cols
            && w.row_bytes == w0.row_bytes
            && w.t.binding().1.is_multiple_of(4)
            && cmat_quant_fits_u16(w)
        {
            eligible.push((w, y));
        } else {
            rest.push((w, y));
        }
    }
    if eligible.is_empty() {
        return None;
    }
    Some(CmatQuantSplit { ty, eligible, rest })
}

fn dispatch_remaining_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
    mode: GemvMode,
) -> Result<()> {
    let max_m = sets
        .iter()
        .map(|(w, _)| mode.max_rows_for(ctx, w))
        .min()
        .unwrap_or(GEMV_MAX_ROWS);
    if m <= max_m {
        return gemv_dispatch(ctx, pass, sets, x, m, l, mode);
    }
    let w0 = sets[0].0;
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let x_groups = max_rows.div_ceil(l.x_group);
    for (off, chunk) in row_chunks(m, max_m) {
        let xv = x.view(
            off * l.x_row_stride,
            &[(chunk - 1) * l.x_row_stride + x_groups * w0.cols],
        )?;
        with_outputs(sets, off, chunk, l.y_row_stride, |group| {
            gemv_dispatch(ctx, pass, group, &xv, chunk, l, mode)
        })?;
    }
    Ok(())
}

/// Direct-load `MAT_K64` cooperative-matrix BF16 GEMV/small-batch GEMM for
/// `m` in `1..=16`, `K % 64 == 0`, and `1..=8` BF16 weight matrices sharing F32 `x`.
/// Requires `ctx.matrix_units()`. Bit-exact across `m` in `1..=16`.
pub fn gemv_cmat_bf16_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    let mut xsets: Vec<(&QWeight, &Tensor, u8)> = Vec::with_capacity(sets.len());
    for &(w, y) in sets {
        xsets.push((w, y, 0));
    }
    gemv_cmat_bf16_sets_x3(ctx, pass, [x, x, x], &xsets, m)
}

fn gemv_cmat_bf16_sets_x3_with_kernel(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    xs: [&Tensor; 3],
    sets: &[(&QWeight, &Tensor, u8)],
    m: usize,
    kernel: CmatKernel,
) -> Result<()> {
    let w0 = sets[0].0;
    let mut groups = 0usize;
    let mut x_mask = 0u32;
    for (s, &(w, y, xi)) in sets.iter().enumerate() {
        ensure!(xi < 3, "cmat_bf16 x_idx {xi} >= 3");
        ensure!(
            w.ty == GgmlType::Bf16 && w.cols == w0.cols && w.row_bytes == w0.row_bytes,
            "cmat_bf16 sets of different types or widths"
        );
        check_f32(&[y])?;
        ensure!(y.numel() >= m * w.rows, "cmat_bf16 output of {}", y.numel());
        groups += w.rows.div_ceil(kernel.rows_per_wg);
        x_mask |= u32::from(xi) << (2 * s);
    }
    let x0b = xs[0].binding();
    let mut bindings = [x0b; 19];
    bindings[1] = xs[1].binding();
    bindings[2] = xs[2].binding();
    for (s, &(w, y, _)) in sets.iter().enumerate() {
        bindings[3 + s] = w.t.binding();
        bindings[11 + s] = y.binding();
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _, _)| w.rows));
    let pipeline = ctx.pipeline(kernel.name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[
            &u32_bytes(w0.cols),
            &u32_bytes(m),
            &x_mask.to_le_bytes(),
            &rows(0),
            &rows(1),
            &rows(2),
            &rows(3),
            &rows(4),
            &rows(5),
            &rows(6),
            &rows(7),
        ],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (kernel.tg, 1, 1) },
    )
}

/// Multi-input variant of [`gemv_cmat_bf16_sets`]: up to 8 BF16 weight sets
/// across up to 3 F32 input tensors `xs[0..3]` (each set picks `x_idx in 0..3`),
/// partitioned by per-weight split-K tier so grouped vs single calls keep the
/// exact same reduction order.
pub fn gemv_cmat_bf16_sets_x3(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    xs: [&Tensor; 3],
    sets: &[(&QWeight, &Tensor, u8)],
    m: usize,
) -> Result<()> {
    ensure!(ctx.matrix_units(), "gemv_cmat_bf16_sets_x3 requires matrix units");
    ensure!((1..=8).contains(&sets.len()), "cmat_bf16 of {} sets", sets.len());
    ensure!((1..=16).contains(&m), "cmat_bf16 of {m} rows");
    let is_bf16 = xs[0].dtype() == DType::BF16;
    if is_bf16 {
        for x in xs {
            ensure!(
                x.dtype() == DType::BF16,
                "cmat_bf16_bx requires BF16 inputs, got {:?}",
                x.dtype()
            );
        }
    } else {
        check_f32(&xs)?;
    }
    let w0 = sets[0].0;
    ensure!(
        w0.ty == GgmlType::Bf16,
        "cmat_bf16 requires Bf16 weights, got {:?}",
        w0.ty
    );
    ensure!(
        w0.cols.is_multiple_of(64),
        "cmat_bf16 row of {} values (requires multiple of 64)",
        w0.cols
    );
    ensure!(
        w0.row_bytes == w0.cols * 2,
        "cmat_bf16 row_bytes {} != {}",
        w0.row_bytes,
        w0.cols * 2
    );
    ensure!(
        u32::try_from(w0.cols).is_ok()
            && sets.iter().all(|(w, _, _)| u32::try_from(w.rows).is_ok()),
        "cmat_bf16 layout exceeds u32 kernel parameter range"
    );
    for x in xs {
        ensure!(x.numel() >= m * w0.cols, "cmat_bf16 input of {} values", x.numel());
    }
    // Validate every set before partitioning or encoding any GPU dispatch so
    // an invalid later set cannot leave an earlier split-K tier encoded.
    for &(w, y, xi) in sets {
        ensure!(xi < 3, "cmat_bf16 x_idx {xi} >= 3");
        ensure!(
            w.ty == GgmlType::Bf16 && w.cols == w0.cols && w.row_bytes == w0.row_bytes,
            "cmat_bf16 sets of different types or widths"
        );
        check_f32(&[y])?;
        ensure!(y.numel() >= m * w.rows, "cmat_bf16 output of {}", y.numel());
    }
    let total_rows: usize = sets.iter().map(|(w, _, _)| w.rows).sum();
    if !is_bf16 && sets.len() == 1 && total_rows <= 256 && m <= 8 {
        let (w, y, xi) = sets[0];
        let pipeline =
            ctx.pipeline("glm53_gemv_bf16_narrow", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[xs[usize::from(xi)].binding(), w.t.binding(), y.binding()],
            &[&u32_bytes(w.cols), &u32_bytes(m), &u32_bytes(w.rows)],
            Grid::Threadgroups { groups: (w.rows, m, 1), threadgroup: (96, 1, 1) },
        );
    }
    let mut sk8 = Vec::new();
    let mut sk4 = Vec::new();
    let mut sg4 = Vec::new();
    for &(w, y, xi) in sets {
        if w.rows >= CMAT_WIDE_ROWS_THRESHOLD {
            sg4.push((w, y, xi));
        } else if w.rows >= 1024 {
            sk4.push((w, y, xi));
        } else {
            sk8.push((w, y, xi));
        }
    }
    if !sk8.is_empty() {
        gemv_cmat_bf16_sets_x3_with_kernel(
            ctx,
            pass,
            xs,
            &sk8,
            m,
            cmat_bf16_kernel(is_bf16, 0),
        )?;
    }
    if !sk4.is_empty() {
        gemv_cmat_bf16_sets_x3_with_kernel(
            ctx,
            pass,
            xs,
            &sk4,
            m,
            cmat_bf16_kernel(is_bf16, 1024),
        )?;
    }
    if !sg4.is_empty() {
        gemv_cmat_bf16_sets_x3_with_kernel(
            ctx,
            pass,
            xs,
            &sg4,
            m,
            cmat_bf16_kernel(is_bf16, CMAT_WIDE_ROWS_THRESHOLD),
        )?;
    }
    Ok(())
}

/// Multi-input scalar/vector BF16 GEMV (no matrix units required): up to 8
/// BF16 weight sets across up to 3 F32 input tensors `xs[0..3]` (each set
/// picks `x_idx in 0..3`), all in ONE single GPU dispatch.
pub fn gemv_bf16_sets_x3(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    xs: [&Tensor; 3],
    sets: &[(&QWeight, &Tensor, u8)],
    m: usize,
) -> Result<()> {
    ensure!((1..=8).contains(&sets.len()), "gemv_bf16_x3 of {} sets", sets.len());
    ensure!((1..=8).contains(&m), "gemv_bf16_x3 of {m} rows");
    check_f32(&xs)?;
    let w0 = sets[0].0;
    ensure!(
        w0.ty == GgmlType::Bf16,
        "gemv_bf16_x3 requires Bf16 weights, got {:?}",
        w0.ty
    );
    ensure!(
        w0.cols.is_multiple_of(8),
        "gemv_bf16_x3 row of {} values (requires multiple of 8)",
        w0.cols
    );
    ensure!(
        w0.row_bytes == w0.cols * 2,
        "gemv_bf16_x3 row_bytes {} != {}",
        w0.row_bytes,
        w0.cols * 2
    );
    ensure!(
        u32::try_from(w0.cols).is_ok()
            && sets.iter().all(|(w, _, _)| u32::try_from(w.rows).is_ok()),
        "gemv_bf16_x3 layout exceeds u32 kernel parameter range"
    );
    for x in xs {
        ensure!(x.numel() >= m * w0.cols, "gemv_bf16_x3 input of {} values", x.numel());
    }
    let total_rows: usize = sets.iter().map(|(w, _, _)| w.rows).sum();
    if total_rows == 0 {
        return Ok(());
    }
    if sets.len() == 1 && total_rows <= 256 {
        let (w, y, xi) = sets[0];
        ensure!(xi < 3, "gemv_bf16_x3 x_idx {xi} >= 3");
        check_f32(&[y])?;
        ensure!(y.numel() >= m * w.rows, "gemv_bf16_x3 narrow output of {}", y.numel());
        let pipeline =
            ctx.pipeline("glm53_gemv_bf16_narrow", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[xs[usize::from(xi)].binding(), w.t.binding(), y.binding()],
            &[&u32_bytes(w.cols), &u32_bytes(m), &u32_bytes(w.rows)],
            Grid::Threadgroups { groups: (w.rows, m, 1), threadgroup: (96, 1, 1) },
        );
    }
    let mut groups = 0usize;
    let mut x_mask = 0u32;
    for (s, &(w, y, xi)) in sets.iter().enumerate() {
        ensure!(xi < 3, "gemv_bf16_x3 x_idx {xi} >= 3");
        ensure!(
            w.ty == GgmlType::Bf16 && w.cols == w0.cols && w.row_bytes == w0.row_bytes,
            "gemv_bf16_x3 sets of different types or widths"
        );
        check_f32(&[y])?;
        ensure!(y.numel() >= m * w.rows, "gemv_bf16_x3 output of {}", y.numel());
        groups += w.rows.div_ceil(16);
        x_mask |= u32::from(xi) << (2 * s);
    }
    let x0b = xs[0].binding();
    let mut bindings = [x0b; 19];
    bindings[1] = xs[1].binding();
    bindings[2] = xs[2].binding();
    for (s, &(w, y, _)) in sets.iter().enumerate() {
        bindings[3 + s] = w.t.binding();
        bindings[11 + s] = y.binding();
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _, _)| w.rows));
    let pipeline = ctx.pipeline(gemv_bf16_x3_name(m)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[
            &u32_bytes(w0.cols),
            &u32_bytes(m),
            &x_mask.to_le_bytes(),
            &rows(0),
            &rows(1),
            &rows(2),
            &rows(3),
            &rows(4),
            &rows(5),
            &rows(6),
            &rows(7),
        ],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (256, 1, 1) },
    )
}

fn gemv_dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
    mode: GemvMode,
) -> Result<()> {
    ensure!((1..=4).contains(&sets.len()), "GEMV of {} sets", sets.len());
    ensure!(l.x_group > 0, "GEMV x_group must be positive");
    let w0 = sets[0].0;
    if w0.mlx.is_some() {
        ensure!(
            sets.iter().all(|(w, _)| w.mlx.is_some()),
            "GEMV sets cannot mix MLX and GGUF weights"
        );
        ensure!(m >= 1, "GEMV of {m} rows");
        check_f32(&[x])?;
        for &(w, y) in sets {
            let qw =
                w.mlx.as_ref().ok_or_else(|| anyhow::anyhow!("missing MLX weight"))?;
            crate::kernels::mlx_f32::gemv(
                ctx,
                pass,
                qw,
                x,
                y,
                m,
                l.x_group,
                l.x_row_stride,
                l.y_row_stride,
                0,
                0,
            )?;
        }
        return Ok(());
    }
    ensure!(
        sets.iter().all(|(w, _)| w.mlx.is_none()),
        "GEMV sets cannot mix GGUF and MLX weights"
    );
    ensure!(
        u32::try_from(w0.cols).is_ok()
            && u32::try_from(w0.row_bytes).is_ok()
            && u32::try_from(l.x_group).is_ok()
            && u32::try_from(l.x_row_stride).is_ok()
            && u32::try_from(l.y_row_stride).is_ok()
            && sets.iter().all(|(w, _)| u32::try_from(w.rows).is_ok()),
        "GEMV layout exceeds u32 kernel parameter range"
    );
    ensure!((1..=mode.max_rows_for(ctx, w0)).contains(&m), "GEMV of {m} rows");
    check_f32(&[x])?;
    let tasks = w0.cols / 32;
    ensure!(
        w0.cols.is_multiple_of(32) && (tasks >= 32 || tasks.is_power_of_two()),
        "GEMV row of {} values",
        w0.cols
    );
    let max_rows = sets.iter().map(|(w, _)| w.rows).max().unwrap_or(0);
    let total_rows: usize = sets.iter().map(|(w, _)| w.rows).sum();
    // Validate per-set homogeneity and buffer bounds up front before any fast-
    // path partition encodes a partial dispatch into `pass`.
    for &(w, y) in sets {
        ensure!(
            w.ty == w0.ty
                && w.layout == w0.layout
                && w.cols == w0.cols
                && w.row_bytes == w0.row_bytes,
            "GEMV sets of different types, layouts, or widths"
        );
        check_f32(&[y])?;
        let stride = if l.y_row_stride == 0 { w.rows } else { l.y_row_stride };
        ensure!(y.numel() >= (m - 1) * stride + w.rows, "GEMV output of {}", y.numel());
        let x_groups = w.rows.div_ceil(l.x_group);
        ensure!(
            x.numel() >= (m - 1) * l.x_row_stride + x_groups * w.cols,
            "GEMV input of {} values",
            x.numel()
        );
    }
    if w0.layout == QWeightLayout::Q4KNaxTile16x32 {
        return gemv_q4_k_repacked_sets_with_layout(ctx, pass, sets, x, m, l);
    }
    if w0.layout == QWeightLayout::Q8_0NaxTile16x32 {
        return gemv_cmat_q8_0_repacked_f32_sets_with_layout(
            ctx, pass, sets, x, m, l, mode,
        );
    }
    if let Some(CmatQ8F32Split { eligible, rest }) =
        cmat_q8_0_f32_partition(ctx, w0, sets, x, m, l, max_rows, mode)
    {
        gemv_cmat_q8_0_f32_sets_with_layout(ctx, pass, &eligible, x, m, l)?;
        if !rest.is_empty() {
            dispatch_remaining_sets(ctx, pass, &rest, x, m, l, mode)?;
        }
        return Ok(());
    }
    if mode == GemvMode::WideVerify
        && ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 256
        && q8_ozaki_enabled()
        && w0.ty == GgmlType::Q8_0
        && w0.cols >= 1024
        && w0.cols.is_multiple_of(32)
        && (1..=16).contains(&m)
        && l.x_group >= max_rows
        && l.x_row_stride == w0.cols
        && (l.y_row_stride == 0 || (sets.len() == 1 && l.y_row_stride == w0.rows))
        && x.binding().1.is_multiple_of(4)
        && sets.iter().all(|(w, _)| w.t.binding().1.is_multiple_of(2))
        && max_rows.saturating_mul(w0.row_bytes / 2) < (1usize << 31)
    {
        return gemv_cmat_q8_0_ozaki_sets(ctx, pass, sets, x, m);
    }
    // Single-MMA raw-integer BF16 cooperative-matrix K-quant GEMV (`Q4_K`,
    // `Q5_K`, `Q6_K`) runs before legacy `cmat_quant_partition` so `Q4_K` at
    // `m = 9..=16` upgrades to the exact-weight raw-int kernel too (measured on
    // M5 Max 2026-12-20: 1.08x-1.71x faster than legacy `cmat_q4_k_n16_sk4`
    // using `raw_sk8`, and avoids BF16 weight dequant rounding).
    if let Some(CmatKquantRawSplit { ty, eligible, rest }) =
        cmat_kquant_raw_partition(ctx, w0, sets, x, m, l, max_rows, mode)
    {
        gemv_cmat_kquant_raw_sets_with_layout(ctx, pass, ty, &eligible, x, m, l)?;
        if !rest.is_empty() {
            dispatch_remaining_sets(ctx, pass, &rest, x, m, l, mode)?;
        }
        return Ok(());
    }
    // On Linux matrix-unit GPUs, route wide batches (`m = 9..=16`) of eligible
    // Q4_K (>= 512 rows) and non-WideVerify Q8_0 (>= 1024 rows) projections
    // through direct-load cooperative-matrix `n16_sk4` kernels, while keeping
    // `m = 1..=8` on exact F32 scalar `r4` (and WideVerify Q8_0 on Ozaki NAX / `r1`).
    // Partitioning eligible vs ineligible weights ensures every weight runs
    // the exact same kernel and precision whether grouped or alone.
    if let Some(CmatQuantSplit { ty, eligible, rest }) =
        cmat_quant_partition(ctx, sets, x, m, l, max_rows, mode)
    {
        gemv_cmat_quant_sets(ctx, pass, ty, &eligible, x, m, l)?;
        if !rest.is_empty() {
            dispatch_remaining_sets(ctx, pass, &rest, x, m, l, mode)?;
        }
        return Ok(());
    }
    // On Linux matrix-unit GPUs, route contiguous wide BF16 projections
    // (each weight >= 1024 rows) through the cooperative-matrix kernels across
    // m = 1..=16. Partitioning eligible vs ineligible weights preserves full
    // F32 precision for routers/narrow projections even when grouped with wide
    // siblings, and keeps every weight's kernel identical whether grouped or
    // projected alone.
    if cfg!(target_os = "linux")
        && ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 128
        && cmat_bf16_dispatch_enabled()
        && w0.ty == GgmlType::Bf16
        && w0.cols.is_multiple_of(64)
        && w0.row_bytes == w0.cols * 2
        && (1..=GEMV_MAX_ROWS_VERIFY).contains(&m)
        && l.x_group >= max_rows
        && l.x_row_stride == w0.cols
        && (l.y_row_stride == 0 || (sets.len() == 1 && l.y_row_stride == w0.rows))
        && x.binding().1.is_multiple_of(4)
        && m.checked_mul(w0.cols / 4).and_then(|v| i32::try_from(v).ok()).is_some()
    {
        let mut narrow: Vec<(&QWeight, &Tensor, u8)> = Vec::with_capacity(sets.len());
        let mut wide: Vec<(&QWeight, &Tensor, u8)> = Vec::with_capacity(sets.len());
        let mut rest: Vec<(&QWeight, &Tensor)> = Vec::new();
        for &(w, y) in sets {
            if w.ty == GgmlType::Bf16
                && w.rows >= CMAT_BF16_DISPATCH_MIN_ROWS
                && w.cols == w0.cols
                && w.row_bytes == w0.row_bytes
                && w.t.binding().1.is_multiple_of(4)
                && w.rows
                    .checked_mul(w.cols / 8)
                    .and_then(|v| i32::try_from(v).ok())
                    .is_some()
            {
                if w.rows >= CMAT_WIDE_ROWS_THRESHOLD {
                    wide.push((w, y, 0));
                } else {
                    narrow.push((w, y, 0));
                }
            } else {
                rest.push((w, y));
            }
        }
        if !narrow.is_empty() || !wide.is_empty() {
            ensure!(
                x.numel() >= m * w0.cols,
                "cmat_bf16 input of {} values",
                x.numel()
            );
            if !narrow.is_empty() {
                gemv_cmat_bf16_sets_x3_with_kernel(
                    ctx,
                    pass,
                    [x, x, x],
                    &narrow,
                    m,
                    cmat_bf16_kernel(false, 1024),
                )?;
            }
            if !wide.is_empty() {
                gemv_cmat_bf16_sets_x3_with_kernel(
                    ctx,
                    pass,
                    [x, x, x],
                    &wide,
                    m,
                    cmat_bf16_kernel(false, CMAT_WIDE_ROWS_THRESHOLD),
                )?;
            }
            if !rest.is_empty() {
                dispatch_remaining_sets(ctx, pass, &rest, x, m, l, mode)?;
            }
            return Ok(());
        }
    }
    // Per-row SK=3 narrow BF16 GEMV (96 threads, grid (N, M, 1)): keeps all
    // GPU cores busy on L2-resident narrow matrices (e.g. MoE routers N=128,
    // control projections N=64) without requiring matrix units.
    if sets.len() == 1
        && w0.ty == GgmlType::Bf16
        && w0.rows > 0
        && w0.rows <= 256
        && w0.row_bytes == w0.cols * 2
        && m <= 8
        && l.x_group >= w0.rows
        && l.x_row_stride == w0.cols
        && (l.y_row_stride == 0 || l.y_row_stride == w0.rows)
    {
        let (w, y) = sets[0];
        let pipeline =
            ctx.pipeline("glm53_gemv_bf16_narrow", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[x.binding(), w.t.binding(), y.binding()],
            &[&u32_bytes(w.cols), &u32_bytes(m), &u32_bytes(w.rows)],
            Grid::Threadgroups { groups: (w.rows, m, 1), threadgroup: (96, 1, 1) },
        );
    }
    let g16_ok = x.binding().1.is_multiple_of(4)
        && (w0.ty != GgmlType::Q4K
            || sets.iter().all(|(w, _)| {
                w.t.binding().1.is_multiple_of(4) && w.row_bytes == (w.cols / 256) * 144
            }))
        && (w0.ty != GgmlType::Iq4Xs
            || sets.iter().all(|(w, _)| {
                w.t.binding().1.is_multiple_of(4) && w.row_bytes == (w.cols / 256) * 136
            }));
    let g16_for = |rows: usize| {
        if g16_ok {
            g16_gemv_name(ctx, w0.ty, w0.cols, rows, max_rows, l, mode)
        } else {
            None
        }
    };
    // Wide G16 dispatches (m in 5..=8 where only the G16 m1..m4 kernels
    // apply: Q4_K, Q5_K, Q4_0, and layouts g16_gemv_wide refuses) chunk into
    // <= 4 rows so they use the exact same G16 summation order as m=1.
    if m > GEMV_MAX_ROWS && g16_for(m).is_none() && g16_for(1).is_some() {
        for (off, chunk) in row_chunks(m, GEMV_MAX_ROWS) {
            let x_groups = max_rows.div_ceil(l.x_group);
            let xv = x.view(
                off * l.x_row_stride,
                &[(chunk - 1) * l.x_row_stride + x_groups * w0.cols],
            )?;
            with_outputs(sets, off, chunk, l.y_row_stride, |group| {
                gemv_dispatch(ctx, pass, group, &xv, chunk, l, mode)
            })?;
        }
        return Ok(());
    }
    // Non-standard layouts (e.g. unaligned stride/binding) can pass
    // max_rows_for() = 16 yet miss both cmat_bf16 and g16_gemv_name; chunk
    // them through the generic glm53_gemv row limit so they still run with
    // the same reduction order as m = 1 (IQ4_XS off G13..G16: four rows).
    let generic_rows = generic_gemv_max_rows(w0.ty);
    if m > generic_rows && g16_for(m).is_none() {
        for (off, chunk) in row_chunks(m, generic_rows) {
            let x_groups = max_rows.div_ceil(l.x_group);
            let xv = x.view(
                off * l.x_row_stride,
                &[(chunk - 1) * l.x_row_stride + x_groups * w0.cols],
            )?;
            with_outputs(sets, off, chunk, l.y_row_stride, |group| {
                gemv_dispatch(ctx, pass, group, &xv, chunk, l, mode)
            })?;
        }
        return Ok(());
    }
    let g16 = g16_for(m);
    // DeepSeek V4's two-weight-rows Q8_0 kernel (`r2`: gemv_sets_r2,
    // gemv_with_r2), for any activation row count so that a row computes
    // the same in any run: rows of 1 024 values, a lane one task, sixteen
    // rows a threadgroup (gemv_timing m = 6, 2026-11-15: 32768 x 1024
    // 125 -> 110 us). Longer rows lost: the two rows' registers across the
    // loop (4096 x 8192 163 -> 204 us), and with each pair's tasks split
    // over two subgroups (155 us at six rows) plain decoding paid 1.5%.
    // Pairs of weight rows lie inside one input group.
    let r2 = mode == GemvMode::R2
        && g16.is_none()
        && w0.ty == GgmlType::Q8_0
        && tasks == 32
        && l.x_group.is_multiple_of(2);
    let q8_mode = glm53_q8_gemv_mode(m);
    let q8_base_ok = g16.is_none()
        && ctx.shader_int8()
        && w0.ty == GgmlType::Q8_0
        && tasks >= 32
        && x.binding().1.is_multiple_of(4)
        && sets.iter().all(|(w, _)| {
            w.t.binding().1.is_multiple_of(2) && w.row_bytes == tasks * 34
        });
    // Hardware `shaderInt8` R=1 Q8_0 GEMV (exact same 256 thr/WG, 8 rows/WG
    // geometry and grid as `base`, using `unpack8` + `u16vec4` + readonly
    // loads), bit-exact with `base` across `m = 1..=4`. Opt-in via
    // `LILY_GLM53_Q8_MODE=r1` (default for `m <= 4` is `base`).
    let q8_r1_i8 = !r2 && q8_base_ok && m <= GEMV_MAX_ROWS && q8_mode == Q8GemvMode::R1;
    // Hardware `shaderInt8` paired Q8_0 R2 kernel (256 threads/WG, 16 rows/WG,
    // `unpack8` + `u16vec4`, no `w[32]` register arrays), bit-exact across
    // `m = 1..=8`.
    let q8_r2_i8 = if r2 {
        q8_mode != Q8GemvMode::Base
            && ctx.shader_int8()
            && x.binding().1.is_multiple_of(4)
            && sets.iter().all(|(w, _)| {
                w.t.binding().1.is_multiple_of(2) && w.row_bytes == tasks * 34
            })
    } else {
        q8_base_ok
            && q8_mode == Q8GemvMode::R2
            && (l.x_group >= max_rows || l.x_group.is_multiple_of(2))
    };
    // Hardware `shaderInt8` 4-rows/thread Q8_0 GEMV (64 threads/WG, 8 rows/WG,
    // 32 lanes/row coalesced reads, 4x X reuse at m = 1..2, 2x at m = 3..4),
    // bit-exact across `m = 1..=8` and single-set vs multi-set dispatches.
    let q8_r4_i8 = !r2
        && q8_base_ok
        && q8_mode == Q8GemvMode::R4
        && (l.x_group >= max_rows || l.x_group.is_multiple_of(4));
    // Streaming 2-rows/subgroup F16 GEMV for m >= 2 (m = 1 keeps baseline
    // glm53_gemv_f16_m1, which is faster on M5 Max DeepSeek-V4 decode).
    let f16_r2 = !r2
        && !q8_r1_i8
        && !q8_r2_i8
        && !q8_r4_i8
        && g16.is_none()
        && w0.ty == GgmlType::F16
        && m >= 2
        && tasks >= 32
        && (l.x_group >= max_rows || l.x_group.is_multiple_of(2))
        && x.binding().1.is_multiple_of(4)
        && sets.iter().all(|(w, _)| {
            w.t.binding().1.is_multiple_of(4) && w.row_bytes == w.cols * 2
        });
    // Two-row BF16 streaming GEMV for m >= 2 (cuts X load issue traffic 2x while
    // keeping 16 rows/TG for full GPU occupancy on N >= 1024).
    let bf16_r2 = !r2
        && !q8_r1_i8
        && !q8_r2_i8
        && !q8_r4_i8
        && !f16_r2
        && g16.is_none()
        && w0.ty == GgmlType::Bf16
        && m >= 2
        && tasks >= 32
        && l.x_group >= max_rows
        && total_rows >= 1024;
    // Four-row Q4_0 m=1 GEMV for wide LM heads (shares X loads and -8*sum(x) across 4 rows).
    let q4_0_r4 = !r2
        && !q8_r1_i8
        && !q8_r2_i8
        && !q8_r4_i8
        && !f16_r2
        && !bf16_r2
        && g16.is_none()
        && w0.ty == GgmlType::Q4_0
        && m == 1
        && tasks >= 32
        && l.x_group >= max_rows
        && max_rows >= GEMV_R2_MIN_ROWS;
    // Two rows a subgroup share one input row, so grouped inputs (GLM's
    // per-head attn_k_b) take one; the G16 kernels set their own rows.
    let r = if !r2
        && !q8_r1_i8
        && !q8_r2_i8
        && !q8_r4_i8
        && !f16_r2
        && !bf16_r2
        && !q4_0_r4
        && g16.is_none()
        && l.x_group >= max_rows
    {
        let fallback = gemv_rows_per_subgroup(w0.ty, m, total_rows);
        #[cfg(target_os = "linux")]
        if let Some(profile) = &ctx.gemv_profile
            && m == 1
            && sets.len() == 1
            && w0.ty == GgmlType::Q5K
            && w0.cols >= 1024
            && w0.cols.is_multiple_of(256)
            && max_rows.is_multiple_of(2)
            && l.x_group == max_rows
            && l.x_row_stride == w0.cols
            && (l.y_row_stride == 0 || l.y_row_stride == max_rows)
        {
            profile.choice(w0.ty, max_rows, w0.cols).unwrap_or(fallback)
        } else {
            fallback
        }
        #[cfg(not(target_os = "linux"))]
        fallback
    } else {
        1
    };
    let rows_per_tg = if let Some((_, rtg, _)) = g16 {
        rtg
    } else if r2 || q8_r2_i8 || bf16_r2 {
        16
    } else if q8_r4_i8 {
        8
    } else if f16_r2 {
        2
    } else if q4_0_r4 {
        32
    } else {
        let per_sg = 32 / tasks.min(32);
        8 * per_sg * r
    };
    let threads_per_tg = match g16 {
        Some((_, _, tg)) => tg,
        None if q8_r4_i8 => 64,
        None if f16_r2 => 32,
        None => 256,
    };
    let mut groups = 0;
    for &(w, _) in sets {
        groups += w.rows.div_ceil(rows_per_tg);
    }
    let mut bindings = vec![x.binding()];
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x.binding(), |(w, _)| w.t.binding()));
    }
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x.binding(), |(_, y)| y.binding()));
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    let name = match g16 {
        Some((name, _, _)) => name,
        None if q8_r2_i8 => gemv_r2_i8_name(m)?,
        None if r2 => gemv_r2_name(m)?,
        None if q8_r4_i8 => gemv_q8_0_r4_i8_name(m)?,
        None if q8_r1_i8 => gemv_q8_0_r1_i8_name(m)?,
        None if f16_r2 => gemv_f16_r2_name(m)?,
        None if bf16_r2 => gemv_bf16_r2_name(m)?,
        None if q4_0_r4 => "glm53_gemv_q4_0_m1_r4",
        None if r == 2 => match w0.ty {
            GgmlType::Q4K => "glm53_gemv_q4_k_m1_r2",
            GgmlType::Bf16 => "glm53_gemv_bf16_m1_r2",
            _ => "glm53_gemv_q5_k_m1_r2",
        },
        None => gemv_name(w0.ty, m)?,
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[
            &u32_bytes(w0.cols),
            &u32_bytes(m),
            &u32_bytes(w0.row_bytes),
            &rows(0),
            &rows(1),
            &rows(2),
            &rows(3),
            &u32_bytes(l.x_group),
            &u32_bytes(l.x_row_stride),
            &u32_bytes(l.y_row_stride),
        ],
        Grid::Threadgroups {
            groups: (groups, 1, 1),
            threadgroup: (threads_per_tg, 1, 1),
        },
    )
}

/// Weights of more rows than this take two rows a subgroup where a kernel
/// for it exists (Q5_K at one row: Gemma's LM head).
const GEMV_R2_MIN_ROWS: usize = 32768;

/// Weight rows a subgroup of the GEMV of `ty` takes for each of its lane
/// groups at `m` rows over weights of up to `rows` rows: two for a wide
/// Q5_K at one row (they share the x loads), else one.
fn gemv_rows_per_subgroup(ty: GgmlType, m: usize, rows: usize) -> usize {
    if m == 1
        && ((ty == GgmlType::Q5K && rows >= GEMV_R2_MIN_ROWS)
            || (ty == GgmlType::Bf16 && rows >= 1024))
    {
        2
    } else {
        1
    }
}

/// Rows (of activations) at which [`gemm`] takes over from the GEMV.
pub const GEMM_MIN_ROWS: usize = GEMV_MAX_ROWS + 1;

/// The GEMM's operand layout beyond `y[i][n] = w[n] . x[i]`, `x` and `y`
/// rows `ldx` and `ldy` elements apart; batch `b` (grid z) reads `x` from
/// `b * x_batch` elements on, weight rows from `b * w_batch` on, and writes
/// `y` from `b * y_batch` on.
#[derive(Clone, Copy)]
pub struct GemmLayout {
    pub ldx: usize,
    pub ldy: usize,
    pub batches: usize,
    pub x_batch: usize,
    pub w_batch: usize,
    pub y_batch: usize,
}

fn gemm_name(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "glm53_gemm_q8_0",
        GgmlType::Q4K => "glm53_gemm_q4_k",
        GgmlType::Bf16 => "glm53_gemm_bf16",
        GgmlType::F32 => "glm53_gemm_f32",
        GgmlType::F16 => "glm53_gemm_f16",
        GgmlType::Q4_0 => "glm53_gemm_q4_0",
        GgmlType::Q5K => "glm53_gemm_q5_k",
        GgmlType::Q6K => "glm53_gemm_q6_k",
        GgmlType::Iq4Nl => "glm53_gemm_iq4_nl",
        GgmlType::Iq2S => "glm53_gemm_iq2_s",
        GgmlType::Mxfp4 => "glm53_gemm_mxfp4",
        GgmlType::Nvfp4 => "glm53_gemm_nvfp4",
        GgmlType::Q2_0 => "glm53_gemm_q2_0",
        GgmlType::Iq2Xs => "glm53_gemm_iq2_xs",
        GgmlType::Iq3Xxs => "glm53_gemm_iq3_xxs",
        GgmlType::Iq1S => "glm53_gemm_iq1_s",
        GgmlType::Iq1M => "glm53_gemm_iq1_m",
        GgmlType::Iq4Xs => "glm53_gemm_iq4_xs",
        other => anyhow::bail!("no GLM GEMM over {other:?}"),
    })
}

/// `y[i][n] = w[n] . x[i]` for `m` rows on the matrix units (operands
/// rounded to bfloat16, f32 accumulation): the prefill's projections.
/// `n` is the weight rows a batch uses (all of `w`'s without batches).
#[allow(clippy::too_many_arguments)]
pub fn gemm_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    n: usize,
    l: GemmLayout,
) -> Result<()> {
    if let Some(ref qw) = w.mlx {
        check_f32(&[x, y])?;
        if m == 0 || n == 0 || l.batches == 0 {
            return Ok(());
        }
        for b in 0..l.batches {
            let w_b = if b == 0 && l.w_batch == 0 && n == qw.out_features() {
                qw.clone()
            } else {
                qw.view_rows(b * l.w_batch, n)?
            };
            crate::kernels::mlx_f32::gemv(
                ctx,
                pass,
                &w_b,
                x,
                y,
                m,
                n,
                l.ldx,
                l.ldy,
                b * l.x_batch,
                b * l.y_batch,
            )?;
        }
        return Ok(());
    }
    ensure!(
        w.layout != QWeightLayout::Q4KNaxTile16x32,
        "repacked Q4_K weights use the INT8 prefill path or repacked GEMV, not gemm"
    );
    check_f32(&[x])?;
    if !ctx.matrix_units() {
        let small =
            ctx.prefer_small_m8() || n.div_ceil(128) * m.div_ceil(64) * l.batches < 32;
        if ctx.matrix8_f16() {
            if !small
                && m > 32
                && m8_pingpong_enabled()
                && let Some(m8) = sgemm_m8_t64_name(w.ty)
            {
                return gemm_any(ctx, pass, w, x, y, m, n, l, m8, (64, 64), 256);
            }
            if let Some(m8) = sgemm_m8_name(w.ty, small) {
                let (tile, threads) =
                    if small { ((32, 64), 128) } else { ((64, 128), 256) };
                return gemm_any(ctx, pass, w, x, y, m, n, l, m8, tile, threads);
            }
        }
        return gemm_any(
            ctx,
            pass,
            w,
            x,
            y,
            m,
            n,
            l,
            sgemm_name(w.ty)?,
            (64, 128),
            256,
        );
    }
    gemm_any(ctx, pass, w, x, y, m, n, l, gemm_name(w.ty)?, (64, 64), 128)
}

/// Dense BF16 prefill GEMM using native 8x8x8 BF16 cooperative matrices
/// (`sgemm_bf16_bm8` / `sgemm_bf16_bm8_small`) when the device exposes
/// `matrix8_bf16()` without 16x16 matrix units, falling back to [`gemm`].
pub fn gemm_bf16_m8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    if !ctx.matrix_units() && ctx.matrix8_bf16() && w.ty == GgmlType::Bf16 {
        check_f32(&[x])?;
        let n = w.rows;
        let l = GemmLayout {
            ldx: w.cols,
            ldy: n,
            batches: 1,
            x_batch: 0,
            w_batch: 0,
            y_batch: 0,
        };
        let small = ctx.prefer_small_m8() || n.div_ceil(128) * m.div_ceil(64) < 32;
        let (name, tile, threads) = if small {
            ("sgemm_bf16_bm8_small", (32, 64), 128)
        } else {
            ("sgemm_bf16_bm8", (64, 128), 256)
        };
        return gemm_any(ctx, pass, w, x, y, m, n, l, name, tile, threads);
    }
    gemm(ctx, pass, w, x, y, m)
}

/// Whether ping-pong double-buffered 8x8x8 cooperative-matrix kernels
/// (`_t64` dense / `_t32` MoE) are enabled. Default ON; set
/// `LILY_M8_PINGPONG=0` to fall back to the legacy `64x128` kernels for A/B.
pub(crate) fn m8_pingpong_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LILY_M8_PINGPONG")
            .map(|v| !matches!(v.trim(), "0" | "false" | "no" | "off"))
            .unwrap_or(true)
    })
}

/// Cooperative-matrix 8x8x8 FP16 -> F32 ping-pong double-buffered dense
/// prefill GEMM (`sgemm_m8.comp`, `64M x 64N x 32K`, 256 threads).
fn sgemm_m8_t64_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q4K => "sgemm_q4_k_m8_t64",
        GgmlType::Q5K => "sgemm_q5_k_m8_t64",
        GgmlType::Q6K => "sgemm_q6_k_m8_t64",
        GgmlType::Q8_0 => "sgemm_q8_0_m8_t64",
        _ => return None,
    })
}

/// Cooperative-matrix 8x8x8 FP16 -> F32 dense prefill GEMM (`sgemm_m8.comp`).
fn sgemm_m8_name(ty: GgmlType, small: bool) -> Option<&'static str> {
    Some(match (ty, small) {
        (GgmlType::Q8_0, false) => "sgemm_q8_0_m8",
        (GgmlType::Q4K, false) => "sgemm_q4_k_m8",
        (GgmlType::Q5K, false) => "sgemm_q5_k_m8",
        (GgmlType::Q6K, false) => "sgemm_q6_k_m8",
        (GgmlType::Iq4Nl, false) => "sgemm_iq4_nl_m8",
        (GgmlType::Mxfp4, false) => "sgemm_mxfp4_m8",
        (GgmlType::Nvfp4, false) => "sgemm_nvfp4_m8",
        (GgmlType::Bf16, false) => "sgemm_bf16_m8",
        (GgmlType::F16, false) => "sgemm_f16_m8",
        (GgmlType::Q8_0, true) => "sgemm_q8_0_m8_small",
        (GgmlType::Q4K, true) => "sgemm_q4_k_m8_small",
        (GgmlType::Q5K, true) => "sgemm_q5_k_m8_small",
        (GgmlType::Q6K, true) => "sgemm_q6_k_m8_small",
        (GgmlType::Iq4Nl, true) => "sgemm_iq4_nl_m8_small",
        (GgmlType::Mxfp4, true) => "sgemm_mxfp4_m8_small",
        (GgmlType::Nvfp4, true) => "sgemm_nvfp4_m8_small",
        (GgmlType::Bf16, true) => "sgemm_bf16_m8_small",
        (GgmlType::F16, true) => "sgemm_f16_m8_small",
        _ => return None,
    })
}

/// The GEMM without matrix units (`sgemm.comp`: f32 operands, tiles of 64
/// activation rows x 128 weight rows, 256 threads, K in 32-deep steps).
fn sgemm_name(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "sgemm_q8_0",
        GgmlType::Q4_0 => "sgemm_q4_0",
        GgmlType::Q4K => "sgemm_q4_k",
        GgmlType::Q5K => "sgemm_q5_k",
        GgmlType::Q6K => "sgemm_q6_k",
        GgmlType::Iq4Nl => "sgemm_iq4_nl",
        GgmlType::Iq2S => "sgemm_iq2_s",
        GgmlType::Iq2Xxs => "sgemm_iq2_xxs",
        GgmlType::Mxfp4 => "sgemm_mxfp4",
        GgmlType::Nvfp4 => "sgemm_nvfp4",
        GgmlType::Q2_0 => "sgemm_q2_0",
        GgmlType::Iq2Xs => "sgemm_iq2_xs",
        GgmlType::Iq3Xxs => "sgemm_iq3_xxs",
        GgmlType::Iq1S => "sgemm_iq1_s",
        GgmlType::Iq1M => "sgemm_iq1_m",
        GgmlType::Iq4Xs => "sgemm_iq4_xs",
        GgmlType::Bf16 => "sgemm_bf16",
        GgmlType::F16 => "sgemm_f16",
        GgmlType::F32 => "sgemm_f32",
        other => anyhow::bail!("no GEMM without matrix units over {other:?}"),
    })
}

/// [`gemm`] over `xb`, the input's rows as bfloat ([`to_bf16`]'s rounding:
/// the results are [`gemm`]'s bit for bit) for Q8_0, Q4_K, Q5_K and Q6_K
/// weights: the
/// f32 kernel rounds every element in every column tile (about a third of
/// a 1 024-row call; 2026-11-14).
pub fn gemm_bx(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    xb: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    let l = GemmLayout {
        ldx: w.cols,
        ldy: w.rows,
        batches: 1,
        x_batch: 0,
        w_batch: 0,
        y_batch: 0,
    };
    gemm_bx_with(ctx, pass, w, xb, y, m, w.rows, l)
}

/// [`gemm_bx`] with [`gemm_with`]'s layout (`ldx` and `x_batch` multiples
/// of 8); F16 weights too.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bx_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    xb: &Tensor,
    y: &Tensor,
    m: usize,
    n: usize,
    l: GemmLayout,
) -> Result<()> {
    ensure!(
        w.mlx.is_none(),
        "gemm_bx_with does not support native MLX QWeight; use gemm_with"
    );
    ensure!(
        w.layout != QWeightLayout::Q4KNaxTile16x32,
        "repacked Q4_K weights use the INT8 prefill path or repacked GEMV, not gemm_bx"
    );
    ensure!(xb.dtype() == DType::BF16, "bfloat GEMM input is {:?}", xb.dtype());
    ensure!(w.cols.is_multiple_of(8), "bfloat GEMM rows of {} values", w.cols);
    ensure!(
        l.ldx.is_multiple_of(8) && l.x_batch.is_multiple_of(8),
        "bfloat GEMM input layout"
    );
    if w.layout == QWeightLayout::Q8_0NaxTile16x32 {
        check_f32(&[y])?;
        ensure!(
            ctx.matrix_units() && cfg!(target_os = "linux"),
            "repacked Q8_0 GEMM requires Linux matrix units"
        );
        ensure!(
            w.ty == GgmlType::Q8_0
                && w.cols >= 32
                && w.cols.is_multiple_of(32)
                && w.t.binding().1.is_multiple_of(16)
                && repacked_q8_0_fits_u32(w),
            "repacked Q8_0 GEMM incompatible weight"
        );
        ensure!(
            l.w_batch == 0 || l.w_batch.is_multiple_of(16),
            "repacked Q8_0 GEMM w_batch {} must be a multiple of 16",
            l.w_batch
        );
        ensure!((l.batches - 1) * l.w_batch + n <= w.rows, "GEMM weight rows");
        ensure!(
            xb.numel() >= (l.batches - 1) * l.x_batch + (m - 1) * l.ldx + w.cols,
            "GEMM input of {}",
            xb.numel()
        );
        ensure!(
            y.numel() >= (l.batches - 1) * l.y_batch + (m - 1) * l.ldy + n,
            "GEMM output"
        );
        let n_blocks = w.cols / 32;
        let w_batch_tiles = (l.w_batch / 16) * n_blocks;
        let use_bx4 = m <= 64
            || !w.cols.is_multiple_of(64)
            || ctx.max_workgroup_invocations() < 256;
        let (kname, tile_m, tg) = if use_bx4 {
            ("glm53_gemm_q8_0_repacked_bx4", 64usize, 128usize)
        } else {
            ("glm53_gemm_q8_0_repacked_bx", 256usize, 256usize)
        };
        let pipeline = ctx.pipeline(kname, SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[xb.binding(), w.t.binding(), y.binding()],
            &[
                &u32_bytes(m),
                &u32_bytes(n),
                &u32_bytes(w.cols),
                &u32_bytes(n_blocks),
                &u32_bytes(l.ldx),
                &u32_bytes(l.ldy),
                &u32_bytes(l.x_batch),
                &u32_bytes(w_batch_tiles),
                &u32_bytes(l.y_batch),
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(64), m.div_ceil(tile_m), l.batches),
                threadgroup: (tg, 1, 1),
            },
        );
    }
    // The 128-row eight-subgroup _bx16 tile for an unbatched short run
    // (ABBA vs the 256-row _bx tile and the four-subgroup _bx4 tile,
    // 2026-12-21: bx16 wins 15 of 16 shapes at m <= 128, +6% to +31%
    // median, and is spill-free at 231 GPRs / 448 threads against the
    // 256-row tile's 239 / 384 with spills; the 256-row tile wins at
    // m >= 256). The same products in the same order.
    if m <= 128 && l.batches == 1 {
        let name = match w.ty {
            GgmlType::Q8_0 => Some("glm53_gemm_q8_0_bx16"),
            GgmlType::Q4K => Some("glm53_gemm_q4_k_bx16"),
            _ => None,
        };
        if let Some(name) = name {
            return gemm_any(ctx, pass, w, xb, y, m, n, l, name, (128, 64), 256);
        }
    }
    gemm_bx_raw(ctx, pass, w, xb, y, m, n, l, false)
}

/// The raw (non-repacked) `_bx` dispatch with the four-subgroup form
/// forced on or off (Q8_0 / Q4_K only; the other types always take the
/// eight-subgroup form). Used by the ABBA timing test to compare the
/// 256-row and 128-row tiles on the same shapes.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_bx_with_sg4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    xb: &Tensor,
    y: &Tensor,
    m: usize,
    n: usize,
    l: GemmLayout,
    sg4: bool,
) -> Result<()> {
    gemm_bx_raw(ctx, pass, w, xb, y, m, n, l, sg4)
}

/// The eight-subgroup 128-row `_bx16` dispatch (Q8_0 / Q4_K only),
/// for the ABBA timing test against the 256-row `_bx` tile.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_bx_with_bx16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    xb: &Tensor,
    y: &Tensor,
    m: usize,
    n: usize,
    l: GemmLayout,
) -> Result<()> {
    let name = match w.ty {
        GgmlType::Q8_0 => "glm53_gemm_q8_0_bx16",
        GgmlType::Q4K => "glm53_gemm_q4_k_bx16",
        other => anyhow::bail!("no _bx16 GLM GEMM over {other:?}"),
    };
    gemm_any(ctx, pass, w, xb, y, m, n, l, name, (128, 64), 256)
}

#[allow(clippy::too_many_arguments)]
fn gemm_bx_raw(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    xb: &Tensor,
    y: &Tensor,
    m: usize,
    n: usize,
    l: GemmLayout,
    sg4: bool,
) -> Result<()> {
    let (name, rows, threads) = match (w.ty, sg4) {
        (GgmlType::Q8_0, false) => {
            ("glm53_gemm_q8_0_bx", GEMM_BX_ROWS, GEMM_BX_THREADS)
        }
        (GgmlType::Q4K, false) => ("glm53_gemm_q4_k_bx", GEMM_BX_ROWS, GEMM_BX_THREADS),
        (GgmlType::Q8_0, true) => ("glm53_gemm_q8_0_bx4", 128, 128),
        (GgmlType::Q4K, true) => ("glm53_gemm_q4_k_bx4", 128, 128),
        (GgmlType::F16, _) => ("glm53_gemm_f16_bx", GEMM_BX_ROWS, GEMM_BX_THREADS),
        (GgmlType::F32, _) => ("glm53_gemm_f32_bx", GEMM_BX_ROWS, GEMM_BX_THREADS),
        (GgmlType::Bf16, _) => ("glm53_gemm_bf16_bx", GEMM_BX_ROWS, GEMM_BX_THREADS),
        (GgmlType::Q5K, _) => ("glm53_gemm_q5_k_bx", GEMM_BX_ROWS, GEMM_BX_THREADS),
        (GgmlType::Q6K, _) => ("glm53_gemm_q6_k_bx", GEMM_BX_ROWS, GEMM_BX_THREADS),
        (other, _) => anyhow::bail!("no bfloat-input GLM GEMM over {other:?}"),
    };
    gemm_any(ctx, pass, w, xb, y, m, n, l, name, (rows, 64), threads)
}

/// Rows of X a threadgroup of the bfloat-input GEMM takes (the kernel's
/// GM_BX_SG * GM_BX_SUB: 8 subgroups of 32).
const GEMM_BX_ROWS: usize = 256;
/// Threads a threadgroup of it (32 a subgroup of the kernel's GM_BX_SG).
const GEMM_BX_THREADS: usize = 256;

/// Whether [`gemm_bx`] takes weights of this type.
pub fn gemm_bx_takes(w: &QWeight) -> bool {
    w.mlx.is_none()
        && w.layout != QWeightLayout::Q4KNaxTile16x32
        && matches!(
            w.ty,
            GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::F32
                | GgmlType::Bf16
        )
        && w.cols.is_multiple_of(8)
}

/// Whether [`gemm_bx_with`] takes weights of this type (F16 too).
pub fn gemm_bx_with_takes(w: &QWeight) -> bool {
    w.mlx.is_none()
        && w.layout != QWeightLayout::Q4KNaxTile16x32
        && matches!(
            w.ty,
            GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::F16
                | GgmlType::F32
                | GgmlType::Bf16
        )
        && w.cols.is_multiple_of(8)
}

/// `out` = the first `n` values of `x` as bfloat (rounded to nearest even),
/// `n` even.
pub fn to_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    check_f32(&[x])?;
    ensure!(out.dtype() == DType::BF16, "bfloat copy into {:?}", out.dtype());
    ensure!(
        n.is_multiple_of(2) && x.numel() >= n && out.numel() >= n,
        "bfloat copy of {n} values"
    );
    let (name, count) = if cfg!(target_os = "linux")
        && n.is_multiple_of(4)
        && n / 4 <= i32::MAX as usize
        && x.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        ("glm53_to_bf16_vec4", n / 4)
    } else {
        ("glm53_to_bf16", n / 2)
    };
    let to_bf16 = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &to_bf16,
        &[x.binding(), out.binding()],
        &[],
        Grid::Threads { grid: (count, 1, 1), threadgroup: (256, 1, 1) },
    )
}

#[allow(clippy::too_many_arguments)]
fn gemm_any(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    n: usize,
    l: GemmLayout,
    name: &'static str,
    (tile_rows, tile_cols): (usize, usize),
    threads: usize,
) -> Result<()> {
    check_f32(&[y])?;
    ensure!(w.mlx.is_none(), "raw GEMM {name} does not accept native MLX QWeight");
    ensure!(
        w.layout == QWeightLayout::RowMajor,
        "raw GEMM {name} does not accept repacked layout {:?}",
        w.layout
    );
    // The kernel walks K in 64-deep steps with no tail.
    ensure!(
        w.cols.is_multiple_of(64),
        "GEMM row of {} values (a multiple of 64)",
        w.cols
    );
    ensure!(
        l.ldx.is_multiple_of(4) && l.x_batch.is_multiple_of(4),
        "GEMM activations must be 16-byte aligned"
    );
    ensure!((l.batches - 1) * l.w_batch + n <= w.rows, "GEMM weight rows");
    ensure!(
        x.numel() >= (l.batches - 1) * l.x_batch + (m - 1) * l.ldx + w.cols,
        "GEMM input of {}",
        x.numel()
    );
    ensure!(
        y.numel() >= (l.batches - 1) * l.y_batch + (m - 1) * l.ldy + n,
        "GEMM output"
    );
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), w.t.binding(), y.binding()],
        &[
            &u32_bytes(m),
            &u32_bytes(n),
            &u32_bytes(w.cols),
            &u32_bytes(w.row_bytes),
            &u32_bytes(l.ldx),
            &u32_bytes(l.ldy),
            &u32_bytes(l.x_batch),
            &u32_bytes(l.w_batch),
            &u32_bytes(l.y_batch),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(tile_cols), m.div_ceil(tile_rows), l.batches),
            threadgroup: (threads, 1, 1),
        },
    )
}

/// [`gemm_with`] over plain packed rows.
pub fn gemm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    let l = GemmLayout {
        ldx: w.cols,
        ldy: w.rows,
        batches: 1,
        x_batch: 0,
        w_batch: 0,
        y_batch: 0,
    };
    gemm_with(ctx, pass, w, x, y, m, w.rows, l)
}

/// Scratch for [`moe_grouped`], sized for `pairs` routed pairs.
pub struct MoeGroupScratch {
    pub pairs: Tensor,
    pub tiles: Tensor,
    pub tile_count: Tensor,
    /// The run's input rows as bfloat (the gate/up GEMMs' operand).
    pub xb: Tensor,
    pub g: Tensor,
    pub u: Tensor,
    /// BF16: the down GEMM's operand.
    pub mid: Tensor,
    pub down: Tensor,
}

impl MoeGroupScratch {
    pub fn new(
        ctx: &MetalContext,
        pairs: usize,
        experts: usize,
        ff: usize,
        hidden: usize,
    ) -> Result<Self> {
        let max_tiles = grouped_max_tiles(pairs, experts, 64);
        Ok(Self {
            pairs: Tensor::zeros(ctx, &[pairs], DType::U32)?,
            tiles: Tensor::zeros(ctx, &[3 * max_tiles], DType::U32)?,
            tile_count: Tensor::zeros(ctx, &[1], DType::U32)?,
            xb: Tensor::zeros(ctx, &[pairs * hidden], DType::BF16)?,
            g: Tensor::zeros(ctx, &[pairs * ff], DType::F32)?,
            u: Tensor::zeros(ctx, &[pairs * ff], DType::F32)?,
            mid: Tensor::zeros(ctx, &[pairs * ff], DType::BF16)?,
            down: Tensor::zeros(ctx, &[pairs * hidden], DType::F32)?,
        })
    }

    /// For runs of up to `rows` rows of `used` pairs whose IQ2_XXS gate and
    /// up take the fused GEMM (DeepSeek V4's): no separate gate and up
    /// outputs, the bfloat input `rows` rows long.
    pub fn fused(
        ctx: &MetalContext,
        rows: usize,
        used: usize,
        experts: usize,
        ff: usize,
        hidden: usize,
    ) -> Result<Self> {
        let pairs = rows * used;
        let max_tiles = grouped_max_tiles(pairs, experts, 64);
        Ok(Self {
            pairs: Tensor::zeros(ctx, &[pairs], DType::U32)?,
            tiles: Tensor::zeros(ctx, &[3 * max_tiles], DType::U32)?,
            tile_count: Tensor::zeros(ctx, &[1], DType::U32)?,
            xb: Tensor::zeros(ctx, &[rows * hidden], DType::BF16)?,
            g: Tensor::zeros(ctx, &[1], DType::F32)?,
            u: Tensor::zeros(ctx, &[1], DType::F32)?,
            mid: Tensor::zeros(ctx, &[pairs * ff], DType::BF16)?,
            down: Tensor::zeros(ctx, &[pairs * hidden], DType::F32)?,
        })
    }
}

/// Routed experts over a run of `m` rows grouped by expert (prefill): each
/// expert's rows are one GEMM on the matrix units instead of one GEMV per
/// pair. `out[i] = sum_s w[i][s] * down(swiglu(gate x[i], up x[i])) +
/// out[i]` (`out` holds the shared expert's output on entry).
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    sc: &MoeGroupScratch,
    m: usize,
    used: usize,
    experts: usize,
    limit: f32,
) -> Result<()> {
    // Tiles of up to 128 rows once an expert averages 48 pairs or more.
    let tiles = if select_r128_tile(m * used, experts, None) {
        MoeTiles::R128
    } else {
        MoeTiles::R64
    };
    moe_grouped_with(
        ctx, pass, gate, up, down, ff, hidden, x, sel, weights, out, sc, m, used,
        experts, limit, true, false, tiles, 0,
    )
}

/// How [`moe_grouped`]'s expert GEMMs tile an expert's rows (the results
/// are the same bit for bit).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoeTiles {
    /// Up to 64 rows, four subgroups of 16.
    R64,
    /// Up to 128 rows, four subgroups of 32.
    R128,
}

/// [`moe_grouped`] with the tiling chosen by the caller.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_tiles(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    sc: &MoeGroupScratch,
    m: usize,
    used: usize,
    experts: usize,
    limit: f32,
    tiles: MoeTiles,
) -> Result<()> {
    moe_grouped_with(
        ctx, pass, gate, up, down, ff, hidden, x, sel, weights, out, sc, m, used,
        experts, limit, true, false, tiles, 0,
    )
}

/// Most rows an expert's tile computes off the matrix units in
/// [`moe_grouped_dot`] (the kernels' GM_DOT_ROWS).
pub const MOE_DOT_ROWS: usize = 4;

/// [`moe_grouped`] where an expert with at most [`MOE_DOT_ROWS`] rows is
/// computed by register dot products of its decoded f32 weights and the
/// rows' bfloat values instead of a tile on the matrix units: a short
/// prompt's experts have one or two rows each, and their tiles cost almost
/// as much as full ones. moe_grouped_timing (2026-11-15), a layer: 24-token
/// density 2.46 -> 1.56 ms, 64-token 2.77 -> 1.93, from 256 unchanged; a
/// cap of 8 rows lost at 256 (3.43 -> 4.68). The values are the same
/// products up to the weights' bfloat rounding, summed in another order.
/// GLM 5.3's prefill.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_dot(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    sc: &MoeGroupScratch,
    m: usize,
    used: usize,
    experts: usize,
    limit: f32,
) -> Result<()> {
    let tiles = if select_r128_tile(m * used, experts, None) {
        MoeTiles::R128
    } else {
        MoeTiles::R64
    };
    moe_grouped_with(
        ctx,
        pass,
        gate,
        up,
        down,
        ff,
        hidden,
        x,
        sel,
        weights,
        out,
        sc,
        m,
        used,
        experts,
        limit,
        true,
        false,
        tiles,
        MOE_DOT_ROWS,
    )
}

/// [`moe_grouped`] with Q4_K or Q8_0 experts' gate, up and SwiGLU in one
/// GEMM as IQ2_XXS experts' are (`glm53_gemm_moe_gate_up_q4_k` /
/// `_q8_0`): no f32 gate and up outputs and no SwiGLU pass. Qwen3.6's
/// prefill (other types: [`moe_grouped`]).
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    sc: &MoeGroupScratch,
    m: usize,
    used: usize,
    experts: usize,
    limit: f32,
) -> Result<()> {
    let tiles = if select_r128_tile(m * used, experts, None) {
        MoeTiles::R128
    } else {
        MoeTiles::R64
    };
    moe_grouped_with(
        ctx, pass, gate, up, down, ff, hidden, x, sel, weights, out, sc, m, used,
        experts, limit, true, true, tiles, 0,
    )
}

/// [`moe_grouped`]; `fuse_gate_up` false takes IQ2_XXS experts through the
/// separate gate and up GEMMs and SwiGLU too (the tests' reference);
/// `fuse_q` fuses Q4_K and Q8_0 experts' too ([`moe_grouped_fused`]);
/// `tiles` caps a tile's pairs (the results are the same either way).
#[allow(clippy::too_many_arguments)]
fn moe_grouped_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    sc: &MoeGroupScratch,
    m: usize,
    used: usize,
    experts: usize,
    limit: f32,
    fuse_gate_up: bool,
    fuse_q: bool,
    tiles: MoeTiles,
    dot_rows: usize,
) -> Result<()> {
    ensure!(
        gate.mlx.is_none() && up.mlx.is_none() && down.mlx.is_none(),
        "grouped GGUF MoE does not accept native MLX QWeight; use moe_gate_up_f32/moe_down_f32"
    );
    ensure!(dot_rows <= MOE_DOT_ROWS, "register path for {dot_rows} rows");
    let tile_rows = if tiles == MoeTiles::R64 { 64 } else { 128 };
    let r128 = tiles == MoeTiles::R128;
    let pairs = m * used;
    ensure!(
        sc.pairs.numel() >= pairs,
        "grouped MoE scratch for {} pairs",
        sc.pairs.numel()
    );
    let max_tiles = GroupTiles {
        pairs: &sc.pairs,
        tiles: &sc.tiles,
        tile_count: &sc.tile_count,
    }
    .dispatch(ctx, pass, sel, None, pairs, experts, tile_rows, Grouping::Fixed)?;
    ensure!(
        x.numel() >= m * hidden && sc.xb.numel() >= m * hidden,
        "grouped MoE input"
    );
    to_bf16(ctx, pass, x, &sc.xb, m * hidden)?;
    pass.memory_barrier()?;
    let gemm_moe =
        |w: &QWeight, x: &Tensor, y: &Tensor, n: usize, x_shift: usize| -> Result<()> {
            let name = match (w.ty, r128) {
                (GgmlType::Iq2Xxs, false) => "glm53_gemm_moe_iq2_xxs",
                (GgmlType::Iq2Xxs, true) => "glm53_gemm_moe_iq2_xxs_r128",
                (GgmlType::Q2K, false) => "glm53_gemm_moe_q2_k",
                (GgmlType::Q2K, true) => "glm53_gemm_moe_q2_k_r128",
                (GgmlType::Q4K, false) => "glm53_gemm_moe_q4_k",
                (GgmlType::Q4K, true) => "glm53_gemm_moe_q4_k_r128",
                (GgmlType::Q8_0, false) => "glm53_gemm_moe_q8_0",
                (GgmlType::Q8_0, true) => "glm53_gemm_moe_q8_0_r128",
                (other, _) => anyhow::bail!("no grouped expert GEMM over {other:?}"),
            };
            ensure!(
                w.cols.is_multiple_of(256) && n.is_multiple_of(64),
                "grouped expert GEMM of {n} x {}",
                w.cols
            );
            let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[
                    x.binding(),
                    w.t.binding(),
                    y.binding(),
                    sc.pairs.binding(),
                    sc.tiles.binding(),
                    sc.tile_count.binding(),
                ],
                &[
                    &u32_bytes(n),
                    &u32_bytes(w.cols),
                    &u32_bytes(w.row_bytes),
                    &u32_bytes(x_shift),
                    &u32_bytes(dot_rows),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(64), max_tiles, 1),
                    threadgroup: (128, 1, 1),
                },
            )
        };
    let shift = pair_row_shift(used)?;
    let fused_q = fuse_q && matches!(gate.ty, GgmlType::Q4K | GgmlType::Q8_0);
    if (gate.ty == GgmlType::Iq2Xxs && fuse_gate_up) || fused_q {
        // Gate, up and the SwiGLU in one GEMM: a tile is 32 columns of
        // each, written as the down GEMM's bfloat operand.
        ensure!(
            gate.cols.is_multiple_of(256) && ff.is_multiple_of(32),
            "grouped expert GEMM of {ff} x {}",
            gate.cols
        );
        let name = match (gate.ty, r128) {
            (GgmlType::Q4K, false) => "glm53_gemm_moe_gate_up_q4_k",
            (GgmlType::Q4K, true) => "glm53_gemm_moe_gate_up_q4_k_r128",
            (GgmlType::Q8_0, false) => "glm53_gemm_moe_gate_up_q8_0",
            (GgmlType::Q8_0, true) => "glm53_gemm_moe_gate_up_q8_0_r128",
            (_, false) => "glm53_gemm_moe_gate_up_iq2_xxs",
            (_, true) => "glm53_gemm_moe_gate_up_iq2_xxs_r128",
        };
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &pipeline,
            &[
                sc.xb.binding(),
                gate.t.binding(),
                sc.mid.binding(),
                sc.pairs.binding(),
                sc.tiles.binding(),
                sc.tile_count.binding(),
                up.t.binding(),
                weights.binding(),
            ],
            &[
                &u32_bytes(ff),
                &u32_bytes(gate.cols),
                &u32_bytes(gate.row_bytes),
                &u32_bytes(shift),
                &f32_bytes(limit),
                &u32_bytes(dot_rows),
            ],
            Grid::Threadgroups {
                groups: (ff / 32, max_tiles, 1),
                threadgroup: (128, 1, 1),
            },
        )?;
    } else {
        ensure!(
            sc.g.numel() >= pairs * ff && sc.u.numel() >= pairs * ff,
            "grouped MoE scratch without separate gate and up outputs"
        );
        gemm_moe(gate, &sc.xb, &sc.g, ff, shift)?;
        gemm_moe(up, &sc.xb, &sc.u, ff, shift)?;
        pass.memory_barrier()?;
        let swiglu = ctx.pipeline("glm53_moe_swiglu", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &swiglu,
            &[sc.g.binding(), sc.u.binding(), weights.binding(), sc.mid.binding()],
            &[&u32_bytes(ff), &f32_bytes(limit)],
            Grid::Threads { grid: (ff, pairs, 1), threadgroup: (256, 1, 1) },
        )?;
    }
    pass.memory_barrier()?;
    gemm_moe(down, &sc.mid, &sc.down, hidden, 0)?;
    pass.memory_barrier()?;
    let combine = ctx.pipeline("glm53_moe_combine", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &combine,
        &[sc.down.binding(), out.binding(), out.binding()],
        &[&u32_bytes(hidden), &u32_bytes(used)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Routed experts' gate and up with the clamped SwiGLU, weighted:
/// `mid[i * used + s] = w[i][s] * swiglu(gate_e x[i], up_e x[i])` for the
/// `used` experts `sel[i]` of each of the `m` rows.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    mid: &Tensor,
    m: usize,
    used: usize,
    limit: f32,
) -> Result<()> {
    if let Some(ref g) = gate.mlx {
        let u = up.mlx.as_ref().ok_or_else(|| {
            anyhow::anyhow!("glm53::moe_gate_up: gate and up must both be MLX weights")
        })?;
        return crate::kernels::mlx_f32::moe_gate_up(
            ctx,
            pass,
            g,
            u,
            ff,
            x,
            sel,
            Some(weights),
            mid,
            m,
            used,
            false,
            crate::kernels::mlx_f32::MoeAct::SwiGlu,
            limit,
        );
    }
    ensure!(
        up.mlx.is_none(),
        "glm53::moe_gate_up: gate and up must both be MLX weights"
    );
    check_f32(&[x, weights, mid])?;
    ensure!(
        gate.ty == up.ty && gate.cols == up.cols && gate.rows == up.rows,
        "gate and up experts differ"
    );
    ensure!(gate.rows.is_multiple_of(ff), "expert rows {} of {ff}", gate.rows);
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * used, "selection");
    ensure!(mid.numel() >= m * used * ff, "mid of {}", mid.numel());
    // Two IQ2_XXS rows: an expert both rows picked is decoded once.
    let name = if m == 2 && gate.ty == GgmlType::Iq2Xxs {
        "glm53_moe_gate_up_iq2_xxs_m2"
    } else {
        moe_name(true, gate.ty)?
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate.t.binding(),
            up.t.binding(),
            x.binding(),
            sel.binding(),
            weights.binding(),
            mid.binding(),
        ],
        &[
            &u32_bytes(gate.cols),
            &u32_bytes(ff),
            &u32_bytes(gate.row_bytes),
            &u32_bytes(used),
            &f32_bytes(limit),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(8), m * used, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// [`moe_gate_up`] for IQ2_XXS experts over `xh`, the activations as f16
/// in the dot's pairing (DeepSeek V4's `x_f16_iq2`): half the activation
/// bytes a task.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_xh(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    ff: usize,
    xh: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    mid: &Tensor,
    m: usize,
    used: usize,
    limit: f32,
) -> Result<()> {
    ensure!(
        gate.mlx.is_none() && up.mlx.is_none(),
        "glm53::moe_gate_up_xh: MLX weights require F32 activations; use moe_gate_up"
    );
    check_f32(&[weights, mid])?;
    ensure!(xh.dtype() == DType::F16, "f16 expert activations");
    ensure!(
        gate.ty == GgmlType::Iq2Xxs
            && up.ty == gate.ty
            && gate.cols == up.cols
            && gate.rows == up.rows,
        "f16-activation gate/up of {:?} experts",
        gate.ty
    );
    ensure!(
        gate.rows.is_multiple_of(ff) && gate.cols.is_multiple_of(32),
        "expert shape"
    );
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * used, "selection");
    ensure!(
        xh.numel() >= m * gate.cols && mid.numel() >= m * used * ff,
        "expert buffers"
    );
    #[cfg(target_os = "linux")]
    let (name, r) = moe_gu_iq2_xh_kernel(moe_gu_iq2_r(ctx, m));
    #[cfg(not(target_os = "linux"))]
    let (name, r) = ("glm53_moe_gate_up_iq2_xxs_xh", 1usize);
    moe_gate_up_xh_dispatch(
        ctx, pass, name, r, gate, up, ff, xh, sel, weights, mid, m, used, limit,
    )
}

#[allow(clippy::too_many_arguments)]
fn moe_gate_up_xh_dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    r: usize,
    gate: &QWeight,
    up: &QWeight,
    ff: usize,
    xh: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    mid: &Tensor,
    m: usize,
    used: usize,
    limit: f32,
) -> Result<()> {
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate.t.binding(),
            up.t.binding(),
            xh.binding(),
            sel.binding(),
            weights.binding(),
            mid.binding(),
        ],
        &[
            &u32_bytes(gate.cols),
            &u32_bytes(ff),
            &u32_bytes(gate.row_bytes),
            &u32_bytes(used),
            &f32_bytes(limit),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(8 * r), m * used, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

#[cfg(all(test, target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn moe_gate_up_xh_with_r(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    ff: usize,
    xh: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    mid: &Tensor,
    m: usize,
    used: usize,
    limit: f32,
    r: usize,
) -> Result<()> {
    let (name, r) = moe_gu_iq2_xh_kernel(r);
    moe_gate_up_xh_dispatch(
        ctx, pass, name, r, gate, up, ff, xh, sel, weights, mid, m, used, limit,
    )
}

/// Routed experts' down projection summed over each row's slots, plus
/// `add` when given: `out[i] = sum_s down_{sel[i][s]} mid[i * used + s]
/// (+ add[i])`; `out` may be `add`.
#[allow(clippy::too_many_arguments)]
pub fn moe_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    mid: &Tensor,
    sel: &Tensor,
    add: Option<&Tensor>,
    out: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    if let Some(ref d) = down.mlx {
        return crate::kernels::mlx_f32::moe_down(
            ctx, pass, d, hidden, mid, sel, None, add, out, m, used,
        );
    }
    check_f32(&[mid, out])?;
    ensure!(down.rows.is_multiple_of(hidden), "down rows {} of {hidden}", down.rows);
    ensure!(out.numel() >= m * hidden, "out of {}", out.numel());
    #[cfg(target_os = "linux")]
    let (name, r) = if down.ty == GgmlType::Q2K {
        moe_down_q2_k_kernel(moe_down_q2_k_r(ctx, m))
    } else {
        (moe_name(false, down.ty)?, 1usize)
    };
    #[cfg(not(target_os = "linux"))]
    let (name, r) = (moe_name(false, down.ty)?, 1usize);
    moe_down_dispatch(ctx, pass, name, r, down, hidden, mid, sel, add, out, m, used)
}

#[allow(clippy::too_many_arguments)]
fn moe_down_dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    r: usize,
    down: &QWeight,
    hidden: usize,
    mid: &Tensor,
    sel: &Tensor,
    add: Option<&Tensor>,
    out: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            down.t.binding(),
            mid.binding(),
            sel.binding(),
            out.binding(),
            add.unwrap_or(out).binding(),
        ],
        &[
            &u32_bytes(down.cols),
            &u32_bytes(hidden),
            &u32_bytes(down.row_bytes),
            &u32_bytes(used),
            &u32_bytes(usize::from(add.is_some())),
        ],
        Grid::Threadgroups {
            groups: (hidden.div_ceil(8 * r), m, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

#[cfg(all(test, target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn moe_down_q2_k_with_r(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    mid: &Tensor,
    sel: &Tensor,
    add: Option<&Tensor>,
    out: &Tensor,
    m: usize,
    used: usize,
    r: usize,
) -> Result<()> {
    let (name, r) = moe_down_q2_k_kernel(r);
    moe_down_dispatch(ctx, pass, name, r, down, hidden, mid, sel, add, out, m, used)
}

/// The router: top `k` of `sigmoid(logits) + bias` per row, weights the
/// selected probabilities normalized times `scale`.
#[allow(clippy::too_many_arguments)]
pub fn router_topk(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    bias: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    m: usize,
    n_expert: usize,
    k: usize,
    scale: f32,
) -> Result<()> {
    check_f32(&[logits, bias, weights])?;
    ensure!(n_expert <= 384 && k <= 32, "router of {n_expert} experts, top {k}");
    let pipeline = ctx.pipeline("glm53_router_topk", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), bias.binding(), sel.binding(), weights.binding()],
        &[&u32_bytes(n_expert), &u32_bytes(k), &f32_bytes(scale)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (32, 1, 1) },
    )
}

/// `out[0]` = the largest softmax probability of the `n` logits.
pub fn top_prob(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    check_f32(&[logits, out])?;
    ensure!(logits.numel() >= n && n > 0, "top probability of {n} logits");
    ensure!(out.numel() >= 1, "top probability into an empty tensor");
    let pipeline = ctx.pipeline("glm53_top_prob", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), out.binding()],
        &[&u32_bytes(n)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (1024, 1, 1) },
    )
}

/// RMSNorm of `m` rows of `n`, times `w` when given; `out` may be `x`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: Option<&Tensor>,
    out: &Tensor,
    m: usize,
    n: usize,
    eps: f32,
) -> Result<()> {
    check_f32(&[x, out])?;
    ensure!(x.numel() >= m * n && out.numel() >= m * n, "rmsnorm of {m} x {n}");
    let pipeline = ctx.pipeline("glm53_rmsnorm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), w.unwrap_or(x).binding(), out.binding()],
        &[&u32_bytes(n), &f32_bytes(eps), &u32_bytes(usize::from(w.is_some()))],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// HC pre after the control projection: Sinkhorn split of `mix` into
/// `split` (pre, post, comb) and `xn = rmsnorm(sum_h pre[h] * h_streams[h],
/// norm)`.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    mix: &Tensor,
    scale: &Tensor,
    base: &Tensor,
    streams: &Tensor,
    norm: &Tensor,
    split: &Tensor,
    xn: &Tensor,
    m: usize,
    hidden: usize,
    iters: usize,
    hc_eps: f32,
    rms_eps: f32,
) -> Result<()> {
    check_f32(&[mix, scale, base, streams, norm, split, xn])?;
    ensure!(
        streams.numel() >= m * 4 * hidden && mix.numel() >= m * 24,
        "hc_pre shapes"
    );
    let pipeline = ctx.pipeline("glm53_hc_pre", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            mix.binding(),
            scale.binding(),
            base.binding(),
            streams.binding(),
            norm.binding(),
            split.binding(),
            xn.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(iters),
            &f32_bytes(hc_eps),
            &f32_bytes(rms_eps),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// HC post: `out[dst] = block * post[dst] + sum_src comb[dst + 4 src] *
/// streams[src]`; `out` may be `streams`.
#[allow(clippy::too_many_arguments)]
pub fn hc_post(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    streams: &Tensor,
    block: &Tensor,
    split: &Tensor,
    out: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<()> {
    check_f32(&[streams, block, split, out])?;
    let pipeline = ctx.pipeline("glm53_hc_post", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[streams.binding(), block.binding(), split.binding(), out.binding()],
        &[&u32_bytes(hidden)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Threadgroups (and partial sums per row) of [`hc_post_mix`].
pub fn hc_mix_groups(hidden: usize) -> usize {
    hidden / 64
}

/// HC post of the previous sublayer (when `post` gives its output and the
/// split holding its post/comb weights; in place on `streams`) fused with
/// the partial sums of the next control projection `fn_w . streams` and of
/// `sum(streams^2)`, `[m][groups][25]` into `partial`.
#[allow(clippy::too_many_arguments)]
pub fn hc_post_mix(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    streams: &Tensor,
    post: Option<(&Tensor, &Tensor)>,
    fn_w: &QWeight,
    partial: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<()> {
    check_f32(&[streams, partial])?;
    ensure!(
        matches!(fn_w.ty, GgmlType::Bf16 | GgmlType::F16)
            && fn_w.rows == 24
            && fn_w.cols == 4 * hidden,
        "HC fn shape"
    );
    ensure!(hidden.is_multiple_of(64), "hidden {hidden}");
    ensure!(partial.numel() >= m * hc_mix_groups(hidden) * 25, "partials");
    let (block, split) = post.unwrap_or((streams, streams));
    let name = if fn_w.ty == GgmlType::F16 {
        "glm53_hc_post_mix_f16"
    } else {
        "glm53_hc_post_mix"
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            streams.binding(),
            block.binding(),
            split.binding(),
            fn_w.t.binding(),
            partial.binding(),
        ],
        &[&u32_bytes(hidden), &u32_bytes(usize::from(post.is_some()))],
        Grid::Threadgroups {
            groups: (hc_mix_groups(hidden), m, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// HC pre from [`hc_post_mix`]'s partial sums: the split into `split`
/// (pre, post, comb) and `xn = rmsnorm(sum_h pre[h] * streams[h], norm)`.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre2(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    partial: &Tensor,
    scale: &Tensor,
    base: &Tensor,
    streams: &Tensor,
    norm: &Tensor,
    split: &Tensor,
    xn: &Tensor,
    m: usize,
    hidden: usize,
    iters: usize,
    hc_eps: f32,
    rms_eps: f32,
) -> Result<()> {
    check_f32(&[partial, scale, base, streams, norm, split, xn])?;
    ensure!(hidden == 4096, "hc_pre2 is written for hidden 4096, not {hidden}");
    let pipeline = ctx.pipeline("glm53_hc_pre2", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            partial.binding(),
            scale.binding(),
            base.binding(),
            streams.binding(),
            norm.binding(),
            split.binding(),
            xn.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(iters),
            &f32_bytes(hc_eps),
            &f32_bytes(rms_eps),
            &u32_bytes(hc_mix_groups(hidden)),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// The mean of the four streams.
pub fn hc_mean(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    streams: &Tensor,
    out: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<()> {
    check_f32(&[streams, out])?;
    let pipeline = ctx.pipeline("glm53_hc_mean", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[streams.binding(), out.binding()],
        &[&u32_bytes(hidden)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Embeds `m` tokens (U32) from a Q8_0 table into four streams each.
pub fn embed(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QWeight,
    tokens: &Tensor,
    streams: &Tensor,
    m: usize,
) -> Result<()> {
    if let Some(ref qw) = table.mlx {
        return crate::kernels::mlx_f32::embed(
            ctx, pass, qw, tokens, streams, m, 1.0, 4,
        );
    }
    ensure!(table.ty == GgmlType::Q8_0, "embedding table of {:?}", table.ty);
    check_f32(&[streams])?;
    let pipeline = ctx.pipeline("glm53_embed_q8_0", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[table.t.binding(), tokens.binding(), streams.binding()],
        &[&u32_bytes(table.cols), &u32_bytes(table.row_bytes)],
        Grid::Threads { grid: (table.cols, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// `out = swiglu(g, u)` over `n` values with GLM's clamp.
pub fn swiglu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    g: &Tensor,
    u: &Tensor,
    out: &Tensor,
    n: usize,
    limit: f32,
) -> Result<()> {
    check_f32(&[g, u, out])?;
    let (name, count) = if cfg!(target_os = "linux")
        && n.is_multiple_of(4)
        && n / 4 <= i32::MAX as usize
        && g.binding().1.is_multiple_of(4)
        && u.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        ("glm53_swiglu_vec4", n / 4)
    } else {
        ("glm53_swiglu", n)
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[g.binding(), u.binding(), out.binding()],
        &[&f32_bytes(limit)],
        Grid::Threads { grid: (count, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// `out = a + b` over `n` values.
pub fn add(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    check_f32(&[a, b, out])?;
    let (name, count) = if cfg!(target_os = "linux")
        && n.is_multiple_of(4)
        && n / 4 <= i32::MAX as usize
        && a.binding().1.is_multiple_of(4)
        && b.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        ("glm53_add_vec4", n / 4)
    } else {
        ("glm53_add", n)
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[a.binding(), b.binding(), out.binding()],
        &[],
        Grid::Threads { grid: (count, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Zeroes `t` on the GPU (its bytes a multiple of 16).
pub fn zero(ctx: &MetalContext, pass: &ComputePass<'_>, t: &Tensor) -> Result<()> {
    let n = t.byte_len();
    ensure!(n.is_multiple_of(16), "GPU zero fill of {n} bytes");
    let pipeline = ctx.pipeline("glm53_zero", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[t.binding()],
        &[&u32_bytes(n / 16)],
        Grid::Threads { grid: (n / 16, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// One layer's KDA parameters on the GPU (f32).
pub struct KdaParams<'a> {
    pub q_conv: &'a Tensor,
    pub k_conv: &'a Tensor,
    pub v_conv: &'a Tensor,
    pub a_log: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub o_norm: &'a Tensor,
    pub heads: usize,
    pub lower_bound: f32,
    pub eps: f32,
}

/// The raw projections KDA consumes, `[rows][projection]` (`beta`
/// `[rows][heads]`); the prefill path overwrites q, k, v and gate in place.
pub struct KdaInputs<'a> {
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub gate: &'a Tensor,
    pub beta: &'a Tensor,
    pub out_gate: &'a Tensor,
    /// Scratch for runs of more than [`KDA_CHUNK`] rows: the raw rows
    /// before each chunk, [`kda_edges_len`] f32.
    pub edges: Option<&'a Tensor>,
}

/// Tokens a threadgroup of the KDA prefill's prepare stage walks.
pub const KDA_CHUNK: usize = 32;

/// The f32 values of the edge scratch for runs of up to `rows` rows.
pub fn kda_edges_len(rows: usize, heads: usize) -> usize {
    rows.div_ceil(KDA_CHUNK) * 9 * heads * 128
}

/// Where a run of KDA tokens also leaves the conv window and state as they
/// were after one of its rows (speculative decoding's rollback point).
pub struct KdaSnapshot<'a> {
    pub row: usize,
    pub conv: &'a Tensor,
    pub state: &'a Tensor,
}

/// The decay's log is above `lower_bound` a token; the chunked form's
/// factors reach e^(-16 lower_bound), so it takes bounds down to this one
/// (e^80; f32 ends at e^88).
pub const KDA_WY_MIN_BOUND: f32 = -5.0;

/// Whether [`kda`] takes the chunked form: runs of more than [`KDA_CHUNK`]
/// rows without a snapshot, and a finite gate bound in
/// [[`KDA_WY_MIN_BOUND`], 0] (decays at most 1: a positive bound would grow
/// the chunk's cumulative products past f32).
pub(crate) fn kda_takes_wy(lower_bound: f32, rows: usize, snapshot: bool) -> bool {
    !snapshot && rows > KDA_CHUNK && (KDA_WY_MIN_BOUND..=0.0).contains(&lower_bound)
}

/// KDA for `rows` consecutive tokens of one sequence: the one-token kernel
/// for a single row without a snapshot; prepare, then the chunked form
/// (glm53_kda_chunk_wy and _scan) for runs of more than [`KDA_CHUNK`] rows
/// without a snapshot, else the token-serial recurrence; then output.
/// The chunked form sums in another order than the recurrence (1 024 rows
/// a layer: 4.4 ms recurrence, see kda_decode_timing; 2026-11-14).
#[allow(clippy::too_many_arguments)]
pub fn kda(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    conv_state: &Tensor,
    state: &Tensor,
    out: &Tensor,
    rows: usize,
    snap: Option<KdaSnapshot<'_>>,
) -> Result<()> {
    if kda_takes_wy(p.lower_bound, rows, snap.is_some()) {
        return kda_wy(ctx, pass, p, x, conv_state, state, out, rows);
    }
    kda_chunked(ctx, pass, p, x, conv_state, state, out, rows, snap, KDA_CHUNK)
}

/// The chunked form of [`kda`] (runs of more than [`KDA_CHUNK`] rows, no
/// snapshot). Its scratch is the edges tensor, which the prepare stage has
/// read by then: [`KDA_CHUNK`]^2 + 128 f32 a chunk and head.
#[allow(clippy::too_many_arguments)]
fn kda_wy(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    conv_state: &Tensor,
    state: &Tensor,
    out: &Tensor,
    rows: usize,
) -> Result<()> {
    check_f32(&[x.q, x.k, x.v, x.gate, x.beta, x.out_gate, conv_state, state, out])?;
    let proj = p.heads * 128;
    ensure!(
        state.numel() >= p.heads * 128 * 128 && conv_state.numel() >= 9 * proj,
        "KDA state"
    );
    let chunks = rows.div_ceil(KDA_CHUNK);
    let Some(scratch) = x.edges else {
        anyhow::bail!("KDA run of {rows} rows without edges");
    };
    ensure!(
        scratch.numel() >= chunks * p.heads * (KDA_CHUNK * KDA_CHUNK + 128)
            && scratch.numel() >= chunks * 9 * proj,
        "KDA edges"
    );
    kda_prepare(ctx, pass, p, x, conv_state, rows, None, KDA_CHUNK, true)?;
    pass.memory_barrier()?;
    static KDA_SCAN_NAX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let kda_scan_nax_opt_in = *KDA_SCAN_NAX.get_or_init(|| {
        matches!(
            std::env::var("LILY_KDA_SCAN_NAX").ok().as_deref(),
            Some("1") | Some("true") | Some("yes")
        )
    });
    let use_nax = kda_scan_nax_opt_in
        && ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 128
        && KDA_CHUNK.is_multiple_of(16)
        && [x.q, x.k, x.v, x.gate, scratch, state, out]
            .iter()
            .all(|t| aligned_offset(t, 16));
    let wy = ctx.pipeline("glm53_kda_chunk_wy", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &wy,
        &[
            x.q.binding(),
            x.k.binding(),
            x.v.binding(),
            x.gate.binding(),
            x.beta.binding(),
            scratch.binding(),
        ],
        &[&u32_bytes(p.heads), &u32_bytes(rows)],
        Grid::Threadgroups { groups: (chunks, p.heads, 1), threadgroup: (128, 1, 1) },
    )?;
    pass.memory_barrier()?;
    const _: () = assert!(KDA_CHUNK == 32);
    let (scan_name, scan_groups) = if use_nax {
        ("glm53_kda_chunk_scan_nax", 8)
    } else {
        ("glm53_kda_chunk_scan", 4)
    };
    let scan = ctx.pipeline(scan_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &scan,
        &[
            x.q.binding(),
            x.k.binding(),
            x.v.binding(),
            x.gate.binding(),
            scratch.binding(),
            state.binding(),
            out.binding(),
        ],
        &[&u32_bytes(p.heads), &u32_bytes(rows)],
        Grid::Threadgroups {
            groups: (scan_groups, p.heads, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    kda_output(ctx, pass, p, x, out, rows)
}

/// The prepare stage of a prompt run (and the edge copy before it):
/// `cumulative` leaves the chunk's cumulative log decay in place of the
/// decay (the chunked form's input; `chunk` must then be KDA_CHUNK).
#[allow(clippy::too_many_arguments)]
fn kda_prepare(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    conv_state: &Tensor,
    rows: usize,
    snap: Option<(usize, &Tensor)>,
    chunk: usize,
    cumulative: bool,
) -> Result<()> {
    let proj = p.heads * 128;
    let (snap_row, snap_conv) = snap.unwrap_or((u32::MAX as usize, conv_state));
    let chunks = rows.div_ceil(chunk);
    let edges = match x.edges {
        Some(e) if chunks > 1 => {
            ensure!(e.numel() >= chunks * 9 * proj, "KDA edges");
            let k =
                ctx.pipeline("glm53_kda_prefill_edges", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &k,
                &[
                    x.q.binding(),
                    x.k.binding(),
                    x.v.binding(),
                    conv_state.binding(),
                    e.binding(),
                ],
                &[&u32_bytes(proj), &u32_bytes(chunk)],
                Grid::Threadgroups {
                    groups: ((9 * proj).div_ceil(256), chunks, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
            pass.memory_barrier()?;
            e
        }
        None if chunks > 1 => anyhow::bail!("KDA run of {rows} rows without edges"),
        _ => conv_state,
    };
    let name = if cumulative {
        "glm53_kda_chunk_prepare"
    } else {
        "glm53_kda_prefill_prepare"
    };
    let prepare = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &prepare,
        &[
            x.q.binding(),
            x.k.binding(),
            x.v.binding(),
            x.gate.binding(),
            p.q_conv.binding(),
            p.k_conv.binding(),
            p.v_conv.binding(),
            p.a_log.binding(),
            p.dt_bias.binding(),
            conv_state.binding(),
            snap_conv.binding(),
            edges.binding(),
        ],
        &[
            &u32_bytes(p.heads),
            &u32_bytes(rows),
            &f32_bytes(p.lower_bound),
            &u32_bytes(snap_row),
            &u32_bytes(chunk),
            &u32_bytes(usize::from(chunks > 1)),
        ],
        Grid::Threadgroups { groups: (p.heads, chunks, 1), threadgroup: (128, 1, 1) },
    )
}

/// The output stage: normalizes and gates `out` in place.
fn kda_output(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    out: &Tensor,
    rows: usize,
) -> Result<()> {
    let output = ctx.pipeline("glm53_kda_prefill_output", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &output,
        &[out.binding(), x.out_gate.binding(), p.o_norm.binding()],
        &[&u32_bytes(p.heads), &f32_bytes(p.eps)],
        Grid::Threadgroups { groups: (rows, p.heads, 1), threadgroup: (128, 1, 1) },
    )
}

/// [`kda`] with the token-serial recurrence, prompt runs' prepare stage
/// walking `chunk` tokens a threadgroup (tests compare chunkings bit for
/// bit).
#[allow(clippy::too_many_arguments)]
pub(crate) fn kda_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    conv_state: &Tensor,
    state: &Tensor,
    out: &Tensor,
    rows: usize,
    snap: Option<KdaSnapshot<'_>>,
    chunk: usize,
) -> Result<()> {
    ensure!(chunk >= 3, "KDA prepare chunks of {chunk} tokens");
    let (snap_row, snap_state) = match &snap {
        Some(s) => {
            ensure!(s.row < rows, "KDA snapshot after row {} of {rows}", s.row);
            (s.row, s.state)
        }
        None => (u32::MAX as usize, state),
    };
    check_f32(&[x.q, x.k, x.v, x.gate, x.beta, x.out_gate, conv_state, state, out])?;
    let proj = p.heads * 128;
    ensure!(
        state.numel() >= p.heads * 128 * 128 && conv_state.numel() >= 9 * proj,
        "KDA state"
    );
    if rows == 1 && snap.is_none() {
        let pipeline = ctx.pipeline("glm53_kda_decode", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[
                x.q.binding(),
                x.k.binding(),
                x.v.binding(),
                x.gate.binding(),
                x.beta.binding(),
                x.out_gate.binding(),
                p.q_conv.binding(),
                p.k_conv.binding(),
                p.v_conv.binding(),
                p.a_log.binding(),
                p.dt_bias.binding(),
                p.o_norm.binding(),
                conv_state.binding(),
                state.binding(),
                out.binding(),
            ],
            &[&u32_bytes(p.heads), &f32_bytes(p.lower_bound), &f32_bytes(p.eps)],
            Grid::Threadgroups { groups: (1, p.heads, 1), threadgroup: (128, 1, 1) },
        );
    }
    let snap_prep = snap.as_ref().map(|s| (s.row, s.conv));
    kda_prepare(ctx, pass, p, x, conv_state, rows, snap_prep, chunk, false)?;
    pass.memory_barrier()?;
    let recurrence =
        ctx.pipeline("glm53_kda_prefill_recurrence", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &recurrence,
        &[
            x.q.binding(),
            x.k.binding(),
            x.v.binding(),
            x.gate.binding(),
            x.beta.binding(),
            state.binding(),
            out.binding(),
            snap_state.binding(),
        ],
        &[&u32_bytes(p.heads), &u32_bytes(rows), &u32_bytes(snap_row)],
        Grid::Threadgroups { groups: (p.heads, 32, 1), threadgroup: (128, 1, 1) },
    )?;
    pass.memory_barrier()?;
    kda_output(ctx, pass, p, x, out, rows)
}

/// Stores `rows` normalized latent rows (`rmsnorm(kv_raw, w)`, 512 wide) as
/// f16 at cache rows `pos0..`.
#[allow(clippy::too_many_arguments)]
pub fn kv_store(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kv_raw: &Tensor,
    w: &Tensor,
    cache: &Tensor,
    pos0: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    check_f32(&[kv_raw, w])?;
    ensure!(
        cache.dtype() == DType::F16 && cache.numel() >= (pos0 + rows) * 512,
        "latent cache"
    );
    let pipeline = ctx.pipeline("glm53_kv_store", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[kv_raw.binding(), w.binding(), cache.binding()],
        &[&u32_bytes(pos0), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// The widest score row the attention kernels take (the latent mix keeps
/// its row list in threadgroup memory): the dense window, 2 051 rows,
/// rounded up; the sparse selection is as wide.
pub const DSA_MAX_SLOTS: usize = 2056;

/// The most chunks the latent mix splits its slots into; its
/// partial sums take `m * DSA_LORA_CHUNKS * 64 * 512` f32 (rows past that
/// size take one chunk).
pub const DSA_LORA_CHUNKS: usize = 8;

/// Which cache rows a DSA query attends.
#[derive(Clone, Copy)]
pub enum Rows<'t> {
    /// Causal and dense: row `i` of the batch sees `0..=pos0 + i`.
    Causal { pos0: usize },
    /// The first `count` entries of each row of `sel` (U32 `[m][s]`).
    Selected { sel: &'t Tensor, count: usize },
}

/// The scores stage of [`dsa_attend`] (`scores[i][h][s]`, -inf past each
/// row's count): on the matrix route when `mu` (its widths a nonzero
/// multiple of 8; a tile whose queries leave f16's range computes in f32),
/// else on the SIMT kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dsa_scores(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qk_low: &Tensor,
    cache: &Tensor,
    rows: Rows<'_>,
    scores: &Tensor,
    m: usize,
    s: usize,
    scale: f32,
    mu: bool,
) -> Result<()> {
    check_f32(&[qk_low, scores])?;
    ensure!(scores.numel() >= m * 64 * s, "scores of {}", scores.numel());
    let (pos0, sel, has_sel, n_sel) = match rows {
        Rows::Causal { pos0 } => {
            ensure!(pos0 + m <= s, "causal rows past the scores' width {s}");
            (pos0, qk_low, 0usize, 0usize)
        }
        Rows::Selected { sel, count } => {
            ensure!(count <= s && sel.numel() >= m * s, "selection");
            (0, sel, 1, count)
        }
    };
    ensure!(s <= DSA_MAX_SLOTS, "attention over {s} slots");
    // The matrix route's weight loads are four wide: rows padded to 8, and
    // its first loads run before its slot loop (no empty rows).
    ensure!(
        !mu || (s >= 8 && s.is_multiple_of(8)),
        "prompt attention over {s} slots (a nonzero multiple of 8)"
    );
    let (name, groups, tg) = if mu {
        ("glm53_dsa_scores_mu", s.div_ceil(64), 128)
    } else {
        ("glm53_dsa_scores", s.div_ceil(32), 256)
    };
    let scores_k = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &scores_k,
        &[qk_low.binding(), cache.binding(), sel.binding(), scores.binding()],
        &[
            &u32_bytes(s),
            &u32_bytes(pos0),
            &u32_bytes(has_sel),
            &u32_bytes(n_sel),
            &f32_bytes(scale),
        ],
        Grid::Threadgroups { groups: (groups, m, 1), threadgroup: (tg, 1, 1) },
    )
}

/// Absorbed DSA attention core over the latent cache: from `qk_low`
/// (`[m][64][512]`) to the mixed latent `lat` (`[m][64][512]`), with scratch
/// `scores` (`[m][64][s]`) and `denom` (`[m][64]`); `s` bounds every row's
/// count. More than [`GEMV_MAX_ROWS`] rows take the matrix route, which
/// needs `s` a nonzero multiple of 8.
#[allow(clippy::too_many_arguments)]
pub fn dsa_attend(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qk_low: &Tensor,
    cache: &Tensor,
    rows: Rows<'_>,
    scores: &Tensor,
    denom: &Tensor,
    lat: &Tensor,
    partial: &Tensor,
    m: usize,
    s: usize,
    scale: f32,
) -> Result<()> {
    let run = DsaRun { qk_low, cache, rows, scores, denom, lat, partial, s };
    dsa_group(ctx, pass, std::iter::once(run), m, scale)
}

/// The cache and disjoint scratch for a single causal chain. Each run
/// keeps its own score width so the chunking and sums match solo decode.
#[derive(Clone, Copy)]
pub(crate) struct DsaRun<'a> {
    pub qk_low: &'a Tensor,
    pub cache: &'a Tensor,
    pub rows: Rows<'a>,
    pub scores: &'a Tensor,
    pub denom: &'a Tensor,
    pub lat: &'a Tensor,
    pub partial: &'a Tensor,
    pub s: usize,
}

impl DsaRun<'_> {
    /// Split into chunks of at least eight steps of 32 when the partials fit.
    fn chunks(&self, m: usize) -> usize {
        if m * DSA_LORA_CHUNKS * 64 * 512 <= self.partial.numel() {
            (self.s.div_ceil(32) / 8).clamp(1, DSA_LORA_CHUNKS)
        } else {
            1
        }
    }
}

/// Advance independent runs of `m` tokens together at each dependency
/// level. A prompt or verifier uses one run, a decode batch uses m=1.
pub(crate) fn dsa_group<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    runs: impl Iterator<Item = DsaRun<'a>> + Clone,
    m: usize,
    scale: f32,
) -> Result<()> {
    // LILY_GLM53_DSA_F32=1 keeps prompt runs on the SIMT kernels (A/B of
    // the matrix route's precision).
    static F32_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let f32_only =
        *F32_ONLY.get_or_init(|| std::env::var_os("LILY_GLM53_DSA_F32").is_some());
    let mu = m > GEMV_MAX_ROWS && !f32_only;
    for r in runs.clone() {
        check_f32(&[r.denom, r.lat, r.partial])?;
        dsa_scores(ctx, pass, r.qk_low, r.cache, r.rows, r.scores, m, r.s, scale, mu)?;
    }
    pass.memory_barrier()?;
    let softmax = ctx.pipeline("glm53_dsa_softmax", SOURCE, MslVersion::V3_1)?;
    for r in runs.clone() {
        pass.dispatch_at(
            &softmax,
            &[r.scores.binding(), r.denom.binding()],
            &[&u32_bytes(r.s)],
            Grid::Threadgroups { groups: (64, m, 1), threadgroup: (256, 1, 1) },
        )?;
    }
    pass.memory_barrier()?;
    let name = if mu { "glm53_dsa_lora_mu" } else { "glm53_dsa_lora" };
    let lora = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let mut reduce_any = false;
    for r in runs.clone() {
        let (pos0, sel, has_sel, n_sel) = match r.rows {
            Rows::Causal { pos0 } => (pos0, r.qk_low, 0usize, 0usize),
            Rows::Selected { sel, count } => (0, sel, 1, count),
        };
        let args = [
            r.scores.binding(),
            r.denom.binding(),
            r.cache.binding(),
            sel.binding(),
            r.lat.binding(),
            r.partial.binding(),
        ];
        if mu {
            pass.dispatch_at(
                &lora,
                &args[..5],
                &[
                    &u32_bytes(r.s),
                    &u32_bytes(pos0),
                    &u32_bytes(has_sel),
                    &u32_bytes(n_sel),
                ],
                Grid::Threadgroups { groups: (8, m, 1), threadgroup: (128, 1, 1) },
            )?;
            continue;
        }
        let chunks = r.chunks(m);
        reduce_any |= chunks > 1;
        let chunk = r.s.div_ceil(32).div_ceil(chunks) * 32;
        pass.dispatch_at(
            &lora,
            &args,
            &[
                &u32_bytes(r.s),
                &u32_bytes(pos0),
                &u32_bytes(has_sel),
                &u32_bytes(n_sel),
                &u32_bytes(chunks),
                &u32_bytes(chunk),
            ],
            Grid::Threadgroups { groups: (4, 8, m * chunks), threadgroup: (256, 1, 1) },
        )?;
    }
    if !reduce_any {
        return Ok(());
    }
    pass.memory_barrier()?;
    let reduce = ctx.pipeline("glm53_dsa_lora_reduce", SOURCE, MslVersion::V3_1)?;
    for r in runs {
        let chunks = r.chunks(m);
        if chunks > 1 {
            pass.dispatch_at(
                &reduce,
                &[r.partial.binding(), r.denom.binding(), r.lat.binding()],
                &[&u32_bytes(chunks)],
                Grid::Threadgroups {
                    groups: (64 * 512 / 4 / 256, m, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
        }
    }
    Ok(())
}

/// The pooled indexer's tensors of one layer.
pub struct PoolParams<'a> {
    pub norm_w: &'a Tensor,
    pub norm_b: &'a Tensor,
    /// BF16 `[4][128]`, as a byte view.
    pub ape: &'a Tensor,
}

/// Feeds `n_tokens` raw indexer key/gate rows at positions `pos0..` into
/// the pooled key cache (f16 `[pools][128]`) and the tail buffers.
#[allow(clippy::too_many_arguments)]
pub fn indexer_pool_update(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &PoolParams<'_>,
    raw_k: &Tensor,
    gate: &Tensor,
    pooled: &Tensor,
    tail_k: &Tensor,
    tail_g: &Tensor,
    pos0: usize,
    n_tokens: usize,
) -> Result<()> {
    check_f32(&[raw_k, gate, tail_k, tail_g])?;
    ensure!(pooled.dtype() == DType::F16, "pooled cache dtype");
    ensure!(pooled.numel() >= (pos0 + n_tokens) / 4 * 128, "pooled cache too small");
    let pipeline =
        ctx.pipeline("glm53_indexer_pool_update", SOURCE, MslVersion::V3_1)?;
    // As ds4 does: a leading partial pool, which reads the tail buffers, is
    // its own dispatch before the rest, which may write them (the pass
    // orders its dispatches).
    let lead = (4 - pos0 % 4) % 4;
    let lead = lead.min(n_tokens);
    let mut done = 0;
    for chunk in [lead, n_tokens - lead] {
        if chunk == 0 {
            continue;
        }
        let at = pos0 + done;
        let k = raw_k.view(done * 128, &[chunk * 128])?;
        let g = gate.view(done * 128, &[chunk * 128])?;
        pass.dispatch_at(
            &pipeline,
            &[
                k.binding(),
                g.binding(),
                p.norm_w.binding(),
                p.norm_b.binding(),
                p.ape.binding(),
                pooled.binding(),
                tail_k.binding(),
                tail_g.binding(),
            ],
            &[&u32_bytes(at), &u32_bytes(chunk), &f32_bytes(1e-6)],
            Grid::Threadgroups {
                groups: (chunk.div_ceil(4), 1, 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        done += chunk;
        pass.memory_barrier()?;
    }
    Ok(())
}

/// Indexer scores of the complete pools for `m` query rows at positions
/// `pos0..`: `scores[i][p]` (`[m][pools_cap]`, -inf past the row's pools)
/// from `iq` (`[m][32][128]`) and the head weights `w` (`[m][32]`).
#[allow(clippy::too_many_arguments)]
pub fn indexer_scores(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    iq: &Tensor,
    w: &Tensor,
    pooled: &Tensor,
    scores: &Tensor,
    m: usize,
    pools_cap: usize,
    pos0: usize,
    scale: f32,
) -> Result<()> {
    check_f32(&[iq, w, scores])?;
    ensure!((pos0 + m) / 4 <= pools_cap, "pool scores of {pools_cap} pools");
    ensure!(scores.numel() >= m * pools_cap, "scores of {}", scores.numel());
    let pipeline = ctx.pipeline("glm53_indexer_scores", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[iq.binding(), w.binding(), pooled.binding(), scores.binding()],
        &[&u32_bytes(pools_cap), &u32_bytes(pos0), &f32_bytes(scale)],
        Grid::Threadgroups {
            groups: (pools_cap.div_ceil(8), m, 1),
            threadgroup: (32, 1, 1),
        },
    )
}

/// The rows a DSA query attends past the dense limit: the token rows of its
/// `k` best pools (ascending) and of its incomplete pool, the rest of the
/// `s` slots marked unused; `count[i]` gets the row count.
#[allow(clippy::too_many_arguments)]
pub fn indexer_topk(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scores: &Tensor,
    sel: &Tensor,
    count: &Tensor,
    m: usize,
    pools_cap: usize,
    s: usize,
    pos0: usize,
    k: usize,
) -> Result<()> {
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * s, "selection");
    ensure!(4 * k + 3 <= s, "selection rows {s} for top {k} pools");
    let pipeline = ctx.pipeline("glm53_indexer_topk", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[scores.binding(), sel.binding(), count.binding()],
        &[&u32_bytes(pools_cap), &u32_bytes(s), &u32_bytes(pos0), &u32_bytes(k)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (1024, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/glm53.rs"]
mod tests;
