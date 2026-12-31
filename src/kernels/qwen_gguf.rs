//! Qwen3.8-Flash-Next over GGUF weights (`vulkan/qwen_gguf.comp`): the
//! projections, routed-expert gathers and embedding the Qwen graph
//! (`crate::qwen4exp`) runs when its weights are GGUF blocks read in place
//! (ds4's Q2 file), with lily's bfloat16 activations. The block decoders are
//! GLM's; the CPU reference is `crate::gguf::dequantize`.

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::grouped_moe::{GroupTiles, Grouping};
use crate::kernels::linear::{
    ActDType, GpuCaps, LinearDispatchKey, env_flag_strict_on,
    g16_kernels_enabled as linear_g16_kernels_enabled, qg_cmat_bf16_enabled,
    u16_weight_fits_i32, vec_rows_fit_i32,
};
use crate::kernels::moe_dispatch::{
    int8_moe_gguf_enabled, qg_old_moe, qwen_i8_dense_enabled,
    qwen_use_verify_grouped_moe, qwen_use_verify_grouped_q6k, select_r128_tile,
    validate_grouped_expert_rows,
};
use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

pub use crate::kernels::glm53::{GemvReduction, QWeight};

/// GLSL only (Linux): the Metal versions do not exist.
const SOURCE: &str = "";

/// Activation rows a GEMV takes at once.
pub const GEMV_MAX_ROWS: usize = 4;
/// Activation rows a wide G16 GEMV (`Q6K`/`Q8_0`/`BF16`) or fused Q8_0/BF16
/// HC read takes at once for deeper speculative verify blocks (`--drafts 4..7`).
pub const GEMV_MAX_ROWS_WIDE: usize = 8;
/// Activation rows a cooperative-matrix BF16 GEMV (`qwen_gguf_cmat_bf16.comp`)
/// takes in one dispatch on matrix-unit GPUs.
pub const GEMV_MAX_ROWS_CMAT: usize = 16;
/// Maximum activation rows a row-parallel `qg_g16_moe_down2_*` kernel takes
/// in a single dispatch along `gl_WorkGroupID.y` (bounded by Vulkan's
/// guaranteed `maxComputeWorkGroupCount[1]`).
pub const MOE_DOWN2_MAX_ROWS: usize = u16::MAX as usize;

/// Whether the cooperative-matrix BF16 GEMV/small-batch GEMM kernels
/// (`qwen_gguf_cmat_bf16.comp`) are enabled (on whenever the device has
/// matrix units, unless `LILY_QG_CMAT_BF16=0` is set for A/B testing).
fn cmat_bf16_enabled() -> bool {
    qg_cmat_bf16_enabled()
}

fn cmat_bf16_eligible_type(
    ctx: &MetalContext,
    ty: GgmlType,
    k: usize,
    max_n: usize,
    m: usize,
    x_row_stride: usize,
) -> bool {
    let key = LinearDispatchKey::new(
        ty,
        crate::kernels::linear::QWeightLayout::RowMajor,
        ActDType::Bf16,
        m,
        GpuCaps::from_ctx(ctx),
    );
    if !key.gpu_caps.is_linux
        || !key.gpu_caps.matrix_units
        || !cmat_bf16_enabled()
        || !(1..=GEMV_MAX_ROWS_CMAT).contains(&key.m)
        || key.gpu_caps.max_wg < 256
        || key.weight_dtype != GgmlType::Bf16
        || k < 64
        || !k.is_multiple_of(64)
        || x_row_stride < k
        || !x_row_stride.is_multiple_of(8)
    {
        return false;
    }
    vec_rows_fit_i32(m, x_row_stride, 8) && vec_rows_fit_i32(max_n, k, 8)
}

fn cmat_bf16_variant(rows: usize) -> (&'static str, usize, usize) {
    // Select strictly by each weight's own row count (never by `m` or by
    // aggregate multi-set width) so decode and speculative verify always run
    // the exact same kernel and split-K reduction order whether a weight is
    // grouped with siblings or projected alone. On M5 Max (40 GPU cores),
    // `n64_sk2` launched only 64 WGs x 2 SGs = 128 SGs at N=4096 (0.72x at
    // m=1..4 from wave quantization) and 96 WGs x 2 SGs at N=6144, whereas
    // `n16_sk4` gives 256 WGs x 4 SGs and 384 WGs x 4 SGs respectively; so
    // `n64_sk2` is bypassed for 4096..16383 and `n32_sg4` takes over at 16384
    // (128 WGs x 4 SGs = 512 SGs, no shared-memory reduction).
    if rows >= 16384 {
        ("qg_cmat_bf16_n32_sg4", 128, 128)
    } else if rows >= 1024 {
        ("qg_cmat_bf16_n16_sk4", 16, 128)
    } else {
        ("qg_cmat_bf16_n16_sk8", 16, 256)
    }
}

fn cmat_bf16_weight_ok(w: &QWeight, k: usize) -> bool {
    w.ty == GgmlType::Bf16
        && w.cols == k
        && w.row_bytes == w.cols * 2
        && w.t.binding().1.is_multiple_of(4)
        && u32::try_from(w.rows).is_ok()
}

fn cmat_bf16_select(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    x_row_stride: usize,
) -> Option<(&'static str, usize, usize)> {
    if !(1..=4).contains(&sets.len())
        || !x.binding().1.is_multiple_of(4)
        || u32::try_from(x_row_stride).is_err()
    {
        return None;
    }
    let k = sets[0].0.cols;
    if u32::try_from(k).is_err() {
        return None;
    }
    let first_variant = cmat_bf16_variant(sets[0].0.rows);
    let mut max_n = 0usize;
    for &(w, _) in sets {
        if !cmat_bf16_weight_ok(w, k) || cmat_bf16_variant(w.rows) != first_variant {
            return None;
        }
        max_n = max_n.max(w.rows);
    }
    if !cmat_bf16_eligible_type(ctx, GgmlType::Bf16, k, max_n, m, x_row_stride) {
        return None;
    }
    Some(first_variant)
}

fn cmat_bf16_all_eligible(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    x_row_stride: usize,
) -> bool {
    if !(1..=4).contains(&sets.len())
        || !x.binding().1.is_multiple_of(4)
        || u32::try_from(x_row_stride).is_err()
    {
        return false;
    }
    let k = sets[0].0.cols;
    if u32::try_from(k).is_err() {
        return false;
    }
    let mut max_n = 0usize;
    for &(w, _) in sets {
        if !cmat_bf16_weight_ok(w, k) {
            return false;
        }
        max_n = max_n.max(w.rows);
    }
    cmat_bf16_eligible_type(ctx, GgmlType::Bf16, k, max_n, m, x_row_stride)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CmatQ8Mode {
    Off,
    /// Default (`LILY_QG_CMAT_Q8_0=wide` or unset): route `m = 9..=16` through
    /// NAX cooperative-matrix Q8_0 (`qwen_gguf_cmat_q8_0.comp`) and keep
    /// `m = 1..=8` on the zero-SMEM, zero-barrier `qg_g16_gemv_q8_0_r4_i8_m*`
    /// kernel on `shaderInt8` GPUs.
    WideOnly,
    /// `LILY_QG_CMAT_Q8_0=all`: force cooperative-matrix Q8_0 across
    /// `m = 1..=16` (including narrow shapes) for A/B testing against `r4_i8`.
    All,
}

/// Cooperative-matrix Q8_0 GEMV/small-batch GEMM (`qwen_gguf_cmat_q8_0.comp`)
/// mode (`LILY_QG_CMAT_Q8_0=0|wide|all`; default is `wide`, using `r4_i8` for
/// `m = 1..=8` on `shaderInt8` GPUs and `cmat` for `m = 9..=16`).
fn cmat_q8_0_mode() -> CmatQ8Mode {
    static MODE: std::sync::OnceLock<CmatQ8Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LILY_QG_CMAT_Q8_0").ok().as_deref() {
        Some("0") => CmatQ8Mode::Off,
        Some("all") => CmatQ8Mode::All,
        Some("wide") => CmatQ8Mode::WideOnly,
        _ => CmatQ8Mode::WideOnly,
    })
}

fn cmat_q8_0_enabled() -> bool {
    cmat_q8_0_mode() != CmatQ8Mode::Off
}

fn cmat_q8_0_auto_allowed(m: usize) -> bool {
    match cmat_q8_0_mode() {
        CmatQ8Mode::Off => false,
        CmatQ8Mode::WideOnly => m > GEMV_MAX_ROWS_WIDE,
        CmatQ8Mode::All => true,
    }
}

fn cmat_q8_0_eligible_type(
    ctx: &MetalContext,
    ty: GgmlType,
    k: usize,
    max_n: usize,
    m: usize,
    x_row_stride: usize,
) -> bool {
    if !cfg!(target_os = "linux")
        || !ctx.matrix_units()
        || !cmat_q8_0_enabled()
        || !(1..=GEMV_MAX_ROWS_CMAT).contains(&m)
        || ctx.max_workgroup_invocations() < 256
        || ty != GgmlType::Q8_0
        || k < 64
        || !k.is_multiple_of(32)
        || x_row_stride < k
        || !x_row_stride.is_multiple_of(4)
        || u32::try_from(k).is_err()
        || u32::try_from(x_row_stride).is_err()
        || u32::try_from(max_n).is_err()
    {
        return false;
    }
    let Some(row_bytes) = (k / 32).checked_mul(34) else {
        return false;
    };
    if u32::try_from(row_bytes).is_err() {
        return false;
    }
    // Signed 32-bit OpAccessChain index bounds for U32x2RO activations
    // (`16 * (x_row_stride / 4)`) and CmatU16RO weights (`max_n * (row_bytes / 2)`).
    vec_rows_fit_i32(GEMV_MAX_ROWS_CMAT, x_row_stride, 4)
        && u16_weight_fits_i32(max_n, row_bytes)
}

fn cmat_q8_0_variant(ctx: &MetalContext, rows: usize) -> (&'static str, usize, usize) {
    // Select strictly by each weight's own row count (never by `m` or by
    // aggregate multi-set width) so decode and speculative verify always run
    // the exact same kernel and split-K reduction order whether a weight is
    // grouped with siblings or projected alone. On M5 Max, `n16_sk4` (NB=1)
    // keeps lower register pressure than `n32_sg4` (NB=2) and hits 500+ GB/s
    // even at N = 16384..151936, matching `glm53_cmat_q8_0`. For narrow
    // weights (rows < 1024), `n16_sk16` (512 threads/WG, 16 split-K
    // subgroups) beats `n16_sk8` by 19-22% at N=512 and 6-9% at N=1024
    // (K=2048, interleaved ABBA min) by hiding load latency; devices
    // without 512-thread workgroups fall back to `n16_sk8`.
    if rows >= 1024 {
        ("qg_cmat_q8_0_n16_sk4", 16, 128)
    } else if ctx.max_workgroup_invocations() >= 512 {
        ("qg_cmat_q8_0_n16_sk16", 16, 512)
    } else {
        ("qg_cmat_q8_0_n16_sk8", 16, 256)
    }
}

fn cmat_q8_0_weight_ok(w: &QWeight, k: usize) -> bool {
    w.layout == crate::kernels::glm53::QWeightLayout::RowMajor
        && w.ty == GgmlType::Q8_0
        && w.cols == k
        && k.is_multiple_of(32)
        && (k / 32).checked_mul(34) == Some(w.row_bytes)
        && w.t.binding().1.is_multiple_of(2)
        && u32::try_from(w.rows).is_ok()
}

fn cmat_q8_0_select(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    x_row_stride: usize,
) -> Option<(&'static str, usize, usize)> {
    if !(1..=4).contains(&sets.len()) || !x.binding().1.is_multiple_of(4) {
        return None;
    }
    let k = sets[0].0.cols;
    let first_variant = cmat_q8_0_variant(ctx, sets[0].0.rows);
    let mut max_n = 0usize;
    for &(w, _) in sets {
        if !cmat_q8_0_weight_ok(w, k) || cmat_q8_0_variant(ctx, w.rows) != first_variant
        {
            return None;
        }
        max_n = max_n.max(w.rows);
    }
    if !cmat_q8_0_eligible_type(ctx, GgmlType::Q8_0, k, max_n, m, x_row_stride) {
        return None;
    }
    Some(first_variant)
}

fn cmat_q8_0_all_eligible(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    x_row_stride: usize,
) -> bool {
    if !(1..=4).contains(&sets.len()) || !x.binding().1.is_multiple_of(4) {
        return false;
    }
    let k = sets[0].0.cols;
    let mut max_n = 0usize;
    for &(w, _) in sets {
        if !cmat_q8_0_weight_ok(w, k) {
            return false;
        }
        max_n = max_n.max(w.rows);
    }
    cmat_q8_0_eligible_type(ctx, GgmlType::Q8_0, k, max_n, m, x_row_stride)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_cmat_q8_0_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
    x_row_stride: usize,
    y_row_stride: Option<usize>,
) -> Result<bool> {
    dispatch_cmat_q8_0_sets_inner(
        ctx,
        pass,
        x,
        sets,
        m,
        x_row_stride,
        y_row_stride,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_cmat_q8_0_sets_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
    x_row_stride: usize,
    y_row_stride: Option<usize>,
    indirect: Option<&Tensor>,
) -> Result<bool> {
    let y_row_stride = y_row_stride.filter(|&ys| ys != 0);
    let y_stride_ok =
        y_row_stride.is_none_or(|ys| sets.iter().all(|(w, _)| ys >= w.rows));
    if !y_stride_ok || !cmat_q8_0_all_eligible(ctx, sets, x, m, x_row_stride) {
        return Ok(false);
    }
    if indirect.is_some() && cmat_q8_0_select(ctx, sets, x, m, x_row_stride).is_none() {
        return Ok(false);
    }
    // Validate every set's output capacity and dtype up front before
    // partitioning so a later invalid tier never leaves an earlier tier encoded.
    for &(w, y) in sets {
        let stride = y_row_stride.unwrap_or(w.rows);
        ensure!(y.numel() >= (m - 1) * stride + w.rows, "GEMV output of {}", y.numel());
        ensure!(
            matches!(y.dtype(), DType::BF16 | DType::F32),
            "GEMV output of {:?}",
            y.dtype()
        );
    }
    if cmat_q8_0_select(ctx, sets, x, m, x_row_stride).is_none() {
        // Sets span different per-weight split-K tiers: group by individual
        // variant so every weight keeps the exact same reduction order whether
        // grouped in decode or projected alone in verify.
        let mut dispatched = [false; 4];
        for i in 0..sets.len() {
            if dispatched[i] {
                continue;
            }
            let var = cmat_q8_0_variant(ctx, sets[i].0.rows);
            let mut batch: Vec<(&QWeight, &Tensor)> = Vec::with_capacity(sets.len());
            for j in i..sets.len() {
                if !dispatched[j] && cmat_q8_0_variant(ctx, sets[j].0.rows) == var {
                    dispatched[j] = true;
                    batch.push(sets[j]);
                }
            }
            let ok = dispatch_cmat_q8_0_sets_inner(
                ctx,
                pass,
                x,
                &batch,
                m,
                x_row_stride,
                y_row_stride,
                None,
            )?;
            ensure!(ok, "partitioned cmat Q8_0 batch unexpectedly ineligible");
        }
        return Ok(true);
    }
    let Some((name, rows_per_tg, tg_threads)) =
        cmat_q8_0_select(ctx, sets, x, m, x_row_stride)
    else {
        return Ok(false);
    };
    let k = sets[0].0.cols;
    let mut groups = 0usize;
    let mut bf_mask = 0usize;
    for (s, &(w, y)) in sets.iter().enumerate() {
        let stride = y_row_stride.unwrap_or(w.rows);
        ensure!(y.numel() >= (m - 1) * stride + w.rows, "GEMV output of {}", y.numel());
        match y.dtype() {
            DType::BF16 => bf_mask |= 1 << s,
            DType::F32 => {}
            other => anyhow::bail!("GEMV output of {other:?}"),
        }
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
    let p_k = u32_bytes(k);
    let p_m = u32_bytes(m);
    let p_rb = u32_bytes((k / 32) * 34);
    let p_r0 = rows(0);
    let p_r1 = rows(1);
    let p_r2 = rows(2);
    let p_r3 = rows(3);
    let p_xs = u32_bytes(x_row_stride);
    let p_ys = u32_bytes(y_row_stride.unwrap_or(0));
    let p_bf = u32_bytes(bf_mask);
    let params: [&[u8]; 10] =
        [&p_k, &p_m, &p_rb, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs, &p_ys, &p_bf];
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    #[cfg(target_os = "linux")]
    if let Some(ind) = indirect {
        pass.dispatch_indirect_at(
            &pipeline,
            &bindings,
            &params,
            ind.binding(),
            (groups, 1, 1),
            (tg_threads, 1, 1),
        )?;
        return Ok(true);
    }
    let _ = indirect;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &params,
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (tg_threads, 1, 1) },
    )?;
    Ok(true)
}

/// Whether the G16 / non-matrix-unit fast kernels (`qwen_gguf_g16.comp`)
/// are enabled for this context (on whenever the device lacks matrix units,
/// unless `LILY_G16_KERNELS=0` is set for A/B testing).
pub(crate) fn use_g16_kernels(ctx: &MetalContext) -> bool {
    !ctx.matrix_units() && g16_kernels_enabled()
}

fn g16_kernels_enabled() -> bool {
    linear_g16_kernels_enabled()
}

/// Whether the exact-F32 G16 verify kernels (`qg_g16_gemv_*` and
/// `qg_g16_moe_*`) are enabled regardless of matrix-unit availability.
pub(crate) fn g16_verify_enabled() -> bool {
    g16_kernels_enabled() && !old_moe()
}

/// Whether the G16 MoE kernels (gather, verify-grouped, and row-invariant
/// draft gating) are active: requires [`use_g16_kernels`] and not
/// `LILY_QG_MOE=old`.
pub(crate) fn use_g16_moe(ctx: &MetalContext) -> bool {
    use_g16_kernels(ctx) && !old_moe()
}

/// Whether exact-F32 grouped verify MoE (`moe_verify_grouped`) is active:
/// non-matrix-unit GPUs (M1/M4) running IQ3/IQ2/IQ1 MoE weights where LUT-decoded
/// expert reads benefit from deduplication.
pub(crate) fn use_verify_grouped_moe(ctx: &MetalContext) -> bool {
    qwen_use_verify_grouped_moe(GpuCaps::from_ctx(ctx))
}

/// Whether exact-F32 grouped verify MoE (`moe_verify_grouped`) should run for
/// `(gate, down)` at verify batch size `m`. Extends deduplicated verify MoE
/// to `Q6_K` on matrix-unit GPUs (`m = 2..=8`) so each unique expert is read
/// once across verified draft tokens.
pub(crate) fn use_verify_grouped_moe_for(
    ctx: &MetalContext,
    gate: GgmlType,
    down: GgmlType,
    m: usize,
) -> bool {
    if gate == GgmlType::Q6K && down == GgmlType::Q6K {
        return qwen_use_verify_grouped_q6k(
            GpuCaps::from_ctx(ctx),
            i8_decode_enabled(),
            m,
        );
    }
    use_verify_grouped_moe(ctx)
        && moe_verify_grouped_supports_ctx(ctx, gate, down)
        && (moe_verify_grouped_min_rows(gate, down)..=GEMV_MAX_ROWS_WIDE).contains(&m)
}

pub(crate) fn i8_decode_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("LILY_QWEN_I8_DECODE").is_none_or(|v| v != "0")
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Q4kGemvMode {
    R2,
    K4I8R2,
}

fn q4k_gemv_mode() -> Q4kGemvMode {
    static MODE: std::sync::OnceLock<Q4kGemvMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LILY_QG_Q4K_MODE").ok().as_deref() {
        Some("r2") => Q4kGemvMode::R2,
        Some("k4_i8_r2") => Q4kGemvMode::K4I8R2,
        _ => Q4kGemvMode::K4I8R2,
    })
}

/// Subgroups per workgroup for `qg_g16_gemv_q{4,5,6}_k_k4_i8_r2_m*`
/// (`LILY_QG_Q4K_SG`: `1`, `2`, `4`, or `8`; defaults to `4` on 80-core M5 Ultra
/// for `m >= 2` and `total_rows >= 256`, and `2` otherwise).
fn q4k_r2_sg(is_m5_ultra: bool, m: usize, total_rows: usize) -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("LILY_QG_Q4K_SG").ok().as_deref() {
            Some("1") => Some(1),
            Some("2") => Some(2),
            Some("4") => Some(4),
            Some("8") => Some(8),
            _ => None,
        }
    });
    ov.unwrap_or(if is_m5_ultra && m >= 2 && total_rows >= 256 { 4 } else { 2 })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Q8GemvR {
    R1,
    R2,
    R4,
}

fn q8_gemv_r() -> Q8GemvR {
    static MODE: std::sync::OnceLock<Q8GemvR> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LILY_QG_Q8_R").ok().as_deref() {
        Some("1") => Q8GemvR::R1,
        Some("2") => Q8GemvR::R2,
        Some("4") => Q8GemvR::R4,
        _ => Q8GemvR::R1,
    })
}

/// Subgroups per workgroup for `qg_g16_gemv_q8_0_r{1,2,4}_i8_m*`
/// (`LILY_QG_Q8_SG`: `1`, `2`, `4`, or `8`; defaults to `4` for R1 and `2`
/// for R2/R4).
fn q8_gemv_sg(r: Q8GemvR) -> usize {
    static SG: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env =
        *SG.get_or_init(|| match std::env::var("LILY_QG_Q8_SG").ok().as_deref() {
            Some("1") => Some(1),
            Some("2") => Some(2),
            Some("4") => Some(4),
            Some("8") => Some(8),
            _ => None,
        });
    env.unwrap_or(match r {
        Q8GemvR::R1 => 4,
        Q8GemvR::R2 | Q8GemvR::R4 => 2,
    })
}

/// Whether `ty` GEMVs run on the `k4_i8_r2` kernels because the GPU has
/// `shaderInt8` and no matrix units: `Q5_K` and `Q6_K`. (`Q4_K` takes its own
/// `k4_i8_r2` kernels on GPUs with matrix units only, see [`g16_gemv_name`].)
///
/// These kernels take every output height. The other K-quant G16 kernels leave
/// two shapes to the generic `qg_gemv_*`: fewer than 32 output rows at
/// `m <= GEMV_MAX_ROWS`, and fewer than 1024 output rows of 4096 or more values.
fn g16_k4_i8_eligible(
    ty: GgmlType,
    k: usize,
    shader_int8: bool,
    matrix_units: bool,
) -> bool {
    shader_int8
        && !matrix_units
        && k.is_multiple_of(256)
        && matches!(ty, GgmlType::Q5K | GgmlType::Q6K)
}

/// The reduction a session's target trunk takes ([`GemvReduction`]), chosen
/// once when the model loads. Only a speculative session verifies enough rows
/// at a time for `Cm8F32` ([`CM8_MIN_ROWS`]); without drafts every step is one
/// row. `LILY_QG_CM8=0` keeps `Standard` in both, and so do GPUs with matrix
/// units, where [`MetalContext::matrix8_f32`] is false.
pub fn trunk_gemv_reduction(ctx: &MetalContext, speculative: bool) -> GemvReduction {
    let cm8 =
        speculative && !ctx.matrix_units() && ctx.shader_int8() && ctx.matrix8_f32();
    if cm8 { GemvReduction::Cm8F32 } else { GemvReduction::Standard }
}

/// Whether rows of `ty` that start `offset` bytes into their buffer, `row_bytes`
/// apart, are aligned to what the `Cm8F32` kernels load at once. That is 16 bytes
/// for `Q5_K`, whose superblocks take 176, and 2 for `Q6_K`, whose superblocks
/// take 210. No other type has such a kernel.
fn cm8_rows_aligned(ty: GgmlType, offset: usize, row_bytes: usize) -> bool {
    let align = match ty {
        GgmlType::Q5K => 16,
        GgmlType::Q6K => 2,
        _ => return false,
    };
    offset.is_multiple_of(align) && row_bytes.is_multiple_of(align)
}

/// Whether the `Cm8F32` GEMVs can read `w`.
pub fn cm8_reads_weight(w: &QWeight) -> bool {
    cm8_rows_aligned(w.ty, w.t.binding().1, w.row_bytes)
        && w.layout == crate::kernels::glm53::QWeightLayout::RowMajor
        && w.cols > 0
        && w.cols.is_multiple_of(256)
}

/// Fewest rows a [`GemvReduction::Cm8F32`] weight takes its own kernels for.
/// They do the work of eight rows at every row count, while the `Standard`
/// kernels do less for fewer rows.
const CM8_MIN_ROWS: usize = 4;

/// The `Cm8F32` kernel for sets that all carry that reduction, with its rows
/// per threadgroup and threads. `None` leaves them to the `Standard` kernels:
/// fewer than [`CM8_MIN_ROWS`] rows, more than eight, an `x` that is not bfloat16
/// or is off 16 bytes, or a weight [`cm8_reads_weight`] refuses. The trunk's
/// activation rows are whole tensors of `cols % 256 == 0` bfloats and its weights
/// were checked when they got their reduction, so for them only the row count
/// decides.
fn cm8_select(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    x_row_stride: usize,
) -> Option<(&'static str, usize, usize)> {
    macro_rules! rows4_8 {
        ($t:literal) => {
            [
                concat!("qg_cm8_gemv_", $t, "_m4"),
                concat!("qg_cm8_gemv_", $t, "_m5"),
                concat!("qg_cm8_gemv_", $t, "_m6"),
                concat!("qg_cm8_gemv_", $t, "_m7"),
                concat!("qg_cm8_gemv_", $t, "_m8"),
            ]
        };
    }
    const KERNELS: usize = GEMV_MAX_ROWS_WIDE - CM8_MIN_ROWS + 1;
    const Q5_K: [&str; KERNELS] = rows4_8!("q5_k");
    const Q6_K: [&str; KERNELS] = rows4_8!("q6_k");
    let w0 = sets.first()?.0;
    let names = if w0.ty == GgmlType::Q5K { &Q5_K } else { &Q6_K };
    let name = *names.get(m.checked_sub(CM8_MIN_ROWS)?)?;
    let ok = sets.iter().all(|(w, _)| {
        w.reduction == GemvReduction::Cm8F32
            && cm8_reads_weight(w)
            && w.ty == w0.ty
            && w.cols == w0.cols
    }) && ctx.matrix8_f32()
        && ctx.shader_int8()
        && x.dtype() == DType::BF16
        && x.binding().1.is_multiple_of(16)
        && (x_row_stride * DType::BF16.size()).is_multiple_of(16);
    // Two subgroups of 16 output rows.
    ok.then_some((name, 32, 64))
}

#[allow(clippy::too_many_arguments)]
fn g16_gemv_name(
    ty: GgmlType,
    k: usize,
    m: usize,
    total_rows: usize,
    w_aligned4: bool,
    shader_int8: bool,
    matrix_units: bool,
    is_m5_ultra: bool,
) -> Option<(&'static str, usize, usize)> {
    macro_rules! rows8 {
        ($t:literal) => {
            [
                Some(concat!("qg_g16_gemv_", $t, "_m1")),
                Some(concat!("qg_g16_gemv_", $t, "_m2")),
                Some(concat!("qg_g16_gemv_", $t, "_m3")),
                Some(concat!("qg_g16_gemv_", $t, "_m4")),
                Some(concat!("qg_g16_gemv_", $t, "_m5")),
                Some(concat!("qg_g16_gemv_", $t, "_m6")),
                Some(concat!("qg_g16_gemv_", $t, "_m7")),
                Some(concat!("qg_g16_gemv_", $t, "_m8")),
            ]
        };
    }
    const NAMES: [[Option<&str>; GEMV_MAX_ROWS_WIDE]; 18] = [
        rows8!("q4_k"),
        rows8!("q5_k"),
        rows8!("q6_k"),
        rows8!("q8_0"),
        rows8!("bf16"),
        rows8!("bf16_narrow"),
        rows8!("q8_0_i8"),
        rows8!("f32"),
        rows8!("q4_k_r4"),
        [
            Some("qg_g16_gemv_q4_k_r4_sg4_m1"),
            Some("qg_g16_gemv_q4_k_r4_sg4_m2"),
            Some("qg_g16_gemv_q4_k_r4_sg4_m3"),
            Some("qg_g16_gemv_q4_k_r4_sg4_m4"),
            None,
            None,
            None,
            None,
        ],
        rows8!("q8_0_r2"),
        [
            Some("qg_g16_gemv_q4_k_r2_m1"),
            Some("qg_g16_gemv_q4_k_r2_m2"),
            Some("qg_g16_gemv_q4_k_r2_m3"),
            Some("qg_g16_gemv_q4_k_r2_m4"),
            None,
            None,
            None,
            None,
        ],
        rows8!("q8_0_r4_i8"),
        rows8!("q8_0_r1_i8"),
        rows8!("q8_0_r2_i8"),
        rows8!("q4_k_k4_i8_r2"),
        rows8!("q5_k_k4_i8_r2"),
        rows8!("q6_k_k4_i8_r2"),
    ];
    let (t, rows_per_tg, tg_threads) = match ty {
        GgmlType::Q4K if k.is_multiple_of(256) && matrix_units => match q4k_gemv_mode()
        {
            Q4kGemvMode::K4I8R2 if shader_int8 => {
                let sg = q4k_r2_sg(is_m5_ultra, m, total_rows);
                (15, 2 * sg, 32 * sg)
            }
            _ => {
                if m <= 4 {
                    (11, 8, 32)
                } else {
                    (8, 16, 32)
                }
            }
        },
        GgmlType::Q4K if k.is_multiple_of(256) && !matrix_units && m <= 4 => {
            (9, 64, 128)
        }
        GgmlType::Q4K if k.is_multiple_of(256) => (8, 16, 32),
        GgmlType::Q5K | GgmlType::Q6K
            if g16_k4_i8_eligible(ty, k, shader_int8, matrix_units) =>
        {
            let sg = q4k_r2_sg(is_m5_ultra, m, total_rows);
            (if ty == GgmlType::Q5K { 16 } else { 17 }, 2 * sg, 32 * sg)
        }
        GgmlType::Q5K if k.is_multiple_of(256) => (1, 32, 256),
        GgmlType::Q6K if k.is_multiple_of(256) => (2, 32, 256),
        GgmlType::Q8_0 if k.is_multiple_of(32) && shader_int8 && total_rows >= 16 => {
            let r = q8_gemv_r();
            let sg = q8_gemv_sg(r);
            match r {
                Q8GemvR::R1 => (13, sg, 32 * sg),
                Q8GemvR::R2 => (14, 2 * sg, 32 * sg),
                Q8GemvR::R4 => (12, 4 * sg, 32 * sg),
            }
        }
        GgmlType::Q8_0 if k >= 1024 && k.is_multiple_of(32) && !matrix_units => {
            (10, 32, 128)
        }
        GgmlType::Q8_0 if k.is_multiple_of(32) && shader_int8 => {
            let (rows, tg) = if m <= 4 { (8, 128) } else { (16, 256) };
            (6, rows, tg)
        }
        GgmlType::Q8_0 if k.is_multiple_of(32) => {
            let (rows, tg) = if m <= 4 { (8, 128) } else { (16, 256) };
            (3, rows, tg)
        }
        GgmlType::Bf16
            if k.is_multiple_of(32) && k >= 512 && total_rows <= 640 && w_aligned4 =>
        {
            (5, 8, 256)
        }
        GgmlType::Bf16 if k.is_multiple_of(32) => {
            let (rows, tg) = if m <= 4 { (8, 64) } else { (16, 128) };
            (4, rows, tg)
        }
        GgmlType::F32 if k.is_multiple_of(32) => (7, 8, 256),
        _ => return None,
    };
    NAMES[t]
        .get(m.checked_sub(1)?)
        .copied()
        .flatten()
        .map(|n| (n, rows_per_tg, tg_threads))
}

fn g16_gemv_mixed_q8_bf16_name(
    k: usize,
    m: usize,
    shader_int8: bool,
) -> Option<(&'static str, usize, usize)> {
    const NAMES: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_g16_gemv_q8_bf16_i8_m1",
        "qg_g16_gemv_q8_bf16_i8_m2",
        "qg_g16_gemv_q8_bf16_i8_m3",
        "qg_g16_gemv_q8_bf16_i8_m4",
        "qg_g16_gemv_q8_bf16_i8_m5",
        "qg_g16_gemv_q8_bf16_i8_m6",
        "qg_g16_gemv_q8_bf16_i8_m7",
        "qg_g16_gemv_q8_bf16_i8_m8",
    ];
    if !shader_int8 || !k.is_multiple_of(32) {
        return None;
    }
    let (rows, tg) = if m <= 4 { (8, 128) } else { (16, 256) };
    NAMES.get(m.checked_sub(1)?).copied().map(|n| (n, rows, tg))
}

fn g16_gemv_mixed_q8_f32_name(
    k: usize,
    m: usize,
    shader_int8: bool,
) -> Option<(&'static str, usize, usize)> {
    const NAMES: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_g16_gemv_q8_f32_i8_m1",
        "qg_g16_gemv_q8_f32_i8_m2",
        "qg_g16_gemv_q8_f32_i8_m3",
        "qg_g16_gemv_q8_f32_i8_m4",
        "qg_g16_gemv_q8_f32_i8_m5",
        "qg_g16_gemv_q8_f32_i8_m6",
        "qg_g16_gemv_q8_f32_i8_m7",
        "qg_g16_gemv_q8_f32_i8_m8",
    ];
    if !shader_int8 || !k.is_multiple_of(32) {
        return None;
    }
    let (rows, tg) = if m <= 4 { (8, 128) } else { (16, 256) };
    NAMES.get(m.checked_sub(1)?).copied().map(|n| (n, rows, tg))
}

/// Whether [`gemv_sets`] handles `m` (`1..=GEMV_MAX_ROWS_WIDE`, or
/// `1..=GEMV_MAX_ROWS_CMAT` for cooperative-matrix BF16) in a single pass for
/// weight type `ty` and width `k` (reading weights once for all rows).
pub fn gemv_supports_wide(
    ctx: &MetalContext,
    ty: GgmlType,
    k: usize,
    total_rows: usize,
    m: usize,
) -> bool {
    if m <= GEMV_MAX_ROWS {
        return true;
    }
    if cmat_bf16_eligible_type(ctx, ty, k, total_rows, m, k) {
        return true;
    }
    gemv_supports_g16_wide(ctx, ty, k, total_rows, m)
}

fn gemv_supports_g16_wide(
    ctx: &MetalContext,
    ty: GgmlType,
    k: usize,
    total_rows: usize,
    m: usize,
) -> bool {
    if m > GEMV_MAX_ROWS_WIDE
        || !g16_kernels_enabled()
        || ctx.max_workgroup_invocations() < 256
        || !k.is_multiple_of(32)
        || k == 0
    {
        return false;
    }
    let tasks = k / 32;
    let mut width = 32;
    while width > tasks && width > 1 {
        width /= 2;
    }
    let split = if total_rows < 1024 * width / 32 && tasks >= 128 { 8 } else { 1 };
    let allow_r4_i8 = ty == GgmlType::Q8_0
        && ctx.shader_int8()
        && total_rows >= 16
        && k.is_multiple_of(32);
    let allow_k4_i8 = g16_k4_i8_eligible(ty, k, ctx.shader_int8(), ctx.matrix_units());
    (split == 1 || allow_r4_i8 || allow_k4_i8)
        && g16_gemv_name(
            ty,
            k,
            m,
            total_rows,
            false,
            ctx.shader_int8(),
            ctx.matrix_units(),
            ctx.is_m5_ultra(),
        )
        .is_some()
}

/// Exact wide-dispatch check for a concrete GGUF weight part and input tensor
/// (accounts for CMAT layout/alignment requirements before claiming wide
/// support for `m > GEMV_MAX_ROWS`).
pub(crate) fn gemv_supports_part(
    ctx: &MetalContext,
    p: &QWeight,
    a: &Tensor,
    m: usize,
) -> bool {
    if p.layout == crate::kernels::glm53::QWeightLayout::Q8_0NaxTile16x32 {
        // Repacked Q8_0 decode goes through `qg_gemv_q8_0_repacked_bf16`
        // (`m <= 8`); wider batches fall back to the prefill GEMM.
        return m <= GEMV_MAX_ROWS_WIDE
            && p.ty == GgmlType::Q8_0
            && p.cols.is_multiple_of(32)
            && a.binding().1.is_multiple_of(4);
    }
    if m <= GEMV_MAX_ROWS {
        return true;
    }
    if cmat_bf16_weight_ok(p, p.cols)
        && a.binding().1.is_multiple_of(4)
        && u32::try_from(p.cols).is_ok()
        && cmat_bf16_eligible_type(ctx, p.ty, p.cols, p.rows, m, p.cols)
    {
        return true;
    }
    if cmat_q8_0_auto_allowed(m)
        && cmat_q8_0_weight_ok(p, p.cols)
        && a.binding().1.is_multiple_of(4)
        && cmat_q8_0_eligible_type(ctx, p.ty, p.cols, p.rows, m, p.cols)
    {
        return true;
    }
    a.binding().1.is_multiple_of(4)
        && gemv_supports_g16_wide(ctx, p.ty, p.cols, p.rows, m)
}

fn gemv_name(ty: GgmlType, m: usize) -> Result<&'static str> {
    macro_rules! rows {
        ($t:literal) => {
            [
                concat!("qg_gemv_", $t, "_m1"),
                concat!("qg_gemv_", $t, "_m2"),
                concat!("qg_gemv_", $t, "_m3"),
                concat!("qg_gemv_", $t, "_m4"),
            ]
        };
    }
    const NAMES: [[&str; GEMV_MAX_ROWS]; 9] = [
        rows!("q8_0"),
        rows!("f16"),
        rows!("f32"),
        rows!("bf16"),
        rows!("q4_k"),
        rows!("q5_k"),
        rows!("q6_k"),
        rows!("iq4_nl"),
        rows!("iq4_xs"),
    ];
    ensure!((1..=GEMV_MAX_ROWS).contains(&m), "GEMV of {m} rows");
    let t = match ty {
        GgmlType::Q8_0 => 0,
        GgmlType::F16 => 1,
        GgmlType::F32 => 2,
        GgmlType::Bf16 => 3,
        GgmlType::Q4K => 4,
        GgmlType::Q5K => 5,
        GgmlType::Q6K => 6,
        GgmlType::Iq4Nl => 7,
        GgmlType::Iq4Xs => 8,
        other => anyhow::bail!("no Qwen GGUF GEMV over {other:?}"),
    };
    Ok(NAMES[t][m - 1])
}

/// One dispatch of up to four GEMVs of one weight type and width over the
/// same bfloat16 input: `y_s[i] = w_s x[i]` for the `m` rows of `x` (<= 4 in
/// the base kernels, <= 8 in wide G16, <= 16 in cooperative-matrix BF16),
/// `x_row_stride` elements apart. Each output is bfloat16 or f32 (its
/// tensor's dtype), its rows `y_row_stride` apart (`None`: the set's rows).
/// Dispatches of one dependency level run one after another on this
/// driver, so a level's projections of one type are best one dispatch.
pub fn gemv_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
    x_row_stride: usize,
    y_row_stride: Option<usize>,
) -> Result<()> {
    gemv_sets_inner(ctx, pass, x, sets, m, x_row_stride, y_row_stride, None)
}

/// Whether narrow BF16 sets (`N < 1024`, `total_rows <= 640`, `K >= 512`,
/// `m = 1..=8`) should bypass split-K `qg_cmat_bf16_n16_sk8` and run the
/// zero-SMEM, zero-barrier `qg_g16_gemv_bf16_narrow_m*` kernel instead.
fn prefer_g16_narrow_bf16(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    x_row_stride: usize,
) -> bool {
    if !g16_kernels_enabled()
        || m > GEMV_MAX_ROWS_WIDE
        || ctx.max_workgroup_invocations() < 256
        || !x_row_stride.is_multiple_of(4)
        || !x.binding().1.is_multiple_of(4)
        || sets.is_empty()
    {
        return false;
    }
    let k = sets[0].0.cols;
    if k < 512 || !k.is_multiple_of(32) {
        return false;
    }
    let tasks = k / 32;
    let mut width = 32;
    while width > tasks && width > 1 {
        width /= 2;
    }
    let total_rows: usize = sets.iter().map(|(w, _)| w.rows).sum();
    let split = if total_rows < 1024 * width / 32 && tasks >= 128 { 8 } else { 1 };
    split == 1
        && (32..=640).contains(&total_rows)
        && sets.iter().all(|(w, _)| {
            w.ty == GgmlType::Bf16
                && w.cols == k
                && w.rows < 1024
                && w.t.binding().1.is_multiple_of(4)
        })
}

/// Whether narrow Q8_0 sets (`N < 1024`, `K >= 256 && K % 32 == 0`,
/// `m = 1..=8`, `shaderInt8`) should bypass split-K `qg_cmat_q8_0_n16_sk16/8`
/// and run the zero-SMEM, zero-barrier `qg_g16_gemv_q8_0_r4_i8_m*` kernel instead.
fn prefer_g16_narrow_q8_0(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    x_row_stride: usize,
) -> bool {
    if !ctx.shader_int8()
        || !g16_kernels_enabled()
        || cmat_q8_0_mode() == CmatQ8Mode::All
        || m > GEMV_MAX_ROWS_WIDE
        || ctx.max_workgroup_invocations() < 256
        || !x_row_stride.is_multiple_of(4)
        || !x.binding().1.is_multiple_of(4)
        || sets.is_empty()
    {
        return false;
    }
    let k = sets[0].0.cols;
    if k < 256 || !k.is_multiple_of(32) {
        return false;
    }
    let total_rows: usize = sets.iter().map(|(w, _)| w.rows).sum();
    total_rows >= 16
        && sets.iter().all(|(w, _)| {
            w.ty == GgmlType::Q8_0
                && w.layout == crate::kernels::glm53::QWeightLayout::RowMajor
                && w.cols == k
                && w.rows < 1024
        })
}

/// Workgroup count on the X axis for [`gemv_sets_indirect`].
#[cfg(target_os = "linux")]
pub fn gemv_sets_groups_x(
    ctx: &MetalContext,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
    x_row_stride: usize,
) -> Result<usize> {
    if !prefer_g16_narrow_bf16(ctx, sets, x, m, x_row_stride)
        && let Some((_, rows_per_tg, _)) =
            cmat_bf16_select(ctx, sets, x, m, x_row_stride)
    {
        return Ok(sets.iter().map(|(w, _)| w.rows.div_ceil(rows_per_tg)).sum());
    }
    if cmat_q8_0_auto_allowed(m)
        && !prefer_g16_narrow_q8_0(ctx, sets, x, m, x_row_stride)
        && let Some((_, rows_per_tg, _)) =
            cmat_q8_0_select(ctx, sets, x, m, x_row_stride)
    {
        return Ok(sets.iter().map(|(w, _)| w.rows.div_ceil(rows_per_tg)).sum());
    }
    let w0 = sets[0].0;
    let k = w0.cols;
    let tasks = k / 32;
    let mut width = 32;
    while width > tasks {
        width /= 2;
    }
    let total_rows: usize = sets.iter().map(|(w, _)| w.rows).sum();
    let split = if total_rows < 1024 * width / 32 && tasks >= 128 { 8 } else { 1 };
    let w_aligned4 = sets.iter().all(|(w, _)| w.t.binding().1.is_multiple_of(4));
    let mixed_q8_bf16 = cfg!(target_os = "linux")
        && sets.iter().any(|(w, _)| w.ty == GgmlType::Q8_0)
        && sets.iter().any(|(w, _)| w.ty == GgmlType::Bf16)
        && sets.iter().all(|(w, _)| matches!(w.ty, GgmlType::Q8_0 | GgmlType::Bf16))
        && sets
            .iter()
            .filter(|(w, _)| w.ty == GgmlType::Bf16)
            .all(|(w, _)| w.t.binding().1.is_multiple_of(4));
    let mixed_q8_f32 = cfg!(target_os = "linux")
        && sets.iter().any(|(w, _)| w.ty == GgmlType::Q8_0)
        && sets.iter().any(|(w, _)| w.ty == GgmlType::F32)
        && sets.iter().all(|(w, _)| matches!(w.ty, GgmlType::Q8_0 | GgmlType::F32))
        && sets
            .iter()
            .filter(|(w, _)| w.ty == GgmlType::F32)
            .all(|(w, _)| w.t.binding().1.is_multiple_of(16));
    let sel_ty = if mixed_q8_bf16 || mixed_q8_f32 { GgmlType::Q8_0 } else { w0.ty };
    let r4_q8_ok = sel_ty == GgmlType::Q8_0
        && ctx.shader_int8()
        && !(mixed_q8_bf16 || mixed_q8_f32)
        && total_rows >= 16;
    let k4_i8_ok = g16_k4_i8_eligible(sel_ty, k, ctx.shader_int8(), ctx.matrix_units());
    let g16_sel = if let Some(cm8) = cm8_select(ctx, sets, x, m, x_row_stride) {
        Some(cm8)
    } else if g16_kernels_enabled()
        && (split == 1 || r4_q8_ok || k4_i8_ok)
        && (total_rows >= 32 || r4_q8_ok || k4_i8_ok || m > GEMV_MAX_ROWS)
        && ctx.max_workgroup_invocations() >= 256
        && x_row_stride.is_multiple_of(4)
        && x.binding().1.is_multiple_of(4)
    {
        if mixed_q8_bf16 {
            g16_gemv_mixed_q8_bf16_name(k, m, ctx.shader_int8())
        } else if mixed_q8_f32 {
            g16_gemv_mixed_q8_f32_name(k, m, ctx.shader_int8())
        } else {
            g16_gemv_name(
                sel_ty,
                k,
                m,
                total_rows,
                w_aligned4,
                ctx.shader_int8(),
                ctx.matrix_units(),
                ctx.is_m5_ultra(),
            )
        }
    } else {
        None
    };
    let (rows_per_tg, bf_rows_per_tg) = match g16_sel {
        Some((_, r, tg)) => (r, tg / 32),
        None => {
            let r = if split > 1 { 32 / width } else { 8 * (32 / width) };
            (r, r)
        }
    };
    Ok(sets
        .iter()
        .map(|(w, _)| {
            let rpt = if (mixed_q8_bf16 && w.ty == GgmlType::Bf16)
                || (mixed_q8_f32 && w.ty == GgmlType::F32)
            {
                bf_rows_per_tg
            } else {
                rows_per_tg
            };
            w.rows.div_ceil(rpt)
        })
        .sum())
}

/// [`gemv_sets`] dispatched via a GPU indirect command buffer.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemv_sets_indirect(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
    x_row_stride: usize,
    y_row_stride: Option<usize>,
    indirect: &Tensor,
) -> Result<()> {
    gemv_sets_inner(ctx, pass, x, sets, m, x_row_stride, y_row_stride, Some(indirect))
}

/// Whether the repacked BF16 decode GEMV (`qg_gemv_q8_0_repacked_bf16`)
/// can serve every set in `sets` (`m = 1..=8`, BF16/F32 outputs).
#[cfg(target_os = "linux")]
fn repacked_q8_0_gemv_eligible(
    ctx: &MetalContext,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    x_row_stride: usize,
    y_row_stride: Option<usize>,
) -> bool {
    use crate::kernels::glm53::QWeightLayout;
    if !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 128
        || !(1..=GEMV_MAX_ROWS_WIDE).contains(&m)
        || !x.binding().1.is_multiple_of(4)
        || !x_row_stride.is_multiple_of(4)
        || x_row_stride < sets[0].0.cols
        || u32::try_from(x_row_stride).is_err()
        || u32::try_from(m).is_err()
    {
        return false;
    }
    let k = sets[0].0.cols;
    if k == 0 || !k.is_multiple_of(32) || u32::try_from(k).is_err() {
        return false;
    }
    for &(w, y) in sets {
        if w.layout != QWeightLayout::Q8_0NaxTile16x32
            || w.ty != GgmlType::Q8_0
            || w.cols != k
            || !crate::kernels::glm53::repacked_q8_0_fits_u32(w)
            || !matches!(y.dtype(), DType::BF16 | DType::F32)
        {
            return false;
        }
        let stride = y_row_stride.unwrap_or(w.rows);
        if u32::try_from(stride).is_err() || y.numel() < (m - 1) * stride + w.rows {
            return false;
        }
    }
    true
}

/// Dispatches the repacked BF16 decode GEMV for `sets`; `Ok(false)` when
/// ineligible (callers must not fall through to a raw-Q8_0 kernel).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn dispatch_repacked_q8_0_gemv_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
    x_row_stride: usize,
    y_row_stride: Option<usize>,
) -> Result<bool> {
    if !repacked_q8_0_gemv_eligible(ctx, sets, x, m, x_row_stride, y_row_stride) {
        return Ok(false);
    }
    let k = sets[0].0.cols;
    let mut groups = 0usize;
    let mut bf_mask = 0usize;
    for (s, &(w, y)) in sets.iter().enumerate() {
        if y.dtype() == DType::BF16 {
            bf_mask |= 1 << s;
        }
        groups += w.rows.div_ceil(16);
    }
    let mut bindings = vec![x.binding()];
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x.binding(), |(w, _)| w.t.binding()));
    }
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x.binding(), |(_, y)| y.binding()));
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    let p_k = u32_bytes(k);
    let p_m = u32_bytes(m);
    let p_unused = u32_bytes(0);
    let p_r0 = rows(0);
    let p_r1 = rows(1);
    let p_r2 = rows(2);
    let p_r3 = rows(3);
    let p_xs = u32_bytes(x_row_stride);
    let p_ys = u32_bytes(y_row_stride.unwrap_or(0));
    let p_bf = u32_bytes(bf_mask);
    let params: [&[u8]; 10] =
        [&p_k, &p_m, &p_unused, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs, &p_ys, &p_bf];
    // All three variants share 4 subgroups (128 threads) so every row sums the
    // exact same K-blocks and reduces across the exact same 4 subgroups in the
    // exact same order across m = 1..=8 (bit-for-bit row invariance).
    let kernel_name = match m {
        1 => "qg_gemv_q8_0_repacked_bf16_m1",
        2..=4 => "qg_gemv_q8_0_repacked_bf16_m4",
        _ => "qg_gemv_q8_0_repacked_bf16",
    };
    let pipeline = ctx.pipeline(kernel_name, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &params,
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (128, 1, 1) },
    )?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn gemv_sets_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
    x_row_stride: usize,
    y_row_stride: Option<usize>,
    indirect: Option<&Tensor>,
) -> Result<()> {
    ensure!((1..=4).contains(&sets.len()), "GEMV of {} sets", sets.len());
    ensure!((1..=GEMV_MAX_ROWS_CMAT).contains(&m), "GEMV of {m} rows");
    ensure!(x.dtype() == DType::BF16, "GGUF GEMV input is {:?}", x.dtype());
    let w0 = sets[0].0;
    let k = w0.cols;
    ensure!(k.is_multiple_of(32) && k > 0, "GEMV row of {k} values");
    ensure!(
        x.numel() >= (m - 1) * x_row_stride + k && x_row_stride >= k,
        "GEMV input of {} values for {m} rows of {k} ({x_row_stride} apart)",
        x.numel()
    );
    let y_row_stride = y_row_stride.filter(|&s| s != 0);
    if let Some(ys) = y_row_stride {
        ensure!(u32::try_from(ys).is_ok(), "GEMV y_row_stride {ys} exceeds u32");
    }
    #[cfg(target_os = "linux")]
    if sets.iter().any(|(w, _)| {
        w.layout == crate::kernels::glm53::QWeightLayout::Q8_0NaxTile16x32
    }) {
        ensure!(
            indirect.is_none(),
            "indirect GEMV over repacked Q8_0 weights is unsupported"
        );
        let repacked: Vec<(&QWeight, &Tensor)> = sets
            .iter()
            .copied()
            .filter(|(w, _)| {
                w.layout == crate::kernels::glm53::QWeightLayout::Q8_0NaxTile16x32
            })
            .collect();
        if dispatch_repacked_q8_0_gemv_sets(
            ctx,
            pass,
            x,
            &repacked,
            m,
            x_row_stride,
            y_row_stride,
        )? {
            if repacked.len() == sets.len() {
                return Ok(());
            }
            let rest: Vec<(&QWeight, &Tensor)> = sets
                .iter()
                .copied()
                .filter(|(w, _)| {
                    w.layout != crate::kernels::glm53::QWeightLayout::Q8_0NaxTile16x32
                })
                .collect();
            return gemv_sets_inner(
                ctx,
                pass,
                x,
                &rest,
                m,
                x_row_stride,
                y_row_stride,
                None,
            );
        }
        anyhow::bail!(
            "repacked Q8_0 GEMV unsupported for m={m} k={k} x_row_stride={x_row_stride}"
        );
    }
    if indirect.is_none()
        && cmat_bf16_all_eligible(ctx, sets, x, m, x_row_stride)
        && cmat_bf16_select(ctx, sets, x, m, x_row_stride).is_none()
    {
        for &(w, y) in sets {
            let stride = y_row_stride.unwrap_or(w.rows);
            ensure!(
                y.numel() >= (m - 1) * stride + w.rows,
                "GEMV output of {}",
                y.numel()
            );
            ensure!(
                matches!(y.dtype(), DType::BF16 | DType::F32),
                "GEMV output of {:?}",
                y.dtype()
            );
        }
        // Sets span different per-weight split-K tiers: group by individual
        // variant so every weight keeps the exact same reduction order whether
        // grouped in decode or projected alone in verify.
        let mut dispatched = [false; 4];
        for i in 0..sets.len() {
            if dispatched[i] {
                continue;
            }
            let var = cmat_bf16_variant(sets[i].0.rows);
            let mut batch: Vec<(&QWeight, &Tensor)> = Vec::with_capacity(sets.len());
            for j in i..sets.len() {
                if !dispatched[j] && cmat_bf16_variant(sets[j].0.rows) == var {
                    dispatched[j] = true;
                    batch.push(sets[j]);
                }
            }
            gemv_sets_inner(ctx, pass, x, &batch, m, x_row_stride, y_row_stride, None)?;
        }
        return Ok(());
    }
    if !prefer_g16_narrow_bf16(ctx, sets, x, m, x_row_stride)
        && let Some((name, rows_per_tg, tg_threads)) =
            cmat_bf16_select(ctx, sets, x, m, x_row_stride)
    {
        let mut groups = 0usize;
        let mut bf_mask = 0usize;
        for (s, &(w, y)) in sets.iter().enumerate() {
            let stride = y_row_stride.unwrap_or(w.rows);
            ensure!(
                y.numel() >= (m - 1) * stride + w.rows,
                "GEMV output of {}",
                y.numel()
            );
            match y.dtype() {
                DType::BF16 => bf_mask |= 1 << s,
                DType::F32 => {}
                other => anyhow::bail!("GEMV output of {other:?}"),
            }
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
        let p_k = u32_bytes(k);
        let p_m = u32_bytes(m);
        let p_r0 = rows(0);
        let p_r1 = rows(1);
        let p_r2 = rows(2);
        let p_r3 = rows(3);
        let p_xs = u32_bytes(x_row_stride);
        let p_ys = u32_bytes(y_row_stride.unwrap_or(0));
        let p_bf = u32_bytes(bf_mask);
        let params: [&[u8]; 9] =
            [&p_k, &p_m, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs, &p_ys, &p_bf];
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        #[cfg(target_os = "linux")]
        if let Some(ind) = indirect {
            return pass.dispatch_indirect_at(
                &pipeline,
                &bindings,
                &params,
                ind.binding(),
                (groups, 1, 1),
                (tg_threads, 1, 1),
            );
        }
        let _ = indirect;
        return pass.dispatch_at(
            &pipeline,
            &bindings,
            &params,
            Grid::Threadgroups {
                groups: (groups, 1, 1),
                threadgroup: (tg_threads, 1, 1),
            },
        );
    }
    if cmat_q8_0_auto_allowed(m)
        && !prefer_g16_narrow_q8_0(ctx, sets, x, m, x_row_stride)
    {
        let has_narrow_q8 = sets.iter().any(|(w, _)| w.rows < 1024);
        let has_wide_q8 = sets.iter().any(|(w, _)| w.rows >= 1024);
        if indirect.is_none()
            && has_narrow_q8
            && has_wide_q8
            && y_row_stride.is_none_or(|ys| sets.iter().all(|(w, _)| ys >= w.rows))
            && cmat_q8_0_all_eligible(ctx, sets, x, m, x_row_stride)
        {
            let narrow: Vec<(&QWeight, &Tensor)> =
                sets.iter().copied().filter(|(w, _)| w.rows < 1024).collect();
            if prefer_g16_narrow_q8_0(ctx, &narrow, x, m, x_row_stride) {
                for &(w, y) in sets {
                    let stride = y_row_stride.unwrap_or(w.rows);
                    ensure!(
                        y.numel() >= (m - 1) * stride + w.rows,
                        "GEMV output of {}",
                        y.numel()
                    );
                    ensure!(
                        matches!(y.dtype(), DType::BF16 | DType::F32),
                        "GEMV output of {:?}",
                        y.dtype()
                    );
                }
                let wide: Vec<(&QWeight, &Tensor)> =
                    sets.iter().copied().filter(|(w, _)| w.rows >= 1024).collect();
                gemv_sets_inner(
                    ctx,
                    pass,
                    x,
                    &narrow,
                    m,
                    x_row_stride,
                    y_row_stride,
                    None,
                )?;
                return gemv_sets_inner(
                    ctx,
                    pass,
                    x,
                    &wide,
                    m,
                    x_row_stride,
                    y_row_stride,
                    None,
                );
            }
        }
        if dispatch_cmat_q8_0_sets_inner(
            ctx,
            pass,
            x,
            sets,
            m,
            x_row_stride,
            y_row_stride,
            indirect,
        )? {
            return Ok(());
        }
    }
    // Partition mixed Q8_0 + (BF16|F32) sets when Q8_0 is eligible for NAX
    // and the companion sets can dispatch cleanly on their own (validated up
    // front before encoding either half). Rare m=5..8 F32 shapes with
    // other_split == 8 fall through to the combined G16 mixed kernel below.
    if indirect.is_none()
        && cmat_q8_0_auto_allowed(m)
        && sets.iter().any(|(w, _)| w.ty == GgmlType::Q8_0)
        && sets.iter().any(|(w, _)| w.ty != GgmlType::Q8_0)
        && (sets.iter().all(|(w, _)| matches!(w.ty, GgmlType::Q8_0 | GgmlType::Bf16))
            || sets.iter().all(|(w, _)| matches!(w.ty, GgmlType::Q8_0 | GgmlType::F32)))
        && sets.iter().all(|(w, _)| w.cols == k)
        && y_row_stride.is_none_or(|ys| sets.iter().all(|(w, _)| ys >= w.rows))
    {
        let q8_sets: Vec<(&QWeight, &Tensor)> =
            sets.iter().copied().filter(|(w, _)| w.ty == GgmlType::Q8_0).collect();
        let other_sets: Vec<(&QWeight, &Tensor)> =
            sets.iter().copied().filter(|(w, _)| w.ty != GgmlType::Q8_0).collect();
        if cmat_q8_0_all_eligible(ctx, &q8_sets, x, m, x_row_stride) {
            let other_can_dispatch =
                cmat_bf16_all_eligible(ctx, &other_sets, x, m, x_row_stride)
                    || m <= GEMV_MAX_ROWS
                    || (m <= GEMV_MAX_ROWS_WIDE && {
                        let tasks = k / 32;
                        let mut width = 32;
                        while width > tasks {
                            width /= 2;
                        }
                        let other_rows: usize =
                            other_sets.iter().map(|(w, _)| w.rows).sum();
                        let other_split =
                            if other_rows < 1024 * width / 32 && tasks >= 128 {
                                8
                            } else {
                                1
                            };
                        let other_w_aligned4 = other_sets
                            .iter()
                            .all(|(w, _)| w.t.binding().1.is_multiple_of(4));
                        g16_kernels_enabled()
                            && other_split == 1
                            && ctx.max_workgroup_invocations() >= 256
                            && x_row_stride.is_multiple_of(4)
                            && x.binding().1.is_multiple_of(4)
                            && g16_gemv_name(
                                other_sets[0].0.ty,
                                k,
                                m,
                                other_rows,
                                other_w_aligned4,
                                ctx.shader_int8(),
                                ctx.matrix_units(),
                                ctx.is_m5_ultra(),
                            )
                            .is_some()
                    });
            if other_can_dispatch {
                for &(w, y) in sets {
                    let stride = y_row_stride.unwrap_or(w.rows);
                    ensure!(
                        y.numel() >= (m - 1) * stride + w.rows,
                        "GEMV output of {}",
                        y.numel()
                    );
                    ensure!(
                        matches!(y.dtype(), DType::BF16 | DType::F32),
                        "GEMV output of {:?}",
                        y.dtype()
                    );
                }
                if prefer_g16_narrow_q8_0(ctx, &q8_sets, x, m, x_row_stride) {
                    gemv_sets_inner(
                        ctx,
                        pass,
                        x,
                        &q8_sets,
                        m,
                        x_row_stride,
                        y_row_stride,
                        None,
                    )?;
                } else {
                    let ok = dispatch_cmat_q8_0_sets(
                        ctx,
                        pass,
                        x,
                        &q8_sets,
                        m,
                        x_row_stride,
                        y_row_stride,
                    )?;
                    ensure!(
                        ok,
                        "partitioned mixed cmat Q8_0 batch unexpectedly ineligible"
                    );
                }
                return gemv_sets_inner(
                    ctx,
                    pass,
                    x,
                    &other_sets,
                    m,
                    x_row_stride,
                    y_row_stride,
                    None,
                );
            }
        }
    }
    ensure!((1..=GEMV_MAX_ROWS_WIDE).contains(&m), "GEMV of {m} rows");
    let tasks = k / 32;
    let mut width = 32;
    while width > tasks {
        width /= 2;
    }
    // Few long rows (fewer than 128 threadgroups' worth): the threadgroup's
    // subgroups split their tasks (see the kernel).
    let total_rows: usize = sets.iter().map(|(w, _)| w.rows).sum();
    let split = if total_rows < 1024 * width / 32 && tasks >= 128 { 8 } else { 1 };
    let w_aligned4 = sets.iter().all(|(w, _)| w.t.binding().1.is_multiple_of(4));
    let mixed_q8_bf16 = cfg!(target_os = "linux")
        && sets.iter().any(|(w, _)| w.ty == GgmlType::Q8_0)
        && sets.iter().any(|(w, _)| w.ty == GgmlType::Bf16)
        && sets.iter().all(|(w, _)| matches!(w.ty, GgmlType::Q8_0 | GgmlType::Bf16))
        && sets
            .iter()
            .filter(|(w, _)| w.ty == GgmlType::Bf16)
            .all(|(w, _)| w.t.binding().1.is_multiple_of(4));
    let mixed_q8_f32 = cfg!(target_os = "linux")
        && sets.iter().any(|(w, _)| w.ty == GgmlType::Q8_0)
        && sets.iter().any(|(w, _)| w.ty == GgmlType::F32)
        && sets.iter().all(|(w, _)| matches!(w.ty, GgmlType::Q8_0 | GgmlType::F32))
        && sets
            .iter()
            .filter(|(w, _)| w.ty == GgmlType::F32)
            .all(|(w, _)| w.t.binding().1.is_multiple_of(16));
    let mixed_q8 = mixed_q8_bf16 || mixed_q8_f32;
    let sel_ty = if mixed_q8 { GgmlType::Q8_0 } else { w0.ty };
    let r4_q8_ok =
        sel_ty == GgmlType::Q8_0 && ctx.shader_int8() && !mixed_q8 && total_rows >= 16;
    let k4_i8_ok = g16_k4_i8_eligible(sel_ty, k, ctx.shader_int8(), ctx.matrix_units());
    let g16_sel = if let Some(cm8) = cm8_select(ctx, sets, x, m, x_row_stride) {
        Some(cm8)
    } else if g16_kernels_enabled()
        && (split == 1 || r4_q8_ok || k4_i8_ok)
        && (total_rows >= 32 || r4_q8_ok || k4_i8_ok || m > GEMV_MAX_ROWS)
        && ctx.max_workgroup_invocations() >= 256
        && x_row_stride.is_multiple_of(4)
        && x.binding().1.is_multiple_of(4)
    {
        if mixed_q8_bf16 {
            g16_gemv_mixed_q8_bf16_name(k, m, ctx.shader_int8())
        } else if mixed_q8_f32 {
            g16_gemv_mixed_q8_f32_name(k, m, ctx.shader_int8())
        } else {
            g16_gemv_name(
                sel_ty,
                k,
                m,
                total_rows,
                w_aligned4,
                ctx.shader_int8(),
                ctx.matrix_units(),
                ctx.is_m5_ultra(),
            )
        }
    } else {
        None
    };
    let (g16_name, rows_per_tg, tg_threads) = match g16_sel {
        Some((n, r, tg)) => (Some(n), r, tg),
        None => (None, if split > 1 { 32 / width } else { 8 * (32 / width) }, 256),
    };
    ensure!(
        !mixed_q8 || g16_name.is_some(),
        "mixed Q8_0/BF16/F32 GEMV sets require the G16 Q8_0 kernel"
    );
    let bf_rows_per_tg = tg_threads / 32;
    let mut groups = 0;
    let mut bf_mask = 0usize;
    for (s, &(w, y)) in sets.iter().enumerate() {
        ensure!(
            w.cols == k && (w.ty == w0.ty || mixed_q8),
            "GEMV sets of different types or widths"
        );
        ensure!(w.reduction == w0.reduction, "GEMV sets of different reductions");
        let stride = y_row_stride.unwrap_or(w.rows);
        ensure!(y.numel() >= (m - 1) * stride + w.rows, "GEMV output of {}", y.numel());
        match y.dtype() {
            DType::BF16 => bf_mask |= 1 << s,
            DType::F32 => {}
            other => anyhow::bail!("GEMV output of {other:?}"),
        }
        if (mixed_q8_bf16 && w.ty == GgmlType::Bf16)
            || (mixed_q8_f32 && w.ty == GgmlType::F32)
        {
            bf_mask |= 1 << (8 + s);
            groups += w.rows.div_ceil(bf_rows_per_tg);
        } else {
            groups += w.rows.div_ceil(rows_per_tg);
        }
    }
    let mut bindings = vec![x.binding()];
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x.binding(), |(w, _)| w.t.binding()));
    }
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x.binding(), |(_, y)| y.binding()));
    }
    let row_bytes = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.row_bytes));
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    let name = match g16_name {
        Some(n) => n,
        None => gemv_name(w0.ty, m)?,
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let p_k = u32_bytes(k);
    let p_rb0 = row_bytes(0);
    let p_rb1 = row_bytes(1);
    let p_rb2 = row_bytes(2);
    let p_rb3 = row_bytes(3);
    let p_r0 = rows(0);
    let p_r1 = rows(1);
    let p_r2 = rows(2);
    let p_r3 = rows(3);
    let p_xs = u32_bytes(x_row_stride);
    let p_ys = u32_bytes(y_row_stride.unwrap_or(0));
    let p_bf = u32_bytes(bf_mask);
    let p_sp = u32_bytes(split);
    let params: [&[u8]; 13] = [
        &p_k, &p_rb0, &p_rb1, &p_rb2, &p_rb3, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs, &p_ys,
        &p_bf, &p_sp,
    ];
    #[cfg(target_os = "linux")]
    if let Some(ind) = indirect {
        return pass.dispatch_indirect_at(
            &pipeline,
            &bindings,
            &params,
            ind.binding(),
            (groups, 1, 1),
            (tg_threads, 1, 1),
        );
    }
    let _ = indirect;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &params,
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (tg_threads, 1, 1) },
    )
}

/// `y[i] = w x[i]` for the `m` (<= 4) rows of `x` (rows of `w.cols`), `y`
/// rows of `w.rows`, bfloat16 or f32.
pub fn gemv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    gemv_sets(ctx, pass, x, &[(w, y)], m, w.cols, None)
}

/// `out` = the weight as bfloat16 `[rows, cols]` (each value rounded to
/// nearest even): the staged operand of a prefill GEMM.
pub fn dequant_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    out: &Tensor,
) -> Result<()> {
    ensure!(out.dtype() == DType::BF16, "dequant output is {:?}", out.dtype());
    ensure!(
        w.layout == crate::kernels::glm53::QWeightLayout::RowMajor,
        "dequant_bf16 does not accept repacked weights"
    );
    ensure!(out.numel() >= w.rows * w.cols, "dequant output of {}", out.numel());
    ensure!(w.cols.is_multiple_of(32), "dequant of rows of {}", w.cols);
    let name = match w.ty {
        GgmlType::Q8_0 => "qg_dequant_q8_0",
        GgmlType::F16 => "qg_dequant_f16",
        GgmlType::F32 => "qg_dequant_f32",
        GgmlType::Bf16 => "qg_dequant_bf16",
        GgmlType::Q4K => "qg_dequant_q4_k",
        GgmlType::Q5K => "qg_dequant_q5_k",
        GgmlType::Q6K => "qg_dequant_q6_k",
        GgmlType::Iq4Nl => "qg_dequant_iq4_nl",
        GgmlType::Iq4Xs => "qg_dequant_iq4_xs",
        GgmlType::Q5_1 => "qg_dequant_q5_1",
        other => anyhow::bail!("no GGUF dequant of {other:?}"),
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[w.t.binding(), out.binding()],
        &[&u32_bytes(w.cols), &u32_bytes(w.row_bytes), &u32_bytes(w.rows)],
        Grid::Threads {
            grid: (w.cols / 32, w.rows, 1),
            threadgroup: (32.min(w.cols / 32), 256 / 32.min(w.cols / 32), 1),
        },
    )
}

/// `dst[r][off..off + n] = src[r]` for the `rows` rows of a `[rows, n]`
/// bfloat source into a `[rows, ld]` destination.
#[allow(clippy::too_many_arguments)]
pub fn copy_cols_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    rows: usize,
    n: usize,
    ld: usize,
    off: usize,
) -> Result<()> {
    ensure!(
        src.dtype() == DType::BF16 && dst.dtype() == DType::BF16,
        "column copy dtypes"
    );
    ensure!(
        src.numel() >= rows * n && dst.numel() >= rows * ld && off + n <= ld,
        "column copy"
    );
    let pipeline = ctx.pipeline("qg_copy_cols_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), dst.binding()],
        &[&u32_bytes(n), &u32_bytes(ld), &u32_bytes(off)],
        Grid::Threads { grid: (n, rows, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// `out[r] = table[ids[r]]` for `m` ids: rows of a BF16 or quantized
/// embedding decoded to BF16.
pub fn embed_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QWeight,
    ids: &Tensor,
    out: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(ids.dtype() == DType::U32 && ids.numel() >= m, "embedding ids");
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * table.cols,
        "embedding output"
    );
    if table.ty == GgmlType::Bf16 {
        let pipeline = ctx.pipeline("qg_embed_bf16", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[table.t.binding(), ids.binding(), out.binding()],
            &[&u32_bytes(table.cols), &u32_bytes(table.rows)],
            Grid::Threads { grid: (table.cols, m, 1), threadgroup: (256, 1, 1) },
        );
    }
    ensure!(table.cols.is_multiple_of(32), "embedding width {}", table.cols);
    let name = match table.ty {
        GgmlType::Q8_0 => "qg_embed_q8_0",
        GgmlType::Q6K => "qg_embed_q6_k",
        GgmlType::Q5K => "qg_embed_q5_k",
        GgmlType::Q4K => "qg_embed_q4_k",
        GgmlType::Iq4Nl => "qg_embed_iq4_nl",
        other => anyhow::bail!("embedding of {other:?}"),
    };
    let tasks = table.cols / 32;
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[table.t.binding(), ids.binding(), out.binding()],
        &[&u32_bytes(table.cols), &u32_bytes(table.rows), &u32_bytes(table.row_bytes)],
        Grid::Threads { grid: (tasks, m, 1), threadgroup: (256.min(tasks), 1, 1) },
    )
}

/// [`embed_bf16`] from a table of only the ids below `low` (its first
/// `low` rows) and from `spec` on (the rest): an id between them reads as
/// zeros. The draft head's rows when the full table is paged.
#[allow(clippy::too_many_arguments)]
pub fn embed_narrow_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QWeight,
    low: usize,
    spec: usize,
    ids: &Tensor,
    out: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(low <= table.rows && low <= spec, "narrow table of {} rows", table.rows);
    ensure!(ids.dtype() == DType::U32 && ids.numel() >= m, "embedding ids");
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * table.cols,
        "embedding output"
    );
    if table.ty == GgmlType::Bf16 {
        let pipeline =
            ctx.pipeline("qg_embed_narrow_bf16", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[table.t.binding(), ids.binding(), out.binding()],
            &[
                &u32_bytes(table.cols),
                &u32_bytes(low),
                &u32_bytes(spec),
                &u32_bytes(table.rows),
            ],
            Grid::Threads { grid: (table.cols, m, 1), threadgroup: (256, 1, 1) },
        );
    }
    ensure!(table.cols.is_multiple_of(32), "embedding width {}", table.cols);
    let name = match table.ty {
        GgmlType::Q8_0 => "qg_embed_narrow_q8_0",
        GgmlType::Q6K => "qg_embed_narrow_q6_k",
        GgmlType::Q5K => "qg_embed_narrow_q5_k",
        GgmlType::Q4K => "qg_embed_narrow_q4_k",
        GgmlType::Iq4Nl => "qg_embed_narrow_iq4_nl",
        other => anyhow::bail!("embedding of {other:?}"),
    };
    let tasks = table.cols / 32;
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[table.t.binding(), ids.binding(), out.binding()],
        &[
            &u32_bytes(table.cols),
            &u32_bytes(low),
            &u32_bytes(spec),
            &u32_bytes(table.rows),
            &u32_bytes(table.row_bytes),
        ],
        Grid::Threads { grid: (tasks, m, 1), threadgroup: (256.min(tasks), 1, 1) },
    )
}

/// The draft head's rows for a verify pass's `m` draws into `out`: draw `r`
/// equal to input `r + 1` (an accepted draft) takes row `r + 1` of
/// `staged`, the inputs' rows; any other draw its row of the narrow
/// `table` as [`embed_narrow_bf16`]. `out` must not alias `staged`.
#[allow(clippy::too_many_arguments)]
pub fn embed_draws_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QWeight,
    low: usize,
    spec: usize,
    draws: &Tensor,
    inputs: &Tensor,
    staged: &Tensor,
    out: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(low <= table.rows && low <= spec, "narrow table of {} rows", table.rows);
    ensure!(
        draws.dtype() == DType::U32
            && inputs.dtype() == DType::U32
            && draws.numel() >= m
            && inputs.numel() >= m,
        "draws and inputs"
    );
    ensure!(
        out.dtype() == DType::BF16
            && staged.dtype() == DType::BF16
            && out.numel() >= m * table.cols
            && staged.numel() >= m * table.cols,
        "embedding rows"
    );
    if table.ty == GgmlType::Bf16 {
        let pipeline = ctx.pipeline("qg_embed_draws_bf16", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[
                table.t.binding(),
                draws.binding(),
                out.binding(),
                inputs.binding(),
                staged.binding(),
            ],
            &[
                &u32_bytes(table.cols),
                &u32_bytes(low),
                &u32_bytes(spec),
                &u32_bytes(table.rows),
                &u32_bytes(m),
            ],
            Grid::Threads { grid: (table.cols, m, 1), threadgroup: (256, 1, 1) },
        );
    }
    ensure!(table.cols.is_multiple_of(32), "embedding width {}", table.cols);
    let name = match table.ty {
        GgmlType::Q8_0 => "qg_embed_draws_q8_0",
        GgmlType::Q6K => "qg_embed_draws_q6_k",
        GgmlType::Q5K => "qg_embed_draws_q5_k",
        GgmlType::Q4K => "qg_embed_draws_q4_k",
        GgmlType::Iq4Nl => "qg_embed_draws_iq4_nl",
        other => anyhow::bail!("embedding of {other:?}"),
    };
    let tasks = table.cols / 32;
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            table.t.binding(),
            draws.binding(),
            out.binding(),
            inputs.binding(),
            staged.binding(),
        ],
        &[
            &u32_bytes(table.cols),
            &u32_bytes(low),
            &u32_bytes(spec),
            &u32_bytes(table.rows),
            &u32_bytes(m),
            &u32_bytes(table.row_bytes),
        ],
        Grid::Threads { grid: (tasks, m, 1), threadgroup: (256.min(tasks), 1, 1) },
    )
}

/// Routed experts' gate and up with the SwiGLU: `act[i * used + s] =
/// silu(gate_e x[i]) * up_e x[i]` (both rounded to bfloat16 first, the
/// product too) for the `used` experts `sel[i]` of each of the `m` rows;
/// the stacks hold `ff` rows per expert.
#[allow(clippy::too_many_arguments)]
/// Whether both [`moe_gate_up_slotted`] and [`moe_down_slotted`] run the
/// compile-time slotted `qg_g16_moe_*2_q8_0*_slotted` kernels that look up
/// `slot_of` inline, eliminating the separate `moe_remap_slots` dispatch +
/// barrier without adding any branch to the resident path.
pub fn moe_supports_inline_slot_of(
    gate: &QWeight,
    down: &QWeight,
    ff: usize,
    m: usize,
) -> bool {
    g16_kernels_enabled()
        && !old_moe()
        && gate.cols.is_multiple_of(512)
        && ff == 512
        && (1..=GEMV_MAX_ROWS_WIDE).contains(&m)
        && gate.ty == GgmlType::Q8_0
        && down.ty == GgmlType::Q8_0
}

#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    act: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    moe_gate_up_slotted(ctx, pass, gate, up, ff, x, sel, None, act, m, used)
}

/// Like [`moe_gate_up`], with an optional expert-cache `slot_of` table looked
/// up inline inside the `qg_g16_moe_gate_up2_*` shaders.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_slotted(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    slot_of: Option<&Tensor>,
    act: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    ensure!(
        gate.ty == up.ty && gate.cols == up.cols && gate.rows == up.rows,
        "gate and up experts differ"
    );
    ensure!(gate.rows.is_multiple_of(ff), "expert rows {} of {ff}", gate.rows);
    ensure!(gate.cols.is_multiple_of(32), "expert rows of {}", gate.cols);
    ensure!(x.dtype() == DType::BF16 && x.numel() >= m * gate.cols, "expert input");
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * used, "selection");
    ensure!(
        act.dtype() == DType::BF16 && act.numel() >= m * used * ff,
        "expert activations"
    );
    // Non-matrix-unit IQ gate/up: shared-memory LUTs and 8 lanes/row (64 rows/WG).
    let g16_iq = if use_g16_moe(ctx) && gate.cols.is_multiple_of(256) {
        match gate.ty {
            GgmlType::Iq2Xxs => Some("qg_g16_moe_gate_up_iq2_xxs"),
            GgmlType::Iq1M => Some("qg_g16_moe_gate_up_iq1_m"),
            GgmlType::Iq2Xs => Some("qg_g16_moe_gate_up_iq2_xs"),
            GgmlType::Iq2S => Some("qg_g16_moe_gate_up_iq2_s"),
            GgmlType::Iq1S => Some("qg_g16_moe_gate_up_iq1_s"),
            GgmlType::Iq3Xxs => Some("qg_g16_moe_gate_up_iq3_xxs"),
            GgmlType::Iq3S => Some("qg_g16_moe_gate_up_iq3_s"),
            _ => None,
        }
    } else {
        None
    };
    let (name, rows_per_group, tg_threads, inline_slot) = if let Some(n) = g16_iq {
        (n, 64, 256, false)
    } else if g16_kernels_enabled()
        && gate.cols.is_multiple_of(512)
        && !old_moe()
        && matches!(
            gate.ty,
            GgmlType::Q8_0
                | GgmlType::Iq4Xs
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Bf16
        )
    {
        let slotted = slot_of.is_some() && gate.ty == GgmlType::Q8_0;
        let n = match gate.ty {
            GgmlType::Q8_0 if slotted && ctx.shader_int8() => {
                "qg_g16_moe_gate_up2_q8_0_i8_slotted"
            }
            GgmlType::Q8_0 if slotted => "qg_g16_moe_gate_up2_q8_0_slotted",
            GgmlType::Q8_0 if ctx.shader_int8() => "qg_g16_moe_gate_up2_q8_0_i8",
            GgmlType::Q8_0 => "qg_g16_moe_gate_up2_q8_0",
            GgmlType::Iq4Xs => "qg_g16_moe_gate_up2_iq4_xs",
            GgmlType::Q4K => "qg_g16_moe_gate_up2_q4_k",
            GgmlType::Q5K => "qg_g16_moe_gate_up2_q5_k",
            GgmlType::Bf16 => "qg_g16_moe_gate_up2_bf16",
            _ => unreachable!(),
        };
        (n, 16, 256, slotted)
    } else if g16_kernels_enabled()
        && i8_decode_enabled()
        && gate.ty == GgmlType::Q6K
        && gate.cols.is_multiple_of(512)
        && x.binding().1.is_multiple_of(4)
        && !old_moe()
    {
        ("qg_g16_moe_gate_up2_q6_k", 16, 256, false)
    } else {
        // Rows of 16 x 32 x n values take the two-rows-a-subgroup kernels.
        let pair = gate.cols.is_multiple_of(512) && !old_moe();
        let n = match (gate.ty, pair) {
            (GgmlType::Iq2Xxs, false) => "qg_moe_gate_up_iq2_xxs",
            (GgmlType::Q4K, false) => "qg_moe_gate_up_q4_k",
            (GgmlType::Q8_0, false) => "qg_moe_gate_up_q8_0",
            (GgmlType::Q6K, false) => "qg_moe_gate_up_q6_k",
            (GgmlType::Q5K, false) => "qg_moe_gate_up_q5_k",
            (GgmlType::Iq4Xs, false) => "qg_moe_gate_up_iq4_xs",
            (GgmlType::Iq4Nl, false) => "qg_moe_gate_up_iq4_nl",
            (GgmlType::Iq3Xxs, false) => "qg_moe_gate_up_iq3_xxs",
            (GgmlType::Iq3S, false) => "qg_moe_gate_up_iq3_s",
            (GgmlType::Iq2S, false) => "qg_moe_gate_up_iq2_s",
            (GgmlType::Iq2Xs, false) => "qg_moe_gate_up_iq2_xs",
            (GgmlType::Iq1M, false) => "qg_moe_gate_up_iq1_m",
            (GgmlType::Iq1S, false) => "qg_moe_gate_up_iq1_s",
            (GgmlType::Bf16, false) => "qg_moe_gate_up_bf16",
            (GgmlType::Iq2Xxs, true) => "qg_moe_gate_up2_iq2_xxs",
            (GgmlType::Q4K, true) => "qg_moe_gate_up2_q4_k",
            (GgmlType::Q8_0, true) => "qg_moe_gate_up2_q8_0",
            (GgmlType::Q6K, true) => "qg_moe_gate_up2_q6_k",
            (GgmlType::Q5K, true) => "qg_moe_gate_up2_q5_k",
            (GgmlType::Iq4Xs, true) => "qg_moe_gate_up2_iq4_xs",
            (GgmlType::Iq4Nl, true) => "qg_moe_gate_up2_iq4_nl",
            (GgmlType::Iq3Xxs, true) => "qg_moe_gate_up2_iq3_xxs",
            (GgmlType::Iq3S, true) => "qg_moe_gate_up2_iq3_s",
            (GgmlType::Iq2S, true) => "qg_moe_gate_up2_iq2_s",
            (GgmlType::Iq2Xs, true) => "qg_moe_gate_up2_iq2_xs",
            (GgmlType::Iq1M, true) => "qg_moe_gate_up2_iq1_m",
            (GgmlType::Iq1S, true) => "qg_moe_gate_up2_iq1_s",
            (GgmlType::Bf16, true) => "qg_moe_gate_up2_bf16",
            (other, _) => anyhow::bail!("no Qwen expert gate/up over {other:?}"),
        };
        (n, if pair { 16 } else { 8 }, 256, false)
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let grid = Grid::Threadgroups {
        groups: (ff.div_ceil(rows_per_group), m * used, 1),
        threadgroup: (tg_threads, 1, 1),
    };
    if inline_slot {
        let slot_buf = slot_of.expect("slotted requires slot_of");
        ensure!(slot_buf.dtype() == DType::U32, "slot_of must be U32");
        pass.dispatch_at(
            &pipeline,
            &[
                gate.t.binding(),
                up.t.binding(),
                x.binding(),
                sel.binding(),
                act.binding(),
                slot_buf.binding(),
            ],
            &[
                &u32_bytes(gate.cols),
                &u32_bytes(ff),
                &u32_bytes(gate.row_bytes),
                &u32_bytes(used),
                &u32_bytes(gate.rows / ff),
            ],
            grid,
        )
    } else {
        ensure!(slot_of.is_none(), "inline slot_of unsupported for {name}");
        pass.dispatch_at(
            &pipeline,
            &[
                gate.t.binding(),
                up.t.binding(),
                x.binding(),
                sel.binding(),
                act.binding(),
            ],
            &[
                &u32_bytes(gate.cols),
                &u32_bytes(ff),
                &u32_bytes(gate.row_bytes),
                &u32_bytes(used),
                &u32_bytes(gate.rows / ff),
            ],
            grid,
        )
    }
}

/// Whether [`moe_up_relu2`] has a kernel for experts of `ty`.
pub fn moe_up_relu2_supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Nl
            | GgmlType::Bf16
    )
}

/// Routed experts without a gate (Nemotron-H): `act[i * used + s] =
/// bf16(relu(up_e x_i)^2)` for expert `e = sel[i * used + s]`, each up row
/// rounded to bfloat16 before the activation (as [`moe_gate_up`] rounds its
/// gate and up). Combine with [`moe_down`].
#[allow(clippy::too_many_arguments)]
pub fn moe_up_relu2(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    up: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    act: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    ensure!(ff > 0 && up.rows.is_multiple_of(ff), "expert rows {} of {ff}", up.rows);
    ensure!(up.cols.is_multiple_of(32), "expert rows of {}", up.cols);
    ensure!(x.dtype() == DType::BF16 && x.numel() >= m * up.cols, "expert input");
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * used, "selection");
    ensure!(
        act.dtype() == DType::BF16 && act.numel() >= m * used * ff,
        "expert activations"
    );
    let name = match up.ty {
        GgmlType::Q8_0 => "qg_moe_up_relu2_q8_0",
        GgmlType::Q4K => "qg_moe_up_relu2_q4_k",
        GgmlType::Q5K => "qg_moe_up_relu2_q5_k",
        GgmlType::Q6K => "qg_moe_up_relu2_q6_k",
        GgmlType::Iq4Nl => "qg_moe_up_relu2_iq4_nl",
        GgmlType::Bf16 => "qg_moe_up_relu2_bf16",
        other => anyhow::bail!("no ungated expert up over {other:?}"),
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[up.t.binding(), x.binding(), sel.binding(), act.binding()],
        &[
            &u32_bytes(up.cols),
            &u32_bytes(ff),
            &u32_bytes(up.row_bytes),
            &u32_bytes(used),
            &u32_bytes(up.rows / ff),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(8), m * used, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// `LILY_QG_MOE=old`: the one-row-a-subgroup expert kernels (A/B).
fn old_moe() -> bool {
    qg_old_moe()
}

/// The shared expert a routed combine adds: its output `[m, hidden]`
/// (bfloat16) and its gate logit per row (f32 or bfloat16).
pub struct SharedAdd<'a> {
    pub out: &'a Tensor,
    pub gate: &'a Tensor,
}

/// Optional in-place hyper-connection inject epilogue target: writes
/// `hyper[r, g * H + i] = bf16(hyper[r, g * H + i] + bf16(branch[r, i]) * 2*sigmoid(inj[r, g] / G))`
/// directly in the producer kernel instead of materializing `branch` and
/// launching a separate `hc_inject_bf16` dispatch + barrier.
#[derive(Clone, Copy)]
pub struct HcInjectTarget<'a> {
    pub hyper: &'a Tensor,
    pub inj: &'a Tensor,
    pub g: usize,
}

fn hc_epilogue_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var_os("LILY_HC_FUSE_EPILOGUE").is_none_or(|v| v != "0")
    })
}

/// Routed experts' down projections combined: `out[i] = sum_s scores[i *
/// used + s] * bf16(down_{sel[i][s]} act[i * used + s]) (+ sigmoid(gate[i])
/// * shared[i])`, rounded to bfloat16. Each slot has `ff` activations; the
/// down rows may be longer (ds4 pads its Q2_K rows from 640 to 768 values
/// with zeros): only their first `ff` values are read.
#[allow(clippy::too_many_arguments)]
pub fn moe_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    act: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: Option<SharedAdd<'_>>,
    out: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    moe_down_slotted(
        ctx, pass, down, ff, hidden, act, sel, None, scores, shared, out, m, used,
    )
}

/// Like [`moe_down`], with an optional expert-cache `slot_of` table looked up
/// inline inside the `qg_g16_moe_down2_*` shaders.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_slotted(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    act: &Tensor,
    sel: &Tensor,
    slot_of: Option<&Tensor>,
    scores: &Tensor,
    shared: Option<SharedAdd<'_>>,
    out: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    ensure!(down.rows.is_multiple_of(hidden), "down rows {} of {hidden}", down.rows);
    ensure!(
        ff.is_multiple_of(32) && ff <= down.cols,
        "down rows of {} for {ff} activations",
        down.cols
    );
    ensure!(act.dtype() == DType::BF16 && act.numel() >= m * used * ff, "down input");
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * used, "selection");
    ensure!(scores.dtype() == DType::F32 && scores.numel() >= m * used, "scores");
    ensure!(out.dtype() == DType::BF16 && out.numel() >= m * hidden, "down output");
    // 640 activations (Qwen3.8): three slots a round where down3 exists.
    // 512 activations (Qwen4-35B-A3B): two slots a round (16 lanes each,
    // zero idle lanes) for every down type.
    // Non-matrix-unit IQ down/combine: shared-memory LUTs, 2 output rows/subgroup
    // (16 rows/WG), and 4 slots/round (8 lanes/slot) for F a multiple of 256.
    let (name, packed, rows_per_group, tg_threads, inline_slot) = if use_g16_moe(ctx)
        && ff.is_multiple_of(256)
        && m <= 4
        && matches!(
            down.ty,
            GgmlType::Iq2Xxs
                | GgmlType::Iq2Xs
                | GgmlType::Iq2S
                | GgmlType::Iq3Xxs
                | GgmlType::Iq3S
        ) {
        let n = match down.ty {
            GgmlType::Iq2Xxs => "qg_g16_moe_down_iq2_xxs",
            GgmlType::Iq2Xs => "qg_g16_moe_down_iq2_xs",
            GgmlType::Iq2S => "qg_g16_moe_down_iq2_s",
            GgmlType::Iq3Xxs => "qg_g16_moe_down_iq3_xxs",
            GgmlType::Iq3S => "qg_g16_moe_down_iq3_s",
            _ => unreachable!(),
        };
        (n, true, 16, 256, false)
    } else if ff == 640
        && m <= 4
        && !old_moe()
        && matches!(down.ty, GgmlType::Q2K | GgmlType::Mxfp4 | GgmlType::Q8_0)
    {
        let (n, rpt) = match down.ty {
            GgmlType::Q2K => ("qg_moe_down3_q2_k", 16),
            GgmlType::Mxfp4 => ("qg_moe_down3_mxfp4", 8),
            GgmlType::Q8_0 => ("qg_moe_down3_q8_0", 8),
            _ => unreachable!(),
        };
        (n, true, rpt, 256, false)
    } else if g16_kernels_enabled()
        && ff == 512
        && (1..=MOE_DOWN2_MAX_ROWS).contains(&m)
        && m.checked_mul(used).is_some_and(|n| u32::try_from(n).is_ok())
        && !old_moe()
        && matches!(
            down.ty,
            GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Iq4Xs
                | GgmlType::Bf16
        )
    {
        let slotted = slot_of.is_some() && down.ty == GgmlType::Q8_0;
        let n = match down.ty {
            GgmlType::Q8_0 if slotted && ctx.shader_int8() => {
                "qg_g16_moe_down2_q8_0_i8_slotted"
            }
            GgmlType::Q8_0 if slotted => "qg_g16_moe_down2_q8_0_slotted",
            GgmlType::Q8_0 if ctx.shader_int8() => "qg_g16_moe_down2_q8_0_i8",
            GgmlType::Q8_0 => "qg_g16_moe_down2_q8_0",
            GgmlType::Q4K => "qg_g16_moe_down2_q4_k",
            GgmlType::Q5K => "qg_g16_moe_down2_q5_k",
            GgmlType::Iq4Xs => "qg_g16_moe_down2_iq4_xs",
            GgmlType::Bf16 => "qg_g16_moe_down2_bf16",
            _ => unreachable!(),
        };
        (n, false, 16, 256, slotted)
    } else if g16_kernels_enabled()
        && i8_decode_enabled()
        && ff == 512
        && (1..=MOE_DOWN2_MAX_ROWS).contains(&m)
        && m.checked_mul(used).is_some_and(|n| u32::try_from(n).is_ok())
        && act.binding().1.is_multiple_of(4)
        && !old_moe()
        && down.ty == GgmlType::Q6K
    {
        ("qg_g16_moe_down2_q6_k", false, 8, 256, false)
    } else if ff == 512 && m <= 4 && !old_moe() {
        let n = match down.ty {
            GgmlType::Q2K => "qg_moe_down2_q2_k",
            GgmlType::Mxfp4 => "qg_moe_down2_mxfp4",
            GgmlType::Q8_0 => "qg_moe_down2_q8_0",
            GgmlType::Q6K => "qg_moe_down2_q6_k",
            GgmlType::Q5K => "qg_moe_down2_q5_k",
            GgmlType::Q4K => "qg_moe_down2_q4_k",
            GgmlType::Iq4Xs => "qg_moe_down2_iq4_xs",
            GgmlType::Iq4Nl => "qg_moe_down2_iq4_nl",
            GgmlType::Iq3Xxs => "qg_moe_down2_iq3_xxs",
            GgmlType::Iq3S => "qg_moe_down2_iq3_s",
            GgmlType::Iq2S => "qg_moe_down2_iq2_s",
            GgmlType::Iq2Xs => "qg_moe_down2_iq2_xs",
            GgmlType::Iq2Xxs => "qg_moe_down2_iq2_xxs",
            GgmlType::Bf16 => "qg_moe_down2_bf16",
            other => anyhow::bail!("no Qwen expert down over {other:?}"),
        };
        (n, true, 8, 256, false)
    } else {
        let n = match down.ty {
            GgmlType::Q2K => "qg_moe_down_q2_k",
            GgmlType::Mxfp4 => "qg_moe_down_mxfp4",
            GgmlType::Q8_0 => "qg_moe_down_q8_0",
            GgmlType::Q6K => "qg_moe_down_q6_k",
            GgmlType::Q5K => "qg_moe_down_q5_k",
            GgmlType::Q4K => "qg_moe_down_q4_k",
            GgmlType::Iq4Xs => "qg_moe_down_iq4_xs",
            GgmlType::Iq4Nl => "qg_moe_down_iq4_nl",
            GgmlType::Iq3Xxs => "qg_moe_down_iq3_xxs",
            GgmlType::Iq3S => "qg_moe_down_iq3_s",
            GgmlType::Iq2S => "qg_moe_down_iq2_s",
            GgmlType::Iq2Xs => "qg_moe_down_iq2_xs",
            GgmlType::Iq2Xxs => "qg_moe_down_iq2_xxs",
            GgmlType::Bf16 => "qg_moe_down_bf16",
            other => anyhow::bail!("no Qwen expert down over {other:?}"),
        };
        (n, false, 8, 256, false)
    };
    let mut flags = 0usize;
    let (sh_out, sh_gate) = match &shared {
        Some(s) => {
            ensure!(
                s.out.dtype() == DType::BF16 && s.out.numel() >= m * hidden,
                "shared expert output"
            );
            ensure!(s.gate.numel() >= m, "shared expert gate");
            flags |= 1;
            match s.gate.dtype() {
                DType::BF16 => flags |= 2,
                DType::F32 => {}
                other => anyhow::bail!("shared expert gate of {other:?}"),
            }
            (s.out, s.gate)
        }
        None => (out, scores),
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let grid = Grid::Threadgroups {
        groups: (hidden.div_ceil(rows_per_group), if packed { 1 } else { m }, 1),
        threadgroup: (tg_threads, 1, 1),
    };
    if inline_slot {
        let slot_buf = slot_of.expect("slotted requires slot_of");
        ensure!(slot_buf.dtype() == DType::U32, "slot_of must be U32");
        pass.dispatch_at(
            &pipeline,
            &[
                down.t.binding(),
                act.binding(),
                sel.binding(),
                scores.binding(),
                sh_out.binding(),
                sh_gate.binding(),
                out.binding(),
                slot_buf.binding(),
            ],
            &[
                &u32_bytes(ff),
                &u32_bytes(hidden),
                &u32_bytes(down.row_bytes),
                &u32_bytes(used),
                &u32_bytes(flags),
                &u32_bytes(down.rows / hidden),
                &u32_bytes(m),
            ],
            grid,
        )
    } else {
        ensure!(slot_of.is_none(), "inline slot_of unsupported for {name}");
        pass.dispatch_at(
            &pipeline,
            &[
                down.t.binding(),
                act.binding(),
                sel.binding(),
                scores.binding(),
                sh_out.binding(),
                sh_gate.binding(),
                out.binding(),
            ],
            &[
                &u32_bytes(ff),
                &u32_bytes(hidden),
                &u32_bytes(down.row_bytes),
                &u32_bytes(used),
                &u32_bytes(flags),
                &u32_bytes(down.rows / hidden),
                &u32_bytes(m),
            ],
            grid,
        )
    }
}

/// Whether [`moe_down_hc_inject`] can fuse `hc_inject_bf16` directly into
/// `qg_g16_moe_down2_q6_k_hc_inject`.
#[cfg(target_os = "linux")]
pub fn moe_down_hc_inject_supported(
    down: &QWeight,
    ff: usize,
    act: &Tensor,
    m: usize,
    g: usize,
) -> bool {
    hc_epilogue_enabled()
        && g16_kernels_enabled()
        && i8_decode_enabled()
        && down.ty == GgmlType::Q6K
        && ff == 512
        && (1..=MOE_DOWN2_MAX_ROWS).contains(&m)
        && (1..=32).contains(&g)
        && act.binding().1.is_multiple_of(4)
        && !old_moe()
}

/// [`moe_down`] with a fused in-place hyper-connection inject epilogue
/// (`qg_g16_moe_down2_q6_k_hc_inject`): updates `hc.hyper` directly.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_down_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    act: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: Option<SharedAdd<'_>>,
    hc: HcInjectTarget<'_>,
    m: usize,
    used: usize,
) -> Result<()> {
    ensure!(
        moe_down_hc_inject_supported(down, ff, act, m, hc.g),
        "moe_down_hc_inject unsupported shape"
    );
    ensure!(
        m.checked_mul(used).is_some_and(|n| u32::try_from(n).is_ok()),
        "moe_down_hc_inject m * used overflows u32"
    );
    ensure!(down.rows.is_multiple_of(hidden), "down rows {} of {hidden}", down.rows);
    ensure!(ff <= down.cols, "down rows of {} for {ff} activations", down.cols);
    ensure!(act.dtype() == DType::BF16 && act.numel() >= m * used * ff, "down input");
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * used, "selection");
    ensure!(scores.dtype() == DType::F32 && scores.numel() >= m * used, "scores");
    ensure!(
        hc.hyper.dtype() == DType::BF16 && hc.hyper.numel() >= m * hc.g * hidden,
        "hc inject hyper"
    );
    ensure!(
        hc.inj.dtype() == DType::BF16 && hc.inj.numel() >= m * hc.g,
        "hc inject logits"
    );
    let mut flags = 0usize;
    let (sh_out, sh_gate) = match &shared {
        Some(s) => {
            ensure!(
                s.out.dtype() == DType::BF16 && s.out.numel() >= m * hidden,
                "shared expert output"
            );
            ensure!(s.gate.numel() >= m, "shared expert gate");
            flags |= 1;
            match s.gate.dtype() {
                DType::BF16 => flags |= 2,
                DType::F32 => {}
                other => anyhow::bail!("shared expert gate of {other:?}"),
            }
            (s.out, s.gate)
        }
        None => (hc.hyper, scores),
    };
    let pipeline =
        ctx.pipeline("qg_g16_moe_down2_q6_k_hc_inject", SOURCE, MslVersion::V3_1)?;
    let inv_g = 1.0f32 / hc.g as f32;
    pass.dispatch_at(
        &pipeline,
        &[
            down.t.binding(),
            act.binding(),
            sel.binding(),
            scores.binding(),
            sh_out.binding(),
            sh_gate.binding(),
            hc.hyper.binding(),
            hc.inj.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(hidden),
            &u32_bytes(down.row_bytes),
            &u32_bytes(used),
            &u32_bytes(flags),
            &u32_bytes(down.rows / hidden),
            &u32_bytes(m),
            &u32_bytes(hc.g),
            &inv_g.to_le_bytes(),
        ],
        Grid::Threadgroups {
            groups: (hidden.div_ceil(8), m, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Scratch of [`moe_grouped`] for runs of up to `pairs` (row, slot) pairs.
#[derive(Clone)]
pub struct MoeGroupScratch {
    pub pairs: Tensor,
    pub tiles: Tensor,
    pub tile_count: Tensor,
    /// `[pairs][down_cols]` bfloat activations; the columns past the
    /// experts' `ff` stay zero (the padding the down rows' tail multiplies).
    pub act: Tensor,
    /// `[pairs][hidden]` bfloat down outputs.
    pub down: Tensor,
    capacity: usize,
    down_cols: usize,
}

impl MoeGroupScratch {
    pub fn new(
        ctx: &MetalContext,
        pairs: usize,
        experts: usize,
        down_cols: usize,
        hidden: usize,
    ) -> Result<Self> {
        let max_tiles = (pairs.div_ceil(32) + experts).max(pairs.min(64));
        Ok(Self {
            pairs: Tensor::zeros(ctx, &[pairs], DType::U32)?,
            tiles: Tensor::zeros(ctx, &[3 * max_tiles], DType::U32)?,
            tile_count: Tensor::zeros(ctx, &[1], DType::U32)?,
            act: Tensor::zeros(ctx, &[pairs * down_cols], DType::BF16)?,
            down: Tensor::zeros(ctx, &[pairs * hidden], DType::BF16)?,
            capacity: pairs,
            down_cols,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn down_cols(&self) -> usize {
        self.down_cols
    }
}

fn grouped_gate_up_name(ty: GgmlType, r128: bool) -> Option<&'static str> {
    Some(match (ty, r128) {
        (GgmlType::Iq2Xxs, false) => "qg_gemm_moe_gate_up_iq2_xxs",
        (GgmlType::Q8_0, false) => "qg_gemm_moe_gate_up_q8_0",
        (GgmlType::Q6K, false) => "qg_gemm_moe_gate_up_q6_k",
        (GgmlType::Q5K, false) => "qg_gemm_moe_gate_up_q5_k",
        (GgmlType::Q4K, false) => "qg_gemm_moe_gate_up_q4_k",
        (GgmlType::Iq4Xs, false) => "qg_gemm_moe_gate_up_iq4_xs",
        (GgmlType::Iq4Nl, false) => "qg_gemm_moe_gate_up_iq4_nl",
        (GgmlType::Iq3Xxs, false) => "qg_gemm_moe_gate_up_iq3_xxs",
        (GgmlType::Iq2S, false) => "qg_gemm_moe_gate_up_iq2_s",
        (GgmlType::Iq2Xs, false) => "qg_gemm_moe_gate_up_iq2_xs",
        (GgmlType::Iq1M, false) => "qg_gemm_moe_gate_up_iq1_m",
        (GgmlType::Iq1S, false) => "qg_gemm_moe_gate_up_iq1_s",
        (GgmlType::Bf16, false) => "qg_gemm_moe_gate_up_bf16",
        (GgmlType::Iq2Xxs, true) => "qg_gemm_moe_gate_up_iq2_xxs_r128",
        (GgmlType::Q8_0, true) => "qg_gemm_moe_gate_up_q8_0_r128",
        (GgmlType::Q6K, true) => "qg_gemm_moe_gate_up_q6_k_r128",
        (GgmlType::Q5K, true) => "qg_gemm_moe_gate_up_q5_k_r128",
        (GgmlType::Q4K, true) => "qg_gemm_moe_gate_up_q4_k_r128",
        (GgmlType::Iq4Xs, true) => "qg_gemm_moe_gate_up_iq4_xs_r128",
        (GgmlType::Iq4Nl, true) => "qg_gemm_moe_gate_up_iq4_nl_r128",
        (GgmlType::Iq3Xxs, true) => "qg_gemm_moe_gate_up_iq3_xxs_r128",
        (GgmlType::Iq2S, true) => "qg_gemm_moe_gate_up_iq2_s_r128",
        (GgmlType::Iq2Xs, true) => "qg_gemm_moe_gate_up_iq2_xs_r128",
        (GgmlType::Iq1M, true) => "qg_gemm_moe_gate_up_iq1_m_r128",
        (GgmlType::Iq1S, true) => "qg_gemm_moe_gate_up_iq1_s_r128",
        (GgmlType::Bf16, true) => "qg_gemm_moe_gate_up_bf16_r128",
        _ => return None,
    })
}

fn grouped_down_name(ty: GgmlType, r128: bool) -> Option<&'static str> {
    Some(match (ty, r128) {
        (GgmlType::Q2K, false) => "qg_gemm_moe_down_q2_k",
        (GgmlType::Q8_0, false) => "qg_gemm_moe_down_q8_0",
        (GgmlType::Q6K, false) => "qg_gemm_moe_down_q6_k",
        (GgmlType::Q5K, false) => "qg_gemm_moe_down_q5_k",
        (GgmlType::Q4K, false) => "qg_gemm_moe_down_q4_k",
        (GgmlType::Iq4Xs, false) => "qg_gemm_moe_down_iq4_xs",
        (GgmlType::Iq4Nl, false) => "qg_gemm_moe_down_iq4_nl",
        (GgmlType::Iq3Xxs, false) => "qg_gemm_moe_down_iq3_xxs",
        (GgmlType::Iq2S, false) => "qg_gemm_moe_down_iq2_s",
        (GgmlType::Iq2Xs, false) => "qg_gemm_moe_down_iq2_xs",
        (GgmlType::Iq2Xxs, false) => "qg_gemm_moe_down_iq2_xxs",
        (GgmlType::Mxfp4, false) => "qg_gemm_moe_down_mxfp4",
        (GgmlType::Bf16, false) => "qg_gemm_moe_down_bf16",
        (GgmlType::Q2K, true) => "qg_gemm_moe_down_q2_k_r128",
        (GgmlType::Q8_0, true) => "qg_gemm_moe_down_q8_0_r128",
        (GgmlType::Q6K, true) => "qg_gemm_moe_down_q6_k_r128",
        (GgmlType::Q5K, true) => "qg_gemm_moe_down_q5_k_r128",
        (GgmlType::Q4K, true) => "qg_gemm_moe_down_q4_k_r128",
        (GgmlType::Iq4Xs, true) => "qg_gemm_moe_down_iq4_xs_r128",
        (GgmlType::Iq4Nl, true) => "qg_gemm_moe_down_iq4_nl_r128",
        (GgmlType::Iq3Xxs, true) => "qg_gemm_moe_down_iq3_xxs_r128",
        (GgmlType::Iq2S, true) => "qg_gemm_moe_down_iq2_s_r128",
        (GgmlType::Iq2Xs, true) => "qg_gemm_moe_down_iq2_xs_r128",
        (GgmlType::Iq2Xxs, true) => "qg_gemm_moe_down_iq2_xxs_r128",
        (GgmlType::Mxfp4, true) => "qg_gemm_moe_down_mxfp4_r128",
        (GgmlType::Bf16, true) => "qg_gemm_moe_down_bf16_r128",
        _ => return None,
    })
}

/// Whether [`moe_grouped`] has matrix-unit kernels for `(gate, down)`.
pub fn moe_grouped_supports(gate: GgmlType, down: GgmlType) -> bool {
    grouped_gate_up_name(gate, false).is_some()
        && grouped_down_name(down, false).is_some()
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_group(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sel: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    pairs: usize,
    experts: usize,
    n_slots: usize,
    cap: usize,
    max_wg: usize,
    parallel_scatter: bool,
) -> Result<usize> {
    GroupTiles { pairs: &sc.pairs, tiles: &sc.tiles, tile_count: &sc.tile_count }
        .dispatch(
            ctx,
            pass,
            sel,
            slot_of.map(|table| (table, n_slots)),
            pairs,
            experts,
            cap,
            Grouping::Adaptive { max_wg, parallel_scatter },
        )
}

/// Validates shared grouped MoE weight dimensions and returns the number of
/// expert slots present in the stacks (`gate`, `up`, `down`).
fn validate_grouped_weights(
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    experts: usize,
    slot_of: Option<&Tensor>,
) -> Result<usize> {
    ensure!(
        gate.ty == up.ty && gate.cols == up.cols && gate.row_bytes == up.row_bytes,
        "grouped Qwen gate ({:?}, {} cols, {} B/row) and up ({:?}, {} cols, {} B/row) differ",
        gate.ty,
        gate.cols,
        gate.row_bytes,
        up.ty,
        up.cols,
        up.row_bytes,
    );
    validate_grouped_expert_rows(
        gate.rows,
        up.rows,
        down.rows,
        ff,
        hidden,
        experts,
        slot_of.is_some(),
    )
}

/// Routed experts over a run of `m` rows grouped by expert, on the matrix
/// units (`vulkan/qwen_gguf_gemm.comp`, GLM's grouped GEMMs): the same
/// output as [`moe_gate_up`] then [`moe_down`] with the shared expert,
/// up to the operands' rounding to bfloat. When `slot_of` is `Some`, tiles
/// map expert ids `0..experts` through `slot_of[e]` into an expert-cache slab.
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
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    let (pairs, n_slots, r128) = validate_moe_grouped_routed(
        gate, up, down, ff, hidden, x, sel, sc, slot_of, m, used, experts, true,
    )?;
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * hidden,
        "grouped MoE output"
    );
    let tile_rows = if r128 { 128 } else { 64 };
    let max_tiles = dispatch_moe_group(
        ctx, pass, sel, sc, slot_of, pairs, experts, n_slots, tile_rows, 1024, true,
    )?;
    pass.memory_barrier()?;
    dispatch_moe_grouped_gate_up(
        ctx, pass, gate, up, down, ff, x, sc, used, max_tiles, r128,
    )?;
    pass.memory_barrier()?;
    dispatch_moe_grouped_down(ctx, pass, down, hidden, sc, max_tiles, r128)?;
    pass.memory_barrier()?;
    moe_combine(ctx, pass, sc, scores, shared, out, m, used, hidden)
}

fn grouped_up_relu2_name(ty: GgmlType, r128: bool) -> Option<&'static str> {
    Some(match (ty, r128) {
        (GgmlType::Q8_0, false) => "qg_gemm_moe_up_relu2_q8_0",
        (GgmlType::Q6K, false) => "qg_gemm_moe_up_relu2_q6_k",
        (GgmlType::Q5K, false) => "qg_gemm_moe_up_relu2_q5_k",
        (GgmlType::Q4K, false) => "qg_gemm_moe_up_relu2_q4_k",
        (GgmlType::Iq4Nl, false) => "qg_gemm_moe_up_relu2_iq4_nl",
        (GgmlType::Bf16, false) => "qg_gemm_moe_up_relu2_bf16",
        (GgmlType::Q8_0, true) => "qg_gemm_moe_up_relu2_q8_0_r128",
        (GgmlType::Q6K, true) => "qg_gemm_moe_up_relu2_q6_k_r128",
        (GgmlType::Q5K, true) => "qg_gemm_moe_up_relu2_q5_k_r128",
        (GgmlType::Q4K, true) => "qg_gemm_moe_up_relu2_q4_k_r128",
        (GgmlType::Iq4Nl, true) => "qg_gemm_moe_up_relu2_iq4_nl_r128",
        (GgmlType::Bf16, true) => "qg_gemm_moe_up_relu2_bf16_r128",
        _ => return None,
    })
}

/// Whether [`moe_grouped_relu2`] has matrix-unit kernels for `(up, down)`.
pub fn moe_grouped_relu2_supports(up: GgmlType, down: GgmlType) -> bool {
    grouped_up_relu2_name(up, false).is_some()
        && grouped_down_name(down, false).is_some()
}

/// Routed experts without a gate (Nemotron-H) over a run of `m` rows grouped
/// by expert, on the matrix units: the output of [`moe_up_relu2`] then
/// [`moe_down`] with the shared expert, up to the operands' rounding to
/// bfloat. Each expert's weights are read once per 64 (or 128) of its rows
/// instead of once per (row, slot), which is what makes prefill fast. `ff`
/// must be a multiple of 64: the up tiles write 64 activation columns at a
/// time and the down GEMM reads `down.cols` of them, so no column past `ff`
/// may be written.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_relu2(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    ensure!(
        moe_grouped_relu2_supports(up.ty, down.ty),
        "no grouped ungated expert kernels for up {:?} and down {:?}",
        up.ty,
        down.ty
    );
    ensure!(ff.is_multiple_of(64), "grouped ungated experts of {ff} rows");
    let (pairs, n_slots, r128) = validate_moe_grouped_routed(
        up, up, down, ff, hidden, x, sel, sc, None, m, used, experts, false,
    )?;
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * hidden,
        "grouped MoE output"
    );
    let tile_rows = if r128 { 128 } else { 64 };
    let max_tiles = dispatch_moe_group(
        ctx, pass, sel, sc, None, pairs, experts, n_slots, tile_rows, 1024, true,
    )?;
    pass.memory_barrier()?;
    let name = grouped_up_relu2_name(up.ty, r128)
        .ok_or_else(|| anyhow::anyhow!("no grouped ungated up over {:?}", up.ty))?;
    let up_k = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &up_k,
        &[
            x.binding(),
            up.t.binding(),
            sc.act.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(up.cols),
            &u32_bytes(up.row_bytes),
            &u32_bytes(used),
            &u32_bytes(up.cols),
            &u32_bytes(down.cols),
        ],
        Grid::Threadgroups {
            groups: (ff / 64, max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    dispatch_moe_grouped_down(ctx, pass, down, hidden, sc, max_tiles, r128)?;
    pass.memory_barrier()?;
    moe_combine(ctx, pass, sc, scores, shared, out, m, used, hidden)
}

#[allow(clippy::too_many_arguments)]
fn validate_moe_grouped_routed(
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
    check_bf16_support: bool,
) -> Result<(usize, usize, bool)> {
    ensure!(m > 0 && used > 0, "grouped MoE needs m > 0 and used > 0");
    ensure!(
        gate.ty == up.ty,
        "grouped Qwen gate ({:?}) and up ({:?}) differ",
        gate.ty,
        up.ty
    );
    ensure!(
        !check_bf16_support || moe_grouped_supports(gate.ty, down.ty),
        "no grouped Qwen expert kernels for gate/up {:?} and down {:?}",
        gate.ty,
        down.ty
    );
    let pairs = m * used;
    ensure!(pairs <= sc.capacity, "grouped MoE scratch for {} pairs", sc.capacity);
    ensure!(experts > 0 && experts <= 512, "grouping of {experts} experts");
    ensure!(
        gate.cols.is_multiple_of(64)
            && down.cols.is_multiple_of(64)
            && ff.is_multiple_of(32)
            && hidden.is_multiple_of(64)
            && ff > 0
            && hidden > 0
            && ff <= down.cols,
        "grouped expert GEMMs of {ff} x {} and {hidden} x {}",
        gate.cols,
        down.cols
    );
    let n_slots =
        validate_grouped_weights(gate, up, down, ff, hidden, experts, slot_of)?;
    ensure!(
        x.dtype() == DType::BF16 && x.numel() >= m * gate.cols,
        "grouped MoE input"
    );
    ensure!(
        sel.dtype() == DType::U32 && sel.numel() >= pairs,
        "grouped MoE expert indices"
    );
    ensure!(
        down.cols == sc.down_cols && sc.act.numel() >= pairs * down.cols,
        "grouped MoE activations: down.cols {} != scratch down_cols {}",
        down.cols,
        sc.down_cols
    );
    ensure!(
        sc.down.numel() >= pairs * hidden,
        "grouped MoE down scratch of {} < {} pairs x {hidden}",
        sc.down.numel(),
        pairs
    );
    // Tiles of up to 128 rows once an expert averages 48 pairs or more
    // (GLM's rule; the sums are the same either way).
    let r128 = select_r128_tile(pairs, experts, None);
    Ok((pairs, n_slots, r128))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_grouped_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    x: &Tensor,
    sc: &MoeGroupScratch,
    used: usize,
    max_tiles: usize,
    r128: bool,
) -> Result<()> {
    let gu_name = grouped_gate_up_name(gate.ty, r128)
        .ok_or_else(|| anyhow::anyhow!("no grouped Qwen gate/up over {:?}", gate.ty))?;
    let gate_up = ctx.pipeline(gu_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &gate_up,
        &[
            x.binding(),
            gate.t.binding(),
            sc.act.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            up.t.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(gate.cols),
            &u32_bytes(gate.row_bytes),
            &u32_bytes(used),
            &u32_bytes(gate.cols),
            &u32_bytes(down.cols),
        ],
        Grid::Threadgroups {
            groups: (ff / 32, max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_grouped_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    sc: &MoeGroupScratch,
    max_tiles: usize,
    r128: bool,
) -> Result<()> {
    let down_name = grouped_down_name(down.ty, r128)
        .ok_or_else(|| anyhow::anyhow!("no grouped Qwen down over {:?}", down.ty))?;
    let down_k = ctx.pipeline(down_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &down_k,
        &[
            sc.act.binding(),
            down.t.binding(),
            sc.down.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(down.cols),
            &u32_bytes(down.row_bytes),
            &u32_bytes(1),
            &u32_bytes(down.cols),
            &u32_bytes(hidden),
        ],
        Grid::Threadgroups {
            groups: (hidden / 64, max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Matrix-unit (`ctx.matrix_units()`) grouped MoE routed pass with stage
/// callbacks between grouping, gate_up, and down so an in-flight ANE shared
/// expert can overlap and step sub-chunks concurrently on M5-class GPUs.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_routed_with_steps<'a>(
    ctx: &'a MetalContext,
    mut pass: ComputePass<'a>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
    mut on_stage: impl FnMut(ComputePass<'a>) -> Result<ComputePass<'a>>,
) -> Result<ComputePass<'a>> {
    let (pairs, n_slots, r128) = validate_moe_grouped_routed(
        gate, up, down, ff, hidden, x, sel, sc, slot_of, m, used, experts, true,
    )?;
    let tile_rows = if r128 { 128 } else { 64 };
    let max_tiles = dispatch_moe_group(
        ctx, &pass, sel, sc, slot_of, pairs, experts, n_slots, tile_rows, 1024, true,
    )?;
    pass.memory_barrier()?;
    pass = on_stage(pass)?;
    dispatch_moe_grouped_gate_up(
        ctx, &pass, gate, up, down, ff, x, sc, used, max_tiles, r128,
    )?;
    pass.memory_barrier()?;
    pass = on_stage(pass)?;
    dispatch_moe_grouped_down(ctx, &pass, down, hidden, sc, max_tiles, r128)?;
    Ok(pass)
}

fn sgemm_moe_gate_up_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Iq2Xxs => "qg_sgemm_moe_gate_up_iq2_xxs",
        GgmlType::Iq1M => "qg_sgemm_moe_gate_up_iq1_m",
        GgmlType::Iq2Xs => "qg_sgemm_moe_gate_up_iq2_xs",
        GgmlType::Iq2S => "qg_sgemm_moe_gate_up_iq2_s",
        GgmlType::Iq1S => "qg_sgemm_moe_gate_up_iq1_s",
        GgmlType::Q4K => "qg_sgemm_moe_gate_up_q4_k",
        GgmlType::Q5K => "qg_sgemm_moe_gate_up_q5_k",
        GgmlType::Q6K => "qg_sgemm_moe_gate_up_q6_k",
        GgmlType::Q8_0 => "qg_sgemm_moe_gate_up_q8_0",
        GgmlType::Iq4Nl => "qg_sgemm_moe_gate_up_iq4_nl",
        GgmlType::Iq4Xs => "qg_sgemm_moe_gate_up_iq4_xs",
        GgmlType::Iq3Xxs => "qg_sgemm_moe_gate_up_iq3_xxs",
        GgmlType::Iq3S => "qg_sgemm_moe_gate_up_iq3_s",
        GgmlType::Bf16 => "qg_sgemm_moe_gate_up_bf16",
        _ => return None,
    })
}

fn sgemm_moe_down_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Iq2Xxs => "qg_sgemm_moe_down_iq2_xxs",
        GgmlType::Iq2Xs => "qg_sgemm_moe_down_iq2_xs",
        GgmlType::Iq2S => "qg_sgemm_moe_down_iq2_s",
        GgmlType::Q2K => "qg_sgemm_moe_down_q2_k",
        GgmlType::Q4K => "qg_sgemm_moe_down_q4_k",
        GgmlType::Q5K => "qg_sgemm_moe_down_q5_k",
        GgmlType::Q6K => "qg_sgemm_moe_down_q6_k",
        GgmlType::Q8_0 => "qg_sgemm_moe_down_q8_0",
        GgmlType::Iq4Nl => "qg_sgemm_moe_down_iq4_nl",
        GgmlType::Iq4Xs => "qg_sgemm_moe_down_iq4_xs",
        GgmlType::Iq3Xxs => "qg_sgemm_moe_down_iq3_xxs",
        GgmlType::Iq3S => "qg_sgemm_moe_down_iq3_s",
        GgmlType::Mxfp4 => "qg_sgemm_moe_down_mxfp4",
        GgmlType::Bf16 => "qg_sgemm_moe_down_bf16",
        _ => return None,
    })
}

fn sgemm_moe_gate_up_m8_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Iq4Nl => "qg_sgemm_moe_gate_up_iq4_nl_m8",
        GgmlType::Iq4Xs => "qg_sgemm_moe_gate_up_iq4_xs_m8",
        GgmlType::Iq3Xxs => "qg_sgemm_moe_gate_up_iq3_xxs_m8",
        GgmlType::Iq3S => "qg_sgemm_moe_gate_up_iq3_s_m8",
        GgmlType::Q4K => "qg_sgemm_moe_gate_up_q4_k_m8",
        GgmlType::Q5K => "qg_sgemm_moe_gate_up_q5_k_m8",
        GgmlType::Q6K => "qg_sgemm_moe_gate_up_q6_k_m8",
        GgmlType::Q8_0 => "qg_sgemm_moe_gate_up_q8_0_m8",
        GgmlType::Bf16 => "qg_sgemm_moe_gate_up_bf16_m8",
        _ => return None,
    })
}

fn sgemm_moe_down_m8_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Iq4Nl => "qg_sgemm_moe_down_iq4_nl_m8",
        GgmlType::Iq4Xs => "qg_sgemm_moe_down_iq4_xs_m8",
        GgmlType::Iq3Xxs => "qg_sgemm_moe_down_iq3_xxs_m8",
        GgmlType::Iq3S => "qg_sgemm_moe_down_iq3_s_m8",
        GgmlType::Q4K => "qg_sgemm_moe_down_q4_k_m8",
        GgmlType::Q5K => "qg_sgemm_moe_down_q5_k_m8",
        GgmlType::Q6K => "qg_sgemm_moe_down_q6_k_m8",
        GgmlType::Q8_0 => "qg_sgemm_moe_down_q8_0_m8",
        GgmlType::Mxfp4 => "qg_sgemm_moe_down_mxfp4_m8",
        GgmlType::Bf16 => "qg_sgemm_moe_down_bf16_m8",
        _ => return None,
    })
}

fn sgemm_moe_gate_up_bm8_name(ty: GgmlType, tile_64: bool) -> Option<&'static str> {
    Some(match (ty, tile_64) {
        (GgmlType::Iq4Nl, false) => "qg_sgemm_moe_gate_up_iq4_nl_bm8",
        (GgmlType::Iq4Xs, false) => "qg_sgemm_moe_gate_up_iq4_xs_bm8",
        (GgmlType::Iq3Xxs, false) => "qg_sgemm_moe_gate_up_iq3_xxs_bm8",
        (GgmlType::Iq3S, false) => "qg_sgemm_moe_gate_up_iq3_s_bm8",
        (GgmlType::Q4K, false) => "qg_sgemm_moe_gate_up_q4_k_bm8",
        (GgmlType::Q5K, false) => "qg_sgemm_moe_gate_up_q5_k_bm8",
        (GgmlType::Q6K, false) => "qg_sgemm_moe_gate_up_q6_k_bm8",
        (GgmlType::Q8_0, false) => "qg_sgemm_moe_gate_up_q8_0_bm8",
        (GgmlType::Bf16, false) => "qg_sgemm_moe_gate_up_bf16_bm8",
        (GgmlType::Iq4Nl, true) => "qg_sgemm_moe_gate_up_iq4_nl_bm8_64",
        (GgmlType::Iq4Xs, true) => "qg_sgemm_moe_gate_up_iq4_xs_bm8_64",
        (GgmlType::Iq3Xxs, true) => "qg_sgemm_moe_gate_up_iq3_xxs_bm8_64",
        (GgmlType::Q4K, true) => "qg_sgemm_moe_gate_up_q4_k_bm8_64",
        (GgmlType::Q5K, true) => "qg_sgemm_moe_gate_up_q5_k_bm8_64",
        (GgmlType::Q6K, true) => "qg_sgemm_moe_gate_up_q6_k_bm8_64",
        (GgmlType::Q8_0, true) => "qg_sgemm_moe_gate_up_q8_0_bm8_64",
        (GgmlType::Bf16, true) => "qg_sgemm_moe_gate_up_bf16_bm8_64",
        _ => return None,
    })
}

fn sgemm_moe_down_bm8_name(ty: GgmlType, tile_64: bool) -> Option<&'static str> {
    Some(match (ty, tile_64) {
        (GgmlType::Iq4Nl, false) => "qg_sgemm_moe_down_iq4_nl_bm8",
        (GgmlType::Iq4Xs, false) => "qg_sgemm_moe_down_iq4_xs_bm8",
        (GgmlType::Iq3Xxs, false) => "qg_sgemm_moe_down_iq3_xxs_bm8",
        (GgmlType::Iq3S, false) => "qg_sgemm_moe_down_iq3_s_bm8",
        (GgmlType::Q4K, false) => "qg_sgemm_moe_down_q4_k_bm8",
        (GgmlType::Q5K, false) => "qg_sgemm_moe_down_q5_k_bm8",
        (GgmlType::Q6K, false) => "qg_sgemm_moe_down_q6_k_bm8",
        (GgmlType::Q8_0, false) => "qg_sgemm_moe_down_q8_0_bm8",
        (GgmlType::Mxfp4, false) => "qg_sgemm_moe_down_mxfp4_bm8",
        (GgmlType::Bf16, false) => "qg_sgemm_moe_down_bf16_bm8",
        (GgmlType::Iq4Nl, true) => "qg_sgemm_moe_down_iq4_nl_bm8_64",
        (GgmlType::Iq4Xs, true) => "qg_sgemm_moe_down_iq4_xs_bm8_64",
        (GgmlType::Iq3Xxs, true) => "qg_sgemm_moe_down_iq3_xxs_bm8_64",
        (GgmlType::Q4K, true) => "qg_sgemm_moe_down_q4_k_bm8_64",
        (GgmlType::Q5K, true) => "qg_sgemm_moe_down_q5_k_bm8_64",
        (GgmlType::Q6K, true) => "qg_sgemm_moe_down_q6_k_bm8_64",
        (GgmlType::Q8_0, true) => "qg_sgemm_moe_down_q8_0_bm8_64",
        (GgmlType::Mxfp4, true) => "qg_sgemm_moe_down_mxfp4_bm8_64",
        (GgmlType::Bf16, true) => "qg_sgemm_moe_down_bf16_bm8_64",
        _ => return None,
    })
}

/// Whether [`moe_grouped_sgemm`] has non-matrix-unit kernels for `(gate, down)`.
pub fn moe_grouped_sgemm_supports(gate: GgmlType, down: GgmlType) -> bool {
    sgemm_moe_gate_up_name(gate).is_some() && sgemm_moe_down_name(down).is_some()
}

/// Routed experts over a run of `m` rows grouped by expert on non-matrix-unit
/// GPUs (`vulkan/qwen_gguf_sgemm_moe.comp`): register-expert FP16-FMA kernels
/// for tiles of up to 32 pairs and 64x128 shared-memory tiles up to 64 pairs.
/// Same output semantics as [`moe_grouped`].
/// Non-matrix-unit grouped MoE routed projections (`group` + `gate_up` +
/// `down` into `sc.down`), without the final shared-expert combine. Pair with
/// [`moe_combine`] so an overlapping ANE shared-expert FFN can finish before
/// combining.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_sgemm_routed(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    moe_grouped_sgemm_routed_inner(
        ctx, pass, gate, up, down, ff, hidden, x, sel, sc, slot_of, m, used, experts,
    )
}

/// Same as [`moe_grouped_sgemm_routed`], but takes ownership of `pass` and
/// invokes `on_stage` at each natural MoE stage boundary (after `moe_group`,
/// after `gate_up` pass 0, and after `gate_up` pass 1) so an overlapping ANE
/// `shared_ffn` can unpack its completed sub-chunk and kick the next sub-chunk
/// concurrently with GPU MoE execution.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_sgemm_routed_with_steps<'a>(
    ctx: &'a MetalContext,
    mut pass: ComputePass<'a>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
    mut on_stage: impl FnMut(ComputePass<'a>) -> Result<ComputePass<'a>>,
) -> Result<ComputePass<'a>> {
    ensure!(
        gate.ty == up.ty,
        "grouped Qwen gate ({:?}) and up ({:?}) differ",
        gate.ty,
        up.ty
    );
    ensure!(
        moe_grouped_sgemm_supports(gate.ty, down.ty),
        "no non-matrix-unit grouped Qwen expert kernels for gate/up {:?} and down {:?}",
        gate.ty,
        down.ty
    );
    let pairs = m * used;
    ensure!(m > 0 && used > 0 && experts > 0, "grouped MoE empty shape");
    ensure!(pairs <= sc.capacity, "grouped MoE scratch for {} pairs", sc.capacity);
    ensure!(experts <= 512, "grouping of {experts} experts");
    ensure!(
        gate.cols.is_multiple_of(32)
            && down.cols.is_multiple_of(32)
            && ff > 0
            && hidden > 0
            && ff <= down.cols,
        "grouped sgemm expert GEMMs of {ff} x {} and {hidden} x {}",
        gate.cols,
        down.cols
    );
    let n_slots =
        validate_grouped_weights(gate, up, down, ff, hidden, experts, slot_of)?;
    ensure!(
        x.dtype() == DType::BF16 && x.numel() >= m * gate.cols,
        "grouped MoE input"
    );
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= pairs, "grouped MoE selection");
    ensure!(
        down.cols == sc.down_cols && sc.act.numel() >= pairs * down.cols,
        "grouped MoE activations: down.cols {} != scratch down_cols {}",
        down.cols,
        sc.down_cols
    );
    ensure!(
        sc.down.numel() >= pairs * hidden,
        "grouped MoE down scratch of {} < {} pairs x {hidden}",
        sc.down.numel(),
        pairs
    );
    let can_m8 = !ctx.matrix_units()
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 256;
    let can_bm8 = can_m8 && ctx.matrix8_bf16();
    let use_tile_64 = can_bm8
        && experts.checked_mul(48).is_some_and(|t| pairs >= t)
        && sgemm_moe_gate_up_bm8_name(gate.ty, true).is_some()
        && sgemm_moe_down_bm8_name(down.ty, true).is_some();
    // 32-row tiles take the BF16 kernels for IQ3 only; other types keep `_m8`.
    let use_bm8 = |ty: GgmlType| {
        can_bm8 && (use_tile_64 || matches!(ty, GgmlType::Iq3Xxs | GgmlType::Iq3S))
    };
    let tile_rows = if use_tile_64 { 64 } else { 32 };
    let max_tiles = dispatch_moe_group(
        ctx, &pass, sel, sc, slot_of, pairs, experts, n_slots, tile_rows, 1024, false,
    )?;
    pass.memory_barrier()?;
    pass = on_stage(pass)?;
    let gu_name = use_bm8(gate.ty)
        .then(|| sgemm_moe_gate_up_bm8_name(gate.ty, use_tile_64))
        .flatten()
        .or_else(|| can_m8.then(|| sgemm_moe_gate_up_m8_name(gate.ty)).flatten())
        .or_else(|| sgemm_moe_gate_up_name(gate.ty))
        .ok_or_else(|| {
            anyhow::anyhow!("no sgemm grouped gate/up over {:?}", gate.ty)
        })?;
    let gate_up = ctx.pipeline(gu_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &gate_up,
        &[
            x.binding(),
            gate.t.binding(),
            sc.act.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            up.t.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(gate.cols),
            &u32_bytes(gate.row_bytes),
            &u32_bytes(used),
            &u32_bytes(gate.cols),
            &u32_bytes(down.cols),
            &u32_bytes(0),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(128), max_tiles, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    pass = on_stage(pass)?;
    pass.dispatch_at(
        &gate_up,
        &[
            x.binding(),
            up.t.binding(),
            sc.act.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            gate.t.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(up.cols),
            &u32_bytes(up.row_bytes),
            &u32_bytes(used),
            &u32_bytes(up.cols),
            &u32_bytes(down.cols),
            &u32_bytes(1),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(128), max_tiles, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    pass = on_stage(pass)?;
    let down_name = use_bm8(down.ty)
        .then(|| sgemm_moe_down_bm8_name(down.ty, use_tile_64))
        .flatten()
        .or_else(|| can_m8.then(|| sgemm_moe_down_m8_name(down.ty)).flatten())
        .or_else(|| sgemm_moe_down_name(down.ty))
        .ok_or_else(|| anyhow::anyhow!("no sgemm grouped down over {:?}", down.ty))?;
    let down_k = ctx.pipeline(down_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &down_k,
        &[
            sc.act.binding(),
            down.t.binding(),
            sc.down.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            down.t.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(down.cols),
            &u32_bytes(down.row_bytes),
            &u32_bytes(1),
            &u32_bytes(down.cols),
            &u32_bytes(hidden),
        ],
        Grid::Threadgroups {
            groups: (hidden.div_ceil(128), max_tiles, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    Ok(pass)
}

#[allow(clippy::too_many_arguments)]
fn moe_grouped_sgemm_routed_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    ensure!(
        gate.ty == up.ty,
        "grouped Qwen gate ({:?}) and up ({:?}) differ",
        gate.ty,
        up.ty
    );
    ensure!(
        moe_grouped_sgemm_supports(gate.ty, down.ty),
        "no non-matrix-unit grouped Qwen expert kernels for gate/up {:?} and down {:?}",
        gate.ty,
        down.ty
    );
    let pairs = m * used;
    ensure!(m > 0 && used > 0 && experts > 0, "grouped MoE empty shape");
    ensure!(pairs <= sc.capacity, "grouped MoE scratch for {} pairs", sc.capacity);
    ensure!(experts <= 512, "grouping of {experts} experts");
    ensure!(
        gate.cols.is_multiple_of(32)
            && down.cols.is_multiple_of(32)
            && ff > 0
            && hidden > 0
            && ff <= down.cols,
        "grouped sgemm expert GEMMs of {ff} x {} and {hidden} x {}",
        gate.cols,
        down.cols
    );
    let n_slots =
        validate_grouped_weights(gate, up, down, ff, hidden, experts, slot_of)?;
    ensure!(
        x.dtype() == DType::BF16 && x.numel() >= m * gate.cols,
        "grouped MoE input"
    );
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= pairs, "grouped MoE selection");
    ensure!(
        down.cols == sc.down_cols && sc.act.numel() >= pairs * down.cols,
        "grouped MoE activations: down.cols {} != scratch down_cols {}",
        down.cols,
        sc.down_cols
    );
    ensure!(
        sc.down.numel() >= pairs * hidden,
        "grouped MoE down scratch of {} < {} pairs x {hidden}",
        sc.down.numel(),
        pairs
    );
    let can_m8 = !ctx.matrix_units()
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 256;
    let can_bm8 = can_m8 && ctx.matrix8_bf16();
    let use_tile_64 = can_bm8
        && experts.checked_mul(48).is_some_and(|t| pairs >= t)
        && sgemm_moe_gate_up_bm8_name(gate.ty, true).is_some()
        && sgemm_moe_down_bm8_name(down.ty, true).is_some();
    let tile_rows = if use_tile_64 { 64 } else { 32 };
    let max_tiles = dispatch_moe_group(
        ctx, pass, sel, sc, slot_of, pairs, experts, n_slots, tile_rows, 1024, false,
    )?;
    pass.memory_barrier()?;
    let gu_name = can_bm8
        .then(|| sgemm_moe_gate_up_bm8_name(gate.ty, use_tile_64))
        .flatten()
        .or_else(|| can_m8.then(|| sgemm_moe_gate_up_m8_name(gate.ty)).flatten())
        .or_else(|| sgemm_moe_gate_up_name(gate.ty))
        .ok_or_else(|| {
            anyhow::anyhow!("no sgemm grouped gate/up over {:?}", gate.ty)
        })?;
    let gate_up = ctx.pipeline(gu_name, SOURCE, MslVersion::V3_1)?;
    // Two single-pass dispatches (pass_mode=0 writes gate BF16 into `sc.act`,
    // pass_mode=1 computes up and fuses `silu(gate) * up` in place) keep only
    // one `vec4 acc[4]` live per thread so non-matrix-unit GPUs sustain
    // 2 workgroups/core (<= 207 GPRs, 0 spills) across all tile sizes.
    pass.dispatch_at(
        &gate_up,
        &[
            x.binding(),
            gate.t.binding(),
            sc.act.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            up.t.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(gate.cols),
            &u32_bytes(gate.row_bytes),
            &u32_bytes(used),
            &u32_bytes(gate.cols),
            &u32_bytes(down.cols),
            &u32_bytes(0),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(128), max_tiles, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    pass.dispatch_at(
        &gate_up,
        &[
            x.binding(),
            up.t.binding(),
            sc.act.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            gate.t.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(up.cols),
            &u32_bytes(up.row_bytes),
            &u32_bytes(used),
            &u32_bytes(up.cols),
            &u32_bytes(down.cols),
            &u32_bytes(1),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(128), max_tiles, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    let down_name = can_bm8
        .then(|| sgemm_moe_down_bm8_name(down.ty, use_tile_64))
        .flatten()
        .or_else(|| can_m8.then(|| sgemm_moe_down_m8_name(down.ty)).flatten())
        .or_else(|| sgemm_moe_down_name(down.ty))
        .ok_or_else(|| anyhow::anyhow!("no sgemm grouped down over {:?}", down.ty))?;
    let down_k = ctx.pipeline(down_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &down_k,
        &[
            sc.act.binding(),
            down.t.binding(),
            sc.down.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            // Binding 6 is unused by down kernels; keeps params starting at 7.
            down.t.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(down.cols),
            &u32_bytes(down.row_bytes),
            &u32_bytes(1),
            &u32_bytes(down.cols),
            &u32_bytes(hidden),
        ],
        Grid::Threadgroups {
            groups: (hidden.div_ceil(128), max_tiles, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Combines grouped MoE routed outputs in `sc.down` (`[m * used, hidden]`)
/// with `shared` into `out` (`[m, hidden]`).
#[allow(clippy::too_many_arguments)]
pub fn moe_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sc: &MoeGroupScratch,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    m: usize,
    used: usize,
    hidden: usize,
) -> Result<()> {
    let pairs = m * used;
    ensure!(
        scores.dtype() == DType::F32 && scores.numel() >= pairs,
        "grouped MoE scores"
    );
    ensure!(
        shared.out.dtype() == DType::BF16 && shared.out.numel() >= m * hidden,
        "grouped MoE shared output"
    );
    ensure!(shared.gate.numel() >= m, "grouped MoE shared gate");
    ensure!(
        sc.down.numel() >= pairs * hidden,
        "grouped MoE down scratch of {} < {} pairs x {hidden}",
        sc.down.numel(),
        pairs
    );
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * hidden,
        "grouped MoE output"
    );
    dispatch_moe_combine(ctx, pass, sc, scores, shared, out, m, used, hidden)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sc: &MoeGroupScratch,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    m: usize,
    used: usize,
    hidden: usize,
) -> Result<()> {
    let gate_bf16 = match shared.gate.dtype() {
        DType::BF16 => 1,
        DType::F32 => 0,
        other => anyhow::bail!("shared expert gate of {other:?}"),
    };
    if m >= 16
        && hidden.is_multiple_of(8)
        && sc.down.binding().1.is_multiple_of(4)
        && shared.out.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        let h8 = hidden / 8;
        let combine = ctx.pipeline("qg_moe_combine_vec8", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &combine,
            &[
                sc.down.binding(),
                scores.binding(),
                shared.out.binding(),
                shared.gate.binding(),
                out.binding(),
            ],
            &[&u32_bytes(hidden), &u32_bytes(used), &u32_bytes(gate_bf16)],
            Grid::Threads { grid: (h8, m, 1), threadgroup: (256.min(h8), 1, 1) },
        );
    }
    let combine = ctx.pipeline("qg_moe_combine", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &combine,
        &[
            sc.down.binding(),
            scores.binding(),
            shared.out.binding(),
            shared.gate.binding(),
            out.binding(),
        ],
        &[&u32_bytes(hidden), &u32_bytes(used), &u32_bytes(gate_bf16)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn dispatch_moe_combine_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sc: &MoeGroupScratch,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    hc: HcInjectTarget<'_>,
    m: usize,
    used: usize,
    hidden: usize,
) -> Result<()> {
    ensure!(
        hc.hyper.dtype() == DType::BF16 && hc.hyper.numel() >= m * hc.g * hidden,
        "moe combine hc inject hyper"
    );
    ensure!(
        hc.inj.dtype() == DType::BF16 && hc.inj.numel() >= m * hc.g,
        "moe combine hc inject logits"
    );
    let gate_bf16 = match shared.gate.dtype() {
        DType::BF16 => 1,
        DType::F32 => 0,
        other => anyhow::bail!("shared expert gate of {other:?}"),
    };
    let inv_g = 1.0f32 / hc.g as f32;
    if hidden.is_multiple_of(4)
        && sc.down.binding().1.is_multiple_of(4)
        && shared.out.binding().1.is_multiple_of(4)
        && hc.hyper.binding().1.is_multiple_of(4)
    {
        let h4 = hidden / 4;
        let combine =
            ctx.pipeline("qg_moe_combine_hc_inject_vec4", SOURCE, MslVersion::V3_1)?;
        let tg = if m <= 8 { 32.min(h4) } else { 256.min(h4) };
        return pass.dispatch_at(
            &combine,
            &[
                sc.down.binding(),
                scores.binding(),
                shared.out.binding(),
                shared.gate.binding(),
                hc.hyper.binding(),
                hc.inj.binding(),
            ],
            &[
                &u32_bytes(hidden),
                &u32_bytes(used),
                &u32_bytes(gate_bf16),
                &u32_bytes(hc.g),
                &inv_g.to_le_bytes(),
            ],
            Grid::Threads { grid: (h4, m, 1), threadgroup: (tg, 1, 1) },
        );
    }
    let combine = ctx.pipeline("qg_moe_combine_hc_inject", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &combine,
        &[
            sc.down.binding(),
            scores.binding(),
            shared.out.binding(),
            shared.gate.binding(),
            hc.hyper.binding(),
            hc.inj.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(used),
            &u32_bytes(gate_bf16),
            &u32_bytes(hc.g),
            &inv_g.to_le_bytes(),
        ],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (64.min(hidden), 1, 1) },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_sgemm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    moe_grouped_sgemm_routed(
        ctx, pass, gate, up, down, ff, hidden, x, sel, sc, slot_of, m, used, experts,
    )?;
    pass.memory_barrier()?;
    moe_combine(ctx, pass, sc, scores, shared, out, m, used, hidden)
}

fn verify_grouped_gate_up_spec(ty: GgmlType) -> Option<(&'static str, usize)> {
    Some(match ty {
        GgmlType::Q6K => ("qg_g16_moe_gate_up_grouped_q6_k", 16),
        GgmlType::Iq2Xxs => ("qg_g16_moe_gate_up_grouped_iq2_xxs", 32),
        GgmlType::Iq2Xs => ("qg_g16_moe_gate_up_grouped_iq2_xs", 32),
        GgmlType::Iq2S => ("qg_g16_moe_gate_up_grouped_iq2_s", 32),
        GgmlType::Iq1M => ("qg_g16_moe_gate_up_grouped_iq1_m", 32),
        GgmlType::Iq1S => ("qg_g16_moe_gate_up_grouped_iq1_s", 32),
        GgmlType::Iq3Xxs => ("qg_g16_moe_gate_up_grouped_iq3_xxs", 32),
        GgmlType::Iq3S => ("qg_g16_moe_gate_up_grouped_iq3_s", 32),
        GgmlType::Iq4Xs => ("qg_g16_moe_gate_up_grouped_iq4_xs", 16),
        GgmlType::Q4K => ("qg_g16_moe_gate_up_grouped_q4_k", 16),
        GgmlType::Q5K => ("qg_g16_moe_gate_up_grouped_q5_k", 16),
        GgmlType::Q8_0 => ("qg_g16_moe_gate_up_grouped_q8_0_i8", 16),
        _ => return None,
    })
}

fn verify_grouped_down_spec(ty: GgmlType) -> Option<(&'static str, usize)> {
    Some(match ty {
        GgmlType::Q6K => ("qg_g16_moe_down_grouped_q6_k", 16),
        GgmlType::Iq2Xxs => ("qg_g16_moe_down_grouped_iq2_xxs", 64),
        GgmlType::Iq2Xs => ("qg_g16_moe_down_grouped_iq2_xs", 64),
        GgmlType::Iq2S => ("qg_g16_moe_down_grouped_iq2_s", 64),
        GgmlType::Iq3Xxs => ("qg_g16_moe_down_grouped_iq3_xxs", 64),
        GgmlType::Iq3S => ("qg_g16_moe_down_grouped_iq3_s", 64),
        GgmlType::Iq4Xs => ("qg_g16_moe_down_grouped_iq4_xs", 64),
        GgmlType::Q4K => ("qg_g16_moe_down_grouped_q4_k", 16),
        GgmlType::Q5K => ("qg_g16_moe_down_grouped_q5_k", 16),
        GgmlType::Q8_0 => ("qg_g16_moe_down_grouped_q8_0_i8", 16),
        _ => return None,
    })
}

/// Whether [`moe_verify_grouped`] has exact-F32 grouped verify kernels for
/// `(gate, down)`.
pub fn moe_verify_grouped_supports(gate: GgmlType, down: GgmlType) -> bool {
    verify_grouped_gate_up_spec(gate).is_some()
        && verify_grouped_down_spec(down).is_some()
}

/// Whether `ctx` supports [`moe_verify_grouped`] for `(gate, down)` (requires
/// `shaderInt8` for `Q8_0` grouped kernels).
pub fn moe_verify_grouped_supports_ctx(
    ctx: &MetalContext,
    gate: GgmlType,
    down: GgmlType,
) -> bool {
    moe_verify_grouped_supports(gate, down)
        && ((gate != GgmlType::Q8_0 && down != GgmlType::Q8_0) || ctx.shader_int8())
}

/// Minimum verified row count `m` at which [`moe_verify_grouped`] beats the
/// ungrouped decode kernels (`moe_gate_up` + `moe_down`): LUT-heavy 2-bit/1-bit
/// experts win at `m = 2` and the LUT-heavy 3-bit ones (`IQ3_XXS`, `IQ3_S`) share
/// that threshold, bandwidth-heavy 8-bit (`Q8_0`) experts win from `m = 3`, and
/// 4/5-bit experts with `qg_g16_moe_down2_*` switch at `m >= 5`.
pub fn moe_verify_grouped_min_rows(gate: GgmlType, down: GgmlType) -> usize {
    if matches!(
        gate,
        GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq1M
            | GgmlType::Iq1S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
    ) || matches!(
        down,
        GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
    ) {
        2
    } else if gate == GgmlType::Q8_0 || down == GgmlType::Q8_0 {
        3
    } else {
        4
    }
}

/// Exact-F32 grouped routed experts for non-matrix-unit speculative verify
/// passes (`m = 2..=4`, `vulkan/qwen_gguf_g16.comp`): deduplicates shared
/// experts across the verified rows (`cap = 4`) while preserving bit-exact
/// row-count invariance against `m = 1` (`moe_gate_up` + `moe_down`).
#[allow(clippy::too_many_arguments)]
pub fn moe_verify_grouped(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    moe_verify_grouped_inner(
        ctx, pass, gate, up, down, ff, hidden, x, sel, scores, shared, out, sc,
        slot_of, m, used, experts, false, None,
    )
}

/// [`moe_verify_grouped`] when `sc.{pairs,tiles,tile_count}` were already
/// populated by [`moe_router_topk_group_e8`].
#[allow(clippy::too_many_arguments)]
pub fn moe_verify_grouped_pregrouped(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    moe_verify_grouped_inner(
        ctx, pass, gate, up, down, ff, hidden, x, sel, scores, shared, out, sc,
        slot_of, m, used, experts, true, None,
    )
}

/// [`moe_verify_grouped_pregrouped`] with fused in-place hyper-connection
/// inject epilogue (`hc_inject` updates `hc.hyper` directly).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_verify_grouped_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
    pre_grouped: bool,
    hc: HcInjectTarget<'_>,
) -> Result<()> {
    moe_verify_grouped_inner(
        ctx,
        pass,
        gate,
        up,
        down,
        ff,
        hidden,
        x,
        sel,
        scores,
        shared,
        out,
        sc,
        slot_of,
        m,
        used,
        experts,
        pre_grouped,
        Some(hc),
    )
}

#[allow(clippy::too_many_arguments)]
fn moe_verify_grouped_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
    pre_grouped: bool,
    hc_inject: Option<HcInjectTarget<'_>>,
) -> Result<()> {
    ensure!((2..=GEMV_MAX_ROWS_WIDE).contains(&m), "verify grouped MoE of {m} rows");
    ensure!(
        gate.ty == up.ty,
        "verify grouped Qwen gate ({:?}) and up ({:?}) differ",
        gate.ty,
        up.ty
    );
    ensure!(
        moe_verify_grouped_supports(gate.ty, down.ty),
        "no verify grouped kernels for gate/up {:?} and down {:?}",
        gate.ty,
        down.ty
    );
    let pairs = m * used;
    ensure!(used > 0 && experts > 0 && experts <= 512, "grouping of {experts} experts");
    ensure!(pairs <= sc.capacity, "grouped MoE scratch for {} pairs", sc.capacity);
    ensure!(
        gate.cols.is_multiple_of(256)
            && ff.is_multiple_of(256)
            && ff > 0
            && hidden > 0
            && down.cols == ff,
        "verify grouped expert shapes {ff} x {} and {hidden} x {}",
        gate.cols,
        down.cols
    );
    let n_slots =
        validate_grouped_weights(gate, up, down, ff, hidden, experts, slot_of)?;
    ensure!(x.dtype() == DType::BF16 && x.numel() >= m * gate.cols, "verify MoE input");
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= pairs, "verify MoE selection");
    ensure!(
        scores.dtype() == DType::F32 && scores.numel() >= pairs,
        "verify MoE scores"
    );
    ensure!(
        shared.out.dtype() == DType::BF16 && shared.out.numel() >= m * hidden,
        "verify MoE shared output"
    );
    ensure!(shared.gate.numel() >= m, "verify MoE shared gate");
    ensure!(
        down.cols == sc.down_cols && sc.act.numel() >= pairs * down.cols,
        "verify MoE activations"
    );
    ensure!(sc.down.numel() >= pairs * hidden, "verify MoE down scratch");
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * hidden,
        "verify MoE output"
    );
    const CAP: usize = 4;
    let max_tiles = pairs.min(pairs.div_ceil(CAP) + experts);
    ensure!(
        sc.tiles.numel() >= 3 * max_tiles,
        "verify MoE tile scratch {} < {}",
        sc.tiles.numel(),
        3 * max_tiles
    );
    if !pre_grouped {
        dispatch_moe_group(
            ctx, pass, sel, sc, slot_of, pairs, experts, n_slots, CAP, 256, false,
        )?;
        pass.memory_barrier()?;
    }
    let (gu_name, gu_rows) = verify_grouped_gate_up_spec(gate.ty).ok_or_else(|| {
        anyhow::anyhow!("no verify grouped gate/up over {:?}", gate.ty)
    })?;
    let gate_up = ctx.pipeline(gu_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &gate_up,
        &[
            x.binding(),
            gate.t.binding(),
            sc.act.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            up.t.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(gate.cols),
            &u32_bytes(gate.row_bytes),
            &u32_bytes(used),
            &u32_bytes(down.cols),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(gu_rows), max_tiles, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    let (down_name, down_rows) = verify_grouped_down_spec(down.ty)
        .ok_or_else(|| anyhow::anyhow!("no verify grouped down over {:?}", down.ty))?;
    let down_k = ctx.pipeline(down_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &down_k,
        &[
            sc.act.binding(),
            down.t.binding(),
            sc.down.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(ff),
            &u32_bytes(down.row_bytes),
            &u32_bytes(down.cols),
        ],
        Grid::Threadgroups {
            groups: (hidden.div_ceil(down_rows), max_tiles, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    #[cfg(target_os = "linux")]
    if let Some(hc) = hc_inject {
        return dispatch_moe_combine_hc_inject(
            ctx, pass, sc, scores, shared, hc, m, used, hidden,
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = hc_inject;
    dispatch_moe_combine(ctx, pass, sc, scores, shared, out, m, used, hidden)
}

// Two 64x40 BF16 buffers per operand plus 8x64 F32 outputs and one flag.
const Q4K_M8_PAD_BYTES: usize = 2 * 2 * 64 * 40 * 2 + 8 * 64 * 4 + 4;

fn sgemm_m8_name(ty: GgmlType, small: bool) -> Option<&'static str> {
    Some(match (ty, small) {
        (GgmlType::Q4K, false) => "qg_sgemm_q4_k_m8",
        (GgmlType::Q5K, false) => "qg_sgemm_q5_k_m8",
        (GgmlType::Q6K, false) => "qg_sgemm_q6_k_m8",
        (GgmlType::Q8_0, false) => "qg_sgemm_q8_0_m8",
        (GgmlType::Bf16, false) => "qg_sgemm_bf16_m8",
        (GgmlType::Iq4Nl, false) => "qg_sgemm_iq4_nl_m8",
        (GgmlType::Q4K, true) => "qg_sgemm_small_q4_k_m8",
        (GgmlType::Q5K, true) => "qg_sgemm_small_q5_k_m8",
        (GgmlType::Q6K, true) => "qg_sgemm_small_q6_k_m8",
        (GgmlType::Q8_0, true) => "qg_sgemm_small_q8_0_m8",
        (GgmlType::Bf16, true) => "qg_sgemm_small_bf16_m8",
        (GgmlType::Iq4Nl, true) => "qg_sgemm_small_iq4_nl_m8",
        _ => return None,
    })
}

fn sgemm_m8_f16_name(ty: GgmlType, small: bool) -> Option<&'static str> {
    Some(match (ty, small) {
        (GgmlType::Q4K, false) => "qg_sgemm_q4_k_f16_m8",
        (GgmlType::Q5K, false) => "qg_sgemm_q5_k_f16_m8",
        (GgmlType::Q6K, false) => "qg_sgemm_q6_k_f16_m8",
        (GgmlType::Q8_0, false) => "qg_sgemm_q8_0_f16_m8",
        (GgmlType::Iq4Nl, false) => "qg_sgemm_iq4_nl_f16_m8",
        (GgmlType::Q4K, true) => "qg_sgemm_small_q4_k_f16_m8",
        (GgmlType::Q5K, true) => "qg_sgemm_small_q5_k_f16_m8",
        (GgmlType::Q6K, true) => "qg_sgemm_small_q6_k_f16_m8",
        (GgmlType::Q8_0, true) => "qg_sgemm_small_q8_0_f16_m8",
        (GgmlType::Iq4Nl, true) => "qg_sgemm_small_iq4_nl_f16_m8",
        _ => return None,
    })
}

fn sgemm_name(ty: GgmlType, small: bool) -> Option<&'static str> {
    Some(match (ty, small) {
        (GgmlType::Q4K, false) => "qg_sgemm_q4_k",
        (GgmlType::Q5K, false) => "qg_sgemm_q5_k",
        (GgmlType::Q6K, false) => "qg_sgemm_q6_k",
        (GgmlType::Q8_0, false) => "qg_sgemm_q8_0",
        (GgmlType::Bf16, false) => "qg_sgemm_bf16",
        (GgmlType::F16, false) => "qg_sgemm_f16",
        (GgmlType::F32, false) => "qg_sgemm_f32",
        (GgmlType::Iq4Nl, false) => "qg_sgemm_iq4_nl",
        (GgmlType::Iq4Xs, false) => "qg_sgemm_iq4_xs",
        (GgmlType::Q4K, true) => "qg_sgemm_small_q4_k",
        (GgmlType::Q5K, true) => "qg_sgemm_small_q5_k",
        (GgmlType::Q6K, true) => "qg_sgemm_small_q6_k",
        (GgmlType::Q8_0, true) => "qg_sgemm_small_q8_0",
        (GgmlType::Bf16, true) => "qg_sgemm_small_bf16",
        (GgmlType::F16, true) => "qg_sgemm_small_f16",
        (GgmlType::F32, true) => "qg_sgemm_small_f32",
        (GgmlType::Iq4Nl, true) => "qg_sgemm_small_iq4_nl",
        (GgmlType::Iq4Xs, true) => "qg_sgemm_small_iq4_xs",
        _ => return None,
    })
}

/// Whether the cooperative-matrix GEMMs take their 16x32 tile for every pass of
/// at most 16 rows (`LILY_QG_SGEMM_SMALL_M16=0` restores the choice by
/// workgroup count alone, for A/B testing).
fn sgemm_small_m16_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::kernels::linear::env_flag_default_on("LILY_QG_SGEMM_SMALL_M16")
    })
}

/// Whether an `m x n x k` GEMM takes the 16x32 tile instead of the 64x128 one:
/// when the wide tile would launch fewer than 16 workgroups, or, with `m16`,
/// when the rows fit one small tile. Up to 16 rows the small tile reads the
/// weights once, like the wide one.
fn sgemm_small_tile(m: usize, n: usize, k: usize, m16: bool) -> bool {
    k >= 256 && ((m16 && m <= 16) || n.div_ceil(128) * m.div_ceil(64) < 16)
}

/// The [`sgemm_part`] kernel for `ty` and whether it computes the 16x32 tile.
/// `f16_m8` and `bf16_m8` say which cooperative-matrix kernels the GPU can
/// take, the first preferred. Only those get `m16`: their wide tile multiplies
/// all 64 rows however few exist, while the FP16-FMA one skips absent rows.
fn sgemm_select(
    ty: GgmlType,
    m: usize,
    n: usize,
    k: usize,
    f16_m8: bool,
    bf16_m8: bool,
    m16: bool,
) -> Option<(&'static str, bool)> {
    let small = sgemm_small_tile(m, n, k, m16);
    let f16 = if f16_m8 { sgemm_m8_f16_name(ty, small) } else { None };
    let m8 = f16.or_else(|| if bf16_m8 { sgemm_m8_name(ty, small) } else { None });
    if let Some(name) = m8 {
        return Some((name, small));
    }
    let small = sgemm_small_tile(m, n, k, false);
    sgemm_name(ty, small).map(|name| (name, small))
}

/// Whether [`sgemm_part`] supports weight type `ty`.
pub fn sgemm_supports_type(ty: GgmlType) -> bool {
    sgemm_name(ty, false).is_some()
}

/// Fused-dequant FP16-FMA prefill GEMM for non-matrix-unit GPUs
/// (`vulkan/qwen_gguf_g16.comp`): `y[r][y_col_off + n] = w[n] . x[r]` for
/// `r < m` and `n < w.rows`, reading BF16 `x` (`ldx` elements/row) and
/// writing BF16 or F32 `y` (`ldy` elements/row) directly into columns
/// `y_col_off..y_col_off + w.rows`. Requires `w.cols % 32 == 0` and
/// `ldx % 8 == 0` (every Qwen projection).
#[allow(clippy::too_many_arguments)]
pub fn sgemm_part(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    y: &Tensor,
    m: usize,
    ldx: usize,
    ldy: usize,
    y_col_off: usize,
) -> Result<()> {
    ensure!(x.dtype() == DType::BF16, "qg_sgemm input is {:?}", x.dtype());
    let out_bf16 = match y.dtype() {
        DType::BF16 => 1usize,
        DType::F32 => 0usize,
        other => anyhow::bail!("qg_sgemm output is {other:?}"),
    };
    let (n, k) = (w.rows, w.cols);
    ensure!(m > 0 && n > 0 && k > 0 && k.is_multiple_of(32), "qg_sgemm {m}x{n}x{k}");
    ensure!(ldx >= k && ldx.is_multiple_of(8), "qg_sgemm ldx {ldx} for k={k}");
    ensure!(y_col_off + n <= ldy, "qg_sgemm cols {y_col_off}+{n} > ldy {ldy}");
    ensure!(x.numel() >= (m - 1) * ldx + k, "qg_sgemm input of {}", x.numel());
    ensure!(
        y.numel() >= (m - 1) * ldy + y_col_off + n,
        "qg_sgemm output of {}",
        y.numel()
    );
    let can_m8 = !ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 256
        && x.binding().1.is_multiple_of(4)
        && ctx.matrix8_f16();
    static PREFER_M8_F16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let prefer_m8_f16 = *PREFER_M8_F16.get_or_init(|| {
        std::env::var("LILY_QG_M8_F16")
            .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
            .unwrap_or(false)
    });
    let bf16_m8 = can_m8 && ctx.matrix8_bf16();
    let f16_m8 = can_m8 && (prefer_m8_f16 || !bf16_m8);
    let (mut name, small) =
        sgemm_select(w.ty, m, n, k, f16_m8, bf16_m8, sgemm_small_m16_enabled())
            .ok_or_else(|| anyhow::anyhow!("no qg_sgemm kernel for {:?}", w.ty))?;
    if bf16_m8
        && !f16_m8
        && !small
        && m > 32
        && crate::kernels::glm53::m8_pingpong_enabled()
    {
        name = match w.ty {
            GgmlType::Q4K
                if ctx.shader_int8()
                    && ctx.max_workgroup_shared_memory() >= Q4K_M8_PAD_BYTES =>
            {
                "qg_sgemm_q4_k_m8_pad_t64"
            }
            GgmlType::Q4K => "qg_sgemm_q4_k_m8_t64",
            GgmlType::Q8_0 => "qg_sgemm_q8_0_m8_t64",
            _ => name,
        };
    }
    sgemm_part_dispatch(
        ctx, pass, name, small, x, w, y, m, ldx, ldy, y_col_off, out_bf16,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn sgemm_part_m8_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    y: &Tensor,
    m: usize,
    ldx: usize,
    ldy: usize,
    y_col_off: usize,
) -> Result<()> {
    let out_bf16 = match y.dtype() {
        DType::BF16 => 1usize,
        DType::F32 => 0usize,
        other => anyhow::bail!("qg_sgemm output is {other:?}"),
    };
    let (n, k) = (w.rows, w.cols);
    let small = sgemm_small_tile(m, n, k, sgemm_small_m16_enabled());
    let name = sgemm_m8_f16_name(w.ty, small)
        .ok_or_else(|| anyhow::anyhow!("no qg_sgemm_f16_m8 kernel for {:?}", w.ty))?;
    sgemm_part_dispatch(
        ctx, pass, name, small, x, w, y, m, ldx, ldy, y_col_off, out_bf16,
    )
}

#[allow(clippy::too_many_arguments)]
fn sgemm_part_dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    small: bool,
    x: &Tensor,
    w: &QWeight,
    y: &Tensor,
    m: usize,
    ldx: usize,
    ldy: usize,
    y_col_off: usize,
    out_bf16: usize,
) -> Result<()> {
    let (n, k) = (w.rows, w.cols);
    let (groups_x, groups_y) = if small {
        (n.div_ceil(32), m.div_ceil(16))
    } else if name.ends_with("_t64") {
        (n.div_ceil(64), m.div_ceil(64))
    } else {
        (n.div_ceil(128), m.div_ceil(64))
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), w.t.binding(), y.binding()],
        &[
            &u32_bytes(m),
            &u32_bytes(n),
            &u32_bytes(k),
            &u32_bytes(w.row_bytes),
            &u32_bytes(ldx),
            &u32_bytes(ldy),
            &u32_bytes(y_col_off),
            &u32_bytes(out_bf16),
        ],
        Grid::Threadgroups {
            groups: (groups_x, groups_y, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Whether the `*_i8` (native `unpack8`) variants of the 1-row-per-WG
/// Q8_0 HC down/inject read are used for m <= 3 (`LILY_QG_HC_DOWN_I8=0`
/// falls back to the biased-FP16 decode variants). Default on: the
/// unrolled-k m<=3 variants win 4-13% min on M5 Max in interleaved ABBA;
/// the non-unrolled m>=4 variants do not, so those keep the baseline.
fn hc_down_r1_i8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LILY_QG_HC_DOWN_I8").ok().as_deref() != Some("0"))
}

/// The hyper-connection read of `m` (<= 4) rows over F16 or Q8_0 down/inject
/// mixers and F16, Q8_0, Q4_K, Q5_K, or Q6_K up mixers, fused in two kernels
/// (decode and verify passes): `down` (`[m, R]`), `inj` (`[m, NI]`) and
/// `inv_rms` (`[m, G]`) from the normalized stream, then `mixed` (`[m, H]`)
/// from the up logits. The weights: down `[R][G*H]`, inject `[NI][G*H]`
/// (matching down's type), up `[G*H][R]`.
#[allow(clippy::too_many_arguments)]
pub fn hc_read_gguf(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hyper: &Tensor,
    norm: &Tensor,
    down: &QWeight,
    inject: Option<&QWeight>,
    up: &QWeight,
    out_down: &Tensor,
    out_inj: &Tensor,
    inv_rms: &Tensor,
    mixed: &Tensor,
    h: usize,
    g: usize,
    eps: f32,
    w_bias: f32,
    m: usize,
) -> Result<()> {
    let down_q8_r1 = down.ty == GgmlType::Q8_0 && ctx.shader_int8();
    let max_m = if down_q8_r1
        && matches!(
            up.ty,
            GgmlType::Bf16
                | GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
        ) {
        GEMV_MAX_ROWS_WIDE
    } else {
        GEMV_MAX_ROWS
    };
    ensure!((1..=max_m).contains(&m), "fused hc read of {m} rows (max {max_m})");
    ensure!(g > 0 && h > 0, "hc read of {g} x {h}");
    let wide =
        g.checked_mul(h).ok_or_else(|| anyhow::anyhow!("hc read wide overflow"))?;
    let (r, ni) = (down.rows, inject.map_or(0, |w| w.rows));
    ensure!(r > 0, "hc read rank 0");
    if let Some(i) = inject {
        ensure!(
            i.ty == down.ty,
            "fused hc read down ({:?}) and inject ({:?}) types differ",
            down.ty,
            i.ty
        );
    }
    let down_align = match down.ty {
        GgmlType::F16 | GgmlType::Bf16 => 8,
        GgmlType::Q8_0 => 32,
        other => anyhow::bail!("fused hc read down over {other:?}"),
    };
    let up_align = match up.ty {
        GgmlType::F16 | GgmlType::Bf16 => 8,
        GgmlType::Q8_0 => 32,
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => 256,
        other => anyhow::bail!("fused hc read up over {other:?}"),
    };
    ensure!(
        g <= 4 && h.is_multiple_of(down_align) && r.is_multiple_of(up_align),
        "hc read of {g} x {h} (align {down_align}), rank {r} (align {up_align})"
    );
    ensure!(down.cols == wide && up.rows == wide && up.cols == r, "hc read shapes");
    ensure!(inject.is_none_or(|w| w.cols == wide), "hc inject shape");
    for (name, w) in [("down", down), ("up", up)]
        .into_iter()
        .chain(inject.into_iter().map(|i| ("inject", i)))
    {
        let need = w
            .rows
            .checked_mul(w.row_bytes)
            .ok_or_else(|| anyhow::anyhow!("hc read {name} byte size overflow"))?;
        ensure!(
            w.t.byte_len() >= need,
            "hc read {name} backing buffer {} < {need}",
            w.t.byte_len()
        );
    }
    for t in [hyper, norm, out_down, mixed] {
        ensure!(t.dtype() == DType::BF16, "hc read tensors are bfloat");
    }
    ensure!(inv_rms.dtype() == DType::F32, "hc read inv_rms must be F32");
    let need_hyper =
        m.checked_mul(wide).ok_or_else(|| anyhow::anyhow!("hc read hyper overflow"))?;
    let need_down =
        m.checked_mul(r).ok_or_else(|| anyhow::anyhow!("hc read out_down overflow"))?;
    let need_rms =
        m.checked_mul(g).ok_or_else(|| anyhow::anyhow!("hc read inv_rms overflow"))?;
    let need_mixed =
        m.checked_mul(h).ok_or_else(|| anyhow::anyhow!("hc read mixed overflow"))?;
    ensure!(
        hyper.numel() >= need_hyper,
        "hc read hyper {} < {need_hyper}",
        hyper.numel()
    );
    ensure!(norm.numel() >= wide, "hc read norm {} < {wide}", norm.numel());
    ensure!(
        out_down.numel() >= need_down,
        "hc read out_down {} < {need_down}",
        out_down.numel()
    );
    ensure!(
        inv_rms.numel() >= need_rms,
        "hc read inv_rms {} < {need_rms}",
        inv_rms.numel()
    );
    ensure!(
        mixed.numel() >= need_mixed,
        "hc read mixed {} < {need_mixed}",
        mixed.numel()
    );
    if inject.is_some() {
        ensure!(out_inj.dtype() == DType::BF16, "hc read out_inj must be BF16");
        let need_inj = m
            .checked_mul(ni)
            .ok_or_else(|| anyhow::anyhow!("hc read out_inj overflow"))?;
        ensure!(
            out_inj.numel() >= need_inj,
            "hc read out_inj {} < {need_inj}",
            out_inj.numel()
        );
    }
    let inj = inject.unwrap_or(down);
    const DOWN_F16: [&str; 4] = [
        "qg_hc_read_down_f16",
        "qg_hc_read_down_f16_m2",
        "qg_hc_read_down_f16_m3",
        "qg_hc_read_down_f16_m4",
    ];
    const DOWN_BF16: [&str; 4] = [
        "qg_hc_read_down_bf16",
        "qg_hc_read_down_bf16_m2",
        "qg_hc_read_down_bf16_m3",
        "qg_hc_read_down_bf16_m4",
    ];
    const DOWN_Q8: [&str; 4] = [
        "qg_hc_read_down_q8_0",
        "qg_hc_read_down_q8_0_m2",
        "qg_hc_read_down_q8_0_m3",
        "qg_hc_read_down_q8_0_m4",
    ];
    const DOWN_Q8_R1: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_hc_read_down_q8_0_r1",
        "qg_hc_read_down_q8_0_r1_m2",
        "qg_hc_read_down_q8_0_r1_m3",
        "qg_hc_read_down_q8_0_r1_m4",
        "qg_hc_read_down_q8_0_r1_m5",
        "qg_hc_read_down_q8_0_r1_m6",
        "qg_hc_read_down_q8_0_r1_m7",
        "qg_hc_read_down_q8_0_r1_m8",
    ];
    const DOWN_Q8_R1_I8: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_hc_read_down_q8_0_r1_i8",
        "qg_hc_read_down_q8_0_r1_i8_m2",
        "qg_hc_read_down_q8_0_r1_i8_m3",
        "qg_hc_read_down_q8_0_r1_i8_m4",
        "qg_hc_read_down_q8_0_r1_i8_m5",
        "qg_hc_read_down_q8_0_r1_i8_m6",
        "qg_hc_read_down_q8_0_r1_i8_m7",
        "qg_hc_read_down_q8_0_r1_i8_m8",
    ];
    const UP_F16: [&str; 4] = [
        "qg_hc_read_up_mix_f16",
        "qg_hc_read_up_mix_f16_m2",
        "qg_hc_read_up_mix_f16_m3",
        "qg_hc_read_up_mix_f16_m4",
    ];
    const UP_BF16: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_hc_read_up_mix_bf16",
        "qg_hc_read_up_mix_bf16_m2",
        "qg_hc_read_up_mix_bf16_m3",
        "qg_hc_read_up_mix_bf16_m4",
        "qg_hc_read_up_mix_bf16_m5",
        "qg_hc_read_up_mix_bf16_m6",
        "qg_hc_read_up_mix_bf16_m7",
        "qg_hc_read_up_mix_bf16_m8",
    ];
    const UP_Q8: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_hc_read_up_mix_q8_0",
        "qg_hc_read_up_mix_q8_0_m2",
        "qg_hc_read_up_mix_q8_0_m3",
        "qg_hc_read_up_mix_q8_0_m4",
        "qg_hc_read_up_mix_q8_0_m5",
        "qg_hc_read_up_mix_q8_0_m6",
        "qg_hc_read_up_mix_q8_0_m7",
        "qg_hc_read_up_mix_q8_0_m8",
    ];
    const UP_Q8_I8: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_hc_read_up_mix_q8_0_i8",
        "qg_hc_read_up_mix_q8_0_i8_m2",
        "qg_hc_read_up_mix_q8_0_i8_m3",
        "qg_hc_read_up_mix_q8_0_i8_m4",
        "qg_hc_read_up_mix_q8_0_i8_m5",
        "qg_hc_read_up_mix_q8_0_i8_m6",
        "qg_hc_read_up_mix_q8_0_i8_m7",
        "qg_hc_read_up_mix_q8_0_i8_m8",
    ];
    const UP_Q4K: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_hc_read_up_mix_q4_k",
        "qg_hc_read_up_mix_q4_k_m2",
        "qg_hc_read_up_mix_q4_k_m3",
        "qg_hc_read_up_mix_q4_k_m4",
        "qg_hc_read_up_mix_q4_k_m5",
        "qg_hc_read_up_mix_q4_k_m6",
        "qg_hc_read_up_mix_q4_k_m7",
        "qg_hc_read_up_mix_q4_k_m8",
    ];
    const UP_Q5K: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_hc_read_up_mix_q5_k",
        "qg_hc_read_up_mix_q5_k_m2",
        "qg_hc_read_up_mix_q5_k_m3",
        "qg_hc_read_up_mix_q5_k_m4",
        "qg_hc_read_up_mix_q5_k_m5",
        "qg_hc_read_up_mix_q5_k_m6",
        "qg_hc_read_up_mix_q5_k_m7",
        "qg_hc_read_up_mix_q5_k_m8",
    ];
    const UP_Q6K: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_hc_read_up_mix_q6_k",
        "qg_hc_read_up_mix_q6_k_m2",
        "qg_hc_read_up_mix_q6_k_m3",
        "qg_hc_read_up_mix_q6_k_m4",
        "qg_hc_read_up_mix_q6_k_m5",
        "qg_hc_read_up_mix_q6_k_m6",
        "qg_hc_read_up_mix_q6_k_m7",
        "qg_hc_read_up_mix_q6_k_m8",
    ];
    let down_name = match down.ty {
        GgmlType::F16 => DOWN_F16[m - 1],
        GgmlType::Bf16 => DOWN_BF16[m - 1],
        GgmlType::Q8_0 if down_q8_r1 => {
            if hc_down_r1_i8_enabled() && ctx.shader_int8() && m <= 3 {
                DOWN_Q8_R1_I8[m - 1]
            } else {
                DOWN_Q8_R1[m - 1]
            }
        }
        GgmlType::Q8_0 => DOWN_Q8[m - 1],
        _ => unreachable!(),
    };
    let up_q8_i8 = up.ty == GgmlType::Q8_0 && ctx.shader_int8();
    let up_name = match up.ty {
        GgmlType::F16 => UP_F16[m - 1],
        GgmlType::Bf16 => UP_BF16[m - 1],
        GgmlType::Q8_0 if up_q8_i8 => UP_Q8_I8[m - 1],
        GgmlType::Q8_0 => UP_Q8[m - 1],
        GgmlType::Q4K => UP_Q4K[m - 1],
        GgmlType::Q5K => UP_Q5K[m - 1],
        GgmlType::Q6K => UP_Q6K[m - 1],
        _ => unreachable!(),
    };
    let pipeline = ctx.pipeline(down_name, SOURCE, MslVersion::V3_1)?;
    let down_groups =
        if down.ty == GgmlType::F16 || (down.ty == GgmlType::Q8_0 && !down_q8_r1) {
            (r + ni).div_ceil(2)
        } else {
            r + ni
        };
    pass.dispatch_at(
        &pipeline,
        &[
            hyper.binding(),
            norm.binding(),
            down.t.binding(),
            inj.t.binding(),
            out_down.binding(),
            out_inj.binding(),
            inv_rms.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(g),
            &u32_bytes(r),
            &u32_bytes(ni),
            &eps.to_ne_bytes(),
            &w_bias.to_ne_bytes(),
            &u32_bytes(down.row_bytes),
            &u32_bytes(inj.row_bytes),
        ],
        Grid::Threadgroups { groups: (down_groups, 1, 1), threadgroup: (32 * g, 1, 1) },
    )?;
    pass.level_barrier(&[out_down, out_inj, inv_rms])?;
    let pipeline = ctx.pipeline(up_name, SOURCE, MslVersion::V3_1)?;
    let up_cols_per_tg =
        if matches!(up.ty, GgmlType::Bf16 | GgmlType::F16) { 16 } else { 8 };
    let up_tg_threads = 256;
    pass.dispatch_at(
        &pipeline,
        &[
            up.t.binding(),
            out_down.binding(),
            hyper.binding(),
            norm.binding(),
            inv_rms.binding(),
            mixed.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(g),
            &u32_bytes(r),
            &u32_bytes(up.row_bytes),
            &w_bias.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(up_cols_per_tg), 1, 1),
            threadgroup: (up_tg_threads, 1, 1),
        },
    )
}

/// Fused prefill hyper-connection down projection + scaled SiLU on 8x8x8
/// native BF16 cooperative matrices (`vulkan/qwen_gguf_m8.comp`) over Q8_0 or
/// contiguous BF16 down weights using a 32x128 tile (128 threads, 4 subgroups)
/// to saturate narrow `R`-column projections and skip the `out.down` round-trip.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn hc_down_silu_prefill_m8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hn: &Tensor,
    down: &QWeight,
    out_act: &Tensor,
    m: usize,
    inv_g: f32,
) -> Result<()> {
    let (r, k) = (down.rows, down.cols);
    ensure!(
        m > 0 && r > 0 && k > 0 && k.is_multiple_of(32),
        "hc prefill down m8 m={m} r={r} k={k}"
    );
    let kernel = match down.ty {
        GgmlType::Q8_0 => "qg_hc_down_silu_prefill_q8_0_m8",
        GgmlType::Bf16 => {
            let row_bytes = k.checked_mul(2).ok_or_else(|| {
                anyhow::anyhow!("hc prefill down m8 row_bytes overflow")
            })?;
            ensure!(
                down.row_bytes == row_bytes,
                "hc prefill down m8 BF16 must be contiguous"
            );
            "qg_hc_down_silu_prefill_bf16_m8"
        }
        other => anyhow::bail!("hc prefill down m8 unsupported type {other:?}"),
    };
    ensure!(
        u32::try_from(m).is_ok()
            && u32::try_from(r).is_ok()
            && u32::try_from(k).is_ok()
            && u32::try_from(down.row_bytes).is_ok(),
        "hc prefill down m8 dimensions exceed u32"
    );
    let need_down_bytes = r
        .checked_mul(down.row_bytes)
        .ok_or_else(|| anyhow::anyhow!("hc prefill down m8 bytes overflow"))?;
    ensure!(
        down.t.byte_len() >= need_down_bytes,
        "hc prefill down m8 buffer {} < {need_down_bytes}",
        down.t.byte_len()
    );
    let need_hn =
        m.checked_mul(k).ok_or_else(|| anyhow::anyhow!("hc prefill hn overflow"))?;
    let need_act =
        m.checked_mul(r).ok_or_else(|| anyhow::anyhow!("hc prefill act overflow"))?;
    ensure!(hn.dtype() == DType::BF16 && hn.numel() >= need_hn, "hc prefill hn");
    ensure!(
        out_act.dtype() == DType::BF16 && out_act.numel() >= need_act,
        "hc prefill act"
    );
    ensure!(
        hn.binding().1.is_multiple_of(4) && out_act.binding().1.is_multiple_of(4),
        "hc prefill down m8 requires 4-byte aligned hn/out_act bindings"
    );
    crate::kernels::ensure_disjoint(out_act, &down.t, "hc_down_silu_prefill_m8")?;
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[hn.binding(), down.t.binding(), out_act.binding()],
        &[
            &u32_bytes(m),
            &u32_bytes(r),
            &u32_bytes(k),
            &u32_bytes(down.row_bytes),
            &inv_g.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (r.div_ceil(128), m.div_ceil(32), 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Fused prefill hyper-connection up projection + sigmoid stream mix on
/// 8x8x8 native BF16 cooperative matrices (`vulkan/qwen_gguf_m8.comp`) over
/// Q8_0 or contiguous BF16 up weights, avoiding the `[M, G * H]` intermediate
/// DRAM write and read.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn hc_up_mix_prefill_m8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    act: &Tensor,
    up: &QWeight,
    hyper_n: &Tensor,
    mixed: &Tensor,
    m: usize,
    h: usize,
    g: usize,
) -> Result<()> {
    let r = up.cols;
    ensure!(m > 0 && g > 0 && g <= 4, "hc prefill up m8 m={m} g={g}");
    let kernel = match up.ty {
        GgmlType::Q8_0 => "qg_hc_up_mix_prefill_q8_0_m8",
        GgmlType::Bf16 => {
            let row_bytes = r.checked_mul(2).ok_or_else(|| {
                anyhow::anyhow!("hc prefill up m8 row_bytes overflow")
            })?;
            ensure!(
                up.row_bytes == row_bytes,
                "hc prefill up m8 BF16 must be contiguous"
            );
            "qg_hc_up_mix_prefill_bf16_m8"
        }
        other => anyhow::bail!("hc prefill up m8 unsupported type {other:?}"),
    };
    let wide = g
        .checked_mul(h)
        .ok_or_else(|| anyhow::anyhow!("hc prefill up m8 wide overflow"))?;
    ensure!(
        h > 0
            && h.is_multiple_of(32)
            && r > 0
            && r.is_multiple_of(32)
            && up.rows == wide,
        "hc prefill up m8 shapes H={h} G={g} R={r} rows={}",
        up.rows
    );
    ensure!(
        u32::try_from(m).is_ok()
            && u32::try_from(h).is_ok()
            && u32::try_from(g).is_ok()
            && u32::try_from(r).is_ok()
            && u32::try_from(wide).is_ok()
            && u32::try_from(up.row_bytes).is_ok(),
        "hc prefill up m8 dimensions exceed u32"
    );
    let need_up_bytes = up
        .rows
        .checked_mul(up.row_bytes)
        .ok_or_else(|| anyhow::anyhow!("hc prefill up m8 bytes overflow"))?;
    ensure!(
        up.t.byte_len() >= need_up_bytes,
        "hc prefill up m8 buffer {} < {need_up_bytes}",
        up.t.byte_len()
    );
    let need_act =
        m.checked_mul(r).ok_or_else(|| anyhow::anyhow!("hc prefill act overflow"))?;
    let need_hn = m
        .checked_mul(wide)
        .ok_or_else(|| anyhow::anyhow!("hc prefill hyper_n overflow"))?;
    let need_mixed =
        m.checked_mul(h).ok_or_else(|| anyhow::anyhow!("hc prefill mixed overflow"))?;
    ensure!(act.dtype() == DType::BF16 && act.numel() >= need_act, "hc prefill act");
    ensure!(
        hyper_n.dtype() == DType::BF16 && hyper_n.numel() >= need_hn,
        "hc prefill hyper_n"
    );
    ensure!(
        mixed.dtype() == DType::BF16 && mixed.numel() >= need_mixed,
        "hc prefill mixed"
    );
    ensure!(
        act.binding().1.is_multiple_of(4)
            && hyper_n.binding().1.is_multiple_of(4)
            && mixed.binding().1.is_multiple_of(4),
        "hc prefill up m8 requires 4-byte aligned act/hyper_n/mixed bindings"
    );
    crate::kernels::ensure_disjoint(mixed, &up.t, "hc_up_mix_prefill_m8")?;
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[act.binding(), up.t.binding(), hyper_n.binding(), mixed.binding()],
        &[
            &u32_bytes(m),
            &u32_bytes(h),
            &u32_bytes(g),
            &u32_bytes(r),
            &u32_bytes(up.row_bytes),
        ],
        Grid::Threadgroups {
            groups: (h / 32, m.div_ceil(64), 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Fused prefill hyper-connection up projection + sigmoid stream mix on the
/// matrix units (`vulkan/qwen_gguf_gemm.comp`) over contiguous BF16 up
/// weights, avoiding the `[M, G * H]` intermediate write and read.
#[allow(clippy::too_many_arguments)]
pub fn hc_up_mix_prefill_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    act: &Tensor,
    up: &QWeight,
    hyper_n: &Tensor,
    mixed: &Tensor,
    m: usize,
    h: usize,
    g: usize,
) -> Result<()> {
    let r = up.cols;
    ensure!(m > 0 && g > 0 && g <= 4, "hc prefill up m={m} g={g}");
    let row_bytes = r
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("hc prefill up row_bytes overflow"))?;
    ensure!(
        up.ty == GgmlType::Bf16 && up.row_bytes == row_bytes,
        "hc prefill up must be contiguous BF16"
    );
    let wide = g
        .checked_mul(h)
        .ok_or_else(|| anyhow::anyhow!("hc prefill up wide overflow"))?;
    ensure!(
        h > 0
            && h.is_multiple_of(64)
            && r > 0
            && r.is_multiple_of(16)
            && up.rows == wide,
        "hc prefill up shapes H={h} G={g} R={r} rows={}",
        up.rows
    );
    ensure!(
        u32::try_from(m).is_ok()
            && u32::try_from(h).is_ok()
            && u32::try_from(g).is_ok()
            && u32::try_from(r).is_ok()
            && u32::try_from(wide).is_ok(),
        "hc prefill up dimensions exceed u32"
    );
    let need_up_bytes = up
        .rows
        .checked_mul(up.row_bytes)
        .ok_or_else(|| anyhow::anyhow!("hc prefill up bytes overflow"))?;
    ensure!(
        up.t.byte_len() >= need_up_bytes,
        "hc prefill up buffer {} < {need_up_bytes}",
        up.t.byte_len()
    );
    let need_act =
        m.checked_mul(r).ok_or_else(|| anyhow::anyhow!("hc prefill act overflow"))?;
    let need_hn = m
        .checked_mul(wide)
        .ok_or_else(|| anyhow::anyhow!("hc prefill hyper_n overflow"))?;
    let need_mixed =
        m.checked_mul(h).ok_or_else(|| anyhow::anyhow!("hc prefill mixed overflow"))?;
    ensure!(act.dtype() == DType::BF16 && act.numel() >= need_act, "hc prefill act");
    ensure!(
        hyper_n.dtype() == DType::BF16 && hyper_n.numel() >= need_hn,
        "hc prefill hyper_n"
    );
    ensure!(
        mixed.dtype() == DType::BF16 && mixed.numel() >= need_mixed,
        "hc prefill mixed"
    );
    let pipeline =
        ctx.pipeline("qg_hc_up_mix_prefill_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[act.binding(), up.t.binding(), hyper_n.binding(), mixed.binding()],
        &[&u32_bytes(m), &u32_bytes(h), &u32_bytes(g), &u32_bytes(r)],
        Grid::Threadgroups {
            groups: (h / 64, m.div_ceil(16), 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// The hyper-connection read of `m` (<= 4) rows over F16 mixers (wrapper over
/// [`hc_read_gguf`]).
#[allow(clippy::too_many_arguments)]
pub fn hc_read_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hyper: &Tensor,
    norm: &Tensor,
    down: &QWeight,
    inject: Option<&QWeight>,
    up: &QWeight,
    out_down: &Tensor,
    out_inj: &Tensor,
    inv_rms: &Tensor,
    mixed: &Tensor,
    h: usize,
    g: usize,
    eps: f32,
    w_bias: f32,
    m: usize,
) -> Result<()> {
    ensure!(down.ty == GgmlType::F16, "fused hc read over {:?}", down.ty);
    hc_read_gguf(
        ctx, pass, hyper, norm, down, inject, up, out_down, out_inj, inv_rms, mixed, h,
        g, eps, w_bias, m,
    )
}

/// Fused prefill hyper-connection transition (`qg_hc_inject_rmsnorm_inj_q8_0`):
/// applies `hc_inject_bf16` in place to `hyper`, runs `rmsnorm_grouped_bf16`
/// into `out_hn`, and computes the next Q8_0 `inject` projection into `out_inj`
/// (which may alias `prev_inj` only when `g == ni` at the exact same offset) in
/// a single pass. Accumulates exact `Q8_0` products (`d * sum(q * y)` in F32),
/// matching decode `qg_hc_read_down_q8_0` and the CPU reference rather than the
/// staged M5 prefill `dequant_q8_0 -> BF16 -> matmul` weight truncation.
/// Requires `h % 32 == 0`, `h <= 2048`, `g <= 4`, `inject.rows <= 4`, and
/// 4-byte-aligned BF16 buffers.
#[allow(clippy::too_many_arguments)]
pub fn hc_inject_rmsnorm_inj_q8_0(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hyper: &Tensor,
    branch: &Tensor,
    prev_inj: &Tensor,
    norm: &Tensor,
    inject: &QWeight,
    out_hn: &Tensor,
    out_inj: &Tensor,
    h: usize,
    g: usize,
    eps: f32,
    w_bias: f32,
    m: usize,
) -> Result<()> {
    let wide =
        g.checked_mul(h).ok_or_else(|| anyhow::anyhow!("hc transition overflow"))?;
    let ni = inject.rows;
    ensure!(
        m > 0
            && h > 0
            && h <= 2048
            && h.is_multiple_of(32)
            && (1..=4).contains(&g)
            && (1..=4).contains(&ni)
            && inject.ty == GgmlType::Q8_0
            && inject.cols == wide,
        "hc_inject_rmsnorm_inj_q8_0 invalid shape m={m} h={h} g={g} ni={ni} ty={:?}",
        inject.ty
    );
    ensure!(
        hyper.dtype() == DType::BF16
            && branch.dtype() == DType::BF16
            && prev_inj.dtype() == DType::BF16
            && norm.dtype() == DType::BF16
            && out_hn.dtype() == DType::BF16
            && out_inj.dtype() == DType::BF16,
        "hc_inject_rmsnorm_inj_q8_0 expects BF16 tensors"
    );
    ensure!(
        hyper.numel() >= m * wide
            && branch.numel() >= m * h
            && prev_inj.numel() >= m * g
            && norm.numel() == wide
            && out_hn.numel() >= m * wide
            && out_inj.numel() >= m * ni,
        "hc_inject_rmsnorm_inj_q8_0 buffer too small"
    );
    ensure!(
        inject.t.byte_len() >= ni * inject.row_bytes,
        "hc_inject_rmsnorm_inj_q8_0 inject buffer too small"
    );
    ensure!(
        hyper.binding().1.is_multiple_of(4)
            && branch.binding().1.is_multiple_of(4)
            && norm.binding().1.is_multiple_of(4)
            && out_hn.binding().1.is_multiple_of(4),
        "hc_inject_rmsnorm_inj_q8_0 requires 4-byte-aligned hyper/branch/norm/out_hn buffers"
    );
    let overlaps_bytes =
        |a: &Tensor, a_bytes: usize, b: &Tensor, b_bytes: usize| -> bool {
            let (ab, ao) = a.binding();
            let (bb, bo) = b.binding();
            std::ptr::eq(ab, bb) && ao < bo + b_bytes && bo < ao + a_bytes
        };
    let overlaps = |a: &Tensor, a_elems: usize, b: &Tensor, b_elems: usize| -> bool {
        overlaps_bytes(a, a_elems * 2, b, b_elems * 2)
    };
    if overlaps(prev_inj, m * g, out_inj, m * ni) {
        let (_, prev_off) = prev_inj.binding();
        let (_, out_off) = out_inj.binding();
        ensure!(
            prev_off == out_off && g == ni,
            "hc_inject_rmsnorm_inj_q8_0 overlapping prev_inj/out_inj requires exact equal-stride alias (g={g}, ni={ni})"
        );
    }
    let inj_bytes = ni * inject.row_bytes;
    ensure!(
        !overlaps(hyper, m * wide, out_hn, m * wide)
            && !overlaps(branch, m * h, hyper, m * wide)
            && !overlaps(branch, m * h, out_hn, m * wide)
            && !overlaps(branch, m * h, out_inj, m * ni)
            && !overlaps(hyper, m * wide, out_inj, m * ni)
            && !overlaps(out_hn, m * wide, out_inj, m * ni)
            && !overlaps(prev_inj, m * g, hyper, m * wide)
            && !overlaps(prev_inj, m * g, out_hn, m * wide)
            && !overlaps(norm, wide, hyper, m * wide)
            && !overlaps(norm, wide, out_hn, m * wide)
            && !overlaps(norm, wide, out_inj, m * ni)
            && !overlaps_bytes(&inject.t, inj_bytes, hyper, m * wide * 2)
            && !overlaps_bytes(&inject.t, inj_bytes, out_hn, m * wide * 2)
            && !overlaps_bytes(&inject.t, inj_bytes, out_inj, m * ni * 2),
        "hc_inject_rmsnorm_inj_q8_0 disallows overlapping output/input buffers other than exact prev_inj == out_inj"
    );
    let inv_g = 1.0 / g as f32;
    let pipeline =
        ctx.pipeline("qg_hc_inject_rmsnorm_inj_q8_0", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            hyper.binding(),
            branch.binding(),
            prev_inj.binding(),
            norm.binding(),
            inject.t.binding(),
            out_hn.binding(),
            out_inj.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(g),
            &u32_bytes(ni),
            &u32_bytes(inject.row_bytes),
            &eps.to_ne_bytes(),
            &w_bias.to_ne_bytes(),
            &inv_g.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused prefill `rmsnorm_grouped_bf16` + Q8_0 `inject` projection
/// (`qg_rmsnorm_grouped_inj_q8_0`) when no preceding `hc_inject_bf16` is fused.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_grouped_inj_q8_0(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hyper: &Tensor,
    norm: &Tensor,
    inject: &QWeight,
    out_hn: &Tensor,
    out_inj: &Tensor,
    h: usize,
    g: usize,
    eps: f32,
    w_bias: f32,
    m: usize,
) -> Result<()> {
    let wide =
        g.checked_mul(h).ok_or_else(|| anyhow::anyhow!("hc norm+inj overflow"))?;
    let ni = inject.rows;
    ensure!(
        m > 0
            && h > 0
            && h <= 2048
            && h.is_multiple_of(32)
            && (1..=4).contains(&g)
            && (1..=4).contains(&ni)
            && inject.ty == GgmlType::Q8_0
            && inject.cols == wide,
        "rmsnorm_grouped_inj_q8_0 invalid shape m={m} h={h} g={g} ni={ni} ty={:?}",
        inject.ty
    );
    ensure!(
        hyper.dtype() == DType::BF16
            && norm.dtype() == DType::BF16
            && out_hn.dtype() == DType::BF16
            && out_inj.dtype() == DType::BF16,
        "rmsnorm_grouped_inj_q8_0 expects BF16 tensors"
    );
    ensure!(
        hyper.numel() >= m * wide
            && norm.numel() == wide
            && out_hn.numel() >= m * wide
            && out_inj.numel() >= m * ni,
        "rmsnorm_grouped_inj_q8_0 buffer too small"
    );
    ensure!(
        inject.t.byte_len() >= ni * inject.row_bytes,
        "rmsnorm_grouped_inj_q8_0 inject buffer too small"
    );
    ensure!(
        hyper.binding().1.is_multiple_of(4)
            && norm.binding().1.is_multiple_of(4)
            && out_hn.binding().1.is_multiple_of(4),
        "rmsnorm_grouped_inj_q8_0 requires 4-byte-aligned hyper/norm/out_hn buffers"
    );
    let overlaps_bytes =
        |a: &Tensor, a_bytes: usize, b: &Tensor, b_bytes: usize| -> bool {
            let (ab, ao) = a.binding();
            let (bb, bo) = b.binding();
            std::ptr::eq(ab, bb) && ao < bo + b_bytes && bo < ao + a_bytes
        };
    let overlaps = |a: &Tensor, a_elems: usize, b: &Tensor, b_elems: usize| -> bool {
        overlaps_bytes(a, a_elems * 2, b, b_elems * 2)
    };
    let inj_bytes = ni * inject.row_bytes;
    ensure!(
        !overlaps(hyper, m * wide, out_hn, m * wide)
            && !overlaps(hyper, m * wide, out_inj, m * ni)
            && !overlaps(out_hn, m * wide, out_inj, m * ni)
            && !overlaps(norm, wide, out_hn, m * wide)
            && !overlaps(norm, wide, out_inj, m * ni)
            && !overlaps_bytes(&inject.t, inj_bytes, out_hn, m * wide * 2)
            && !overlaps_bytes(&inject.t, inj_bytes, out_inj, m * ni * 2),
        "rmsnorm_grouped_inj_q8_0 disallows overlapping output/input buffers"
    );
    let pipeline =
        ctx.pipeline("qg_rmsnorm_grouped_inj_q8_0", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            hyper.binding(),
            norm.binding(),
            inject.t.binding(),
            out_hn.binding(),
            out_inj.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(g),
            &u32_bytes(ni),
            &u32_bytes(inject.row_bytes),
            &eps.to_ne_bytes(),
            &w_bias.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Requantizes a GGUF matrix (`Q6_K`, `Q8_0`, `BF16`, or `F16`) on the GPU
/// into an affine 4-bit [`crate::weights::QuantWeights`] (`group_size = 64`),
/// used to give GGUF checkpoints a fast 4-bit draft LM head at load time.
#[cfg(target_os = "linux")]
pub fn quantize_affine_q4_g64(
    ctx: &MetalContext,
    w: &QWeight,
) -> Result<crate::weights::QuantWeights> {
    ensure!(
        w.cols > 0 && w.cols.is_multiple_of(64),
        "quantize_affine_q4_g64 requires cols % 64 == 0 (got {})",
        w.cols
    );
    let kernel = match w.ty {
        GgmlType::Q6K => {
            ensure!(
                w.cols.is_multiple_of(256),
                "Q6_K quantize_affine_q4_g64 requires cols % 256 == 0 (got {})",
                w.cols
            );
            "qg_quantize_affine_q4_g64_q6_k"
        }
        GgmlType::Q8_0 => "qg_quantize_affine_q4_g64_q8_0",
        GgmlType::Bf16 => "qg_quantize_affine_q4_g64_bf16",
        GgmlType::F16 => "qg_quantize_affine_q4_g64_f16",
        other => anyhow::bail!("quantize_affine_q4_g64 unsupported type {other:?}"),
    };
    let groups = w.cols / 64;
    let words = w.cols / 8;
    let codes = Tensor::zeros(ctx, &[w.rows, words], DType::U32)?;
    let scales = Tensor::zeros(ctx, &[w.rows, groups], DType::BF16)?;
    let biases = Tensor::zeros(ctx, &[w.rows, groups], DType::BF16)?;
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    let pass = ctx.begin_concurrent()?;
    pass.dispatch_at(
        &pipeline,
        &[w.t.binding(), codes.binding(), scales.binding(), biases.binding()],
        &[&u32_bytes(w.rows), &u32_bytes(w.cols), &u32_bytes(w.row_bytes)],
        Grid::Threadgroups {
            groups: (w.rows.div_ceil(8), groups, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.end()?.commit()?.wait()?;
    Ok(crate::weights::QuantWeights {
        codes,
        scales,
        biases,
        group_size: 64,
        bits: 4,
        lora: None,
    })
}

/// Fast 3-dispatch SIMT Q8_0 hyper-connection read for `m = 1..=8`:
/// 1. Parallel per-`(row, stream)` optional `hc_inject` + grouped RMSNorm -> `out_hn`
/// 2. Fused Q8_0 `down` (+ `silu_scaled`) and optional `inject` over `out_hn`
///    (64t/WG = 32 lanes/row, zero shared memory, zero `barrier()`)
/// 3. Fused Q8_0 `up` + sigmoid stream mix over `out_act` (`vec4` shared cache)
///    and `out_hn` (128t/WG = 4 lanes/col, 32 cols/WG).
///
/// Avoids recomputing `RMSNorm` 260× per HC and eliminates separate `hc_inject`
/// and `silu_scaled` dispatches.
#[cfg(target_os = "linux")]
pub fn hc_read_fast_supports(
    ctx: &MetalContext,
    down: &QWeight,
    up: &QWeight,
    inject: Option<&QWeight>,
    h: usize,
    g: usize,
) -> bool {
    let wide = g * h;
    let r = down.rows;
    if h == 0
        || h > 2048
        || !h.is_multiple_of(32)
        || !(1..=4).contains(&g)
        || r == 0
        || r > 512
    {
        return false;
    }
    if down.cols != wide || up.rows != wide || up.cols != r {
        return false;
    }
    if inject.is_some_and(|i| i.ty != down.ty || i.cols != wide || i.rows > 8) {
        return false;
    }
    let down_ok = match down.ty {
        GgmlType::Q8_0 => ctx.shader_int8() && r.is_multiple_of(32),
        GgmlType::Bf16 => r.is_multiple_of(32),
        GgmlType::Q5K => wide.is_multiple_of(256) && r.is_multiple_of(32),
        _ => false,
    };
    let up_ok = match up.ty {
        GgmlType::Q8_0 => ctx.shader_int8() && r.is_multiple_of(32),
        GgmlType::Bf16 => r.is_multiple_of(32),
        GgmlType::Q5K => r.is_multiple_of(256),
        _ => false,
    };
    down_ok && up_ok
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum CmatHcMode {
    Off,
    /// Default: NAX HC down (`n8_sk32`, 1024t/WG when supported, else `n8_sk16`) and NAX HC up.
    Sk32,
    /// `LILY_QG_CMAT_HC=sk16`: NAX HC down (`n8_sk16`, 512t/WG) and NAX HC up for A/B testing.
    Sk16,
    /// `LILY_QG_CMAT_HC=up`: NAX HC up only, keeping G16 scalar HC down for A/B testing.
    UpOnly,
}

#[cfg(target_os = "linux")]
fn cmat_hc_mode() -> CmatHcMode {
    static MODE: std::sync::OnceLock<CmatHcMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LILY_QG_CMAT_HC").ok().as_deref() {
        Some("0") => CmatHcMode::Off,
        Some("sk16") => CmatHcMode::Sk16,
        Some("up") => CmatHcMode::UpOnly,
        _ => CmatHcMode::Sk32,
    })
}

#[cfg(target_os = "linux")]
fn cmat_hc_down_select(
    ctx: &MetalContext,
    down: &QWeight,
    inject: Option<&QWeight>,
    out_hn: &Tensor,
    k: usize,
    m: usize,
) -> Option<(&'static str, usize, usize)> {
    let mode = cmat_hc_mode();
    if matches!(mode, CmatHcMode::Off | CmatHcMode::UpOnly)
        || !ctx.matrix_units()
        || !(1..=GEMV_MAX_ROWS_CMAT).contains(&m)
        || ctx.max_workgroup_invocations() < 512
        || !out_hn.binding().1.is_multiple_of(4)
        || u32::try_from(k).is_err()
        || u32::try_from(down.rows).is_err()
    {
        return None;
    }
    let use_sk32 = mode == CmatHcMode::Sk32 && ctx.max_workgroup_invocations() >= 1024;
    let tg = if use_sk32 { 1024 } else { 512 };
    let max_n = down.rows.max(inject.map_or(0, |i| i.rows));
    match down.ty {
        GgmlType::Q8_0 => {
            if k < 32 || !k.is_multiple_of(32) {
                return None;
            }
            let rb = (k / 32).checked_mul(34)?;
            if u32::try_from(rb).is_err()
                || down.row_bytes != rb
                || !down.t.binding().1.is_multiple_of(2)
                || inject.is_some_and(|i| {
                    i.ty != GgmlType::Q8_0
                        || i.row_bytes != rb
                        || !i.t.binding().1.is_multiple_of(2)
                        || u32::try_from(i.rows).is_err()
                })
            {
                return None;
            }
            let x_ok = GEMV_MAX_ROWS_CMAT
                .checked_mul(k / 4)
                .and_then(|v| i32::try_from(v).ok())
                .is_some();
            let w_ok =
                max_n.checked_mul(rb / 2).and_then(|v| i32::try_from(v).ok()).is_some();
            if !(x_ok && w_ok) {
                return None;
            }
            let name = if use_sk32 {
                "qg_cmat_hc_down_silu_q8_0_n8_sk32"
            } else {
                "qg_cmat_hc_down_silu_q8_0_n8_sk16"
            };
            Some((name, 8, tg))
        }
        GgmlType::Bf16 => {
            if k < 64 || !k.is_multiple_of(64) {
                return None;
            }
            let rb = k.checked_mul(2)?;
            if u32::try_from(rb).is_err()
                || down.row_bytes != rb
                || !down.t.binding().1.is_multiple_of(4)
                || inject.is_some_and(|i| {
                    i.ty != GgmlType::Bf16
                        || i.row_bytes != rb
                        || !i.t.binding().1.is_multiple_of(4)
                        || u32::try_from(i.rows).is_err()
                })
            {
                return None;
            }
            let x_ok = GEMV_MAX_ROWS_CMAT
                .checked_mul(k / 8)
                .and_then(|v| i32::try_from(v).ok())
                .is_some();
            let w_ok =
                max_n.checked_mul(k / 8).and_then(|v| i32::try_from(v).ok()).is_some();
            if !(x_ok && w_ok) {
                return None;
            }
            // SK=16 (512t/WG) matches SK=32 at m=8 (14.8 vs 14.9 us) while
            // running 20% faster at m=1 (12.7 vs 15.3 us) for draft steps.
            Some(("qg_cmat_hc_down_silu_bf16_n8_sk16", 8, 512))
        }
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn cmat_hc_up_select(
    ctx: &MetalContext,
    up: &QWeight,
    out_act: &Tensor,
    h: usize,
    g: usize,
    r: usize,
    m: usize,
) -> Option<&'static str> {
    if cmat_hc_mode() == CmatHcMode::Off
        || !ctx.matrix_units()
        || !(1..=GEMV_MAX_ROWS_CMAT).contains(&m)
        || ctx.max_workgroup_invocations() < 128
        || !out_act.binding().1.is_multiple_of(4)
    {
        return None;
    }
    let gh = g.checked_mul(h)?;
    if u32::try_from(h).is_err()
        || u32::try_from(g).is_err()
        || u32::try_from(r).is_err()
        || u32::try_from(gh).is_err()
    {
        return None;
    }
    match up.ty {
        GgmlType::Bf16 => {
            if r < 64 || !r.is_multiple_of(64) {
                return None;
            }
            let rb = r.checked_mul(2)?;
            if u32::try_from(rb).is_err()
                || up.row_bytes != rb
                || !up.t.binding().1.is_multiple_of(4)
            {
                return None;
            }
            let x_ok = GEMV_MAX_ROWS_CMAT
                .checked_mul(r / 8)
                .and_then(|v| i32::try_from(v).ok())
                .is_some();
            let w_ok =
                gh.checked_mul(r / 8).and_then(|v| i32::try_from(v).ok()).is_some();
            (x_ok && w_ok).then_some("qg_cmat_hc_up_mix_hn_bf16")
        }
        GgmlType::Q8_0 => {
            if r < 32 || !r.is_multiple_of(32) {
                return None;
            }
            let rb = (r / 32).checked_mul(34)?;
            if u32::try_from(rb).is_err()
                || up.row_bytes != rb
                || !up.t.binding().1.is_multiple_of(2)
            {
                return None;
            }
            let x_ok = GEMV_MAX_ROWS_CMAT
                .checked_mul(r / 4)
                .and_then(|v| i32::try_from(v).ok())
                .is_some();
            let w_ok =
                gh.checked_mul(rb / 2).and_then(|v| i32::try_from(v).ok()).is_some();
            (x_ok && w_ok).then_some("qg_cmat_hc_up_mix_hn_q8_0")
        }
        _ => None,
    }
}

/// Maximum row count accepted by [`hc_read_fast_q8_0`] for this weight/scratch
/// layout: up to [`GEMV_MAX_ROWS_CMAT`] (16) when both `down` and `up` take the
/// NAX cooperative-matrix HC kernels, else [`GEMV_MAX_ROWS_WIDE`] (8).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn hc_read_fast_max_rows(
    ctx: &MetalContext,
    down: &QWeight,
    up: &QWeight,
    inject: Option<&QWeight>,
    out_hn: &Tensor,
    out_act: &Tensor,
    h: usize,
    g: usize,
) -> usize {
    let Some(wide) = g.checked_mul(h) else {
        return GEMV_MAX_ROWS_WIDE;
    };
    if cmat_hc_down_select(ctx, down, inject, out_hn, wide, GEMV_MAX_ROWS_CMAT)
        .is_some()
        && cmat_hc_up_select(ctx, up, out_act, h, g, down.rows, GEMV_MAX_ROWS_CMAT)
            .is_some()
    {
        GEMV_MAX_ROWS_CMAT
    } else {
        GEMV_MAX_ROWS_WIDE
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn hc_read_fast_q8_0(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hyper: &Tensor,
    prev_branch: Option<&Tensor>,
    norm: &Tensor,
    down: &QWeight,
    inject: Option<&QWeight>,
    up: &QWeight,
    out_hn: &Tensor,
    out_act: &Tensor,
    out_inj: &Tensor,
    mixed: &Tensor,
    h: usize,
    g: usize,
    eps: f32,
    w_bias: f32,
    m: usize,
) -> Result<()> {
    let wide = g * h;
    let r = down.rows;
    let ni = inject.map_or(0, |w| w.rows);
    let inv_g = 1.0f32 / g as f32;
    let max_m = hc_read_fast_max_rows(ctx, down, up, inject, out_hn, out_act, h, g);
    ensure!(
        (1..=max_m).contains(&m) && hc_read_fast_supports(ctx, down, up, inject, h, g),
        "hc_read_fast_q8_0 invalid shape m={m} (max={max_m}) h={h} g={g} r={r} ni={ni} down={:?} up={:?}",
        down.ty,
        up.ty
    );
    let inj_cols = if prev_branch.is_some() { ni.max(g) } else { ni };
    ensure!(
        hyper.numel() >= m * wide
            && norm.numel() >= wide
            && out_hn.numel() >= m * wide
            && out_act.numel() >= m * r
            && out_inj.numel() >= m * inj_cols
            && mixed.numel() >= m * h
            && prev_branch.is_none_or(|b| b.numel() >= m * h),
        "hc_read_fast_q8_0 buffer too small for m={m} h={h} g={g} r={r} ni={ni}"
    );

    // Step 1: optional hc_inject + grouped RMSNorm -> out_hn
    if let Some(branch) = prev_branch {
        let p1 = ctx.pipeline("qg_hc_inject_rmsnorm_fast", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &p1,
            &[
                hyper.binding(),
                branch.binding(),
                out_inj.binding(),
                norm.binding(),
                out_hn.binding(),
            ],
            &[
                &u32_bytes(h),
                &u32_bytes(g),
                &eps.to_ne_bytes(),
                &w_bias.to_ne_bytes(),
                &inv_g.to_ne_bytes(),
            ],
            Grid::Threadgroups { groups: (g, m, 1), threadgroup: (256, 1, 1) },
        )?;
        pass.level_barrier(&[hyper, out_hn])?;
    } else {
        let p1 = ctx.pipeline("qg_rmsnorm_grouped_fast", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &p1,
            &[hyper.binding(), norm.binding(), out_hn.binding()],
            &[&u32_bytes(h), &u32_bytes(g), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
            Grid::Threadgroups { groups: (g, m, 1), threadgroup: (256, 1, 1) },
        )?;
        pass.level_barrier(&[out_hn])?;
    }

    // Step 2: fused Q8_0/BF16/Q5_K down (+ silu_scaled) + optional inject over out_hn
    let inj_w = inject.unwrap_or(down);
    if let Some((down_name, rows_per_wg, tg_threads)) =
        cmat_hc_down_select(ctx, down, inject, out_hn, wide, m)
    {
        let p2 = ctx.pipeline(down_name, SOURCE, MslVersion::V3_1)?;
        let groups = r.div_ceil(rows_per_wg) + ni.div_ceil(rows_per_wg);
        pass.dispatch_at(
            &p2,
            &[
                out_hn.binding(),
                down.t.binding(),
                inj_w.t.binding(),
                out_act.binding(),
                out_inj.binding(),
            ],
            &[
                &u32_bytes(wide),
                &u32_bytes(r),
                &u32_bytes(ni),
                &u32_bytes(m),
                &u32_bytes(down.row_bytes),
                &u32_bytes(inj_w.row_bytes),
                &inv_g.to_ne_bytes(),
            ],
            Grid::Threadgroups {
                groups: (groups, 1, 1),
                threadgroup: (tg_threads, 1, 1),
            },
        )?;
    } else {
        const DOWN_Q8_NAMES: [&str; 8] = [
            "qg_hc_down_silu_q8_0_i8_m1",
            "qg_hc_down_silu_q8_0_i8_m2",
            "qg_hc_down_silu_q8_0_i8_m3",
            "qg_hc_down_silu_q8_0_i8_m4",
            "qg_hc_down_silu_q8_0_i8_m5",
            "qg_hc_down_silu_q8_0_i8_m6",
            "qg_hc_down_silu_q8_0_i8_m7",
            "qg_hc_down_silu_q8_0_i8_m8",
        ];
        const DOWN_BF16_NAMES: [&str; 8] = [
            "qg_hc_down_silu_bf16_m1",
            "qg_hc_down_silu_bf16_m2",
            "qg_hc_down_silu_bf16_m3",
            "qg_hc_down_silu_bf16_m4",
            "qg_hc_down_silu_bf16_m5",
            "qg_hc_down_silu_bf16_m6",
            "qg_hc_down_silu_bf16_m7",
            "qg_hc_down_silu_bf16_m8",
        ];
        const DOWN_Q5K_NAMES: [&str; 8] = [
            "qg_hc_down_silu_q5_k_m1",
            "qg_hc_down_silu_q5_k_m2",
            "qg_hc_down_silu_q5_k_m3",
            "qg_hc_down_silu_q5_k_m4",
            "qg_hc_down_silu_q5_k_m5",
            "qg_hc_down_silu_q5_k_m6",
            "qg_hc_down_silu_q5_k_m7",
            "qg_hc_down_silu_q5_k_m8",
        ];
        let down_name = match down.ty {
            GgmlType::Q8_0 => DOWN_Q8_NAMES[m - 1],
            GgmlType::Bf16 => DOWN_BF16_NAMES[m - 1],
            GgmlType::Q5K => DOWN_Q5K_NAMES[m - 1],
            _ => unreachable!(),
        };
        let p2 = ctx.pipeline(down_name, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &p2,
            &[
                out_hn.binding(),
                down.t.binding(),
                inj_w.t.binding(),
                out_act.binding(),
                out_inj.binding(),
            ],
            &[
                &u32_bytes(wide),
                &u32_bytes(r),
                &u32_bytes(ni),
                &u32_bytes(down.row_bytes),
                &u32_bytes(inj_w.row_bytes),
                &inv_g.to_ne_bytes(),
            ],
            Grid::Threadgroups { groups: (r + ni, 1, 1), threadgroup: (256, 1, 1) },
        )?;
    }
    pass.level_barrier(&[out_act, out_inj])?;

    // Step 3: fused Q8_0/BF16/Q5_K up + sigmoid stream mix over out_act and out_hn
    if let Some(up_name) = cmat_hc_up_select(ctx, up, out_act, h, g, r, m) {
        let p3 = ctx.pipeline(up_name, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &p3,
            &[out_act.binding(), up.t.binding(), out_hn.binding(), mixed.binding()],
            &[
                &u32_bytes(h),
                &u32_bytes(g),
                &u32_bytes(r),
                &u32_bytes(m),
                &u32_bytes(up.row_bytes),
                &inv_g.to_ne_bytes(),
            ],
            Grid::Threadgroups {
                groups: (h.div_ceil(16), 1, 1),
                threadgroup: (128, 1, 1),
            },
        )
    } else {
        const UP_Q8_NAMES: [&str; 8] = [
            "qg_hc_up_mix_hn_q8_0_i8_m1",
            "qg_hc_up_mix_hn_q8_0_i8_m2",
            "qg_hc_up_mix_hn_q8_0_i8_m3",
            "qg_hc_up_mix_hn_q8_0_i8_m4",
            "qg_hc_up_mix_hn_q8_0_i8_m5",
            "qg_hc_up_mix_hn_q8_0_i8_m6",
            "qg_hc_up_mix_hn_q8_0_i8_m7",
            "qg_hc_up_mix_hn_q8_0_i8_m8",
        ];
        const UP_BF16_NAMES: [&str; 8] = [
            "qg_hc_up_mix_hn_bf16_m1",
            "qg_hc_up_mix_hn_bf16_m2",
            "qg_hc_up_mix_hn_bf16_m3",
            "qg_hc_up_mix_hn_bf16_m4",
            "qg_hc_up_mix_hn_bf16_m5",
            "qg_hc_up_mix_hn_bf16_m6",
            "qg_hc_up_mix_hn_bf16_m7",
            "qg_hc_up_mix_hn_bf16_m8",
        ];
        const UP_Q5K_NAMES: [&str; 8] = [
            "qg_hc_up_mix_hn_q5_k_m1",
            "qg_hc_up_mix_hn_q5_k_m2",
            "qg_hc_up_mix_hn_q5_k_m3",
            "qg_hc_up_mix_hn_q5_k_m4",
            "qg_hc_up_mix_hn_q5_k_m5",
            "qg_hc_up_mix_hn_q5_k_m6",
            "qg_hc_up_mix_hn_q5_k_m7",
            "qg_hc_up_mix_hn_q5_k_m8",
        ];
        let up_name = match up.ty {
            GgmlType::Bf16 => UP_BF16_NAMES[m - 1],
            GgmlType::Q5K => UP_Q5K_NAMES[m - 1],
            GgmlType::Q8_0 => UP_Q8_NAMES[m - 1],
            _ => unreachable!(),
        };
        let p3 = ctx.pipeline(up_name, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &p3,
            &[out_act.binding(), up.t.binding(), out_hn.binding(), mixed.binding()],
            &[
                &u32_bytes(h),
                &u32_bytes(g),
                &u32_bytes(r),
                &u32_bytes(up.row_bytes),
                &inv_g.to_ne_bytes(),
            ],
            Grid::Threadgroups {
                groups: (h.div_ceil(8), 1, 1),
                threadgroup: (256, 1, 1),
            },
        )
    }
}

/// Workgroup count in X for [`gemv_affine_q4_g64_sets`] / [`gemv_affine_q4_g64_sets_indirect`].
#[cfg(target_os = "linux")]
pub fn gemv_affine_q4_g64_sets_groups_x(
    sets: &[(&crate::weights::QuantWeights, &Tensor)],
) -> usize {
    sets.iter().map(|(w, _)| w.out_features().div_ceil(32)).sum()
}

/// Fast 1-row affine 4-bit (group_size = 64) GEMV over 1 or 2 weight sets with
/// F32 output (`qg_g16_gemv_q4_g64_sets_m1`, 32 rows/WG, 256 threads/WG).
#[cfg(target_os = "linux")]
pub fn gemv_affine_q4_g64_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&crate::weights::QuantWeights, &Tensor)],
) -> Result<()> {
    gemv_affine_q4_g64_sets_inner(ctx, pass, x, sets, None)
}

/// Indirect-dispatch variant of [`gemv_affine_q4_g64_sets`] driven by a
/// 3-word `[groups_x, 1, 1]` GPU command buffer.
#[cfg(target_os = "linux")]
pub fn gemv_affine_q4_g64_sets_indirect(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&crate::weights::QuantWeights, &Tensor)],
    indirect: &Tensor,
) -> Result<()> {
    gemv_affine_q4_g64_sets_inner(ctx, pass, x, sets, Some(indirect))
}

#[cfg(target_os = "linux")]
fn gemv_affine_q4_g64_sets_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&crate::weights::QuantWeights, &Tensor)],
    indirect: Option<&Tensor>,
) -> Result<()> {
    ensure!(
        (1..=2).contains(&sets.len()),
        "gemv_affine_q4_g64_sets expects 1 or 2 sets"
    );
    let (w0, y0) = sets[0];
    let k = w0.in_features();
    let n0 = w0.out_features();
    ensure!(
        w0.bits == 4
            && w0.group_size == 64
            && k > 0
            && k.is_multiple_of(64)
            && x.dtype() == DType::BF16
            && x.numel() >= k
            && x.binding().1.is_multiple_of(16)
            && y0.dtype() == DType::F32
            && y0.numel() >= n0,
        "gemv_affine_q4_g64_sets invalid set 0"
    );
    let (w1, y1, n1) = if let Some(&(w1, y1)) = sets.get(1) {
        let n1 = w1.out_features();
        ensure!(
            w1.bits == 4
                && w1.group_size == 64
                && w1.in_features() == k
                && y1.dtype() == DType::F32
                && y1.numel() >= n1,
            "gemv_affine_q4_g64_sets invalid set 1"
        );
        (w1, y1, n1)
    } else {
        (w0, y0, 0)
    };
    let pipeline =
        ctx.pipeline("qg_g16_gemv_q4_g64_sets_m1", SOURCE, MslVersion::V3_1)?;
    let bindings = [
        x.binding(),
        w0.codes.binding(),
        w0.scales.binding(),
        w0.biases.binding(),
        y0.binding(),
        w1.codes.binding(),
        w1.scales.binding(),
        w1.biases.binding(),
        y1.binding(),
    ];
    let kb = u32_bytes(k);
    let n0b = u32_bytes(n0);
    let n1b = u32_bytes(n1);
    let params: [&[u8]; 3] = [&kb, &n0b, &n1b];
    let gx = gemv_affine_q4_g64_sets_groups_x(sets);
    if let Some(ind) = indirect {
        ensure!(
            ind.dtype() == DType::U32 && ind.numel() >= 3,
            "gemv_affine_q4_g64_sets_indirect expects U32[3]"
        );
        pass.dispatch_indirect_at(
            &pipeline,
            &bindings,
            &params,
            ind.binding(),
            (gx, 1, 1),
            (256, 1, 1),
        )
    } else {
        pass.dispatch_at(
            &pipeline,
            &bindings,
            &params,
            Grid::Threadgroups { groups: (gx, 1, 1), threadgroup: (256, 1, 1) },
        )
    }
}

/// Whether M5 16x16x16 `SINT8 x SINT8 -> SINT32` Q8_0 dense prefill GEMM is
/// enabled (`LILY_INT8_PREFILL=0`, `LILY_QWEN_I8_PREFILL=0`, or
/// `LILY_QWEN_I8_DENSE=0` disables it).
#[cfg(target_os = "linux")]
pub fn i8_dense_enabled(ctx: &MetalContext) -> bool {
    ctx.matrix16_int8() && qwen_i8_dense_enabled()
}

/// Whether M5 16x16x16 `SINT8 x SINT8 -> SINT32` Q4_K dense prefill GEMM is
/// enabled (`LILY_INT8_PREFILL=0`, `LILY_QWEN_I8_PREFILL=0`, or
/// `LILY_QWEN_I8_DENSE=0` disables it).
#[cfg(target_os = "linux")]
pub fn i8_q4k_dense_enabled(ctx: &MetalContext) -> bool {
    ctx.matrix16_int8() && qwen_i8_dense_enabled()
}

/// Whether `LILY_INT8_PREFILL=1` explicitly forces `I8Q4k` ahead of
/// `Glm53BxToBf16` when `2 * m < K`.
#[cfg(target_os = "linux")]
pub fn i8_q4k_force_before_bx() -> bool {
    env_flag_strict_on("LILY_INT8_PREFILL")
}

/// Whether M5 16x16x16 `SINT8 x SINT8 -> SINT32` grouped Q8_0/Q4_K MoE prefill
/// is enabled (default-on on `ctx.matrix16_int8()`; `LILY_INT8_MOE=0` disables
/// it). Measured +6.2% on J716c M5 Max (`Qwen4-35B-A3B-UD-Q8_K_XL` 4096p ABBA)
/// with bit-identical greedy digest and 17/17 probe token match.
#[cfg(target_os = "linux")]
pub fn i8_moe_enabled(ctx: &MetalContext) -> bool {
    int8_moe_gguf_enabled(GpuCaps::from_ctx(ctx))
}

/// Minimum scratch byte length needed by [`gemm_q4_k_i8_sets`] for `[m, k]`
/// BF16 activations quantized via `i8_quant_bf16_to_g32_b_qs`.
#[cfg(target_os = "linux")]
pub fn gemm_q4_k_i8_scratch_bytes(m: usize, k: usize) -> Option<usize> {
    if !k.is_multiple_of(256) {
        return None;
    }
    crate::kernels::quant::i8_b_qs_scratch_bytes(m, k)
}

/// Optional tile override (`LILY_Q4K_I8_TILE=64|128|256`) for A/B benchmarking
/// `qg_gemm_q4_k_nt_nax_i8_{m64_sg8,m128,m256}` on M5 Max / M5 Ultra.
#[cfg(target_os = "linux")]
fn q4k_i8_tile_override() -> Option<usize> {
    static TILE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *TILE.get_or_init(|| match std::env::var("LILY_Q4K_I8_TILE").ok().as_deref() {
        Some("64") => Some(64),
        Some("128") => Some(128),
        Some("256") => Some(256),
        _ => None,
    })
}

/// Fused cooperative-staged INT8 NAX Q4_K dense prefill GEMM over one or more
/// sibling projections sharing the same BF16 input `a [m, k]`: quantizes `a`
/// once via Splash-rule `i8_quant_bf16_to_g32_b_qs` and dispatches every part
/// directly into its destination columns
/// (`qg_gemm_q4_k_nt_nax_i8_{direct_m16,direct,m64_sg8,m128,m256}`).
#[cfg(target_os = "linux")]
pub fn gemm_q4_k_i8_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&[QWeight], &Tensor)],
    scratch: &Tensor,
) -> Result<()> {
    ensure!(
        ctx.matrix16_int8(),
        "Q4_K i8 GEMM requires 16x16x16 INT8 cooperative matrices"
    );
    ensure!(a.dtype() == DType::BF16 && a.shape().len() == 2, "Q4_K i8 GEMM input");
    let m = a.shape()[0];
    let k = a.shape()[1];
    ensure!(k.is_multiple_of(256), "Q4_K i8 GEMM requires K % 256 == 0 (got {k})");
    let (aq_b, sx_b, qs_b) =
        crate::kernels::quant::quant_bf16_to_i8_g32_b_qs(ctx, pass, a, scratch)?;
    pass.level_barrier(&[scratch])?;
    let min_m256_wgs = if ctx.is_m5_ultra() { 160usize } else { 80usize };
    let tile_ov = q4k_i8_tile_override();
    let mut outs: Vec<&Tensor> = Vec::with_capacity(sets.len());
    for &(parts, c) in sets {
        let ldc: usize = parts.iter().map(|p| p.rows).sum();
        let mut off = 0usize;
        for p in parts {
            ensure!(
                p.ty == GgmlType::Q4K && p.cols == k,
                "Q4_K i8 GEMM weight mismatch"
            );
            ensure!(
                p.t.binding().1.is_multiple_of(2),
                "Q4_K i8 GEMM weight offset must be 2-byte aligned"
            );
            ensure!(
                c.dtype() == DType::BF16 && c.numel() >= m * ldc,
                "Q4_K i8 GEMM output"
            );
            let n = p.rows;
            let (kernel_name, n_per_tg, tg_threads, m_per_tg) = if m <= 16 {
                ("qg_gemm_q4_k_nt_nax_i8_direct_m16", 16usize, 32usize, 16usize)
            } else if m <= 64 {
                ("qg_gemm_q4_k_nt_nax_i8_direct", 64usize, 128usize, 64usize)
            } else if tile_ov == Some(64) {
                ("qg_gemm_q4_k_nt_nax_i8_m64_sg8", 64usize, 256usize, 64usize)
            } else if m >= 256 {
                let use_m256 = match tile_ov {
                    Some(128) => false,
                    Some(256) => true,
                    // On 80-core M5 Ultra, 4N x 1M m128 (32 acc regs, 2x WGs)
                    // beats m256 (64 acc regs) across 1K/4K/8K prefill.
                    _ => {
                        !ctx.is_m5_ultra()
                            && n.div_ceil(64) * m.div_ceil(256) >= min_m256_wgs
                    }
                };
                if use_m256 {
                    ("qg_gemm_q4_k_nt_nax_i8_m256", 64usize, 256usize, 256usize)
                } else {
                    ("qg_gemm_q4_k_nt_nax_i8_m128", 64usize, 256usize, 128usize)
                }
            } else if tile_ov == Some(256) {
                ("qg_gemm_q4_k_nt_nax_i8_m256", 64usize, 256usize, 256usize)
            } else {
                ("qg_gemm_q4_k_nt_nax_i8_m128", 64usize, 256usize, 128usize)
            };
            let gemm_pipe = ctx.pipeline(kernel_name, SOURCE, MslVersion::V4_0)?;
            pass.dispatch_at(
                &gemm_pipe,
                &[aq_b, sx_b, qs_b, p.t.binding(), c.binding()],
                &[
                    &u32_bytes(m),
                    &u32_bytes(n),
                    &u32_bytes(k),
                    &u32_bytes(p.row_bytes),
                    &u32_bytes(ldc),
                    &u32_bytes(off),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(n_per_tg), m.div_ceil(m_per_tg), 1),
                    threadgroup: (tg_threads, 1, 1),
                },
            )?;
            off += p.rows;
        }
        outs.push(c);
    }
    pass.level_barrier(&outs)
}

/// Minimum scratch byte length needed by [`gemm_q5_k_i8_sets`] for `[m, k]`
/// BF16 activations quantized via `i8_quant_bf16_to_g32_b_qs`.
#[cfg(target_os = "linux")]
pub fn gemm_q5_k_i8_scratch_bytes(m: usize, k: usize) -> Option<usize> {
    gemm_q4_k_i8_scratch_bytes(m, k)
}

/// Fused cooperative-staged INT8 NAX Q5_K dense prefill GEMM over one or more
/// sibling projections sharing the same BF16 input `a [m, k]`: quantizes `a`
/// once via Splash-rule `i8_quant_bf16_to_g32_b_qs` and dispatches every part
/// directly into its destination columns
/// (`qg_gemm_q5_k_nt_nax_i8_{direct_m16,direct,m128}`).
#[cfg(target_os = "linux")]
pub fn gemm_q5_k_i8_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&[QWeight], &Tensor)],
    scratch: &Tensor,
) -> Result<()> {
    ensure!(
        ctx.matrix16_int8(),
        "Q5_K i8 GEMM requires 16x16x16 INT8 cooperative matrices"
    );
    ensure!(a.dtype() == DType::BF16 && a.shape().len() == 2, "Q5_K i8 GEMM input");
    let m = a.shape()[0];
    let k = a.shape()[1];
    ensure!(k.is_multiple_of(256), "Q5_K i8 GEMM requires K % 256 == 0 (got {k})");
    let (aq_b, sx_b, qs_b) =
        crate::kernels::quant::quant_bf16_to_i8_g32_b_qs(ctx, pass, a, scratch)?;
    pass.level_barrier(&[scratch])?;
    let mut outs: Vec<&Tensor> = Vec::with_capacity(sets.len());
    for &(parts, c) in sets {
        let ldc: usize = parts.iter().map(|p| p.rows).sum();
        let mut off = 0usize;
        for p in parts {
            ensure!(
                p.ty == GgmlType::Q5K && p.cols == k,
                "Q5_K i8 GEMM weight mismatch"
            );
            ensure!(
                p.t.binding().1.is_multiple_of(2),
                "Q5_K i8 GEMM weight offset must be 2-byte aligned"
            );
            ensure!(
                c.dtype() == DType::BF16 && c.numel() >= m * ldc,
                "Q5_K i8 GEMM output"
            );
            let n = p.rows;
            let (kernel_name, n_per_tg, tg_threads, m_per_tg) = if m <= 16 {
                ("qg_gemm_q5_k_nt_nax_i8_direct_m16", 16usize, 32usize, 16usize)
            } else if m <= 64 {
                ("qg_gemm_q5_k_nt_nax_i8_direct", 64usize, 128usize, 64usize)
            } else {
                ("qg_gemm_q5_k_nt_nax_i8_m128", 64usize, 256usize, 128usize)
            };
            let gemm_pipe = ctx.pipeline(kernel_name, SOURCE, MslVersion::V4_0)?;
            pass.dispatch_at(
                &gemm_pipe,
                &[aq_b, sx_b, qs_b, p.t.binding(), c.binding()],
                &[
                    &u32_bytes(m),
                    &u32_bytes(n),
                    &u32_bytes(k),
                    &u32_bytes(p.row_bytes),
                    &u32_bytes(ldc),
                    &u32_bytes(off),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(n_per_tg), m.div_ceil(m_per_tg), 1),
                    threadgroup: (tg_threads, 1, 1),
                },
            )?;
            off += p.rows;
        }
        outs.push(c);
    }
    pass.level_barrier(&outs)
}

/// Whether [`moe_grouped_i8`] has kernels for `(gate, down)` expert formats.
#[cfg(target_os = "linux")]
fn moe_grouped_i8_kernel_supports(gate: GgmlType, down: GgmlType) -> bool {
    matches!(
        gate,
        GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q2K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq4Xs
    ) && matches!(
        down,
        GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q2K
            | GgmlType::Iq4Xs
    )
}

/// Whether `LILY_QG_MOE_I8_Q2` enables automatic routing of `IQ2_XXS`/`Q2_K`
/// gate/up experts through [`moe_grouped_i8`] (default off while optimizing
/// Qwen3.8-Q2 prefill past the mixed BF16-gate/up + INT8-down baseline;
/// direct [`moe_grouped_i8`] calls still run for unit tests).
#[cfg(target_os = "linux")]
fn moe_i8_q2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LILY_QG_MOE_I8_Q2").ok().as_deref(),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

/// Whether [`moe_grouped_i8`] supports `(gate, down)` expert formats for
/// automatic routing.
#[cfg(target_os = "linux")]
pub fn moe_grouped_i8_supports(gate: GgmlType, down: GgmlType) -> bool {
    let q2 = matches!(gate, GgmlType::Q2K | GgmlType::Iq2Xxs)
        || matches!(down, GgmlType::Q2K | GgmlType::Iq2Xxs);
    moe_grouped_i8_kernel_supports(gate, down) && (!q2 || moe_i8_q2_enabled())
}

/// Minimum bytes needed for the quantized buffer `x_i8_scratch` in
/// [`moe_grouped_i8`] for a specific weight type `ty` (`1.5 * m * k` bytes for
/// `Q2_K`'s per-16 metadata, `1.25 * m * k` bytes for
/// `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ2_XXS`'s per-32 metadata).
#[cfg(target_os = "linux")]
pub fn moe_grouped_i8_x_bytes_for(m: usize, k: usize, ty: GgmlType) -> Option<usize> {
    if !k.is_multiple_of(64) || m == 0 || k == 0 {
        return None;
    }
    let aq = m.checked_mul(k)?;
    let group_elems = if ty == GgmlType::Q2K { 16 } else { 32 };
    let meta = (aq / group_elems).checked_mul(8)?;
    aq.checked_add(meta)
}

/// Minimum bytes needed for the quantized input buffer `x_i8_scratch` in
/// [`moe_grouped_i8`] across all supported formats (returns the per-16
/// `Q2_K` upper bound so callers without weight-type specialization never
/// undersize scratch).
#[cfg(target_os = "linux")]
pub fn moe_grouped_i8_x_bytes(m: usize, k: usize) -> Option<usize> {
    moe_grouped_i8_x_bytes_for(m, k, GgmlType::Q2K)
}

/// Kernel-level format support for [`moe_grouped_mixed_down_i8`] (always
/// enabled for direct unit-test calls regardless of `LILY_QG_MOE_I8_Q2`).
#[cfg(target_os = "linux")]
fn moe_grouped_mixed_down_i8_kernel_supports(gate: GgmlType, down: GgmlType) -> bool {
    grouped_gate_up_name(gate, false).is_some() && down == GgmlType::Q2K
}

/// Whether [`moe_grouped_mixed_down_i8`] supports running BF16-grouped
/// `gate_up` followed by 2x INT8 NAX `Q2_K` `down` for automatic routing
/// (gated behind `LILY_QG_MOE_I8_Q2=1`, default off since BF16 `Q2_K` down
/// is faster on M5 Max).
#[cfg(target_os = "linux")]
pub fn moe_grouped_mixed_down_i8_supports(gate: GgmlType, down: GgmlType) -> bool {
    moe_grouped_mixed_down_i8_kernel_supports(gate, down) && moe_i8_q2_enabled()
}

/// Minimum bytes needed for `act_i8_scratch` in [`moe_grouped_mixed_down_i8`]
/// (`pairs * ff` int8 codes + `(pairs * ff / 16) * 8` metadata bytes).
#[cfg(target_os = "linux")]
pub fn moe_grouped_mixed_down_i8_act_bytes(pairs: usize, ff: usize) -> Option<usize> {
    moe_grouped_i8_x_bytes_for(pairs, ff, GgmlType::Q2K)
}

/// Experts still being loaded when [`moe_grouped_i8`] starts: their entries
/// in `slot_of` are unmapped, and it runs them after the others.
#[cfg(target_os = "linux")]
pub struct LateExperts<'a> {
    /// `U32 [E]`, their slots once `wait` has returned on the GPU.
    pub slots: &'a Tensor,
    /// Encodes the wait for the load.
    pub wait: &'a dyn Fn(&ComputePass<'_>) -> Result<()>,
}

/// Grouped MoE prefill using 16x16x16 `SINT8 x SINT8 -> SINT32` cooperative
/// matrices for GGUF `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q2_K`, and
/// `IQ2_XXS` experts (`qwen_gguf_moe_i8.comp`): quantizes `x` once into
/// `x_i8_scratch` (g32 for `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ2_XXS`, g16
/// for `Q2_K`), fuses `SiLU(gate) * up` + in-register quantization straight
/// into `sc.act` (g32 for `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` down, g16 for
/// `Q2_K` down), runs the raw-int8 down pass over active width `ff` (skipping
/// any padded tail when `ff < down.cols`) into `sc.down`, and finishes with
/// `moe_combine`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_i8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    x_i8_scratch: &Tensor,
    slot_of: Option<&Tensor>,
    late: Option<LateExperts<'_>>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    ensure!(
        ctx.matrix16_int8(),
        "grouped GGUF INT8 MoE requires 16x16x16 INT8 cooperative matrices"
    );
    ensure!(
        late.is_none() || slot_of.is_some(),
        "grouped GGUF INT8 MoE late experts require a slot table"
    );
    ensure!(
        moe_grouped_i8_kernel_supports(gate.ty, down.ty) && gate.ty == up.ty,
        "grouped GGUF INT8 MoE unsupported types gate={:?} up={:?} down={:?}",
        gate.ty,
        up.ty,
        down.ty
    );
    let k_align = |ty: GgmlType| {
        if matches!(
            ty,
            GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Q2K
                | GgmlType::Iq2Xxs
                | GgmlType::Iq4Xs
        ) {
            256usize
        } else {
            64usize
        }
    };
    ensure!(
        gate.cols.is_multiple_of(k_align(gate.ty))
            && down.cols.is_multiple_of(k_align(down.ty))
            && ff <= down.cols
            && ff.is_multiple_of(64)
            && hidden.is_multiple_of(64),
        "grouped GGUF INT8 MoE alignment mismatch ff={ff} down_cols={} hidden={hidden}",
        down.cols
    );
    let x_g16 = gate.ty == GgmlType::Q2K;
    let act_g16 = down.ty == GgmlType::Q2K;
    let need_x = moe_grouped_i8_x_bytes_for(m, gate.cols, gate.ty)
        .ok_or_else(|| anyhow::anyhow!("grouped GGUF INT8 MoE x_i8 overflow"))?;
    ensure!(
        x_i8_scratch.byte_len() >= need_x && x_i8_scratch.binding().1.is_multiple_of(8),
        "grouped GGUF INT8 MoE x_i8 scratch {} < {need_x}",
        x_i8_scratch.byte_len()
    );
    let need_act = moe_grouped_i8_x_bytes_for(sc.capacity, ff, down.ty)
        .ok_or_else(|| anyhow::anyhow!("grouped GGUF INT8 MoE sc.act overflow"))?;
    ensure!(
        sc.act.byte_len() >= need_act && sc.act.binding().1.is_multiple_of(8),
        "grouped GGUF INT8 MoE sc.act {} < {need_act}",
        sc.act.byte_len()
    );
    ensure!(
        gate.t.binding().1.is_multiple_of(2)
            && up.t.binding().1.is_multiple_of(2)
            && down.t.binding().1.is_multiple_of(2),
        "grouped GGUF INT8 MoE weight offsets must be 2-byte aligned"
    );
    let (pairs, n_slots, _) = validate_moe_grouped_routed(
        gate, up, down, ff, hidden, x, sel, sc, slot_of, m, used, experts, false,
    )?;
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * hidden,
        "grouped MoE INT8 output"
    );

    let (x_buf, x_off) = x_i8_scratch.binding();
    let x_i8 = (x_buf, x_off);
    let max_tiles = dispatch_moe_group(
        ctx, pass, sel, sc, slot_of, pairs, experts, n_slots, 64, 1024, true,
    )?;
    let q_grid = Grid::Threadgroups {
        groups: ((gate.cols / 32).div_ceil(16), m.min(32_768), m.div_ceil(32_768)),
        threadgroup: (128, 1, 1),
    };
    if x_g16 {
        let q_pipe =
            ctx.pipeline("qg_quant_bf16_to_i8_g16_row", SOURCE, MslVersion::V4_0)?;
        pass.dispatch_at(
            &q_pipe,
            &[x.binding(), x_i8],
            &[&u32_bytes(m), &u32_bytes(gate.cols), &u32_bytes(gate.cols)],
            q_grid,
        )?;
    } else {
        let q_pipe =
            ctx.pipeline("qg_quant_bf16_to_i8_g32_row", SOURCE, MslVersion::V4_0)?;
        pass.dispatch_at(
            &q_pipe,
            &[x.binding(), x_i8],
            &[&u32_bytes(m), &u32_bytes(gate.cols)],
            q_grid,
        )?;
    }
    pass.memory_barrier()?;

    let gu_name = match (gate.ty, act_g16) {
        (GgmlType::Iq2Xxs, true) => "qg_gemm_moe_gate_up_i8_iq2_xxs",
        (GgmlType::Iq2Xxs, false) => "qg_gemm_moe_gate_up_i8_iq2_xxs_g32",
        (GgmlType::Iq4Xs, true) => "qg_gemm_moe_gate_up_i8_iq4_xs_g16",
        (GgmlType::Iq4Xs, false) => "qg_gemm_moe_gate_up_i8_iq4_xs",
        (GgmlType::Q2K, true) => "qg_gemm_moe_gate_up_i8_q2_k",
        (GgmlType::Q2K, false) => "qg_gemm_moe_gate_up_i8_q2_k_g32",
        (GgmlType::Q4K, true) => "qg_gemm_moe_gate_up_i8_q4_k_g16",
        (GgmlType::Q4K, false) => "qg_gemm_moe_gate_up_i8_q4_k",
        (GgmlType::Q5K, true) => "qg_gemm_moe_gate_up_i8_q5_k_g16",
        (GgmlType::Q5K, false) => "qg_gemm_moe_gate_up_i8_q5_k",
        (GgmlType::Q6K, true) => "qg_gemm_moe_gate_up_i8_q6_k_g16",
        (GgmlType::Q6K, false) => "qg_gemm_moe_gate_up_i8_q6_k",
        (GgmlType::Q8_0, true) => "qg_gemm_moe_gate_up_i8_q8_0_g16",
        (GgmlType::Q8_0, false) => "qg_gemm_moe_gate_up_i8_q8_0",
        (other, _) => anyhow::bail!("grouped GGUF INT8 MoE unsupported gate {other:?}"),
    };
    let dn_name = match down.ty {
        GgmlType::Iq4Xs => "qg_gemm_moe_down_i8_iq4_xs",
        GgmlType::Q2K => "qg_gemm_moe_down_i8_q2_k",
        GgmlType::Q4K => "qg_gemm_moe_down_i8_q4_k",
        GgmlType::Q5K => "qg_gemm_moe_down_i8_q5_k",
        GgmlType::Q6K => "qg_gemm_moe_down_i8_q6_k",
        GgmlType::Q8_0 => "qg_gemm_moe_down_i8_q8_0",
        other => anyhow::bail!("grouped GGUF INT8 MoE unsupported down {other:?}"),
    };
    let gu_pipe = ctx.pipeline(gu_name, SOURCE, MslVersion::V4_0)?;
    let dn_pipe = ctx.pipeline(dn_name, SOURCE, MslVersion::V4_0)?;
    // Both projections of every tile in `sc.tiles`. A tile without a slot
    // writes zeros to its own pair rows only.
    let project = || -> Result<()> {
        pass.dispatch_at(
            &gu_pipe,
            &[
                x_i8,
                gate.t.binding(),
                sc.act.binding(),
                sc.pairs.binding(),
                sc.tiles.binding(),
                sc.tile_count.binding(),
                up.t.binding(),
            ],
            &[
                &u32_bytes(ff),
                &u32_bytes(gate.cols),
                &u32_bytes(gate.row_bytes),
                &u32_bytes(used),
                &u32_bytes(m),
                &u32_bytes(sc.capacity),
            ],
            Grid::Threadgroups {
                groups: (ff / 32, max_tiles, 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.memory_barrier()?;

        pass.dispatch_at(
            &dn_pipe,
            &[
                sc.act.binding(),
                down.t.binding(),
                sc.down.binding(),
                sc.pairs.binding(),
                sc.tiles.binding(),
                sc.tile_count.binding(),
            ],
            &[
                &u32_bytes(hidden),
                &u32_bytes(ff),
                &u32_bytes(down.row_bytes),
                &u32_bytes(sc.capacity),
            ],
            Grid::Threadgroups {
                groups: (hidden / 64, max_tiles, 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.memory_barrier()
    };
    project()?;
    if let Some(late) = late {
        (late.wait)(pass)?;
        GroupTiles { pairs: &sc.pairs, tiles: &sc.tiles, tile_count: &sc.tile_count }
            .dispatch_late(ctx, pass, sel, late.slots, experts, n_slots)?;
        pass.memory_barrier()?;
        project()?;
    }
    moe_combine(ctx, pass, sc, scores, shared, out, m, used, hidden)
}

/// Whether [`moe_grouped_relu2_i8`] has kernels for `(up, down)` experts.
#[cfg(target_os = "linux")]
pub fn moe_grouped_relu2_i8_supports(up: GgmlType, down: GgmlType) -> bool {
    matches!(up, GgmlType::Q8_0 | GgmlType::Iq4Nl)
        && grouped_down_i8_name(down).is_some()
}

#[cfg(target_os = "linux")]
fn grouped_down_i8_name(down: GgmlType) -> Option<&'static str> {
    Some(match down {
        GgmlType::Q8_0 => "qg_gemm_moe_down_i8_q8_0",
        GgmlType::Iq4Nl => "qg_gemm_moe_down_i8_iq4_nl",
        GgmlType::Iq4Xs => "qg_gemm_moe_down_i8_iq4_xs",
        GgmlType::Q4K => "qg_gemm_moe_down_i8_q4_k",
        GgmlType::Q5K => "qg_gemm_moe_down_i8_q5_k",
        GgmlType::Q6K => "qg_gemm_moe_down_i8_q6_k",
        _ => return None,
    })
}

/// [`moe_grouped_relu2`] on 16x16x16 `SINT8 x SINT8 -> SINT32` cooperative
/// matrices (`qwen_gguf_moe_i8.comp`): `x` quantized once per 32 values into
/// `x_i8_scratch`, the up projection's raw int8 codes (Q8_0, IQ4_NL through
/// its table) against it with `relu(u)^2` quantized in-register into
/// `sc.act`, the down projection over those codes into `sc.down`, then
/// [`moe_combine`]. The activations are rounded to int8 codes per 32
/// values where the bfloat path rounds weights to bfloat; the int8 matrix
/// units do twice the bfloat ones' work per cycle.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_relu2_i8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    x_i8_scratch: &Tensor,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    ensure!(
        ctx.matrix16_int8(),
        "grouped INT8 experts need 16x16x16 INT8 cooperative matrices"
    );
    ensure!(
        moe_grouped_relu2_i8_supports(up.ty, down.ty),
        "no grouped INT8 ungated expert kernels for up {:?} and down {:?}",
        up.ty,
        down.ty
    );
    let k_align = |ty: GgmlType| {
        if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs)
        {
            256usize
        } else {
            64usize
        }
    };
    ensure!(
        up.cols.is_multiple_of(64)
            && down.cols.is_multiple_of(k_align(down.ty))
            && ff.is_multiple_of(64)
            && ff <= down.cols
            && hidden.is_multiple_of(64),
        "grouped INT8 ungated experts of {ff} x {} and {hidden} x {}",
        up.cols,
        down.cols
    );
    let need_x = moe_grouped_i8_x_bytes_for(m, up.cols, up.ty)
        .ok_or_else(|| anyhow::anyhow!("grouped INT8 experts: x_i8 overflow"))?;
    ensure!(
        x_i8_scratch.byte_len() >= need_x && x_i8_scratch.binding().1.is_multiple_of(8),
        "grouped INT8 experts: x_i8 scratch {} < {need_x}",
        x_i8_scratch.byte_len()
    );
    let need_act = moe_grouped_i8_x_bytes_for(sc.capacity, ff, down.ty)
        .ok_or_else(|| anyhow::anyhow!("grouped INT8 experts: sc.act overflow"))?;
    ensure!(
        sc.act.byte_len() >= need_act && sc.act.binding().1.is_multiple_of(8),
        "grouped INT8 experts: sc.act {} < {need_act}",
        sc.act.byte_len()
    );
    ensure!(
        up.t.binding().1.is_multiple_of(2) && down.t.binding().1.is_multiple_of(2),
        "grouped INT8 experts: weight offsets must be 2-byte aligned"
    );
    let (pairs, n_slots, _) = validate_moe_grouped_routed(
        up, up, down, ff, hidden, x, sel, sc, None, m, used, experts, false,
    )?;
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * hidden,
        "grouped INT8 experts output"
    );
    let x_i8 = x_i8_scratch.binding();
    let max_tiles = dispatch_moe_group(
        ctx, pass, sel, sc, None, pairs, experts, n_slots, 64, 1024, true,
    )?;
    let q_pipe =
        ctx.pipeline("qg_quant_bf16_to_i8_g32_row", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &q_pipe,
        &[x.binding(), x_i8],
        &[&u32_bytes(m), &u32_bytes(up.cols)],
        Grid::Threadgroups {
            groups: ((up.cols / 32).div_ceil(16), m.min(32_768), m.div_ceil(32_768)),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    let up_name = match up.ty {
        GgmlType::Q8_0 => "qg_gemm_moe_up_relu2_i8_q8_0",
        GgmlType::Iq4Nl => "qg_gemm_moe_up_relu2_i8_iq4_nl",
        other => anyhow::bail!("grouped INT8 ungated up over {other:?}"),
    };
    let up_pipe = ctx.pipeline(up_name, SOURCE, MslVersion::V4_0)?;
    // The gate/up ABI, `up` again at buffer 6 (unread).
    pass.dispatch_at(
        &up_pipe,
        &[
            x_i8,
            up.t.binding(),
            sc.act.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
            up.t.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(up.cols),
            &u32_bytes(up.row_bytes),
            &u32_bytes(used),
            &u32_bytes(m),
            &u32_bytes(sc.capacity),
        ],
        Grid::Threadgroups {
            groups: (ff / 64, max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    let dn_name = grouped_down_i8_name(down.ty)
        .ok_or_else(|| anyhow::anyhow!("grouped INT8 down over {:?}", down.ty))?;
    let dn_pipe = ctx.pipeline(dn_name, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &dn_pipe,
        &[
            sc.act.binding(),
            down.t.binding(),
            sc.down.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(ff),
            &u32_bytes(down.row_bytes),
            &u32_bytes(sc.capacity),
        ],
        Grid::Threadgroups {
            groups: (hidden / 64, max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    moe_combine(ctx, pass, sc, scores, shared, out, m, used, hidden)
}

/// Mixed grouped MoE prefill for non-INT8 `gate_up` (fallback when a BF16
/// grouped `gate_up` type is not handled directly by [`moe_grouped_i8`]) paired
/// with 2x INT8 NAX `Q2_K` `down`: runs the existing BF16 grouped `gate_up`
/// into `sc.act`, quantizes active columns `0..ff` (row stride `down.cols`) to
/// `MAT_I8_G16` in `act_i8_scratch`, runs `qg_gemm_moe_down_i8_q2_k` over
/// `0..ff` (skipping padded tail columns when `ff < down.cols`), and finishes
/// with `moe_combine`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_mixed_down_i8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    ff: usize,
    hidden: usize,
    x: &Tensor,
    sel: &Tensor,
    scores: &Tensor,
    shared: SharedAdd<'_>,
    out: &Tensor,
    sc: &MoeGroupScratch,
    act_i8_scratch: &Tensor,
    slot_of: Option<&Tensor>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    ensure!(
        ctx.matrix16_int8(),
        "mixed grouped GGUF INT8 MoE requires 16x16x16 INT8 cooperative matrices"
    );
    ensure!(
        moe_grouped_mixed_down_i8_kernel_supports(gate.ty, down.ty) && gate.ty == up.ty,
        "mixed grouped GGUF INT8 MoE unsupported types gate={:?} up={:?} down={:?}",
        gate.ty,
        up.ty,
        down.ty
    );
    ensure!(
        gate.cols.is_multiple_of(64)
            && down.cols.is_multiple_of(256)
            && ff <= down.cols
            && ff.is_multiple_of(64)
            && hidden.is_multiple_of(64),
        "mixed grouped GGUF INT8 MoE alignment mismatch ff={ff} down_cols={} hidden={hidden}",
        down.cols
    );
    let (pairs, n_slots, _) = validate_moe_grouped_routed(
        gate, up, down, ff, hidden, x, sel, sc, slot_of, m, used, experts, true,
    )?;
    let need_act = moe_grouped_mixed_down_i8_act_bytes(pairs, ff).ok_or_else(|| {
        anyhow::anyhow!("mixed grouped GGUF INT8 MoE act_i8 overflow")
    })?;
    ensure!(
        act_i8_scratch.byte_len() >= need_act
            && act_i8_scratch.binding().1.is_multiple_of(8),
        "mixed grouped GGUF INT8 MoE act_i8 scratch {} < {need_act}",
        act_i8_scratch.byte_len()
    );
    ensure!(
        down.t.binding().1.is_multiple_of(2),
        "mixed grouped GGUF INT8 MoE down weight offset must be 2-byte aligned"
    );
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * hidden,
        "mixed grouped MoE INT8 output"
    );

    let max_tiles = dispatch_moe_group(
        ctx, pass, sel, sc, slot_of, pairs, experts, n_slots, 64, 1024, true,
    )?;
    pass.memory_barrier()?;
    dispatch_moe_grouped_gate_up(
        ctx, pass, gate, up, down, ff, x, sc, used, max_tiles, false,
    )?;
    pass.memory_barrier()?;

    let act_i8 = act_i8_scratch.binding();
    let q_pipe =
        ctx.pipeline("qg_quant_bf16_to_i8_g16_row", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &q_pipe,
        &[sc.act.binding(), act_i8],
        &[&u32_bytes(pairs), &u32_bytes(ff), &u32_bytes(down.cols)],
        Grid::Threadgroups {
            groups: ((ff / 32).div_ceil(16), pairs.min(32_768), pairs.div_ceil(32_768)),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;

    let dn_pipe = ctx.pipeline("qg_gemm_moe_down_i8_q2_k", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &dn_pipe,
        &[
            act_i8,
            down.t.binding(),
            sc.down.binding(),
            sc.pairs.binding(),
            sc.tiles.binding(),
            sc.tile_count.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(ff),
            &u32_bytes(down.row_bytes),
            &u32_bytes(pairs),
        ],
        Grid::Threadgroups {
            groups: (hidden / 64, max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    moe_combine(ctx, pass, sc, scores, shared, out, m, used, hidden)
}

/// Minimum scratch byte length needed by [`gemm_q8_0_i8_sets`] for `[m, k]`
/// BF16 activations quantized into `MatB_i8` tiled layout.
#[cfg(target_os = "linux")]
pub fn gemm_q8_0_i8_scratch_bytes(m: usize, k: usize) -> Option<usize> {
    if !k.is_multiple_of(32) || m == 0 || k == 0 {
        return None;
    }
    let m_pad = m.div_ceil(16) * 16;
    let aq_bytes = m_pad.checked_mul(k)?;
    let am_off = (aq_bytes + 255) & !255;
    let am_bytes = m_pad.checked_mul(k / 32)?.checked_mul(4)?;
    am_off.checked_add(am_bytes)
}

#[cfg(target_os = "linux")]
type BufferBinding<'a> = (&'a crate::metal::GpuBuffer, usize);

#[cfg(target_os = "linux")]
fn i8_g32_b_bindings(
    scratch: &Tensor,
    m: usize,
    k: usize,
) -> Result<(BufferBinding<'_>, BufferBinding<'_>)> {
    let need = gemm_q8_0_i8_scratch_bytes(m, k)
        .ok_or_else(|| anyhow::anyhow!("invalid Q8_0 i8 GEMM shape {m}x{k}"))?;
    ensure!(
        scratch.byte_len() >= need,
        "Q8_0 i8 GEMM scratch {} < {need}",
        scratch.byte_len()
    );
    let m_pad = m.div_ceil(16) * 16;
    let am_off = (m_pad * k + 255) & !255;
    let (buf, base) = scratch.binding();
    Ok(((buf, base), (buf, base + am_off)))
}

/// Optional tile override (`LILY_Q8_I8_TILE=64|128|256`) for A/B benchmarking
/// `qg_gemm_q8_0_nt_nax_i8_{direct,m128,m256}` on M5 Max / M5 Ultra.
#[cfg(target_os = "linux")]
fn q8_i8_tile_override() -> Option<usize> {
    static TILE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *TILE.get_or_init(|| match std::env::var("LILY_Q8_I8_TILE").ok().as_deref() {
        Some("64") => Some(64),
        Some("128") => Some(128),
        Some("256") => Some(256),
        _ => None,
    })
}

/// Fused direct Q8_0 dense prefill GEMM over one or more sibling projections
/// sharing the same BF16 input `a [m, k]`. Row-major weights quantize `a` once
/// into `MatB_i8` tiled layout in `scratch` (`quant_bf16_to_i8_g32_b`) and
/// dispatch `qg_gemm_q8_0_nt_nax_i8_direct_m16` (`m <= 16`),
/// `qg_gemm_q8_0_nt_nax_i8_m128` (`m >= 128` and `k % 64 == 0`, or
/// `LILY_Q8_I8_TILE=128`), `qg_gemm_q8_0_nt_nax_i8_direct` (`16 < m < 128`, or
/// `k % 64 != 0`, or `LILY_Q8_I8_TILE=64`), or `qg_gemm_q8_0_nt_nax_i8_m256`
/// (when `LILY_Q8_I8_TILE=256` and `k % 64 == 0`); `Q8_0NaxTile16x32` repacked
/// weights quantize `a` once into `MatA_i8` layout
/// (`qg_quant_bf16_to_i8_g32_a_m32`) and dispatch
/// `qg_gemm_q8_0_repacked_nt_nax_i8` (both layouts share the same scratch size,
/// so mixed sets re-quantize into the same scratch between phases).
#[cfg(target_os = "linux")]
pub fn gemm_q8_0_i8_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&[QWeight], &Tensor)],
    scratch: &Tensor,
) -> Result<()> {
    ensure!(a.dtype() == DType::BF16 && a.shape().len() == 2, "Q8_0 i8 GEMM input");
    let m = a.shape()[0];
    let k = a.shape()[1];
    use crate::kernels::glm53::QWeightLayout;
    for &(parts, c) in sets {
        let ldc: usize = parts.iter().map(|p| p.rows).sum();
        ensure!(
            c.dtype() == DType::BF16 && c.numel() >= m * ldc,
            "Q8_0 i8 GEMM output"
        );
        for p in parts {
            ensure!(
                p.ty == GgmlType::Q8_0 && p.cols == k,
                "Q8_0 i8 GEMM weight mismatch"
            );
            if p.layout == QWeightLayout::Q8_0NaxTile16x32 {
                ensure!(
                    crate::kernels::glm53::repacked_q8_0_fits_u32(p),
                    "Q8_0 i8 repacked GEMM weight exceeds i32 index range"
                );
            } else {
                ensure!(
                    p.layout == QWeightLayout::RowMajor,
                    "Q8_0 i8 GEMM unsupported weight layout"
                );
            }
        }
    }
    let has_raw = sets
        .iter()
        .any(|&(parts, _)| parts.iter().any(|p| p.layout == QWeightLayout::RowMajor));
    let has_repacked = sets.iter().any(|&(parts, _)| {
        parts.iter().any(|p| p.layout == QWeightLayout::Q8_0NaxTile16x32)
    });
    let mut outs: Vec<&Tensor> = Vec::with_capacity(sets.len());
    if has_raw {
        let (aq_b, am_b) = i8_g32_b_bindings(scratch, m, k)?;
        let q_pipe =
            ctx.pipeline("quant_bf16_to_i8_g32_b", SOURCE, MslVersion::V4_0)?;
        pass.dispatch_at(
            &q_pipe,
            &[a.binding(), aq_b, am_b],
            &[&u32_bytes(m), &u32_bytes(k)],
            Grid::Threadgroups {
                groups: (k / 32, m.div_ceil(16), 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.level_barrier(&[scratch])?;
        let tile_ov = q8_i8_tile_override();
        let (kernel_name, n_per_tg, tg_threads, m_per_tg) = if m <= 16 {
            ("qg_gemm_q8_0_nt_nax_i8_direct_m16", 16usize, 32usize, 16usize)
        } else if k.is_multiple_of(64) && tile_ov == Some(256) {
            ("qg_gemm_q8_0_nt_nax_i8_m256", 64usize, 256usize, 256usize)
        } else if k.is_multiple_of(64)
            && (tile_ov == Some(128) || (tile_ov.is_none() && m >= 128))
        {
            ("qg_gemm_q8_0_nt_nax_i8_m128", 64usize, 256usize, 128usize)
        } else {
            ("qg_gemm_q8_0_nt_nax_i8_direct", 64usize, 128usize, 64usize)
        };
        let gemm_pipe = ctx.pipeline(kernel_name, SOURCE, MslVersion::V4_0)?;
        for &(parts, c) in sets {
            let ldc: usize = parts.iter().map(|p| p.rows).sum();
            let mut off = 0usize;
            for p in parts {
                if p.layout != QWeightLayout::RowMajor {
                    off += p.rows;
                    continue;
                }
                pass.dispatch_at(
                    &gemm_pipe,
                    &[aq_b, am_b, p.t.binding(), c.binding()],
                    &[
                        &u32_bytes(m),
                        &u32_bytes(p.rows),
                        &u32_bytes(k),
                        &u32_bytes(p.row_bytes),
                        &u32_bytes(ldc),
                        &u32_bytes(off),
                    ],
                    Grid::Threadgroups {
                        groups: (p.rows.div_ceil(n_per_tg), m.div_ceil(m_per_tg), 1),
                        threadgroup: (tg_threads, 1, 1),
                    },
                )?;
                off += p.rows;
            }
            outs.push(c);
        }
        if !has_repacked {
            return pass.level_barrier(&outs);
        }
        // Wait for raw GEMM reads of `scratch` to finish before the A-layout
        // quantizer overwrites the same `scratch` offsets.
        pass.level_barrier(&outs)?;
    }
    if has_repacked {
        let (aq_a, am_a) = i8_g32_b_bindings(scratch, m, k)?;
        let q_pipe =
            ctx.pipeline("qg_quant_bf16_to_i8_g32_a_m32", SOURCE, MslVersion::V4_0)?;
        pass.dispatch_at(
            &q_pipe,
            &[a.binding(), aq_a, am_a],
            &[&u32_bytes(m), &u32_bytes(k)],
            Grid::Threadgroups {
                groups: (k / 32, m.div_ceil(32), 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.level_barrier(&[scratch])?;
        let kernel_name = if m <= 16 {
            "qg_gemm_q8_0_repacked_nt_nax_i8_m16"
        } else {
            "qg_gemm_q8_0_repacked_nt_nax_i8"
        };
        let gemm_pipe = ctx.pipeline(kernel_name, SOURCE, MslVersion::V4_0)?;
        for &(parts, c) in sets {
            let ldc: usize = parts.iter().map(|p| p.rows).sum();
            let mut off = 0usize;
            for p in parts {
                if p.layout != QWeightLayout::Q8_0NaxTile16x32 {
                    off += p.rows;
                    continue;
                }
                let groups = if m <= 16 {
                    (p.rows.div_ceil(64), 1, 1)
                } else {
                    (p.rows.div_ceil(64), m.div_ceil(64), 1)
                };
                pass.dispatch_at(
                    &gemm_pipe,
                    &[aq_a, am_a, p.t.binding(), c.binding()],
                    &[
                        &u32_bytes(m),
                        &u32_bytes(p.rows),
                        &u32_bytes(k),
                        &u32_bytes(ldc),
                        &u32_bytes(off),
                    ],
                    Grid::Threadgroups { groups, threadgroup: (128, 1, 1) },
                )?;
                off += p.rows;
            }
            if !has_raw {
                outs.push(c);
            }
        }
    }
    pass.level_barrier(&outs)
}

/// Fused router top-k selection + small-batch expert grouping (`E <= 256`,
/// `m in 2..=8`, `k <= 8`, `m * k <= 64`) in a single workgroup dispatch:
/// writes `indices`, `scores`, and `sc.{pairs,tiles,tile_count}` bit-identically
/// to `moe_router_topk_rows_e8` + `qg_moe_group[_slots]_small`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_router_topk_group_e8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    router_logits: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<(&Tensor, usize)>,
    m: usize,
    experts: usize,
    top_k: usize,
    renorm: bool,
    cap: usize,
) -> Result<()> {
    ensure!(
        (2..=8).contains(&m)
            && (1..=256).contains(&experts)
            && (1..=8).contains(&top_k)
            && m * top_k <= 64,
        "fused router+group unsupported shape m={m} E={experts} K={top_k}"
    );
    ensure!(
        router_logits.dtype() == DType::BF16 && router_logits.numel() >= m * experts,
        "fused router+group logits"
    );
    ensure!(indices.dtype() == DType::U32 && indices.numel() >= m * top_k, "indices");
    ensure!(scores.dtype() == DType::F32 && scores.numel() >= m * top_k, "scores");
    ensure!(sc.capacity >= m * top_k, "group scratch capacity");
    let grid = Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (32 * m, 1, 1) };
    match slot_of {
        Some((slots, n_slots)) => {
            ensure!(slots.dtype() == DType::U32 && slots.numel() >= experts, "slot_of");
            let pipe = ctx.pipeline(
                "qg_moe_router_topk_group_slots_e8",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &pipe,
                &[
                    router_logits.binding(),
                    indices.binding(),
                    scores.binding(),
                    sc.pairs.binding(),
                    sc.tiles.binding(),
                    sc.tile_count.binding(),
                    slots.binding(),
                ],
                &[
                    &u32_bytes(experts),
                    &u32_bytes(top_k),
                    &u32_bytes(usize::from(renorm)),
                    &u32_bytes(m),
                    &u32_bytes(cap),
                    &u32_bytes(n_slots),
                ],
                grid,
            )
        }
        None => {
            let pipe =
                ctx.pipeline("qg_moe_router_topk_group_e8", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipe,
                &[
                    router_logits.binding(),
                    indices.binding(),
                    scores.binding(),
                    sc.pairs.binding(),
                    sc.tiles.binding(),
                    sc.tile_count.binding(),
                ],
                &[
                    &u32_bytes(experts),
                    &u32_bytes(top_k),
                    &u32_bytes(usize::from(renorm)),
                    &u32_bytes(m),
                    &u32_bytes(cap),
                ],
                grid,
            )
        }
    }
}

/// Whether fused SwiGLU + Q8_0 GEMV (`qg_g16_gemv_q8_0_from_swiglu_m*`) can run
/// for `w` reading `(gate, up)` at `m` rows (`K <= 1024, K % 32 == 0`).
#[cfg(target_os = "linux")]
pub(crate) fn gemv_q8_0_from_swiglu_supported(
    ctx: &MetalContext,
    w: &QWeight,
    gate: &Tensor,
    up: &Tensor,
    m: usize,
) -> bool {
    ctx.shader_int8()
        && g16_kernels_enabled()
        && (1..=GEMV_MAX_ROWS_WIDE).contains(&m)
        && w.layout == crate::kernels::glm53::QWeightLayout::RowMajor
        && w.ty == GgmlType::Q8_0
        && w.cols <= 1024
        && w.cols.is_multiple_of(32)
        && gate.dtype() == DType::BF16
        && up.dtype() == DType::BF16
        && gate.binding().1.is_multiple_of(4)
        && up.binding().1.is_multiple_of(4)
}

/// Fused SwiGLU + Q8_0 GEMV (`m = 1..=8`, `K <= 1024`): cooperatively computes
/// `act = bf16(silu(gate) * up)` in shared memory and writes `bf16(act * w^T)`
/// directly into `y`, eliminating `silu_mul_bf16` dispatches and barriers.
#[cfg(target_os = "linux")]
pub fn gemv_q8_0_from_swiglu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    up: &Tensor,
    w: &QWeight,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(
        gemv_q8_0_from_swiglu_supported(ctx, w, gate, up, m),
        "gemv_q8_0_from_swiglu unsupported shape"
    );
    let (n, k) = (w.rows, w.cols);
    ensure!(
        gate.numel() >= m * k && up.numel() >= m * k,
        "gemv_q8_0_from_swiglu input too small"
    );
    ensure!(
        y.dtype() == DType::BF16 && y.numel() >= m * n,
        "gemv_q8_0_from_swiglu output"
    );
    const NAMES: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_g16_gemv_q8_0_from_swiglu_m1",
        "qg_g16_gemv_q8_0_from_swiglu_m2",
        "qg_g16_gemv_q8_0_from_swiglu_m3",
        "qg_g16_gemv_q8_0_from_swiglu_m4",
        "qg_g16_gemv_q8_0_from_swiglu_m5",
        "qg_g16_gemv_q8_0_from_swiglu_m6",
        "qg_g16_gemv_q8_0_from_swiglu_m7",
        "qg_g16_gemv_q8_0_from_swiglu_m8",
    ];
    let pipe = ctx.pipeline(NAMES[m - 1], SOURCE, MslVersion::V3_1)?;
    let (tg_x, rows_per_tg) = if n <= 1024 {
        (64, 4)
    } else if m <= 4 {
        (128, 8)
    } else {
        (256, 16)
    };
    pass.dispatch_at(
        &pipe,
        &[gate.binding(), up.binding(), w.t.binding(), y.binding()],
        &[&u32_bytes(n), &u32_bytes(k), &u32_bytes(w.row_bytes)],
        Grid::Threadgroups {
            groups: (n.div_ceil(rows_per_tg), 1, 1),
            threadgroup: (tg_x, 1, 1),
        },
    )
}

/// Whether fused Q8_0 GEMV + in-place HC inject epilogue can run for `w` at `m` rows.
#[cfg(target_os = "linux")]
pub(crate) fn gemv_q8_0_hc_inject_supported(
    ctx: &MetalContext,
    w: &QWeight,
    x: &Tensor,
    m: usize,
    g: usize,
) -> bool {
    ctx.shader_int8()
        && hc_epilogue_enabled()
        && g16_kernels_enabled()
        && (1..=GEMV_MAX_ROWS_WIDE).contains(&m)
        && (1..=16).contains(&g)
        && w.layout == crate::kernels::glm53::QWeightLayout::RowMajor
        && w.ty == GgmlType::Q8_0
        && w.cols.is_multiple_of(32)
        && x.dtype() == DType::BF16
        && x.binding().1.is_multiple_of(4)
}

/// Whether fused `qg_moe_combine_hc_inject` epilogue is enabled.
#[cfg(target_os = "linux")]
pub(crate) fn moe_combine_hc_inject_enabled() -> bool {
    hc_epilogue_enabled()
}

/// Fused Q8_0 GEMV + in-place HC inject (`m = 1..=8`): computes `y = bf16(x * w^T)`
/// and adds `y * 2*sigmoid(inj[i, g] / G)` directly into `hc.hyper` in place.
#[cfg(target_os = "linux")]
pub fn gemv_q8_0_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &QWeight,
    hc: HcInjectTarget<'_>,
    m: usize,
) -> Result<()> {
    ensure!(
        gemv_q8_0_hc_inject_supported(ctx, w, x, m, hc.g),
        "gemv_q8_0_hc_inject unsupported shape"
    );
    let (n, k) = (w.rows, w.cols);
    ensure!(x.numel() >= m * k, "gemv_q8_0_hc_inject input too small");
    ensure!(
        hc.hyper.dtype() == DType::BF16 && hc.hyper.numel() >= m * hc.g * n,
        "gemv_q8_0_hc_inject hyper"
    );
    ensure!(
        hc.inj.dtype() == DType::BF16 && hc.inj.numel() >= m * hc.g,
        "gemv_q8_0_hc_inject logits"
    );
    const NAMES: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_g16_gemv_q8_0_hc_inject_m1",
        "qg_g16_gemv_q8_0_hc_inject_m2",
        "qg_g16_gemv_q8_0_hc_inject_m3",
        "qg_g16_gemv_q8_0_hc_inject_m4",
        "qg_g16_gemv_q8_0_hc_inject_m5",
        "qg_g16_gemv_q8_0_hc_inject_m6",
        "qg_g16_gemv_q8_0_hc_inject_m7",
        "qg_g16_gemv_q8_0_hc_inject_m8",
    ];
    const R4_NAMES: [&str; 4] = [
        "qg_g16_gemv_q8_0_r4_i8_hc_inject_m1",
        "qg_g16_gemv_q8_0_r4_i8_hc_inject_m2",
        "qg_g16_gemv_q8_0_r4_i8_hc_inject_m3",
        "qg_g16_gemv_q8_0_r4_i8_hc_inject_m4",
    ];
    let (name, tg_x, rows_per_tg) =
        if m <= 4 && n >= 1024 && ctx.shader_int8() && k.is_multiple_of(32) {
            (R4_NAMES[m - 1], 64, 8)
        } else {
            // One output per 32-lane subgroup, including the partial last group.
            let threads = if n <= 1024 { 64 } else { 128 };
            (NAMES[m - 1], threads, threads / 32)
        };
    let pipe = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let inv_g = 1.0f32 / hc.g as f32;
    pass.dispatch_at(
        &pipe,
        &[x.binding(), w.t.binding(), hc.hyper.binding(), hc.inj.binding()],
        &[
            &u32_bytes(n),
            &u32_bytes(k),
            &u32_bytes(w.row_bytes),
            &u32_bytes(hc.g),
            &inv_g.to_le_bytes(),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(rows_per_tg), 1, 1),
            threadgroup: (tg_x, 1, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/qwen_gguf.rs"]
mod tests;
