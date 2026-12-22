//! Group routed pairs into (expert or cache slot, first pair, count) tiles.
//! Only the grouping pass is shared. Consumers choose their own tile height
//! and place the barrier after any independent input conversion.

use anyhow::Result;

#[cfg(target_os = "linux")]
use super::ensure_disjoint;
#[cfg(target_os = "linux")]
use super::f32_bytes;
#[cfg(target_os = "linux")]
use super::glm53::QWeightLayout;
use super::glm53::{MoeGroupScratch, QWeight};
#[cfg(target_os = "linux")]
use super::linear::GpuCaps;
use super::moe_dispatch::{check_slot_table, grouped_max_tiles};
#[cfg(target_os = "linux")]
use super::moe_dispatch::{int8_moe_gguf_enabled, pair_row_shift};
use super::u32_bytes;
#[cfg(target_os = "linux")]
use crate::gguf::GgmlType;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
#[cfg(target_os = "linux")]
use crate::tensor::DType;
use crate::tensor::Tensor;

/// The resident expert kernel strides by a literal 1024. Its slotted
/// counterpart uses the ordered scatter kernels, which stride by group size.
/// Only callers with order-independent pair results opt into parallel scatter.
#[derive(Clone, Copy)]
pub(super) enum Grouping {
    Fixed,
    Adaptive { max_wg: usize, parallel_scatter: bool },
}

impl Grouping {
    fn kernel(
        self,
        pairs: usize,
        slotted: bool,
        device_max: usize,
    ) -> (&'static str, usize) {
        let (max_wg, parallel) = match self {
            Self::Fixed if !slotted => return ("glm53_moe_group", 1024),
            Self::Fixed => (1024, false),
            Self::Adaptive { max_wg, parallel_scatter } => (max_wg, parallel_scatter),
        };
        if pairs <= 64 {
            let name =
                if slotted { "qg_moe_group_slots_small" } else { "qg_moe_group_small" };
            return (name, if pairs <= 32 { 32 } else { 64 });
        }
        let name = match (slotted, parallel) {
            (true, true) => "qg_moe_group_slots_fast",
            (true, false) => "qg_moe_group_slots",
            (false, true) => "qg_moe_group_fast",
            (false, false) => "qg_moe_group",
        };
        (name, device_max.min(max_wg))
    }
}

/// Borrow the grouping outputs independently of model-specific GEMM scratch.
pub(super) struct GroupTiles<'a> {
    pub pairs: &'a Tensor,
    pub tiles: &'a Tensor,
    pub tile_count: &'a Tensor,
}

impl GroupTiles<'_> {
    /// Returns the grid bound for the consuming GEMMs. The actual tile count
    /// stays on device, so no host readback is needed.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sel: &Tensor,
        slot_of: Option<(&Tensor, usize)>,
        pairs: usize,
        experts: usize,
        tile_rows: usize,
        grouping: Grouping,
    ) -> Result<usize> {
        let (name, wg) =
            grouping.kernel(pairs, slot_of.is_some(), ctx.max_workgroup_invocations());
        let grid = Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (wg, 1, 1) };
        let bindings = [
            sel.binding(),
            self.pairs.binding(),
            self.tiles.binding(),
            self.tile_count.binding(),
        ];
        let params = [u32_bytes(pairs), u32_bytes(experts), u32_bytes(tile_rows)];
        // The slotted ABI inserts the table before all scalar parameters.
        if let Some((table, n_slots)) = slot_of {
            check_slot_table(table, experts)?;
            let group = ctx.pipeline(name, "", MslVersion::V3_1)?;
            let [sel, indices, tiles, count] = bindings;
            pass.dispatch_at(
                &group,
                &[sel, indices, tiles, count, table.binding()],
                &[&params[0], &params[1], &params[2], &u32_bytes(n_slots)],
                grid,
            )?;
        } else {
            let group = ctx.pipeline(name, "", MslVersion::V3_1)?;
            pass.dispatch_at(
                &group,
                &bindings,
                &[&params[0], &params[1], &params[2]],
                grid,
            )?;
        }
        Ok(grouped_max_tiles(pairs, experts, tile_rows))
    }
}

/// Total byte length of a `MAT_I8_G16` activation buffer for `rows` rows of
/// width `k` (`k >= 32`, `k % 32 == 0`): `rows * k` int8 codes followed by
/// `rows * (k / 16) * 8` bytes of `(sx_16, qs_16)` metadata (`1.5 * rows * k`).
#[allow(dead_code)]
pub(crate) fn moe_i8_g16_bytes(rows: usize, k: usize) -> Option<usize> {
    if rows == 0 || k < 32 || !k.is_multiple_of(32) {
        return None;
    }
    let aq = rows.checked_mul(k)?;
    let meta = rows.checked_mul(k / 16)?.checked_mul(8)?;
    aq.checked_add(meta)
}

/// Total byte length of a `MAT_I8_G32` activation buffer without `qsum`
/// metadata for `rows` rows of width `k` (`k >= 32`, `k % 32 == 0`):
/// `rows * k` int8 codes followed by `rows * (k / 32) * 4` bytes of `sx`
/// metadata (`1.125 * rows * k`).
#[allow(dead_code)]
pub(crate) fn moe_i8_g32_noqs_bytes(rows: usize, k: usize) -> Option<usize> {
    if rows == 0 || k < 32 || !k.is_multiple_of(32) {
        return None;
    }
    let aq = rows.checked_mul(k)?;
    let meta = rows.checked_mul(k / 32)?.checked_mul(4)?;
    aq.checked_add(meta)
}

/// Whether `w` can execute through `glm53_gemm_moe_gate_up_i8_iq2_xxs` on
/// `ctx` (gated by `matrix16_int8` and `LILY_INT8_MOE`, default on).
#[allow(dead_code)]
pub(crate) fn moe_i8_iq2_xxs_takes(ctx: &MetalContext, w: &QWeight) -> bool {
    #[cfg(target_os = "linux")]
    {
        int8_moe_gguf_enabled(GpuCaps::from_ctx(ctx))
            && w.mlx.is_none()
            && w.layout == QWeightLayout::RowMajor
            && w.ty == GgmlType::Iq2Xxs
            && w.rows >= 32
            && w.rows.is_multiple_of(32)
            && w.cols >= 256
            && w.cols.is_multiple_of(256)
            && w.ty.row_bytes(w.cols).ok() == Some(w.row_bytes)
            && w.t.binding().1.is_multiple_of(2)
            && u32::try_from(w.rows).is_ok()
            && u32::try_from(w.cols).is_ok()
            && u32::try_from(w.row_bytes).is_ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, w);
        false
    }
}

/// Quantizes F32 `x_f32 [rows, k]` into `MAT_I8_G32` (no `qsum`) layout
/// inside `out_i8` (codes at offset `0`, `sx` at offset `rows_cap * k`) using
/// `glm53_quant_f32_to_i8_g32_moe` (Splash rules).
#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) fn quant_f32_to_i8_g32_moe(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    out_i8: &Tensor,
    rows: usize,
    k: usize,
    rows_cap: usize,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let need = moe_i8_g32_noqs_bytes(rows_cap, k).ok_or_else(|| {
        anyhow::anyhow!("invalid MAT_I8_G32 no-qs shape ({rows_cap}, {k})")
    })?;
    anyhow::ensure!(rows_cap >= rows, "rows_cap {rows_cap} < rows {rows}");
    anyhow::ensure!(
        x_f32.dtype() == DType::F32,
        "expected F32 x, got {:?}",
        x_f32.dtype()
    );
    anyhow::ensure!(
        x_f32.binding().1.is_multiple_of(4),
        "x_f32 must be 4-byte aligned"
    );
    anyhow::ensure!(
        x_f32.numel()
            >= rows.checked_mul(k).ok_or_else(|| anyhow::anyhow!("x size overflow"))?,
        "x_f32 too small for {rows} x {k}"
    );
    anyhow::ensure!(
        out_i8.binding().1.is_multiple_of(16),
        "out_i8 must be 16-byte aligned"
    );
    anyhow::ensure!(
        out_i8.byte_len() >= need,
        "out_i8 too small: {} < {need}",
        out_i8.byte_len()
    );
    ensure_disjoint(x_f32, out_i8, "glm53_quant_f32_to_i8_g32_moe")?;
    let gx = (k / 32).div_ceil(16);
    let gy = rows.min(32768);
    let gz = rows.div_ceil(32768);
    let pipe = ctx.pipeline("glm53_quant_f32_to_i8_g32_moe", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[x_f32.binding(), out_i8.binding()],
        &[&u32_bytes(rows), &u32_bytes(k), &u32_bytes(rows_cap)],
        Grid::Threadgroups { groups: (gx, gy, gz), threadgroup: (128, 1, 1) },
    )
}

/// Dispatches fused `glm53_gemm_moe_gate_up_i8_iq2_xxs` over `MAT_I8_G32`
/// (no `qsum`) activations `x_i8` and raw `IQ2_XXS` `gate`/`up` weights,
/// writing clamped weighted SwiGLU directly as `MAT_I8_G16` into `out_i8`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn gemm_moe_gate_up_i8_iq2_xxs(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_i8: &Tensor,
    gate: &QWeight,
    up: &QWeight,
    out_i8: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    weights: &Tensor,
    n: usize,
    x_shift: usize,
    limit: f32,
    a_row_cap: usize,
    out_row_cap: usize,
    max_tiles: usize,
) -> Result<()> {
    anyhow::ensure!(
        ctx.matrix16_int8(),
        "glm53_gemm_moe_gate_up_i8_iq2_xxs requires 16x16x16 INT8 cooperative matrices"
    );
    anyhow::ensure!(
        gate.mlx.is_none()
            && up.mlx.is_none()
            && gate.layout == QWeightLayout::RowMajor
            && up.layout == QWeightLayout::RowMajor
            && gate.ty == GgmlType::Iq2Xxs
            && up.ty == GgmlType::Iq2Xxs
            && gate.cols == up.cols
            && gate.row_bytes == up.row_bytes
            && gate.cols >= 256
            && gate.cols.is_multiple_of(256)
            && gate.ty.row_bytes(gate.cols).ok() == Some(gate.row_bytes)
            && gate.t.binding().1.is_multiple_of(2)
            && up.t.binding().1.is_multiple_of(2),
        "glm53_gemm_moe_gate_up_i8_iq2_xxs requires row-major IQ2_XXS with K % 256 == 0"
    );
    anyhow::ensure!(
        n >= 32 && n.is_multiple_of(32) && n <= gate.rows && n <= up.rows,
        "invalid gate/up width {n}"
    );
    let x_need = moe_i8_g32_noqs_bytes(a_row_cap, gate.cols).ok_or_else(|| {
        anyhow::anyhow!("invalid MAT_I8_G32 no-qs shape ({a_row_cap}, {})", gate.cols)
    })?;
    let out_need = moe_i8_g16_bytes(out_row_cap, n).ok_or_else(|| {
        anyhow::anyhow!("invalid MAT_I8_G16 shape ({out_row_cap}, {n})")
    })?;
    anyhow::ensure!(
        x_i8.binding().1.is_multiple_of(16) && x_i8.byte_len() >= x_need,
        "x_i8 invalid: align {} bytes {} < {x_need}",
        x_i8.binding().1,
        x_i8.byte_len()
    );
    anyhow::ensure!(
        out_i8.binding().1.is_multiple_of(16) && out_i8.byte_len() >= out_need,
        "out_i8 invalid: align {} bytes {} < {out_need}",
        out_i8.binding().1,
        out_i8.byte_len()
    );
    anyhow::ensure!(
        weights.dtype() == DType::F32 && weights.binding().1.is_multiple_of(4),
        "weights must be 4-byte aligned F32"
    );
    anyhow::ensure!(
        pairs.dtype() == DType::U32
            && tiles.dtype() == DType::U32
            && tile_count.dtype() == DType::U32,
        "group metadata tensors must be U32"
    );
    ensure_disjoint(x_i8, out_i8, "glm53_gemm_moe_gate_up_i8_iq2_xxs")?;
    let pipe =
        ctx.pipeline("glm53_gemm_moe_gate_up_i8_iq2_xxs", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[
            x_i8.binding(),
            gate.t.binding(),
            out_i8.binding(),
            pairs.binding(),
            tiles.binding(),
            tile_count.binding(),
            up.t.binding(),
            weights.binding(),
        ],
        &[
            &u32_bytes(n),
            &u32_bytes(gate.cols),
            &u32_bytes(gate.row_bytes),
            &u32_bytes(x_shift),
            &f32_bytes(limit),
            &u32_bytes(a_row_cap),
            &u32_bytes(out_row_cap),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(32), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Whether automatic executor routing of `Q2_K` grouped MoE prefill through
/// `glm53_gemm_moe_i8_q2_k` is enabled (`LILY_GLM53_MOE_I8_Q2=1`, default off
/// because BF16 `Q2_K` grouped MoE is faster on M5 Max; direct calls from unit
/// tests remain enabled).
#[allow(dead_code)]
pub(crate) fn moe_i8_q2_k_auto_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LILY_GLM53_MOE_I8_Q2").ok().as_deref(),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

/// Whether `w` can execute through `glm53_gemm_moe_i8_q2_k` on `ctx`
/// (gated by `matrix16_int8` and `LILY_INT8_MOE`, default on).
#[allow(dead_code)]
pub(crate) fn moe_i8_q2_k_takes(ctx: &MetalContext, w: &QWeight) -> bool {
    #[cfg(target_os = "linux")]
    {
        int8_moe_gguf_enabled(GpuCaps::from_ctx(ctx))
            && w.mlx.is_none()
            && w.layout == QWeightLayout::RowMajor
            && w.ty == GgmlType::Q2K
            && w.rows >= 1
            && w.cols >= 256
            && w.cols.is_multiple_of(256)
            && w.ty.row_bytes(w.cols).ok() == Some(w.row_bytes)
            && w.t.binding().1.is_multiple_of(2)
            && u32::try_from(w.rows).is_ok()
            && u32::try_from(w.cols).is_ok()
            && u32::try_from(w.row_bytes).is_ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, w);
        false
    }
}

/// Quantizes F32 `x_f32 [rows, k]` into `MAT_I8_G16` layout inside `out_i8`
/// (codes at offset `0`, `(sx_16, qs_16)` metadata at offset `rows_cap * k`)
/// using `glm53_quant_f32_to_i8_g16_moe` (Splash rules).
#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) fn quant_f32_to_i8_g16_moe(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_f32: &Tensor,
    out_i8: &Tensor,
    rows: usize,
    k: usize,
    rows_cap: usize,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let need = moe_i8_g16_bytes(rows_cap, k)
        .ok_or_else(|| anyhow::anyhow!("invalid MAT_I8_G16 shape ({rows_cap}, {k})"))?;
    anyhow::ensure!(rows_cap >= rows, "rows_cap {rows_cap} < rows {rows}");
    anyhow::ensure!(
        x_f32.dtype() == DType::F32,
        "expected F32 x, got {:?}",
        x_f32.dtype()
    );
    anyhow::ensure!(
        x_f32.binding().1.is_multiple_of(4),
        "x_f32 must be 4-byte aligned"
    );
    anyhow::ensure!(
        x_f32.numel()
            >= rows.checked_mul(k).ok_or_else(|| anyhow::anyhow!("x size overflow"))?,
        "x_f32 too small for {rows} x {k}"
    );
    anyhow::ensure!(
        out_i8.binding().1.is_multiple_of(16),
        "out_i8 must be 16-byte aligned"
    );
    anyhow::ensure!(
        out_i8.byte_len() >= need,
        "out_i8 too small: {} < {need}",
        out_i8.byte_len()
    );
    ensure_disjoint(x_f32, out_i8, "glm53_quant_f32_to_i8_g16_moe")?;
    let gx = (k / 32).div_ceil(16);
    let gy = rows.min(32768);
    let gz = rows.div_ceil(32768);
    let pipe = ctx.pipeline("glm53_quant_f32_to_i8_g16_moe", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[x_f32.binding(), out_i8.binding()],
        &[&u32_bytes(rows), &u32_bytes(k), &u32_bytes(rows_cap)],
        Grid::Threadgroups { groups: (gx, gy, gz), threadgroup: (128, 1, 1) },
    )
}

/// Quantizes BF16 `x_bf16 [rows, k]` into `MAT_I8_G16` layout inside `out_i8`
/// (codes at offset `0`, `(sx_16, qs_16)` metadata at offset `rows_cap * k`)
/// using `glm53_quant_bf16_to_i8_g16_moe` (Splash rules).
#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) fn quant_bf16_to_i8_g16_moe(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_bf16: &Tensor,
    out_i8: &Tensor,
    rows: usize,
    k: usize,
    rows_cap: usize,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let need = moe_i8_g16_bytes(rows_cap, k)
        .ok_or_else(|| anyhow::anyhow!("invalid MAT_I8_G16 shape ({rows_cap}, {k})"))?;
    anyhow::ensure!(rows_cap >= rows, "rows_cap {rows_cap} < rows {rows}");
    anyhow::ensure!(
        x_bf16.dtype() == DType::BF16,
        "expected BF16 x, got {:?}",
        x_bf16.dtype()
    );
    anyhow::ensure!(
        x_bf16.binding().1.is_multiple_of(2),
        "x_bf16 must be 2-byte aligned"
    );
    anyhow::ensure!(
        x_bf16.numel()
            >= rows.checked_mul(k).ok_or_else(|| anyhow::anyhow!("x size overflow"))?,
        "x_bf16 too small for {rows} x {k}"
    );
    anyhow::ensure!(
        out_i8.binding().1.is_multiple_of(16),
        "out_i8 must be 16-byte aligned"
    );
    anyhow::ensure!(
        out_i8.byte_len() >= need,
        "out_i8 too small: {} < {need}",
        out_i8.byte_len()
    );
    ensure_disjoint(x_bf16, out_i8, "glm53_quant_bf16_to_i8_g16_moe")?;
    let gx = (k / 32).div_ceil(16);
    let gy = rows.min(32768);
    let gz = rows.div_ceil(32768);
    let pipe = ctx.pipeline("glm53_quant_bf16_to_i8_g16_moe", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[x_bf16.binding(), out_i8.binding()],
        &[&u32_bytes(rows), &u32_bytes(k), &u32_bytes(rows_cap)],
        Grid::Threadgroups { groups: (gx, gy, gz), threadgroup: (128, 1, 1) },
    )
}

/// Dispatches `glm53_gemm_moe_i8_q2_k` over `MAT_I8_G16` activations `x_i8`
/// and raw `Q2_K` expert weights `w`, writing F32 `y_f32[pairs[k], n]`.
/// Matches `glm53_gemm_moe_q2_k`'s `pairs` / `tiles` / `tile_count` /
/// `x_shift` ABI and supports arbitrary `n >= 1` (including non-multiple of
/// 64).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn gemm_moe_i8_q2_k(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x_i8: &Tensor,
    w: &QWeight,
    y_f32: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    n: usize,
    x_shift: usize,
    a_row_cap: usize,
    max_tiles: usize,
) -> Result<()> {
    anyhow::ensure!(
        ctx.matrix16_int8(),
        "glm53_gemm_moe_i8_q2_k requires 16x16x16 INT8 cooperative matrices"
    );
    anyhow::ensure!(
        w.mlx.is_none()
            && w.layout == QWeightLayout::RowMajor
            && w.ty == GgmlType::Q2K
            && w.cols >= 256
            && w.cols.is_multiple_of(256)
            && w.ty.row_bytes(w.cols).ok() == Some(w.row_bytes)
            && w.t.binding().1.is_multiple_of(2),
        "glm53_gemm_moe_i8_q2_k requires row-major Q2_K with K % 256 == 0"
    );
    anyhow::ensure!(
        n >= 1 && n <= w.rows,
        "invalid output width {n} (rows {})",
        w.rows
    );
    let need = moe_i8_g16_bytes(a_row_cap, w.cols).ok_or_else(|| {
        anyhow::anyhow!("invalid MAT_I8_G16 shape ({a_row_cap}, {})", w.cols)
    })?;
    anyhow::ensure!(
        x_i8.binding().1.is_multiple_of(16) && x_i8.byte_len() >= need,
        "x_i8 invalid: align {} bytes {} < {need}",
        x_i8.binding().1,
        x_i8.byte_len()
    );
    anyhow::ensure!(
        y_f32.dtype() == DType::F32 && y_f32.binding().1.is_multiple_of(4),
        "y_f32 must be 4-byte aligned F32"
    );
    anyhow::ensure!(
        pairs.dtype() == DType::U32
            && tiles.dtype() == DType::U32
            && tile_count.dtype() == DType::U32,
        "group metadata tensors must be U32"
    );
    ensure_disjoint(x_i8, y_f32, "glm53_gemm_moe_i8_q2_k")?;
    let pipe = ctx.pipeline("glm53_gemm_moe_i8_q2_k", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipe,
        &[
            x_i8.binding(),
            w.t.binding(),
            y_f32.binding(),
            pairs.binding(),
            tiles.binding(),
            tile_count.binding(),
        ],
        &[
            &u32_bytes(n),
            &u32_bytes(w.cols),
            &u32_bytes(w.row_bytes),
            &u32_bytes(x_shift),
            &u32_bytes(a_row_cap),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(64), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Runs grouped MoE prefill using 2x INT8 NAX `glm53_gemm_moe_i8_q2_k` for
/// `Q2_K` experts:
/// - `(Iq2Xxs, Iq2Xxs, Q2K)` (DeepSeek-V4-Flash): fused `IQ2_XXS` gate/up
///   (`r64`, optional `dot_rows`), BF16->`MAT_I8_G16` into `act_i8`, then
///   `Q2_K` INT8 NAX down.
/// - `(Q2K, Q2K, Q2K)` (GLM-5.3-Flash-Q2): F32->`MAT_I8_G16` into `sc.xb`,
///   `Q2_K` INT8 NAX gate & up, `glm53_moe_swiglu`, BF16->`MAT_I8_G16` into
///   `act_i8` (reusing `sc.g`), then `Q2_K` INT8 NAX down.
///
/// Returns `Ok(true)` if dispatched, or `Ok(false)` when ineligible so the
/// caller falls back to `glm53::moe_grouped_*`.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn moe_grouped_q2_k_i8(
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
    act_i8: &Tensor,
    m: usize,
    used: usize,
    experts: usize,
    limit: f32,
    dot_rows: usize,
) -> Result<bool> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (
            ctx, pass, gate, up, down, ff, hidden, x, sel, weights, out, sc, act_i8, m,
            used, experts, limit, dot_rows,
        );
        Ok(false)
    }
    #[cfg(target_os = "linux")]
    {
        if m == 0 || !moe_i8_q2_k_takes(ctx, down) {
            return Ok(false);
        }
        let Some(pairs) = m.checked_mul(used) else {
            return Ok(false);
        };
        if pairs == 0
            || x.dtype() != DType::F32
            || out.dtype() != DType::F32
            || x.numel() < m * hidden
            || out.numel() < m * hidden
            || sc.pairs.numel() < pairs
            || sc.mid.dtype() != DType::BF16
            || sc.mid.numel() < pairs * ff
            || sc.down.dtype() != DType::F32
            || sc.down.numel() < pairs * hidden
            || down.cols != ff
            || down.rows < experts * hidden
            || gate.cols != hidden
            || up.cols != hidden
            || gate.rows < experts * ff
            || up.rows < experts * ff
            || dot_rows > super::glm53::MOE_DOT_ROWS
            || !ff.is_multiple_of(32)
        {
            return Ok(false);
        }
        let Some(act_need) = moe_i8_g16_bytes(pairs, ff) else {
            return Ok(false);
        };
        if !act_i8.binding().1.is_multiple_of(16) || act_i8.byte_len() < act_need {
            return Ok(false);
        }
        let (mid_b, mid_o) = sc.mid.binding();
        let (act_b, act_o) = act_i8.binding();
        let (dn_b, dn_o) = sc.down.binding();
        if act_b.ranges_may_overlap(
            act_o,
            act_i8.byte_len(),
            mid_b,
            mid_o,
            sc.mid.byte_len(),
        ) || act_b.ranges_may_overlap(
            act_o,
            act_i8.byte_len(),
            dn_b,
            dn_o,
            sc.down.byte_len(),
        ) {
            return Ok(false);
        }

        let (xb_b, xb_o) = sc.xb.binding();
        let is_iq2_i8_gate_up = dot_rows == 0
            && moe_i8_iq2_xxs_takes(ctx, gate)
            && moe_i8_iq2_xxs_takes(ctx, up)
            && up.row_bytes == gate.row_bytes
            && x.binding().1.is_multiple_of(4)
            && weights.dtype() == DType::F32
            && weights.binding().1.is_multiple_of(4)
            && weights.numel() >= pairs
            && moe_i8_g32_noqs_bytes(m, hidden).is_some_and(|need| {
                xb_o.is_multiple_of(16) && sc.xb.byte_len() >= need
            })
            && !xb_b.ranges_may_overlap(
                xb_o,
                sc.xb.byte_len(),
                act_b,
                act_o,
                act_i8.byte_len(),
            )
            && {
                let (x_b, x_o) = x.binding();
                !x_b.ranges_may_overlap(x_o, x.byte_len(), xb_b, xb_o, sc.xb.byte_len())
            };
        let is_iq2_gate_up = gate.mlx.is_none()
            && up.mlx.is_none()
            && gate.ty == GgmlType::Iq2Xxs
            && up.ty == GgmlType::Iq2Xxs
            && gate.cols.is_multiple_of(256)
            && up.row_bytes == gate.row_bytes
            && gate.ty.row_bytes(gate.cols).ok() == Some(gate.row_bytes)
            && sc.xb.dtype() == DType::BF16
            && sc.xb.numel() >= m * hidden;
        let is_q2k_gate_up = moe_i8_q2_k_takes(ctx, gate)
            && moe_i8_q2_k_takes(ctx, up)
            && moe_i8_g16_bytes(m, hidden).is_some_and(|need| {
                sc.xb.binding().1.is_multiple_of(16) && sc.xb.byte_len() >= need
            })
            && sc.g.dtype() == DType::F32
            && sc.u.dtype() == DType::F32
            && sc.g.numel() >= pairs * ff
            && sc.u.numel() >= pairs * ff
            && sc.g.binding().1.is_multiple_of(4)
            && sc.u.binding().1.is_multiple_of(4);
        if !is_iq2_gate_up && !is_q2k_gate_up {
            return Ok(false);
        }

        let max_tiles = GroupTiles {
            pairs: &sc.pairs,
            tiles: &sc.tiles,
            tile_count: &sc.tile_count,
        }
        .dispatch(ctx, pass, sel, None, pairs, experts, 64, Grouping::Fixed)?;
        let shift = pair_row_shift(used)?;

        if is_iq2_i8_gate_up {
            quant_f32_to_i8_g32_moe(ctx, pass, x, &sc.xb, m, hidden, m)?;
            pass.memory_barrier()?;
            gemm_moe_gate_up_i8_iq2_xxs(
                ctx,
                pass,
                &sc.xb,
                gate,
                up,
                act_i8,
                &sc.pairs,
                &sc.tiles,
                &sc.tile_count,
                weights,
                ff,
                shift,
                limit,
                m,
                pairs,
                max_tiles,
            )?;
        } else if is_iq2_gate_up {
            super::glm53::to_bf16(ctx, pass, x, &sc.xb, m * hidden)?;
            pass.memory_barrier()?;
            let gate_up =
                ctx.pipeline("glm53_gemm_moe_gate_up_iq2_xxs", "", MslVersion::V3_1)?;
            pass.dispatch_at(
                &gate_up,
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
            pass.memory_barrier()?;
            quant_bf16_to_i8_g16_moe(ctx, pass, &sc.mid, act_i8, pairs, ff, pairs)?;
        } else {
            quant_f32_to_i8_g16_moe(ctx, pass, x, &sc.xb, m, hidden, m)?;
            pass.memory_barrier()?;
            gemm_moe_i8_q2_k(
                ctx,
                pass,
                &sc.xb,
                gate,
                &sc.g,
                &sc.pairs,
                &sc.tiles,
                &sc.tile_count,
                ff,
                shift,
                m,
                max_tiles,
            )?;
            gemm_moe_i8_q2_k(
                ctx,
                pass,
                &sc.xb,
                up,
                &sc.u,
                &sc.pairs,
                &sc.tiles,
                &sc.tile_count,
                ff,
                shift,
                m,
                max_tiles,
            )?;
            pass.memory_barrier()?;
            let swiglu = ctx.pipeline("glm53_moe_swiglu", "", MslVersion::V3_1)?;
            pass.dispatch_at(
                &swiglu,
                &[sc.g.binding(), sc.u.binding(), weights.binding(), sc.mid.binding()],
                &[&u32_bytes(ff), &f32_bytes(limit)],
                Grid::Threads { grid: (ff, pairs, 1), threadgroup: (256, 1, 1) },
            )?;
            pass.memory_barrier()?;
            quant_bf16_to_i8_g16_moe(ctx, pass, &sc.mid, act_i8, pairs, ff, pairs)?;
        }

        pass.memory_barrier()?;
        gemm_moe_i8_q2_k(
            ctx,
            pass,
            act_i8,
            down,
            &sc.down,
            &sc.pairs,
            &sc.tiles,
            &sc.tile_count,
            hidden,
            0,
            pairs,
            max_tiles,
        )?;
        pass.memory_barrier()?;
        let combine = ctx.pipeline("glm53_moe_combine", "", MslVersion::V3_1)?;
        pass.dispatch_at(
            &combine,
            &[sc.down.binding(), out.binding(), out.binding()],
            &[&u32_bytes(hidden), &u32_bytes(used)],
            Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
        )?;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/grouped_moe.rs"]
mod tests;
