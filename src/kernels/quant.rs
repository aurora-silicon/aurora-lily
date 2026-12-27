//! Affine Q4/Q8 kernels with BF16 activations and F32 accumulation.
//! Q4 packs eight low-nibble-first codes per u32; `w = scale*q + bias`.

use anyhow::{Result, ensure};

use crate::kernels::gemm::gemm_bf16_nt;
#[cfg(target_os = "linux")]
use crate::kernels::mlx_ext;
use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};
use crate::weights::{QuantMode, QuantWeights};

const SOURCE: &str = "";

/// Rows each thread of the Q4 gather GEMV accumulates.
#[cfg(not(target_os = "linux"))]
const Q4_GEMV_ROWS: usize = 2;

/// Code bytes from which a lane of the Vulkan raw-code projection body
/// (`vulkan/quant_rows.glsl`: the Q4 GEMVs and the 8-bit register-A GEMMs)
/// computes two weight rows per block, sharing the block's activation work.
/// Measured 2026-11-10 on the M5 Max in chains of barriered levels
/// (`quant_rows_layout_probe`, us per level at one row per lane against
/// two): two rows win from the 6.5 MB projections up (the 21 MB Q4 GDN
/// input GEMV 54.2 against 49.8, the 16 MB Q8 attention output at three
/// activation rows 42.6 against 35.7), about tie at 3.3 MB (11.8 against
/// 11.1 at three rows), and lose on the 1.3 to 1.6 MB ones, whose levels
/// are bound by their ramp and want more, shorter subgroups (8.4 to 8.7
/// against 9.6 to 9.9 at three rows).
#[cfg(target_os = "linux")]
const ROWS_PAIR_MIN_CODE_BYTES: usize = 3 << 20;

/// The layout of the Vulkan raw-code projection body for a weight: log2 of
/// the lanes that walk a row set, and the weight rows a lane computes per
/// block. The lanes are the largest power of two up to a subgroup's 32 that
/// divides the row's blocks (one `uint4` of codes each), so no lane idles
/// through a step; they depend on the row length alone, which keeps a row's
/// result the same bits in every dispatch of that length (a fused stack and
/// its slices, a weight alone and among others in one dispatch).
#[cfg(target_os = "linux")]
pub(crate) fn rows_layout(w: &QuantWeights) -> (usize, usize) {
    let (n, k) = (w.out_features(), w.in_features());
    (rows_lanes_log2(k, w.bits), rows_per_lane(n * k * w.bits / 8))
}

#[cfg(target_os = "linux")]
fn rows_lanes_log2(k: usize, bits: usize) -> usize {
    let blocks = k * bits / 128;
    (blocks.trailing_zeros() as usize).min(5)
}

#[cfg(target_os = "linux")]
fn rows_per_lane(code_bytes: usize) -> usize {
    if code_bytes >= ROWS_PAIR_MIN_CODE_BYTES { 2 } else { 1 }
}

/// The grid of the Vulkan raw-code projection body: one subgroup per
/// `32 >> lanes_log2` row sets of `rows` weight rows.
#[cfg(target_os = "linux")]
pub(crate) fn rows_grid(n: usize, lanes_log2: usize, rows: usize) -> Grid {
    Grid::Threadgroups {
        groups: (n.div_ceil((32 >> lanes_log2) * rows), 1, 1),
        threadgroup: (32, 1, 1),
    }
}

/// Row-tile height and execution-simdgroup count of a grouped Q4 GEMM.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoeTile {
    T32Sg4,
    T64Sg4,
}

impl MoeTile {
    /// Refine the grouped tile only after selecting the activation format.
    /// Q8 switches to BF16 by default on the ordinary 64-row route.
    #[cfg(target_os = "linux")]
    pub(crate) fn for_grouped_int8(
        self,
        rows: usize,
        fused: bool,
        bits: [usize; 3],
    ) -> Self {
        if self == Self::T32Sg4 && rows >= 1024 && fused && bits == [8; 3] {
            Self::T64Sg4
        } else {
            self
        }
    }

    /// Row-tile height T — the block map's granularity.
    pub fn rows(self) -> usize {
        match self {
            Self::T32Sg4 => 32,
            Self::T64Sg4 => 64,
        }
    }

    /// Tensor-op simdgroups; dispatch uses `32 * simdgroups` threads.
    pub fn simdgroups(self) -> usize {
        match self {
            Self::T32Sg4 | Self::T64Sg4 => 4,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::T32Sg4 => "32x4",
            Self::T64Sg4 => "64x4",
        }
    }

    fn nax_kernel(self) -> &'static str {
        match self {
            Self::T32Sg4 => "gemm_q4_nt_nax_grouped_t32x4",
            Self::T64Sg4 => "gemm_q4_nt_nax_grouped_t64x4",
        }
    }

    #[cfg(target_os = "linux")]
    fn nax_i8_kernel(self) -> &'static str {
        match self {
            Self::T32Sg4 => "gemm_q4_nt_nax_i8_grouped_t32x4",
            Self::T64Sg4 => "gemm_q4_nt_nax_i8_grouped_t64x4",
        }
    }

    #[cfg(target_os = "linux")]
    fn nax_i8_q8_kernel(self) -> &'static str {
        match self {
            Self::T32Sg4 => "gemm_q8_nt_nax_i8_grouped_t32x4",
            Self::T64Sg4 => "gemm_q8_nt_nax_i8_grouped_t64x4",
        }
    }

    #[cfg(target_os = "linux")]
    fn nax_i8_gu_kernel(self) -> &'static str {
        match self {
            Self::T32Sg4 => "gemm_q4_nt_nax_i8_grouped_gu_t32x4",
            Self::T64Sg4 => "gemm_q4_nt_nax_i8_grouped_gu_t64x4",
        }
    }

    #[cfg(target_os = "linux")]
    fn nax_i8_q8_gu_kernel(self) -> &'static str {
        match self {
            Self::T32Sg4 => "gemm_q8_nt_nax_i8_grouped_gu_t32x4",
            Self::T64Sg4 => "gemm_q8_nt_nax_i8_grouped_gu_t64x4",
        }
    }

    #[cfg(target_os = "linux")]
    fn nax_q8_kernel(self) -> &'static str {
        match self {
            Self::T32Sg4 => "gemm_q8_nt_nax_grouped_t32x4",
            Self::T64Sg4 => "gemm_q8_nt_nax_grouped_t64x4",
        }
    }

    #[cfg(target_os = "linux")]
    fn m8_q8_kernel(self) -> &'static str {
        match self {
            Self::T32Sg4 => "gemm_q8_nt_m8_grouped_t32x4",
            Self::T64Sg4 => "gemm_q8_nt_m8_grouped_t64x4",
        }
    }
}

/// Row count at which grouped Q4 GEMM switches to the 64x4 tile.
pub const MOE_TILE_MROUTE_DEFAULT: usize = 3072;

/// Largest prefill chunk routed to grouped GEMV instead of tiled GEMM.
const MOE_SMALLM_THRESHOLD: usize = 8;

// The small-M route is limited by per-expert register capacity.
const _: () = assert!(MOE_SMALLM_THRESHOLD > 0);
const _: () = assert!(MOE_SMALLM_THRESHOLD <= crate::kernels::moe::MOE_SMALLM_MAX_M);

/// Grouped GEMM or direct small-M GEMV execution.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoeRoute {
    Grouped(MoeTile),
    SmallmGemv,
}

impl MoeRoute {
    pub fn label(self) -> &'static str {
        match self {
            Self::Grouped(tile) => tile.label(),
            Self::SmallmGemv => "gemv",
        }
    }
}

/// Fixed per-chunk MoE routing policy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MoeTilePolicy;

impl MoeTilePolicy {
    /// Selects small-M through 8 rows, 64x4 from 3072, otherwise 32x4.
    pub fn route_for(&self, chunk_m: usize) -> MoeRoute {
        if chunk_m > 0 && chunk_m <= MOE_SMALLM_THRESHOLD {
            MoeRoute::SmallmGemv
        } else {
            MoeRoute::Grouped(self.tile_for(chunk_m))
        }
    }

    fn tile_for(&self, chunk_m: usize) -> MoeTile {
        if chunk_m >= MOE_TILE_MROUTE_DEFAULT {
            MoeTile::T64Sg4
        } else {
            MoeTile::T32Sg4
        }
    }

    /// Upper bound for grouped block-map rows.
    pub fn alloc_tile(&self) -> MoeTile {
        MoeTile::T32Sg4
    }
}

/// Returns the fixed chunk-routing policy.
pub fn moe_tile_mroute_table() -> MoeTilePolicy {
    MoeTilePolicy
}

/// Validates a quantized weight for the GEMV kernels; returns `(out, in)`.
pub(crate) fn check_quant(w: &QuantWeights) -> Result<(usize, usize)> {
    ensure!(
        w.mode() == QuantMode::Affine,
        "standard quant kernels require affine weights, got {:?}",
        w.mode()
    );
    let (n, k) = (w.out_features(), w.in_features());
    ensure!(matches!(w.bits, 4 | 8), "unsupported bit width {}", w.bits);
    // A uint4 block must not cross a quantization group.
    ensure!(
        k.is_multiple_of(w.group_size) && w.group_size.is_multiple_of(128 / w.bits),
        "in_features {k} / group size {} not block-packable at {} bits",
        w.group_size,
        w.bits
    );
    // The Vulkan kernels take a block's quant group by a shift.
    #[cfg(target_os = "linux")]
    ensure!(
        w.group_size.is_power_of_two(),
        "group size {} is not a power of two",
        w.group_size
    );
    ensure!(w.codes.dtype() == DType::U32, "codes must be U32");
    // uint4 code loads require 16-byte alignment.
    ensure!(
        w.codes.binding().1.is_multiple_of(16),
        "codes byte offset {} not 16-aligned; the kernels read codes as uint4",
        w.codes.binding().1
    );
    ensure!(
        w.scales.shape() == [n, k / w.group_size]
            && w.biases.shape() == [n, k / w.group_size],
        "scales/biases shape mismatch for [{n}, {k}] gs={}",
        w.group_size
    );
    Ok((n, k))
}

pub fn gemv_quant(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    match w.mode() {
        QuantMode::Mxfp8 => {
            return mlx_ext::mlx_gemv_mxfp8(
                ctx,
                pass,
                &w.codes,
                &w.scales,
                w.in_features(),
                w.out_features(),
                x,
                y,
            );
        }
        QuantMode::Affine if matches!(w.bits, 2 | 3 | 5 | 6) => {
            return mlx_ext::mlx_gemv_ext(
                ctx,
                pass,
                &w.codes,
                &w.scales,
                &w.biases,
                w.bits,
                w.group_size,
                w.in_features(),
                w.out_features(),
                x,
                y,
            );
        }
        _ => {}
    }
    let (n, k) = check_quant(w)?;
    ensure!(x.numel() == k, "x numel {} != K {k}", x.numel());
    ensure!(y.numel() == n, "y numel {} != N {n}", y.numel());
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint_quant(w, y, "gemv weight/output")?;
        crate::kernels::ensure_disjoint(x, y, "gemv input/output")?;
    }
    // Vulkan: the 4-bit GEMVs are the raw-code projection body at one
    // activation row (`vulkan/quant_rows.glsl`), with its params and grid.
    // The 8-bit GEMVs with K >= 512 and K % 512 == 0 use the shaderInt8
    // 4-row-per-thread kernel (16 lanes/row at K == 512, 32 lanes/row above)
    // when available; K < 512 (e.g. K = 320 checked bit-identically by hc.rs)
    // and K not divisible by 512 keep `gemv_q8_bf16*`.
    #[cfg(target_os = "linux")]
    {
        if w.bits == 4 {
            return gemv_q4_rows(ctx, pass, w, x, y, None);
        }
        if q8_r4_i8_ok(ctx, w) {
            let fn_name = match (k == 512, y.dtype()) {
                (true, DType::BF16) => "gemv_q8_r4_k512_i8_bf16",
                (true, DType::F32) => "gemv_q8_r4_k512_i8_f32out",
                (false, DType::BF16) => "gemv_q8_r4_i8_bf16",
                (false, DType::F32) => "gemv_q8_r4_i8_f32out",
                _ => anyhow::bail!("gemv output must be BF16 or F32"),
            };
            let tg = if k == 512 { 32 } else { 64 };
            let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[
                    w.codes.binding(),
                    w.scales.binding(),
                    w.biases.binding(),
                    x.binding(),
                    y.binding(),
                ],
                &[&u32_bytes(k), &u32_bytes(w.group_size), &u32_bytes(n)],
                Grid::Threadgroups {
                    groups: (n.div_ceil(8), 1, 1),
                    threadgroup: (tg, 1, 1),
                },
            );
        }
        if q8_r1_i8_ok(ctx, w) {
            let fn_name = match y.dtype() {
                DType::BF16 => "gemv_q8_r1_i8_bf16",
                DType::F32 => "gemv_q8_r1_i8_f32out",
                _ => anyhow::bail!("gemv output must be BF16 or F32"),
            };
            let sg = q8_r1_sg_for(ctx, n).min(n.max(1));
            let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[
                    w.codes.binding(),
                    w.scales.binding(),
                    w.biases.binding(),
                    x.binding(),
                    y.binding(),
                ],
                &[&u32_bytes(k), &u32_bytes(w.group_size), &u32_bytes(n)],
                Grid::Threadgroups {
                    groups: (n.div_ceil(sg), 1, 1),
                    threadgroup: (32 * sg, 1, 1),
                },
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    let requested_rows =
        if w.bits == 4 && y.dtype() == DType::BF16 { Q4_GEMV_ROWS } else { 1 };
    #[cfg(target_os = "linux")]
    let requested_rows = 1;
    let packed_rows = if n.is_multiple_of(requested_rows) { requested_rows } else { 1 };
    let fn_name = match (w.bits, y.dtype(), packed_rows) {
        (4, DType::BF16, 1) => "gemv_q4_bf16",
        (4, DType::BF16, 2) => "gemv_q4_bf16_2row",
        (4, DType::F32, 1) => "gemv_q4_bf16_f32out",
        (8, DType::BF16, 1) => "gemv_q8_bf16",
        (8, DType::F32, 1) => "gemv_q8_bf16_f32out",
        _ => anyhow::bail!("gemv output must be BF16 or F32"),
    };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            y.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(w.group_size)],
        Grid::Threadgroups { groups: (n / packed_rows, 1, 1), threadgroup: (32, 1, 1) },
    )
}

#[cfg(target_os = "linux")]
pub(crate) fn q4_i8_enabled(ctx: &MetalContext) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ctx.shader_int8()
        && *ON.get_or_init(|| {
            !matches!(
                std::env::var("LILY_Q4_I8").ok().as_deref(),
                Some("0") | Some("false") | Some("no")
            )
        })
}

/// Vulkan: a 4-bit GEMV through the raw-code projection body at one
/// activation row (`vulkan/quant_rows.glsl`), with its params and grid.
#[cfg(target_os = "linux")]
fn gemv_q4_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    indirect: Option<&Tensor>,
) -> Result<()> {
    let (n, k) = (w.out_features(), w.in_features());
    let (lanes_log2, rows) = rows_layout(w);
    let i8 = q4_i8_enabled(ctx);
    let fn_name = match (i8, y.dtype(), rows) {
        (true, DType::BF16, 1) => "gemv_q4_i8_bf16",
        (true, DType::BF16, _) => "gemv_q4_i8_bf16_2row",
        (true, DType::F32, 1) => "gemv_q4_i8_bf16_f32out",
        (true, DType::F32, _) => "gemv_q4_i8_bf16_f32out_2row",
        (false, DType::BF16, 1) => "gemv_q4_bf16",
        (false, DType::BF16, _) => "gemv_q4_bf16_2row",
        (false, DType::F32, 1) => "gemv_q4_bf16_f32out",
        (false, DType::F32, _) => "gemv_q4_bf16_f32out_2row",
        _ => anyhow::bail!("gemv output must be BF16 or F32"),
    };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    let bindings = [
        w.codes.binding(),
        w.scales.binding(),
        w.biases.binding(),
        x.binding(),
        y.binding(),
    ];
    let p_k = u32_bytes(k);
    let p_n = u32_bytes(n);
    let p_gs = u32_bytes(w.group_size);
    let p_ls = u32_bytes(lanes_log2);
    let params: [&[u8]; 4] = [&p_k, &p_n, &p_gs, &p_ls];
    let grid = rows_grid(n, lanes_log2, rows);
    if let Some(ind) = indirect {
        let Grid::Threadgroups { groups, threadgroup } = grid else {
            unreachable!("rows_grid always returns Threadgroups");
        };
        return pass.dispatch_indirect_at(
            &pipeline,
            &bindings,
            &params,
            ind.binding(),
            groups,
            threadgroup,
        );
    }
    pass.dispatch_at(&pipeline, &bindings, &params, grid)
}

/// Workgroup count on the X axis for [`gemv_quant_indirect`].
#[cfg(target_os = "linux")]
pub fn gemv_quant_groups_x(w: &QuantWeights) -> Result<usize> {
    let (n, _) = check_quant(w)?;
    if w.bits == 4 {
        let (lanes_log2, rows) = rows_layout(w);
        let Grid::Threadgroups { groups, .. } = rows_grid(n, lanes_log2, rows) else {
            unreachable!();
        };
        Ok(groups.0)
    } else {
        Ok(n)
    }
}

/// Single-row affine GEMV dispatched via a GPU indirect command buffer.
#[cfg(target_os = "linux")]
pub fn gemv_quant_indirect(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    indirect: &Tensor,
) -> Result<()> {
    let (n, k) = check_quant(w)?;
    ensure!(x.numel() == k, "x numel {} != K {k}", x.numel());
    ensure!(y.numel() == n, "y numel {} != N {n}", y.numel());
    if w.bits == 4 {
        return gemv_q4_rows(ctx, pass, w, x, y, Some(indirect));
    }
    let use_r1_i8 = q8_r1_i8_ok(ctx, w);
    let fn_name = match (use_r1_i8, y.dtype()) {
        (true, DType::BF16) => "gemv_q8_r1_i8_bf16",
        (true, DType::F32) => "gemv_q8_r1_i8_f32out",
        (false, DType::BF16) => "gemv_q8_bf16",
        (false, DType::F32) => "gemv_q8_bf16_f32out",
        _ => anyhow::bail!("gemv output must be BF16 or F32"),
    };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    let p_k = u32_bytes(k);
    let p_gs = u32_bytes(w.group_size);
    let p_n = u32_bytes(n);
    let params: &[&[u8]] =
        if use_r1_i8 { &[&p_k, &p_gs, &p_n] } else { &[&p_k, &p_gs] };
    pass.dispatch_indirect_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            y.binding(),
        ],
        params,
        indirect.binding(),
        (n, 1, 1),
        (32, 1, 1),
    )
}

/// The GEMVs of one dependency level that read the same `x`: `y = W x` for
/// each `(W, y)` of `sets`, every `y` BF16 or F32 on its own. On Metal the
/// dispatches of a level overlap and this is a GEMV per set. On Vulkan they
/// do not (measured 2026-11-10, `dense_shared_levels_timing`: a decode
/// step's router level takes as three dispatches the sum of what each takes
/// alone, 18.9 us, and 14.0 as one), so the sets of one code width, row
/// length and group size go out as one dispatch, up to four at a time
/// (`gemv_q8_sets`, `gemv_q4_sets`); each output is the bits `gemv_quant`
/// gives it.
pub fn gemv_quant_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        for bits in [4usize, 8] {
            let same: Vec<(&QuantWeights, &Tensor)> = sets
                .iter()
                .copied()
                .filter(|(w, _)| w.mode() == QuantMode::Affine && w.bits == bits)
                .collect();
            let allow_mixed_gs = bits == 8
                && same.iter().all(|(w, _)| {
                    q8_r1_i8_ok(ctx, w)
                        && w.group_size.is_power_of_two()
                        && w.group_size >= 16
                });
            let fused = same.len() >= 2
                && same.iter().all(|(w, _)| {
                    w.in_features() == same[0].0.in_features()
                        && (allow_mixed_gs || w.group_size == same[0].0.group_size)
                });
            for group in same.chunks(if fused { SETS_MAX } else { 1 }) {
                match group {
                    [(w, y)] => gemv_quant(ctx, pass, w, x, y)?,
                    _ => gemv_sets_dispatch(ctx, pass, x, group, None)?,
                }
            }
        }
        for &(w, y) in sets {
            if w.mode() != QuantMode::Affine || !matches!(w.bits, 4 | 8) {
                gemv_quant(ctx, pass, w, x, y)?;
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    for (w, y) in sets {
        gemv_quant(ctx, pass, w, x, y)?;
    }
    Ok(())
}

/// Weights one multi-weight dispatch of the Vulkan projection kernels takes;
/// must match `QR_SETS` in `vulkan/quant_rows.glsl` and `gemv_q8_sets`.
#[cfg(target_os = "linux")]
pub(crate) const SETS_MAX: usize = 4;

/// The buffers, params and grid of a multi-weight dispatch of the Vulkan
/// projection kernels (`vulkan/quant_rows.glsl`, `QR_SETS`; `gemv_q8_sets`)
/// over `a` `[m, K]` (or `[K]`), and the weight rows per lane. `layout` is
/// the kernel's fixed lanes per row set (log2) and rows per lane; without
/// one they are the raw-code body's choice for the sets' bytes together (a
/// row's bits depend on neither). The sets share a code width, K and group
/// size.
#[cfg(target_os = "linux")]
#[allow(clippy::type_complexity)]
pub(crate) fn sets_dispatch_args<'a>(
    a: &'a Tensor,
    sets: &[(&'a QuantWeights, &'a Tensor)],
    layout: Option<(usize, usize)>,
) -> Result<(usize, Vec<(&'a crate::metal::GpuBuffer, usize)>, [u32; 8], Grid)> {
    sets_dispatch_args_inner(a, sets, layout, false)
}

#[cfg(target_os = "linux")]
#[allow(clippy::type_complexity)]
fn sets_dispatch_args_inner<'a>(
    a: &'a Tensor,
    sets: &[(&'a QuantWeights, &'a Tensor)],
    layout: Option<(usize, usize)>,
    allow_mixed_gs: bool,
) -> Result<(usize, Vec<(&'a crate::metal::GpuBuffer, usize)>, [u32; 8], Grid)> {
    ensure!(
        (1..=SETS_MAX).contains(&sets.len()),
        "a multi-weight projection takes 1..={SETS_MAX} weights (got {})",
        sets.len()
    );
    let first = sets[0].0;
    let (k, bits) = (first.in_features(), first.bits);
    let mut code_bytes = 0;
    let mut ns = [0u32; SETS_MAX];
    let mut f32_mask = 0u32;
    for (s, (w, c)) in sets.iter().enumerate() {
        let (n, wk) = check_quant(w)?;
        ensure!(
            wk == k
                && w.bits == bits
                && (allow_mixed_gs || w.group_size == first.group_size),
            "the weights of a multi-weight projection differ in K, bits or group size"
        );
        ensure!(
            matches!(c.dtype(), DType::BF16 | DType::F32),
            "projection output must be BF16 or F32"
        );
        crate::kernels::ensure_disjoint(a, c, "projection input/output")?;
        for (ow, _) in sets {
            crate::kernels::ensure_disjoint_quant(ow, c, "projection weight/output")?;
        }
        code_bytes += n * k * bits / 8;
        ns[s] = n as u32;
        f32_mask |= u32::from(c.dtype() == DType::F32) << s;
    }
    let (lanes_log2, rows) =
        layout.unwrap_or((rows_lanes_log2(k, bits), rows_per_lane(code_bytes)));
    // Unused sets repeat the first one's buffers, with no rows.
    let set = |s: usize| sets.get(s).unwrap_or(&sets[0]);
    let mut buffers = vec![
        first.codes.binding(),
        first.scales.binding(),
        first.biases.binding(),
        a.binding(),
        sets[0].1.binding(),
    ];
    for s in 1..SETS_MAX {
        let (w, c) = *set(s);
        buffers.extend([
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            c.binding(),
        ]);
    }
    let params = [
        k as u32,
        ns[0],
        first.group_size as u32,
        lanes_log2 as u32,
        ns[1],
        ns[2],
        ns[3],
        f32_mask,
    ];
    let rows_per_sg = (32 >> lanes_log2) * rows;
    let subgroups: usize =
        sets.iter().map(|(w, _)| w.out_features().div_ceil(rows_per_sg)).sum();
    let grid =
        Grid::Threadgroups { groups: (subgroups, 1, 1), threadgroup: (32, 1, 1) };
    Ok((rows, buffers, params, grid))
}

#[cfg(target_os = "linux")]
fn q8_r4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LILY_QWEN4_Q8_R4").ok().as_deref(),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

#[cfg(target_os = "linux")]
fn q8_r1_i8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_QWEN4_Q8_R1_I8").ok().as_deref(),
            Some("0") | Some("false") | Some("no")
        )
    })
}

#[cfg(target_os = "linux")]
fn parse_q8_r1_sg_env(var: &str) -> Option<usize> {
    match std::env::var(var).ok().as_deref() {
        Some("1") => Some(1),
        Some("2") => Some(2),
        Some("4") => Some(4),
        Some("8") => Some(8),
        Some("16") => Some(16),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn q8_r1_sg() -> usize {
    static SG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SG.get_or_init(|| parse_q8_r1_sg_env("LILY_Q8_R1_SG").unwrap_or(8))
}

/// Subgroups per workgroup for `gemv_q8_r1_i8_*` at `rows` output rows.
/// Allows independent tuning of narrow projections (`LILY_Q8_R1_SMALL_SG` for
/// `rows <= 2048`), huge LM heads (`LILY_Q8_R1_LMHEAD_SG` for `rows >= 65536`),
/// and general projections (`LILY_Q8_R1_SG`).
#[cfg(target_os = "linux")]
fn q8_r1_sg_for(ctx: &MetalContext, rows: usize) -> usize {
    static SMALL: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static LMHEAD: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let max_sg = (ctx.max_workgroup_invocations() / 32).max(1);
    let sg = if rows >= 65_536
        && let Some(sg) =
            *LMHEAD.get_or_init(|| parse_q8_r1_sg_env("LILY_Q8_R1_LMHEAD_SG"))
    {
        sg
    } else if rows <= 2_048
        && let Some(sg) =
            *SMALL.get_or_init(|| parse_q8_r1_sg_env("LILY_Q8_R1_SMALL_SG"))
    {
        sg
    } else {
        q8_r1_sg()
    };
    sg.min(max_sg)
}

/// Whether the 1-row/SG `shaderInt8` Q8 GEMV (`gemv_q8_r1_i8_*`) should run:
/// default ON on `shaderInt8` GPUs when `LILY_QWEN4_Q8_R4!=1`, for
/// `K >= 512` (keeping `K = 320, 128, 64` bit-identical to `hc.comp`).
#[cfg(target_os = "linux")]
fn q8_r1_i8_ok(ctx: &MetalContext, w: &QuantWeights) -> bool {
    !q8_r4_enabled()
        && q8_r1_i8_enabled()
        && ctx.shader_int8()
        && w.bits == 8
        && w.in_features() >= 512
        && w.in_features().is_multiple_of(16)
}

/// Whether [`gemv_q8_r1_i8_hc_inject`] can compute `y = w . x` and fuse
/// `hc_inject_bf16` in place into `hyper[g * n]`.
#[cfg(target_os = "linux")]
pub fn gemv_q8_r1_i8_hc_inject_supported(
    ctx: &MetalContext,
    w: &QuantWeights,
    x: &Tensor,
    g: usize,
) -> bool {
    if !q8_r1_i8_ok(ctx, w) || g == 0 || u32::try_from(g).is_err() {
        return false;
    }
    let Ok((n, k)) = check_quant(w) else {
        return false;
    };
    n > 0
        && u32::try_from(n).is_ok()
        && u32::try_from(k).is_ok()
        && u32::try_from(w.group_size).is_ok()
        && g.checked_mul(n).is_some()
        && x.dtype() == DType::BF16
        && x.numel() == k
        && x.binding().1.is_multiple_of(4)
}

/// Single-row `shaderInt8` Q8 GEMV with fused `hc_inject_bf16` epilogue,
/// bit-identical to `gemv_q8_r1_i8_bf16` followed by `hc_inject_bf16`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_r1_i8_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    hyper: &Tensor,
    inj: &Tensor,
    g: usize,
) -> Result<()> {
    use anyhow::Context as _;

    ensure!(
        gemv_q8_r1_i8_hc_inject_supported(ctx, w, x, g),
        "gemv_q8_r1_i8_hc_inject unsupported for bits={} k={} n={} g={g}",
        w.bits,
        w.in_features(),
        w.out_features()
    );
    let (n, k) = check_quant(w)?;
    let k_u32 = u32::try_from(k).context("k exceeds u32")?;
    let gs_u32 = u32::try_from(w.group_size).context("gs exceeds u32")?;
    let n_u32 = u32::try_from(n).context("n exceeds u32")?;
    let g_u32 = u32::try_from(g).context("g exceeds u32")?;
    let hyper_elems = g.checked_mul(n).context("hyper element count overflow")?;
    ensure!(
        hyper.dtype() == DType::BF16 && hyper.numel() == hyper_elems,
        "hyper must be BF16 [{g} * {n}]"
    );
    ensure!(inj.dtype() == DType::BF16 && inj.numel() == g, "inj must be BF16 [{g}]");
    crate::kernels::ensure_disjoint_quant(w, hyper, "gemv hc_inject weight/hyper")?;
    crate::kernels::ensure_disjoint(x, hyper, "gemv hc_inject input/hyper")?;
    crate::kernels::ensure_disjoint(inj, hyper, "gemv hc_inject inj/hyper")?;
    let inv_g = 1.0f32 / g as f32;
    let sg = q8_r1_sg_for(ctx, n).min(n.max(1));
    let pipeline = ctx.pipeline("gemv_q8_r1_i8_hc_inject", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            hyper.binding(),
            inj.binding(),
        ],
        &[
            &k_u32.to_ne_bytes(),
            &gs_u32.to_ne_bytes(),
            &n_u32.to_ne_bytes(),
            &g_u32.to_ne_bytes(),
            &inv_g.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(sg), 1, 1),
            threadgroup: (32 * sg, 1, 1),
        },
    )
}

/// Whether [`gemv_q8_r1_i8_from_swiglu`] can fuse `silu(gate) * up` directly
/// into the `shaderInt8` Q8 GEMV (`y = w . bf16(silu(gate) * up)`).
#[cfg(target_os = "linux")]
pub fn gemv_q8_r1_i8_from_swiglu_supported(
    ctx: &MetalContext,
    w: &QuantWeights,
    gate: &Tensor,
    up: &Tensor,
    y: &Tensor,
) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_QWEN4_SWIGLU_FUSE").ok().as_deref(),
            Some("0") | Some("false") | Some("no")
        )
    });
    if !enabled || !q8_r1_i8_ok(ctx, w) || y.dtype() != DType::BF16 {
        return false;
    }
    let Ok((n, k)) = check_quant(w) else {
        return false;
    };
    n > 0
        && u32::try_from(n).is_ok()
        && u32::try_from(k).is_ok()
        && u32::try_from(w.group_size).is_ok()
        && gate.dtype() == DType::BF16
        && up.dtype() == DType::BF16
        && gate.numel() == k
        && up.numel() == k
        && y.numel() == n
        && gate.binding().1.is_multiple_of(4)
        && up.binding().1.is_multiple_of(4)
}

/// Fused `y = w . bf16(silu(gate) * up)` for affine Q8 weights.
#[cfg(target_os = "linux")]
pub fn gemv_q8_r1_i8_from_swiglu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    gate: &Tensor,
    up: &Tensor,
    y: &Tensor,
) -> Result<()> {
    use anyhow::Context as _;

    ensure!(
        gemv_q8_r1_i8_from_swiglu_supported(ctx, w, gate, up, y),
        "gemv_q8_r1_i8_from_swiglu unsupported for bits={} k={} n={}",
        w.bits,
        w.in_features(),
        w.out_features()
    );
    let (n, k) = check_quant(w)?;
    let k_u32 = u32::try_from(k).context("k exceeds u32")?;
    let gs_u32 = u32::try_from(w.group_size).context("gs exceeds u32")?;
    let n_u32 = u32::try_from(n).context("n exceeds u32")?;
    crate::kernels::ensure_disjoint_quant(w, y, "gemv from_swiglu weight/out")?;
    crate::kernels::ensure_disjoint(gate, y, "gemv from_swiglu gate/out")?;
    crate::kernels::ensure_disjoint(up, y, "gemv from_swiglu up/out")?;
    let sg = q8_r1_sg_for(ctx, n).min(n.max(1));
    let pipeline =
        ctx.pipeline("gemv_q8_r1_i8_from_swiglu", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            gate.binding(),
            up.binding(),
            y.binding(),
        ],
        &[&k_u32.to_ne_bytes(), &gs_u32.to_ne_bytes(), &n_u32.to_ne_bytes()],
        Grid::Threadgroups {
            groups: (n.div_ceil(sg), 1, 1),
            threadgroup: (32 * sg, 1, 1),
        },
    )
}

/// Target for fusing the BF16 MoE router GEMV (`E <= 256`) and softmax/top-K
/// selection (`moe_router_topk_e8`) directly into Level 0's Q8 `gemv_sets`.
#[cfg(target_os = "linux")]
pub struct RouterBf16TopkTarget<'a> {
    pub w: &'a crate::kernels::qwen_gguf::QWeight,
    pub logits: &'a Tensor,
    pub indices: &'a Tensor,
    pub scores: &'a Tensor,
    pub done: &'a Tensor,
    pub renorm: bool,
}

#[cfg(target_os = "linux")]
fn moe_router_fuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_MOE_ROUTER_FUSE").ok().as_deref(),
            Some("0") | Some("false") | Some("no")
        )
    })
}

#[cfg(target_os = "linux")]
fn moe_router_sg(ctx: &MetalContext, renorm: bool) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(sg) =
        *ENV.get_or_init(|| match std::env::var("LILY_MOE_ROUTER_SG").ok().as_deref() {
            Some("1") => Some(1),
            Some("2") => Some(2),
            Some("4") => Some(4),
            Some("8") => Some(8),
            _ => None,
        })
    {
        return sg;
    }
    if !renorm {
        return 8;
    }
    if ctx.is_m5_ultra() { 4 } else { q8_r1_sg() }
}

/// Whether [`gemv_q8_r1_i8_sets_router_bf16_topk_e8`] can fuse two affine Q8
/// sets (`shared.gate_up_proj`, `shared_gate`), the BF16 router GEMV, and
/// `moe_router_topk_e8` into one dispatch with zero intermediate barrier.
#[cfg(target_os = "linux")]
pub fn gemv_q8_r1_i8_sets_router_bf16_topk_e8_supported(
    ctx: &MetalContext,
    x: &Tensor,
    s0: (&QuantWeights, &Tensor),
    s1: (&QuantWeights, &Tensor),
    router: &RouterBf16TopkTarget<'_>,
) -> bool {
    if !moe_router_fuse_enabled()
        || !ctx.shader_int8()
        || ctx.max_workgroup_invocations() < 256
    {
        return false;
    }
    let (w0, y0) = s0;
    let (w1, y1) = s1;
    if !q8_r1_i8_ok(ctx, w0)
        || !q8_r1_i8_ok(ctx, w1)
        || !w0.group_size.is_power_of_two()
        || w0.group_size < 16
        || !w1.group_size.is_power_of_two()
        || w1.group_size < 16
    {
        return false;
    }
    let (Ok((n0, k0)), Ok((n1, k1))) = (check_quant(w0), check_quant(w1)) else {
        return false;
    };
    if k0 != k1 || k0 < 512 || !k0.is_multiple_of(32) || u32::try_from(k0).is_err() {
        return false;
    }
    if n0 == 0 || n1 == 0 || u32::try_from(n0).is_err() || u32::try_from(n1).is_err() {
        return false;
    }
    if x.dtype() != DType::BF16 || x.numel() != k0 || !x.binding().1.is_multiple_of(4) {
        return false;
    }
    if !matches!(y0.dtype(), DType::BF16 | DType::F32)
        || y0.numel() != n0
        || !matches!(y1.dtype(), DType::BF16 | DType::F32)
        || y1.numel() != n1
    {
        return false;
    }
    let rw = router.w;
    let e = rw.rows;
    let top_k = router.indices.numel();
    let sg = moe_router_sg(ctx, router.renorm);
    if rw.ty != crate::gguf::GgmlType::Bf16
        || rw.cols != k0
        || rw.row_bytes != k0 * 2
        || !rw.t.binding().1.is_multiple_of(4)
        || e == 0
        || e > 256
        || top_k == 0
        || top_k > 32
        || top_k > e
    {
        return false;
    }
    if !router.renorm && e.clamp(32, 256).next_multiple_of(32) != 32 * sg {
        return false;
    }
    router.logits.dtype() == DType::F32
        && router.logits.numel() == e
        && router.indices.dtype() == DType::U32
        && router.scores.dtype() == DType::F32
        && router.scores.numel() == top_k
        && router.done.dtype() == DType::U32
        && router.done.numel() == 1
        && router.logits.binding().1.is_multiple_of(4)
        && router.indices.binding().1.is_multiple_of(4)
        && router.scores.binding().1.is_multiple_of(4)
        && router.done.binding().1.is_multiple_of(4)
}

/// Fused Level-0 MoE dispatch: BF16 router GEMV + last-WG atomic
/// `moe_router_topk_e8` + two affine Q8 projections (`s0`, `s1`).
#[cfg(target_os = "linux")]
pub fn gemv_q8_r1_i8_sets_router_bf16_topk_e8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    s0: (&QuantWeights, &Tensor),
    s1: (&QuantWeights, &Tensor),
    router: &RouterBf16TopkTarget<'_>,
) -> Result<()> {
    ensure!(
        gemv_q8_r1_i8_sets_router_bf16_topk_e8_supported(ctx, x, s0, s1, router),
        "gemv_q8_r1_i8_sets_router_bf16_topk_e8 preconditions not met"
    );
    let (w0, y0) = s0;
    let (w1, y1) = s1;
    let (n0, k) = check_quant(w0)?;
    let (n1, _) = check_quant(w1)?;
    let e = router.w.rows;
    let top_k = router.indices.numel();
    let outs = [y0, y1, router.logits, router.indices, router.scores, router.done];
    for (i, out) in outs.iter().enumerate() {
        crate::kernels::ensure_disjoint(x, out, "moe l0 input/out")?;
        crate::kernels::ensure_disjoint_quant(w0, out, "moe l0 s0/out")?;
        crate::kernels::ensure_disjoint_quant(w1, out, "moe l0 s1/out")?;
        crate::kernels::ensure_disjoint(&router.w.t, out, "moe l0 router_w/out")?;
        for other in &outs[i + 1..] {
            crate::kernels::ensure_disjoint(out, other, "moe l0 out/out")?;
        }
    }
    let sg = moe_router_sg(ctx, router.renorm);
    let router_wgs = e.div_ceil(sg);
    let q8_wgs = (n0 + n1).div_ceil(sg);
    let total_wgs = router_wgs + q8_wgs;
    let gs_pack =
        w0.group_size.trailing_zeros() | (w1.group_size.trailing_zeros() << 8);
    let f32_mask = u32::from(y0.dtype() == DType::F32)
        | (u32::from(y1.dtype() == DType::F32) << 1);
    let pipeline = ctx.pipeline(
        "gemv_q8_r1_i8_sets_router_bf16_topk_e8",
        SOURCE,
        MslVersion::V3_1,
    )?;
    pass.dispatch_at(
        &pipeline,
        &[
            x.binding(),
            w0.codes.binding(),
            w0.scales.binding(),
            w0.biases.binding(),
            y0.binding(),
            w1.codes.binding(),
            w1.scales.binding(),
            w1.biases.binding(),
            y1.binding(),
            router.w.t.binding(),
            router.logits.binding(),
            router.indices.binding(),
            router.scores.binding(),
            router.done.binding(),
        ],
        &[
            &u32_bytes(k),
            &u32_bytes(n0),
            &u32_bytes(n1),
            &u32_bytes(e),
            &u32_bytes(top_k),
            &gs_pack.to_ne_bytes(),
            &f32_mask.to_ne_bytes(),
            &u32_bytes(usize::from(router.renorm)),
            &u32_bytes(router_wgs),
        ],
        Grid::Threadgroups { groups: (total_wgs, 1, 1), threadgroup: (32 * sg, 1, 1) },
    )
}

#[cfg(target_os = "linux")]
fn gdn_conv_fuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_GDN_CONV_FUSE").ok().as_deref(),
            Some("0") | Some("false") | Some("no")
        )
    })
}

/// Whether [`gemv_q8_r1_i8_bf16_conv4`] can fuse causal depthwise conv1d
/// (`KD == 4`, in-place window shift + SiLU) into GDN `in_proj`.
#[cfg(target_os = "linux")]
pub fn gemv_q8_r1_i8_bf16_conv4_supported(
    ctx: &MetalContext,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    conv_win: &Tensor,
    conv_w: &Tensor,
    qkv_conv: &Tensor,
) -> bool {
    if !gdn_conv_fuse_enabled() || !q8_r1_i8_ok(ctx, w) || y.dtype() != DType::BF16 {
        return false;
    }
    let Ok((n, k)) = check_quant(w) else {
        return false;
    };
    let conv_c = qkv_conv.numel();
    n > 0
        && conv_c > 0
        && conv_c <= n
        && u32::try_from(n).is_ok()
        && u32::try_from(k).is_ok()
        && u32::try_from(w.group_size).is_ok()
        && u32::try_from(conv_c).is_ok()
        && x.dtype() == DType::BF16
        && x.numel() == k
        && x.binding().1.is_multiple_of(4)
        && y.numel() == n
        && conv_win.dtype() == DType::BF16
        && conv_win.numel() == 3 * conv_c
        && conv_w.dtype() == DType::BF16
        && conv_w.numel() == 4 * conv_c
        && qkv_conv.dtype() == DType::BF16
}

/// Fused GDN `in_proj` (`gemv_q8_r1_i8_bf16`) + in-place causal conv1d
/// (`KD == 4`) + SiLU epilogue on the first `conv_c` rows.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_r1_i8_bf16_conv4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    conv_win: &Tensor,
    conv_w: &Tensor,
    qkv_conv: &Tensor,
) -> Result<()> {
    ensure!(
        gemv_q8_r1_i8_bf16_conv4_supported(ctx, w, x, y, conv_win, conv_w, qkv_conv),
        "gemv_q8_r1_i8_bf16_conv4 preconditions not met"
    );
    let (n, k) = check_quant(w)?;
    let conv_c = qkv_conv.numel();
    for out in [y, conv_win, qkv_conv] {
        crate::kernels::ensure_disjoint_quant(w, out, "gdn conv4 weight/out")?;
        crate::kernels::ensure_disjoint(x, out, "gdn conv4 input/out")?;
        crate::kernels::ensure_disjoint(conv_w, out, "gdn conv4 conv_w/out")?;
    }
    crate::kernels::ensure_disjoint(conv_win, qkv_conv, "gdn conv4 win/qkv_conv")?;
    crate::kernels::ensure_disjoint(y, qkv_conv, "gdn conv4 y/qkv_conv")?;
    crate::kernels::ensure_disjoint(y, conv_win, "gdn conv4 y/win")?;
    let sg = q8_r1_sg_for(ctx, n).min(n.max(1));
    let pipeline =
        ctx.pipeline("gemv_q8_r1_i8_bf16_conv4", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            y.binding(),
            conv_win.binding(),
            conv_w.binding(),
            qkv_conv.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(w.group_size), &u32_bytes(n), &u32_bytes(conv_c)],
        Grid::Threadgroups {
            groups: (n.div_ceil(sg), 1, 1),
            threadgroup: (32 * sg, 1, 1),
        },
    )
}

#[cfg(target_os = "linux")]
fn q8_r4_i8_ok(ctx: &MetalContext, w: &QuantWeights) -> bool {
    q8_r4_enabled()
        && ctx.shader_int8()
        && w.bits == 8
        && w.in_features() >= 512
        && w.in_features().is_multiple_of(512)
}

/// Whether [`gemv_q8_r4_i8_hc_inject`] can compute `y = w . x` and fuse
/// `hc_inject_bf16` in place into `hyper[g * n]`.
#[cfg(target_os = "linux")]
pub fn gemv_q8_r4_i8_hc_inject_supported(
    ctx: &MetalContext,
    w: &QuantWeights,
    x: &Tensor,
    g: usize,
) -> bool {
    if !q8_r4_i8_ok(ctx, w) || g == 0 || u32::try_from(g).is_err() {
        return false;
    }
    let Ok((n, k)) = check_quant(w) else {
        return false;
    };
    n > 0
        && n.checked_add(8).is_some_and(|v| u32::try_from(v).is_ok())
        && u32::try_from(k).is_ok()
        && u32::try_from(w.group_size).is_ok()
        && g.checked_mul(n).is_some()
        && x.dtype() == DType::BF16
        && x.numel() == k
        && x.binding().1.is_multiple_of(4)
}

/// Single-row shaderInt8 Q8 GEMV with fused `hc_inject_bf16` epilogue,
/// bit-identical to `gemv_q8_r4_i8_bf16` followed by `hc_inject_bf16`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_r4_i8_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    hyper: &Tensor,
    inj: &Tensor,
    g: usize,
) -> Result<()> {
    use anyhow::Context as _;

    ensure!(
        gemv_q8_r4_i8_hc_inject_supported(ctx, w, x, g),
        "gemv_q8_r4_i8_hc_inject unsupported for bits={} k={} n={} g={g}",
        w.bits,
        w.in_features(),
        w.out_features()
    );
    let (n, k) = check_quant(w)?;
    let k_u32 = u32::try_from(k).context("k exceeds u32")?;
    let gs_u32 = u32::try_from(w.group_size).context("group_size exceeds u32")?;
    let n_u32 = u32::try_from(n).context("n exceeds u32")?;
    let g_u32 = u32::try_from(g).context("g exceeds u32")?;
    let hyper_elems = g.checked_mul(n).context("hyper element count overflow")?;
    ensure!(
        hyper.dtype() == DType::BF16 && hyper.numel() == hyper_elems,
        "hyper must be BF16 [{g} * {n}]"
    );
    ensure!(inj.dtype() == DType::BF16 && inj.numel() == g, "inj must be BF16 [{g}]");
    crate::kernels::ensure_disjoint_quant(w, hyper, "gemv hc_inject weight/hyper")?;
    crate::kernels::ensure_disjoint(x, hyper, "gemv hc_inject input/hyper")?;
    crate::kernels::ensure_disjoint(inj, hyper, "gemv hc_inject inj/hyper")?;
    let inv_g = 1.0f32 / g as f32;
    let fn_name = if k == 512 {
        "gemv_q8_r4_k512_i8_hc_inject"
    } else {
        "gemv_q8_r4_i8_hc_inject"
    };
    let tg = if k == 512 { 32 } else { 64 };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            hyper.binding(),
            inj.binding(),
        ],
        &[
            &k_u32.to_ne_bytes(),
            &gs_u32.to_ne_bytes(),
            &n_u32.to_ne_bytes(),
            &g_u32.to_ne_bytes(),
            &inv_g.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (n.div_ceil(8), 1, 1), threadgroup: (tg, 1, 1) },
    )
}

#[cfg(target_os = "linux")]
fn gemv_sets_dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
    indirect: Option<&Tensor>,
) -> Result<()> {
    let (k, bits) = (sets[0].0.in_features(), sets[0].0.bits);
    ensure!(x.numel() == k, "x numel {} != K {k}", x.numel());
    for (w, y) in sets {
        ensure!(
            y.numel() == w.out_features(),
            "y numel {} != N {}",
            y.numel(),
            w.out_features()
        );
    }
    let use_q8_r4 = bits == 8
        && indirect.is_none()
        && sets
            .iter()
            .all(|(w, _)| q8_r4_i8_ok(ctx, w) && w.group_size == sets[0].0.group_size);
    let use_q8_r1_i8 = bits == 8
        && !use_q8_r4
        && sets.iter().all(|(w, _)| {
            q8_r1_i8_ok(ctx, w) && w.group_size.is_power_of_two() && w.group_size >= 16
        });
    // The 8-bit GEMV is one subgroup per row, as on Metal; the r4_i8 variant
    // always packs 8 output rows per workgroup.
    let layout = (bits == 8).then_some((5, 1));
    let (rows, buffers, mut params, mut grid) =
        sets_dispatch_args_inner(x, sets, layout, use_q8_r1_i8)?;
    let fn_name = if use_q8_r4 {
        let groups_x: usize =
            sets.iter().map(|(w, _)| w.out_features().div_ceil(8)).sum();
        let tg = if k == 512 { 32 } else { 64 };
        grid = Grid::Threadgroups { groups: (groups_x, 1, 1), threadgroup: (tg, 1, 1) };
        if k == 512 { "gemv_q8_r4_k512_i8_sets" } else { "gemv_q8_r4_i8_sets" }
    } else if use_q8_r1_i8 {
        let mut gs_pack = 0u32;
        for s in 0..SETS_MAX {
            let gs = sets.get(s).unwrap_or(&sets[0]).0.group_size;
            gs_pack |= gs.trailing_zeros() << (8 * s);
        }
        params[3] = gs_pack;
        if indirect.is_none() {
            let total_rows: usize = sets.iter().map(|(w, _)| w.out_features()).sum();
            let sg = q8_r1_sg_for(ctx, total_rows).min(total_rows.max(1));
            grid = Grid::Threadgroups {
                groups: (total_rows.div_ceil(sg), 1, 1),
                threadgroup: (32 * sg, 1, 1),
            };
        }
        "gemv_q8_r1_i8_sets"
    } else {
        let q4_i8 = bits == 4 && q4_i8_enabled(ctx);
        match (bits, q4_i8, rows) {
            (4, true, 1) => "gemv_q4_i8_sets",
            (4, true, _) => "gemv_q4_i8_sets_2row",
            (4, false, 1) => "gemv_q4_sets",
            (4, false, _) => "gemv_q4_sets_2row",
            _ => "gemv_q8_sets",
        }
    };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    let params = params.map(u32::to_ne_bytes);
    let params: Vec<&[u8]> = params.iter().map(|p| &p[..]).collect();
    if let Some(ind) = indirect {
        let Grid::Threadgroups { groups, threadgroup } = grid else {
            unreachable!("sets_dispatch_args always returns Threadgroups");
        };
        return pass.dispatch_indirect_at(
            &pipeline,
            &buffers,
            &params,
            ind.binding(),
            groups,
            threadgroup,
        );
    }
    pass.dispatch_at(&pipeline, &buffers, &params, grid)
}

/// Workgroup count on the X axis for a homogeneous single-dispatch
/// [`gemv_quant_sets_indirect`] call (up to `SETS_MAX` weights of identical
/// `bits`, `in_features`, and `group_size`).
#[cfg(target_os = "linux")]
pub fn gemv_quant_sets_groups_x(
    x: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
) -> Result<usize> {
    let bits = sets[0].0.bits;
    let layout = (bits == 8).then_some((5, 1));
    let allow_mixed_gs = bits == 8
        && sets
            .iter()
            .all(|(w, _)| w.group_size.is_power_of_two() && w.group_size >= 16);
    let (_, _, _, grid) = sets_dispatch_args_inner(x, sets, layout, allow_mixed_gs)?;
    let Grid::Threadgroups { groups, .. } = grid else {
        unreachable!();
    };
    Ok(groups.0)
}

/// Multi-weight affine GEMV dispatched via a GPU indirect command buffer.
#[cfg(target_os = "linux")]
pub fn gemv_quant_sets_indirect(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
    indirect: &Tensor,
) -> Result<()> {
    gemv_sets_dispatch(ctx, pass, x, sets, Some(indirect))
}

/// Writes `out[N, K] = dequant(W)` in bf16.
fn dequant_to_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    out: &Tensor,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    match w.mode() {
        QuantMode::Mxfp8 => {
            return mlx_ext::mlx_dequant_mxfp8(
                ctx,
                pass,
                &w.codes,
                &w.scales,
                w.in_features(),
                w.out_features(),
                out,
            );
        }
        QuantMode::Affine if matches!(w.bits, 2 | 3 | 5 | 6) => {
            return mlx_ext::mlx_dequant_ext(
                ctx,
                pass,
                &w.codes,
                &w.scales,
                &w.biases,
                w.bits,
                w.group_size,
                w.in_features(),
                w.out_features(),
                out,
            );
        }
        _ => {}
    }
    let (n, k) = check_quant(w)?;
    ensure!(
        out.shape() == [n, k] && out.dtype() == DType::BF16,
        "dequant out must be BF16 [{n}, {k}], got {:?} {:?}",
        out.shape(),
        out.dtype()
    );
    let fn_name = if w.bits == 4 { "dequant_q4_bf16" } else { "dequant_q8_bf16" };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    #[cfg(target_os = "linux")]
    let (grid_x, tg_x) = {
        // One thread processes one 16-byte uvec4 of codes (16 Q8 or 32 Q4).
        let gx = k / (128 / w.bits);
        (gx, gx.min(256))
    };
    #[cfg(not(target_os = "linux"))]
    let (grid_x, tg_x) = (k / (32 / w.bits), 32);
    pass.dispatch_at(
        &pipeline,
        &[w.codes.binding(), w.scales.binding(), w.biases.binding(), out.binding()],
        &[&u32_bytes(k), &u32_bytes(w.group_size)],
        Grid::Threads { grid: (grid_x, n, 1), threadgroup: (tg_x, 1, 1) },
    )
}

/// Dequantizes `W` into bf16 scratch, then computes
/// `C[M, N] = A[M, K] . W[N, K]^T`.
pub fn gemm_quant_bf16_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    scratch: &Tensor,
) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    let (n, k) = check_quant(w)?;
    #[cfg(target_os = "linux")]
    let (n, k) = if w.mode() == QuantMode::Affine && matches!(w.bits, 4 | 8) {
        check_quant(w)?
    } else {
        (w.out_features(), w.in_features())
    };
    ensure!(
        scratch.numel() >= n * k && scratch.dtype() == DType::BF16,
        "dequant scratch holds {} bf16 elements, needs {}",
        scratch.numel(),
        n * k
    );
    let staged = scratch.view(0, &[n, k])?;
    dequant_to_bf16(ctx, pass, w, &staged)?;
    // The GEMM reads the staged dequant, and the next projection's dequant
    // must not overwrite the staging while it does: both edges get barriers
    // (no-ops on a serial encoder; the staged path is only taken for chunks
    // past the skinny kernels' row limit, where the GEMMs fill the GPU).
    pass.level_barrier(&[&staged])?;
    gemm_bf16_nt(ctx, pass, a, &staged, c)?;
    pass.level_barrier(&[c])
}

/// A layout of the Vulkan dense quantized GEMM that dequantizes in its
/// multiply loop (`vulkan/quant_dense.glsl`), over 16-row blocks of the
/// weight: with `k` 1 a subgroup per block, running `mb` 16-row blocks of
/// the activations; with `k` > 1 a threadgroup of `k` subgroups per block
/// that split K between them and add their fp32 partial sums (a power of
/// two, `k * mb` at most 32). Only `k` > 1 changes the staged route's bits.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FusedTile {
    pub mb: usize,
    pub k: usize,
}

#[cfg(target_os = "linux")]
impl FusedTile {
    pub fn kernel(self, bits: usize) -> Result<&'static str> {
        ensure!(
            self.k == 1 || (self.k.is_power_of_two() && self.k * self.mb <= 32),
            "no fused dense GEMM tile {self:?}"
        );
        Ok(match (bits, self.k > 1, self.mb) {
            (4, false, 1) => "gemm_q4_nt_dense_b1",
            (4, false, 2) => "gemm_q4_nt_dense_b2",
            (4, false, 4) => "gemm_q4_nt_dense_b4",
            (8, false, 1) => "gemm_q8_nt_dense_b1",
            (8, false, 2) => "gemm_q8_nt_dense_b2",
            (8, false, 4) => "gemm_q8_nt_dense_b4",
            (4, true, 1) => "gemm_q4_nt_dense_sk_b1",
            (4, true, 2) => "gemm_q4_nt_dense_sk_b2",
            (4, true, 4) => "gemm_q4_nt_dense_sk_b4",
            (8, true, 1) => "gemm_q8_nt_dense_sk_b1",
            (8, true, 2) => "gemm_q8_nt_dense_sk_b2",
            (8, true, 4) => "gemm_q8_nt_dense_sk_b4",
            _ => anyhow::bail!("no fused dense GEMM for {bits} bits, tile {self:?}"),
        })
    }
}

/// Subgroups per threadgroup of the fused dense GEMM (each its own tile).
#[cfg(target_os = "linux")]
const FUSED_SUBGROUPS: usize = 2;

/// Whether the fused dense GEMM takes this weight and these tensors: 4 or 8
/// bits, K a multiple of 64, quant groups at least 64 deep, A `[M, K]` and
/// C of M x N elements, both bf16 at word-aligned addresses.
#[cfg(target_os = "linux")]
pub fn fused_takes(a: &Tensor, w: &QuantWeights, c: &Tensor) -> bool {
    a.shape().len() == 2
        && a.shape()[1] == w.in_features()
        && c.numel() == a.shape()[0] * w.out_features()
        && w.mode() == QuantMode::Affine
        && matches!(w.bits, 4 | 8)
        && w.in_features().is_multiple_of(64)
        && w.group_size >= 64
        && w.group_size.is_power_of_two()
        && a.dtype() == DType::BF16
        && c.dtype() == DType::BF16
        && a.binding().1.is_multiple_of(4)
        && c.binding().1.is_multiple_of(4)
}

/// The fused dense GEMM's tile for an `m`-row chunk through this weight, or
/// `None` where the staged route (dequant to bf16, `gemm_bf16_nt_nax`) is
/// the faster. Measured 2026-11-13 on the M5 Max at the model's shapes, us
/// per call in a chain of barriered calls (`dense_quant_gemm_timing`):
///
/// - A subgroup's multiplies run one after another, about 115 ns each, so
///   one that runs a weight block's whole K is a long chain where N is a
///   few hundred rows or fewer or K is long: q8 320 x 10 240 at 32 rows 158
///   direct. Splitting K over the subgroups of a threadgroup (`k`) shortens
///   it: 19 (k = 16), 4 x 10 240 77 to 18, 512 x 2 560 25 to 10, q4 2 560 x
///   6 144 70 to 42 (k = 4, mb = 2). `fused_tile` picks the tile.
/// - The staged route ties from 384 rows where N and K are both large (q4
///   10 240 x 2 560 618 against 601) and wins from 512; where N is a few
///   hundred, from 2 048 (q8 640 x 2 560 206 against 170); never where it is
///   tiny (4 x 10 240 at 4 096 rows 159 against 437).
#[cfg(target_os = "linux")]
pub fn fused_route(a: &Tensor, w: &QuantWeights, c: &Tensor) -> Option<FusedTile> {
    let (m, n, k) = (a.shape()[0], w.out_features(), w.in_features());
    if !fused_takes(a, w, c) {
        return None;
    }
    let max_m = match (n, k) {
        (..=64, _) => usize::MAX,
        (_, ..=1024) | (..=640, ..=4096) => 1024,
        (..=640, _) => 2048,
        _ => 256,
    };
    (m <= max_m).then(|| fused_tile(m, n, k))
}

/// The fused tile of least estimated time for `m` rows through an `n` x `k`
/// weight. A subgroup's time is its chain: ceil(groups / k) 64-deep groups
/// of 4 mb multiplies at about 0.3 mb + 0.2 us each (with its dequantization
/// and loads), times the waves when the grid holds more than about 480
/// subgroups at once, plus 0.5 us per level of the split's sum. Fitted to
/// the timing grid of 2026-11-13 (m 32 to 1 024, the model's 13 shapes):
/// within 10% of the best tile measured at all but three points, 15 to 26%
/// at those (q4 48 x 2 560 at 256 rows; q8 512 x 2 560 and 12 288 x 2 560
/// at 32, the latter where k = 2 gains: it lost almost everywhere else and
/// is not taken). A split runs at least two groups per subgroup, and a
/// block of activation rows past the chunk's first half-tile is not taken.
#[cfg(target_os = "linux")]
pub fn fused_tile(m: usize, n: usize, k: usize) -> FusedTile {
    let (groups, blocks) = (k / 64, n.div_ceil(16));
    let cost = |t: FusedTile| {
        let subgroups = blocks * m.div_ceil(16 * t.mb) * t.k;
        let waves = (subgroups as f64 / 480.0).max(1.0);
        groups.div_ceil(t.k) as f64 * (0.3 * t.mb as f64 + 0.2) * waves
            + 0.5 * (t.k as f64).log2()
    };
    [1usize, 4, 8, 16]
        .into_iter()
        .flat_map(|split| {
            [1usize, 2, 4].into_iter().map(move |mb| FusedTile { mb, k: split })
        })
        .filter(|t| {
            t.k * t.mb <= 32 && (t.k == 1 || groups >= 2 * t.k) && 8 * t.mb < m.max(9)
        })
        .min_by(|x, y| cost(*x).total_cmp(&cost(*y)))
        .expect("the one-row-block tile always qualifies")
}

/// `C[M, N] = A[M, K] . dequant(W)^T` in one dispatch that dequantizes in
/// its multiply loop, without the staged route's bf16 copy of W: that
/// route's result bit for bit with `tile.k` 1
/// (`gemm_quant_fused_matches_staged`), within an fp32 accumulation's
/// error of it with K split (`gemm_quant_split_matches_reference`).
#[cfg(target_os = "linux")]
pub fn gemm_quant_fused_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    tile: FusedTile,
) -> Result<()> {
    let (n, k) = check_quant(w)?;
    ensure!(fused_takes(a, w, c), "the fused dense GEMM does not take this weight");
    let m = a.shape()[0];
    ensure!(a.shape() == [m, k], "A shape {:?} != [{m}, {k}]", a.shape());
    ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
    let pipeline = ctx.pipeline(tile.kernel(w.bits)?, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m), &u32_bytes(w.group_size)],
        if tile.k > 1 {
            Grid::Threadgroups {
                groups: (n.div_ceil(16), m.div_ceil(16 * tile.mb), 1),
                threadgroup: (32 * tile.k, 1, 1),
            }
        } else {
            Grid::Threadgroups {
                groups: (n.div_ceil(16 * FUSED_SUBGROUPS), m.div_ceil(16 * tile.mb), 1),
                threadgroup: (32 * FUSED_SUBGROUPS, 1, 1),
            }
        },
    )
}

/// Block-mapped grouped GEMM with Q4 dequantization fused into B-tile staging.
/// `tile` must match the configuration used to build the block map.
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_grouped_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    blocks: &Tensor,
    n_blocks: usize,
    tile: MoeTile,
) -> Result<()> {
    let (_, k) = check_quant(w)?;
    ensure!(
        w.bits == 4 && w.group_size == 64 && k.is_multiple_of(64),
        "grouped Q4 GEMM needs 4-bit group-64 weights and K % 64 == 0"
    );
    let (s, ak) = (a.shape()[0], a.shape()[1]);
    ensure!(ak == k, "A K {ak} != weight K {k}");
    let n = c.shape()[1];
    ensure!(c.shape() == [s, n], "C shape {:?} != [{s}, {n}]", c.shape());
    ensure!(n.is_multiple_of(64), "grouped GEMM needs N % 64 == 0 (got {n})");
    ensure!(blocks.dtype() == DType::U32, "block map must be U32");
    ensure!(blocks.numel() >= n_blocks * 4 && n_blocks > 0, "bad block map");
    let kernel = if ctx.matrix_units() {
        tile.nax_kernel()
    } else {
        ensure!(ctx.matrix8_bf16(), "grouped Q4 GEMM needs BF16 cooperative matrices");
        match tile {
            MoeTile::T32Sg4 => "gemm_q4_nt_m8_grouped_t32x4",
            MoeTile::T64Sg4 => "gemm_q4_nt_m8_grouped_t64x4",
        }
    };
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
            blocks.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size)],
        Grid::Threadgroups {
            groups: (n_blocks, 1, 1),
            threadgroup: (32 * tile.simdgroups(), 1, 1),
        },
    )
}

/// Block-mapped grouped GEMM with Q8 affine dequantization fused into B-tile
/// staging. `tile` must match the configuration used to build the block map.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_grouped_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    blocks: &Tensor,
    n_blocks: usize,
    tile: MoeTile,
) -> Result<()> {
    let (w_rows, k) = check_quant(w)?;
    ensure!(
        w.bits == 8
            && w.group_size >= 64
            && w.group_size.is_power_of_two()
            && k.is_multiple_of(64),
        "grouped Q8 GEMM needs 8-bit power-of-two group_size >= 64 weights and K % 64 == 0"
    );
    ensure!(a.shape().len() == 2 && c.shape().len() == 2, "A and C must be 2D");
    ensure!(
        a.dtype() == DType::BF16 && c.dtype() == DType::BF16,
        "A and C must be BF16"
    );
    let (s, ak) = (a.shape()[0], a.shape()[1]);
    ensure!(ak == k, "A K {ak} != weight K {k}");
    let n = c.shape()[1];
    ensure!(c.shape() == [s, n], "C shape {:?} != [{s}, {n}]", c.shape());
    ensure!(n.is_multiple_of(64), "grouped GEMM needs N % 64 == 0 (got {n})");
    ensure!(w_rows.is_multiple_of(n), "weight rows {w_rows} not a multiple of N {n}");
    ensure!(blocks.dtype() == DType::U32, "block map must be U32");
    ensure!(blocks.numel() >= n_blocks * 4 && n_blocks > 0, "bad block map");
    let kernel = if ctx.matrix_units() {
        tile.nax_q8_kernel()
    } else {
        ensure!(ctx.matrix8_bf16(), "grouped Q8 GEMM needs BF16 cooperative matrices");
        tile.m8_q8_kernel()
    };
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
            blocks.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size)],
        Grid::Threadgroups {
            groups: (n_blocks, 1, 1),
            threadgroup: (32 * tile.simdgroups(), 1, 1),
        },
    )
}

/// Whether the INT8/UINT8 16x16x16 cooperative-matrix grouped Q4/Q8 MoE
/// prefill path is enabled for `bits` on this context.
///
/// Measured on J716c M5 Max: affine Q4 MoE (`Qwen3.8-Flash-Next-lily-q4-xl`)
/// wins +3.1–5.4% with bit-identical greedy digests, so Q4 defaults ON
/// (`LILY_INT8_MOE=0` disables it). Affine Q8 MoE (`Qwen4-35B-A3B-oQ8e-mtp`)
/// measured -0.6% vs BF16 NAX, so Q8 remains opt-in via `LILY_INT8_MOE=1`.
#[cfg(target_os = "linux")]
pub fn int8_moe_enabled(ctx: &MetalContext, bits: usize) -> bool {
    crate::kernels::moe_dispatch::int8_moe_mlx_enabled(
        crate::kernels::linear::GpuCaps::from_ctx(ctx),
        bits,
    )
}

/// Tile-aware variant of [`int8_moe_enabled`]: on `matrix16_int8` GPUs, the
/// coalesced `T32Sg4` Q8 grouped kernel (`gemm_q8_nt_nax_i8_grouped_t32x4`,
/// 2 M x 2 N subgroup split) beats BF16 `t32x4` by ~8.5% (+3.2% end-to-end on
/// Qwen4 1K prefill with identical digest), so Q8 `T32Sg4` defaults ON unless
/// `LILY_INT8_MOE=0` disables it. Q8 `T64Sg4` stays on BF16 unless opted in.
#[cfg(target_os = "linux")]
pub fn int8_moe_enabled_for_tile(
    ctx: &MetalContext,
    bits: usize,
    tile: MoeTile,
) -> bool {
    if !ctx.matrix16_int8() {
        return false;
    }
    if bits == 8 && tile == MoeTile::T32Sg4 {
        return !matches!(
            std::env::var("LILY_INT8_MOE").ok().as_deref(),
            Some("0" | "false" | "off")
        );
    }
    int8_moe_enabled(ctx, bits)
}

#[cfg(not(target_os = "linux"))]
pub fn int8_moe_enabled(_ctx: &MetalContext, _bits: usize) -> bool {
    false
}

#[cfg(target_os = "linux")]
type BufferBinding<'a> = (&'a crate::metal::GpuBuffer, usize);

/// Row-stride per Z workgroup slice for INT8 quantizers (well below Vulkan's
/// 65,535 `maxComputeWorkGroupCount[1]` limit, covering up to 2.1B slots).
#[cfg(target_os = "linux")]
const I8_QUANT_GRID_Y_STRIDE: usize = 32_768;

/// Splits a packed INT8-activation buffer (`>= s * k * 5 / 4` bytes) into its
/// `(aq, meta)` GPU bindings for any `k` divisible by 32: `s * k` bytes of
/// `MAT_I8_G32` codes followed by `s * (k / 32) * 8` bytes of `vec2(sx, xsum)`
/// metadata.
#[cfg(target_os = "linux")]
fn i8_g32_bindings_g32(
    packed: &Tensor,
    s: usize,
    k: usize,
) -> Result<(BufferBinding<'_>, BufferBinding<'_>)> {
    ensure!(
        k > 0 && k.is_multiple_of(32),
        "INT8 g32 activations require K > 0 and K % 32 == 0 (got {k})"
    );
    let aq_bytes =
        s.checked_mul(k).ok_or_else(|| anyhow::anyhow!("aq_bytes overflow"))?;
    let meta_bytes = (aq_bytes / 32) * 8;
    let total = aq_bytes
        .checked_add(meta_bytes)
        .ok_or_else(|| anyhow::anyhow!("INT8 g32 buffer size overflow"))?;
    ensure!(
        packed.byte_len() >= total,
        "INT8 g32 buffer holds {} bytes, needs {total} for [{s}, {k}]",
        packed.byte_len()
    );
    let (buf, off) = packed.binding();
    ensure!(off.is_multiple_of(8), "INT8 g32 buffer offset {off} not 8-byte aligned");
    Ok(((buf, off), (buf, off + aq_bytes)))
}

/// Splits a packed INT8-activation buffer (`>= s * k * 5 / 4` bytes) into its
/// `(aq, meta)` GPU bindings for 64-K-stepped grouped GEMM inputs.
#[cfg(target_os = "linux")]
fn i8_g32_bindings(
    packed: &Tensor,
    s: usize,
    k: usize,
) -> Result<(BufferBinding<'_>, BufferBinding<'_>)> {
    ensure!(k.is_multiple_of(64), "INT8 g32 activations require K % 64 == 0 (got {k})");
    i8_g32_bindings_g32(packed, s, k)
}

#[cfg(target_os = "linux")]
fn i8_quant_grid(s: usize, k: usize) -> Grid {
    // 128 threads = 4 subgroups x 4 groups/subgroup = 16 groups (512 elems) per TG.
    Grid::Threadgroups {
        groups: (
            (k / 32).div_ceil(16),
            s.min(I8_QUANT_GRID_Y_STRIDE),
            s.div_ceil(I8_QUANT_GRID_Y_STRIDE),
        ),
        threadgroup: (128, 1, 1),
    }
}

/// Quantizes BF16 `x [s, k]` into packed `MAT_I8_G32` codes + `(sx, xsum)`
/// metadata inside `out` (`>= s * k * 5 / 4` bytes).
#[cfg(target_os = "linux")]
pub fn quant_bf16_to_i8_g32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    out: &Tensor,
) -> Result<()> {
    ensure!(x.dtype() == DType::BF16 && x.shape().len() == 2, "x must be 2D BF16");
    let (s, k) = (x.shape()[0], x.shape()[1]);
    if s == 0 {
        return Ok(());
    }
    let (aq, meta) = i8_g32_bindings(out, s, k)?;
    let pipeline = ctx.pipeline("quant_bf16_to_i8_g32", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), aq, meta],
        &[&u32_bytes(s), &u32_bytes(k)],
        i8_quant_grid(s, k),
    )
}

/// Fused gather (`x[ids[r]]`) + per-32 INT8 quantization into `out`.
#[cfg(target_os = "linux")]
pub fn gather_quant_i8_g32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    ids: &Tensor,
    out: &Tensor,
    s: usize,
    k: usize,
) -> Result<()> {
    ensure!(x.dtype() == DType::BF16 && ids.dtype() == DType::U32, "bad dtypes");
    ensure!(
        x.shape().len() == 2 && x.shape()[1] == k,
        "gather_quant_i8_g32 expects 2D x with cols={k}, got {:?}",
        x.shape()
    );
    ensure!(
        ids.numel() >= s,
        "gather_quant_i8_g32 ids has {} entries, needs at least {s}",
        ids.numel()
    );
    if s == 0 {
        return Ok(());
    }
    let (aq, meta) = i8_g32_bindings(out, s, k)?;
    let pipeline = ctx.pipeline("gather_quant_i8_g32", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), ids.binding(), aq, meta],
        &[&u32_bytes(s), &u32_bytes(k)],
        i8_quant_grid(s, k),
    )
}

/// Fused `silu(gate) * up` + per-32 INT8 quantization into `out`.
#[cfg(target_os = "linux")]
pub fn silu_mul_quant_i8_g32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &Tensor,
    up: &Tensor,
    out: &Tensor,
    s: usize,
    k: usize,
) -> Result<()> {
    ensure!(gate.dtype() == DType::BF16 && up.dtype() == DType::BF16, "bad dtypes");
    ensure!(
        gate.shape() == [s, k] && up.shape() == [s, k],
        "silu_mul_quant_i8_g32 expects [{s}, {k}] gate/up, got {:?} and {:?}",
        gate.shape(),
        up.shape()
    );
    if s == 0 {
        return Ok(());
    }
    let (aq, meta) = i8_g32_bindings(out, s, k)?;
    let pipeline = ctx.pipeline("silu_mul_quant_i8_g32", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[gate.binding(), up.binding(), aq, meta],
        &[&u32_bytes(s), &u32_bytes(k)],
        i8_quant_grid(s, k),
    )
}

/// Block-mapped grouped Q4 GEMM using 16x16x16 `SINT8 x UINT8 -> SINT32`
/// cooperative matrices over packed `MAT_I8_G32` activations in `a_packed`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_grouped_i8_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a_packed: &Tensor,
    s: usize,
    w: &QuantWeights,
    c: &Tensor,
    blocks: &Tensor,
    n_blocks: usize,
    tile: MoeTile,
) -> Result<()> {
    ensure!(w.bits == 4, "gemm_q4_grouped_i8_nt needs 4-bit weights (got {})", w.bits);
    gemm_quant_grouped_i8_nt(ctx, pass, a_packed, s, w, c, blocks, n_blocks, tile)
}

/// Block-mapped grouped Q8 affine GEMM using 16x16x16 `SINT8 x UINT8 -> SINT32`
/// cooperative matrices over packed `MAT_I8_G32` activations in `a_packed`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_grouped_i8_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a_packed: &Tensor,
    s: usize,
    w: &QuantWeights,
    c: &Tensor,
    blocks: &Tensor,
    n_blocks: usize,
    tile: MoeTile,
) -> Result<()> {
    ensure!(w.bits == 8, "gemm_q8_grouped_i8_nt needs 8-bit weights (got {})", w.bits);
    gemm_quant_grouped_i8_nt(ctx, pass, a_packed, s, w, c, blocks, n_blocks, tile)
}

/// Shared block-mapped grouped Q4/Q8 affine INT8 GEMM (`SINT8 x UINT8 -> SINT32`)
/// over packed `MAT_I8_G32` activations in `a_packed`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_quant_grouped_i8_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a_packed: &Tensor,
    s: usize,
    w: &QuantWeights,
    c: &Tensor,
    blocks: &Tensor,
    n_blocks: usize,
    tile: MoeTile,
) -> Result<()> {
    let (_, k) = check_quant(w)?;
    ensure!(
        ctx.matrix16_int8(),
        "grouped INT8 GEMM requires 16x16x16 INT8/UINT8 cooperative matrices"
    );
    ensure!(
        matches!(w.bits, 4 | 8) && w.group_size == 64 && k.is_multiple_of(64),
        "grouped INT8 GEMM needs 4- or 8-bit group-64 weights and K % 64 == 0"
    );
    ensure!(
        w.codes.binding().1.is_multiple_of(4),
        "grouped INT8 GEMM codes offset must be 4-byte aligned"
    );
    let n = c.shape()[1];
    ensure!(c.shape() == [s, n], "C shape {:?} != [{s}, {n}]", c.shape());
    ensure!(n.is_multiple_of(64), "grouped INT8 GEMM needs N % 64 == 0 (got {n})");
    ensure!(blocks.dtype() == DType::U32, "block map must be U32");
    ensure!(blocks.numel() >= n_blocks * 4 && n_blocks > 0, "bad block map");
    let (aq, meta) = i8_g32_bindings(a_packed, s, k)?;
    let kernel =
        if w.bits == 4 { tile.nax_i8_kernel() } else { tile.nax_i8_q8_kernel() };
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            aq,
            meta,
            c.binding(),
            blocks.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size)],
        Grid::Threadgroups {
            groups: (n_blocks, 1, 1),
            threadgroup: (32 * tile.simdgroups(), 1, 1),
        },
    )
}

/// Whether the fused grouped INT8 Gate+Up + BF16-rounded SiLU*up + direct
/// `MAT_I8_G32` quantization path (`gemm_q{4,8}_nt_nax_i8_grouped_gu_t*`) is
/// enabled. Defaults ON; set `LILY_INT8_MOE_GU_FUSE=0` to fall back to
/// separate Gate/Up grouped GEMMs + `silu_mul_quant_i8_g32`.
#[cfg(target_os = "linux")]
pub fn grouped_i8_gu_fused_enabled() -> bool {
    crate::env_tuning::knobs().int8_moe_gu_fuse
}

/// Paired Gate+Up block-mapped grouped Q4/Q8 affine INT8 GEMM
/// (`SINT8 x UINT8 -> SINT32`) with fused RNE BF16 rounding, `SiLU(gate) * up`,
/// and direct `MAT_I8_G32` quantization into `out_packed` (`>= s * n * 5 / 4`
/// bytes) for the Down grouped GEMM.
///
/// Consumes the standard 64-column `blocks` map built by `moe_build_blocks`,
/// splitting each 64-column entry into two 32-column G32 workgroups via
/// `groups = (n_blocks * 2, 1, 1)` (`threadgroup = (128, 1, 1)`, 4 subgroups),
/// supporting any intermediate width `n % 32 == 0` with identical `bits` and
/// `group_size` across `gate_w` and `up_w`. Output bytes (`aq` and `(sx, qsum)`
/// metadata) match unfused `gemm_quant_grouped_i8_nt(gate)` +
/// `gemm_quant_grouped_i8_nt(up)` + `silu_mul_quant_i8_g32` bit for bit.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_quant_grouped_gu_i8_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a_packed: &Tensor,
    s: usize,
    gate_w: &QuantWeights,
    up_w: &QuantWeights,
    out_packed: &Tensor,
    n: usize,
    blocks: &Tensor,
    n_blocks: usize,
    tile: MoeTile,
) -> Result<()> {
    let (w_rows_g, k_g) = check_quant(gate_w)?;
    let (w_rows_u, k_u) = check_quant(up_w)?;
    ensure!(
        ctx.matrix16_int8(),
        "fused grouped INT8 Gate+Up GEMM requires 16x16x16 INT8/UINT8 cooperative matrices"
    );
    ensure!(
        matches!(gate_w.bits, 4 | 8) && up_w.bits == gate_w.bits,
        "fused grouped INT8 Gate+Up GEMM needs matching 4- or 8-bit gate/up weights (got {}/{})",
        gate_w.bits,
        up_w.bits
    );
    ensure!(
        gate_w.group_size >= 64
            && gate_w.group_size.is_power_of_two()
            && up_w.group_size == gate_w.group_size,
        "fused grouped INT8 Gate+Up GEMM needs matching power-of-two group_size >= 64 (got {}/{})",
        gate_w.group_size,
        up_w.group_size
    );
    ensure!(
        k_g == k_u && k_g.is_multiple_of(64),
        "fused grouped INT8 Gate+Up GEMM needs matching K % 64 == 0 (got {k_g}/{k_u})"
    );
    ensure!(
        n > 0 && n.is_multiple_of(32),
        "fused grouped INT8 Gate+Up GEMM needs N % 32 == 0 (got {n})"
    );
    ensure!(
        w_rows_g == w_rows_u && w_rows_g.is_multiple_of(n),
        "fused grouped INT8 Gate+Up GEMM weight rows {w_rows_g}/{w_rows_u} not a matching multiple of N {n}"
    );
    ensure!(blocks.dtype() == DType::U32, "block map must be U32");
    let block_words =
        n_blocks.checked_mul(4).ok_or_else(|| anyhow::anyhow!("n_blocks overflow"))?;
    ensure!(blocks.numel() >= block_words && n_blocks > 0, "bad block map");
    let groups_x = n_blocks
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("fused Gate+Up grid overflow"))?;
    if s == 0 {
        return Ok(());
    }
    let (in_aq, in_meta) = i8_g32_bindings(a_packed, s, k_g)?;
    let (out_aq, out_meta) = i8_g32_bindings_g32(out_packed, s, n)?;
    crate::kernels::ensure_disjoint(
        a_packed,
        out_packed,
        "grouped i8 gu input/output",
    )?;
    crate::kernels::ensure_disjoint_quant(
        gate_w,
        out_packed,
        "grouped i8 gu gate/output",
    )?;
    crate::kernels::ensure_disjoint_quant(up_w, out_packed, "grouped i8 gu up/output")?;
    crate::kernels::ensure_disjoint(blocks, out_packed, "grouped i8 gu blocks/output")?;
    let kernel = if gate_w.bits == 4 {
        tile.nax_i8_gu_kernel()
    } else {
        tile.nax_i8_q8_gu_kernel()
    };
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate_w.codes.binding(),
            gate_w.scales.binding(),
            gate_w.biases.binding(),
            up_w.codes.binding(),
            up_w.scales.binding(),
            up_w.biases.binding(),
            in_aq,
            in_meta,
            out_aq,
            out_meta,
            blocks.binding(),
        ],
        &[&u32_bytes(k_g), &u32_bytes(n), &u32_bytes(gate_w.group_size)],
        Grid::Threadgroups {
            groups: (groups_x, 1, 1),
            threadgroup: (32 * tile.simdgroups(), 1, 1),
        },
    )
}

/// Minimum scratch bytes required by [`quant_bf16_to_i8_g32_b_qs`],
/// [`gemm_quant_i8_nt`], and [`gemm_quant_i8_sets`] for `[m, k]` activations.
#[cfg(target_os = "linux")]
pub fn i8_b_qs_scratch_bytes(m: usize, k: usize) -> Option<usize> {
    if !k.is_multiple_of(32) || m == 0 || k == 0 {
        return None;
    }
    let m_pad = m.div_ceil(16) * 16;
    let aq_bytes = m_pad.checked_mul(k)?;
    let sx_off = (aq_bytes + 255) & !255;
    let meta_bytes = m_pad.checked_mul(k / 32)?.checked_mul(4)?;
    let qs_off = (sx_off.checked_add(meta_bytes)? + 255) & !255;
    qs_off.checked_add(meta_bytes)
}

/// Splits a scratch tensor into `(aq_b, sx_b, qs_b)` bindings matching
/// `i8_quant_bf16_to_g32_b_qs` (`quant_dense_i8.comp`).
#[cfg(target_os = "linux")]
pub fn i8_b_qs_bindings(
    scratch: &Tensor,
    m: usize,
    k: usize,
) -> Result<(BufferBinding<'_>, BufferBinding<'_>, BufferBinding<'_>)> {
    let need = i8_b_qs_scratch_bytes(m, k)
        .ok_or_else(|| anyhow::anyhow!("invalid i8 b_qs shape {m}x{k}"))?;
    ensure!(
        scratch.byte_len() >= need,
        "i8 b_qs scratch {} < {need}",
        scratch.byte_len()
    );
    let m_pad = m.div_ceil(16) * 16;
    let sx_off = (m_pad * k + 255) & !255;
    let meta_bytes = m_pad * (k / 32) * 4;
    let qs_off = (sx_off + meta_bytes + 255) & !255;
    let (buf, base) = scratch.binding();
    ensure!(base.is_multiple_of(4), "i8 b_qs scratch offset {base} not 4-byte aligned");
    Ok(((buf, base), (buf, base + sx_off), (buf, base + qs_off)))
}

/// Quantizes BF16 `a [m, k]` into zero-SMEM `MatB_i8` tiled codes + SoA
/// `(sx_b, qs_b)` inside `scratch` using Splash's `int8_activations.h` rules.
#[cfg(target_os = "linux")]
pub fn quant_bf16_to_i8_g32_b_qs<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    scratch: &'a Tensor,
) -> Result<(BufferBinding<'a>, BufferBinding<'a>, BufferBinding<'a>)> {
    ensure!(a.dtype() == DType::BF16 && a.shape().len() == 2, "a must be 2D BF16");
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (aq_b, sx_b, qs_b) = i8_b_qs_bindings(scratch, m, k)?;
    let pipe = ctx.pipeline("i8_quant_bf16_to_g32_b_qs", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipe,
        &[a.binding(), aq_b, sx_b, qs_b],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (k / 32, m.div_ceil(16), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    Ok((aq_b, sx_b, qs_b))
}

/// Minimum scratch bytes required by [`quant_bf16_to_i8_g64_b_qs`] for `[m, k]`.
#[cfg(target_os = "linux")]
pub fn i8_b_qs_g64_scratch_bytes(m: usize, k: usize) -> Option<usize> {
    if !k.is_multiple_of(64) || m == 0 || k == 0 {
        return None;
    }
    let m_pad = m.div_ceil(16) * 16;
    let aq_bytes = m_pad.checked_mul(k)?;
    let sx_off = (aq_bytes + 255) & !255;
    let meta_bytes = m_pad.checked_mul(k / 64)?.checked_mul(4)?;
    let qs_off = (sx_off.checked_add(meta_bytes)? + 255) & !255;
    qs_off.checked_add(meta_bytes)
}

/// Splits a scratch tensor into `(aq_b, sx_b, qs_b)` bindings matching
/// `i8_quant_bf16_to_g64_b_qs` (`quant_dense_i8.comp`).
#[cfg(target_os = "linux")]
pub fn i8_b_qs_g64_bindings(
    scratch: &Tensor,
    m: usize,
    k: usize,
) -> Result<(BufferBinding<'_>, BufferBinding<'_>, BufferBinding<'_>)> {
    let need = i8_b_qs_g64_scratch_bytes(m, k)
        .ok_or_else(|| anyhow::anyhow!("invalid i8 g64 b_qs shape {m}x{k}"))?;
    ensure!(
        scratch.byte_len() >= need,
        "i8 g64 b_qs scratch {} < {need}",
        scratch.byte_len()
    );
    let m_pad = m.div_ceil(16) * 16;
    let sx_off = (m_pad * k + 255) & !255;
    let meta_bytes = m_pad * (k / 64) * 4;
    let qs_off = (sx_off + meta_bytes + 255) & !255;
    let (buf, base) = scratch.binding();
    ensure!(base.is_multiple_of(4), "i8 b_qs scratch offset {base} not 4-byte aligned");
    Ok(((buf, base), (buf, base + sx_off), (buf, base + qs_off)))
}

/// Quantizes BF16 `a [m, k]` into zero-SMEM `MatB_i8` tiled codes + per-64-K
/// SoA `(sx_b, qs_b)` inside `scratch` using Splash's `int8_activations.h` rules.
#[cfg(target_os = "linux")]
pub fn quant_bf16_to_i8_g64_b_qs<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    scratch: &'a Tensor,
) -> Result<(BufferBinding<'a>, BufferBinding<'a>, BufferBinding<'a>)> {
    ensure!(a.dtype() == DType::BF16 && a.shape().len() == 2, "a must be 2D BF16");
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (aq_b, sx_b, qs_b) = i8_b_qs_g64_bindings(scratch, m, k)?;
    let pipe = ctx.pipeline("i8_quant_bf16_to_g64_b_qs", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipe,
        &[a.binding(), aq_b, sx_b, qs_b],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (k / 64, m.div_ceil(16), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    Ok((aq_b, sx_b, qs_b))
}

/// Whether `gemm_quant_i8_sets` uses group-64 activation quantization
/// (`i8_quant_bf16_to_g64_b_qs` + `gemm_q{4,8}_nt_nax_i8_g64_m128`, accumulating
/// 4 MMAs per 64-K step before a single FP32 rescale). Defaults ON (`true`);
/// set `LILY_AFFINE_I8_G64=0` to force per-32 activation quantization for A/B.
#[cfg(target_os = "linux")]
#[inline]
pub fn affine_i8_g64_enabled() -> bool {
    crate::env_tuning::knobs().affine_i8_g64
}

/// Whether the direct 2x INT8 NAX affine Q4/Q8 dense prefill GEMM
/// (`gemm_q{4,8}_nt_nax_i8_m128` in `quant_dense_i8.comp`) is enabled on this
/// device. Defaults ON on `matrix16_int8` GPUs (`LILY_AFFINE_I8_DENSE=0`
/// disables it for A/B comparison against dequant+BF16 / fused dense).
#[cfg(target_os = "linux")]
pub fn affine_i8_dense_enabled(ctx: &MetalContext) -> bool {
    if !ctx.matrix16_int8() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_AFFINE_I8_DENSE").ok().as_deref(),
            Some("0" | "false" | "off")
        )
    })
}

/// Whether `gemm_quant_i8_sets_prequantized` supports this weight/output pair
/// for `[m, k]` pre-quantized activations.
#[cfg(target_os = "linux")]
fn affine_i8_dense_weight_out_ok(
    m: usize,
    k: usize,
    w: &QuantWeights,
    c: &Tensor,
) -> bool {
    w.out_features() > 0
        && w.in_features() == k
        && m.checked_mul(w.out_features()).is_some_and(|mn| c.numel() == mn)
        && w.mode() == QuantMode::Affine
        && matches!(w.bits, 4 | 8)
        && w.codes.dtype() == DType::U32
        && w.scales.dtype() == DType::BF16
        && w.biases.dtype() == DType::BF16
        && w.biases.shape() == w.scales.shape()
        && k.is_multiple_of(64)
        && k.is_multiple_of(w.group_size)
        && w.group_size >= 64
        && w.group_size.is_power_of_two()
        && w.codes.binding().1.is_multiple_of(16)
        && c.dtype() == DType::BF16
}

/// Whether `gemm_quant_i8_sets` / `gemm_quant_i8_nt` supports this affine
/// weight and activation/output pair.
#[cfg(target_os = "linux")]
pub fn affine_i8_dense_takes(a: &Tensor, w: &QuantWeights, c: &Tensor) -> bool {
    a.shape().len() == 2
        && a.dtype() == DType::BF16
        && affine_i8_dense_weight_out_ok(a.shape()[0], a.shape()[1], w, c)
}

/// Dispatches `gemm_q{4,8}_nt_nax_i8[_g64]_m128` (`64 N x 128 M`, 4N x 1M per
/// subgroup) across one or more affine Q4/Q8 projections whose `[m, k]`
/// activations are already quantized into `scratch` as `(aq_b, sx_b, qs_b)`
/// (either by `quant_bf16_to_i8_g{32,64}_b_qs` or by a fused producer shader
/// such as `gated_rmsnorm_to_i8_g{32,64}_b_qs` /
/// `attn_gate_mul_to_i8_g{32,64}_b_qs`), after the caller's barrier on
/// `scratch`.
///
/// Ordering after the dispatched GEMMs (before reading `c` or reusing
/// `scratch`) is the caller's responsibility, matching `gemm_bf16_nt` and
/// `gemm_quant_fused_nt`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_quant_i8_sets_prequantized(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scratch: &Tensor,
    m: usize,
    k: usize,
    sets: &[(&QuantWeights, &Tensor)],
    use_g64: bool,
) -> Result<()> {
    ensure!(
        ctx.matrix16_int8(),
        "affine INT8 dense GEMM requires 16x16x16 INT8 cooperative matrices"
    );
    if sets.is_empty() || m == 0 {
        return Ok(());
    }
    ensure!(
        k > 0 && k.is_multiple_of(64),
        "affine INT8 dense GEMM needs K % 64 == 0 (got {k})"
    );
    ensure!(
        scratch.binding().1.is_multiple_of(4),
        "affine INT8 dense GEMM requires 4-byte aligned scratch"
    );
    let (aq_b, sx_b, qs_b) = if use_g64 {
        i8_b_qs_g64_bindings(scratch, m, k)?
    } else {
        i8_b_qs_bindings(scratch, m, k)?
    };
    for &(w, c) in sets {
        let (n, wk) = check_quant(w)?;
        ensure!(wk == k, "affine INT8 dense GEMM weight K {wk} != A K {k}");
        ensure!(
            affine_i8_dense_weight_out_ok(m, k, w, c),
            "affine INT8 dense GEMM does not support this weight/tensor layout"
        );
        crate::kernels::ensure_disjoint(scratch, c, "affine i8 scratch/output")?;
        crate::kernels::ensure_disjoint_quant(w, c, "affine i8 weight/output")?;
        let full_tile = w.bits == 8
            && use_g64
            && m.is_multiple_of(128)
            && n.is_multiple_of(64)
            && c.binding().1.is_multiple_of(4);
        let kernel = match (w.bits, use_g64, full_tile) {
            (8, true, true) => "gemm_q8_nt_nax_i8_g64_m128_full",
            (8, true, false) => "gemm_q8_nt_nax_i8_g64_m128",
            (8, false, _) => "gemm_q8_nt_nax_i8_m128",
            (_, true, _) => "gemm_q4_nt_nax_i8_g64_m128",
            (_, false, _) => "gemm_q4_nt_nax_i8_m128",
        };
        let pipe = ctx.pipeline(kernel, SOURCE, MslVersion::V4_0)?;
        pass.dispatch_at(
            &pipe,
            &[
                aq_b,
                sx_b,
                qs_b,
                w.codes.binding(),
                w.scales.binding(),
                w.biases.binding(),
                c.binding(),
            ],
            &[&u32_bytes(m), &u32_bytes(n), &u32_bytes(k), &u32_bytes(w.group_size)],
            Grid::Threadgroups {
                groups: (n.div_ceil(64), m.div_ceil(128), 1),
                threadgroup: (256, 1, 1),
            },
        )?;
    }
    Ok(())
}

/// Test-only helper to dispatch a specific Q8 g64 dense kernel variant by name
/// against prequantized activations in `scratch`.
#[cfg(all(target_os = "linux", test))]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_g64_prequantized_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scratch: &Tensor,
    m: usize,
    k: usize,
    w: &QuantWeights,
    c: &Tensor,
    kernel: &'static str,
) -> Result<()> {
    let (n, wk) = check_quant(w)?;
    ensure!(wk == k, "weight K {wk} != {k}");
    let (aq_b, sx_b, qs_b) = i8_b_qs_g64_bindings(scratch, m, k)?;
    let pipe = ctx.pipeline(kernel, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipe,
        &[
            aq_b,
            sx_b,
            qs_b,
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            c.binding(),
        ],
        &[&u32_bytes(m), &u32_bytes(n), &u32_bytes(k), &u32_bytes(w.group_size)],
        Grid::Threadgroups {
            groups: (n.div_ceil(64), m.div_ceil(128), 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Direct 2x INT8 NAX dense affine Q4/Q8 prefill GEMM across one or more
/// sibling projections sharing BF16 input `a [M, K]`: quantizes `a` once via
/// `i8_quant_bf16_to_g32_b_qs` (or `i8_quant_bf16_to_g64_b_qs` when
/// `LILY_AFFINE_I8_G64=1`) into `scratch`, then dispatches
/// `gemm_q{4,8}_nt_nax_i8[_g64]_m128` (`64 N x 128 M`, 4N x 1M per subgroup)
/// for each `(w, c)` pair with zero BF16 weight dequantization.
#[cfg(target_os = "linux")]
pub fn gemm_quant_i8_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
    scratch: &Tensor,
) -> Result<()> {
    gemm_quant_i8_sets_with_g64(ctx, pass, a, sets, scratch, affine_i8_g64_enabled())
}

/// Explicit g32 / g64 variant of [`gemm_quant_i8_sets`] for direct unit testing
/// and A/B verification.
#[cfg(target_os = "linux")]
pub fn gemm_quant_i8_sets_with_g64(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
    scratch: &Tensor,
    use_g64: bool,
) -> Result<()> {
    ensure!(
        ctx.matrix16_int8(),
        "affine INT8 dense GEMM requires 16x16x16 INT8 cooperative matrices"
    );
    ensure!(a.dtype() == DType::BF16 && a.shape().len() == 2, "a must be 2D BF16");
    if sets.is_empty() || a.shape()[0] == 0 {
        return Ok(());
    }
    let (m, k) = (a.shape()[0], a.shape()[1]);
    ensure!(k.is_multiple_of(64), "affine INT8 dense GEMM needs K % 64 == 0 (got {k})");
    if use_g64 {
        quant_bf16_to_i8_g64_b_qs(ctx, pass, a, scratch)?;
    } else {
        quant_bf16_to_i8_g32_b_qs(ctx, pass, a, scratch)?;
    }
    pass.level_barrier(&[scratch])?;
    gemm_quant_i8_sets_prequantized(ctx, pass, scratch, m, k, sets, use_g64)?;
    let mut barriers: Vec<&Tensor> = Vec::with_capacity(sets.len() + 1);
    barriers.push(scratch);
    for &(_, c) in sets {
        barriers.push(c);
    }
    pass.level_barrier(&barriers)
}

/// Direct 2x INT8 NAX dense affine Q4/Q8 prefill GEMM for a single projection:
/// `C[M, N] = A[M, K] . dequant(W)^T` using `scratch` for the quantized
/// `MatB_i8` activations (no BF16 weight dequantization).
#[cfg(target_os = "linux")]
pub fn gemm_quant_i8_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    scratch: &Tensor,
) -> Result<()> {
    gemm_quant_i8_sets(ctx, pass, a, &[(w, c)], scratch)
}

/// `out[M, K]` = dequantized embedding rows for `ids` (batched prefill
/// gather), from an affine table (`bits ∈ {2, 3, 4, 5, 6, 8}`).
pub fn gather_rows_quant(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    ids: &Tensor,
    out: &Tensor,
) -> Result<()> {
    if w.mode() == QuantMode::Affine && matches!(w.bits, 2 | 3 | 5 | 6) {
        return crate::kernels::ple::ple_gather_quant(ctx, pass, w, ids, 1, out);
    }
    let (_, k) = check_quant(w)?;
    let m = ids.numel();
    ensure!(ids.dtype() == DType::U32, "ids must be U32");
    ensure!(
        out.numel() == m * k && out.dtype() == DType::BF16,
        "gather out must be BF16 [{m}, {k}]"
    );
    let fn_name =
        if w.bits == 4 { "gather_rows_q4_bf16" } else { "gather_rows_q8_bf16" };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            ids.binding(),
            out.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(w.group_size)],
        // One thread per code word: 32 / bits elements each.
        Grid::Threads { grid: (k / (32 / w.bits), m, 1), threadgroup: (32, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/quant.rs"]
mod tests;
