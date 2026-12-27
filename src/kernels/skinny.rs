//! Small-M Q4 and Q8 GEMMs with staged-A, register-A, and Linux AGX3 NAX
//! cooperative-matrix (`m = 5..=16` by default) variants.

use anyhow::{Result, ensure};

use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

const SOURCE: &str = "";

/// Weight rows per threadgroup; must match `SKINNY_SG` in skinny.metal.
const ROWS_PER_TG: usize = 4;

/// Largest row count compiled for register-A kernels.
const REG_MAX_M: usize = 8;

/// Output width from which register-A is used for every small m. Below it,
/// register-A still wins for `m <= REG_SMALL_M` rows (measured on the M5 Max
/// at Qwen3.8-Flash-Next's shapes: the staged walk is latency-bound for
/// narrow, deep projections), so the threshold only matters above that.
const WIDE_N_MIN: usize = 65536;
const REG_SMALL_M: usize = 8;

/// Simdgroups per register-A threadgroup.
const REG_SIMDGROUPS_PER_TG: usize = 2;
/// Weight rows each Q8 register-A simdgroup computes; must match
/// `SKINNY_REG_ROWS` in skinny.metal.
#[cfg(not(target_os = "linux"))]
const REG_ROWS_PER_SG: usize = 2;
/// Weight rows each Q4 register-A simdgroup computes, by m (index m - 1);
/// must match the `GEMM_SKINNY_Q4_REG` instantiations in skinny.metal. More
/// rows share a block's activation work (the bound past m = 2) across more
/// weight rows. Measured on the M5 Max: with a barrier after each projection
/// as in the model's passes, 4 rows beat 8 (which wins only on back-to-back
/// dispatches, see `skinny_rows_scaling_probe`) at every m and beat 2 from
/// m = 3; at m = 2 they sped up the big projections but slowed the
/// `lily-bench --batch-rows 2` step (16.1 against 15.6 ms), so m = 2 keeps 2.
const Q4_REG_ROWS_PER_SG: [usize; REG_MAX_M] = [2, 2, 4, 4, 4, 4, 4, 4];

/// Linux matrix-unit cooperative-matrix dispatch mode controlled by
/// `LILY_SKINNY_CMAT`:
/// - `0`: disabled (legacy scalar register-A and staged kernels).
/// - unset / `1` / `m5` (default): `m = 5..=16`.
/// - `m3`: `m = 3..=16` (for A/B measurement on M5 Max).
/// - `all`: `m = 1..=16` (for A/B measurement on M5 Max).
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmatMode {
    Off,
    M5,
    M4,
    M3,
    All,
}

#[cfg(target_os = "linux")]
impl CmatMode {
    fn min_m(self) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::M5 => Some(5),
            Self::M4 => Some(4),
            Self::M3 => Some(3),
            Self::All => Some(1),
        }
    }
}

#[cfg(target_os = "linux")]
fn skinny_cmat_mode() -> CmatMode {
    static MODE: std::sync::OnceLock<CmatMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LILY_SKINNY_CMAT").as_deref() {
        Ok("0") => CmatMode::Off,
        Ok("m4") => CmatMode::M4,
        Ok("m3") => CmatMode::M3,
        Ok("all") => CmatMode::All,
        Ok("1") | Ok("m5") | Err(_) => CmatMode::M5,
        Ok(other) => {
            eprintln!(
                "lily: unrecognized LILY_SKINNY_CMAT={other:?}; defaulting to m5"
            );
            CmatMode::M5
        }
    })
}

/// Optional Split-K override (`LILY_SKINNY_CMAT_SK=4|8`) for A/B measurement.
#[cfg(target_os = "linux")]
fn cmat_sk_override() -> Option<usize> {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| match std::env::var("LILY_SKINNY_CMAT_SK").as_deref() {
        Ok("4") => Some(4),
        Ok("8") => Some(8),
        _ => None,
    })
}

/// Whether multi-set cooperative-matrix skinny dispatch (`_cmat_sets_`) is
/// enabled. Matches `gemm_skinny_q8_nt_sets`: defaults to OFF on Vulkan drivers
/// where independent level dispatches overlap concurrently (`!level_dispatches_overlap()`),
/// and ON when serialized; `LILY_SKINNY_CMAT_SETS=0|1` overrides for A/B.
#[cfg(target_os = "linux")]
fn cmat_sets_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LILY_SKINNY_CMAT_SETS").ok().as_deref() {
        Some("1") | Some("true") | Some("yes") => true,
        Some("0") | Some("false") | Some("no") => false,
        _ => !level_dispatches_overlap(),
    })
}

/// Split-K factor for cooperative-matrix skinny GEMMs. Selected strictly from
/// `(k, gs, bits)` (never `n`) so fused stacks and their individual slices
/// always choose the same reduction tree and remain bit-identical. Using `sk8`
/// whenever `n_groups` is a multiple of 8 (including `K = 512, gs = 64` for
/// MoE `shared.down_proj`) keeps 256 threads/WG active across 80 cores.
#[cfg(target_os = "linux")]
fn cmat_sk(k: usize, gs: usize, _bits: usize) -> usize {
    if let Some(sk) = cmat_sk_override() {
        return sk;
    }
    let n_groups = k / gs;
    if n_groups >= 8 && n_groups.is_multiple_of(8) { 8 } else { 4 }
}

/// Effective Split-K factor for a concrete cooperative-matrix dispatch.
#[cfg(target_os = "linux")]
fn cmat_sk_for(
    k: usize,
    gs: usize,
    bits: usize,
    _n: usize,
    _out_dtype: DType,
) -> usize {
    cmat_sk(k, gs, bits)
}

/// Hardware, layout, alignment, and 32-bit index preconditions for the Vulkan
/// cooperative-matrix skinny kernels (`vulkan/skinny_cmat.comp`).
#[cfg(target_os = "linux")]
fn cmat_supported(
    ctx: &MetalContext,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
) -> bool {
    if !ctx.matrix_units() {
        return false;
    }
    let (n, k) = (w.out_features(), w.in_features());
    let m = a.shape()[0];
    let gs = w.group_size;
    if m == 0 || m > DENSE_SMALLM_THRESHOLD {
        return false;
    }
    if w.mode() != crate::weights::QuantMode::Affine
        || !matches!(w.bits, 4 | 8)
        || !gs.is_power_of_two()
        || gs < 16
        || k < gs
        || !k.is_multiple_of(gs)
    {
        return false;
    }
    if a.dtype() != DType::BF16 || !matches!(c.dtype(), DType::BF16 | DType::F32) {
        return false;
    }
    if !a.binding().1.is_multiple_of(4)
        || !w.codes.binding().1.is_multiple_of(4)
        || !w.scales.binding().1.is_multiple_of(2)
        || !w.biases.binding().1.is_multiple_of(2)
    {
        return false;
    }
    let idx_div = if gs >= 64 {
        8
    } else if gs == 32 {
        4
    } else {
        2
    };
    u32::try_from(k).is_ok()
        && u32::try_from(gs).is_ok()
        && n.checked_add(16).is_some_and(|v| u32::try_from(v).is_ok())
        && n.checked_mul(k / gs).is_some_and(|v| v <= i32::MAX as usize)
        && n.checked_mul(k / idx_div).is_some_and(|v| v <= i32::MAX as usize)
}

/// Whether `gemm_skinny_q{4,8}_nt` routes this dispatch to the NAX
/// cooperative-matrix kernel. For Q8 with F32 output, narrow routers below
/// `WIDE_N_MIN` stay on the staged kernel to match `q8_reg_routes`.
#[cfg(target_os = "linux")]
fn cmat_routes(ctx: &MetalContext, a: &Tensor, w: &QuantWeights, c: &Tensor) -> bool {
    let m = a.shape()[0];
    let q8_f32_ok =
        w.bits != 8 || c.dtype() != DType::F32 || w.out_features() >= WIDE_N_MIN;
    q8_f32_ok
        && skinny_cmat_mode().min_m().is_some_and(|min_m| m >= min_m)
        && cmat_supported(ctx, a, w, c)
}

#[cfg(target_os = "linux")]
fn cmat_kernel_name(bits: usize, out_dtype: DType, sk: usize) -> &'static str {
    match (bits, out_dtype, sk) {
        (8, DType::BF16, 4) => "gemm_skinny_q8_bf16_cmat_sk4",
        (8, DType::BF16, 8) => "gemm_skinny_q8_bf16_cmat_sk8",
        (8, DType::F32, 4) => "gemm_skinny_q8_f32_cmat_sk4",
        (8, DType::F32, 8) => "gemm_skinny_q8_f32_cmat_sk8",
        (4, DType::BF16, 4) => "gemm_skinny_q4_bf16_cmat_sk4",
        (4, DType::BF16, 8) => "gemm_skinny_q4_bf16_cmat_sk8",
        (4, DType::F32, 4) => "gemm_skinny_q4_f32_cmat_sk4",
        (4, DType::F32, 8) => "gemm_skinny_q4_f32_cmat_sk8",
        _ => unreachable!(
            "unsupported skinny cmat config bits={bits} dtype={out_dtype:?} sk={sk}"
        ),
    }
}

#[cfg(target_os = "linux")]
fn cmat_sets_kernel_name(bits: usize, sk: usize) -> &'static str {
    match (bits, sk) {
        (8, 4) => "gemm_skinny_q8_cmat_sets_sk4",
        (8, 8) => "gemm_skinny_q8_cmat_sets_sk8",
        (4, 4) => "gemm_skinny_q4_cmat_sets_sk4",
        (4, 8) => "gemm_skinny_q4_cmat_sets_sk8",
        _ => unreachable!("unsupported skinny cmat sets config bits={bits} sk={sk}"),
    }
}

#[cfg(target_os = "linux")]
fn cmat_hc_inject_kernel_name(bits: usize, sk: usize) -> &'static str {
    match (bits, sk) {
        (8, 4) => "gemm_skinny_q8_hc_inject_cmat_sk4",
        (8, 8) => "gemm_skinny_q8_hc_inject_cmat_sk8",
        (4, 4) => "gemm_skinny_q4_hc_inject_cmat_sk4",
        (4, 8) => "gemm_skinny_q4_hc_inject_cmat_sk8",
        _ => {
            unreachable!("unsupported skinny cmat hc_inject config bits={bits} sk={sk}")
        }
    }
}

/// The Q8 verify tile stores eight rows of partial sums and loads every
/// column without clamping. Keep the same Split-K tree as the full tile.
#[cfg(target_os = "linux")]
fn cmat_verify_tile(bits: usize, gs: usize, sk: usize, m: usize, n: usize) -> bool {
    bits == 8
        && matches!(gs, 64 | 128)
        && sk == 8
        && (1..=8).contains(&m)
        && n.is_multiple_of(16)
}

#[cfg(target_os = "linux")]
fn dispatch_cmat_sk(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    (m, k, n): (usize, usize, usize),
    sk: usize,
) -> Result<()> {
    ensure!(
        cmat_supported(ctx, a, w, c),
        "skinny cmat unsupported for bits={} m={m} k={k} n={n} gs={} out={:?}",
        w.bits,
        w.group_size,
        c.dtype()
    );
    ensure!(matches!(sk, 4 | 8), "skinny cmat sk must be 4 or 8 (got {sk})");
    crate::kernels::ensure_disjoint_quant(w, c, "skinny cmat weight/output")?;
    crate::kernels::ensure_disjoint(a, c, "skinny cmat input/output")?;
    let name = if cmat_verify_tile(w.bits, w.group_size, sk, m, n) {
        match (w.group_size, c.dtype()) {
            (64, DType::BF16) => "gemm_skinny_q8_bf16_cmat_sk8_g64",
            (64, DType::F32) => "gemm_skinny_q8_f32_cmat_sk8_g64",
            (128, DType::BF16) => "gemm_skinny_q8_bf16_cmat_sk8_g128",
            (128, DType::F32) => "gemm_skinny_q8_f32_cmat_sk8_g128",
            _ => unreachable!("unsupported Q8 verify tile"),
        }
    } else {
        cmat_kernel_name(w.bits, c.dtype(), sk)
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size), &u32_bytes(m)],
        Grid::Threadgroups {
            groups: (n.div_ceil(16), 1, 1),
            threadgroup: (32 * sk, 1, 1),
        },
    )
}

/// Dispatches 2..=4 cooperative-matrix skinny projections sharing `a`,
/// `(bits, K, GS)`, and Split-K factor in a single workgroup grid. Writes
/// directly to each set's own output tensor (`C0..C3`), bit-identical to
/// dispatching each set individually through `dispatch_cmat_sk`.
#[cfg(target_os = "linux")]
pub fn gemm_skinny_cmat_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
) -> Result<bool> {
    if !cmat_sets_enabled() || sets.len() < 2 {
        return Ok(false);
    }
    let first = sets[0].0;
    let (bits, k, gs) = (first.bits, first.in_features(), first.group_size);
    let sk = cmat_sk_for(k, gs, bits, first.out_features(), sets[0].1.dtype());
    if !sets.iter().all(|(w, c)| {
        w.bits == bits
            && w.in_features() == k
            && w.group_size == gs
            && cmat_routes(ctx, a, w, c)
            && cmat_sk_for(k, gs, bits, w.out_features(), c.dtype()) == sk
    }) {
        return Ok(false);
    }
    dispatch_cmat_sets_sk(ctx, pass, a, sets, sk)?;
    Ok(true)
}

#[cfg(target_os = "linux")]
fn dispatch_cmat_sets_sk(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
    sk: usize,
) -> Result<()> {
    use anyhow::Context as _;

    let m = a.shape().first().copied().unwrap_or(0);
    let first = sets[0].0;
    let (bits, k, gs) = (first.bits, first.in_features(), first.group_size);
    ensure!(a.shape() == [m, k], "skinny cmat sets A {:?} != [{m}, {k}]", a.shape());
    for group in sets.chunks(4) {
        if let [(w, c)] = group {
            dispatch_cmat_sk(ctx, pass, a, w, c, (m, k, w.out_features()), sk)?;
            continue;
        }
        let mut buffers = Vec::with_capacity(17);
        buffers.push(a.binding());
        let mut ns = [0u32; 4];
        let mut f32_mask = 0u32;
        let mut groups_x = 0usize;
        for (s, &(w, c)) in group.iter().enumerate() {
            let n = w.out_features();
            ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
            crate::kernels::ensure_disjoint_quant(
                w,
                c,
                "skinny cmat sets weight/output",
            )?;
            crate::kernels::ensure_disjoint(a, c, "skinny cmat sets input/output")?;
            for &(other_w, other_c) in &group[s + 1..] {
                crate::kernels::ensure_disjoint(
                    c,
                    other_c,
                    "skinny cmat sets output/output",
                )?;
                crate::kernels::ensure_disjoint_quant(
                    other_w,
                    c,
                    "skinny cmat sets cross weight/output",
                )?;
                crate::kernels::ensure_disjoint_quant(
                    w,
                    other_c,
                    "skinny cmat sets cross weight/output",
                )?;
            }
            buffers.push(w.codes.binding());
            buffers.push(w.scales.binding());
            buffers.push(w.biases.binding());
            buffers.push(c.binding());
            ns[s] = u32::try_from(n).context("cmat n fits u32")?;
            if c.dtype() == DType::F32 {
                f32_mask |= 1u32 << s;
            }
            groups_x += n.div_ceil(16);
        }
        let (w0, c0) = group[0];
        for _ in group.len()..4 {
            buffers.push(w0.codes.binding());
            buffers.push(w0.scales.binding());
            buffers.push(w0.biases.binding());
            buffers.push(c0.binding());
        }
        let name = cmat_sets_kernel_name(bits, sk);
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        let p_k = u32_bytes(k);
        let p_gs = u32_bytes(gs);
        let p_m = u32_bytes(m);
        let p_n0 = ns[0].to_ne_bytes();
        let p_n1 = ns[1].to_ne_bytes();
        let p_n2 = ns[2].to_ne_bytes();
        let p_n3 = ns[3].to_ne_bytes();
        let p_f32 = f32_mask.to_ne_bytes();
        pass.dispatch_at(
            &pipeline,
            &buffers,
            &[&p_k, &p_gs, &p_m, &p_n0, &p_n1, &p_n2, &p_n3, &p_f32],
            Grid::Threadgroups {
                groups: (groups_x, 1, 1),
                threadgroup: (32 * sk, 1, 1),
            },
        )?;
    }
    Ok(())
}

/// Selects register-A when shape and packing constraints hold.
fn reg_routes(m: usize, n: usize, block_walk_ok: bool) -> bool {
    block_walk_ok && m <= REG_MAX_M && (n >= WIDE_N_MIN || m <= REG_SMALL_M)
}

/// Requires a fused stack and every slice to use the same reduction variant.
pub fn stack_route_uniform(
    m: usize,
    n_total: usize,
    slice_ns: &[usize],
    block_walk_ok: bool,
) -> bool {
    let stack_reg = reg_routes(m, n_total, block_walk_ok);
    slice_ns.iter().all(|&n| reg_routes(m, n, block_walk_ok) == stack_reg)
}

/// Vulkan: whether the dispatches of one dependency level run side by side,
/// as they do on Metal. They do on the Mesa lily runs on (Honeykrisp with
/// "hk: elide the barrier between application dispatches on M5"); on a
/// driver that runs them one after another, `LILY_FUSE_LEVELS=1` brings back
/// the encodings made for it: one multi-weight dispatch for the 8-bit
/// projections of a level (`gemm_skinny_q8_nt_sets`) and one fused GEMM plus
/// a split level for a stack (`stack_as_slices`). The outputs are the same
/// bits either way, so the switch is also the A/B of the two encodings on
/// one build.
#[cfg(target_os = "linux")]
fn level_dispatches_overlap() -> bool {
    static OVERLAP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OVERLAP.get_or_init(|| std::env::var_os("LILY_FUSE_LEVELS").is_none())
}

/// Whether a stacked projection that could go out as one fused GEMM at `m`
/// rows (`moe_ffn::stack_fused_view`) goes out as its slices instead, each a
/// dispatch of the same level writing its own output. On Metal the fused
/// GEMM is one cold start where the slices are several, and the level that
/// splits its output is free. On Vulkan a level's dispatches overlap as well
/// as one dispatch's threadgroups do, and the split level costs what any
/// level does (a barrier and a launch, 2.5 to 3 us), so the slices win at
/// every register-A row count. Measured 2026-11-11 in chains of levels at
/// m = 1, 2, 3, 4 and 8 (`verify_levels_timing`; us per level, fused and
/// split against the slices, smallest first): the 4-bit GDN input stack
/// 53.8/66.8/68.6/82.0/154.3 against 51.7/61.5/65.9/79.6/148.4; the 8-bit
/// attention stack with the indexer's projection on its level
/// 71.6/72.9/75.3/81.5/136.2 against 68.9/69.9/71.2/82.2/130.7. Past the
/// register-A rows (the staged kernels) nothing was measured and the stack
/// stays fused.
pub fn stack_as_slices(m: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        level_dispatches_overlap() && m <= REG_MAX_M
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = m;
        false
    }
}

/// Largest row count routed to the staged small-M family.
pub const DENSE_SMALLM_THRESHOLD: usize = 16;

/// Whether a nonempty dense chunk uses the staged small-M kernel.
pub fn dense_smallm_routes(m: usize) -> bool {
    m > 0 && m <= DENSE_SMALLM_THRESHOLD
}

fn staged_grid(n: usize) -> Grid {
    Grid::Threadgroups {
        groups: (n.div_ceil(ROWS_PER_TG), 1, 1),
        threadgroup: (32 * ROWS_PER_TG, 1, 1),
    }
}

/// Kernel names for the per-m register-A instantiations (index m - 1), by
/// output type: bf16 activations, f32 logits.
const Q4_REG_FNS: [&str; REG_MAX_M] = [
    "gemm_skinny_q4_bf16_reg_m1",
    "gemm_skinny_q4_bf16_reg_m2",
    "gemm_skinny_q4_bf16_reg_m3",
    "gemm_skinny_q4_bf16_reg_m4",
    "gemm_skinny_q4_bf16_reg_m5",
    "gemm_skinny_q4_bf16_reg_m6",
    "gemm_skinny_q4_bf16_reg_m7",
    "gemm_skinny_q4_bf16_reg_m8",
];
const Q8_REG_FNS: [&str; REG_MAX_M] = [
    "gemm_skinny_q8_bf16_reg_m1",
    "gemm_skinny_q8_bf16_reg_m2",
    "gemm_skinny_q8_bf16_reg_m3",
    "gemm_skinny_q8_bf16_reg_m4",
    "gemm_skinny_q8_bf16_reg_m5",
    "gemm_skinny_q8_bf16_reg_m6",
    "gemm_skinny_q8_bf16_reg_m7",
    "gemm_skinny_q8_bf16_reg_m8",
];
/// Vulkan: the same at one weight row per lane (`quant::rows_layout`).
#[cfg(target_os = "linux")]
const Q8_REG_FNS_R1: [&str; REG_MAX_M] = [
    "gemm_skinny_q8_bf16_reg_m1_r1",
    "gemm_skinny_q8_bf16_reg_m2_r1",
    "gemm_skinny_q8_bf16_reg_m3_r1",
    "gemm_skinny_q8_bf16_reg_m4_r1",
    "gemm_skinny_q8_bf16_reg_m5_r1",
    "gemm_skinny_q8_bf16_reg_m6_r1",
    "gemm_skinny_q8_bf16_reg_m7_r1",
    "gemm_skinny_q8_bf16_reg_m8_r1",
];
/// Vulkan `shaderInt8` variants (`quant_rows.glsl` with `QR_I8`).
#[cfg(target_os = "linux")]
const Q8_REG_FNS_I8: [&str; REG_MAX_M] = [
    "gemm_skinny_q8_bf16_reg_m1_i8",
    "gemm_skinny_q8_bf16_reg_m2_i8",
    "gemm_skinny_q8_bf16_reg_m3_i8",
    "gemm_skinny_q8_bf16_reg_m4_i8",
    "gemm_skinny_q8_bf16_reg_m5_i8",
    "gemm_skinny_q8_bf16_reg_m6_i8",
    "gemm_skinny_q8_bf16_reg_m7_i8",
    "gemm_skinny_q8_bf16_reg_m8_i8",
];
#[cfg(target_os = "linux")]
const Q8_REG_FNS_R1_I8: [&str; REG_MAX_M] = [
    "gemm_skinny_q8_bf16_reg_m1_r1_i8",
    "gemm_skinny_q8_bf16_reg_m2_r1_i8",
    "gemm_skinny_q8_bf16_reg_m3_r1_i8",
    "gemm_skinny_q8_bf16_reg_m4_r1_i8",
    "gemm_skinny_q8_bf16_reg_m5_r1_i8",
    "gemm_skinny_q8_bf16_reg_m6_r1_i8",
    "gemm_skinny_q8_bf16_reg_m7_r1_i8",
    "gemm_skinny_q8_bf16_reg_m8_r1_i8",
];
#[cfg(target_os = "linux")]
const Q8_REG_FNS_F32_I8: [&str; REG_MAX_M] = [
    "gemm_skinny_q8_f32_reg_m1_i8",
    "gemm_skinny_q8_f32_reg_m2_i8",
    "gemm_skinny_q8_f32_reg_m3_i8",
    "gemm_skinny_q8_f32_reg_m4_i8",
    "gemm_skinny_q8_f32_reg_m5_i8",
    "gemm_skinny_q8_f32_reg_m6_i8",
    "gemm_skinny_q8_f32_reg_m7_i8",
    "gemm_skinny_q8_f32_reg_m8_i8",
];
#[cfg(target_os = "linux")]
const Q8_SETS_FNS_I8: [[&str; REG_MAX_M]; 2] = [
    [
        "gemm_skinny_q8_sets_m1_r1_i8",
        "gemm_skinny_q8_sets_m2_r1_i8",
        "gemm_skinny_q8_sets_m3_r1_i8",
        "gemm_skinny_q8_sets_m4_r1_i8",
        "gemm_skinny_q8_sets_m5_r1_i8",
        "gemm_skinny_q8_sets_m6_r1_i8",
        "gemm_skinny_q8_sets_m7_r1_i8",
        "gemm_skinny_q8_sets_m8_r1_i8",
    ],
    [
        "gemm_skinny_q8_sets_m1_i8",
        "gemm_skinny_q8_sets_m2_i8",
        "gemm_skinny_q8_sets_m3_i8",
        "gemm_skinny_q8_sets_m4_i8",
        "gemm_skinny_q8_sets_m5_i8",
        "gemm_skinny_q8_sets_m6_i8",
        "gemm_skinny_q8_sets_m7_i8",
        "gemm_skinny_q8_sets_m8_i8",
    ],
];
#[cfg(target_os = "linux")]
fn q8_skinny_i8_ok(ctx: &MetalContext) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_QWEN4_SKINNY_I8").ok().as_deref(),
            Some("0") | Some("false") | Some("no")
        )
    });
    enabled && ctx.shader_int8()
}
/// Vulkan: the register-A body over up to four weights in one dispatch, at
/// two weight rows per lane and at one (`gemm_skinny_q8_nt_sets`).
#[cfg(target_os = "linux")]
const Q8_SETS_FNS: [[&str; REG_MAX_M]; 2] = [
    [
        "gemm_skinny_q8_sets_m1_r1",
        "gemm_skinny_q8_sets_m2_r1",
        "gemm_skinny_q8_sets_m3_r1",
        "gemm_skinny_q8_sets_m4_r1",
        "gemm_skinny_q8_sets_m5_r1",
        "gemm_skinny_q8_sets_m6_r1",
        "gemm_skinny_q8_sets_m7_r1",
        "gemm_skinny_q8_sets_m8_r1",
    ],
    [
        "gemm_skinny_q8_sets_m1",
        "gemm_skinny_q8_sets_m2",
        "gemm_skinny_q8_sets_m3",
        "gemm_skinny_q8_sets_m4",
        "gemm_skinny_q8_sets_m5",
        "gemm_skinny_q8_sets_m6",
        "gemm_skinny_q8_sets_m7",
        "gemm_skinny_q8_sets_m8",
    ],
];
const Q8_REG_FNS_F32: [&str; REG_MAX_M] = [
    "gemm_skinny_q8_f32_reg_m1",
    "gemm_skinny_q8_f32_reg_m2",
    "gemm_skinny_q8_f32_reg_m3",
    "gemm_skinny_q8_f32_reg_m4",
    "gemm_skinny_q8_f32_reg_m5",
    "gemm_skinny_q8_f32_reg_m6",
    "gemm_skinny_q8_f32_reg_m7",
    "gemm_skinny_q8_f32_reg_m8",
];
const Q4_REG_FNS_F32: [&str; REG_MAX_M] = [
    "gemm_skinny_q4_f32_reg_m1",
    "gemm_skinny_q4_f32_reg_m2",
    "gemm_skinny_q4_f32_reg_m3",
    "gemm_skinny_q4_f32_reg_m4",
    "gemm_skinny_q4_f32_reg_m5",
    "gemm_skinny_q4_f32_reg_m6",
    "gemm_skinny_q4_f32_reg_m7",
    "gemm_skinny_q4_f32_reg_m8",
];

fn reg_grid(n: usize, simdgroups: usize, rows_per_sg: usize) -> Grid {
    Grid::Threadgroups {
        groups: (n.div_ceil(simdgroups * rows_per_sg), 1, 1),
        threadgroup: (32 * simdgroups, 1, 1),
    }
}

fn validate_q4(
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
) -> Result<(usize, usize, usize)> {
    let (n, k) = (w.out_features(), w.in_features());
    let m = a.shape()[0];
    ensure!(m > 0, "skinny GEMM needs at least one row");
    ensure!(
        m <= DENSE_SMALLM_THRESHOLD,
        "skinny GEMM is instantiated only through m={DENSE_SMALLM_THRESHOLD} (got {m})"
    );
    ensure!(w.bits == 4, "skinny quantized GEMM is 4-bit only");
    // The Metal body requires complete 64-element quantization groups.
    ensure!(
        w.group_size == 64 && k.is_multiple_of(64),
        "skinny GEMM requires group_size=64 and K % 64 == 0 (k={k}, gs={})",
        w.group_size
    );
    ensure!(a.shape() == [m, k], "A shape {:?} != [{m}, {k}]", a.shape());
    ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
    ensure!(w.codes.dtype() == DType::U32, "codes must be U32");
    ensure!(
        w.scales.shape() == [n, k / w.group_size]
            && w.biases.shape() == [n, k / w.group_size],
        "scales/biases shape mismatch for [{n}, {k}] gs={}",
        w.group_size
    );
    ensure!(a.dtype() == DType::BF16, "skinny q4 GEMM input must be BF16");
    ensure!(
        matches!(c.dtype(), DType::BF16 | DType::F32),
        "skinny q4 GEMM output must be BF16 or F32"
    );
    Ok((m, k, n))
}

/// Whether the register-A walk can consume complete quant groups.
pub fn q4_block_walk_ok(k: usize, group_size: usize) -> bool {
    group_size == 64 && k.is_multiple_of(64)
}

fn dispatch_q4_staged(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    (m, k, n): (usize, usize, usize),
) -> Result<()> {
    let fn_name = match (m <= REG_MAX_M, c.dtype()) {
        (true, DType::F32) => "gemm_skinny_q4_f32_m8",
        (false, DType::F32) => "gemm_skinny_q4_f32_m16",
        (true, _) => "gemm_skinny_q4_bf16_m8",
        (false, _) => "gemm_skinny_q4_bf16_m16",
    };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size), &u32_bytes(m)],
        staged_grid(n),
    )
}

fn dispatch_q4_reg(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    (m, k, n): (usize, usize, usize),
) -> Result<()> {
    // The kernel addresses code words with 32-bit offsets.
    ensure!(
        n * (k / 8) <= u32::MAX as usize,
        "register-A q4 needs N * K / 8 < 2^32 (n = {n}, k = {k})"
    );
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint_quant(w, c, "skinny q4 weight/output")?;
        crate::kernels::ensure_disjoint(a, c, "skinny q4 input/output")?;
    }
    let names = if c.dtype() == DType::F32 { &Q4_REG_FNS_F32 } else { &Q4_REG_FNS };
    let pipeline = ctx.pipeline(names[m - 1], SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size)],
        reg_grid(n, REG_SIMDGROUPS_PER_TG, Q4_REG_ROWS_PER_SG[m - 1]),
    )
}

#[cfg(target_os = "linux")]
fn skinny_q8_sg(ctx: &MetalContext, m: usize, n: usize, rows_per_sg: usize) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let forced =
        *ENV.get_or_init(|| match std::env::var("LILY_SKINNY_Q8_SG").as_deref() {
            Ok("1") => Some(1),
            Ok("2") => Some(2),
            Ok("4") => Some(4),
            Ok("8") => Some(8),
            _ => None,
        });
    if m <= 1 {
        return 1;
    }
    let sg = forced.unwrap_or(if ctx.is_m5_ultra() && n >= 256 { 4 } else { 1 });
    let max_sg = (ctx.max_workgroup_invocations() / 32).max(1);
    sg.min(max_sg).min(n.div_ceil(rows_per_sg).max(1))
}

#[cfg(target_os = "linux")]
fn skinny_rows_grid(
    ctx: &MetalContext,
    m: usize,
    n: usize,
    lanes_log2: usize,
    rows: usize,
) -> Grid {
    let rows_per_sg = (32 >> lanes_log2) * rows;
    let sg = skinny_q8_sg(ctx, m, n, rows_per_sg);
    Grid::Threadgroups {
        groups: (n.div_ceil(rows_per_sg * sg), 1, 1),
        threadgroup: (32 * sg, 1, 1),
    }
}

/// With 32 lanes per set, all lanes receive the same subgroup sum. Use
/// distinct lanes for stores only in the supported shaderInt8 kernels.
/// Keeping the original name as the fallback preserves explicit selections
/// of the scalar kernels, including those in the timing probes.
#[cfg(target_os = "linux")]
fn q8_lane_store_kernel(
    name: &'static str,
    lanes_log2: usize,
    hc_groups: Option<usize>,
) -> &'static str {
    if lanes_log2 != 5 {
        return name;
    }
    match (hc_groups, name) {
        (None, "gemm_skinny_q8_bf16_reg_m2_r1_i8") => {
            "gemm_skinny_q8_bf16_reg_m2_r1_lane_i8"
        }
        (None, "gemm_skinny_q8_bf16_reg_m3_r1_i8") => {
            "gemm_skinny_q8_bf16_reg_m3_r1_lane_i8"
        }
        (None, "gemm_skinny_q8_bf16_reg_m4_r1_i8") => {
            "gemm_skinny_q8_bf16_reg_m4_r1_lane_i8"
        }
        (None, "gemm_skinny_q8_bf16_reg_m2_i8") => "gemm_skinny_q8_bf16_reg_m2_lane_i8",
        (None, "gemm_skinny_q8_bf16_reg_m3_i8") => "gemm_skinny_q8_bf16_reg_m3_lane_i8",
        (None, "gemm_skinny_q8_bf16_reg_m4_i8") => "gemm_skinny_q8_bf16_reg_m4_lane_i8",
        (None, "gemm_skinny_q8_f32_reg_m2_i8") => "gemm_skinny_q8_f32_reg_m2_lane_i8",
        (None, "gemm_skinny_q8_f32_reg_m3_i8") => "gemm_skinny_q8_f32_reg_m3_lane_i8",
        (None, "gemm_skinny_q8_f32_reg_m4_i8") => "gemm_skinny_q8_f32_reg_m4_lane_i8",
        (Some(4), "gemm_skinny_q8_hc_inject_m2_i8") => {
            "gemm_skinny_q8_hc_inject_m2_lane_i8"
        }
        (Some(4), "gemm_skinny_q8_hc_inject_m3_i8") => {
            "gemm_skinny_q8_hc_inject_m3_lane_i8"
        }
        (Some(4), "gemm_skinny_q8_hc_inject_m4_i8") => {
            "gemm_skinny_q8_hc_inject_m4_lane_i8"
        }
        _ => name,
    }
}

/// Vulkan: the raw-code projection body (`vulkan/quant_rows.glsl`), with its
/// params and grid. The f32 kernels (the LM head) exist at two rows per lane
/// only.
#[cfg(target_os = "linux")]
fn dispatch_q8_reg(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    names: &[&'static str; REG_MAX_M],
    (m, k, n): (usize, usize, usize),
) -> Result<()> {
    crate::kernels::ensure_disjoint_quant(w, c, "skinny weight/output")?;
    crate::kernels::ensure_disjoint(a, c, "skinny input/output")?;
    let (lanes_log2, rows) = crate::kernels::quant::rows_layout(w);
    let rows = if c.dtype() == DType::F32 { 2 } else { rows };
    let name = if rows == 1 {
        if q8_skinny_i8_ok(ctx) {
            Q8_REG_FNS_R1_I8[m - 1]
        } else {
            Q8_REG_FNS_R1[m - 1]
        }
    } else {
        names[m - 1]
    };
    let name = q8_lane_store_kernel(name, lanes_log2, None);
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
        ],
        &[
            &u32_bytes(k),
            &u32_bytes(n),
            &u32_bytes(w.group_size),
            &u32_bytes(lanes_log2),
        ],
        skinny_rows_grid(ctx, m, n, lanes_log2, rows),
    )
}

#[cfg(not(target_os = "linux"))]
fn dispatch_q8_reg(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
    names: &[&'static str; REG_MAX_M],
    (m, k, n): (usize, usize, usize),
) -> Result<()> {
    let pipeline = ctx.pipeline(names[m - 1], SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size)],
        reg_grid(n, REG_SIMDGROUPS_PER_TG, REG_ROWS_PER_SG),
    )
}

/// Small-M affine-Q8 GEMM (the 8-bit tensors are the narrow routers, gates
/// and stream mixers, plus every dense projection and the LM head of a
/// `--q8-dense` checkpoint). The staged kernels have the numerics of the
/// bf16 dequant + GEMM fallback they replace; register-A (`m <= 8`, bf16
/// out, or f32 out at least `WIDE_N_MIN` wide: the LM head) dots the raw
/// codes like the decode GEMV, so verify logits match decode's numerics as
/// the Q4 head's do. The narrow f32 outputs (the routers) stay staged, as
/// every checkpoint has always run them.
pub fn gemm_skinny_q8_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
) -> Result<()> {
    let (n, k) = (w.out_features(), w.in_features());
    let m = a.shape()[0];
    ensure!(
        m > 0 && m <= DENSE_SMALLM_THRESHOLD,
        "skinny q8 GEMM handles 1..={DENSE_SMALLM_THRESHOLD} rows (got {m})"
    );
    ensure!(w.bits == 8, "skinny q8 GEMM needs 8-bit weights");
    ensure!(
        w.group_size.is_multiple_of(8) && k.is_multiple_of(8),
        "skinny q8 GEMM needs group_size % 8 == 0 and K % 8 == 0 (k={k}, gs={})",
        w.group_size
    );
    ensure!(a.shape() == [m, k], "A shape {:?} != [{m}, {k}]", a.shape());
    ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
    ensure!(a.dtype() == DType::BF16, "skinny q8 GEMM input must be BF16");
    // The Vulkan kernels take a block's quant group by a shift.
    #[cfg(target_os = "linux")]
    ensure!(
        w.group_size.is_power_of_two(),
        "group size {} is not a power of two",
        w.group_size
    );
    // On Linux matrix-unit GPUs, route eligible small-M Q8 GEMMs through the
    // exact BF16 cooperative-matrix kernel (LILY_SKINNY_CMAT controls the M
    // cutoff; default m = 5..=16).
    #[cfg(target_os = "linux")]
    if cmat_routes(ctx, a, w, c) {
        return dispatch_cmat_sk(
            ctx,
            pass,
            a,
            w,
            c,
            (m, k, n),
            cmat_sk_for(k, w.group_size, w.bits, n, c.dtype()),
        );
    }
    // Register-A for small m (no threadgroup staging or barriers: the
    // narrow, deep mixers and routers are latency-bound in the staged walk).
    if q8_reg_routes(m, w, c) {
        #[cfg(target_os = "linux")]
        let names = match (q8_skinny_i8_ok(ctx), c.dtype()) {
            (true, DType::F32) => &Q8_REG_FNS_F32_I8,
            (true, _) => &Q8_REG_FNS_I8,
            (false, DType::F32) => &Q8_REG_FNS_F32,
            (false, _) => &Q8_REG_FNS,
        };
        #[cfg(not(target_os = "linux"))]
        let names = if c.dtype() == DType::F32 { &Q8_REG_FNS_F32 } else { &Q8_REG_FNS };
        return dispatch_q8_reg(ctx, pass, a, w, c, names, (m, k, n));
    }
    let fn_name = match (m <= REG_MAX_M, c.dtype()) {
        (true, DType::F32) => "gemm_skinny_q8_f32_m8",
        (false, DType::F32) => "gemm_skinny_q8_f32_m16",
        (true, DType::BF16) => "gemm_skinny_q8_bf16_m8",
        (false, DType::BF16) => "gemm_skinny_q8_bf16_m16",
        _ => anyhow::bail!("skinny q8 GEMM output must be BF16 or F32"),
    };
    let pipeline = ctx.pipeline(fn_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            c.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(w.group_size), &u32_bytes(m)],
        staged_grid(n),
    )
}

/// Whether `gemm_skinny_q8_nt` takes the register-A kernel for this weight
/// and output at `m` rows (the kernel whose rows a multi-weight dispatch
/// reproduces).
fn q8_reg_routes(m: usize, w: &QuantWeights, c: &Tensor) -> bool {
    let wide_enough = match c.dtype() {
        DType::BF16 => true,
        DType::F32 => w.out_features() >= WIDE_N_MIN,
        _ => false,
    };
    w.mode() == crate::weights::QuantMode::Affine
        && w.bits == 8
        && wide_enough
        && (1..=REG_MAX_M).contains(&m)
        && w.group_size.is_multiple_of(16)
        && w.in_features().is_multiple_of(16)
}

/// The small-M 8-bit GEMMs of one dependency level that read the same `a`
/// `[m, K]`: `C = A . W^T` for each `(W, C)` of `sets`. The dispatches of a
/// level overlap, on Metal and on the Vulkan driver lily runs on, and this is
/// `gemm_skinny_q8_nt` per set. On a Vulkan driver where they do not
/// (`level_dispatches_overlap`) it is `gemm_skinny_q8_nt_sets_fused`. Each
/// output is the same bits either way. Measured 2026-11-11 on the batched
/// router level (router, shared gate/up, shared gate; `verify_levels_timing`,
/// us per level at m = 1, 2, 3, 4, 8): 13.8/14.1/14.6/15.5/24.9 as one
/// multi-weight dispatch, 12.4/12.8/13.4/14.9/25.5 as three dispatches (the
/// multi-weight kernel picks each subgroup's weight with a dozen loads and
/// gives every weight the rows per lane of the largest).
pub fn gemm_skinny_q8_nt_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        if gemm_skinny_cmat_sets(ctx, pass, a, sets)? {
            return Ok(());
        }
        if !level_dispatches_overlap() {
            return gemm_skinny_q8_nt_sets_fused(ctx, pass, a, sets);
        }
    }
    for (w, c) in sets {
        gemm_skinny_q8_nt(ctx, pass, a, w, c)?;
    }
    Ok(())
}

/// Vulkan: `gemm_skinny_q8_nt_sets` with the sets that take the register-A
/// kernel and share K and group size as one dispatch, up to four at a time
/// (`vulkan/quant_rows.glsl`, `QR_SETS`); each output is the bits
/// `gemm_skinny_q8_nt` gives it.
#[cfg(target_os = "linux")]
pub fn gemm_skinny_q8_nt_sets_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    sets: &[(&QuantWeights, &Tensor)],
) -> Result<()> {
    use crate::kernels::quant::{SETS_MAX, sets_dispatch_args};
    let m = a.shape()[0];
    let (reg, rest): (Vec<_>, Vec<_>) = sets
        .iter()
        .copied()
        .partition(|(w, c)| q8_reg_routes(m, w, c) && !cmat_routes(ctx, a, w, c));
    let fused = reg.len() >= 2
        && reg.iter().all(|(w, _)| {
            w.in_features() == reg[0].0.in_features()
                && w.group_size == reg[0].0.group_size
        });
    for group in reg.chunks(if fused { SETS_MAX } else { 1 }) {
        if let [(w, c)] = group {
            gemm_skinny_q8_nt(ctx, pass, a, w, c)?;
            continue;
        }
        let k = group[0].0.in_features();
        ensure!(a.shape() == [m, k], "A shape {:?} != [{m}, {k}]", a.shape());
        ensure!(a.dtype() == DType::BF16, "skinny q8 GEMM input must be BF16");
        for (w, c) in group {
            let n = w.out_features();
            ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
        }
        let (rows, buffers, params, grid) = sets_dispatch_args(a, group, None)?;
        let sets_fns =
            if q8_skinny_i8_ok(ctx) { &Q8_SETS_FNS_I8 } else { &Q8_SETS_FNS };
        let pipeline =
            ctx.pipeline(sets_fns[rows - 1][m - 1], SOURCE, MslVersion::V3_1)?;
        let params = params.map(u32::to_ne_bytes);
        let params: Vec<&[u8]> = params.iter().map(|p| &p[..]).collect();
        pass.dispatch_at(&pipeline, &buffers, &params, grid)?;
    }
    for (w, c) in rest {
        gemm_skinny_q8_nt(ctx, pass, a, w, c)?;
    }
    Ok(())
}

/// Small-M affine-Q4 GEMM. Register-A (`m <= 8`, `group_size == 64`,
/// `K % 64 == 0`) dots the raw codes with scale and bias applied per block,
/// like the decode GEMV; the staged fallback rounds dequantized weights to
/// bf16 first. `c` may be BF16 or F32 (the latter for logits); the f32
/// result is what the bf16 variant rounds.
pub fn gemm_skinny_q4_nt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    c: &Tensor,
) -> Result<()> {
    let dims = validate_q4(a, w, c)?;
    let (m, k, n) = dims;
    #[cfg(target_os = "linux")]
    if cmat_routes(ctx, a, w, c) {
        return dispatch_cmat_sk(
            ctx,
            pass,
            a,
            w,
            c,
            dims,
            cmat_sk_for(k, w.group_size, w.bits, n, c.dtype()),
        );
    }
    if reg_routes(m, n, q4_block_walk_ok(k, w.group_size)) {
        return dispatch_q4_reg(ctx, pass, a, w, c, dims);
    }
    dispatch_q4_staged(ctx, pass, a, w, c, dims)
}

#[cfg(target_os = "linux")]
const Q4_HC_INJECT_FNS: [&str; 3] = [
    "gemm_skinny_q4_hc_inject_m2",
    "gemm_skinny_q4_hc_inject_m3",
    "gemm_skinny_q4_hc_inject_m4",
];
#[cfg(target_os = "linux")]
const Q8_HC_INJECT_FNS: [&str; 3] = [
    "gemm_skinny_q8_hc_inject_m2",
    "gemm_skinny_q8_hc_inject_m3",
    "gemm_skinny_q8_hc_inject_m4",
];
#[cfg(target_os = "linux")]
const Q8_HC_INJECT_FNS_R1: [&str; 3] = [
    "gemm_skinny_q8_hc_inject_m2_r1",
    "gemm_skinny_q8_hc_inject_m3_r1",
    "gemm_skinny_q8_hc_inject_m4_r1",
];
#[cfg(target_os = "linux")]
const Q8_HC_INJECT_FNS_I8: [&str; 3] = [
    "gemm_skinny_q8_hc_inject_m2_i8",
    "gemm_skinny_q8_hc_inject_m3_i8",
    "gemm_skinny_q8_hc_inject_m4_i8",
];
#[cfg(target_os = "linux")]
const Q8_HC_INJECT_FNS_R1_I8: [&str; 3] = [
    "gemm_skinny_q8_hc_inject_m2_r1_i8",
    "gemm_skinny_q8_hc_inject_m3_r1_i8",
    "gemm_skinny_q8_hc_inject_m4_r1_i8",
];

/// Whether [`gemm_skinny_quant_hc_inject`] can compute `a[m, k] . w[n, k]^T`
/// and fold the bf16 output directly into `hyper[m, g*n]` via `inj[m, g]`
/// (`m = 2..=4`, matching `gemm_skinny_q{4,8}_nt` bit for bit).
#[cfg(target_os = "linux")]
pub fn gemm_skinny_quant_hc_inject_supported(
    w: &QuantWeights,
    a: &Tensor,
    m: usize,
    g: usize,
) -> bool {
    if !(2..=4).contains(&m)
        || g == 0
        || a.dtype() != DType::BF16
        || !a.binding().1.is_multiple_of(4)
        || skinny_cmat_mode().min_m().is_some_and(|min_m| m >= min_m)
    {
        return false;
    }
    let Ok((n, k)) = crate::kernels::quant::check_quant(w) else {
        return false;
    };
    if u32::try_from(g).is_err()
        || n.checked_add(64).is_none_or(|v| u32::try_from(v).is_err())
        || u32::try_from(k).is_err()
        || u32::try_from(w.group_size).is_err()
    {
        return false;
    }
    if m.checked_mul(k).is_none_or(|v| v != a.numel() || v > u32::MAX as usize)
        || n.checked_mul(k / w.group_size).is_none_or(|v| v > u32::MAX as usize)
        || m.checked_mul(g).and_then(|mg| mg.checked_mul(n)).is_none()
        || !w.group_size.is_power_of_two()
    {
        return false;
    }
    match w.bits {
        4 => {
            q4_block_walk_ok(k, w.group_size)
                && n.checked_mul(k / 8).is_some_and(|v| v <= u32::MAX as usize)
        }
        8 => k.is_multiple_of(16) && w.group_size >= 16,
        _ => false,
    }
}

/// Fused affine Q4/Q8 projection + `hc_inject_bf16` epilogue for `m = 2..=4`,
/// bit-identical to `gemm_skinny_q{4,8}_nt` followed by `hc_inject_bf16`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_skinny_quant_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    hyper: &Tensor,
    inj: &Tensor,
    m: usize,
    g: usize,
) -> Result<()> {
    use anyhow::Context as _;

    ensure!(
        gemm_skinny_quant_hc_inject_supported(w, a, m, g),
        "gemm_skinny_quant_hc_inject unsupported for bits={} m={m} g={g}",
        w.bits
    );
    let (n, k) = crate::kernels::quant::check_quant(w)?;
    let k_u32 = u32::try_from(k).context("k exceeds u32")?;
    let n_u32 = u32::try_from(n).context("n exceeds u32")?;
    let gs_u32 = u32::try_from(w.group_size).context("group_size exceeds u32")?;
    let g_u32 = u32::try_from(g).context("g exceeds u32")?;
    let inj_elems = m.checked_mul(g).context("inj element count overflow")?;
    let hyper_elems =
        inj_elems.checked_mul(n).context("hyper element count overflow")?;
    ensure!(
        hyper.dtype() == DType::BF16 && hyper.numel() == hyper_elems,
        "hyper must be BF16 [{m}, {g} * {n}]"
    );
    ensure!(
        inj.dtype() == DType::BF16 && inj.numel() == inj_elems,
        "inj must be BF16 [{m}, {g}]"
    );
    crate::kernels::ensure_disjoint_quant(w, hyper, "skinny hc_inject weight/hyper")?;
    crate::kernels::ensure_disjoint(a, hyper, "skinny hc_inject input/hyper")?;
    crate::kernels::ensure_disjoint(inj, hyper, "skinny hc_inject inj/hyper")?;

    let inv_g = 1.0f32 / g as f32;
    if w.bits == 4 {
        let pipeline =
            ctx.pipeline(Q4_HC_INJECT_FNS[m - 2], SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[
                w.codes.binding(),
                w.scales.binding(),
                w.biases.binding(),
                a.binding(),
                hyper.binding(),
                inj.binding(),
            ],
            &[
                &k_u32.to_ne_bytes(),
                &n_u32.to_ne_bytes(),
                &gs_u32.to_ne_bytes(),
                &g_u32.to_ne_bytes(),
                &inv_g.to_ne_bytes(),
            ],
            reg_grid(n, REG_SIMDGROUPS_PER_TG, Q4_REG_ROWS_PER_SG[m - 1]),
        );
    }

    let (lanes_log2, rows) = crate::kernels::quant::rows_layout(w);
    let lanes_u32 = u32::try_from(lanes_log2).context("lanes_log2 exceeds u32")?;
    let name = match (q8_skinny_i8_ok(ctx), rows == 1) {
        (true, true) => Q8_HC_INJECT_FNS_R1_I8[m - 2],
        (true, false) => Q8_HC_INJECT_FNS_I8[m - 2],
        (false, true) => Q8_HC_INJECT_FNS_R1[m - 2],
        (false, false) => Q8_HC_INJECT_FNS[m - 2],
    };
    let name = q8_lane_store_kernel(name, lanes_log2, Some(g));
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            hyper.binding(),
            inj.binding(),
        ],
        &[
            &k_u32.to_ne_bytes(),
            &n_u32.to_ne_bytes(),
            &gs_u32.to_ne_bytes(),
            &lanes_u32.to_ne_bytes(),
            &g_u32.to_ne_bytes(),
            &inv_g.to_ne_bytes(),
        ],
        skinny_rows_grid(ctx, m, n, lanes_log2, rows),
    )
}

/// Whether [`gemm_skinny_cmat_hc_inject`] can compute `a[m, k] . w[n, k]^T`
/// through the NAX cooperative-matrix skinny kernel and fold the bf16 output
/// directly into `hyper[m, g*n]` via `inj[m, g]` (`m = 1..=16`, bit-identical
/// to `gemm_skinny_q{4,8}_nt` on the cmat path followed by `hc_inject_bf16`).
#[cfg(target_os = "linux")]
pub fn gemm_skinny_cmat_hc_inject_supported(
    ctx: &MetalContext,
    w: &QuantWeights,
    a: &Tensor,
    m: usize,
    g: usize,
) -> bool {
    if !ctx.matrix_units()
        || !skinny_cmat_mode().min_m().is_some_and(|min_m| m >= min_m)
        || m == 0
        || m > DENSE_SMALLM_THRESHOLD
        || g == 0
        || u32::try_from(g).is_err()
        || a.dtype() != DType::BF16
        || !a.binding().1.is_multiple_of(4)
        || !w.codes.binding().1.is_multiple_of(4)
        || !w.scales.binding().1.is_multiple_of(2)
        || !w.biases.binding().1.is_multiple_of(2)
    {
        return false;
    }
    let (n, k) = (w.out_features(), w.in_features());
    let gs = w.group_size;
    if w.mode() != crate::weights::QuantMode::Affine
        || !matches!(w.bits, 4 | 8)
        || !gs.is_power_of_two()
        || gs < 16
        || k < gs
        || !k.is_multiple_of(gs)
        || a.shape() != [m, k]
    {
        return false;
    }
    let idx_div = if gs >= 64 {
        8
    } else if gs == 32 {
        4
    } else {
        2
    };
    u32::try_from(k).is_ok()
        && u32::try_from(gs).is_ok()
        && n.checked_add(16).is_some_and(|v| u32::try_from(v).is_ok())
        && n.checked_mul(k / gs).is_some_and(|v| v <= i32::MAX as usize)
        && n.checked_mul(k / idx_div).is_some_and(|v| v <= i32::MAX as usize)
        && m.checked_mul(g).and_then(|mg| mg.checked_mul(n)).is_some()
}

/// Fused NAX cooperative-matrix affine Q4/Q8 projection + `hc_inject_bf16`
/// epilogue for `m = 1..=16`, bit-identical to `dispatch_cmat_sk` followed by
/// `hc_inject_bf16`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_skinny_cmat_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    hyper: &Tensor,
    inj: &Tensor,
    m: usize,
    g: usize,
) -> Result<()> {
    let sk = cmat_sk(w.in_features(), w.group_size, w.bits);
    dispatch_cmat_hc_inject_sk(ctx, pass, a, w, hyper, inj, m, g, sk)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn dispatch_cmat_hc_inject_sk(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w: &QuantWeights,
    hyper: &Tensor,
    inj: &Tensor,
    m: usize,
    g: usize,
    sk: usize,
) -> Result<()> {
    use anyhow::Context as _;

    ensure!(
        ctx.matrix_units() && matches!(sk, 4 | 8),
        "skinny cmat hc_inject requires matrix units and sk in 4/8 (got {sk})"
    );
    let (n, k) = (w.out_features(), w.in_features());
    let gs = w.group_size;
    ensure!(
        w.mode() == crate::weights::QuantMode::Affine
            && matches!(w.bits, 4 | 8)
            && gs.is_power_of_two()
            && gs >= 16
            && k >= gs
            && k.is_multiple_of(gs)
            && m > 0
            && m <= DENSE_SMALLM_THRESHOLD
            && a.shape() == [m, k]
            && a.dtype() == DType::BF16
            && g > 0,
        "gemm_skinny_cmat_hc_inject unsupported for bits={} m={m} k={k} n={n} gs={gs} g={g}",
        w.bits
    );
    let k_u32 = u32::try_from(k).context("k exceeds u32")?;
    let n_u32 = u32::try_from(n).context("n exceeds u32")?;
    let gs_u32 = u32::try_from(gs).context("gs exceeds u32")?;
    let m_u32 = u32::try_from(m).context("m exceeds u32")?;
    let g_u32 = u32::try_from(g).context("g exceeds u32")?;
    let inj_elems = m.checked_mul(g).context("inj element count overflow")?;
    let hyper_elems =
        inj_elems.checked_mul(n).context("hyper element count overflow")?;
    ensure!(
        hyper.dtype() == DType::BF16 && hyper.numel() == hyper_elems,
        "hyper must be BF16 [{m}, {g} * {n}]"
    );
    ensure!(
        inj.dtype() == DType::BF16 && inj.numel() == inj_elems,
        "inj must be BF16 [{m}, {g}]"
    );
    crate::kernels::ensure_disjoint_quant(
        w,
        hyper,
        "skinny cmat hc_inject weight/hyper",
    )?;
    crate::kernels::ensure_disjoint(a, hyper, "skinny cmat hc_inject input/hyper")?;
    crate::kernels::ensure_disjoint(inj, hyper, "skinny cmat hc_inject inj/hyper")?;

    let inv_g = 1.0f32 / g as f32;
    let name = if cmat_verify_tile(w.bits, w.group_size, sk, m, n) {
        if w.group_size == 64 {
            "gemm_skinny_q8_hc_inject_cmat_sk8_g64"
        } else {
            "gemm_skinny_q8_hc_inject_cmat_sk8_g128"
        }
    } else {
        cmat_hc_inject_kernel_name(w.bits, sk)
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            a.binding(),
            hyper.binding(),
            inj.binding(),
        ],
        &[
            &k_u32.to_ne_bytes(),
            &n_u32.to_ne_bytes(),
            &gs_u32.to_ne_bytes(),
            &m_u32.to_ne_bytes(),
            &g_u32.to_ne_bytes(),
            &inv_g.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(16), 1, 1),
            threadgroup: (32 * sk, 1, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/skinny.rs"]
mod tests;
