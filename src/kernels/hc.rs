//! Hyper-connection (gated residual) kernels: grouped RMSNorm over the residual
//! streams, the read-gate mixing, and the write-gate injection.

use anyhow::{Result, ensure};

use crate::kernels::quant::check_quant;
use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

const SOURCE: &str = "";
const TG: usize = 256;
/// Streams the fused read-gate kernels are instantiated for (`HC_MAX_G`).
const HC_MAX_G: usize = 8;
/// Output columns per threadgroup of the fused up kernel (one simdgroup each);
/// timing is flat from 4 to 16.
const HC_UP_COLS: usize = 8;
/// Elements of activation (`rows * lowrank`) the generic fused up kernels
/// stage in threadgroup memory on Vulkan (`UP_ACT` vec4s in hc.comp). The
/// fixed-rank `UP_TURNS` specializations size `up_act` to `rows * lowrank`
/// (`UP_MB * UP_TURNS * 16` vec4s).
#[cfg(target_os = "linux")]
const HC_UP_ACT_MAX: usize = 4096;
/// Rows per dispatch the fused small-batch read-gate kernels
/// ([`hc_read_down_q8_rows`], [`hc_read_up_mix_q8_rows`]) are instantiated
/// for (`HC_MAX_MB`): the verify pass and the draft head's catch-up rows.
pub const HC_FUSED_MAX_ROWS: usize = 4;

fn bf16_rows(t: &Tensor, cols: usize, what: &str) -> Result<usize> {
    ensure!(t.dtype() == DType::BF16, "{what} must be BF16");
    ensure!(
        t.numel().is_multiple_of(cols),
        "{what} numel {} not [rows, {cols}]",
        t.numel()
    );
    Ok(t.numel() / cols)
}

/// RMSNorm over each of the `groups` segments of width `h` in every row of
/// `x` (`[rows, groups*h]`), with gain `w_bias + w[g*h + i]`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_grouped_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    out: &Tensor,
    h: usize,
    groups: usize,
    eps: f32,
    w_bias: f32,
) -> Result<()> {
    ensure!(groups > 0 && h > 0, "empty grouped norm");
    let rows = bf16_rows(x, groups * h, "grouped norm input")?;
    ensure!(
        w.numel() == groups * h && w.dtype() == DType::BF16,
        "weight must be BF16 [G*H]"
    );
    ensure!(out.numel() == x.numel() && out.dtype() == DType::BF16, "output mismatch");
    let pipeline = ctx.pipeline("rmsnorm_grouped_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), w.binding(), out.binding()],
        &[&u32_bytes(h), &u32_bytes(groups), &eps.to_ne_bytes(), &w_bias.to_ne_bytes()],
        Grid::Threadgroups { groups: (rows * groups, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// `out = silu(x * inv_scale)`.
pub fn silu_scaled_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    out: &Tensor,
    inv_scale: f32,
) -> Result<()> {
    let n = x.numel();
    ensure!(n > 0 && out.numel() == n, "size mismatch");
    ensure!(
        x.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "silu_scaled expects BF16"
    );
    let pipeline = ctx.pipeline("silu_scaled_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), out.binding()],
        &[&inv_scale.to_ne_bytes()],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (TG.min(n), 1, 1) },
    )
}

/// `mixed[r, i] = mean_g sigmoid(up[r, g*h+i]) * hn[r, g*h+i]`.
pub fn hc_mix_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    up: &Tensor,
    hn: &Tensor,
    mixed: &Tensor,
    h: usize,
    groups: usize,
) -> Result<()> {
    let rows = bf16_rows(up, groups * h, "read-gate logits")?;
    ensure!(hn.numel() == up.numel() && hn.dtype() == DType::BF16, "hn mismatch");
    ensure!(
        mixed.numel() == rows * h && mixed.dtype() == DType::BF16,
        "mixed must be BF16 [rows, h]"
    );
    if cfg!(target_os = "linux")
        && h.is_multiple_of(8)
        && up.binding().1.is_multiple_of(4)
        && hn.binding().1.is_multiple_of(4)
        && mixed.binding().1.is_multiple_of(4)
    {
        let h8 = h / 8;
        let tg = if rows < 16 { 32 } else { TG };
        let pipeline = ctx.pipeline("hc_mix_bf16_vec8", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[up.binding(), hn.binding(), mixed.binding()],
            &[&u32_bytes(h), &u32_bytes(groups)],
            Grid::Threads { grid: (h8, rows, 1), threadgroup: (tg.min(h8), 1, 1) },
        );
    }
    let pipeline = ctx.pipeline("hc_mix_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[up.binding(), hn.binding(), mixed.binding()],
        &[&u32_bytes(h), &u32_bytes(groups)],
        Grid::Threads { grid: (h, rows, 1), threadgroup: (TG.min(h), 1, 1) },
    )
}

/// `hyper[r, g*h+i] += branch[r, i] * 2*sigmoid(inj[r, g] / groups)`.
pub fn hc_inject_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hyper: &Tensor,
    branch: &Tensor,
    inj: &Tensor,
    h: usize,
    groups: usize,
) -> Result<()> {
    let rows = bf16_rows(hyper, groups * h, "hyper stream")?;
    ensure!(
        branch.numel() == rows * h && branch.dtype() == DType::BF16,
        "branch must be BF16 [rows, h]"
    );
    ensure!(
        inj.numel() == rows * groups && inj.dtype() == DType::BF16,
        "inject logits must be BF16 [rows, G]"
    );
    let inv_g = 1.0 / groups as f32;
    if cfg!(target_os = "linux")
        && h.is_multiple_of(8)
        && hyper.binding().1.is_multiple_of(4)
        && branch.binding().1.is_multiple_of(4)
    {
        let cols8 = groups * (h / 8);
        let tg = if rows < 16 { 32 } else { TG };
        let pipeline = ctx.pipeline("hc_inject_bf16_vec8", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[hyper.binding(), branch.binding(), inj.binding()],
            &[&u32_bytes(h), &u32_bytes(groups), &inv_g.to_ne_bytes()],
            Grid::Threads {
                grid: (cols8, rows, 1),
                threadgroup: (tg.min(cols8), 1, 1),
            },
        );
    }
    let pipeline = ctx.pipeline("hc_inject_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[hyper.binding(), branch.binding(), inj.binding()],
        &[&u32_bytes(h), &u32_bytes(groups), &inv_g.to_ne_bytes()],
        Grid::Threads { grid: (groups * h, rows, 1), threadgroup: (TG, 1, 1) },
    )
}

/// `hyper[r, g*h+i] = x[r, i]` for every stream `g`.
pub fn hc_broadcast_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    hyper: &Tensor,
    h: usize,
    groups: usize,
) -> Result<()> {
    let rows = bf16_rows(x, h, "stream source")?;
    ensure!(
        hyper.numel() == rows * groups * h && hyper.dtype() == DType::BF16,
        "hyper mismatch"
    );
    let pipeline = ctx.pipeline("hc_broadcast_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), hyper.binding()],
        &[&u32_bytes(h), &u32_bytes(groups)],
        Grid::Threads { grid: (groups * h, rows, 1), threadgroup: (TG, 1, 1) },
    )
}

/// Validates a Q8 read-gate weight of `[n, k]` for the fused kernels.
fn check_hc_q8(w: &QuantWeights, n: usize, k: usize, what: &str) -> Result<()> {
    let (wn, wk) = check_quant(w)?;
    ensure!(w.bits == 8, "{what} must be Q8, got {} bits", w.bits);
    ensure!((wn, wk) == (n, k), "{what} is [{wn}, {wk}], expected [{n}, {k}]");
    Ok(())
}

/// Whether the fused read-gate kernels can run this read: Q8 `down`, `up`
/// (and `inject`) with block-packable group sizes, a hidden width the
/// kernels' 16-element blocks tile, and a stream count they are
/// instantiated for. The batched path checks this before routing small row
/// counts to them.
pub fn fused_read_supported(
    down: &QuantWeights,
    up: &QuantWeights,
    inject: Option<&QuantWeights>,
    h: usize,
    groups: usize,
) -> bool {
    let q8 = |w: &QuantWeights| {
        w.mode() == crate::weights::QuantMode::Affine
            && w.bits == 8
            && w.group_size.is_multiple_of(16)
    };
    // The Vulkan kernels' layout (hc.comp) takes less: quant groups of a
    // power of two, a low rank its quads tile and its staging holds.
    #[cfg(target_os = "linux")]
    let q8 = |w: &QuantWeights| q8(w) && w.group_size.is_power_of_two();
    #[cfg(target_os = "linux")]
    if !up.in_features().is_multiple_of(64)
        || up.in_features() > 512
        || HC_FUSED_MAX_ROWS * up.in_features() > HC_UP_ACT_MAX
    {
        return false;
    }
    (1..=HC_MAX_G).contains(&groups)
        && h.is_multiple_of(16)
        && q8(down)
        && q8(up)
        && inject.is_none_or(|w| q8(w) && w.group_size == down.group_size)
}

/// Validates the arguments of the fused down kernels for `rows` rows;
/// returns `(r, n_inj)`, the `down` and `inject` output widths.
#[allow(clippy::too_many_arguments)]
fn check_read_down(
    hyper: &Tensor,
    w: &Tensor,
    down: &QuantWeights,
    inject: Option<&QuantWeights>,
    down_out: &Tensor,
    inj_out: &Tensor,
    inv_rms: &Tensor,
    h: usize,
    groups: usize,
    rows: usize,
) -> Result<(usize, usize)> {
    ensure!(
        groups > 0 && groups <= HC_MAX_G,
        "streams {groups} outside 1..={HC_MAX_G}"
    );
    ensure!(h.is_multiple_of(16), "hidden width {h} must be a multiple of 16");
    let k = groups * h;
    ensure!(
        hyper.numel() == rows * k && hyper.dtype() == DType::BF16,
        "hyper must be BF16 [{rows}, {k}]"
    );
    ensure!(
        w.numel() == k && w.dtype() == DType::BF16,
        "norm weight must be BF16 [{k}]"
    );
    let r = down.out_features();
    check_hc_q8(down, r, k, "read-gate down weight")?;
    ensure!(
        down_out.numel() == rows * r && down_out.dtype() == DType::BF16,
        "down output must be BF16 [{rows}, {r}]"
    );
    let n_inj = match inject {
        Some(inject) => {
            let n = inject.out_features();
            check_hc_q8(inject, n, k, "write-gate inject weight")?;
            ensure!(
                inject.group_size == down.group_size,
                "inject group size {} != down group size {}",
                inject.group_size,
                down.group_size
            );
            ensure!(
                inj_out.numel() == rows * n && inj_out.dtype() == DType::BF16,
                "inject output must be BF16 [{rows}, {n}]"
            );
            n
        }
        None => 0,
    };
    ensure!(
        inv_rms.numel() == rows * groups && inv_rms.dtype() == DType::F32,
        "inv_rms must be F32 [{rows}, {groups}]"
    );
    Ok((r, n_inj))
}

/// Encodes a fused down kernel (`name`) over the stacked `down`+`inject`
/// rows; shared by the single-row and the small-batch wrappers. The
/// small-batch kernels take one more output, `act` (`[rows, r]`, the scaled
/// SiLU of `down`), and the `1/groups` it needs.
#[allow(clippy::too_many_arguments)]
fn dispatch_read_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    hyper: &Tensor,
    w: &Tensor,
    down: &QuantWeights,
    inject: Option<&QuantWeights>,
    down_out: &Tensor,
    inj_out: &Tensor,
    inv_rms: &Tensor,
    act_out: Option<&Tensor>,
    (r, n_inj): (usize, usize),
    h: usize,
    groups: usize,
    eps: f32,
    w_bias: f32,
) -> Result<()> {
    // Without an inject weight its bindings are never read; bind the down
    // weight (and output) so every slot names a resident buffer.
    let (inj_w, inj_y) = match inject {
        Some(inject) => (inject, inj_out),
        None => (down, down_out),
    };
    #[cfg(target_os = "linux")]
    {
        if name == "hc_read_down_q8_g4_h2048_gs64_i8" {
            ensure!(
                h == 2048 && groups == 4 && down.group_size == 64 && act_out.is_none(),
                "{name} requires H=2048, G=4, GS=64, single-row decode"
            );
        }
        let mut outs = vec![down_out, inv_rms];
        if inject.is_some() {
            outs.push(inj_out);
        }
        if let Some(act) = act_out {
            outs.push(act);
        }
        for out in outs {
            crate::kernels::ensure_disjoint(hyper, out, "hc hyper/output")?;
            crate::kernels::ensure_disjoint(w, out, "hc norm/output")?;
            crate::kernels::ensure_disjoint_quant(down, out, "hc down weight/output")?;
            if let Some(inj) = inject {
                crate::kernels::ensure_disjoint_quant(
                    inj,
                    out,
                    "hc inject weight/output",
                )?;
            }
        }
    }
    let mut buffers = vec![
        hyper.binding(),
        w.binding(),
        down.codes.binding(),
        down.scales.binding(),
        down.biases.binding(),
        inj_w.codes.binding(),
        inj_w.scales.binding(),
        inj_w.biases.binding(),
        down_out.binding(),
        inj_y.binding(),
        inv_rms.binding(),
    ];
    let inv_g = 1.0 / groups as f32;
    let mut params: Vec<&[u8]> = Vec::with_capacity(8);
    let (h_b, g_b, r_b, n_b, gs_b) = (
        u32_bytes(h),
        u32_bytes(groups),
        u32_bytes(r),
        u32_bytes(n_inj),
        u32_bytes(down.group_size),
    );
    let (eps_b, wb_b, ig_b) =
        (eps.to_ne_bytes(), w_bias.to_ne_bytes(), inv_g.to_ne_bytes());
    params.extend_from_slice(&[&h_b, &g_b, &r_b, &n_b, &gs_b, &eps_b, &wb_b]);
    if let Some(act) = act_out {
        buffers.push(act.binding());
        params.push(&ig_b);
    }
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &buffers,
        &params,
        Grid::Threadgroups {
            groups: ((r + n_inj).div_ceil(read_down_rows_per_tg(name)), 1, 1),
            threadgroup: (32 * groups, 1, 1),
        },
    )
}

/// Weight rows a threadgroup of the fused down kernel `name` takes (`RPT`
/// in hc.comp): one on Metal and for the single-row kernels; on Vulkan the
/// small-batch kernels share their hyper and norm loads between rows.
fn read_down_rows_per_tg(name: &str) -> usize {
    #[cfg(target_os = "linux")]
    {
        if let Some(t) = name.rsplit_once("_t").and_then(|(_, t)| t.parse().ok()) {
            return t;
        }
        if name.starts_with("hc_read_down_q8_m") && name != "hc_read_down_q8_m1" {
            return 2;
        }
    }
    let _ = name;
    1
}

#[cfg(target_os = "linux")]
fn hc_r4w_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LILY_QWEN4_HC_R4W").ok().as_deref(),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

/// Fused decode read gate, first half: `down = W_down . rmsnorm_grouped(hyper)`
/// (`[lowrank]`) and, with an inject weight, `inj = W_inject . hn` (`[G]`),
/// plus the `groups` stream `inv_rms` values (F32) the second half reuses.
/// Equivalent to `rmsnorm_grouped_bf16` followed by `gemv_quant` on the two
/// Q8 weights, except that the normalized stream is not rounded to bf16
/// before the dot (results differ at bf16 rounding level; see the kernel).
/// One threadgroup of `32 * groups` threads per output row. `hyper`/`w` are
/// `[groups*h]`.
#[allow(clippy::too_many_arguments)]
pub fn hc_read_down_q8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hyper: &Tensor,
    w: &Tensor,
    down: &QuantWeights,
    inject: Option<&QuantWeights>,
    down_out: &Tensor,
    inj_out: &Tensor,
    inv_rms: &Tensor,
    h: usize,
    groups: usize,
    eps: f32,
    w_bias: f32,
) -> Result<()> {
    let dims = check_read_down(
        hyper, w, down, inject, down_out, inj_out, inv_rms, h, groups, 1,
    )?;
    #[cfg(target_os = "linux")]
    let name = if ctx.shader_int8() && hc_r4w_enabled() {
        "hc_read_down_q8_i8_t2"
    } else if ctx.shader_int8() && h == 2048 && groups == 4 && down.group_size == 64 {
        "hc_read_down_q8_g4_h2048_gs64_i8"
    } else if ctx.shader_int8() {
        "hc_read_down_q8_i8"
    } else {
        "hc_read_down_q8"
    };
    #[cfg(not(target_os = "linux"))]
    let name = "hc_read_down_q8";
    dispatch_read_down(
        ctx, pass, name, hyper, w, down, inject, down_out, inj_out, inv_rms, None,
        dims, h, groups, eps, w_bias,
    )
}

/// [`hc_read_down_q8`] over up to four rows (eight with Vulkan fast up):
/// `hyper` is `[rows, groups*h]`, `down_out` `[rows, lowrank]`, `inj_out`
/// `[rows, G]`, `inv_rms` F32 `[rows, groups]`; `act_out` (`[rows, lowrank]`)
/// additionally receives `silu(down / groups)` (`silu_scaled_bf16`'s value)
/// for [`hc_read_up_mix_q8_rows`]. Row `m` of `down`, `inj` and `inv_rms` is
/// bit-identical to the single-row kernel on row `m` of `hyper`.
#[allow(clippy::too_many_arguments)]
pub fn hc_read_down_q8_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    hyper: &Tensor,
    w: &Tensor,
    down: &QuantWeights,
    inject: Option<&QuantWeights>,
    down_out: &Tensor,
    inj_out: &Tensor,
    inv_rms: &Tensor,
    act_out: &Tensor,
    h: usize,
    groups: usize,
    eps: f32,
    w_bias: f32,
) -> Result<()> {
    ensure!(
        hyper.shape().len() == 2,
        "hyper must be [rows, G*H], got {:?}",
        hyper.shape()
    );
    let rows = hyper.shape()[0];
    #[cfg(target_os = "linux")]
    let name: &'static str = if ctx.shader_int8() && hc_r4w_enabled() {
        match rows {
            1 => "hc_read_down_q8_m1_i8_t2",
            2 => "hc_read_down_q8_m2_i8_t2",
            3 => "hc_read_down_q8_m3_i8_t2",
            4 => "hc_read_down_q8_m4_i8_t2",
            5 => "hc_read_down_q8_m5_i8_t2",
            6 => "hc_read_down_q8_m6_i8_t2",
            7 => "hc_read_down_q8_m7_i8_t2",
            8 => "hc_read_down_q8_m8_i8_t2",
            _ => anyhow::bail!("unsupported fused down row count {rows}"),
        }
    } else {
        match rows {
            1 => "hc_read_down_q8_m1",
            2 => "hc_read_down_q8_m2",
            3 => "hc_read_down_q8_m3",
            4 => "hc_read_down_q8_m4",
            5 => "hc_read_down_q8_m5",
            6 => "hc_read_down_q8_m6",
            7 => "hc_read_down_q8_m7",
            8 => "hc_read_down_q8_m8",
            _ => anyhow::bail!("unsupported fused down row count {rows}"),
        }
    };
    #[cfg(not(target_os = "linux"))]
    let name: &'static str = match rows {
        1 => "hc_read_down_q8_m1",
        2 => "hc_read_down_q8_m2",
        3 => "hc_read_down_q8_m3",
        4 => "hc_read_down_q8_m4",
        _ => anyhow::bail!("unsupported fused down row count {rows}"),
    };
    let dims = check_read_down(
        hyper, w, down, inject, down_out, inj_out, inv_rms, h, groups, rows,
    )?;
    ensure!(
        act_out.numel() == down_out.numel() && act_out.dtype() == DType::BF16,
        "act output must be BF16 [{rows}, {}]",
        dims.0
    );
    dispatch_read_down(
        ctx,
        pass,
        name,
        hyper,
        w,
        down,
        inject,
        down_out,
        inj_out,
        inv_rms,
        Some(act_out),
        dims,
        h,
        groups,
        eps,
        w_bias,
    )
}

/// Kernel names of the small-batch up kernels, `[groups - 1][rows - 1]`.
const HC_UP_MIX_ROWS_FNS: [[&str; HC_FUSED_MAX_ROWS]; HC_MAX_G] = [
    [
        "hc_read_up_mix_q8_g1_m1",
        "hc_read_up_mix_q8_g1_m2",
        "hc_read_up_mix_q8_g1_m3",
        "hc_read_up_mix_q8_g1_m4",
    ],
    [
        "hc_read_up_mix_q8_g2_m1",
        "hc_read_up_mix_q8_g2_m2",
        "hc_read_up_mix_q8_g2_m3",
        "hc_read_up_mix_q8_g2_m4",
    ],
    [
        "hc_read_up_mix_q8_g3_m1",
        "hc_read_up_mix_q8_g3_m2",
        "hc_read_up_mix_q8_g3_m3",
        "hc_read_up_mix_q8_g3_m4",
    ],
    [
        "hc_read_up_mix_q8_g4_m1",
        "hc_read_up_mix_q8_g4_m2",
        "hc_read_up_mix_q8_g4_m3",
        "hc_read_up_mix_q8_g4_m4",
    ],
    [
        "hc_read_up_mix_q8_g5_m1",
        "hc_read_up_mix_q8_g5_m2",
        "hc_read_up_mix_q8_g5_m3",
        "hc_read_up_mix_q8_g5_m4",
    ],
    [
        "hc_read_up_mix_q8_g6_m1",
        "hc_read_up_mix_q8_g6_m2",
        "hc_read_up_mix_q8_g6_m3",
        "hc_read_up_mix_q8_g6_m4",
    ],
    [
        "hc_read_up_mix_q8_g7_m1",
        "hc_read_up_mix_q8_g7_m2",
        "hc_read_up_mix_q8_g7_m3",
        "hc_read_up_mix_q8_g7_m4",
    ],
    [
        "hc_read_up_mix_q8_g8_m1",
        "hc_read_up_mix_q8_g8_m2",
        "hc_read_up_mix_q8_g8_m3",
        "hc_read_up_mix_q8_g8_m4",
    ],
];

/// Validates and encodes a fused up+mix kernel (`name`) for `rows` rows;
/// shared by the single-row wrapper (`down` holds the logits and the kernel
/// takes `1/groups` to apply the SiLU itself) and the small-batch one
/// (`down` holds the precomputed activation, no `inv_g`).
#[allow(clippy::too_many_arguments)]
fn dispatch_read_up_mix(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    up: &QuantWeights,
    down: &Tensor,
    hyper: &Tensor,
    w: &Tensor,
    inv_rms: &Tensor,
    mixed: &Tensor,
    h: usize,
    groups: usize,
    rows: usize,
    with_inv_g: bool,
    w_bias: f32,
) -> Result<()> {
    let k = groups * h;
    ensure!(down.dtype() == DType::BF16, "down logits must be BF16");
    ensure!(
        down.numel().is_multiple_of(rows) && down.numel() > 0,
        "down logits numel {} not [{rows}, lowrank]",
        down.numel()
    );
    let r = down.numel() / rows;
    check_hc_q8(up, k, r, "read-gate up weight")?;
    ensure!(
        hyper.numel() == rows * k && hyper.dtype() == DType::BF16,
        "hyper must be BF16 [{rows}, {k}]"
    );
    ensure!(
        w.numel() == k && w.dtype() == DType::BF16,
        "norm weight must be BF16 [{k}]"
    );
    ensure!(
        inv_rms.numel() == rows * groups && inv_rms.dtype() == DType::F32,
        "inv_rms must be F32 [{rows}, {groups}]"
    );
    ensure!(
        mixed.numel() == rows * h && mixed.dtype() == DType::BF16,
        "mixed must be BF16 [{rows}, {h}]"
    );
    let inv_g = 1.0 / groups as f32;
    let (h_b, r_b, gs_b) = (u32_bytes(h), u32_bytes(r), u32_bytes(up.group_size));
    let (ig_b, wb_b) = (inv_g.to_ne_bytes(), w_bias.to_ne_bytes());
    let mut params: Vec<&[u8]> = vec![&h_b, &r_b, &gs_b];
    if with_inv_g {
        params.push(&ig_b);
    }
    params.push(&wb_b);
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let buffers = [
        up.codes.binding(),
        up.scales.binding(),
        up.biases.binding(),
        down.binding(),
        hyper.binding(),
        w.binding(),
        inv_rms.binding(),
        mixed.binding(),
    ];
    // Vulkan (hc.comp): a subgroup's eight quads are the weight rows of
    // `8 / groups` columns, a threadgroup stages the activation for its
    // eight subgroups; the params are one struct.
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint(down, mixed, "hc up activation/output")?;
        let gs = up.group_size;
        ensure!(gs.is_power_of_two(), "quant group {gs} is not a power of two");
        ensure!(
            r.is_multiple_of(64) && r <= 512,
            "low rank {r} is not a multiple of 64 up to 512"
        );
        ensure!(
            rows * r <= HC_UP_ACT_MAX,
            "{rows} rows of low rank {r} exceed the staged activation ({HC_UP_ACT_MAX})"
        );
        if name.contains("_r4w") {
            ensure!(
                groups == 4
                    && r == 256
                    && gs == 64
                    && up.scales.binding().1.is_multiple_of(4)
                    && up.biases.binding().1.is_multiple_of(4),
                "{name} requires G=4, R=256, GS=64, and 4-byte aligned scales/biases"
            );
        } else if name.contains("_r5w") {
            ensure!(
                groups == 4
                    && r == 320
                    && gs == 64
                    && up.scales.binding().1.is_multiple_of(4)
                    && up.biases.binding().1.is_multiple_of(4),
                "{name} requires G=4, R=320, GS=64, and 4-byte aligned scales/biases"
            );
        }
        let bshift = (gs / 16).trailing_zeros() as usize;
        let words: [[u8; 4]; 8] = [
            u32_bytes(h),
            u32_bytes(r),
            u32_bytes(bshift),
            u32_bytes(r / gs),
            wb_b,
            ig_b,
            u32_bytes(0),
            u32_bytes(0),
        ];
        let _ = (&params, with_inv_g);
        let cols = HC_UP_COLS * (8 / groups);
        pass.dispatch_at(
            &pipeline,
            &buffers,
            &[words.as_flattened()],
            Grid::Threadgroups {
                groups: (h.div_ceil(cols), 1, 1),
                threadgroup: (HC_UP_COLS * 32, 1, 1),
            },
        )
    }
    #[cfg(not(target_os = "linux"))]
    pass.dispatch_at(
        &pipeline,
        &buffers,
        &params,
        Grid::Threadgroups {
            groups: (h.div_ceil(HC_UP_COLS), 1, 1),
            threadgroup: (HC_UP_COLS * 32, 1, 1),
        },
    )
}

/// Fused decode read gate, second half: `mixed[i] = mean_g sigmoid(up[g*h+i])
/// * hn[g*h+i]` with `up = W_up . silu(down / groups)` and `hn` recomputed
/// from `hyper`, `inv_rms` (from [`hc_read_down_q8`]) and the norm weight.
/// Given the same `down` and `inv_rms`, bit-identical to `silu_scaled_bf16`,
/// `gemv_quant` and `hc_mix_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn hc_read_up_mix_q8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    up: &QuantWeights,
    down: &Tensor,
    hyper: &Tensor,
    w: &Tensor,
    inv_rms: &Tensor,
    mixed: &Tensor,
    h: usize,
    groups: usize,
    w_bias: f32,
) -> Result<()> {
    // Fast zero-SMEM, zero-barrier shaderInt8 path for Qwen4-35B-A3B decode
    // (G = 4, R = 256, GS = 64).
    #[cfg(target_os = "linux")]
    if ctx.shader_int8()
        && hc_r4w_enabled()
        && groups == 4
        && down.numel() == 256
        && up.group_size == 64
        && hc_read_up_mix_fast_supported(up, down, h, groups, 1)
        && up.scales.binding().1.is_multiple_of(4)
        && up.biases.binding().1.is_multiple_of(4)
    {
        return dispatch_up_mix_fast_named(
            ctx,
            pass,
            "hc_up_mix_fast_q8_g4_m1_silu_r4w_i8",
            up,
            down,
            hyper,
            w,
            inv_rms,
            mixed,
            h,
            1,
            w_bias,
        );
    }
    // One instantiation per stream count: the per-stream registers need a
    // compile-time bound.
    let name: &'static str = match groups {
        1 => "hc_read_up_mix_q8_g1",
        2 => "hc_read_up_mix_q8_g2",
        3 => "hc_read_up_mix_q8_g3",
        4 => "hc_read_up_mix_q8_g4",
        5 => "hc_read_up_mix_q8_g5",
        6 => "hc_read_up_mix_q8_g6",
        7 => "hc_read_up_mix_q8_g7",
        8 => "hc_read_up_mix_q8_g8",
        _ => anyhow::bail!("streams {groups} outside 1..={HC_MAX_G}"),
    };
    let scales_aligned = up.scales.binding().1.is_multiple_of(4)
        && up.biases.binding().1.is_multiple_of(4);
    let name = up_mix_shape_kernel(
        ctx,
        name,
        groups,
        down.numel(),
        up.group_size,
        scales_aligned,
    );
    dispatch_read_up_mix(
        ctx, pass, name, up, down, hyper, w, inv_rms, mixed, h, groups, 1, true, w_bias,
    )
}

/// The up kernel specialized for the model's shape where one is built: on
/// Vulkan, 4 streams at low rank 320 (`_r5w`) or 256 (`_r4w`) in quant groups
/// of 64 (with 4-byte aligned scales and biases) take straight-line unrolled
/// turns with exact staging footprint and constant-folded metadata (with
/// `shaderInt8` byte unpack when available), bit-identical to the generic
/// kernel. `r` is the low rank, `gs` the up weight's group size.
fn up_mix_shape_kernel(
    ctx: &MetalContext,
    name: &'static str,
    groups: usize,
    r: usize,
    gs: usize,
    scales_aligned: bool,
) -> &'static str {
    #[cfg(target_os = "linux")]
    if scales_aligned && groups == 4 && r == 320 && gs == 64 {
        return match name {
            "hc_read_up_mix_q8_g4" if ctx.shader_int8() => {
                "hc_read_up_mix_q8_g4_r5w_i8"
            }
            "hc_read_up_mix_q8_g4" => "hc_read_up_mix_q8_g4_r5w",
            "hc_read_up_mix_q8_g4_m1" => "hc_read_up_mix_q8_g4_m1_r5w",
            "hc_read_up_mix_q8_g4_m2" => "hc_read_up_mix_q8_g4_m2_r5w",
            "hc_read_up_mix_q8_g4_m3" => "hc_read_up_mix_q8_g4_m3_r5w",
            "hc_read_up_mix_q8_g4_m4" => "hc_read_up_mix_q8_g4_m4_r5w",
            _ => name,
        };
    }
    #[cfg(target_os = "linux")]
    if scales_aligned && groups == 4 && r == 256 && gs == 64 {
        let i8 = ctx.shader_int8();
        return match (name, i8) {
            ("hc_read_up_mix_q8_g4", true) => "hc_read_up_mix_q8_g4_r4w_i8",
            ("hc_read_up_mix_q8_g4", false) => "hc_read_up_mix_q8_g4_r4w",
            ("hc_read_up_mix_q8_g4_m1", true) => "hc_read_up_mix_q8_g4_m1_r4w_i8",
            ("hc_read_up_mix_q8_g4_m1", false) => "hc_read_up_mix_q8_g4_m1_r4w",
            ("hc_read_up_mix_q8_g4_m2", true) => "hc_read_up_mix_q8_g4_m2_r4w_i8",
            ("hc_read_up_mix_q8_g4_m2", false) => "hc_read_up_mix_q8_g4_m2_r4w",
            ("hc_read_up_mix_q8_g4_m3", true) => "hc_read_up_mix_q8_g4_m3_r4w_i8",
            ("hc_read_up_mix_q8_g4_m3", false) => "hc_read_up_mix_q8_g4_m3_r4w",
            ("hc_read_up_mix_q8_g4_m4", true) => "hc_read_up_mix_q8_g4_m4_r4w_i8",
            ("hc_read_up_mix_q8_g4_m4", false) => "hc_read_up_mix_q8_g4_m4_r4w",
            _ => name,
        };
    }
    let _ = (ctx, groups, r, gs, scales_aligned);
    name
}

/// [`hc_read_up_mix_q8`] over `rows <= HC_FUSED_MAX_ROWS` rows at once, on
/// the precomputed activation: `act` is `[rows, lowrank]` (`silu(down /
/// groups)` from [`hc_read_down_q8_rows`]), `hyper` `[rows, groups*h]`,
/// `inv_rms` F32 `[rows, groups]`, `mixed` `[rows, h]`. Row `m` of `mixed`
/// computes what the single-row kernel computes on row `m` (bit-identical up
/// to the compiler's fast-math scheduling of the unrolled body; the tests
/// bound the residual mismatch to single bf16 ulps in ~1e-5 of the elements).
#[allow(clippy::too_many_arguments)]
pub fn hc_read_up_mix_q8_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    up: &QuantWeights,
    act: &Tensor,
    hyper: &Tensor,
    w: &Tensor,
    inv_rms: &Tensor,
    mixed: &Tensor,
    h: usize,
    groups: usize,
    w_bias: f32,
) -> Result<()> {
    ensure!(
        hyper.shape().len() == 2,
        "hyper must be [rows, G*H], got {:?}",
        hyper.shape()
    );
    let rows = hyper.shape()[0];
    ensure!(
        (1..=HC_FUSED_MAX_ROWS).contains(&rows),
        "rows {rows} outside 1..={HC_FUSED_MAX_ROWS}"
    );
    ensure!(
        (1..=HC_MAX_G).contains(&groups),
        "streams {groups} outside 1..={HC_MAX_G}"
    );
    #[cfg(target_os = "linux")]
    if rows == 1
        && groups == 4
        && ctx.shader_int8()
        && hc_r4w_enabled()
        && act.numel() == 256
        && up.group_size == 64
        && hc_read_up_mix_fast_supported(up, act, h, groups, 1)
        && up.scales.binding().1.is_multiple_of(4)
        && up.biases.binding().1.is_multiple_of(4)
    {
        return dispatch_up_mix_fast_named(
            ctx,
            pass,
            "hc_up_mix_fast_q8_g4_m1_r4w_i8",
            up,
            act,
            hyper,
            w,
            inv_rms,
            mixed,
            h,
            1,
            w_bias,
        );
    }
    let scales_aligned = up.scales.binding().1.is_multiple_of(4)
        && up.biases.binding().1.is_multiple_of(4);
    let name = up_mix_shape_kernel(
        ctx,
        HC_UP_MIX_ROWS_FNS[groups - 1][rows - 1],
        groups,
        act.numel() / rows,
        up.group_size,
        scales_aligned,
    );
    dispatch_read_up_mix(
        ctx, pass, name, up, act, hyper, w, inv_rms, mixed, h, groups, rows, false,
        w_bias,
    )
}

/// Validate the fixed weight layout before enabling wide affine verification.
#[cfg(target_os = "linux")]
pub(crate) fn wide_up_weight_supported(up: &QuantWeights, h: usize) -> bool {
    up.bits == 8
        && check_quant(up).is_ok()
        && h.checked_mul(4) == Some(up.out_features())
        && up.in_features() > 0
        && up.in_features().is_multiple_of(64)
        && up.group_size >= 16
        && up.group_size.is_power_of_two()
}

/// Whether [`hc_read_up_mix_fast_q8_g4`] can run this batched read-gate up +
/// mix (`G == 4`, `1 <= rows <= 8`, Q8 `up`, `R > 0`, `R % 64 == 0`,
/// `GS >= 16` power of two, 4-byte aligned `act`).
#[cfg(target_os = "linux")]
pub fn hc_read_up_mix_fast_supported(
    up: &QuantWeights,
    act: &Tensor,
    h: usize,
    groups: usize,
    rows: usize,
) -> bool {
    groups == 4
        && (1..=8).contains(&rows)
        && h > 0
        && h.checked_add(8).is_some_and(|v| u32::try_from(v).is_ok())
        && u32::try_from(up.in_features()).is_ok()
        && u32::try_from(up.group_size).is_ok()
        && wide_up_weight_supported(up, h)
        && rows.checked_mul(up.out_features()).is_some()
        && rows.checked_mul(up.in_features()).is_some()
        && act.binding().1.is_multiple_of(4)
}

/// Zero-shared-memory, zero-barrier Q8 up-projection + read-gate mix for
/// `G == 4` and `1 <= rows <= 8` precomputed activation rows (`out.act`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn hc_read_up_mix_fast_q8_g4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    up: &QuantWeights,
    act: &Tensor,
    hyper: &Tensor,
    w: &Tensor,
    inv_rms: &Tensor,
    mixed: &Tensor,
    h: usize,
    rows: usize,
    w_bias: f32,
) -> Result<()> {
    let r4w_i8 = up.in_features() == 256
        && up.group_size == 64
        && ctx.shader_int8()
        && (rows != 1 || hc_r4w_enabled())
        && up.scales.binding().1.is_multiple_of(4)
        && up.biases.binding().1.is_multiple_of(4);
    let name = match (rows, r4w_i8) {
        (1, true) => "hc_up_mix_fast_q8_g4_m1_r4w_i8",
        (2, true) => "hc_up_mix_fast_q8_g4_m2_r4w_i8",
        (3, true) => "hc_up_mix_fast_q8_g4_m3_r4w_i8",
        (4, true) => "hc_up_mix_fast_q8_g4_m4_r4w_i8",
        (5, true) => "hc_up_mix_fast_q8_g4_m5_r4w_i8",
        (6, true) => "hc_up_mix_fast_q8_g4_m6_r4w_i8",
        (7, true) => "hc_up_mix_fast_q8_g4_m7_r4w_i8",
        (8, true) => "hc_up_mix_fast_q8_g4_m8_r4w_i8",
        (1, false) => "hc_up_mix_fast_q8_g4_m1",
        (2, false) => "hc_up_mix_fast_q8_g4_m2",
        (3, false) => "hc_up_mix_fast_q8_g4_m3",
        (4, false) => "hc_up_mix_fast_q8_g4_m4",
        (5, false) => "hc_up_mix_fast_q8_g4_m5",
        (6, false) => "hc_up_mix_fast_q8_g4_m6",
        (7, false) => "hc_up_mix_fast_q8_g4_m7",
        (8, false) => "hc_up_mix_fast_q8_g4_m8",
        _ => {
            anyhow::bail!("hc_read_up_mix_fast_q8_g4 unsupported for rows={rows} h={h}")
        }
    };
    dispatch_up_mix_fast_named(
        ctx, pass, name, up, act, hyper, w, inv_rms, mixed, h, rows, w_bias,
    )
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn dispatch_up_mix_fast_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    up: &QuantWeights,
    act: &Tensor,
    hyper: &Tensor,
    w: &Tensor,
    inv_rms: &Tensor,
    mixed: &Tensor,
    h: usize,
    rows: usize,
    w_bias: f32,
) -> Result<()> {
    use anyhow::Context as _;

    let groups = 4usize;
    ensure!(
        hc_read_up_mix_fast_supported(up, act, h, groups, rows),
        "hc_read_up_mix_fast_q8_g4 unsupported for rows={rows} h={h}"
    );
    let r = up.in_features();
    let h_u32 = u32::try_from(h).context("h exceeds u32")?;
    let r_u32 = u32::try_from(r).context("r exceeds u32")?;
    let gs_u32 = u32::try_from(up.group_size).context("group_size exceeds u32")?;
    let k_wide = groups.checked_mul(h).context("k_wide overflow")?;
    let act_elems = rows.checked_mul(r).context("act element count overflow")?;
    let hyper_elems =
        rows.checked_mul(k_wide).context("hyper element count overflow")?;
    let inv_elems =
        rows.checked_mul(groups).context("inv_rms element count overflow")?;
    let mixed_elems = rows.checked_mul(h).context("mixed element count overflow")?;
    check_hc_q8(up, k_wide, r, "read-gate up weight")?;
    ensure!(
        act.numel() == act_elems && act.dtype() == DType::BF16,
        "up activation must be BF16 [{rows}, {r}]"
    );
    ensure!(
        hyper.numel() == hyper_elems && hyper.dtype() == DType::BF16,
        "hyper must be BF16 [{rows}, {k_wide}]"
    );
    ensure!(
        w.numel() == k_wide && w.dtype() == DType::BF16,
        "norm weight must be BF16 [{k_wide}]"
    );
    ensure!(
        inv_rms.numel() == inv_elems && inv_rms.dtype() == DType::F32,
        "inv_rms must be F32 [{rows}, {groups}]"
    );
    ensure!(
        mixed.numel() == mixed_elems && mixed.dtype() == DType::BF16,
        "mixed must be BF16 [{rows}, {h}]"
    );
    crate::kernels::ensure_disjoint_quant(up, mixed, "hc fast up weight/output")?;
    crate::kernels::ensure_disjoint(act, mixed, "hc fast up act/output")?;
    crate::kernels::ensure_disjoint(hyper, mixed, "hc fast up hyper/output")?;
    crate::kernels::ensure_disjoint(w, mixed, "hc fast up norm/output")?;
    crate::kernels::ensure_disjoint(inv_rms, mixed, "hc fast up inv_rms/output")?;

    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let sgs_per_tg = 4usize;
    let cols_per_tg = 2 * sgs_per_tg;
    pass.dispatch_at(
        &pipeline,
        &[
            up.codes.binding(),
            up.scales.binding(),
            up.biases.binding(),
            act.binding(),
            hyper.binding(),
            w.binding(),
            inv_rms.binding(),
            mixed.binding(),
        ],
        &[
            &h_u32.to_ne_bytes(),
            &r_u32.to_ne_bytes(),
            &gs_u32.to_ne_bytes(),
            &w_bias.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(cols_per_tg), 1, 1),
            threadgroup: (32 * sgs_per_tg, 1, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/hc.rs"]
mod tests;
