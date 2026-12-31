//! Mamba-2 mixer kernels (`mamba2.comp`) for Nemotron-H: the causal conv of
//! the input projection's xBC columns, the selective scan, the gated group
//! RMSNorm, and the sigmoid top-k router of its MoE layers. Each wrapper
//! checks shapes and dtypes before binding; the arithmetic and its order are
//! described in the shader and mirrored by `tests/support/cpu_ref.rs`.

use anyhow::{Result, ensure};

use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// The most conv taps `mamba2_conv` keeps in registers.
pub const MAX_CONV_KERNEL: usize = 8;
/// The widest state row `mamba2_scan` keeps in registers (8 per lane).
pub const MAX_STATE: usize = 256;
/// The most experts `sigmoid_router_topk` scores in shared memory.
pub const MAX_ROUTER_EXPERTS: usize = 512;

/// Rows up to which [`conv`] walks the rows in one pass (decode, verify)
/// instead of a thread per row and a second pass for the window.
const CONV_SERIAL_MAX_ROWS: usize = 16;

fn use_serial_conv(m: usize) -> bool {
    m <= CONV_SERIAL_MAX_ROWS
}

/// Causal depthwise conv + bias + SiLU over `channels` columns starting at
/// column `off` of the `[m, stride]` BF16 projection, advancing the
/// `[channels, kernel - 1]` F32 window. Writes `[m, channels]` F32. Past
/// [`CONV_SERIAL_MAX_ROWS`] rows: one thread per (token, channel), then a
/// pass advancing the window (with a barrier of its own between the two).
#[allow(clippy::too_many_arguments)]
pub fn conv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    proj: &Tensor,
    stride: usize,
    off: usize,
    weight: &Tensor,
    bias: &Tensor,
    window: &Tensor,
    out: &Tensor,
    m: usize,
    channels: usize,
    kernel: usize,
) -> Result<()> {
    ensure!(
        (2..=MAX_CONV_KERNEL).contains(&kernel),
        "mamba2 conv of {kernel} taps (2..={MAX_CONV_KERNEL})"
    );
    ensure!(m > 0 && channels > 0 && off + channels <= stride, "mamba2 conv geometry");
    ensure!(
        proj.dtype() == DType::BF16 && proj.numel() >= m * stride,
        "mamba2 conv input"
    );
    ensure!(
        weight.dtype() == DType::F32 && weight.numel() >= channels * kernel,
        "mamba2 conv weight"
    );
    ensure!(bias.dtype() == DType::F32 && bias.numel() >= channels, "mamba2 conv bias");
    ensure!(
        window.dtype() == DType::F32 && window.numel() >= channels * (kernel - 1),
        "mamba2 conv window"
    );
    ensure!(
        out.dtype() == DType::F32 && out.numel() >= m * channels,
        "mamba2 conv output"
    );
    let bindings = [
        proj.binding(),
        weight.binding(),
        bias.binding(),
        window.binding(),
        out.binding(),
    ];
    let params = [
        u32_bytes(m),
        u32_bytes(channels),
        u32_bytes(stride),
        u32_bytes(off),
        u32_bytes(kernel),
    ];
    let params: Vec<&[u8]> = params.iter().map(|p| p.as_slice()).collect();
    if use_serial_conv(m) {
        let serial = ctx.pipeline("mamba2_conv_serial", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &serial,
            &bindings,
            &params,
            Grid::Threads {
                grid: (channels, 1, 1),
                threadgroup: (256.min(channels), 1, 1),
            },
        );
    }
    let pipeline = ctx.pipeline("mamba2_conv", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &params,
        Grid::Threads {
            grid: (channels, m, 1),
            threadgroup: (256.min(channels), 1, 1),
        },
    )?;
    // The conv reads the old window.
    pass.memory_barrier()?;
    let advance = ctx.pipeline("mamba2_conv_window", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &advance,
        &bindings,
        &params,
        Grid::Threads {
            grid: (channels, 1, 1),
            threadgroup: (256.min(channels), 1, 1),
        },
    )
}

/// The geometry of one Mamba-2 layer.
#[derive(Clone, Copy, Debug)]
pub struct ScanDims {
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
    pub state: usize,
}

impl ScanDims {
    /// `heads * head_dim`, the x / z / y width.
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The conv channels: x, B and C.
    pub fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }

    /// A staged workgroup must fit a whole tile within one head and its
    /// register file holds at most 128 state entries per row.
    fn can_stage(&self) -> bool {
        self.head_dim.is_multiple_of(32) && self.state <= 128
    }

    /// Whether `mamba2_scan` takes this geometry.
    pub fn supported(&self) -> bool {
        self.heads > 0
            && self.head_dim > 0
            && self.groups > 0
            && self.heads.is_multiple_of(self.groups)
            && self.state > 0
            && self.state.is_multiple_of(32)
            && self.state <= MAX_STATE
    }
}

/// The selective scan over `m` tokens: reads x/B/C from the `[m, conv_dim]`
/// F32 conv output and the raw dt from column `dt_off` of the `[m, stride]`
/// BF16 projection, advances the `[heads, head_dim, state]` F32 state and
/// writes `y` `[m, heads * head_dim]` F32 (with the `D` skip term).
#[allow(clippy::too_many_arguments)]
pub fn scan(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dims: ScanDims,
    xbc: &Tensor,
    proj: &Tensor,
    stride: usize,
    dt_off: usize,
    a: &Tensor,
    d: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(dims.supported(), "mamba2 scan geometry {dims:?}");
    let ScanDims { heads, head_dim, groups, state: n } = dims;
    let cx = dims.conv_dim();
    ensure!(m > 0 && dt_off + heads <= stride, "mamba2 scan dt columns");
    ensure!(xbc.dtype() == DType::F32 && xbc.numel() >= m * cx, "mamba2 scan xbc");
    ensure!(
        proj.dtype() == DType::BF16 && proj.numel() >= m * stride,
        "mamba2 scan dt"
    );
    for (t, what) in [(a, "A"), (d, "D"), (dt_bias, "dt_bias")] {
        ensure!(t.dtype() == DType::F32 && t.numel() >= heads, "mamba2 scan {what}");
    }
    ensure!(
        state.dtype() == DType::F32 && state.numel() >= heads * head_dim * n,
        "mamba2 scan state"
    );
    ensure!(y.dtype() == DType::F32 && y.numel() >= m * dims.inner(), "mamba2 scan y");
    // Thirty-two rows of one head a workgroup share their dt, B and C, which
    // the staged kernel loads once a block of tokens (`LILY_MAMBA2_STAGED=0`:
    // the unstaged one, A/B).
    static STAGED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let staged = dims.can_stage()
        && *STAGED.get_or_init(|| {
            crate::kernels::linear::env_flag_default_on("LILY_MAMBA2_STAGED")
        });
    let name = if staged { "mamba2_scan_staged" } else { "mamba2_scan" };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            xbc.binding(),
            proj.binding(),
            a.binding(),
            d.binding(),
            dt_bias.binding(),
            state.binding(),
            y.binding(),
        ],
        &[
            &u32_bytes(m),
            &u32_bytes(heads),
            &u32_bytes(head_dim),
            &u32_bytes(groups),
            &u32_bytes(n),
            &u32_bytes(cx),
            &u32_bytes(stride),
            &u32_bytes(dt_off),
        ],
        if staged {
            Grid::Threadgroups {
                groups: (dims.inner() / 32, 1, 1),
                threadgroup: (128, 1, 1),
            }
        } else {
            Grid::Threadgroups {
                groups: (dims.inner().div_ceil(8), 1, 1),
                threadgroup: (256, 1, 1),
            }
        },
    )?;
    if staged {
        crate::kernels::trace_speech_route("staged");
    }
    Ok(())
}

/// `out = bf16(w * v * rsqrt(mean_group(v^2) + eps))` with `v = y * silu(z)`,
/// groups of `group_size` channels; `z` is the first `inner` columns of the
/// `[m, stride]` BF16 projection.
#[allow(clippy::too_many_arguments)]
pub fn gated_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    y: &Tensor,
    proj: &Tensor,
    stride: usize,
    weight: &Tensor,
    out: &Tensor,
    m: usize,
    inner: usize,
    group_size: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        m > 0 && group_size > 0 && inner.is_multiple_of(group_size) && inner <= stride,
        "mamba2 gated norm geometry"
    );
    ensure!(y.dtype() == DType::F32 && y.numel() >= m * inner, "mamba2 gated norm y");
    ensure!(
        proj.dtype() == DType::BF16 && proj.numel() >= m * stride,
        "mamba2 gated norm z"
    );
    ensure!(
        weight.dtype() == DType::F32 && weight.numel() >= inner,
        "mamba2 gated norm weight"
    );
    ensure!(
        out.dtype() == DType::BF16 && out.numel() >= m * inner,
        "mamba2 gated norm out"
    );
    let pipeline = ctx.pipeline("mamba2_gated_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[y.binding(), proj.binding(), weight.binding(), out.binding()],
        &[
            &u32_bytes(inner),
            &u32_bytes(group_size),
            &u32_bytes(stride),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups {
            groups: (m * (inner / group_size), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Sigmoid top-k routing with a selection bias (`sigmoid_router_topk`):
/// writes the chosen expert ids `[m, k]` (U32) and their weights `[m, k]`
/// (F32, renormalized when `norm`, times `scale`).
#[allow(clippy::too_many_arguments)]
pub fn sigmoid_router_topk(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    bias: &Tensor,
    idx: &Tensor,
    weights: &Tensor,
    m: usize,
    experts: usize,
    k: usize,
    norm: bool,
    scale: f32,
) -> Result<()> {
    ensure!(
        experts > 0
            && experts <= MAX_ROUTER_EXPERTS
            && (1..=32).contains(&k)
            && k <= experts,
        "sigmoid router of {experts} experts, top {k}"
    );
    ensure!(
        logits.dtype() == DType::F32 && logits.numel() >= m * experts,
        "router logits"
    );
    ensure!(bias.dtype() == DType::F32 && bias.numel() >= experts, "router bias");
    ensure!(idx.dtype() == DType::U32 && idx.numel() >= m * k, "router ids");
    ensure!(
        weights.dtype() == DType::F32 && weights.numel() >= m * k,
        "router weights"
    );
    let pipeline = ctx.pipeline("sigmoid_router_topk", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), bias.binding(), idx.binding(), weights.binding()],
        &[
            &u32_bytes(experts),
            &u32_bytes(k),
            &u32_bytes(usize::from(norm)),
            &f32_bytes(scale),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (32, 1, 1) },
    )
}

/// Host reference of [`sigmoid_router_topk`] for one row: the chosen ids in
/// descending biased score (ties to the lower id) and their weights.
pub fn sigmoid_route_host(
    logits: &[f32],
    bias: &[f32],
    k: usize,
    norm: bool,
    scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let score: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
    let mut choice: Vec<f32> = score.iter().zip(bias).map(|(&s, &b)| s + b).collect();
    let mut idx = Vec::with_capacity(k);
    let mut w = Vec::with_capacity(k);
    for _ in 0..k.min(score.len()) {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (e, &c) in choice.iter().enumerate() {
            if c > bv {
                bv = c;
                best = e;
            }
        }
        choice[best] = f32::NEG_INFINITY;
        idx.push(best as u32);
        w.push(score[best]);
    }
    let sum: f32 = w.iter().sum();
    let inv = if norm { 1.0 / (sum + 1e-20) } else { 1.0 };
    for x in &mut w {
        *x = *x * inv * scale;
    }
    (idx, w)
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/mamba2.rs"]
mod tests;
