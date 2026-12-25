//! GPU-resident sparse-MoE routing, expert projection, and combine kernels.

use anyhow::{Result, bail, ensure};

use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

const SOURCE: &str = "";

/// Router limits compiled into moe.metal.
const MAX_E: usize = 1024;
const MAX_K: usize = 16;
/// Experts the router top-k kernels select at most (`MOE_ROUTER_MAX_K`):
/// above `MAX_K` only for the prediction log's wider selection.
pub const ROUTER_MAX_K: usize = 32;

/// Softmax top-k routing from F32 logits; ties choose the lowest expert id.
pub fn moe_router_topk(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    renorm: bool,
) -> Result<()> {
    let e = logits.numel();
    let k = indices.numel();
    ensure!(
        e <= MAX_E && logits.dtype() == DType::F32,
        "logits must be F32 [<= {MAX_E}]"
    );
    ensure!(
        k <= ROUTER_MAX_K && k <= e && indices.dtype() == DType::U32,
        "indices must be U32 [<= {ROUTER_MAX_K}]"
    );
    ensure!(
        scores.numel() == k && scores.dtype() == DType::F32,
        "scores must be F32 [k]"
    );
    let pipeline = ctx.pipeline(router_kernel(e, false)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), indices.binding(), scores.binding()],
        &[&u32_bytes(e), &u32_bytes(k), &u32_bytes(renorm as usize)],
        Grid::Threadgroups {
            groups: (1, 1, 1),
            threadgroup: (router_threadgroup(e, renorm), 1, 1),
        },
    )
}

/// Fused decode router top-k (E <= 256) + shared-expert `silu(gate) * up -> act`
/// in a single 256-thread workgroup (subgroup 0 selects experts while subgroups
/// 1..7 compute `silu_mul_bf16` in parallel). Returns `Ok(true)` if dispatched.
#[allow(clippy::too_many_arguments)]
pub fn moe_router_topk_silu_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    gate: &Tensor,
    up: &Tensor,
    act: &Tensor,
    renorm: bool,
) -> Result<bool> {
    #[cfg(target_os = "linux")]
    {
        let e = logits.numel();
        let k = indices.numel();
        let n = act.numel();
        if e <= 256
            && k <= ROUTER_MAX_K
            && k <= e
            && n > 0
            && logits.dtype() == DType::F32
            && indices.dtype() == DType::U32
            && scores.dtype() == DType::F32
            && gate.dtype() == DType::BF16
            && up.dtype() == DType::BF16
            && act.dtype() == DType::BF16
            && gate.numel() == n
            && up.numel() == n
            && ctx.max_workgroup_invocations() >= 256
        {
            let pipeline =
                ctx.pipeline("moe_router_topk_e8_silu", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[
                    logits.binding(),
                    indices.binding(),
                    scores.binding(),
                    gate.binding(),
                    up.binding(),
                    act.binding(),
                ],
                &[
                    &u32_bytes(e),
                    &u32_bytes(k),
                    &u32_bytes(renorm as usize),
                    &u32_bytes(n),
                ],
                Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
            )?;
            return Ok(true);
        }
        Ok(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, logits, indices, scores, gate, up, act, renorm);
        Ok(false)
    }
}

/// Fused multi-row router top-k (E <= 256) + shared-expert `silu(gate) * up -> act`
/// in one `(m, 1, 1)` x `256` dispatch. Returns `Ok(true)` if dispatched.
#[allow(clippy::too_many_arguments)]
pub fn moe_router_topk_rows_silu_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    gate: &Tensor,
    up: &Tensor,
    act: &Tensor,
    renorm: bool,
) -> Result<bool> {
    #[cfg(target_os = "linux")]
    {
        if logits.shape().len() != 2
            || gate.shape().len() != 2
            || up.shape().len() != 2
            || act.shape().len() != 2
        {
            return Ok(false);
        }
        let (m, e) = (logits.shape()[0], logits.shape()[1]);
        let k = indices.shape()[1];
        let n = act.shape()[1];
        if m > 0
            && e <= 256
            && k <= ROUTER_MAX_K
            && k <= e
            && n > 0
            && matches!(logits.dtype(), DType::BF16 | DType::F32)
            && indices.dtype() == DType::U32
            && scores.dtype() == DType::F32
            && gate.dtype() == DType::BF16
            && up.dtype() == DType::BF16
            && act.dtype() == DType::BF16
            && gate.shape() == [m, n]
            && up.shape() == [m, n]
            && ctx.max_workgroup_invocations() >= 256
        {
            let kernel = if logits.dtype() == DType::F32 {
                "moe_router_topk_e8_silu"
            } else {
                "moe_router_topk_rows_e8_silu"
            };
            let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[
                    logits.binding(),
                    indices.binding(),
                    scores.binding(),
                    gate.binding(),
                    up.binding(),
                    act.binding(),
                ],
                &[
                    &u32_bytes(e),
                    &u32_bytes(k),
                    &u32_bytes(renorm as usize),
                    &u32_bytes(n),
                ],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
            )?;
            return Ok(true);
        }
        Ok(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ctx, pass, logits, indices, scores, gate, up, act, renorm);
        Ok(false)
    }
}

/// The router kernel instantiated for `e` logits: one simdgroup selects, each
/// lane holding `EPL` experts in registers (`E <= 32 * EPL`).
fn router_kernel(e: usize, rows: bool) -> Result<&'static str> {
    Ok(match (e.div_ceil(32), rows) {
        (0..=8, false) => "moe_router_topk_e8",
        (0..=8, true) => "moe_router_topk_rows_e8",
        (9..=16, false) => "moe_router_topk_e16",
        (9..=16, true) => "moe_router_topk_rows_e16",
        (17..=32, false) => "moe_router_topk_e32",
        (17..=32, true) => "moe_router_topk_rows_e32",
        _ => bail!("router top-k supports at most {MAX_E} logits (got {e})"),
    })
}

/// Threads per router threadgroup: the raw-logit (renorm) path is one
/// simdgroup; the full-softmax path keeps its strided reduction over up to
/// 256 threads (its probabilities depend on that reduction order).
fn router_threadgroup(e: usize, renorm: bool) -> usize {
    if renorm { 32 } else { e.clamp(32, 256).next_multiple_of(32) }
}

#[cfg(target_os = "linux")]
fn moe_m1_i8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LILY_QWEN4_MOE_M1_I8").ok().as_deref(),
            Some("0") | Some("false") | Some("no")
        )
    })
}

/// Subgroups per workgroup for `moe_gather_gemv_q{4,8}_gate_up_i8`
/// (`LILY_MOE_GU_SG`: `1`, `2`, `4`, or `8`; defaults to `4` on 80-core M5
/// Ultra for activation L1 reuse across 8 output rows/WG, and `1` otherwise).
#[cfg(target_os = "linux")]
fn moe_gu_sg(ctx: &MetalContext) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env =
        *ENV.get_or_init(|| match std::env::var("LILY_MOE_GU_SG").ok().as_deref() {
            Some("1") => Some(1),
            Some("2") => Some(2),
            Some("4") => Some(4),
            Some("8") => Some(8),
            _ => None,
        });
    let max_sg = (ctx.max_workgroup_invocations() as usize / 32).max(1);
    env.unwrap_or_else(|| if ctx.is_m5_ultra() { 4 } else { 1 }).min(max_sg)
}

/// Output rows per workgroup for `moe_gather_gemv_q{4,8}_down_combine_i8` and
/// `moe_gather_gemv_q8_down_combine_hc_inject_i8` (`LILY_MOE_DOWN_ROWS`:
/// `4`, `8`, or `16`; defaults to `8` on 80-core M5 Ultra to eliminate the
/// 1.6-wave tail at H=2048, and `16` otherwise).
#[cfg(target_os = "linux")]
fn moe_down_rows(ctx: &MetalContext) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        match std::env::var("LILY_MOE_DOWN_ROWS").ok().as_deref() {
            Some("4") => Some(4),
            Some("8") => Some(8),
            Some("16") => Some(16),
            _ => None,
        }
    });
    env.unwrap_or_else(|| if ctx.is_m5_ultra() { 8 } else { VULKAN_DOWN_ROWS })
}

/// Fused Q4 (or Q8 on Linux) gate/up gather GEMV with SwiGLU output.
#[allow(clippy::too_many_arguments)]
pub fn moe_gather_gemv_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QuantWeights,
    up: &QuantWeights,
    n_per_expert: usize,
    x: &Tensor,
    indices: &Tensor,
    y: &Tensor,
) -> Result<()> {
    let name = if cfg!(target_os = "linux") && gate.bits == 8 {
        if ctx.shader_int8() && moe_m1_i8_enabled() {
            "moe_gather_gemv_q8_gate_up_i8"
        } else {
            "moe_gather_gemv_q8_gate_up"
        }
    } else if cfg!(target_os = "linux") && ctx.shader_int8() && moe_m1_i8_enabled() {
        "moe_gather_gemv_q4_gate_up_i8"
    } else {
        "moe_gather_gemv_q4_gate_up"
    };
    moe_gather_gemv_gate_up_named(
        ctx,
        pass,
        name,
        gate,
        up,
        n_per_expert,
        x,
        indices,
        y,
    )
}

/// [`moe_gather_gemv_gate_up`] through the kernel `name` (timing variants
/// share the shipped kernel's bindings and grid).
#[allow(clippy::too_many_arguments)]
pub fn moe_gather_gemv_gate_up_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    gate: &QuantWeights,
    up: &QuantWeights,
    n_per_expert: usize,
    x: &Tensor,
    indices: &Tensor,
    y: &Tensor,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    ensure!(
        gate.bits == up.bits && matches!(gate.bits, 4 | 8),
        "expert gate/up fusion supports matching Q4 or Q8 weights (got {}/{})",
        gate.bits,
        up.bits
    );
    #[cfg(not(target_os = "linux"))]
    ensure!(gate.bits == 4 && up.bits == 4, "expert gate/up fusion is Q4 only");
    #[cfg(target_os = "linux")]
    ensure!(
        (gate.bits == 8) == name.contains("_q8_"),
        "kernel {name} does not match {}-bit expert weights",
        gate.bits
    );
    ensure!(
        (gate.out_features(), gate.in_features(), gate.group_size)
            == (up.out_features(), up.in_features(), up.group_size),
        "expert gate/up shapes or group sizes differ"
    );
    let (rows, k_in) = (gate.out_features(), gate.in_features());
    ensure!(rows.is_multiple_of(n_per_expert), "bad stacked expert rows");
    ensure!(
        k_in.is_multiple_of(gate.group_size) && gate.group_size.is_multiple_of(32),
        "in {k_in} / group size {} not block-packable",
        gate.group_size
    );
    ensure!(indices.dtype() == DType::U32, "indices must be U32");
    let slots = indices.numel();
    ensure!(x.numel() == k_in, "gate/up fusion expects one shared input vector");
    ensure!(
        y.numel() == slots * n_per_expert && y.dtype() == DType::BF16,
        "y must be BF16 [{slots}, {n_per_expert}]"
    );
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint_quant(gate, y, "moe gate weight/output")?;
        crate::kernels::ensure_disjoint_quant(up, y, "moe up weight/output")?;
        crate::kernels::ensure_disjoint(x, y, "moe input/output")?;
        crate::kernels::ensure_disjoint(indices, y, "moe indices/output")?;
    }
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let (rows_per_tg, tg_threads) = if cfg!(target_os = "linux")
        && matches!(
            name,
            "moe_gather_gemv_q8_gate_up_i8" | "moe_gather_gemv_q4_gate_up_i8"
        ) {
        #[cfg(target_os = "linux")]
        let sg = moe_gu_sg(ctx);
        #[cfg(not(target_os = "linux"))]
        let sg = 1;
        (2 * sg, 32 * sg)
    } else {
        (1, 32)
    };
    pass.dispatch_at(
        &pipeline,
        &[
            gate.codes.binding(),
            gate.scales.binding(),
            gate.biases.binding(),
            up.codes.binding(),
            up.scales.binding(),
            up.biases.binding(),
            x.binding(),
            indices.binding(),
            y.binding(),
        ],
        &[&u32_bytes(k_in), &u32_bytes(gate.group_size), &u32_bytes(n_per_expert)],
        Grid::Threadgroups {
            groups: (n_per_expert.div_ceil(rows_per_tg), slots, 1),
            threadgroup: (tg_threads, 1, 1),
        },
    )
}

/// Largest chunk row count the fused small-batch expert kernels hold per
/// union expert in registers.
pub const MOE_SMALLM_MAX_M: usize = 8;

/// Largest chunk row count routed through chunked [`moe_smallm_gate_up`] +
/// [`moe_smallm_down_combine`] on Linux when `LILY_MOE_SMALLM_M16` is enabled.
#[cfg(target_os = "linux")]
pub const MOE_SMALLM_M16_MAX_M: usize = 16;

/// Whether `gate`, `up`, `down`, and the layer shapes satisfy every
/// precondition of chunked [`moe_smallm_gate_up`] and
/// [`moe_smallm_down_combine`] on Linux (`m` in `9..=16`, sliced into chunks
/// of at most [`MOE_SMALLM_MAX_M`]).
#[cfg(target_os = "linux")]
pub fn moe_smallm_chunked_supported(
    gate: &QuantWeights,
    up: &QuantWeights,
    down: &QuantWeights,
    h: usize,
    inter: usize,
    m: usize,
    top_k: usize,
) -> bool {
    if !(MOE_SMALLM_MAX_M + 1..=MOE_SMALLM_M16_MAX_M).contains(&m)
        || h == 0
        || inter == 0
        || top_k == 0
        || top_k > MAX_K
        || MOE_SMALLM_MAX_M * top_k > MOE_SMALLM_MAX_S
    {
        return false;
    }
    if !matches!(gate.bits, 4 | 8) || up.bits != gate.bits || down.bits != gate.bits {
        return false;
    }
    if gate.group_size == 0 || down.group_size == 0 {
        return false;
    }
    if (up.out_features(), up.in_features(), up.group_size, up.bits)
        != (gate.out_features(), gate.in_features(), gate.group_size, gate.bits)
    {
        return false;
    }
    if gate.in_features() != h || down.in_features() != inter {
        return false;
    }
    if !gate.out_features().is_multiple_of(inter)
        || !down.out_features().is_multiple_of(h)
    {
        return false;
    }
    if !h.is_multiple_of(gate.group_size)
        || !gate.group_size.is_multiple_of(32)
        || !inter.is_multiple_of(down.group_size)
        || !down.group_size.is_multiple_of(32)
    {
        return false;
    }
    // View offsets for BF16 slices are off * h * 2, off * top_k * inter * 2,
    // and off * 2 (off is a multiple of MOE_SMALLM_MAX_M = 8, so off * 2 is
    // 16-aligned); even h and inter guarantee 4-byte alignment for every slice.
    let gate_r4 = if h > 512 { 1 } else { 8 };
    let down_r4 = if down.bits == 8 {
        if inter <= 1024 { 1 } else { 4 }
    } else if inter <= 512 {
        8
    } else if inter <= 1024 {
        1
    } else {
        4
    };
    inter.is_multiple_of(2 * gate_r4)
        && h.is_multiple_of(2 * down_r4)
        && h.is_multiple_of(2)
        && inter.is_multiple_of(2)
}

/// Executes `moe_smallm_gate_up` + `moe_smallm_down_combine` in chunks of at
/// most [`MOE_SMALLM_MAX_M`] rows (`m` in `9..=16` on Linux). All chunks'
/// `gate_up` dispatches are encoded before a single `level_barrier` so disjoint
/// slices of `ea` execute concurrently in one level (alongside the shared
/// expert's down projection in `prefill_moe`), followed by all chunks'
/// `down_combine` dispatches into disjoint slices of `out`.
///
/// Measured against `Grouped(T32Sg4)` at `E=512, h=2560, inter=768, top_k=10`
/// (2026-12-20): +7.5%–19.9% faster across `m = 9..=16` on M5 Max and
/// 3.39x–4.50x faster on M4, with bit-exact `m = 1` row invariance.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_smallm_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QuantWeights,
    up: &QuantWeights,
    down: &QuantWeights,
    h: usize,
    inter: usize,
    x: &Tensor,
    slots: &Tensor,
    scores: &Tensor,
    ea: &Tensor,
    shared_out: &Tensor,
    shared_gate: &Tensor,
    out: &Tensor,
    m: usize,
    top_k: usize,
) -> Result<()> {
    ensure!(
        moe_smallm_chunked_supported(gate, up, down, h, inter, m, top_k),
        "moe_smallm_chunked unsupported for m={m} h={h} inter={inter} top_k={top_k}"
    );
    let mut off = 0;
    while off < m {
        let chunk = (m - off).min(MOE_SMALLM_MAX_M);
        let x_c = x.view(off * h, &[chunk, h])?;
        let slots_c = slots.view(off * top_k, &[chunk, top_k])?;
        let ea_c = ea.view(off * top_k * inter, &[chunk * top_k, inter])?;
        moe_smallm_gate_up(ctx, pass, gate, up, inter, &x_c, &slots_c, &ea_c, top_k)?;
        off += chunk;
    }
    pass.level_barrier(&[ea, shared_out])?;
    let mut off = 0;
    while off < m {
        let chunk = (m - off).min(MOE_SMALLM_MAX_M);
        let ea_c = ea.view(off * top_k * inter, &[chunk * top_k, inter])?;
        let slots_c = slots.view(off * top_k, &[chunk, top_k])?;
        let scores_c = scores.view(off * top_k, &[chunk, top_k])?;
        let sh_out_c = shared_out.view(off * h, &[chunk, h])?;
        let sh_gate_c = shared_gate.view(off, &[chunk])?;
        let out_c = out.view(off * h, &[chunk, h])?;
        moe_smallm_down_combine(
            ctx, pass, down, h, &ea_c, &slots_c, &scores_c, &sh_out_c, &sh_gate_c,
            &out_c, top_k,
        )?;
        off += chunk;
    }
    Ok(())
}

/// Pair-list capacity compiled into moe.metal.
const MOE_SMALLM_MAX_S: usize = 256;

/// Pair-parallel simdgroups per column group of the fused down kernel
/// (`MOE_SMALLM_DOWN_PSG` in moe.metal).
const MOE_SMALLM_DOWN_PSG: usize = 4;

/// Shape checks shared by the small-batch expert kernels: Q4 (or Q8 on Linux)
/// stacked experts with block-packable groups, `S = m * top_k` routed pairs
/// with `m <= MOE_SMALLM_MAX_M`, and `n_per_expert` a multiple of the `2 * r4`
/// rows a threadgroup walks. Returns `(k_in, m, s)`.
fn check_smallm(
    w: &QuantWeights,
    n_per_expert: usize,
    indices: &Tensor,
    top_k: usize,
    r4: usize,
) -> Result<(usize, usize, usize)> {
    let (rows, k_in) = (w.out_features(), w.in_features());
    #[cfg(target_os = "linux")]
    ensure!(
        matches!(w.bits, 4 | 8),
        "small-m expert kernels are 4-bit or 8-bit only (got {})",
        w.bits
    );
    #[cfg(not(target_os = "linux"))]
    ensure!(w.bits == 4, "small-m expert kernels are 4-bit only");
    ensure!(
        rows.is_multiple_of(n_per_expert),
        "stacked rows {rows} not a multiple of per-expert rows {n_per_expert}"
    );
    // Each 32-element block must stay within one scale group.
    ensure!(
        k_in.is_multiple_of(w.group_size) && w.group_size.is_multiple_of(32),
        "in {k_in} / group size {} not block-packable",
        w.group_size
    );
    ensure!(top_k > 0 && top_k <= MAX_K, "top_k {top_k} out of 1..={MAX_K}");
    ensure!(indices.dtype() == DType::U32, "indices must be U32 [m, top_k]");
    let s = indices.numel();
    ensure!(s.is_multiple_of(top_k) && s > 0, "pair count {s} not m * {top_k}");
    ensure!(
        s <= MOE_SMALLM_MAX_S,
        "pair count {s} exceeds the staged pair-list capacity"
    );
    let m = s / top_k;
    ensure!(
        m <= MOE_SMALLM_MAX_M,
        "small-m expert kernels hold at most {MOE_SMALLM_MAX_M} rows per expert \
         in registers (got m={m})"
    );
    ensure!(
        n_per_expert.is_multiple_of(2 * r4),
        "small-m N per expert {n_per_expert} must be a multiple of {}",
        2 * r4
    );
    Ok((k_in, m, s))
}

/// The usual Vulkan row walk saves registers by indexing the entire
/// stack with a 32-bit byte offset. Large expert caches need the variant
/// that rebases each pointer at the selected expert's row instead.
fn large_stack(w: &QuantWeights) -> bool {
    [&w.codes, &w.scales, &w.biases].iter().any(|t| t.byte_len() > u32::MAX as usize)
}

/// Fused small-batch gate + up + SwiGLU over the union of the routed experts:
/// `y[pair, :] = silu(gate_e . x[row]) * (up_e . x[row])` for every routed
/// `(row, k)` pair with `e = indices[row, k]`, `x` `[m, K]`, `y` BF16
/// `[S, N]`. Each union expert's weights are streamed once and applied to
/// all its rows; the grid is `(N / rows, S)` (duplicate pairs exit), so it
/// encodes before the routing is known. Matches `silu_mul_bf16` of the two
/// expert-major GEMVs bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn moe_smallm_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QuantWeights,
    up: &QuantWeights,
    n_per_expert: usize,
    x: &Tensor,
    indices: &Tensor,
    y: &Tensor,
    top_k: usize,
) -> Result<()> {
    ensure!(
        (up.out_features(), up.in_features(), up.group_size, up.bits)
            == (gate.out_features(), gate.in_features(), gate.group_size, gate.bits),
        "expert gate/up shapes, group sizes or bit widths differ"
    );
    let k_in = gate.in_features();
    let m = indices.numel() / top_k.max(1);
    let q8 = cfg!(target_os = "linux") && gate.bits == 8;
    // Rows per simdgroup: 8 on the wide walk (K <= 512), else 4 for the
    // m <= 4 tier and 2 for the 8-row tier (64 accumulators per lane at 4
    // rows changed the compiler's f32 scheduling against the reference).
    let (name, r4) = match (q8, m <= 4, k_in <= 512) {
        (true, true, false) => ("moe_smallm_q8_gate_up_r4", 4),
        (true, true, true) => ("moe_smallm_q8_gate_up_r4_w", 8),
        (true, false, false) => ("moe_smallm_q8_gate_up_r8", 2),
        (true, false, true) => ("moe_smallm_q8_gate_up_r8_w", 8),
        (false, true, false) => ("moe_smallm_q4_gate_up_r4", 4),
        (false, true, true) => ("moe_smallm_q4_gate_up_r4_w", 8),
        (false, false, false) => ("moe_smallm_q4_gate_up_r8", 2),
        (false, false, true) => ("moe_smallm_q4_gate_up_r8_w", 8),
    };
    // On Vulkan the K > 512 tiers are one kernel that walks two rows per
    // threadgroup of one simdgroup (four rows with shaderInt8, two per
    // half-subgroup sharing activations), each pair's threadgroups its own
    // expert (no union: moe.comp says why).
    let (name, r4, threads, rows_per_tg) = if cfg!(target_os = "linux") && k_in > 512 {
        let i8 = q8 && ctx.shader_int8();
        // Both row tiers use the same pair-parallel walk on Vulkan.
        let name = if large_stack(gate) || large_stack(up) {
            if i8 {
                "moe_smallm_q8_gate_up_large_i8"
            } else if q8 {
                "moe_smallm_q8_gate_up_large"
            } else {
                "moe_smallm_q4_gate_up_large"
            }
        } else if i8 {
            if m <= 4 {
                "moe_smallm_q8_gate_up_r4_i8"
            } else {
                "moe_smallm_q8_gate_up_r8_i8"
            }
        } else {
            name
        };
        (name, 1, 32, if i8 { 4 } else { 2 })
    } else {
        (name, r4, 64, 2 * r4)
    };
    let (k_in, m, s) = check_smallm(gate, n_per_expert, indices, top_k, r4)?;
    ensure!(
        x.numel() == m * k_in && x.dtype() == DType::BF16,
        "x must be BF16 [{m}, {k_in}]"
    );
    ensure!(
        y.numel() == s * n_per_expert && y.dtype() == DType::BF16,
        "y must be BF16 [{s}, {n_per_expert}]"
    );
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint_quant(gate, y, "moe gate weight/output")?;
        crate::kernels::ensure_disjoint_quant(up, y, "moe up weight/output")?;
        crate::kernels::ensure_disjoint(x, y, "moe input/output")?;
        crate::kernels::ensure_disjoint(indices, y, "moe indices/output")?;
    }
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate.codes.binding(),
            gate.scales.binding(),
            gate.biases.binding(),
            up.codes.binding(),
            up.scales.binding(),
            up.biases.binding(),
            x.binding(),
            indices.binding(),
            y.binding(),
        ],
        &[
            &u32_bytes(k_in),
            &u32_bytes(gate.group_size),
            &u32_bytes(n_per_expert),
            &u32_bytes(s),
            &u32_bytes(top_k),
        ],
        Grid::Threadgroups {
            groups: (n_per_expert.div_ceil(rows_per_tg), s, 1),
            threadgroup: (threads, 1, 1),
        },
    )
}

/// Output columns a threadgroup of the Vulkan small-m down kernel walks
/// (`SMALLM_DOWN_ROWS` in moe.comp).
const VULKAN_SMALLM_DOWN_ROWS: usize = 8;

/// Fused small-batch down + combine + shared-expert add:
/// `out[row, :] = bf16(sum_k scores[row, k] * bf16(down_e . x[row, k])) +
/// sigmoid(shared_gate[row]) * shared_out[row, :]` with `e = indices[row,
/// k]`, `x` BF16 `[S, K]` (one activation row per routed pair), `scores` F32
/// `[m, top_k]`, `shared_out`/`out` BF16 `[m, H]`, `shared_gate` BF16 `[m]`.
/// One threadgroup per (column tile, row) walks the row's pairs; grid
/// `(H / rows, m)`. Matches the expert-major down GEMV followed by
/// `moe_combine_rows` and `moe_row_gate_add` bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn moe_smallm_down_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    h: usize,
    x: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    shared_out: &Tensor,
    shared_gate: &Tensor,
    out: &Tensor,
    top_k: usize,
) -> Result<()> {
    // On Vulkan the kernel of Metal's name takes 512 < K <= 1024 for Q4 (and
    // K <= 1024 for Q8, where one lane holds one 16-element block at K <= 512)
    // on a grid of its own: `VULKAN_SMALLM_DOWN_ROWS` columns per threadgroup,
    // one simdgroup per pair of the row.
    let q8 = cfg!(target_os = "linux") && w.bits == 8;
    let vulkan_rows = cfg!(target_os = "linux")
        && if q8 {
            w.in_features() <= 1024
        } else {
            (513..=1024).contains(&w.in_features())
        };
    let (name, r4) = if q8 {
        if !vulkan_rows {
            ("moe_smallm_q8_down_combine_l", 4)
        } else if ctx.shader_int8() {
            match (w.in_features() <= 512, large_stack(w)) {
                (true, true) => ("moe_smallm_q8_down_combine_large_k512_i8", 4),
                (true, false) => ("moe_smallm_q8_down_combine_k512_i8", 4),
                (false, true) => ("moe_smallm_q8_down_combine_large_i8", 4),
                (false, false) => ("moe_smallm_q8_down_combine_i8", 4),
            }
        } else if large_stack(w) {
            ("moe_smallm_q8_down_combine_large", 4)
        } else {
            ("moe_smallm_q8_down_combine", 4)
        }
    } else if w.in_features() <= 512 {
        ("moe_smallm_q4_down_combine_w", 8)
    } else if cfg!(target_os = "linux") && !vulkan_rows {
        ("moe_smallm_q4_down_combine_l", 4)
    } else if vulkan_rows && large_stack(w) {
        ("moe_smallm_q4_down_combine_large", 4)
    } else {
        ("moe_smallm_q4_down_combine", 4)
    };
    let (k_in, m, s) =
        check_smallm(w, h, indices, top_k, if vulkan_rows { 1 } else { r4 })?;
    ensure!(
        x.numel() == s * k_in && x.dtype() == DType::BF16,
        "x must be BF16 [{s}, {k_in}]"
    );
    ensure!(
        scores.numel() == s && scores.dtype() == DType::F32,
        "scores must be F32 [{m}, {top_k}]"
    );
    for (t, what) in [(shared_out, "shared_out"), (out, "out")] {
        ensure!(
            t.numel() == m * h && t.dtype() == DType::BF16,
            "{what} must be BF16 [{m}, {h}]"
        );
    }
    ensure!(
        shared_gate.numel() == m && shared_gate.dtype() == DType::BF16,
        "shared_gate must be BF16 [{m}]"
    );
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint_quant(w, out, "moe down weight/output")?;
        crate::kernels::ensure_disjoint(x, out, "moe input/output")?;
        crate::kernels::ensure_disjoint(indices, out, "moe indices/output")?;
        crate::kernels::ensure_disjoint(scores, out, "moe scores/output")?;
    }
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            indices.binding(),
            scores.binding(),
            shared_out.binding(),
            shared_gate.binding(),
            out.binding(),
        ],
        &[&u32_bytes(k_in), &u32_bytes(w.group_size), &u32_bytes(h), &u32_bytes(top_k)],
        if vulkan_rows {
            Grid::Threadgroups {
                groups: (h.div_ceil(VULKAN_SMALLM_DOWN_ROWS), m, 1),
                threadgroup: (32 * top_k, 1, 1),
            }
        } else {
            Grid::Threadgroups {
                groups: (h / (2 * r4), m, 1),
                threadgroup: (64 * MOE_SMALLM_DOWN_PSG, 1, 1),
            }
        },
    )
}

/// Whether [`moe_smallm_down_combine_hc_inject`] supports this down weight,
/// batch size `m`, and hyper-connection stream count (Vulkan Q4:
/// `513 <= K <= 1024`, `2 <= m <= 4`; Q8: `32 <= K <= 1024`, `2 <= m <= 8`,
/// `g > 0`).
#[cfg(target_os = "linux")]
pub fn moe_smallm_down_combine_hc_inject_supported(
    w: &QuantWeights,
    h: usize,
    m: usize,
    g: usize,
) -> bool {
    let shape_ok = g > 0
        && u32::try_from(g).is_ok()
        && u32::try_from(h).is_ok()
        && u32::try_from(w.group_size).is_ok()
        && m.checked_mul(g).and_then(|mg| mg.checked_mul(h)).is_some();
    let quant_ok = match w.bits {
        4 => (2..=4).contains(&m) && (513..=1024).contains(&w.in_features()),
        8 => {
            (2..=MOE_SMALLM_MAX_M).contains(&m)
                && (32..=1024).contains(&w.in_features())
                && w.group_size > 0
                && w.group_size.is_multiple_of(32)
                && w.in_features().is_multiple_of(w.group_size)
        }
        _ => false,
    };
    shape_ok && quant_ok
}

/// Fused small-M MoE down projection + combine + gated shared add +
/// `hc_inject_bf16` epilogue, bit-identical to [`moe_smallm_down_combine`]
/// followed by `hc_inject_bf16`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_smallm_down_combine_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    h: usize,
    x: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    shared_out: &Tensor,
    shared_gate: &Tensor,
    hyper: &Tensor,
    inj: &Tensor,
    g: usize,
    top_k: usize,
) -> Result<()> {
    use anyhow::Context as _;

    let (k_in, m, s) = check_smallm(w, h, indices, top_k, 1)?;
    ensure!(
        moe_smallm_down_combine_hc_inject_supported(w, h, m, g),
        "moe_smallm_down_combine_hc_inject unsupported for m={m} g={g}"
    );
    let k_u32 = u32::try_from(k_in).context("k_in exceeds u32")?;
    let gs_u32 = u32::try_from(w.group_size).context("group_size exceeds u32")?;
    let h_u32 = u32::try_from(h).context("h exceeds u32")?;
    let top_k_u32 = u32::try_from(top_k).context("top_k exceeds u32")?;
    let g_u32 = u32::try_from(g).context("g exceeds u32")?;
    let x_elems = s.checked_mul(k_in).context("x element count overflow")?;
    let shared_elems = m.checked_mul(h).context("shared_out element count overflow")?;
    let inj_elems = m.checked_mul(g).context("inj element count overflow")?;
    let hyper_elems =
        inj_elems.checked_mul(h).context("hyper element count overflow")?;
    ensure!(
        x.numel() == x_elems && x.dtype() == DType::BF16,
        "x must be BF16 [{s}, {k_in}]"
    );
    ensure!(
        scores.numel() == s && scores.dtype() == DType::F32,
        "scores must be F32 [{m}, {top_k}]"
    );
    ensure!(
        shared_out.numel() == shared_elems && shared_out.dtype() == DType::BF16,
        "shared_out must be BF16 [{m}, {h}]"
    );
    ensure!(
        shared_gate.numel() == m && shared_gate.dtype() == DType::BF16,
        "shared_gate must be BF16 [{m}]"
    );
    ensure!(
        hyper.numel() == hyper_elems && hyper.dtype() == DType::BF16,
        "hyper must be BF16 [{m}, {g} * {h}]"
    );
    ensure!(
        inj.numel() == inj_elems && inj.dtype() == DType::BF16,
        "inj must be BF16 [{m}, {g}]"
    );
    crate::kernels::ensure_disjoint_quant(w, hyper, "moe down weight/hyper")?;
    crate::kernels::ensure_disjoint(x, hyper, "moe input/hyper")?;
    crate::kernels::ensure_disjoint(indices, hyper, "moe indices/hyper")?;
    crate::kernels::ensure_disjoint(scores, hyper, "moe scores/hyper")?;
    crate::kernels::ensure_disjoint(shared_out, hyper, "moe shared_out/hyper")?;
    crate::kernels::ensure_disjoint(shared_gate, hyper, "moe shared_gate/hyper")?;
    crate::kernels::ensure_disjoint(inj, hyper, "moe inj/hyper")?;
    let inv_g = 1.0f32 / g as f32;
    let name = match (w.bits, large_stack(w), ctx.shader_int8(), k_in <= 512) {
        (8, true, true, true) => "moe_smallm_q8_down_combine_hc_inject_large_k512_i8",
        (8, false, true, true) => "moe_smallm_q8_down_combine_hc_inject_k512_i8",
        (8, true, true, false) => "moe_smallm_q8_down_combine_hc_inject_large_i8",
        (8, false, true, false) => "moe_smallm_q8_down_combine_hc_inject_i8",
        (8, true, false, _) => "moe_smallm_q8_down_combine_hc_inject_large",
        (8, false, false, _) => "moe_smallm_q8_down_combine_hc_inject",
        (_, true, _, _) => "moe_smallm_q4_down_combine_hc_inject_large",
        (_, false, _, _) => "moe_smallm_q4_down_combine_hc_inject",
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            indices.binding(),
            scores.binding(),
            shared_out.binding(),
            shared_gate.binding(),
            hyper.binding(),
            inj.binding(),
        ],
        &[
            &k_u32.to_ne_bytes(),
            &gs_u32.to_ne_bytes(),
            &h_u32.to_ne_bytes(),
            &top_k_u32.to_ne_bytes(),
            &g_u32.to_ne_bytes(),
            &inv_g.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(VULKAN_SMALLM_DOWN_ROWS), m, 1),
            threadgroup: (32 * top_k, 1, 1),
        },
    )
}

/// Whether [`moe_gather_gemv_q8_down_combine_hc_inject`] can run this
/// single-token decode down weight (`shaderInt8`, affine Q8, `32 <= K <= 512`,
/// `slots <= MAX_K`, `g > 0`).
#[cfg(target_os = "linux")]
pub fn moe_gather_gemv_q8_down_combine_hc_inject_supported(
    ctx: &MetalContext,
    w: &QuantWeights,
    h: usize,
    x: &Tensor,
    slots: usize,
    g: usize,
) -> bool {
    let k_in = w.in_features();
    moe_m1_i8_enabled()
        && ctx.shader_int8()
        && w.mode() == crate::weights::QuantMode::Affine
        && w.bits == 8
        && h > 0
        && h.is_multiple_of(2)
        && w.out_features().is_multiple_of(h)
        && (32..=512).contains(&k_in)
        && w.group_size >= 32
        && w.group_size.is_multiple_of(32)
        && k_in.is_multiple_of(w.group_size)
        && w.group_size.is_power_of_two()
        && w.codes.binding().1.is_multiple_of(16)
        && x.binding().1.is_multiple_of(4)
        && slots <= MAX_K
        && g > 0
        && u32::try_from(k_in).is_ok()
        && u32::try_from(w.group_size).is_ok()
        && u32::try_from(h).is_ok()
        && u32::try_from(slots).is_ok()
        && u32::try_from(g).is_ok()
        && g.checked_mul(h).is_some()
}

/// Fused single-token decode Q8 MoE down + combine + gated shared add +
/// `hc_inject_bf16` epilogue (`moe_gather_gemv_q8_down_combine_hc_inject_i8`),
/// bit-identical to `moe_gather_gemv_down_combine` followed by `hc_inject_bf16`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn moe_gather_gemv_q8_down_combine_hc_inject(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    h: usize,
    x: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    shared: Option<(&Tensor, &Tensor)>,
    hyper: &Tensor,
    inj: &Tensor,
    g: usize,
) -> Result<()> {
    use anyhow::Context as _;

    let k_in = w.in_features();
    ensure!(indices.dtype() == DType::U32, "indices must be U32");
    let slots = indices.numel();
    ensure!(
        moe_gather_gemv_q8_down_combine_hc_inject_supported(ctx, w, h, x, slots, g),
        "moe_gather_gemv_q8_down_combine_hc_inject unsupported for k={k_in} h={h} slots={slots} g={g}"
    );
    let x_elems = slots.checked_mul(k_in).context("x element count overflow")?;
    let hyper_elems = g.checked_mul(h).context("hyper element count overflow")?;
    ensure!(scores.numel() == slots && scores.dtype() == DType::F32, "bad scores");
    ensure!(
        x.numel() == x_elems && x.dtype() == DType::BF16,
        "x must be BF16 [{slots}, {k_in}]"
    );
    ensure!(
        hyper.numel() == hyper_elems && hyper.dtype() == DType::BF16,
        "hyper must be BF16 [{g} * {h}]"
    );
    ensure!(inj.numel() == g && inj.dtype() == DType::BF16, "inj must be BF16 [{g}]");
    if let Some((shared_out, gate)) = shared {
        ensure!(
            shared_out.numel() == h && shared_out.dtype() == DType::BF16,
            "shared_out must be BF16 [{h}]"
        );
        ensure!(
            gate.numel() == 1 && gate.dtype() == DType::F32,
            "gate must be F32 [1]"
        );
    }
    let (shared_out, gate) = match shared {
        Some((shared_out, gate)) => (shared_out, gate),
        None => (x, scores),
    };
    crate::kernels::ensure_disjoint_quant(w, hyper, "moe down weight/hyper")?;
    crate::kernels::ensure_disjoint(x, hyper, "moe input/hyper")?;
    crate::kernels::ensure_disjoint(indices, hyper, "moe indices/hyper")?;
    crate::kernels::ensure_disjoint(scores, hyper, "moe scores/hyper")?;
    crate::kernels::ensure_disjoint(shared_out, hyper, "moe shared_out/hyper")?;
    crate::kernels::ensure_disjoint(gate, hyper, "moe gate/hyper")?;
    crate::kernels::ensure_disjoint(inj, hyper, "moe inj/hyper")?;
    let inv_g = 1.0f32 / g as f32;
    let k_u32 = u32::try_from(k_in).context("k_in exceeds u32")?;
    let gs_u32 = u32::try_from(w.group_size).context("group_size exceeds u32")?;
    let h_u32 = u32::try_from(h).context("h exceeds u32")?;
    let s_u32 = u32::try_from(slots).context("slots exceeds u32")?;
    let has_shared_u32 = u32::from(shared.is_some());
    let g_u32 = u32::try_from(g).context("g exceeds u32")?;
    let down_rows = moe_down_rows(ctx);
    let down_rows_u32 = u32::try_from(down_rows).context("down_rows exceeds u32")?;
    let pipeline = ctx.pipeline(
        "moe_gather_gemv_q8_down_combine_hc_inject_i8",
        SOURCE,
        MslVersion::V3_1,
    )?;
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            indices.binding(),
            scores.binding(),
            shared_out.binding(),
            gate.binding(),
            hyper.binding(),
            inj.binding(),
        ],
        &[
            &k_u32.to_ne_bytes(),
            &gs_u32.to_ne_bytes(),
            &h_u32.to_ne_bytes(),
            &s_u32.to_ne_bytes(),
            &has_shared_u32.to_ne_bytes(),
            &g_u32.to_ne_bytes(),
            &inv_g.to_ne_bytes(),
            &down_rows_u32.to_ne_bytes(),
        ],
        Grid::Threadgroups {
            groups: (h.div_ceil(down_rows), 1, 1),
            threadgroup: (32 * slots.max(1), 1, 1),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_gather_gemv_down_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    h: usize,
    x: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    shared: Option<(&Tensor, &Tensor)>,
    out: &Tensor,
) -> Result<()> {
    // On Vulkan the kernel of Metal's name takes K <= 1024 for Q4 and K <= 512
    // for Q8 (moe.comp / moe_q8.comp say why); Metal's kernel is `_sg4` there,
    // for the K past it.
    let name = match (cfg!(target_os = "linux"), w.bits, w.in_features()) {
        (true, 8, 513..) => "moe_gather_gemv_q8_down_combine_sg4",
        (true, 8, _) if ctx.shader_int8() && moe_m1_i8_enabled() => {
            "moe_gather_gemv_q8_down_combine_i8"
        }
        (true, 8, _) => "moe_gather_gemv_q8_down_combine",
        (true, _, 1025..) => "moe_gather_gemv_q4_down_combine_sg4",
        (true, _, _) if ctx.shader_int8() && moe_m1_i8_enabled() => {
            "moe_gather_gemv_q4_down_combine_i8"
        }
        _ => "moe_gather_gemv_q4_down_combine",
    };
    moe_gather_gemv_down_combine_named(
        ctx, pass, name, w, h, x, indices, scores, shared, out,
    )
}

/// [`moe_gather_gemv_down_combine`] through the kernel `name` (timing
/// variants share the shipped kernel's bindings and grid).
#[allow(clippy::too_many_arguments)]
pub fn moe_gather_gemv_down_combine_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    w: &QuantWeights,
    h: usize,
    x: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    shared: Option<(&Tensor, &Tensor)>,
    out: &Tensor,
) -> Result<()> {
    let k_in = w.in_features();
    #[cfg(target_os = "linux")]
    ensure!(
        matches!(w.bits, 4 | 8),
        "fused down/combine requires Q4 or Q8 weights (got {})",
        w.bits
    );
    #[cfg(not(target_os = "linux"))]
    ensure!(w.bits == 4, "fused down/combine requires Q4 weights");
    #[cfg(target_os = "linux")]
    ensure!(
        (w.bits == 8) == name.contains("_q8_"),
        "kernel {name} does not match {}-bit expert weights",
        w.bits
    );
    ensure!(h.is_multiple_of(2), "fused down/combine requires even H");
    ensure!(indices.dtype() == DType::U32, "indices must be U32");
    let slots = indices.numel();
    ensure!(
        w.out_features().is_multiple_of(h),
        "stacked expert rows {} not divisible by H {h}",
        w.out_features()
    );
    ensure!(scores.numel() == slots && scores.dtype() == DType::F32, "bad scores");
    ensure!(x.numel() == slots * k_in, "x must be BF16 [{slots}, {k_in}]");
    ensure!(x.dtype() == DType::BF16, "x must be BF16");
    ensure!(out.numel() == h && out.dtype() == DType::BF16, "out must be BF16 [{h}]");
    ensure!(
        k_in.is_multiple_of(w.group_size) && w.group_size.is_multiple_of(32),
        "in {k_in} / group size {} not block-packable",
        w.group_size
    );
    let vulkan_rows = cfg!(target_os = "linux")
        && matches!(
            name,
            "moe_gather_gemv_q4_down_combine"
                | "moe_gather_gemv_q4_down_combine_i8"
                | "moe_gather_gemv_q8_down_combine"
                | "moe_gather_gemv_q8_down_combine_i8"
        );
    if vulkan_rows {
        let max_k = if w.bits == 8 { 512 } else { 1024 };
        ensure!(
            k_in <= max_k && slots <= MAX_K,
            "the Vulkan Q{} down gather takes K <= {max_k} and at most {MAX_K} slots \
             (got K={k_in}, {slots} slots)",
            w.bits
        );
    }
    if let Some((shared_out, gate)) = shared {
        ensure!(
            shared_out.numel() == h && shared_out.dtype() == DType::BF16,
            "shared_out must be BF16 [{h}]"
        );
        ensure!(
            gate.numel() == 1 && gate.dtype() == DType::F32,
            "gate must be F32 [1]"
        );
    }
    let (shared_out, gate) = match shared {
        Some((shared_out, gate)) => (shared_out, gate),
        None => (x, scores),
    };
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint_quant(w, out, "moe down weight/output")?;
        crate::kernels::ensure_disjoint(x, out, "moe input/output")?;
        crate::kernels::ensure_disjoint(indices, out, "moe indices/output")?;
        crate::kernels::ensure_disjoint(scores, out, "moe scores/output")?;
    }
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let is_i8_down = cfg!(target_os = "linux")
        && matches!(
            name,
            "moe_gather_gemv_q4_down_combine_i8" | "moe_gather_gemv_q8_down_combine_i8"
        );
    #[cfg(target_os = "linux")]
    let down_rows = if is_i8_down { moe_down_rows(ctx) } else { VULKAN_DOWN_ROWS };
    #[cfg(not(target_os = "linux"))]
    let down_rows = VULKAN_DOWN_ROWS;
    let p_k = u32_bytes(k_in);
    let p_gs = u32_bytes(w.group_size);
    let p_h = u32_bytes(h);
    let p_slots = u32_bytes(slots);
    let p_shared = u32_bytes(shared.is_some() as usize);
    let p_down_rows = u32_bytes(down_rows);
    let params_base: [&[u8]; 5] = [&p_k, &p_gs, &p_h, &p_slots, &p_shared];
    let params_i8: [&[u8]; 6] = [&p_k, &p_gs, &p_h, &p_slots, &p_shared, &p_down_rows];
    let params: &[&[u8]] = if is_i8_down { &params_i8 } else { &params_base };
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            indices.binding(),
            scores.binding(),
            shared_out.binding(),
            gate.binding(),
            out.binding(),
        ],
        params,
        if vulkan_rows {
            Grid::Threadgroups {
                groups: (h.div_ceil(down_rows), 1, 1),
                threadgroup: (32 * slots.max(1), 1, 1),
            }
        } else {
            down_combine_grid(name, h)
        },
    )
}

/// Output rows a threadgroup of the Vulkan down gather walks (`DOWN_ROWS` in
/// moe.comp), one simdgroup per routed slot.
const VULKAN_DOWN_ROWS: usize = 16;

/// The down gather's dispatch shape by kernel name: two rows per
/// threadgroup, four simdgroups on them for the shipped kernel (`_sg4` on
/// Vulkan) and one for the `_sg1` reference form.
fn down_combine_grid(name: &str, h: usize) -> Grid {
    let sgs = if name.ends_with("_sg1") { 1 } else { 4 };
    Grid::Threadgroups { groups: (h / 2, 1, 1), threadgroup: (32 * sgs, 1, 1) }
}

/// Routes each BF16 (or Vulkan F32) `[m, E]` row into indices and F32 scores.
pub fn moe_router_topk_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    indices: &Tensor,
    scores: &Tensor,
    renorm: bool,
) -> Result<()> {
    ensure!(logits.shape().len() == 2, "logits must be [m, E]");
    let (m, e) = (logits.shape()[0], logits.shape()[1]);
    let bf16 = logits.dtype() == DType::BF16;
    ensure!(
        e <= MAX_E
            && (bf16 || (cfg!(target_os = "linux") && logits.dtype() == DType::F32)),
        "unsupported router logits"
    );
    ensure!(
        indices.dtype() == DType::U32 && indices.numel().is_multiple_of(m),
        "indices must be U32 [m, k]"
    );
    let k = indices.numel() / m;
    ensure!(k <= ROUTER_MAX_K && k <= e, "k {k} out of range");
    ensure!(
        scores.numel() == m * k && scores.dtype() == DType::F32,
        "scores must be F32 [m, k]"
    );
    let pipeline = ctx.pipeline(router_kernel(e, bf16)?, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), indices.binding(), scores.binding()],
        &[&u32_bytes(e), &u32_bytes(k), &u32_bytes(renorm as usize)],
        Grid::Threadgroups {
            groups: (m, 1, 1),
            threadgroup: (router_threadgroup(e, renorm), 1, 1),
        },
    )
}

/// Zero-fills a U32 tensor (histogram/cursor reset).
pub fn fill_zero_u32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dst: &Tensor,
) -> Result<()> {
    ensure!(dst.dtype() == DType::U32, "fill_zero_u32 needs U32");
    let n = dst.numel();
    let pipeline = ctx.pipeline("fill_zero_u32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[dst.binding()],
        &[&u32_bytes(n)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (64, 1, 1) },
    )
}

/// Device buffers for the counting-sort pipeline (`moe_sort_slots`).
pub struct MoeSortBuffers<'a> {
    pub indices: &'a Tensor,
    pub counts: &'a Tensor,
    pub cursors: &'a Tensor,
    pub offsets: &'a Tensor,
    pub tile_offsets: &'a Tensor,
    pub ids_sorted: &'a Tensor,
    pub slot_of: &'a Tensor,
}

/// Sorts routes by expert; scratch must be zeroed and `tile_m` must match the
/// consuming grouped GEMM.
pub fn moe_sort_slots(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    b: &MoeSortBuffers<'_>,
    num_experts: usize,
    top_k: usize,
    tile_m: usize,
) -> Result<()> {
    let MoeSortBuffers {
        indices,
        counts,
        cursors,
        offsets,
        tile_offsets,
        ids_sorted,
        slot_of,
    } = *b;
    let s = indices.numel();
    ensure!(tile_m > 0, "row-tile height must be positive");
    ensure!(indices.dtype() == DType::U32, "indices must be U32");
    ensure!(
        counts.numel() == num_experts && cursors.numel() == num_experts,
        "counts/cursors must be [E]"
    );
    ensure!(
        offsets.numel() == num_experts + 1 && tile_offsets.numel() == num_experts + 1,
        "offsets must be [E+1]"
    );
    ensure!(
        ids_sorted.numel() == s && slot_of.numel() == s,
        "sorted views must be [S]"
    );
    let hist = ctx.pipeline("moe_histogram", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &hist,
        &[indices.binding(), counts.binding()],
        &[&u32_bytes(s)],
        Grid::Threads { grid: (s, 1, 1), threadgroup: (64, 1, 1) },
    )?;
    // Histogram → scans → scatter: each reads what the previous wrote.
    pass.level_barrier(&[b.counts])?;
    let scan = ctx.pipeline("moe_scan_offsets", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &scan,
        &[counts.binding(), offsets.binding(), tile_offsets.binding()],
        &[&u32_bytes(num_experts), &u32_bytes(tile_m)],
        // One threadgroup; the kernel's MOE_SCAN_THREADS.
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[b.offsets, b.tile_offsets, b.cursors])?;
    let scatter = ctx.pipeline("moe_scatter_slots", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &scatter,
        &[
            indices.binding(),
            offsets.binding(),
            cursors.binding(),
            ids_sorted.binding(),
            slot_of.binding(),
        ],
        &[&u32_bytes(top_k), &u32_bytes(s)],
        Grid::Threads { grid: (s, 1, 1), threadgroup: (64, 1, 1) },
    )
}

/// Builds a tile-major grouped-GEMM map; `tile_m` must match the offset scan.
/// Unused capacity receives sentinel blocks.
#[allow(clippy::too_many_arguments)]
pub fn moe_build_blocks(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    offsets: &Tensor,
    tile_offsets: &Tensor,
    blocks: &Tensor,
    slot_of: Option<&Tensor>,
    num_experts: usize,
    n_per: usize,
    tile_m: usize,
) -> Result<()> {
    ensure!(n_per.is_multiple_of(64), "N per expert must be a multiple of 64");
    ensure!(tile_m > 0, "row-tile height must be positive");
    let n_tiles = n_per / 64;
    ensure!(
        blocks.dtype() == DType::U32 && blocks.numel().is_multiple_of(n_tiles * 4),
        "block map must be U32 sized as tiles x {n_tiles} x uint4"
    );
    if let Some(t) = slot_of {
        ensure!(
            t.numel() >= num_experts && t.dtype() == DType::U32,
            "slot table must be U32 [E]"
        );
    }
    let tile_capacity = blocks.numel() / (n_tiles * 4);
    let pipeline = ctx.pipeline("moe_build_blocks", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            offsets.binding(),
            tile_offsets.binding(),
            blocks.binding(),
            slot_of.unwrap_or(offsets).binding(),
        ],
        &[
            &u32_bytes(num_experts),
            &u32_bytes(n_per),
            &u32_bytes(tile_m),
            &u32_bytes(0),
            &u32_bytes(usize::from(slot_of.is_some())),
        ],
        Grid::Threads { grid: (tile_capacity, n_tiles, 1), threadgroup: (32, 1, 1) },
    )
}

/// `slots[i] = slot_of[indices[i]]` over `n` routed ids: the expert-cache
/// slots the gather kernels address instead of the expert ids.
pub fn moe_remap_slots(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    indices: &Tensor,
    slot_of: &Tensor,
    slots: &Tensor,
    n: usize,
) -> Result<()> {
    ensure!(
        indices.numel() >= n && slots.numel() >= n,
        "remap of {n} ids over {} indices and {} slots",
        indices.numel(),
        slots.numel()
    );
    ensure!(
        indices.dtype() == DType::U32
            && slots.dtype() == DType::U32
            && slot_of.dtype() == DType::U32,
        "remap tensors must be U32"
    );
    let pipeline = ctx.pipeline("moe_remap_slots", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[indices.binding(), slot_of.binding(), slots.binding()],
        &[&u32_bytes(n)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (n.min(256), 1, 1) },
    )
}

/// Writes `out[row] = Σ_k scores[row,k] * ed[slots[row,k]]`.
pub fn moe_combine_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ed: &Tensor,
    slots: &Tensor,
    scores: &Tensor,
    out: &Tensor,
    top_k: usize,
) -> Result<()> {
    ensure!(out.shape().len() == 2, "out must be [m, h]");
    let (m, h) = (out.shape()[0], out.shape()[1]);
    ensure!(h.is_multiple_of(4), "combine needs h % 4 == 0 (got {h})");
    ensure!(
        ed.dtype() == DType::BF16 && ed.numel().is_multiple_of(h),
        "ed must be [S, h]"
    );
    ensure!(
        slots.dtype() == DType::U32 && slots.numel() == m * top_k,
        "slots must be U32 [m, top_k]"
    );
    ensure!(
        scores.dtype() == DType::F32 && scores.numel() == m * top_k,
        "scores must be F32 [m, top_k]"
    );
    let pipeline = ctx.pipeline("moe_combine_rows", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[ed.binding(), slots.binding(), scores.binding(), out.binding()],
        &[&u32_bytes(h), &u32_bytes(top_k)],
        Grid::Threads { grid: (h / 4, m, 1), threadgroup: (32, 1, 1) },
    )
}

/// [`moe_combine_rows`] then [`moe_row_gate_add`] in one dispatch:
/// `out[row] = bf16(bf16(Σ_k scores[row,k] * ed[slots[row,k]]) +
/// sigmoid(gate[row]) * shared[row])`, bit-identical to the two passes.
#[allow(clippy::too_many_arguments)]
pub fn moe_combine_rows_gate_add(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ed: &Tensor,
    slots: &Tensor,
    scores: &Tensor,
    shared: &Tensor,
    gate: &Tensor,
    out: &Tensor,
    top_k: usize,
) -> Result<()> {
    ensure!(out.shape().len() == 2, "out must be [m, h]");
    let (m, h) = (out.shape()[0], out.shape()[1]);
    ensure!(h.is_multiple_of(4), "combine needs h % 4 == 0 (got {h})");
    ensure!(
        ed.dtype() == DType::BF16 && ed.numel().is_multiple_of(h),
        "ed must be [S, h]"
    );
    ensure!(
        slots.dtype() == DType::U32 && slots.numel() == m * top_k,
        "slots must be U32 [m, top_k]"
    );
    ensure!(
        scores.dtype() == DType::F32 && scores.numel() == m * top_k,
        "scores must be F32 [m, top_k]"
    );
    ensure!(
        shared.numel() == m * h && shared.dtype() == DType::BF16,
        "shared must be BF16 [m, h]"
    );
    ensure!(
        gate.numel() == m && gate.dtype() == DType::BF16,
        "gate logits must be BF16 [m]"
    );
    let pipeline =
        ctx.pipeline("moe_combine_rows_gate_add", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            ed.binding(),
            slots.binding(),
            scores.binding(),
            shared.binding(),
            gate.binding(),
            out.binding(),
        ],
        &[&u32_bytes(h), &u32_bytes(top_k)],
        Grid::Threads { grid: (h / 4, m, 1), threadgroup: (32, 1, 1) },
    )
}

/// `dst[r, :] += sigmoid(gate[r]) * src[r, :]` (prefill shared-expert add).
pub fn moe_row_gate_add(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    gate: &Tensor,
    dst: &Tensor,
) -> Result<()> {
    ensure!(dst.shape().len() == 2, "dst must be [m, h]");
    let (m, h) = (dst.shape()[0], dst.shape()[1]);
    ensure!(src.numel() == m * h && src.dtype() == DType::BF16, "src must be [m, h]");
    ensure!(
        gate.numel() == m && gate.dtype() == DType::BF16,
        "gate logits must be BF16 [m]"
    );
    let pipeline = ctx.pipeline("moe_row_gate_add", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), gate.binding(), dst.binding()],
        &[&u32_bytes(h)],
        Grid::Threads { grid: (h, m, 1), threadgroup: (32, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/moe.rs"]
mod tests;
