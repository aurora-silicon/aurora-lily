//! DeepSeek V4 Flash kernels (`vulkan/deepseek4.comp`): the operations the
//! model adds to GLM 5.3's kernels (`kernels::glm53`: GEMV/GEMM over GGUF
//! blocks, routed experts, HC, norms). The CPU reference is
//! `crate::deepseek4::reference`.

use anyhow::{Result, ensure};

use crate::deepseek4::config::Rope;
use crate::kernels::glm53::QWeight;
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// GLSL only so far, as GLM's kernels.
const SOURCE: &str = "";

/// Raw window rows every layer attends.
pub const WINDOW: usize = 128;
/// Width of a KV row (one KV head).
pub const KV_DIM: usize = 512;

fn check(ts: &[&Tensor], dt: DType) -> Result<()> {
    for t in ts {
        ensure!(t.dtype() == dt, "DeepSeek kernel wants {dt:?}, got {:?}", t.dtype());
    }
    Ok(())
}

/// The RoPE table of positions `lo..lo + n` (row `p - lo`: the `n_rot / 2`
/// pairs (cos, sin), magnitude included), computed as the CPU reference
/// rotates (`reference::rope_tail`), so the GPU's rotation is the
/// reference's.
pub fn rope_table(rope: &Rope, lo: usize, n: usize) -> Vec<f32> {
    let half = rope.n_rot / 2;
    let mut t = Vec::with_capacity(n * half * 2);
    // Rotating the unit pairs (1, 0) gives (c, s) of each pair exactly as
    // the reference's arithmetic forms them.
    let mut x = vec![0f32; rope.n_rot];
    for p in lo..lo + n {
        for k in 0..half {
            x[2 * k] = 1.0;
            x[2 * k + 1] = 0.0;
        }
        crate::deepseek4::reference::rope_tail(&mut x, rope.n_rot, rope, p, false);
        t.extend_from_slice(&x);
    }
    t
}

/// `out` (F16) = the `m` rows of `k` values of `x` as f16 in the IQ2_XXS
/// dot's pairing (of each 8 values, word p holds values p and p + 4): the
/// input of `glm53::moe_gate_up_xh`.
pub fn x_f16_iq2(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    out: &Tensor,
    m: usize,
    k: usize,
) -> Result<()> {
    check(&[x], DType::F32)?;
    check(&[out], DType::F16)?;
    ensure!(
        k.is_multiple_of(8) && x.numel() >= m * k && out.numel() >= m * k,
        "f16 activations"
    );
    let pipeline = ctx.pipeline("ds4_x_f16_iq2", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), out.binding()],
        &[&u32_bytes(k)],
        Grid::Threads { grid: (k / 8, m, 1), threadgroup: (64, 1, 1) },
    )
}

/// Embeds `m` tokens (U32) from the F16 table into four streams each.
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
    ensure!(
        table.ty == crate::gguf::GgmlType::F16,
        "embedding table of {:?}",
        table.ty
    );
    check(&[streams], DType::F32)?;
    let pipeline = ctx.pipeline("ds4_embed_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[table.t.binding(), tokens.binding(), streams.binding()],
        &[&u32_bytes(table.cols)],
        Grid::Threads { grid: (table.cols, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// What [`head_norm_rope`] does besides the rotation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HeadOp {
    /// RMSNorm without weight, then RoPE (the queries).
    NormRope,
    /// RoPE only.
    Rope,
    /// The inverse rotation (the attention output).
    InverseRope,
}

/// Per head of `x` (`[m][heads][dim]`, `dim <= 512`), in place: `op`, the
/// rotation from `table` rows `t0..t0 + m`.
#[allow(clippy::too_many_arguments)]
pub fn head_norm_rope(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    table: &Tensor,
    t0: usize,
    m: usize,
    heads: usize,
    dim: usize,
    n_rot: usize,
    eps: f32,
    op: HeadOp,
) -> Result<()> {
    check(&[x, table], DType::F32)?;
    ensure!(dim <= 512 && dim.is_multiple_of(64) && n_rot <= dim, "heads of {dim}");
    ensure!(x.numel() >= m * heads * dim, "head tensor of {}", x.numel());
    ensure!(table.numel() >= (t0 + m) * n_rot, "RoPE table of {}", table.numel());
    let pipeline = ctx.pipeline("ds4_head_norm_rope", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), table.binding()],
        &[
            &u32_bytes(dim),
            &u32_bytes(n_rot),
            &f32_bytes(eps),
            &u32_bytes(usize::from(op == HeadOp::NormRope)),
            &u32_bytes(usize::from(op == HeadOp::InverseRope)),
            &u32_bytes(t0),
        ],
        Grid::Threadgroups { groups: (heads, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// The raw KV rows of a step (`kv`, `[m][512]`, normalized): RoPE of the
/// tail from `table` rows `t0..`, FP8 round trip of the rest (in place),
/// and the f16 copy into `kv_run`.
pub fn kv_store(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kv: &Tensor,
    kv_run: &Tensor,
    table: &Tensor,
    t0: usize,
    m: usize,
) -> Result<()> {
    check(&[kv, table], DType::F32)?;
    check(&[kv_run], DType::F16)?;
    ensure!(kv.numel() >= m * KV_DIM && kv_run.numel() >= m * KV_DIM, "kv rows");
    ensure!(table.numel() >= (t0 + m) * 64, "RoPE table");
    let pipeline = ctx.pipeline("ds4_kv_store", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[kv.binding(), kv_run.binding(), table.binding()],
        &[&u32_bytes(t0)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// The step's last (at most [`WINDOW`]) raw rows into the layer's ring
/// (slot = position % 128), after the attention has read the ring.
pub fn ring_store(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kv_run: &Tensor,
    ring: &Tensor,
    pos0: usize,
    m: usize,
) -> Result<()> {
    check(&[kv_run, ring], DType::F16)?;
    ensure!(ring.numel() >= WINDOW * KV_DIM, "ring of {}", ring.numel());
    let j0 = m.saturating_sub(WINDOW);
    let pipeline = ctx.pipeline("ds4_ring_store", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[kv_run.binding(), ring.binding()],
        &[&u32_bytes(pos0), &u32_bytes(j0)],
        Grid::Threads { grid: (KV_DIM, m - j0, 1), threadgroup: (256, 1, 1) },
    )
}

/// One compressor of a layer on the GPU: its weights' views and its ring of
/// the last `lanes * ratio` positions' projections.
pub struct CompressorGpu<'a> {
    pub ape: &'a Tensor,
    pub norm: &'a Tensor,
    pub ring_kv: &'a Tensor,
    pub ring_sc: &'a Tensor,
    pub dim: usize,
    pub ratio: usize,
    /// Whether its rows get the indexer's simulation (else FP8).
    pub indexer: bool,
}

impl CompressorGpu<'_> {
    pub fn lanes(&self) -> usize {
        if self.ratio == 4 { 2 } else { 1 }
    }

    pub fn width(&self) -> usize {
        self.lanes() * self.dim
    }
}

/// The window ends in positions `pos0..pos0 + m` of a compressor of ratio
/// `r`: the first and the count.
pub fn window_ends(r: usize, pos0: usize, m: usize) -> (usize, usize) {
    let first = (pos0 + 1).next_multiple_of(r) - 1;
    let n = if first < pos0 + m { (pos0 + m - 1 - first) / r + 1 } else { 0 };
    (first, n)
}

/// The compressed rows of the windows ending in this step, into `cache`
/// (row `(e + 1) / ratio - 1` for window end `e`), from the step's
/// projections `kv`, `sc` (`[m][width]`, scores without the position bias)
/// and the ring; then the ring updated with the step's last positions.
/// `table` holds the layer's (YaRN) RoPE of positions from `table_lo`.
/// Two dependency levels: [`comp_pool`], then [`comp_ring`].
#[allow(clippy::too_many_arguments)]
pub fn compress(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    c: &CompressorGpu<'_>,
    kv: &Tensor,
    sc: &Tensor,
    cache: &Tensor,
    table: &Tensor,
    table_lo: usize,
    pos0: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    comp_pool(ctx, pass, c, kv, sc, cache, table, table_lo, pos0, m, eps)?;
    pass.memory_barrier()?;
    comp_ring(ctx, pass, c, kv, sc, pos0, m)
}

/// The pool of [`compress`]: the windows ending in this step into `cache`
/// (nothing when none ends).
#[allow(clippy::too_many_arguments)]
pub fn comp_pool(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    c: &CompressorGpu<'_>,
    kv: &Tensor,
    sc: &Tensor,
    cache: &Tensor,
    table: &Tensor,
    table_lo: usize,
    pos0: usize,
    m: usize,
    eps: f32,
) -> Result<()> {
    check(&[kv, sc, c.ring_kv, c.ring_sc, c.norm, table], DType::F32)?;
    check(&[cache], DType::F16)?;
    ensure!(c.dim == 512 || (c.dim == 128 && c.indexer), "compressor of {}", c.dim);
    let w = c.width();
    let ring = c.lanes() * c.ratio;
    ensure!(kv.numel() >= m * w && sc.numel() >= m * w, "compressor projections");
    ensure!(c.ring_kv.numel() >= ring * w && c.ring_sc.numel() >= ring * w, "ring");
    let (e0, n) = window_ends(c.ratio, pos0, m);
    if n == 0 {
        return Ok(());
    }
    ensure!(
        cache.numel() >= (e0 + 1 + (n - 1) * c.ratio) / c.ratio * c.dim,
        "compressed cache of {} values",
        cache.numel()
    );
    ensure!(e0 + 1 >= c.ratio + table_lo, "RoPE table starts after the window");
    ensure!(
        table.numel() >= (e0 + (n - 1) * c.ratio + 2 - c.ratio - table_lo) * 64,
        "RoPE table"
    );
    let pipeline = ctx.pipeline("ds4_comp_pool", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            kv.binding(),
            sc.binding(),
            c.ape.binding(),
            c.ring_kv.binding(),
            c.ring_sc.binding(),
            c.norm.binding(),
            table.binding(),
            cache.binding(),
        ],
        &[
            &u32_bytes(c.dim),
            &u32_bytes(c.ratio),
            &u32_bytes(pos0),
            &u32_bytes(e0),
            &u32_bytes(table_lo),
            &u32_bytes(usize::from(c.indexer)),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups { groups: (n, 1, 1), threadgroup: (c.dim, 1, 1) },
    )
}

/// The ring of [`compress`]: the step's last `lanes * ratio` positions'
/// projections (raw scores: the pool adds the position bias), after the
/// pool has read the ring.
pub fn comp_ring(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    c: &CompressorGpu<'_>,
    kv: &Tensor,
    sc: &Tensor,
    pos0: usize,
    m: usize,
) -> Result<()> {
    let w = c.width();
    let ring = c.lanes() * c.ratio;
    let j0 = m.saturating_sub(ring);
    let pipeline = ctx.pipeline("ds4_comp_ring", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[kv.binding(), sc.binding(), c.ring_kv.binding(), c.ring_sc.binding()],
        &[&u32_bytes(w), &u32_bytes(ring), &u32_bytes(pos0), &u32_bytes(j0)],
        Grid::Threads { grid: (w, m - j0, 1), threadgroup: (256, 1, 1) },
    )
}

/// Indexer queries (`[m][heads][128]`): RoPE of each head's tail from
/// `table` rows `t0..`, then the Hadamard + FP4 simulation, in place.
#[allow(clippy::too_many_arguments)]
pub fn indexer_q(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    table: &Tensor,
    t0: usize,
    m: usize,
    heads: usize,
) -> Result<()> {
    check(&[q, table], DType::F32)?;
    ensure!(q.numel() >= m * heads * 128, "indexer queries");
    let pipeline = ctx.pipeline("ds4_indexer_q", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[q.binding(), table.binding()],
        &[&u32_bytes(t0)],
        Grid::Threadgroups { groups: (heads, m, 1), threadgroup: (128, 1, 1) },
    )
}

/// Indexer scores of each step row over its compressed rows (`[m][cap]`).
#[allow(clippy::too_many_arguments)]
pub fn indexer_scores(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    w: &Tensor,
    keys: &Tensor,
    scores: &Tensor,
    m: usize,
    heads: usize,
    cap: usize,
    pos0: usize,
    scale: f32,
) -> Result<()> {
    indexer_scores_ratio(ctx, pass, q, w, keys, scores, m, heads, cap, pos0, scale, 4)
}

/// [`indexer_scores`] with an explicit compression `ratio` (4 for V4; 2 or 1 for V4.1).
#[allow(clippy::too_many_arguments)]
pub fn indexer_scores_ratio(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    w: &Tensor,
    keys: &Tensor,
    scores: &Tensor,
    m: usize,
    heads: usize,
    cap: usize,
    pos0: usize,
    scale: f32,
    ratio: usize,
) -> Result<()> {
    check(&[q, w, scores], DType::F32)?;
    check(&[keys], DType::F16)?;
    ensure!(ratio > 0, "indexer_scores_ratio: ratio 0");
    let n = (pos0 + m) / ratio;
    if n == 0 {
        return Ok(());
    }
    ensure!(n <= cap && scores.numel() >= m * cap, "indexer scores of {cap}");
    ensure!(keys.numel() >= n * 128, "indexer keys");
    if m > ATTEND_MU_ABOVE && (heads == 64 || heads == 32) {
        // A prompt run: the matrix-unit kernel, a threadgroup a row.
        let name = if heads == 32 {
            "ds41_indexer_scores_mu"
        } else {
            "ds4_indexer_scores_mu"
        };
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[q.binding(), w.binding(), keys.binding(), scores.binding()],
            &[
                &u32_bytes(cap),
                &u32_bytes(pos0),
                &f32_bytes(scale),
                &u32_bytes(heads),
                &u32_bytes(ratio),
            ],
            Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
        );
    }
    let pipeline = ctx.pipeline("ds4_indexer_scores", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[q.binding(), w.binding(), keys.binding(), scores.binding()],
        &[
            &u32_bytes(cap),
            &u32_bytes(pos0),
            &f32_bytes(scale),
            &u32_bytes(heads),
            &u32_bytes(ratio),
        ],
        Grid::Threadgroups { groups: (n.div_ceil(8), m, 1), threadgroup: (256, 1, 1) },
    )
}

/// The `k` best compressed rows of each step row (ascending), all when it
/// has no more than `k`; `count[i]` the number.
#[allow(clippy::too_many_arguments)]
pub fn topk(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scores: &Tensor,
    sel: &Tensor,
    count: &Tensor,
    m: usize,
    cap: usize,
    pos0: usize,
    k: usize,
) -> Result<()> {
    topk_ratio(ctx, pass, scores, sel, count, m, cap, pos0, k, 4, 1)
}

/// [`topk`] with explicit compression `ratio` and optional block pooling size
/// `block_size` (`1` for compressed rows, `8` for V4.1 level-1 candidate blocks).
#[allow(clippy::too_many_arguments)]
pub fn topk_ratio(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scores: &Tensor,
    sel: &Tensor,
    count: &Tensor,
    m: usize,
    cap: usize,
    pos0: usize,
    k: usize,
    ratio: usize,
    block_size: usize,
) -> Result<()> {
    check(&[scores], DType::F32)?;
    check(&[sel, count], DType::U32)?;
    ensure!(ratio > 0 && block_size > 0, "topk_ratio: ratio/bs must be > 0");
    ensure!(sel.numel() >= m * k && count.numel() >= m, "selection");
    let pipeline = ctx.pipeline("ds4_topk", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[scores.binding(), sel.binding(), count.binding()],
        &[
            &u32_bytes(cap),
            &u32_bytes(pos0),
            &u32_bytes(k),
            &u32_bytes(ratio),
            &u32_bytes(block_size),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (1024, 1, 1) },
    )
}

/// The compressed rows a step's attention reads.
#[derive(Clone, Copy)]
pub enum CompRows<'t> {
    /// A layer without compression.
    None,
    /// Every row complete at the row's position (`(p + 1) / ratio`).
    All { cache: &'t Tensor, ratio: usize },
    /// The indexer's selection: `count[i]` rows `sel[i][..]` (`k` a row).
    Selected { cache: &'t Tensor, sel: &'t Tensor, count: &'t Tensor, k: usize },
}

/// Which raw rows [`attend`] reads beyond the defaults.
#[derive(Clone, Copy)]
pub struct RawWindow {
    /// `Some(p)`: every row attends as the row at position `p` (DSpark's
    /// non-causal block, all rows seeing the whole block); `None`: each row
    /// at its own position.
    pub at: Option<usize>,
    /// Raw rows a row sees at most.
    pub window: usize,
    /// The first position whose raw row is valid.
    pub lo: usize,
}

impl RawWindow {
    /// The model's: each row's last [`WINDOW`] positions.
    pub const MODEL: Self = Self { at: None, window: WINDOW, lo: 0 };
}

/// Runs of more rows than this take [`attend`]'s matrix-unit kernel.
pub const ATTEND_MU_ABOVE: usize = 8;

/// Sink attention of every head of every step row over its raw window
/// (`kv_run` for the step's positions, `ring` before) and compressed rows:
/// a prompt run (more than [`ATTEND_MU_ABOVE`] rows, each at its own
/// position) on the matrix units in f16, others in f32.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    kv_run: &Tensor,
    ring: &Tensor,
    comp: CompRows<'_>,
    sinks: &Tensor,
    out: &Tensor,
    m: usize,
    heads: usize,
    pos0: usize,
    raw: RawWindow,
) -> Result<()> {
    let matrix = m > ATTEND_MU_ABOVE && raw.at.is_none() && heads.is_multiple_of(16);
    attend_with(
        ctx, pass, q, kv_run, ring, comp, sinks, out, m, heads, pos0, raw, matrix,
    )
}

/// [`attend`], on the matrix units or not as `matrix` says (the f32
/// kernel takes any run; the matrix one rows at their own positions and
/// heads a multiple of 16).
#[allow(clippy::too_many_arguments)]
pub fn attend_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    kv_run: &Tensor,
    ring: &Tensor,
    comp: CompRows<'_>,
    sinks: &Tensor,
    out: &Tensor,
    m: usize,
    heads: usize,
    pos0: usize,
    raw: RawWindow,
    matrix: bool,
) -> Result<()> {
    attend_inner(
        ctx, pass, q, kv_run, ring, comp, sinks, out, m, heads, pos0, raw, matrix, None,
        true,
    )
}

/// What [`attend_prompt`] folds into the matrix-unit attention: the RoPE
/// table of the rows (`table` row `t0` is row 0's) and the query norm's
/// epsilon.
#[derive(Clone, Copy)]
pub struct PromptFuse<'a> {
    pub table: &'a Tensor,
    pub t0: usize,
    pub eps: f32,
}

/// [`attend`] of a prompt run on the matrix units, with the queries as
/// projected (their per-head norm and RoPE, [`head_norm_rope`]'s
/// `NormRope`, applied as they load) and the output's inverse RoPE applied
/// and stored as bfloat into `out` (BF16), the grouped output GEMM's
/// operand.
#[allow(clippy::too_many_arguments)]
pub fn attend_prompt(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    kv_run: &Tensor,
    ring: &Tensor,
    comp: CompRows<'_>,
    sinks: &Tensor,
    out: &Tensor,
    m: usize,
    heads: usize,
    pos0: usize,
    fuse: PromptFuse<'_>,
) -> Result<()> {
    attend_inner(
        ctx,
        pass,
        q,
        kv_run,
        ring,
        comp,
        sinks,
        out,
        m,
        heads,
        pos0,
        RawWindow::MODEL,
        true,
        Some(fuse),
        true,
    )
}

/// [`attend`] of a run whose rows are at their own positions, with the
/// queries as projected (their per-head norm and RoPE applied as they
/// load) and the output's inverse RoPE applied: [`attend_prompt`] for a
/// prompt run (into a BF16 `out`), the f32 kernel otherwise (F32 `out`).
#[allow(clippy::too_many_arguments)]
pub fn attend_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    kv_run: &Tensor,
    ring: &Tensor,
    comp: CompRows<'_>,
    sinks: &Tensor,
    out: &Tensor,
    m: usize,
    heads: usize,
    pos0: usize,
    fuse: PromptFuse<'_>,
) -> Result<()> {
    let raw = RawWindow::MODEL;
    attend_fused_raw(
        ctx, pass, q, kv_run, ring, comp, sinks, out, m, heads, pos0, raw, fuse,
    )
}

/// [`attend_fused`], on the matrix units or not as `matrix` says (wide verify
/// passes of 9..=16 rows take `matrix = false` so they run the exact f32
/// attention path matching `m = 1` bit for bit).
#[allow(clippy::too_many_arguments)]
pub fn attend_fused_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    kv_run: &Tensor,
    ring: &Tensor,
    comp: CompRows<'_>,
    sinks: &Tensor,
    out: &Tensor,
    m: usize,
    heads: usize,
    pos0: usize,
    fuse: PromptFuse<'_>,
    matrix: bool,
) -> Result<()> {
    attend_fused_with_qnorm(
        ctx, pass, q, kv_run, ring, comp, sinks, out, m, heads, pos0, fuse, matrix, true,
    )
}

/// [`attend_fused_with`] with explicit `q_norm` control (`true` for V4; `false`
/// for V4.1 which applies RoPE to Q without per-head RMSNorm).
#[allow(clippy::too_many_arguments)]
pub fn attend_fused_with_qnorm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    kv_run: &Tensor,
    ring: &Tensor,
    comp: CompRows<'_>,
    sinks: &Tensor,
    out: &Tensor,
    m: usize,
    heads: usize,
    pos0: usize,
    fuse: PromptFuse<'_>,
    matrix: bool,
    q_norm: bool,
) -> Result<()> {
    attend_inner(
        ctx,
        pass,
        q,
        kv_run,
        ring,
        comp,
        sinks,
        out,
        m,
        heads,
        pos0,
        RawWindow::MODEL,
        matrix,
        Some(fuse),
        q_norm,
    )
}

/// [`attend_fused`] with the raw rows `raw` says (DSpark's block: every
/// row attending as the block's last, each query rotated at its own
/// position).
#[allow(clippy::too_many_arguments)]
pub fn attend_fused_raw(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    kv_run: &Tensor,
    ring: &Tensor,
    comp: CompRows<'_>,
    sinks: &Tensor,
    out: &Tensor,
    m: usize,
    heads: usize,
    pos0: usize,
    raw: RawWindow,
    fuse: PromptFuse<'_>,
) -> Result<()> {
    let matrix = m > ATTEND_MU_ABOVE && raw.at.is_none() && heads.is_multiple_of(16);
    attend_inner(
        ctx,
        pass,
        q,
        kv_run,
        ring,
        comp,
        sinks,
        out,
        m,
        heads,
        pos0,
        raw,
        matrix,
        Some(fuse),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn attend_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    kv_run: &Tensor,
    ring: &Tensor,
    comp: CompRows<'_>,
    sinks: &Tensor,
    out: &Tensor,
    m: usize,
    heads: usize,
    pos0: usize,
    raw: RawWindow,
    matrix: bool,
    fuse: Option<PromptFuse<'_>>,
    q_norm: bool,
) -> Result<()> {
    ensure!(
        !matrix || (raw.at.is_none() && heads.is_multiple_of(16)),
        "matrix attention of {heads} heads"
    );
    check(&[q, sinks], DType::F32)?;
    check(&[out], if matrix && fuse.is_some() { DType::BF16 } else { DType::F32 })?;
    if let Some(f) = fuse {
        check(&[f.table], DType::F32)?;
        ensure!(
            f.table.numel() >= (f.t0 + m) * 64,
            "RoPE table of {}",
            f.table.numel()
        );
    }
    if let Some(at) = raw.at {
        ensure!(at >= pos0 && raw.lo <= at, "raw window at {at}");
        // The ring holds the positions before pos0: no two may share a slot.
        ensure!(raw.window <= WINDOW + (at + 1 - pos0), "raw window of {}", raw.window);
    } else {
        ensure!(raw.window <= WINDOW, "raw window of {}", raw.window);
    }
    check(&[kv_run, ring], DType::F16)?;
    ensure!(
        q.numel() >= m * heads * KV_DIM && out.numel() >= m * heads * KV_DIM,
        "heads"
    );
    let (cache, sel, count, ratio, use_sel, s) = match comp {
        CompRows::None => (ring, None, None, 0, false, 0),
        CompRows::All { cache, ratio } => {
            ensure!(cache.numel() >= (pos0 + m) / ratio * KV_DIM, "compressed rows");
            (cache, None, None, ratio, false, 0)
        }
        CompRows::Selected { cache, sel, count, k } => {
            check(&[sel, count], DType::U32)?;
            (cache, Some(sel), Some(count), 4, true, k)
        }
    };
    check(&[cache], DType::F16)?;
    let scale = 1.0 / (KV_DIM as f32).sqrt();
    let (table, t0, eps) = fuse.map_or((q, 0, 0.0), |f| (f.table, f.t0, f.eps));
    let flags = match (fuse.is_some(), q_norm) {
        (false, _) => 0,
        (true, true) => 3,
        (true, false) => 6,
    };
    if matrix {
        let pipeline = ctx.pipeline("ds4_attend_mu", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[
                q.binding(),
                kv_run.binding(),
                ring.binding(),
                cache.binding(),
                sel.unwrap_or(q).binding(),
                count.unwrap_or(q).binding(),
                sinks.binding(),
                out.binding(),
                table.binding(),
            ],
            &[
                &u32_bytes(pos0),
                &u32_bytes(ratio),
                &u32_bytes(usize::from(use_sel)),
                &u32_bytes(s),
                &f32_bytes(scale),
                &u32_bytes(raw.window),
                &u32_bytes(raw.lo),
                &u32_bytes(t0),
                &u32_bytes(flags),
                &f32_bytes(eps),
            ],
            Grid::Threadgroups { groups: (heads / 16, m, 1), threadgroup: (256, 1, 1) },
        );
    }
    let pipeline = ctx.pipeline("ds4_attend", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            kv_run.binding(),
            ring.binding(),
            cache.binding(),
            sel.unwrap_or(q).binding(),
            count.unwrap_or(q).binding(),
            sinks.binding(),
            out.binding(),
            table.binding(),
        ],
        &[
            &u32_bytes(pos0),
            &u32_bytes(ratio),
            &u32_bytes(usize::from(use_sel)),
            &u32_bytes(s),
            &f32_bytes(scale),
            &u32_bytes(raw.at.map_or(0, |p| p + 1)),
            &u32_bytes(raw.window),
            &u32_bytes(raw.lo),
            &u32_bytes(t0),
            &u32_bytes(flags),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups { groups: (heads, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// The router: hash layers take each token's `table` row (`hash`: the I32
/// table), the others the top `k` of `sqrt(softplus(logit)) + bias`;
/// weights the selected scores normalized times `scale`.
#[allow(clippy::too_many_arguments)]
pub fn router(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    bias: Option<&Tensor>,
    hash: Option<&QWeight>,
    tokens: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    m: usize,
    n_expert: usize,
    k: usize,
    scale: f32,
) -> Result<()> {
    check(&[logits, weights], DType::F32)?;
    check(&[sel], DType::U32)?;
    ensure!(n_expert <= 384 && k <= 32, "router of {n_expert} experts, top {k}");
    ensure!(bias.is_some() != hash.is_some(), "router takes a bias or a hash table");
    if let Some(h) = hash {
        ensure!(h.ty == crate::gguf::GgmlType::I32 && h.cols == k, "hash table");
    }
    let pipeline = ctx.pipeline("ds4_router", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            logits.binding(),
            bias.unwrap_or(logits).binding(),
            hash.map_or(logits.binding(), |h| h.t.binding()),
            tokens.binding(),
            sel.binding(),
            weights.binding(),
        ],
        &[
            &u32_bytes(n_expert),
            &u32_bytes(k),
            &f32_bytes(scale),
            &u32_bytes(usize::from(hash.is_some())),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (32, 1, 1) },
    )
}

/// The output head's HC collapse from the control projection `pre`
/// (`[m][4]`).
#[allow(clippy::too_many_arguments)]
pub fn out_collapse(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    pre: &Tensor,
    scale: &Tensor,
    base: &Tensor,
    streams: &Tensor,
    out: &Tensor,
    m: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    check(&[pre, scale, base, streams, out], DType::F32)?;
    let pipeline = ctx.pipeline("ds4_out_collapse", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            pre.binding(),
            scale.binding(),
            base.binding(),
            streams.binding(),
            out.binding(),
        ],
        &[&u32_bytes(hidden), &f32_bytes(eps)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// DSpark's target features: the stream means of rows `row0..row0 + rows`
/// of `streams` into slot `slot` of `out` (`[rows][slots][hidden]`).
#[allow(clippy::too_many_arguments)]
pub fn hc_capture(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    streams: &Tensor,
    out: &Tensor,
    row0: usize,
    rows: usize,
    slot: usize,
    slots: usize,
    hidden: usize,
) -> Result<()> {
    check(&[streams, out], DType::F32)?;
    ensure!(slot < slots && out.numel() >= rows * slots * hidden, "feature capture");
    ensure!(streams.numel() >= (row0 + rows) * 4 * hidden, "streams");
    let pipeline = ctx.pipeline("ds4_hc_capture", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[streams.binding(), out.binding()],
        &[&u32_bytes(hidden), &u32_bytes(slot), &u32_bytes(slots), &u32_bytes(row0)],
        Grid::Threads { grid: (hidden, rows, 1), threadgroup: (256, 1, 1) },
    )
}

/// DSpark's Markov step input: `features = [hid, w1[tokens[at]]]`.
#[allow(clippy::too_many_arguments)]
pub fn markov_prep(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w1: &QWeight,
    tokens: &Tensor,
    at: usize,
    hid: &Tensor,
    features: &Tensor,
    hidden: usize,
) -> Result<()> {
    ensure!(w1.ty == crate::gguf::GgmlType::Q8_0, "Markov w1 of {:?}", w1.ty);
    check(&[hid, features], DType::F32)?;
    check(&[tokens], DType::U32)?;
    ensure!(
        features.numel() >= hidden + w1.cols && tokens.numel() > at,
        "Markov features"
    );
    let pipeline = ctx.pipeline("ds4_markov_prep", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[w1.t.binding(), tokens.binding(), hid.binding(), features.binding()],
        &[&u32_bytes(hidden), &u32_bytes(w1.cols), &u32_bytes(at)],
        Grid::Threads { grid: (hidden + w1.cols, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Broadcasts F32 `[m][hidden]` into four HC streams `[m][4][hidden]`.
pub fn hc_broadcast(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<()> {
    check(&[src, dst], DType::F32)?;
    ensure!(src.numel() >= m * hidden && dst.numel() >= m * 4 * hidden, "hc_broadcast");
    let pipeline = ctx.pipeline("ds4_hc_broadcast", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), dst.binding()],
        &[&u32_bytes(hidden)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// V4.1 single-pass mHC: collapses `streams` (`[m][4][hidden]`) with `pre_prev`
/// (if `use_pre`, else copy 0) and RMSNorms with `norm` into `xn_out`. When
/// `do_split` is true, also runs Sinkhorn on `mix` (`[m][24]`) + `scale`/`base`,
/// writing `split_out` (`[m][24]`) and updating `pre_prev` (`[m][4]`) in place.
/// Split-K count for `ds41_hc_pre_mix_f32` (3 output groups × 16 splits = 48 WGs at m=1).
pub const HC41_PRE_MIX_SPLITS: usize = 16;

/// V4.1 fused decode mHC control projection + sum-of-squares (`F32` weights `[24, K]`):
/// writes `partial[m][splits][25]` (consumed directly by [`hc41_split_collapse_norm_with_splits`]).
#[allow(clippy::too_many_arguments)]
pub fn hc41_pre_mix_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    streams: &Tensor,
    w: &QWeight,
    partial: &Tensor,
    m: usize,
    k: usize,
    splits: usize,
) -> Result<()> {
    check(&[streams, partial], DType::F32)?;
    ensure!(
        w.ty == crate::gguf::GgmlType::F32 && w.rows == 24 && w.cols == k,
        "hc41_pre_mix_f32 weight"
    );
    ensure!(k.is_multiple_of(4) && (1..=255).contains(&splits), "hc41_pre_mix_f32 shape");
    ensure!(streams.numel() >= m * k && partial.numel() >= m * splits * 25, "hc41_pre_mix_f32 bufs");
    let pipeline = ctx.pipeline("ds41_hc_pre_mix_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[streams.binding(), w.t.binding(), partial.binding()],
        &[&u32_bytes(k), &u32_bytes(splits)],
        Grid::Threadgroups { groups: (3, splits, m), threadgroup: (256, 1, 1) },
    )
}

/// V4.1 fused prefill mHC control projection + rmsnorm scale (`F32` weights `[24, K]`,
/// BF16 cooperative matrix): writes `out_mix[m][24]` directly in 16-row tiles.
#[allow(clippy::too_many_arguments)]
pub fn hc41_pre_mix_f32_mu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    streams: &Tensor,
    w: &QWeight,
    out_mix: &Tensor,
    m: usize,
    k: usize,
    rms_eps: f32,
) -> Result<()> {
    check(&[streams, out_mix], DType::F32)?;
    ensure!(
        w.ty == crate::gguf::GgmlType::F32 && w.rows == 24 && w.cols == k,
        "hc41_pre_mix_f32_mu weight"
    );
    ensure!(k.is_multiple_of(64), "hc41_pre_mix_f32_mu k {k} must be multiple of 64");
    ensure!(streams.numel() >= m * k && out_mix.numel() >= m * 24, "hc41_pre_mix_f32_mu bufs");
    let pipeline = ctx.pipeline("ds41_hc_pre_mix_f32_mu", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[streams.binding(), w.t.binding(), out_mix.binding()],
        &[&u32_bytes(m), &u32_bytes(k), &f32_bytes(rms_eps)],
        Grid::Threadgroups { groups: (m.div_ceil(16), 1, 1), threadgroup: (128, 1, 1) },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn hc41_split_collapse_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    mix: &Tensor,
    scale: &Tensor,
    base: &Tensor,
    streams: &Tensor,
    pre_prev: &Tensor,
    norm: &Tensor,
    split_out: &Tensor,
    xn_out: &Tensor,
    m: usize,
    hidden: usize,
    iters: usize,
    hc_eps: f32,
    rms_eps: f32,
    use_pre: bool,
    do_split: bool,
) -> Result<()> {
    hc41_split_collapse_norm_with_splits(
        ctx, pass, mix, scale, base, streams, pre_prev, norm, split_out, xn_out, m, hidden,
        iters, hc_eps, rms_eps, use_pre, do_split, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn hc41_split_collapse_norm_with_splits(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    mix: &Tensor,
    scale: &Tensor,
    base: &Tensor,
    streams: &Tensor,
    pre_prev: &Tensor,
    norm: &Tensor,
    split_out: &Tensor,
    xn_out: &Tensor,
    m: usize,
    hidden: usize,
    iters: usize,
    hc_eps: f32,
    rms_eps: f32,
    use_pre: bool,
    do_split: bool,
    splits: usize,
) -> Result<()> {
    check(&[mix, scale, base, streams, pre_prev, norm, split_out, xn_out], DType::F32)?;
    ensure!(hidden.is_multiple_of(4), "hc41 hidden {hidden} must be multiple of 4");
    ensure!(splits <= 255, "hc41 splits {splits} > 255");
    ensure!(streams.numel() >= m * 4 * hidden && xn_out.numel() >= m * hidden, "hc41 shapes");
    ensure!(pre_prev.numel() >= m * 4, "hc41 pre_prev");
    if do_split {
        let need_mix = if splits > 0 { m * splits * 25 } else { m * 24 };
        ensure!(mix.numel() >= need_mix && split_out.numel() >= m * 24, "hc41 split shapes");
    }
    let flags = usize::from(use_pre) | (usize::from(do_split) << 1) | (splits << 8);
    let pipeline = ctx.pipeline("ds41_hc_split_collapse_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            mix.binding(),
            scale.binding(),
            base.binding(),
            streams.binding(),
            pre_prev.binding(),
            norm.binding(),
            split_out.binding(),
            xn_out.binding(),
        ],
        &[
            &u32_bytes(hidden),
            &u32_bytes(iters),
            &f32_bytes(hc_eps),
            &f32_bytes(rms_eps),
            &u32_bytes(flags),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// The shared pager also handles formats only Qwen can decode. Reject
/// those at load time using the same check as the DeepSeek dispatch.
#[inline]
pub(crate) fn check_engram_type(ty: crate::gguf::GgmlType) -> Result<()> {
    use crate::gguf::GgmlType;
    ensure!(
        matches!(
            ty,
            GgmlType::Iq4Nl
                | GgmlType::Q8_0
                | GgmlType::F32
                | GgmlType::F16
                | GgmlType::Bf16
        ),
        "unsupported Engram table type {ty:?}"
    );
    Ok(())
}

/// Dequantizes staged raw Engram rows (`[m * n_cols * row_bytes]`) to F32
/// `[m][n_cols * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn engram_dequant(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    raw: &Tensor,
    out: &Tensor,
    m: usize,
    n_cols: usize,
    head_dim: usize,
    row_bytes: usize,
    ty: crate::gguf::GgmlType,
) -> Result<()> {
    check(&[out], DType::F32)?;
    check_engram_type(ty)?;
    ensure!(
        raw.byte_len() >= m * n_cols * row_bytes && out.numel() >= m * n_cols * head_dim,
        "engram_dequant buffer too small"
    );
    let pipeline = ctx.pipeline("ds41_dequant_engram", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[raw.binding(), out.binding()],
        &[
            &u32_bytes(n_cols),
            &u32_bytes(head_dim),
            &u32_bytes(row_bytes),
            &u32_bytes(ty as usize),
        ],
        Grid::Threadgroups { groups: (n_cols, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Applies V4.1 Engram gated residual to `streams` (`[m][4][hidden]`) in place.
#[allow(clippy::too_many_arguments)]
pub fn engram_apply(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    streams: &Tensor,
    kv: &Tensor,
    gate_w: &Tensor,
    m: usize,
    hidden: usize,
    rms_eps: f32,
) -> Result<()> {
    check(&[streams, kv, gate_w], DType::F32)?;
    ensure!(hidden.is_multiple_of(4), "engram hidden must be multiple of 4");
    ensure!(
        streams.numel() >= m * 4 * hidden
            && kv.numel() >= m * 5 * hidden
            && gate_w.numel() >= 4 * hidden,
        "engram_apply shapes"
    );
    let pipeline = ctx.pipeline("ds41_engram_apply", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[streams.binding(), kv.binding(), gate_w.binding()],
        &[&u32_bytes(hidden), &f32_bytes(rms_eps)],
        Grid::Threadgroups { groups: (4, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// V4.1 raw KV store: RoPE tail only (no FP8 QAT) -> F32 `kv` and F16 `kv_run`.
pub fn kv_store_v41(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kv: &Tensor,
    kv_run: &Tensor,
    table: &Tensor,
    t0: usize,
    m: usize,
) -> Result<()> {
    check(&[kv, table], DType::F32)?;
    check(&[kv_run], DType::F16)?;
    ensure!(kv.numel() >= m * KV_DIM && kv_run.numel() >= m * KV_DIM, "kv rows");
    ensure!(table.numel() >= (t0 + m) * 64, "RoPE table");
    let pipeline = ctx.pipeline("ds41_kv_store", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[kv.binding(), kv_run.binding(), table.binding()],
        &[&u32_bytes(t0)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// V4.1 ratio-2 non-overlapping softmax pool (no APE) + RMSNorm -> RoPE-free
/// F32 `latent_out` (`[n_blocks][512]`).
#[allow(clippy::too_many_arguments)]
pub fn comp_pool_r2(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kv_proj: &Tensor,
    sc_proj: &Tensor,
    ring_kv: &Tensor,
    ring_sc: &Tensor,
    norm: &Tensor,
    latent_out: &Tensor,
    pos0: usize,
    m: usize,
    eps: f32,
) -> Result<(usize, usize)> {
    check(&[kv_proj, sc_proj, ring_kv, ring_sc, norm, latent_out], DType::F32)?;
    let (e0, n) = window_ends(2, pos0, m);
    if n == 0 {
        return Ok((0, 0));
    }
    let b0 = (e0 + 1) / 2 - 1;
    ensure!(latent_out.numel() >= n * KV_DIM, "comp_pool_r2 latent_out");
    let pipeline = ctx.pipeline("ds41_comp_pool_r2", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            kv_proj.binding(),
            sc_proj.binding(),
            ring_kv.binding(),
            ring_sc.binding(),
            norm.binding(),
            latent_out.binding(),
        ],
        &[&u32_bytes(pos0), &u32_bytes(e0), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (n, 1, 1), threadgroup: (KV_DIM, 1, 1) },
    )?;
    Ok((b0, n))
}

/// V4.1 RoPE + F16 store of `n_blocks` compressed KV (`[n_blocks][512]`) and
/// indexer K (`[n_blocks][128]`) rows into `comp_cache` and `ik_cache` at `b0..`.
#[allow(clippy::too_many_arguments)]
pub fn rope_store_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    comp_latent: &Tensor,
    ik_buf: &Tensor,
    table: &Tensor,
    comp_cache: &Tensor,
    ik_cache: &Tensor,
    b0: usize,
    n_blocks: usize,
    ratio: usize,
    table_lo: usize,
) -> Result<()> {
    if n_blocks == 0 {
        return Ok(());
    }
    check(&[comp_latent, ik_buf, table], DType::F32)?;
    check(&[comp_cache, ik_cache], DType::F16)?;
    ensure!(comp_latent.numel() >= n_blocks * KV_DIM && ik_buf.numel() >= n_blocks * 128);
    ensure!(
        comp_cache.numel() >= (b0 + n_blocks) * KV_DIM
            && ik_cache.numel() >= (b0 + n_blocks) * 128,
        "rope_store_f16 cache capacity"
    );
    let pipeline = ctx.pipeline("ds41_rope_store_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            comp_latent.binding(),
            ik_buf.binding(),
            table.binding(),
            comp_cache.binding(),
            ik_cache.binding(),
        ],
        &[&u32_bytes(b0), &u32_bytes(ratio), &u32_bytes(table_lo)],
        Grid::Threadgroups { groups: (n_blocks, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// V4.1 level-1 candidate block max-pool + `+1e30` pin on newest visible block.
#[allow(clippy::too_many_arguments)]
pub fn cand_block_max(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scores: &Tensor,
    bscores: &Tensor,
    m: usize,
    score_cap: usize,
    blk_cap: usize,
    pos0: usize,
    ratio: usize,
    bs: usize,
) -> Result<()> {
    check(&[scores, bscores], DType::F32)?;
    let max_nv = ((pos0 + m) / ratio).min(score_cap);
    let max_blk = max_nv.div_ceil(bs).min(blk_cap);
    if max_blk == 0 {
        return Ok(());
    }
    let pipeline = ctx.pipeline("ds41_cand_block_max", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[scores.binding(), bscores.binding()],
        &[
            &u32_bytes(score_cap),
            &u32_bytes(blk_cap),
            &u32_bytes(pos0),
            &u32_bytes(ratio),
            &u32_bytes(bs),
        ],
        Grid::Threads { grid: (max_blk, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// V4.1 level-2 candidate block mask on `scores` (`[m][score_cap]`).
#[allow(clippy::too_many_arguments)]
pub fn cand_mask(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    scores: &Tensor,
    cand_sel: &Tensor,
    cand_count: &Tensor,
    m: usize,
    score_cap: usize,
    k_blocks: usize,
    pos0: usize,
    ratio: usize,
    bs: usize,
) -> Result<()> {
    check(&[scores], DType::F32)?;
    check(&[cand_sel, cand_count], DType::U32)?;
    let pipeline = ctx.pipeline("ds41_cand_mask", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[scores.binding(), cand_sel.binding(), cand_count.binding()],
        &[
            &u32_bytes(score_cap),
            &u32_bytes(k_blocks),
            &u32_bytes(pos0),
            &u32_bytes(ratio),
            &u32_bytes(bs),
        ],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/deepseek4.rs"]
mod tests;
