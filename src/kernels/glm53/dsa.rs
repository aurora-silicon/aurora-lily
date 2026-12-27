//! Latent KV storage, dense and selected attention, and the pooled indexer.
//! Independent runs share barriers at each dependency level.

use super::{
    ComputePass, DType, GEMV_MAX_ROWS, Grid, MetalContext, MslVersion, SOURCE, Tensor,
    check_f32, f32_bytes, u32_bytes,
};
use anyhow::{Result, ensure};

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
