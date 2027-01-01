//! Gemma 4 kernels (`vulkan/gemma4.comp`, `vulkan/gemma4_moe_fast.comp`): the
//! embedding, per-head norms with RoPE and the K/V store, attention over f16
//! caches (a ring for the sliding-window layers), GeGLU, the softmax router,
//! routed experts with the fused gate/up tensor, the norm chains around the
//! sublayers and the final logit softcap. Projections use the GGUF GEMV and
//! GEMM of [`crate::kernels::glm53`].

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::glm53::QWeight;
use crate::kernels::grouped_moe::{GroupTiles, Grouping};
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// GLSL only (see `kernels::glm53`).
const SOURCE: &str = "";

/// Output rows per threadgroup and threads per threadgroup for the G16
/// routed-expert kernels (gemma4.comp: 8 lanes/row; `gate_up` runs 2 pairs/group
/// = 64 rows/threadgroup, `down` runs 2 rows/group = 32 rows/threadgroup).
const G16_GATE_UP_ROWS_PER_TG: usize = 64;
const G16_MOE_ROWS_PER_TG: usize = 32;
const G16_GATE_UP_THREADS_PER_TG: usize = 256;
const G16_DOWN_THREADS_PER_TG: usize = 128;

/// Keys a threadgroup of the decode attention takes.
pub const ATTN_CHUNK: usize = 256;

fn check_f32(ts: &[&Tensor]) -> Result<()> {
    for t in ts {
        ensure!(
            t.dtype() == DType::F32,
            "Gemma kernels take f32 tensors, got {:?}",
            t.dtype()
        );
    }
    Ok(())
}

/// `out[i] = table[tokens[i]] * scale` for `m` rows.
pub fn embed(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QWeight,
    tokens: &Tensor,
    out: &Tensor,
    m: usize,
    scale: f32,
) -> Result<()> {
    if let Some(ref qw) = table.mlx {
        return crate::kernels::mlx_f32::embed(ctx, pass, qw, tokens, out, m, scale, 1);
    }
    check_f32(&[out])?;
    ensure!(tokens.dtype() == DType::U32 && tokens.numel() >= m, "embedding tokens");
    ensure!(out.numel() >= m * table.cols, "embedding output of {}", out.numel());
    let name = match table.ty {
        GgmlType::Q8_0 => "gemma4_embed_q8_0",
        GgmlType::Q5K => "gemma4_embed_q5_k",
        GgmlType::Q6K => "gemma4_embed_q6_k",
        GgmlType::Q4K => "gemma4_embed_q4_k",
        GgmlType::Bf16 => "gemma4_embed_bf16",
        GgmlType::Iq3Xxs => "gemma4_embed_iq3_xxs",
        other => anyhow::bail!("no Gemma embedding over {other:?}"),
    };
    let tasks = table.cols / 32;
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[table.t.binding(), tokens.binding(), out.binding()],
        &[&u32_bytes(table.cols), &u32_bytes(table.row_bytes), &f32_bytes(scale)],
        Grid::Threadgroups {
            groups: (tasks.div_ceil(64), m, 1),
            threadgroup: (64, 1, 1),
        },
    )
}

/// One layer's attention shape and cache.
pub struct AttnShape<'t> {
    pub head_dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// Cache slots: positions live at `pos % ring`.
    pub ring: usize,
    /// Sliding window (0: none).
    pub window: usize,
    pub k_cache: &'t Tensor,
    pub v_cache: &'t Tensor,
    /// RoPE pairs whose keys the K cache keeps (`head_dim / 2`: all; fewer:
    /// the others are V times `k_norm`, `gemma4::config::Config::k_rot`).
    pub k_rot: usize,
    /// The layer's K norm weight (f32 [head_dim]).
    pub k_norm: &'t Tensor,
}

impl AttnShape<'_> {
    /// Checks k_rot and the caches' sizes for `slots` slots.
    fn check_caches(&self) -> Result<()> {
        let d = self.head_dim;
        ensure!(
            self.k_rot > 0
                && self.k_rot <= d / 2
                && (self.k_rot == d / 2 || self.k_rot.is_multiple_of(64)),
            "K cache of {} pairs of a {d}-wide head",
            self.k_rot
        );
        ensure!(
            self.k_cache.numel() >= self.ring * self.kv_heads * 2 * self.k_rot
                && self.v_cache.numel() >= self.ring * self.kv_heads * d,
            "caches of {} and {} for {} slots",
            self.k_cache.numel(),
            self.v_cache.numel(),
            self.ring
        );
        ensure!(
            self.k_norm.dtype() == DType::F32 && self.k_norm.numel() >= d,
            "k_norm"
        );
        Ok(())
    }
}

impl AttnShape<'_> {
    /// `kernel` for this shape's head width (`<kernel>_256` or `_512`).
    fn name(&self, kernel: [&'static str; 2]) -> Result<&'static str> {
        ensure!(
            self.kv_heads > 0
                && self.heads.is_multiple_of(self.kv_heads)
                && (self.heads / self.kv_heads).is_multiple_of(2),
            "{} heads over {} KV heads",
            self.heads,
            self.kv_heads
        );
        Ok(match self.head_dim {
            256 => kernel[0],
            512 => kernel[1],
            d => anyhow::bail!("head width {d}"),
        })
    }
}

/// Per-head RMSNorm and NEOX RoPE of `m` rows at positions `pos0..`:
/// queries (`q_norm`) to `q_out`, keys (`k_norm`) and values (no weight)
/// into the caches. `kv` holds each row's K at 0 and V at `v_offset`
/// (0 when V is the K projection), rows `kv_stride` apart.
#[allow(clippy::too_many_arguments)]
pub fn qkv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &AttnShape<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    kv_stride: usize,
    v_offset: usize,
    q_norm: &Tensor,
    k_norm: &Tensor,
    freq_factors: Option<&Tensor>,
    q_out: &Tensor,
    pos0: usize,
    m: usize,
    base: f32,
    eps: f32,
) -> Result<()> {
    check_f32(&[q, k, v, q_norm, k_norm, q_out])?;
    let d = a.head_dim;
    ensure!(
        a.k_cache.dtype() == DType::F16 && a.v_cache.dtype() == DType::F16,
        "f16 caches"
    );
    a.check_caches()?;
    ensure!(
        q.numel() >= m * a.heads * d && q_out.numel() >= m * a.heads * d,
        "queries"
    );
    ensure!(
        k.numel() >= (m - 1) * kv_stride + a.kv_heads * d
            && v.numel() >= (m - 1) * kv_stride + v_offset + a.kv_heads * d,
        "keys/values"
    );
    if let Some(ff) = freq_factors {
        check_f32(&[ff])?;
        ensure!(ff.numel() >= d / 2, "rope factors of {}", ff.numel());
    }
    ensure!(pos0 + m <= u32::MAX as usize, "position {pos0}");
    let slots = a.heads + 2 * a.kv_heads;
    let pipeline = ctx.pipeline(
        a.name(["gemma4_qkv_256", "gemma4_qkv_512"])?,
        SOURCE,
        MslVersion::V3_1,
    )?;
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            k.binding(),
            v.binding(),
            q_norm.binding(),
            k_norm.binding(),
            q_out.binding(),
            a.k_cache.binding(),
            a.v_cache.binding(),
            freq_factors.unwrap_or(q_norm).binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(a.heads),
            &u32_bytes(a.kv_heads),
            &u32_bytes(pos0),
            &u32_bytes(a.ring),
            &f32_bytes(base),
            &u32_bytes(usize::from(freq_factors.is_some())),
            &f32_bytes(eps),
            &u32_bytes(kv_stride),
            &u32_bytes(v_offset),
            &u32_bytes(a.k_rot),
        ],
        Grid::Threadgroups {
            groups: (slots.div_ceil(8), m, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// [`qkv`] of queries only (the draft model's and KV-shared layers', which
/// read another layer's caches): per-head RMSNorm with `q_norm` and RoPE of
/// `m` rows at positions `pos0..`.
#[allow(clippy::too_many_arguments)]
pub fn qkv_queries_batch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &AttnShape<'_>,
    q: &Tensor,
    q_norm: &Tensor,
    freq_factors: Option<&Tensor>,
    q_out: &Tensor,
    pos0: usize,
    m: usize,
    base: f32,
    eps: f32,
) -> Result<()> {
    let d = a.head_dim;
    ensure!(d == 256 || d == 512, "head width {d}");
    check_f32(&[q, q_norm, q_out])?;
    ensure!(
        q.numel() >= m * a.heads * d && q_out.numel() >= m * a.heads * d,
        "queries"
    );
    let name = if d == 256 { "gemma4_qkv_256" } else { "gemma4_qkv_512" };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            q.binding(),
            q.binding(),
            q_norm.binding(),
            q_norm.binding(),
            q_out.binding(),
            a.k_cache.binding(),
            a.v_cache.binding(),
            freq_factors.unwrap_or(q_norm).binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(a.heads),
            &u32_bytes(0),
            &u32_bytes(pos0),
            &u32_bytes(1),
            &f32_bytes(base),
            &u32_bytes(usize::from(freq_factors.is_some())),
            &f32_bytes(eps),
            &u32_bytes(0),
            &u32_bytes(0),
            &u32_bytes(a.k_rot),
        ],
        Grid::Threadgroups {
            groups: (a.heads.div_ceil(8), m, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// [`qkv_queries_batch`] for one row (the draft model's).
#[allow(clippy::too_many_arguments)]
pub fn qkv_queries(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &AttnShape<'_>,
    q: &Tensor,
    q_norm: &Tensor,
    freq_factors: Option<&Tensor>,
    q_out: &Tensor,
    pos: usize,
    base: f32,
    eps: f32,
) -> Result<()> {
    ensure!(a.kv_heads == 0, "queries only");
    qkv_queries_batch(ctx, pass, a, q, q_norm, freq_factors, q_out, pos, 1, base, eps)
}

/// Chunks of keys the decode attention of rows at `pos0..pos0 + m` takes.
pub fn attn_chunks(a: &AttnShape<'_>, pos0: usize, m: usize) -> usize {
    attn_chunks_kmax(a, pos0, m, 0)
}

/// [`attn_chunks`] with optional non-causal upper bound `k_max` (`0`: causal).
pub fn attn_chunks_kmax(
    a: &AttnShape<'_>,
    pos0: usize,
    m: usize,
    k_max: usize,
) -> usize {
    let hi = if k_max > 0 { k_max.max(pos0 + m) } else { pos0 + m };
    let keys = if a.window > 0 {
        // Non-causal row at pos0 can attend up to min(hi, pos0 + window),
        // and back to pos0 + 1 - window -> at most 2 * window - 1 keys.
        if k_max > 0 {
            let max_span = hi
                .min(pos0 + m - 1 + a.window)
                .saturating_sub((pos0 + 1).saturating_sub(a.window));
            max_span.max(1)
        } else {
            hi.min(a.window)
        }
    } else {
        hi
    };
    keys.div_ceil(ATTN_CHUNK)
}

/// Floats of the decode attention's partial results for `rows` rows,
/// `heads` heads of width `d` and `chunks` chunks.
pub fn attn_partial_len(rows: usize, heads: usize, d: usize, chunks: usize) -> usize {
    rows * heads * chunks * (d + 2)
}

/// Attention of `m` rows at positions `pos0..` (queries `q`, normed and
/// rotated) over the caches, scale 1, into `heads` (`[m][heads][d]`):
/// split over key chunks and merged for a few rows, flash attention on the
/// matrix units for a prompt run (`m > small_rows`; without matrix units a
/// subgroup a row, walking its keys in f32).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &AttnShape<'_>,
    q: &Tensor,
    partial: &Tensor,
    heads: &Tensor,
    pos0: usize,
    m: usize,
    small_rows: usize,
) -> Result<()> {
    attention_q8x(ctx, pass, a, q, partial, heads, pos0, m, small_rows, None)
}

/// [`attention`], with `q8` also writing a few rows' `heads` (the output
/// projection's input) as [`quant_q8x`] does (the decode path).
#[allow(clippy::too_many_arguments)]
pub fn attention_q8x(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &AttnShape<'_>,
    q: &Tensor,
    partial: &Tensor,
    heads: &Tensor,
    pos0: usize,
    m: usize,
    small_rows: usize,
    q8: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    attention_q8x_kmax(ctx, pass, a, q, partial, heads, pos0, m, small_rows, q8, 0)
}

/// [`attention_q8x`] with optional non-causal upper key bound `k_max`
/// (`0` = causal; `> 0` = non-causal attention up to `k_max` exclusive,
/// clamped to the sliding window when `a.window > 0`).
#[allow(clippy::too_many_arguments)]
pub fn attention_q8x_kmax(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &AttnShape<'_>,
    q: &Tensor,
    partial: &Tensor,
    heads: &Tensor,
    pos0: usize,
    m: usize,
    small_rows: usize,
    q8: Option<(&Tensor, &Tensor)>,
    k_max: usize,
) -> Result<()> {
    ensure!(q8.is_none() || m <= small_rows, "int8 heads of a prompt run");
    let chunks =
        attention_split(ctx, pass, a, q, partial, heads, pos0, m, small_rows, k_max)?;
    if chunks == 0 {
        return Ok(());
    }
    pass.memory_barrier()?;
    attention_combine(ctx, pass, partial, heads, a.heads, a.head_dim, chunks, m, q8)
}

/// Each (cache, position, length) run reads its own keys into a disjoint
/// piece of the partial buffer. Adjacent runs with the same number of
/// chunks can share a combine dispatch even when their lengths differ.
pub(crate) fn attention_sessions<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    runs: impl Iterator<Item = (AttnShape<'a>, usize, usize)> + Clone,
    q: &Tensor,
    partial: &Tensor,
    heads: &Tensor,
    q8: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    let mut used = 0;
    let mut off = 0;
    for (a, pos, n) in runs.clone() {
        let width = n * a.heads * a.head_dim;
        let q = q.view(off, &[width])?;
        let len = attn_partial_len(n, a.heads, a.head_dim, attn_chunks(&a, pos, n));
        let part = partial.view(used, &[len])?;
        attention_split(ctx, pass, &a, &q, &part, heads, pos, n, n, 0)?;
        used += len;
        off += width;
    }
    pass.memory_barrier()?;
    let mut runs = runs.peekable();
    let mut used = 0;
    let mut off = 0;
    while let Some((a, pos, mut n)) = runs.next() {
        let chunks = attn_chunks(&a, pos, n);
        while let Some((_, _, len)) = runs.next_if(|(other, pos, len)| {
            other.heads == a.heads
                && other.head_dim == a.head_dim
                && attn_chunks(other, *pos, *len) == chunks
        }) {
            n += len;
        }
        let len = attn_partial_len(n, a.heads, a.head_dim, chunks);
        let part = partial.view(used, &[len])?;
        let width = n * a.heads * a.head_dim;
        let out = heads.view(off, &[width])?;
        let codes;
        let scales;
        let quant = if let Some((x, ds)) = q8
            && off != 0
        {
            codes = x.view(off, &[width])?;
            scales = ds.view(off / 16, &[width / 16])?;
            Some((&codes, &scales))
        } else {
            q8
        };
        attention_combine(
            ctx, pass, &part, &out, a.heads, a.head_dim, chunks, n, quant,
        )?;
        used += len;
        off += width;
    }
    Ok(())
}

/// Returns zero when prompt attention wrote the final output directly.
#[allow(clippy::too_many_arguments)]
fn attention_split(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &AttnShape<'_>,
    q: &Tensor,
    partial: &Tensor,
    heads: &Tensor,
    pos0: usize,
    m: usize,
    small_rows: usize,
    k_max: usize,
) -> Result<usize> {
    check_f32(&[q, partial, heads])?;
    a.check_caches()?;
    let d = a.head_dim;
    ensure!(
        q.numel() >= m * a.heads * d && heads.numel() >= m * a.heads * d,
        "attention rows"
    );
    // Keys a row needs must still be in the cache.
    let end_pos = k_max.max(pos0 + m);
    if a.window > 0 {
        let span = end_pos - pos0;
        ensure!(a.ring >= a.window + span - 1, "ring of {} for {span} rows", a.ring);
    } else {
        ensure!(a.ring >= end_pos, "cache of {} for position {}", a.ring, end_pos);
    }
    if m > small_rows {
        // On the matrix units (gemma4_attn.comp): sixteen rows of a KV
        // head's query heads a threadgroup of eight subgroups. Without
        // them (gemma4_attn_prefill): a subgroup a row and two heads of
        // one KV head, eight rows a threadgroup; the same buffers and
        // params. The matrix-unit kernel needs 256 invocations, so a
        // device that allows fewer takes the prefill path.
        let mu = ctx.matrix_units() && ctx.max_workgroup_invocations() >= 256;
        let group = a.heads / a.kv_heads;
        let (names, grid) = if mu {
            (
                ["gemma4_attn_mu_256", "gemma4_attn_mu_512"],
                Grid::Threadgroups {
                    groups: ((m * group).div_ceil(16), a.kv_heads, 1),
                    threadgroup: (256, 1, 1),
                },
            )
        } else {
            ensure!(group.is_multiple_of(2), "{group} query heads a KV head");
            (
                ["gemma4_attn_prefill_256", "gemma4_attn_prefill_512"],
                Grid::Threadgroups {
                    groups: (m.div_ceil(8), a.heads / 2, 1),
                    threadgroup: (256, 1, 1),
                },
            )
        };
        let pipeline = ctx.pipeline(a.name(names)?, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &pipeline,
            &[
                q.binding(),
                a.k_cache.binding(),
                a.v_cache.binding(),
                heads.binding(),
                a.k_norm.binding(),
            ],
            &[
                &u32_bytes(a.heads),
                &u32_bytes(a.kv_heads),
                &u32_bytes(pos0),
                &u32_bytes(a.ring),
                &u32_bytes(a.window),
                &u32_bytes(m),
                &u32_bytes(a.k_rot),
                &u32_bytes(k_max),
            ],
            grid,
        )?;
        return Ok(0);
    }
    let chunks = attn_chunks_kmax(a, pos0, m, k_max);
    // gemma4_attn_combine holds a row's chunk weights in threadgroup memory.
    ensure!(chunks <= 1024, "attention over {chunks} chunks");
    ensure!(
        partial.numel() >= attn_partial_len(m, a.heads, d, chunks),
        "attention partials of {} for {chunks} chunks",
        partial.numel()
    );
    let pipeline = ctx.pipeline(
        a.name(["gemma4_attn_decode_256", "gemma4_attn_decode_512"])?,
        SOURCE,
        MslVersion::V3_1,
    )?;
    let params = [
        u32_bytes(d),
        u32_bytes(a.heads),
        u32_bytes(a.kv_heads),
        u32_bytes(pos0),
        u32_bytes(a.ring),
        u32_bytes(a.window),
        u32_bytes(chunks),
        u32_bytes(a.k_rot),
        u32_bytes(k_max),
    ];
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            a.k_cache.binding(),
            a.v_cache.binding(),
            partial.binding(),
            a.k_norm.binding(),
        ],
        &params.each_ref().map(|x| x.as_slice()),
        Grid::Threadgroups {
            groups: (chunks, a.heads / 2, m),
            threadgroup: (256, 1, 1),
        },
    )?;
    Ok(chunks)
}

#[allow(clippy::too_many_arguments)]
fn attention_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    partial: &Tensor,
    heads: &Tensor,
    n_heads: usize,
    d: usize,
    chunks: usize,
    m: usize,
    q8: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    let mut bindings = vec![partial.binding(), heads.binding()];
    let name = q8_variant(
        q8,
        m,
        n_heads * d,
        &mut bindings,
        "gemma4_attn_combine",
        "gemma4_attn_combine_q8x",
    )?;
    let combine = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &combine,
        &bindings,
        &[&u32_bytes(d), &u32_bytes(n_heads), &u32_bytes(chunks)],
        Grid::Threadgroups { groups: (n_heads, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// `out = gelu(g) * u` over `n` values.
pub fn geglu(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    g: &Tensor,
    u: &Tensor,
    out: &Tensor,
    n: usize,
) -> Result<()> {
    check_f32(&[g, u, out])?;
    ensure!(g.numel() >= n && u.numel() >= n && out.numel() >= n, "GeGLU of {n}");
    let pipeline = ctx.pipeline("gemma4_geglu", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[g.binding(), u.binding(), out.binding()],
        &[&u32_bytes(n)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Softmax router: per row the `k` most probable of `n_expert` experts and
/// their probabilities normalized over the `k`, times `down_scale[e]`.
#[allow(clippy::too_many_arguments)]
pub fn router(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    down_scale: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    m: usize,
    n_expert: usize,
    k: usize,
) -> Result<()> {
    check_f32(&[logits, down_scale, weights])?;
    ensure!(
        n_expert <= 256 && k <= 32 && k <= n_expert,
        "router of {n_expert}, top {k}"
    );
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * k, "selection");
    let pipeline = ctx.pipeline("gemma4_router", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), down_scale.binding(), sel.binding(), weights.binding()],
        &[&u32_bytes(n_expert), &u32_bytes(k)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (32, 1, 1) },
    )
}

/// Routed experts' gate and up (one tensor, each expert's `ff` gate rows
/// then its `ff` up rows) with GeGLU: `mid[i * used + s] = gelu(g) * u`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    mid: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    moe_gate_up_q8x(ctx, pass, gate_up, ff, x, sel, mid, m, used, None)
}

/// [`moe_gate_up`], with `q8` its Q5_K experts over `x` as int8 (codes
/// and pairs as [`quant_q8x`] writes them, `x` itself unread); other types
/// and a G16 GPU take `x`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_q8x(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    mid: &Tensor,
    m: usize,
    used: usize,
    q8: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    if let Some(ref gu) = gate_up.mlx {
        return crate::kernels::mlx_f32::moe_gate_up(
            ctx,
            pass,
            gu,
            gu,
            ff,
            x,
            sel,
            None,
            mid,
            m,
            used,
            true,
            crate::kernels::mlx_f32::MoeAct::GeGlu,
            0.0,
        );
    }
    check_f32(&[x, mid])?;
    ensure!(
        gate_up.rows.is_multiple_of(2 * ff),
        "gate/up rows {} of {ff}",
        gate_up.rows
    );
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * used, "selection");
    ensure!(
        mid.numel() >= m * used * ff && x.numel() >= m * gate_up.cols,
        "expert sizes"
    );
    let name = match gate_up.ty {
        GgmlType::Q8_0 => "gemma4_moe_gate_up_q8_0",
        GgmlType::Q5K => "gemma4_moe_gate_up_q5_k",
        GgmlType::Q6K => "gemma4_moe_gate_up_q6_k",
        GgmlType::Q4K => "gemma4_moe_gate_up_q4_k",
        GgmlType::Iq2Xxs => "gemma4_moe_gate_up_iq2_xxs",
        GgmlType::Iq2S => "gemma4_moe_gate_up_iq2_s",
        GgmlType::Bf16 => "gemma4_moe_gate_up_bf16",
        other => anyhow::bail!("no Gemma expert gate/up over {other:?}"),
    };
    // On a G16 GPU (an M4) IQ2_XXS takes the G16 kernel.
    let (name, rows_per_tg, threads_per_tg) = if ctx.g16()
        && gate_up.ty == GgmlType::Iq2Xxs
    {
        ("g16_moe_gate_up_iq2_xxs", G16_GATE_UP_ROWS_PER_TG, G16_GATE_UP_THREADS_PER_TG)
    } else {
        (name, 8, 256)
    };
    let mut bindings =
        vec![gate_up.t.binding(), x.binding(), sel.binding(), mid.binding()];
    let (name, rows_per_tg) = if gate_up.ty == GgmlType::Q5K && !ctx.g16() {
        let q5k_r2 = moe_q5k_r2_enabled();
        let q8_name = if q5k_r2 {
            "gemma4_moe_gate_up_q5_k_q8x_r2"
        } else {
            "gemma4_moe_gate_up_q5_k_q8x"
        };
        let chosen = q8_variant(q8, m, gate_up.cols, &mut bindings, name, q8_name)?;
        let rpt = if q5k_r2 && chosen == q8_name { 16 } else { rows_per_tg };
        (chosen, rpt)
    } else {
        (name, rows_per_tg)
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[
            &u32_bytes(gate_up.cols),
            &u32_bytes(ff),
            &u32_bytes(gate_up.row_bytes),
            &u32_bytes(used),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(rows_per_tg), m * used, 1),
            threadgroup: (threads_per_tg, 1, 1),
        },
    )
}

/// Opt-in override (`LILY_G4_MOE_Q5K_R2=1`) for the r2 variant of
/// `gemma4_moe_gate_up_q5_k_q8x` (default r1 keeps full WG count and lower GPRs
/// while retaining the packed int8 dot product).
fn moe_q5k_r2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LILY_G4_MOE_Q5K_R2").ok().as_deref() == Some("1")
    })
}

/// Subgroups per workgroup for `gemma4_moe_down_q8_0_i8` (`LILY_G4_MOE_DOWN_SG`
/// = `2`, `4`, or `8`; default `4` = 128 threads/WG for higher occupancy on
/// wide GPUs).
fn moe_down_q8_sg() -> usize {
    static SG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SG.get_or_init(|| match std::env::var("LILY_G4_MOE_DOWN_SG").ok().as_deref() {
        Some("2") => 2,
        Some("4") => 4,
        Some("8") => 8,
        _ => 4,
    })
}

/// Routed experts' down, weighted and summed: `out[i] = sum_s w[i][s]
/// down_{sel[i][s]} mid[i * used + s]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    mid: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    if let Some(ref d) = down.mlx {
        return crate::kernels::mlx_f32::moe_down(
            ctx,
            pass,
            d,
            hidden,
            mid,
            sel,
            Some(weights),
            None,
            out,
            m,
            used,
        );
    }
    check_f32(&[mid, weights, out])?;
    ensure!(down.rows.is_multiple_of(hidden), "down rows {} of {hidden}", down.rows);
    ensure!(
        out.numel() >= m * hidden && mid.numel() >= m * used * down.cols,
        "expert sizes"
    );
    let name = match down.ty {
        GgmlType::Q8_0 => "gemma4_moe_down_q8_0",
        GgmlType::Iq4Nl => "gemma4_moe_down_iq4_nl",
        GgmlType::Q5_0 => "gemma4_moe_down_q5_0",
        GgmlType::Q5_1 => "gemma4_moe_down_q5_1",
        GgmlType::Bf16 => "gemma4_moe_down_bf16",
        other => anyhow::bail!("no Gemma expert down over {other:?}"),
    };
    // IQ4_NL tasks are pairs of 32-value blocks read as 4-byte words.
    ensure!(
        (down.ty != GgmlType::Iq4Nl
            || down.cols.is_multiple_of(64) && down.row_bytes.is_multiple_of(4))
            && used <= 32,
        "expert down rows of {} values, {used} used",
        down.cols
    );
    let (name, rows_per_tg, threads_per_tg) = if ctx.g16() && down.ty == GgmlType::Iq4Nl
    {
        ("g16_moe_down_iq4_nl", G16_MOE_ROWS_PER_TG, G16_DOWN_THREADS_PER_TG)
    } else if cfg!(target_os = "linux")
        && down.ty == GgmlType::Q8_0
        && ctx.shader_int8()
    {
        let sg = moe_down_q8_sg();
        ("gemma4_moe_down_q8_0_i8", sg, sg * 32)
    } else {
        (name, 8, 256)
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            down.t.binding(),
            mid.binding(),
            sel.binding(),
            weights.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(down.cols),
            &u32_bytes(hidden),
            &u32_bytes(down.row_bytes),
            &u32_bytes(used),
        ],
        Grid::Threadgroups {
            groups: (hidden.div_ceil(rows_per_tg), m, 1),
            threadgroup: (threads_per_tg, 1, 1),
        },
    )
}

/// Output rows per subgroup for Linux `gemma4_moe_gate_up_iq2_xxs_xh`
/// (`LILY_GEMMA4_MOE_GU_IQ2_R`: `1`, `2`, or `4`; default `2`).
///
/// Measured bit-exact against `r1` across M5 Max, M4, and M1 (2026-12-20):
/// `r2` wins `1.04x-1.09x` on M5 Max (`Gemma-4-26B-A4B-IQ2_M d=7`: `186.0 ->
/// 188.8 tok/s`, `+1.5%`, identical digest), `1.69x-1.90x` on M4, and
/// `1.12x-1.16x` on M1.
#[cfg(target_os = "linux")]
fn moe_gu_iq2_r() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| match std::env::var("LILY_GEMMA4_MOE_GU_IQ2_R").ok().as_deref() {
        None | Some("") | Some("2") => 2,
        Some("4") => 4,
        Some("1") => 1,
        Some(other) => {
            eprintln!(
                "LILY_GEMMA4_MOE_GU_IQ2_R={other}: unknown value (expected 1, 2, or 4), using 1"
            );
            1
        }
    })
}

/// Maps the rows-per-subgroup factor to the corresponding Vulkan kernel name
/// and effective row stride (always `1` on macOS).
fn moe_gu_iq2_xh_kernel(r: usize) -> (&'static str, usize) {
    match r {
        #[cfg(target_os = "linux")]
        2 => ("gemma4_moe_gate_up_iq2_xxs_xh_r2", 2),
        #[cfg(target_os = "linux")]
        4 => ("gemma4_moe_gate_up_iq2_xxs_xh_r4", 4),
        _ => ("gemma4_moe_gate_up_iq2_xxs_xh", 1),
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_gate_up_xh_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &QWeight,
    ff: usize,
    xh: &Tensor,
    sel: &Tensor,
    mid: &Tensor,
    mid_h: &Tensor,
    m: usize,
    used: usize,
    r: usize,
) -> Result<()> {
    check_f32(&[mid])?;
    ensure!(
        xh.dtype() == DType::F16 && mid_h.dtype() == DType::F16,
        "f16 expert activations"
    );
    ensure!(
        gate_up.ty == GgmlType::Iq2Xxs,
        "f16-activation gate/up of {:?}",
        gate_up.ty
    );
    ensure!(
        gate_up.rows.is_multiple_of(2 * ff) && ff.is_multiple_of(32),
        "gate/up rows {} of {ff}",
        gate_up.rows
    );
    ensure!(sel.dtype() == DType::U32 && sel.numel() >= m * used, "selection");
    ensure!(
        mid.numel() >= m * used * ff
            && mid_h.numel() >= m * used * ff
            && xh.numel() >= m * gate_up.cols,
        "expert sizes"
    );
    let (name, r) = moe_gu_iq2_xh_kernel(r);
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate_up.t.binding(),
            xh.binding(),
            sel.binding(),
            mid.binding(),
            mid_h.binding(),
        ],
        &[
            &u32_bytes(gate_up.cols),
            &u32_bytes(ff),
            &u32_bytes(gate_up.row_bytes),
            &u32_bytes(used),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(8 * r), m * used, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// [`moe_gate_up`] for IQ2_XXS experts over `xh`, the input as f16 in the
/// IQ2_XXS dot's pairing (`deepseek4::x_f16_iq2`'s layout), half the
/// activation bytes a task; it also writes `mid_h`, mid as f16 in
/// [`moe_down_xh`]'s pairing.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_xh(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &QWeight,
    ff: usize,
    xh: &Tensor,
    sel: &Tensor,
    mid: &Tensor,
    mid_h: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    anyhow::ensure!(
        gate_up.mlx.is_none(),
        "gemma4::moe_gate_up_xh: MLX weights require F32 activations; use moe_gate_up"
    );
    #[cfg(target_os = "linux")]
    let r = moe_gu_iq2_r();
    #[cfg(not(target_os = "linux"))]
    let r = 1usize;
    moe_gate_up_xh_inner(ctx, pass, gate_up, ff, xh, sel, mid, mid_h, m, used, r)
}

#[cfg(all(test, target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn moe_gate_up_iq2_xxs_xh_with_r(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &QWeight,
    ff: usize,
    xh: &Tensor,
    sel: &Tensor,
    mid: &Tensor,
    mid_h: &Tensor,
    m: usize,
    used: usize,
    r: usize,
) -> Result<()> {
    moe_gate_up_xh_inner(ctx, pass, gate_up, ff, xh, sel, mid, mid_h, m, used, r)
}

/// Explicit override for output rows per subgroup in Linux
/// `gemma4_moe_down_iq4_nl_xh` (`LILY_GEMMA4_MOE_DOWN_IQ4_R`: `1`, `2`, or
/// `4`; unset selects the measured auto policy: on matrix-unit GPUs — the sole
/// default `!ctx.g16()` target, M5 Max — `1` at `m == 1`, `2` for `m = 2..=7`
/// (`1.08x`), and `4` for `m >= 8` (`1.09x-1.13x`, up to `554 GB/s`); `1` on
/// non-matrix GPUs reached via `LILY_G16_KERNELS=0`).
#[cfg(target_os = "linux")]
fn moe_down_iq4_r_override() -> Option<usize> {
    static R: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *R.get_or_init(|| match std::env::var("LILY_GEMMA4_MOE_DOWN_IQ4_R").ok().as_deref() {
        None | Some("") => None,
        Some("1") => Some(1),
        Some("2") => Some(2),
        Some("4") => Some(4),
        Some(other) => {
            eprintln!(
                "LILY_GEMMA4_MOE_DOWN_IQ4_R={other}: unknown value (expected 1, 2, or 4), using 1"
            );
            Some(1)
        }
    })
}

#[cfg(target_os = "linux")]
fn moe_down_iq4_r(ctx: &MetalContext, m: usize) -> usize {
    moe_down_iq4_r_override().unwrap_or_else(|| {
        if !ctx.matrix_units() || m <= 1 {
            1
        } else if m >= 8 {
            4
        } else {
            2
        }
    })
}

/// Maps the rows-per-subgroup factor to the corresponding Vulkan kernel name
/// and effective row stride (always `1` on macOS).
fn moe_down_iq4_xh_kernel(r: usize) -> (&'static str, usize) {
    match r {
        #[cfg(target_os = "linux")]
        2 => ("gemma4_moe_down_iq4_nl_xh_r2", 2),
        #[cfg(target_os = "linux")]
        4 => ("gemma4_moe_down_iq4_nl_xh_r4", 4),
        _ => ("gemma4_moe_down_iq4_nl_xh", 1),
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_down_iq4_nl_xh_inner(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    mid_h: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    m: usize,
    used: usize,
    r: usize,
) -> Result<()> {
    check_f32(&[weights, out])?;
    ensure!(mid_h.dtype() == DType::F16, "f16 expert activations");
    ensure!(
        down.ty == GgmlType::Iq4Nl
            && down.rows.is_multiple_of(hidden)
            && down.cols.is_multiple_of(64)
            && down.row_bytes.is_multiple_of(4)
            && used <= 32,
        "f16-activation down of {:?}",
        down.ty
    );
    ensure!(
        out.numel() >= m * hidden && mid_h.numel() >= m * used * down.cols,
        "expert sizes"
    );
    let (name, r) = moe_down_iq4_xh_kernel(r);
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            down.t.binding(),
            mid_h.binding(),
            sel.binding(),
            weights.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(down.cols),
            &u32_bytes(hidden),
            &u32_bytes(down.row_bytes),
            &u32_bytes(used),
        ],
        Grid::Threadgroups {
            groups: (hidden.div_ceil(8 * r), m, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// [`moe_down`] for IQ4_NL experts over `mid_h`, mid as f16 in the IQ4_NL
/// dot's pairing (of each 32 values, word j holds values j and j + 16;
/// [`moe_gate_up_xh`] writes it).
#[allow(clippy::too_many_arguments)]
pub fn moe_down_xh(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    mid_h: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    anyhow::ensure!(
        down.mlx.is_none(),
        "gemma4::moe_down_xh: MLX weights require F32 activations; use moe_down"
    );
    #[cfg(target_os = "linux")]
    let r = moe_down_iq4_r(ctx, m);
    #[cfg(not(target_os = "linux"))]
    let r = 1usize;
    moe_down_iq4_nl_xh_inner(
        ctx, pass, down, hidden, mid_h, sel, weights, out, m, used, r,
    )
}

#[cfg(all(test, target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn moe_down_iq4_nl_xh_with_r(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    mid_h: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    m: usize,
    used: usize,
    r: usize,
) -> Result<()> {
    moe_down_iq4_nl_xh_inner(
        ctx, pass, down, hidden, mid_h, sel, weights, out, m, used, r,
    )
}

/// Scratch of [`moe_grouped`] for runs of up to `pairs` routed pairs. A clone
/// shares the tensors.
#[derive(Clone)]
pub struct MoeGroupScratch {
    pairs: Tensor,
    tiles: Tensor,
    tile_count: Tensor,
    /// The run's expert input as bfloat (matrix units only).
    xb: Tensor,
    /// f32 `[pairs][2 ff]`: the fused gate/up GEMM's output.
    gate_up: Tensor,
    /// bfloat `[pairs][ff]` (f32 without matrix units): the down GEMM's
    /// operand.
    mid: Tensor,
    /// f32 `[pairs][hidden]`.
    down: Tensor,
}

impl MoeGroupScratch {
    pub fn new(
        ctx: &MetalContext,
        rows: usize,
        used: usize,
        experts: usize,
        ff: usize,
        hidden: usize,
    ) -> Result<Self> {
        let pool =
            Tensor::zeros(ctx, &[Self::pool_len(rows, used, ff, hidden)], DType::F32)?;
        Self::in_pool(ctx, rows, used, experts, ff, hidden, &pool)
    }

    /// f32 values of the gate/up and down outputs for `rows` rows: what
    /// [`Self::in_pool`] takes of its pool.
    pub fn pool_len(rows: usize, used: usize, ff: usize, hidden: usize) -> usize {
        rows * used * (2 * ff + hidden)
    }

    /// The scratch with its f32 gate/up and down outputs at the start of
    /// `pool` (at least [`Self::pool_len`] values), which a caller may
    /// share with buffers that are dead while the experts run.
    pub fn in_pool(
        ctx: &MetalContext,
        rows: usize,
        used: usize,
        experts: usize,
        ff: usize,
        hidden: usize,
        pool: &Tensor,
    ) -> Result<Self> {
        let pairs = rows * used;
        let tile_rows = if !ctx.matrix_units() && ctx.matrix8_f16() { 32 } else { 64 };
        let max_tiles = pairs.div_ceil(tile_rows) + experts;
        ensure!(
            pool.dtype() == DType::F32
                && pool.numel() >= Self::pool_len(rows, used, ff, hidden),
            "grouped MoE pool of {}",
            pool.numel()
        );
        Ok(Self {
            pairs: Tensor::zeros(ctx, &[pairs], DType::U32)?,
            tiles: Tensor::zeros(ctx, &[3 * max_tiles], DType::U32)?,
            tile_count: Tensor::zeros(ctx, &[1], DType::U32)?,
            // Without matrix units the GEMMs take f32 operands: no bfloat
            // input, an f32 `mid`.
            xb: if ctx.matrix_units() {
                Tensor::zeros(ctx, &[rows * hidden], DType::BF16)?
            } else {
                Tensor::zeros(ctx, &[2], DType::BF16)?
            },
            gate_up: pool.view(0, &[pairs * 2 * ff])?,
            mid: Tensor::zeros(
                ctx,
                &[pairs * ff],
                if ctx.matrix_units() { DType::BF16 } else { DType::F32 },
            )?,
            down: pool.view(pairs * 2 * ff, &[pairs * hidden])?,
        })
    }
}

/// The routed experts of a run of `m` rows grouped by expert, on the
/// matrix units (operands rounded to bfloat): `out[i] = sum_s w[i][s]
/// down_e(gelu(g) * u)`, `[g; u] = gate_up_e x[i]` (each expert's `ff`
/// gate rows, then its `ff` up rows).
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &QWeight,
    down: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    sc: &MoeGroupScratch,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    moe_grouped_slotted(
        ctx, pass, gate_up, down, ff, x, sel, weights, out, sc, None, m, used, experts,
    )
}

/// Whether GGUF grouped MoE INT8 NAX (`gemma4_gemm_moe_i8_*`) supports weight
/// type `ty` with input width `k`.
pub(crate) fn moe_i8_takes(ty: GgmlType, k: usize) -> bool {
    match ty {
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => {
            k >= 256 && k.is_multiple_of(256)
        }
        GgmlType::Q8_0 => k >= 32 && k.is_multiple_of(32),
        _ => false,
    }
}

/// Quantizes F32 `x [m, k]` into row-major `MAT_I8_G32` (`aq` at offset 0,
/// `vec2(sx, qsum)` meta at offset `m * k` bytes) inside `out_i8`.
pub(crate) fn quant_f32_to_i8_g32_moe_qs(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    out_i8: &Tensor,
    m: usize,
    k: usize,
) -> Result<()> {
    check_f32(&[x])?;
    ensure!(
        m > 0 && k >= 32 && k.is_multiple_of(32),
        "gemma4 quant_i8_moe invalid shape {m}x{k}"
    );
    let need = m
        .checked_mul(k)
        .and_then(|aq| aq.checked_add(m.checked_mul(k / 32)?.checked_mul(8)?))
        .ok_or_else(|| anyhow::anyhow!("gemma4 quant_i8_moe size overflow {m}x{k}"))?;
    ensure!(
        x.numel() >= m * k && out_i8.byte_len() >= need,
        "gemma4 quant_i8_moe buffer too small for {m}x{k} (need {need}, got {})",
        out_i8.byte_len()
    );
    ensure!(
        x.binding().1.is_multiple_of(4) && out_i8.binding().1.is_multiple_of(4),
        "gemma4 quant_i8_moe buffers must be 4-byte aligned"
    );
    let groups = k / 32;
    let p =
        ctx.pipeline("gemma4_quant_f32_to_i8_g32_moe_qs", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[x.binding(), out_i8.binding()],
        &[&u32_bytes(m), &u32_bytes(k)],
        Grid::Threadgroups {
            groups: (groups.div_ceil(16), m.min(32768), m.div_ceil(32768)),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Fused weighted GeGLU -> `MAT_I8_G32` (`aq` at offset 0, `vec2(sx, qsum)`
/// meta at offset `pairs * ff` bytes) directly inside `out_i8`.
pub(crate) fn moe_geglu_to_i8_g32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &Tensor,
    weights: &Tensor,
    out_i8: &Tensor,
    ff: usize,
    pairs: usize,
) -> Result<()> {
    check_f32(&[gate_up, weights])?;
    ensure!(
        pairs > 0 && ff >= 32 && ff.is_multiple_of(32),
        "gemma4 moe_geglu_to_i8 invalid shape {pairs}x{ff}"
    );
    let need = pairs
        .checked_mul(ff)
        .and_then(|aq| aq.checked_add(pairs.checked_mul(ff / 32)?.checked_mul(8)?))
        .ok_or_else(|| {
            anyhow::anyhow!("gemma4 moe_geglu_to_i8 size overflow {pairs}x{ff}")
        })?;
    ensure!(
        gate_up.numel() >= pairs * 2 * ff
            && weights.numel() >= pairs
            && out_i8.byte_len() >= need,
        "gemma4 moe_geglu_to_i8 buffer too small for {pairs}x{ff}"
    );
    ensure!(
        gate_up.binding().1.is_multiple_of(4) && out_i8.binding().1.is_multiple_of(4),
        "gemma4 moe_geglu_to_i8 buffers must be 4-byte aligned"
    );
    let groups = ff / 32;
    let p = ctx.pipeline("gemma4_moe_geglu_to_i8_g32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &p,
        &[gate_up.binding(), weights.binding(), out_i8.binding()],
        &[&u32_bytes(ff), &u32_bytes(pairs)],
        Grid::Threadgroups {
            groups: (groups.div_ceil(16), pairs.min(32768), pairs.div_ceil(32768)),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Dispatches one grouped MoE INT8 NAX GEMM (`gemma4_gemm_moe_i8_*`) reading
/// `MAT_I8_G32` activations `x_i8` (with `a_row_cap` rows before `meta`) and
/// writing F32 `y[pairs[k], n]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_moe_i8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x_i8: &Tensor,
    y: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    max_tiles: usize,
    n: usize,
    x_shift: usize,
    a_row_cap: usize,
) -> Result<()> {
    ensure!(
        moe_i8_takes(w.ty, w.cols),
        "gemma4 gemm_moe_i8 unsupported type {:?} with K={}",
        w.ty,
        w.cols
    );
    ensure!(
        w.ty.row_bytes(w.cols).ok() == Some(w.row_bytes)
            && w.t.binding().1.is_multiple_of(2),
        "gemma4 gemm_moe_i8 weight layout/alignment mismatch"
    );
    check_f32(&[y])?;
    ensure!(
        x_i8.binding().1.is_multiple_of(4) && y.binding().1.is_multiple_of(4),
        "gemma4 gemm_moe_i8 buffer alignment mismatch"
    );
    let name = match w.ty {
        GgmlType::Q4K => "gemma4_gemm_moe_i8_q4_k",
        GgmlType::Q5K => "gemma4_gemm_moe_i8_q5_k",
        GgmlType::Q6K => "gemma4_gemm_moe_i8_q6_k",
        GgmlType::Q8_0 => "gemma4_gemm_moe_i8_q8_0",
        other => anyhow::bail!("no gemma4_gemm_moe_i8 kernel for {other:?}"),
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[
            x_i8.binding(),
            w.t.binding(),
            y.binding(),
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

/// Dispatches fused grouped MoE INT8 NAX Gate+Up GEMM + weighted F32 GeGLU +
/// direct `MAT_I8_G32` quantization (`gemma4_gemm_moe_gu_i8_*`), reading
/// `MAT_I8_G32` activations `x_i8` (with `a_row_cap` rows before `meta`) and
/// writing quantized `w[p] * (gelu(gate) * up)` directly into `out_i8` (with
/// `out_row_cap` rows before `meta`) for the Down grouped INT8 GEMM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_moe_gu_i8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x_i8: &Tensor,
    weights: &Tensor,
    out_i8: &Tensor,
    pairs: &Tensor,
    tiles: &Tensor,
    tile_count: &Tensor,
    max_tiles: usize,
    ff: usize,
    x_shift: usize,
    a_row_cap: usize,
    out_row_cap: usize,
) -> Result<()> {
    ensure!(
        ctx.matrix16_int8(),
        "gemma4 gemm_moe_gu_i8 requires 16x16x16 INT8/UINT8 cooperative matrices"
    );
    ensure!(
        moe_i8_takes(w.ty, w.cols),
        "gemma4 gemm_moe_gu_i8 unsupported type {:?} with K={}",
        w.ty,
        w.cols
    );
    ensure!(
        ff >= 32
            && ff.is_multiple_of(32)
            && a_row_cap > 0
            && out_row_cap > 0
            && max_tiles > 0,
        "gemma4 gemm_moe_gu_i8 invalid shape ff={ff} a_rows={a_row_cap} out_rows={out_row_cap} tiles={max_tiles}"
    );
    let two_ff = ff
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("gemma4 gemm_moe_gu_i8 2*ff overflow"))?;
    ensure!(
        w.layout == crate::kernels::glm53::QWeightLayout::RowMajor
            && w.rows >= two_ff
            && w.ty.row_bytes(w.cols).ok() == Some(w.row_bytes)
            && w.t.binding().1.is_multiple_of(2),
        "gemma4 gemm_moe_gu_i8 weight layout/alignment mismatch"
    );
    check_f32(&[weights])?;
    let tiles_need = max_tiles
        .checked_mul(3)
        .ok_or_else(|| anyhow::anyhow!("gemma4 gemm_moe_gu_i8 tiles overflow"))?;
    ensure!(
        pairs.dtype() == DType::U32
            && tiles.dtype() == DType::U32
            && tile_count.dtype() == DType::U32
            && pairs.numel() >= out_row_cap
            && tiles.numel() >= tiles_need
            && tile_count.numel() >= 1,
        "gemma4 gemm_moe_gu_i8 routing/tile buffer mismatch"
    );
    let x_need = a_row_cap
        .checked_mul(w.cols)
        .and_then(|aq| {
            aq.checked_add(a_row_cap.checked_mul(w.cols / 32)?.checked_mul(8)?)
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "gemma4 gemm_moe_gu_i8 input size overflow {a_row_cap}x{}",
                w.cols
            )
        })?;
    let out_need = out_row_cap
        .checked_mul(ff)
        .and_then(|aq| {
            aq.checked_add(out_row_cap.checked_mul(ff / 32)?.checked_mul(8)?)
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "gemma4 gemm_moe_gu_i8 output size overflow {out_row_cap}x{ff}"
            )
        })?;
    ensure!(
        x_i8.byte_len() >= x_need
            && weights.numel() >= out_row_cap
            && out_i8.byte_len() >= out_need,
        "gemma4 gemm_moe_gu_i8 buffer too small for {out_row_cap}x{ff}"
    );
    ensure!(
        x_i8.binding().1.is_multiple_of(4)
            && weights.binding().1.is_multiple_of(4)
            && out_i8.binding().1.is_multiple_of(4),
        "gemma4 gemm_moe_gu_i8 buffer alignment mismatch"
    );
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint(
            out_i8,
            x_i8,
            "gemma4 gemm_moe_gu_i8 out_i8/x_i8",
        )?;
        crate::kernels::ensure_disjoint(
            out_i8,
            &w.t,
            "gemma4 gemm_moe_gu_i8 out_i8/w",
        )?;
        crate::kernels::ensure_disjoint(
            out_i8,
            weights,
            "gemma4 gemm_moe_gu_i8 out_i8/weights",
        )?;
        crate::kernels::ensure_disjoint(
            out_i8,
            pairs,
            "gemma4 gemm_moe_gu_i8 out_i8/pairs",
        )?;
        crate::kernels::ensure_disjoint(
            out_i8,
            tiles,
            "gemma4 gemm_moe_gu_i8 out_i8/tiles",
        )?;
        crate::kernels::ensure_disjoint(
            out_i8,
            tile_count,
            "gemma4 gemm_moe_gu_i8 out_i8/tile_count",
        )?;
    }
    let name = match w.ty {
        GgmlType::Q4K => "gemma4_gemm_moe_gu_i8_q4_k",
        GgmlType::Q5K => "gemma4_gemm_moe_gu_i8_q5_k",
        GgmlType::Q6K => "gemma4_gemm_moe_gu_i8_q6_k",
        GgmlType::Q8_0 => "gemma4_gemm_moe_gu_i8_q8_0",
        other => anyhow::bail!("no gemma4_gemm_moe_gu_i8 kernel for {other:?}"),
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipeline,
        &[
            x_i8.binding(),
            w.t.binding(),
            out_i8.binding(),
            pairs.binding(),
            tiles.binding(),
            tile_count.binding(),
            weights.binding(),
        ],
        &[
            &u32_bytes(ff),
            &u32_bytes(w.cols),
            &u32_bytes(w.row_bytes),
            &u32_bytes(x_shift),
            &u32_bytes(a_row_cap),
            &u32_bytes(out_row_cap),
        ],
        Grid::Threadgroups {
            groups: (ff / 32, max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Like [`moe_grouped`], with an optional `(slot_of, n_slots)` expert-cache
/// remapping table so `gate_up` and `down` can live in a shared slab of
/// `n_slots` slots while `sel` carries global expert ids `0..experts`.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_slotted(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_up: &QWeight,
    down: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    out: &Tensor,
    sc: &MoeGroupScratch,
    slot_of: Option<(&Tensor, usize)>,
    m: usize,
    used: usize,
    experts: usize,
) -> Result<()> {
    check_f32(&[x, weights, out])?;
    let hidden = gate_up.cols;
    let pairs = m * used;
    let mu = ctx.matrix_units();
    let i8_moe = cfg!(target_os = "linux")
        && crate::kernels::moe_dispatch::int8_moe_gguf_enabled(
            crate::kernels::linear::GpuCaps::from_ctx(ctx),
        );
    let i8_bytes = |rows: usize, cols: usize| -> Option<usize> {
        rows.checked_mul(cols)?
            .checked_add(rows.checked_mul(cols / 32)?.checked_mul(8)?)
    };
    let gu_i8 = i8_moe
        && gate_up.mlx.is_none()
        && gate_up.layout == crate::kernels::glm53::QWeightLayout::RowMajor
        && moe_i8_takes(gate_up.ty, hidden)
        && gate_up.ty.row_bytes(hidden).ok() == Some(gate_up.row_bytes)
        && gate_up.t.binding().1.is_multiple_of(2)
        && x.binding().1.is_multiple_of(4)
        && sc.xb.binding().1.is_multiple_of(4)
        && sc.gate_up.binding().1.is_multiple_of(4)
        && i8_bytes(m, hidden).is_some_and(|need| sc.xb.byte_len() >= need);
    let dn_i8 = i8_moe
        && down.mlx.is_none()
        && down.layout == crate::kernels::glm53::QWeightLayout::RowMajor
        && moe_i8_takes(down.ty, ff)
        && down.ty.row_bytes(ff).ok() == Some(down.row_bytes)
        && down.t.binding().1.is_multiple_of(2)
        && sc.mid.binding().1.is_multiple_of(4)
        && sc.down.binding().1.is_multiple_of(4)
        && i8_bytes(pairs, ff).is_some_and(|need| sc.mid.byte_len() >= need);
    let can_m8 = !mu && ctx.matrix8_f16();
    let pingpong = can_m8 && crate::kernels::glm53::m8_pingpong_enabled();
    let gu_m8 = can_m8
        .then(|| {
            if pingpong {
                crate::kernels::inkling2::sgemm_moe_m8_t32_name(gate_up.ty)
            } else {
                None
            }
            .or_else(|| crate::kernels::inkling2::sgemm_moe_m8_name(gate_up.ty))
        })
        .flatten();
    let dn_m8 = can_m8
        .then(|| {
            if pingpong {
                crate::kernels::inkling2::sgemm_moe_m8_t32_name(down.ty)
            } else {
                None
            }
            .or_else(|| crate::kernels::inkling2::sgemm_moe_m8_name(down.ty))
        })
        .flatten();
    let tiles_32 = pairs.div_ceil(32) + experts;
    let tile_rows =
        if gu_m8.is_some() && dn_m8.is_some() && sc.tiles.numel() >= 3 * tiles_32 {
            32
        } else {
            64
        };
    ensure!(
        sc.pairs.numel() >= pairs && (!mu || gu_i8 || sc.xb.numel() >= m * hidden),
        "grouped MoE scratch"
    );
    ensure!(used.is_power_of_two(), "experts used {used}");
    let expected_slots = slot_of.map_or(experts, |(_, n_slots)| n_slots);
    ensure!(
        hidden.is_multiple_of(64)
            && ff.is_multiple_of(64)
            && gate_up.rows == expected_slots * 2 * ff
            && down.cols == ff
            && down.rows == expected_slots * hidden,
        "grouped experts of {ff} x {hidden} (expected {expected_slots} slots)"
    );
    let outputs =
        GroupTiles { pairs: &sc.pairs, tiles: &sc.tiles, tile_count: &sc.tile_count };
    let max_tiles = outputs.dispatch(
        ctx,
        pass,
        sel,
        slot_of,
        pairs,
        experts,
        tile_rows,
        Grouping::Fixed,
    )?;
    if gu_i8 {
        quant_f32_to_i8_g32_moe_qs(ctx, pass, x, &sc.xb, m, hidden)?;
    } else if mu {
        crate::kernels::glm53::to_bf16(ctx, pass, x, &sc.xb, m * hidden)?;
    }
    pass.memory_barrier()?;
    let gemm = |w: &QWeight,
                x: &Tensor,
                y: &Tensor,
                n: usize,
                x_shift: usize,
                m8: Option<&'static str>|
     -> Result<()> {
        let name = if let Some(name) = m8 {
            name
        } else {
            match (w.ty, mu) {
                (GgmlType::Iq2Xxs, true) => "gemma4_gemm_moe_iq2_xxs",
                (GgmlType::Iq2S, true) => "gemma4_gemm_moe_iq2_s",
                (GgmlType::Q5K, true) => "gemma4_gemm_moe_q5_k",
                (GgmlType::Q6K, true) => "gemma4_gemm_moe_q6_k",
                (GgmlType::Q4K, true) => "gemma4_gemm_moe_q4_k",
                (GgmlType::Iq4Nl, true) => "gemma4_gemm_moe_iq4_nl",
                (GgmlType::Q5_0, true) => "gemma4_gemm_moe_q5_0",
                (GgmlType::Q5_1, true) => "gemma4_gemm_moe_q5_1",
                (GgmlType::Q8_0, true) => "gemma4_gemm_moe_q8_0",
                (GgmlType::Bf16, true) => "gemma4_gemm_moe_bf16",
                (GgmlType::Iq2Xxs, false) => "sgemm_moe_iq2_xxs",
                (GgmlType::Iq2S, false) => "sgemm_moe_iq2_s",
                (GgmlType::Q5K, false) => "sgemm_moe_q5_k",
                (GgmlType::Q6K, false) => "sgemm_moe_q6_k",
                (GgmlType::Q4K, false) => "sgemm_moe_q4_k",
                (GgmlType::Iq4Nl, false) => "sgemm_moe_iq4_nl",
                (GgmlType::Q5_0, false) => "sgemm_moe_q5_0",
                (GgmlType::Q5_1, false) => "sgemm_moe_q5_1",
                (GgmlType::Q8_0, false) => "sgemm_moe_q8_0",
                (GgmlType::Bf16, false) => "sgemm_moe_bf16",
                (other, _) => {
                    anyhow::bail!("no grouped Gemma expert GEMM over {other:?}")
                }
            }
        };
        let (tile_n, threads) =
            if mu || name.ends_with("_t32") { (64, 128) } else { (128, 256) };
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
            ],
            Grid::Threadgroups {
                groups: (n.div_ceil(tile_n), max_tiles, 1),
                threadgroup: (threads, 1, 1),
            },
        )
    };
    let x_shift = used.trailing_zeros() as usize;
    let fused_gu_i8 = gu_i8
        && dn_i8
        && crate::env_tuning::knobs().int8_moe_gu_fuse
        && weights.binding().1.is_multiple_of(4);
    if fused_gu_i8 {
        gemm_moe_gu_i8(
            ctx,
            pass,
            gate_up,
            &sc.xb,
            weights,
            &sc.mid,
            &sc.pairs,
            &sc.tiles,
            &sc.tile_count,
            max_tiles,
            ff,
            x_shift,
            m,
            pairs,
        )?;
    } else {
        if gu_i8 {
            gemm_moe_i8(
                ctx,
                pass,
                gate_up,
                &sc.xb,
                &sc.gate_up,
                &sc.pairs,
                &sc.tiles,
                &sc.tile_count,
                max_tiles,
                2 * ff,
                x_shift,
                m,
            )?;
        } else {
            let xin = if mu { &sc.xb } else { x };
            gemm(gate_up, xin, &sc.gate_up, 2 * ff, x_shift, gu_m8)?;
        }
        pass.memory_barrier()?;
        if dn_i8 {
            moe_geglu_to_i8_g32(ctx, pass, &sc.gate_up, weights, &sc.mid, ff, pairs)?;
        } else {
            let geglu = ctx.pipeline(
                if mu { "gemma4_moe_geglu" } else { "gemma4_moe_geglu_f32" },
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &geglu,
                &[sc.gate_up.binding(), weights.binding(), sc.mid.binding()],
                &[&u32_bytes(ff)],
                Grid::Threads { grid: (ff, pairs, 1), threadgroup: (64, 1, 1) },
            )?;
        }
    }
    pass.memory_barrier()?;
    if dn_i8 {
        gemm_moe_i8(
            ctx,
            pass,
            down,
            &sc.mid,
            &sc.down,
            &sc.pairs,
            &sc.tiles,
            &sc.tile_count,
            max_tiles,
            hidden,
            0,
            pairs,
        )?;
    } else {
        gemm(down, &sc.mid, &sc.down, hidden, 0, dn_m8)?;
    }
    pass.memory_barrier()?;
    let combine = ctx.pipeline("gemma4_moe_combine", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &combine,
        &[sc.down.binding(), out.binding()],
        &[&u32_bytes(hidden), &u32_bytes(used)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Threads of a row kernel: four values a thread.
fn row_threads(n: usize) -> Result<usize> {
    ensure!(n.is_multiple_of(4) && n <= 4096, "row of {n} values");
    Ok(n / 4)
}

/// The attention sublayer's end and the FFN's inputs, `m` rows of `n`:
/// `r = rmsnorm(a) w_post + x`, `o_j = rmsnorm(r) w_j`.
#[allow(clippy::too_many_arguments)]
pub fn post_attn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w_post: &Tensor,
    x: &Tensor,
    r: &Tensor,
    w: [&Tensor; 3],
    o: [&Tensor; 3],
    m: usize,
    n: usize,
    eps: f32,
) -> Result<()> {
    post_attn_q8x(ctx, pass, a, w_post, x, r, w, o, m, n, eps, [None, None], None)
}

/// [`post_attn`], with `q8[0]` also writing `o[0]` (the dense MLP's input)
/// and `q8[1]` `o[1]` (the routed experts') as [`quant_q8x`] does, and
/// `xh` `o[1]` as f16 in the IQ2_XXS dot's pairing ([`moe_gate_up_xh`]'s
/// input; `gemma4_half.glsl`: clamped to +-65504, a NaN stays NaN).
#[allow(clippy::too_many_arguments)]
pub fn post_attn_q8x(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w_post: &Tensor,
    x: &Tensor,
    r: &Tensor,
    w: [&Tensor; 3],
    o: [&Tensor; 3],
    m: usize,
    n: usize,
    eps: f32,
    q8: [Option<(&Tensor, &Tensor)>; 2],
    xh: Option<&Tensor>,
) -> Result<()> {
    check_f32(&[a, w_post, x, r, w[0], w[1], w[2], o[0], o[1], o[2]])?;
    ensure!(
        [a, x, r, o[0], o[1], o[2]].iter().all(|t| t.numel() >= m * n),
        "post_attn of {m} x {n}"
    );
    let threads = row_threads(n)?;
    let mut bindings = vec![
        a.binding(),
        w_post.binding(),
        x.binding(),
        r.binding(),
        w[0].binding(),
        w[1].binding(),
        w[2].binding(),
        o[0].binding(),
        o[1].binding(),
        o[2].binding(),
    ];
    // Both pairs and the f16 output bound (an unused one as another
    // buffer), a mask of the written ones.
    if let Some(xh) = xh {
        ensure!(
            xh.dtype() == DType::F16 && xh.numel() >= m * n && n.is_multiple_of(8),
            "f16 output of {m} x {n}"
        );
    }
    let Some(any) = q8[0].or(q8[1]).or(xh.map(|t| (t, t))) else {
        let pipeline = ctx.pipeline("gemma4_post_attn", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &bindings,
            &[&u32_bytes(n), &f32_bytes(eps)],
            Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (threads, 1, 1) },
        );
    };
    let mut mask = 0;
    for (j, pair) in q8.iter().enumerate() {
        match pair {
            Some(pair) => {
                mask |= 1 << j;
                q8_variant(Some(*pair), m, n, &mut bindings, "", "")?;
            }
            None => bindings.extend([any.0.binding(), any.1.binding()]),
        }
    }
    if xh.is_some() {
        mask |= 4;
    }
    bindings.push(xh.unwrap_or(any.0).binding());
    let pipeline = ctx.pipeline("gemma4_post_attn_q8x", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[&u32_bytes(n), &f32_bytes(eps), &u32_bytes(mask)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (threads, 1, 1) },
    )
}

/// The FFN's end, `m` rows of `n`: `x = (rmsnorm(rmsnorm(m1) w1 +
/// rmsnorm(m2) w2) w + r) * layer_scale[0]`, and with `next = (w, h)`
/// also `h = rmsnorm(x) w` (the next layer's input, or the head's).
#[allow(clippy::too_many_arguments)]
pub fn ffn_out(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    m1: &Tensor,
    m2: &Tensor,
    w: [&Tensor; 3],
    r: &Tensor,
    layer_scale: &Tensor,
    x: &Tensor,
    next: Option<(&Tensor, &Tensor)>,
    m: usize,
    n: usize,
    eps: f32,
) -> Result<()> {
    ffn_out_q8x(ctx, pass, m1, m2, w, r, layer_scale, x, next, m, n, eps, None)
}

/// [`ffn_out`], with `q8` also writing the next layer's input as
/// [`quant_q8x`] does (with `next`).
#[allow(clippy::too_many_arguments)]
pub fn ffn_out_q8x(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    m1: &Tensor,
    m2: &Tensor,
    w: [&Tensor; 3],
    r: &Tensor,
    layer_scale: &Tensor,
    x: &Tensor,
    next: Option<(&Tensor, &Tensor)>,
    m: usize,
    n: usize,
    eps: f32,
    q8: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    check_f32(&[m1, m2, w[0], w[1], w[2], r, layer_scale, x])?;
    ensure!(q8.is_none() || next.is_some(), "int8 output without a next input");
    ensure!([m1, m2, r, x].iter().all(|t| t.numel() >= m * n), "ffn_out of {m} x {n}");
    if let Some((wn, h)) = next {
        check_f32(&[wn, h])?;
        ensure!(h.numel() >= m * n, "ffn_out's next input");
    }
    let threads = row_threads(n)?;
    let (wn, h) = next.unwrap_or((x, x));
    let mut bindings = vec![
        m1.binding(),
        m2.binding(),
        w[0].binding(),
        w[1].binding(),
        w[2].binding(),
        r.binding(),
        layer_scale.binding(),
        x.binding(),
        wn.binding(),
        h.binding(),
    ];
    let name =
        q8_variant(q8, m, n, &mut bindings, "gemma4_ffn_out", "gemma4_ffn_out_q8x")?;
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[&u32_bytes(n), &f32_bytes(eps), &u32_bytes(usize::from(next.is_some()))],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (threads, 1, 1) },
    )
}

/// The draft model's FFN end, `m` rows of `n`: `x = (rmsnorm(f) w + r) *
/// layer_scale[0]`, and with `next = (w, h)` also `h = rmsnorm(x) w`.
#[allow(clippy::too_many_arguments)]
pub fn ffn_out1(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    f: &Tensor,
    w: &Tensor,
    r: &Tensor,
    layer_scale: &Tensor,
    x: &Tensor,
    next: Option<(&Tensor, &Tensor)>,
    m: usize,
    n: usize,
    eps: f32,
) -> Result<()> {
    check_f32(&[f, w, r, layer_scale, x])?;
    ensure!([f, r, x].iter().all(|t| t.numel() >= m * n), "ffn_out1 of {m} x {n}");
    let threads = row_threads(n)?;
    let (wn, h) = next.unwrap_or((x, x));
    check_f32(&[wn, h])?;
    let pipeline = ctx.pipeline("gemma4_ffn_out1", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            f.binding(),
            w.binding(),
            r.binding(),
            layer_scale.binding(),
            x.binding(),
            wn.binding(),
            h.binding(),
        ],
        &[&u32_bytes(n), &f32_bytes(eps), &u32_bytes(usize::from(next.is_some()))],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (threads, 1, 1) },
    )
}

/// Copies the first `n` 32-bit words of `src` to `dst`.
pub fn copy(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &Tensor,
    n: usize,
) -> Result<()> {
    ensure!(src.byte_len() >= 4 * n && dst.byte_len() >= 4 * n, "copy of {n} words");
    let pipeline = ctx.pipeline("gemma4_copy", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), dst.binding()],
        &[],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// `h = rmsnorm(x) w`, `m` rows of `n`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    h: &Tensor,
    m: usize,
    n: usize,
    eps: f32,
) -> Result<()> {
    rmsnorm_q8x(ctx, pass, x, w, h, m, n, eps, None)
}

/// [`rmsnorm`], with `q8` also writing `h` as [`quant_q8x`] does.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_q8x(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    h: &Tensor,
    m: usize,
    n: usize,
    eps: f32,
    q8: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    check_f32(&[x, w, h])?;
    ensure!(x.numel() >= m * n && h.numel() >= m * n, "rmsnorm of {m} x {n}");
    let threads = row_threads(n)?;
    let mut bindings = vec![x.binding(), w.binding(), h.binding()];
    let name =
        q8_variant(q8, m, n, &mut bindings, "gemma4_rmsnorm", "gemma4_rmsnorm_q8x")?;
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[&u32_bytes(n), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (threads, 1, 1) },
    )
}

/// The kernel `name` or, with `q8`, its `_q8x` variant (its codes and
/// scales appended to the bindings), checked for `m` rows of `n`.
fn q8_variant<'a>(
    q8: Option<(&'a Tensor, &'a Tensor)>,
    m: usize,
    n: usize,
    bindings: &mut Vec<(&'a crate::metal::GpuBuffer, usize)>,
    name: &'static str,
    q8_name: &'static str,
) -> Result<&'static str> {
    let Some((codes, ds)) = q8 else { return Ok(name) };
    check_f32(&[ds])?;
    ensure!(
        n.is_multiple_of(32) && codes.byte_len() >= m * n && ds.numel() >= m * n / 16,
        "int8 output of {m} x {n}"
    );
    bindings.push(codes.binding());
    bindings.push(ds.binding());
    Ok(q8_name)
}

/// `x = c tanh(x / c)` over `n` values in place.
pub fn softcap(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    n: usize,
    c: f32,
) -> Result<()> {
    check_f32(&[x])?;
    ensure!(x.numel() >= n, "softcap of {n}");
    let pipeline = ctx.pipeline("gemma4_softcap", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding()],
        &[&f32_bytes(c)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Dense attention end + FFN input norm: `r = rmsnorm(a) * w_post + x`,
/// `n1 = rmsnorm(r) * w_ffn`.
#[allow(clippy::too_many_arguments)]
pub fn post_attn_dense(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    w_post: &Tensor,
    x: &Tensor,
    r: &Tensor,
    w_ffn: &Tensor,
    n1: &Tensor,
    m: usize,
    n: usize,
    eps: f32,
) -> Result<()> {
    check_f32(&[a, w_post, x, r, w_ffn, n1])?;
    ensure!(
        a.numel() >= m * n
            && x.numel() >= m * n
            && r.numel() >= m * n
            && n1.numel() >= m * n,
        "post_attn_dense of {m} x {n}"
    );
    let threads = row_threads(n)?;
    let pipeline = ctx.pipeline("gemma4_post_attn_dense", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            a.binding(),
            w_post.binding(),
            x.binding(),
            r.binding(),
            w_ffn.binding(),
            n1.binding(),
        ],
        &[&u32_bytes(n), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (threads, 1, 1) },
    )
}

/// Dense FFN residual before PLE: `out = rmsnorm(f) * w + r`.
#[allow(clippy::too_many_arguments)]
pub fn ffn_residual(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    f: &Tensor,
    w: &Tensor,
    r: &Tensor,
    out: &Tensor,
    m: usize,
    n: usize,
    eps: f32,
) -> Result<()> {
    check_f32(&[f, w, r, out])?;
    ensure!(
        f.numel() >= m * n && r.numel() >= m * n && out.numel() >= m * n,
        "ffn_residual of {m} x {n}"
    );
    let threads = row_threads(n)?;
    let pipeline = ctx.pipeline("gemma4_ffn_residual", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[f.binding(), w.binding(), r.binding(), out.binding()],
        &[&u32_bytes(n), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (threads, 1, 1) },
    )
}

/// Per-layer embedding combine + transpose:
/// `ple_out[il, row, d] = rmsnorm(ple_proj[row, il, :], eps_proj) * (proj_norm[d] / sqrt(2)) + ple_tok[row, il, d]`.
#[allow(clippy::too_many_arguments)]
pub fn ple_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ple_proj: &Tensor,
    ple_tok: &Tensor,
    proj_norm: &Tensor,
    ple_out: &Tensor,
    n_layer: usize,
    ple_dim: usize,
    m: usize,
    eps_proj: f32,
) -> Result<()> {
    check_f32(&[ple_proj, ple_tok, proj_norm, ple_out])?;
    ensure!(
        ple_dim > 0 && ple_dim <= 1024 && ple_dim.is_multiple_of(4),
        "ple_dim {ple_dim}"
    );
    let total = m * n_layer * ple_dim;
    ensure!(
        ple_proj.numel() >= total
            && ple_tok.numel() >= total
            && proj_norm.numel() >= ple_dim
            && ple_out.numel() >= total,
        "ple_combine buffers too small for {m} x {n_layer} x {ple_dim}"
    );
    let threads = row_threads(ple_dim)?;
    let pipeline = ctx.pipeline("gemma4_ple_combine", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            ple_proj.binding(),
            ple_tok.binding(),
            proj_norm.binding(),
            ple_out.binding(),
        ],
        &[
            &u32_bytes(n_layer),
            &u32_bytes(ple_dim),
            &u32_bytes(m),
            &f32_bytes(eps_proj),
        ],
        Grid::Threadgroups { groups: (n_layer, m, 1), threadgroup: (threads, 1, 1) },
    )
}

/// In-place `g[i] = gelu(g[i]) * ple[i]` over `n` floats.
pub fn ple_gate_mul(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    g: &Tensor,
    ple: &Tensor,
    n: usize,
) -> Result<()> {
    check_f32(&[g, ple])?;
    ensure!(g.numel() >= n && ple.numel() >= n, "ple_gate_mul of {n}");
    let pipeline = ctx.pipeline("gemma4_ple_gate_mul", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[g.binding(), ple.binding()],
        &[],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Scatters F32 multimodal soft tokens `[n_soft, h]` into `x [m, h]` at `dst_rows`.
#[allow(clippy::too_many_arguments)]
pub fn scatter_soft(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    soft: &Tensor,
    dst_rows: &Tensor,
    x: &Tensor,
    h: usize,
    n_soft: usize,
) -> Result<()> {
    if n_soft == 0 {
        return Ok(());
    }
    check_f32(&[soft, x])?;
    ensure!(dst_rows.dtype() == DType::U32 && dst_rows.numel() >= n_soft);
    ensure!(h > 0 && h.is_multiple_of(4) && soft.numel() >= n_soft * h);
    let pipeline = ctx.pipeline("gemma4_scatter_soft", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[soft.binding(), dst_rows.binding(), x.binding()],
        &[&u32_bytes(h), &u32_bytes(n_soft)],
        Grid::Threadgroups { groups: (n_soft, 1, 1), threadgroup: (128, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/gemma4.rs"]
mod tests;

/// `x` (f32 [m][k]) as int8 codes a 32-value block's
/// max |x| / 127 apart, with each block's (scale, sum of codes) as f32
/// pairs (`gemma4_q8x.comp`).
pub fn quant_q8x(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    codes: &Tensor,
    ds: &Tensor,
    m: usize,
    k: usize,
) -> Result<()> {
    check_f32(&[x, ds])?;
    ensure!(k.is_multiple_of(32), "int8 activations of {k} values");
    ensure!(
        x.numel() >= m * k && codes.byte_len() >= m * k && ds.numel() >= m * k / 16,
        "int8 activations of {m} x {k}"
    );
    let pipeline = ctx.pipeline("gemma4_quant_q8x", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), codes.binding(), ds.binding()],
        &[&u32_bytes(k)],
        Grid::Threads { grid: (k, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// The GEMV of up to four Q5_K weights of one width over
/// [`quant_q8x`]'s activations of `m` (1 to 8) rows.
pub fn gemv_q5_k_q8x(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    codes: &Tensor,
    ds: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(
        (1..=4).contains(&sets.len())
            && (1..=crate::kernels::glm53::GEMV_MAX_ROWS_WIDE).contains(&m),
        "int8 GEMV of {m} rows"
    );
    let w0 = sets[0].0;
    ensure!(
        w0.ty == GgmlType::Q5K && w0.cols.is_multiple_of(256) && w0.cols >= 1024,
        "int8 GEMV over {:?} of {}",
        w0.ty,
        w0.cols
    );
    let mut groups = 0;
    for &(w, y) in sets {
        ensure!(
            w.ty == w0.ty && w.cols == w0.cols && w.row_bytes == w0.row_bytes,
            "int8 GEMV sets"
        );
        check_f32(&[y])?;
        ensure!(y.numel() >= m * w.rows, "int8 GEMV output");
        groups += w.rows.div_ceil(8);
    }
    ensure!(
        codes.byte_len() >= m * w0.cols && ds.numel() >= m * w0.cols / 16,
        "int8 GEMV input"
    );
    let mut bindings = vec![codes.binding(), ds.binding()];
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(ds.binding(), |(w, _)| w.t.binding()));
    }
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(ds.binding(), |(_, y)| y.binding()));
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    let name = [
        "gemma4_gemv_q5_k_q8x_m1",
        "gemma4_gemv_q5_k_q8x_m2",
        "gemma4_gemv_q5_k_q8x_m3",
        "gemma4_gemv_q5_k_q8x_m4",
        "gemma4_gemv_q5_k_q8x_m5",
        "gemma4_gemv_q5_k_q8x_m6",
        "gemma4_gemv_q5_k_q8x_m7",
        "gemma4_gemv_q5_k_q8x_m8",
    ][m - 1];
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[
            &u32_bytes(w0.cols),
            &u32_bytes(w0.row_bytes),
            &rows(0),
            &rows(1),
            &rows(2),
            &rows(3),
        ],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (256, 1, 1) },
    )
}
