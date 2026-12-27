//! Kimi delta attention. Keep the scan, convolution and snapshot ordering
//! together so decode and chunked prefill use the same state layout.

use super::{
    ComputePass, Grid, MetalContext, MslVersion, SOURCE, Tensor, check_f32, f32_bytes,
    u32_bytes,
};
use crate::kernels::linear::aligned_offset;
use anyhow::{Result, ensure};

/// One layer's KDA parameters on the GPU (f32).
pub struct KdaParams<'a> {
    pub q_conv: &'a Tensor,
    pub k_conv: &'a Tensor,
    pub v_conv: &'a Tensor,
    pub a_log: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub o_norm: &'a Tensor,
    pub heads: usize,
    pub lower_bound: f32,
    pub eps: f32,
}

/// The raw projections KDA consumes, `[rows][projection]` (`beta`
/// `[rows][heads]`); the prefill path overwrites q, k, v and gate in place.
pub struct KdaInputs<'a> {
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub gate: &'a Tensor,
    pub beta: &'a Tensor,
    pub out_gate: &'a Tensor,
    /// Scratch for runs of more than [`KDA_CHUNK`] rows: the raw rows
    /// before each chunk, [`kda_edges_len`] f32.
    pub edges: Option<&'a Tensor>,
}

/// Tokens a threadgroup of the KDA prefill's prepare stage walks.
pub const KDA_CHUNK: usize = 32;

/// The f32 values of the edge scratch for runs of up to `rows` rows.
pub fn kda_edges_len(rows: usize, heads: usize) -> usize {
    rows.div_ceil(KDA_CHUNK) * 9 * heads * 128
}

/// Where a run of KDA tokens also leaves the conv window and state as they
/// were after one of its rows (speculative decoding's rollback point).
pub struct KdaSnapshot<'a> {
    pub row: usize,
    pub conv: &'a Tensor,
    pub state: &'a Tensor,
}

/// The decay's log is above `lower_bound` a token; the chunked form's
/// factors reach e^(-16 lower_bound), so it takes bounds down to this one
/// (e^80; f32 ends at e^88).
pub const KDA_WY_MIN_BOUND: f32 = -5.0;

/// Whether [`kda`] takes the chunked form: runs of more than [`KDA_CHUNK`]
/// rows without a snapshot, and a finite gate bound in
/// [[`KDA_WY_MIN_BOUND`], 0] (decays at most 1: a positive bound would grow
/// the chunk's cumulative products past f32).
pub(crate) fn kda_takes_wy(lower_bound: f32, rows: usize, snapshot: bool) -> bool {
    !snapshot && rows > KDA_CHUNK && (KDA_WY_MIN_BOUND..=0.0).contains(&lower_bound)
}

/// KDA for `rows` consecutive tokens of one sequence: the one-token kernel
/// for a single row without a snapshot; prepare, then the chunked form
/// (glm53_kda_chunk_wy and _scan) for runs of more than [`KDA_CHUNK`] rows
/// without a snapshot, else the token-serial recurrence; then output.
/// The chunked form sums in another order than the recurrence (1 024 rows
/// a layer: 4.4 ms recurrence, see kda_decode_timing; 2026-11-14).
#[allow(clippy::too_many_arguments)]
pub fn kda(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    conv_state: &Tensor,
    state: &Tensor,
    out: &Tensor,
    rows: usize,
    snap: Option<KdaSnapshot<'_>>,
) -> Result<()> {
    if kda_takes_wy(p.lower_bound, rows, snap.is_some()) {
        return kda_wy(ctx, pass, p, x, conv_state, state, out, rows);
    }
    kda_chunked(ctx, pass, p, x, conv_state, state, out, rows, snap, KDA_CHUNK)
}

/// The chunked form of [`kda`] (runs of more than [`KDA_CHUNK`] rows, no
/// snapshot). Its scratch is the edges tensor, which the prepare stage has
/// read by then: [`KDA_CHUNK`]^2 + 128 f32 a chunk and head.
#[allow(clippy::too_many_arguments)]
fn kda_wy(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    conv_state: &Tensor,
    state: &Tensor,
    out: &Tensor,
    rows: usize,
) -> Result<()> {
    check_f32(&[x.q, x.k, x.v, x.gate, x.beta, x.out_gate, conv_state, state, out])?;
    let proj = p.heads * 128;
    ensure!(
        state.numel() >= p.heads * 128 * 128 && conv_state.numel() >= 9 * proj,
        "KDA state"
    );
    let chunks = rows.div_ceil(KDA_CHUNK);
    let Some(scratch) = x.edges else {
        anyhow::bail!("KDA run of {rows} rows without edges");
    };
    ensure!(
        scratch.numel() >= chunks * p.heads * (KDA_CHUNK * KDA_CHUNK + 128)
            && scratch.numel() >= chunks * 9 * proj,
        "KDA edges"
    );
    kda_prepare(ctx, pass, p, x, conv_state, rows, None, KDA_CHUNK, true)?;
    pass.memory_barrier()?;
    static KDA_SCAN_NAX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let kda_scan_nax_opt_in = *KDA_SCAN_NAX.get_or_init(|| {
        matches!(
            std::env::var("LILY_KDA_SCAN_NAX").ok().as_deref(),
            Some("1") | Some("true") | Some("yes")
        )
    });
    let use_nax = kda_scan_nax_opt_in
        && ctx.matrix_units()
        && ctx.max_workgroup_invocations() >= 128
        && KDA_CHUNK.is_multiple_of(16)
        && [x.q, x.k, x.v, x.gate, scratch, state, out]
            .iter()
            .all(|t| aligned_offset(t, 16));
    let wy = ctx.pipeline("glm53_kda_chunk_wy", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &wy,
        &[
            x.q.binding(),
            x.k.binding(),
            x.v.binding(),
            x.gate.binding(),
            x.beta.binding(),
            scratch.binding(),
        ],
        &[&u32_bytes(p.heads), &u32_bytes(rows)],
        Grid::Threadgroups { groups: (chunks, p.heads, 1), threadgroup: (128, 1, 1) },
    )?;
    pass.memory_barrier()?;
    const _: () = assert!(KDA_CHUNK == 32);
    let (scan_name, scan_groups) = if use_nax {
        ("glm53_kda_chunk_scan_nax", 8)
    } else {
        ("glm53_kda_chunk_scan", 4)
    };
    let scan = ctx.pipeline(scan_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &scan,
        &[
            x.q.binding(),
            x.k.binding(),
            x.v.binding(),
            x.gate.binding(),
            scratch.binding(),
            state.binding(),
            out.binding(),
        ],
        &[&u32_bytes(p.heads), &u32_bytes(rows)],
        Grid::Threadgroups {
            groups: (scan_groups, p.heads, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    kda_output(ctx, pass, p, x, out, rows)
}

/// The prepare stage of a prompt run (and the edge copy before it):
/// `cumulative` leaves the chunk's cumulative log decay in place of the
/// decay (the chunked form's input; `chunk` must then be KDA_CHUNK).
#[allow(clippy::too_many_arguments)]
fn kda_prepare(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    conv_state: &Tensor,
    rows: usize,
    snap: Option<(usize, &Tensor)>,
    chunk: usize,
    cumulative: bool,
) -> Result<()> {
    let proj = p.heads * 128;
    let (snap_row, snap_conv) = snap.unwrap_or((u32::MAX as usize, conv_state));
    let chunks = rows.div_ceil(chunk);
    let edges = match x.edges {
        Some(e) if chunks > 1 => {
            ensure!(e.numel() >= chunks * 9 * proj, "KDA edges");
            let k =
                ctx.pipeline("glm53_kda_prefill_edges", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &k,
                &[
                    x.q.binding(),
                    x.k.binding(),
                    x.v.binding(),
                    conv_state.binding(),
                    e.binding(),
                ],
                &[&u32_bytes(proj), &u32_bytes(chunk)],
                Grid::Threadgroups {
                    groups: ((9 * proj).div_ceil(256), chunks, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
            pass.memory_barrier()?;
            e
        }
        None if chunks > 1 => anyhow::bail!("KDA run of {rows} rows without edges"),
        _ => conv_state,
    };
    let name = if cumulative {
        "glm53_kda_chunk_prepare"
    } else {
        "glm53_kda_prefill_prepare"
    };
    let prepare = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &prepare,
        &[
            x.q.binding(),
            x.k.binding(),
            x.v.binding(),
            x.gate.binding(),
            p.q_conv.binding(),
            p.k_conv.binding(),
            p.v_conv.binding(),
            p.a_log.binding(),
            p.dt_bias.binding(),
            conv_state.binding(),
            snap_conv.binding(),
            edges.binding(),
        ],
        &[
            &u32_bytes(p.heads),
            &u32_bytes(rows),
            &f32_bytes(p.lower_bound),
            &u32_bytes(snap_row),
            &u32_bytes(chunk),
            &u32_bytes(usize::from(chunks > 1)),
        ],
        Grid::Threadgroups { groups: (p.heads, chunks, 1), threadgroup: (128, 1, 1) },
    )
}

/// The output stage: normalizes and gates `out` in place.
fn kda_output(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    out: &Tensor,
    rows: usize,
) -> Result<()> {
    let output = ctx.pipeline("glm53_kda_prefill_output", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &output,
        &[out.binding(), x.out_gate.binding(), p.o_norm.binding()],
        &[&u32_bytes(p.heads), &f32_bytes(p.eps)],
        Grid::Threadgroups { groups: (rows, p.heads, 1), threadgroup: (128, 1, 1) },
    )
}

/// [`kda`] with the token-serial recurrence, prompt runs' prepare stage
/// walking `chunk` tokens a threadgroup (tests compare chunkings bit for
/// bit).
#[allow(clippy::too_many_arguments)]
pub(crate) fn kda_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &KdaParams<'_>,
    x: &KdaInputs<'_>,
    conv_state: &Tensor,
    state: &Tensor,
    out: &Tensor,
    rows: usize,
    snap: Option<KdaSnapshot<'_>>,
    chunk: usize,
) -> Result<()> {
    ensure!(chunk >= 3, "KDA prepare chunks of {chunk} tokens");
    let (snap_row, snap_state) = match &snap {
        Some(s) => {
            ensure!(s.row < rows, "KDA snapshot after row {} of {rows}", s.row);
            (s.row, s.state)
        }
        None => (u32::MAX as usize, state),
    };
    check_f32(&[x.q, x.k, x.v, x.gate, x.beta, x.out_gate, conv_state, state, out])?;
    let proj = p.heads * 128;
    ensure!(
        state.numel() >= p.heads * 128 * 128 && conv_state.numel() >= 9 * proj,
        "KDA state"
    );
    if rows == 1 && snap.is_none() {
        let pipeline = ctx.pipeline("glm53_kda_decode", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[
                x.q.binding(),
                x.k.binding(),
                x.v.binding(),
                x.gate.binding(),
                x.beta.binding(),
                x.out_gate.binding(),
                p.q_conv.binding(),
                p.k_conv.binding(),
                p.v_conv.binding(),
                p.a_log.binding(),
                p.dt_bias.binding(),
                p.o_norm.binding(),
                conv_state.binding(),
                state.binding(),
                out.binding(),
            ],
            &[&u32_bytes(p.heads), &f32_bytes(p.lower_bound), &f32_bytes(p.eps)],
            Grid::Threadgroups { groups: (1, p.heads, 1), threadgroup: (128, 1, 1) },
        );
    }
    let snap_prep = snap.as_ref().map(|s| (s.row, s.conv));
    kda_prepare(ctx, pass, p, x, conv_state, rows, snap_prep, chunk, false)?;
    pass.memory_barrier()?;
    let recurrence =
        ctx.pipeline("glm53_kda_prefill_recurrence", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &recurrence,
        &[
            x.q.binding(),
            x.k.binding(),
            x.v.binding(),
            x.gate.binding(),
            x.beta.binding(),
            state.binding(),
            out.binding(),
            snap_state.binding(),
        ],
        &[&u32_bytes(p.heads), &u32_bytes(rows), &u32_bytes(snap_row)],
        Grid::Threadgroups { groups: (p.heads, 32, 1), threadgroup: (128, 1, 1) },
    )?;
    pass.memory_barrier()?;
    kda_output(ctx, pass, p, x, out, rows)
}
