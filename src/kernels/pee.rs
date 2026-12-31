//! Dispatch wrappers of the Nemotron Transcribe speech encoder's kernels
//! (`vulkan/pee.comp`): the F16 GEMM with fused epilogues, layer norms, mel
//! feature stacking, the RoPE blocks' QKV preparation and softmax, the speaker
//! head's im2col, the speaker fusion and the CTC classifier's normalizers.
//! `crate::nemotron_transcribe::pee` composes them into the three networks.
//!
//! Every tensor here is a plain row-major F32 or F16 tensor (or a view of
//! one); the wrappers check element counts against the shapes they are given.

use anyhow::{Result, ensure};

use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// What a GEMM does to each `alpha * acc` before it lands in C.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Act {
    #[default]
    None,
    /// Exact (erf) GELU.
    Gelu,
    Relu,
    Sigmoid,
}

/// The epilogue of [`gemm_f16`]: `act(alpha * acc + bias)`, then added to C's
/// old value when `accumulate` (a residual; f32 output only), stored as C's
/// dtype (F32 or F16).
#[derive(Clone, Copy)]
pub struct Epilogue<'a> {
    pub alpha: f32,
    pub bias: Option<&'a Tensor>,
    pub act: Act,
    pub accumulate: bool,
}

impl Default for Epilogue<'_> {
    fn default() -> Self {
        Self { alpha: 1.0, bias: None, act: Act::None, accumulate: false }
    }
}

impl<'a> Epilogue<'a> {
    pub fn bias(bias: &'a Tensor) -> Self {
        Self { bias: Some(bias), ..Self::default() }
    }
}

/// The operand layout of [`gemm_f16`]: `C[z][m][n] = sum_k A[z][m][k] *
/// B[z][n][k]` for `z < batches`, rows `lda`, `ldb`, `ldc` elements apart and
/// batches `a_batch`, `b_batch`, `c_batch` elements apart.
#[derive(Clone, Copy, Debug)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub batches: usize,
    pub a_batch: usize,
    pub b_batch: usize,
    pub c_batch: usize,
}

impl GemmShape {
    /// A Linear layer over `m` contiguous rows: `[m, k] x [n, k]^T -> [m, n]`.
    pub fn linear(m: usize, n: usize, k: usize) -> Self {
        Self {
            m,
            n,
            k,
            lda: k,
            ldb: k,
            ldc: n,
            batches: 1,
            a_batch: 0,
            b_batch: 0,
            c_batch: 0,
        }
    }
}

fn need(t: &Tensor, dtype: DType, elems: usize, what: &str) -> Result<()> {
    ensure!(t.dtype() == dtype, "{what} is {:?}, expected {dtype:?}", t.dtype());
    ensure!(t.numel() >= elems, "{what} holds {} elements, needs {elems}", t.numel());
    ensure!(t.binding().1.is_multiple_of(4), "{what} is not 4-byte aligned");
    Ok(())
}

fn activation(t: &Tensor, elems: usize, what: &str) -> Result<bool> {
    ensure!(matches!(t.dtype(), DType::F16 | DType::F32), "{what} is {:?}", t.dtype());
    need(t, t.dtype(), elems, what)?;
    Ok(t.dtype() == DType::F32)
}

/// Whether [`gemm_f16`] runs on the matrix units on this device.
pub fn gemm_on_matrix_units(ctx: &MetalContext) -> bool {
    ctx.matrix_units() && std::env::var_os("LILY_PEE_GEMM_REF").is_none()
}

/// `C = epilogue(A B^T)` with F16 weights B, F16 or F32 activations A and
/// F32 accumulation. The matrix path represents each F32 activation in the
/// F16 range as a rounded half plus a half residual. Dispatch on the
/// matrix units when the device has them (`k` a multiple of 16, `lda`, `ldb`,
/// `a_batch`, `b_batch` multiples of 8), else one output per thread.
pub fn gemm_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    s: GemmShape,
    e: Epilogue<'_>,
) -> Result<()> {
    if s.m == 0 || s.n == 0 || s.batches == 0 {
        return Ok(());
    }
    let out16 = c.dtype() == DType::F16;
    ensure!(!(out16 && e.accumulate), "GEMM accumulation needs an f32 output");
    let last = |batch: usize, ld: usize, rows: usize, cols: usize| {
        (s.batches - 1) * batch + (rows - 1) * ld + cols
    };
    let mixed = activation(a, last(s.a_batch, s.lda, s.m, s.k), "GEMM A")?;
    need(b, DType::F16, last(s.b_batch, s.ldb, s.n, s.k), "GEMM B")?;
    need(c, c.dtype(), last(s.c_batch, s.ldc, s.m, s.n), "GEMM C")?;
    ensure!(matches!(c.dtype(), DType::F32 | DType::F16), "GEMM C is {:?}", c.dtype());
    ensure!(s.lda >= s.k && s.ldb >= s.k && s.ldc >= s.n, "GEMM leading dimensions");
    if let Some(bias) = e.bias {
        need(bias, DType::F32, s.n, "GEMM bias")?;
    }
    let flags = u32::from(e.bias.is_some())
        | (u32::from(e.accumulate) << 1)
        | (u32::from(out16) << 2)
        | (u32::from(mixed) << 3)
        | ((e.act as u32) << 4);
    let bias = e.bias.unwrap_or(c);
    let params = [
        Param::U32(s.m as u32),
        Param::U32(s.n as u32),
        Param::U32(s.k as u32),
        Param::U32(s.lda as u32),
        Param::U32(s.ldb as u32),
        Param::U32(s.ldc as u32),
        Param::U32(s.a_batch as u32),
        Param::U32(s.b_batch as u32),
        Param::U32(s.c_batch as u32),
        Param::U32(flags),
        Param::F32(e.alpha),
    ];
    let buffers = [a.binding(), b.binding(), c.binding(), bias.binding()];
    let (name, grid) = gemm_dispatch(s, mixed, gemm_on_matrix_units(ctx));
    let p = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(&p, &buffers, &params, grid)
}

// Keep the selected pipeline and its grid together: the matrix kernels use a
// 64-by-64 tile, while the scalar kernel owns a single output per thread.
fn gemm_dispatch(
    s: GemmShape,
    mixed: bool,
    matrix_units: bool,
) -> (&'static str, Grid) {
    let fast = matrix_units
        && s.k.is_multiple_of(16)
        && s.k > 0
        && s.lda.is_multiple_of(8)
        && s.ldb.is_multiple_of(8)
        && s.a_batch.is_multiple_of(8)
        && s.b_batch.is_multiple_of(8);
    if fast {
        let name = if mixed { "pee_gemm_mixed" } else { "pee_gemm_f16" };
        (
            name,
            Grid::Threadgroups {
                groups: (s.n.div_ceil(64), s.m.div_ceil(64), s.batches),
                threadgroup: (64, 1, 1),
            },
        )
    } else {
        (
            "pee_gemm_f16_ref",
            Grid::Threads { grid: (s.n, s.m, s.batches), threadgroup: (64, 1, 1) },
        )
    }
}

fn layernorm_threads(n: usize) -> usize {
    if n >= 512 {
        256
    } else if n >= 128 {
        128
    } else {
        32
    }
}

/// Where a [`layernorm`] writes: f32 and/or f16 rows `ld_out` apart, and an
/// optional residual (`out = res + scale * y`).
#[derive(Clone, Copy)]
pub struct LnOut<'a> {
    pub f32: Option<&'a Tensor>,
    pub f16: Option<&'a Tensor>,
    pub residual: Option<(&'a Tensor, f32)>,
    pub ld: usize,
}

/// LayerNorm over `rows` rows of `n` values `ld_in` apart (eps inside the
/// square root, biased variance, then weight and bias).
#[allow(clippy::too_many_arguments)]
pub fn layernorm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    rows: usize,
    n: usize,
    ld_in: usize,
    eps: f32,
    out: LnOut<'_>,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    need(x, DType::F32, (rows - 1) * ld_in + n, "layernorm x")?;
    need(w, DType::F32, n, "layernorm weight")?;
    need(b, DType::F32, n, "layernorm bias")?;
    let elems = (rows - 1) * out.ld + n;
    ensure!(out.f32.is_some() || out.f16.is_some(), "layernorm without an output");
    if let Some(o) = out.f32 {
        need(o, DType::F32, elems, "layernorm f32 out")?;
    }
    if let Some(o) = out.f16 {
        need(o, DType::F16, elems, "layernorm f16 out")?;
    }
    if let Some((r, _)) = out.residual {
        need(r, DType::F32, elems, "layernorm residual")?;
    }
    let any = out.f32.or(out.f16).unwrap_or(x);
    let flags = u32::from(out.f32.is_some())
        | (u32::from(out.f16.is_some()) << 1)
        | (u32::from(out.residual.is_some()) << 2);
    let p = ctx.pipeline("pee_layernorm", SOURCE, MslVersion::V3_1)?;
    let threads = layernorm_threads(n);
    pass.dispatch_with(
        &p,
        &[
            x.binding(),
            w.binding(),
            b.binding(),
            out.f32.unwrap_or(any).binding(),
            out.f16.unwrap_or(any).binding(),
            out.residual.map_or(any, |r| r.0).binding(),
        ],
        &[
            Param::U32(n as u32),
            Param::U32(ld_in as u32),
            Param::U32(out.ld as u32),
            Param::U32(flags),
            Param::F32(eps),
            Param::F32(out.residual.map_or(1.0, |r| r.1)),
        ],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (threads, 1, 1) },
    )
}

/// FeatureStacking of `len` mel frames (`bins` each, from `mel`'s first
/// element) into `ceil(len / sub)` rows of `bins * sub` F16 or F32 values, optionally
/// normalized with `stats = (mean, inv_std)`.
#[allow(clippy::too_many_arguments)]
pub fn stack_mel(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    mel: &Tensor,
    stats: Option<(&Tensor, &Tensor)>,
    out: &Tensor,
    len: usize,
    bins: usize,
    sub: usize,
) -> Result<()> {
    let rows = len.div_ceil(sub);
    need(mel, DType::F32, len * bins, "stacked mel")?;
    let wide = activation(out, rows * bins * sub, "stacked rows")?;
    if let Some((m, s)) = stats {
        need(m, DType::F32, bins, "mel mean")?;
        need(s, DType::F32, bins, "mel inv_std")?;
    }
    let (mean, inv) = stats.unwrap_or((mel, mel));
    let p = ctx.pipeline("pee_stack_mel", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[mel.binding(), mean.binding(), inv.binding(), out.binding()],
        &[
            Param::U32(len as u32),
            Param::U32(bins as u32),
            Param::U32(sub as u32),
            Param::U32(u32::from(stats.is_some())),
            Param::U32(u32::from(wide)),
        ],
        Grid::Threads { grid: (bins * sub, rows, 1), threadgroup: (128, 1, 1) },
    )
}

/// The optional per-head q/k LayerNorm of a RoPE block: (q weight, q bias,
/// k weight, k bias), `dk` values each.
pub type QkNorm<'a> = (&'a Tensor, &'a Tensor, &'a Tensor, &'a Tensor);

/// The attention inputs of a RoPE block from `qkv` (`t` rows of `3 h dk`):
/// q (F16 or F32) and k (F16) `[h][t][dk]` (normed, rotated), v transposed `[h][dk][ldv]`
/// F16 with zero columns past `t`. `cs` holds `(cos, sin)` of each position's
/// `rot / 2` angles, `rot` floats per position.
#[allow(clippy::too_many_arguments)]
pub fn qkv_rope(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    qk_norm: Option<QkNorm<'_>>,
    cs: &Tensor,
    q: &Tensor,
    k: &Tensor,
    vt: &Tensor,
    t: usize,
    h: usize,
    dk: usize,
    rot: usize,
    ldv: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        dk <= 256 && rot <= dk && rot.is_multiple_of(2),
        "RoPE head of {dk}, {rot} rotated"
    );
    ensure!(ldv >= t, "transposed v rows of {ldv} < {t}");
    need(qkv, DType::F32, t * 3 * h * dk, "qkv")?;
    need(cs, DType::F32, t * rot, "rope table")?;
    let wide = activation(q, h * t * dk, "q")?;
    need(k, DType::F16, h * t * dk, "k")?;
    need(vt, DType::F16, h * dk * ldv, "v^T")?;
    let (qw, qb, kw, kb) = match qk_norm {
        Some(n) => {
            for (x, what) in [
                (n.0, "q_norm w"),
                (n.1, "q_norm b"),
                (n.2, "k_norm w"),
                (n.3, "k_norm b"),
            ] {
                need(x, DType::F32, dk, what)?;
            }
            n
        }
        None => (cs, cs, cs, cs),
    };
    let p = ctx.pipeline("pee_qkv_rope", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &p,
        &[
            qkv.binding(),
            qw.binding(),
            qb.binding(),
            kw.binding(),
            kb.binding(),
            cs.binding(),
            q.binding(),
            k.binding(),
            vt.binding(),
        ],
        &[
            Param::U32(t as u32),
            Param::U32(h as u32),
            Param::U32(dk as u32),
            Param::U32(rot as u32),
            Param::U32(u32::from(qk_norm.is_some())),
            Param::F32(eps),
            Param::U32(ldv as u32),
            Param::U32(u32::from(wide)),
        ],
        Grid::Threadgroups { groups: (ldv, h, 3), threadgroup: (32, 1, 1) },
    )
}

/// Softmax of `rows` rows of `n` scores `ld` apart into F16 or F32 probabilities
/// (zeros in `n .. ld`).
pub fn softmax(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    s: &Tensor,
    p: &Tensor,
    rows: usize,
    n: usize,
    ld: usize,
) -> Result<()> {
    need(s, DType::F32, rows * ld, "scores")?;
    let wide = activation(p, rows * ld, "probabilities")?;
    let k = ctx.pipeline("pee_softmax", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &k,
        &[s.binding(), p.binding()],
        &[Param::U32(n as u32), Param::U32(ld as u32), Param::U32(u32::from(wide))],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (128, 1, 1) },
    )
}

/// Per row of `n` logits `ld` apart: the maximum and the log-sum-exp.
#[allow(clippy::too_many_arguments)]
pub fn row_lse(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    max: &Tensor,
    lse: &Tensor,
    rows: usize,
    n: usize,
    ld: usize,
) -> Result<()> {
    need(logits, DType::F32, rows * ld, "logits")?;
    need(max, DType::F32, rows, "row maxima")?;
    need(lse, DType::F32, rows, "row lse")?;
    let k = ctx.pipeline("pee_row_lse", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &k,
        &[logits.binding(), max.binding(), lse.binding()],
        &[Param::U32(n as u32), Param::U32(ld as u32)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// The im2col of a kernel-3, padding-1 Conv1d: `x [t][c]` F16 to
/// `out [t][3 c]` F16 in `(in, k)` column order.
pub fn im2col3(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    out: &Tensor,
    t: usize,
    c: usize,
) -> Result<()> {
    need(x, DType::F16, t * c, "conv input")?;
    need(out, DType::F16, t * 3 * c, "conv columns")?;
    let k = ctx.pipeline("pee_im2col3", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &k,
        &[x.binding(), out.binding()],
        &[Param::U32(t as u32), Param::U32(c as u32)],
        Grid::Threads { grid: (3 * c, t, 1), threadgroup: (128, 1, 1) },
    )
}

/// The speaker fusion: `out = ln + z kernel` (`ln [t][d]`, `kernel [s][d]`,
/// `z [t][s]`), F16 and optionally F32.
#[allow(clippy::too_many_arguments)]
pub fn fuse(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ln: &Tensor,
    kernel: &Tensor,
    z: &Tensor,
    out16: &Tensor,
    out32: Option<&Tensor>,
    t: usize,
    d: usize,
    s: usize,
) -> Result<()> {
    need(ln, DType::F32, t * d, "fusion input")?;
    need(kernel, DType::F32, s * d, "fusion kernel")?;
    need(z, DType::F32, t * s, "fusion activity")?;
    need(out16, DType::F16, t * d, "fused rows")?;
    if let Some(o) = out32 {
        need(o, DType::F32, t * d, "fused f32 rows")?;
    }
    let k = ctx.pipeline("pee_fuse", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &k,
        &[
            ln.binding(),
            kernel.binding(),
            z.binding(),
            out16.binding(),
            out32.unwrap_or(ln).binding(),
        ],
        &[
            Param::U32(d as u32),
            Param::U32(s as u32),
            Param::U32(u32::from(out32.is_some())),
        ],
        Grid::Threads { grid: (d, t, 1), threadgroup: (128, 1, 1) },
    )
}

/// `out[i] = src[idx[i]]` for rows of `words` 32-bit words, `src` holding
/// `src_rows` rows. The indices are validated on the host before the
/// dispatch (`idx` is host-written and the GPU is idle on it, as for every
/// upload here), and the shader also bounds them: an index past `src_rows`
/// never reaches a device address (its row is written as zeros).
#[allow(clippy::too_many_arguments)]
pub fn gather_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    src_rows: usize,
    idx: &Tensor,
    out: &Tensor,
    rows: usize,
    words: usize,
) -> Result<()> {
    ensure!(idx.dtype() == DType::U32 && idx.numel() >= rows, "gather indices");
    ensure!(out.byte_len() >= rows * words * 4, "gather output");
    ensure!(src.byte_len() >= src_rows * words * 4, "gather source of {src_rows} rows");
    ensure!(src_rows <= u32::MAX as usize, "gather source rows");
    let ids = idx.to_u32()?;
    if let Some(bad) = ids[..rows].iter().find(|&&r| r as usize >= src_rows) {
        anyhow::bail!("gather index {bad} past {src_rows} source rows");
    }
    let k = ctx.pipeline("pee_gather_rows", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &k,
        &[src.binding(), idx.binding(), out.binding()],
        &[Param::U32(words as u32), Param::U32(src_rows as u32)],
        Grid::Threads { grid: (words, rows, 1), threadgroup: (64, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/pee.rs"]
mod tests;
