//! The vision tower's kernels: the position-embedding blend, the 2-D rotary
//! over fused qkv rows, single-read LayerNorm, MLX affine dequantization,
//! full bidirectional attention over one image, and fused-epilogue vision
//! GEMMs (`docs/architecture.md`, "The vision tower"; the chain is
//! `tools/reference/VISION.md`, "The tower"). Also hosts the non-NAX row-own
//! sliding-window attention dispatch helpers (`attention_swa_non_nax.comp`).

use anyhow::{Result, ensure};

use crate::kernels::attention::{KV_Q4_GROUP, Kv, KvCache, KvFormat};
use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

pub const SOURCE: &str = "";

/// Head dimension the attention kernel is compiled for.
pub const ATTN_D: usize = 72;
/// Query rows per threadgroup of the NAX attention kernel.
const ATTN_BQ: usize = 32;
const ATTN_THREADS: usize = 128;

/// Epilogue applied inside fused vision GEMMs (`vision_gemm_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VisionGemmEpilogue {
    /// `C = bf16(A B^T + bias)`
    Bias = 0,
    /// `C = bf16(gelu_tanh(bf16(A B^T + bias)))`
    BiasGeluTanh = 1,
    /// `C = bf16(gelu_erf(bf16(A B^T + bias)))`
    BiasGeluErf = 2,
    /// `C = bf16(C + bf16(A B^T + bias))` (in-place residual add)
    BiasResidualAdd = 3,
}

/// Checks that `(gh, gw)` is a grid of `n` patches in 2 x 2 merge blocks.
fn check_grid(n: usize, gh: usize, gw: usize) -> Result<()> {
    ensure!(
        gh >= 2 && gw >= 2 && gh.is_multiple_of(2) && gw.is_multiple_of(2),
        "grid ({gh}, {gw}) is not made of 2 x 2 merge blocks"
    );
    ensure!(
        gh * gw == n,
        "grid ({gh}, {gw}) holds {} patches, tensor has {n}",
        gh * gw
    );
    Ok(())
}

/// In place over the patch embedding `x` `[N, H]`: adds the `side x side`
/// position `table` `[side^2, H]` resampled bilinearly (align_corners) to the
/// `(gh, gw)` grid, rows in the block-major patch order. Taps and weights are
/// computed in the kernel from the patch's grid coordinates.
pub fn patch_pos_embed_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    table: &Tensor,
    gh: usize,
    gw: usize,
) -> Result<()> {
    ensure!(x.shape().len() == 2, "x must be [N, H], got {:?}", x.shape());
    let (n, h) = (x.shape()[0], x.shape()[1]);
    check_grid(n, gh, gw)?;
    ensure!(
        table.shape().len() == 2 && table.shape()[1] == h,
        "position table {:?} is not [side^2, {h}]",
        table.shape()
    );
    let side = (table.shape()[0] as f64).sqrt() as usize;
    ensure!(side * side == table.shape()[0], "position table rows are not a square");
    for t in [x, table] {
        ensure!(t.dtype() == DType::BF16, "patch_pos_embed expects BF16");
    }
    let pipeline = ctx.pipeline("vision_patch_pos_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), table.binding()],
        &[&u32_bytes(h), &u32_bytes(gh), &u32_bytes(gw), &u32_bytes(side)],
        Grid::Threads { grid: (h, n, 1), threadgroup: (256.min(h), 1, 1) },
    )
}

/// In place over the fused `qkv` `[N, 3H]` projection: applies the 2-D
/// rotary (`heads` heads of `H / heads`, angles from the patch's absolute
/// grid coordinates, `theta`) to the q and k thirds in f32 with
/// `rotate_half` pairing, results back to bf16.
pub fn qkv_rope_2d_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    heads: usize,
    gh: usize,
    gw: usize,
    theta: f32,
) -> Result<()> {
    ensure!(qkv.shape().len() == 2, "qkv must be [N, 3H], got {:?}", qkv.shape());
    let (n, h3) = (qkv.shape()[0], qkv.shape()[1]);
    ensure!(h3.is_multiple_of(3), "qkv width {h3} is not 3H");
    let h = h3 / 3;
    check_grid(n, gh, gw)?;
    ensure!(
        heads > 0 && h.is_multiple_of(heads),
        "H {h} not a multiple of {heads} heads"
    );
    let d = h / heads;
    ensure!(d.is_multiple_of(4), "head dim {d} must split into rotate_half quarters");
    ensure!(qkv.dtype() == DType::BF16, "rope expects BF16");
    let pipeline = ctx.pipeline("vision_qkv_rope_bf16", SOURCE, MslVersion::V3_1)?;
    // One thread per rotate_half pair of q and of k: 2 * H / 2.
    let pairs = h;
    pass.dispatch_with(
        &pipeline,
        &[qkv.binding()],
        &[
            Param::U32(h as u32),
            Param::U32(d as u32),
            Param::U32(gw as u32),
            Param::F32(theta),
        ],
        Grid::Threads { grid: (pairs, n, 1), threadgroup: (256.min(pairs), 1, 1) },
    )
}

/// Single-read register-cached LayerNorm (`x` `[N, H]` -> `dst` `[N, H]`) for
/// vision hidden dimensions up to 2048; falls back to `norm::layernorm_bf16`
/// for wider tensors or non-Linux builds.
pub fn layernorm_vision_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    dst: &Tensor,
    eps: f32,
) -> Result<()> {
    ensure!(x.shape().len() == 2, "x must be [N, H], got {:?}", x.shape());
    let (n, h) = (x.shape()[0], x.shape()[1]);
    ensure!(w.numel() == h && b.numel() == h, "norm weight/bias mismatch for H={h}");
    ensure!(dst.numel() == n * h, "dst numel {} != [{n}, {h}]", dst.numel());
    for t in [x, w, b, dst] {
        ensure!(t.dtype() == DType::BF16, "layernorm_vision expects BF16");
    }
    #[cfg(target_os = "linux")]
    if h <= 2048 && ctx.max_workgroup_invocations() >= 256 {
        let pipeline =
            ctx.pipeline("vision_layernorm_bf16", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_with(
            &pipeline,
            &[x.binding(), w.binding(), b.binding(), dst.binding()],
            &[Param::U32(h as u32), Param::F32(eps)],
            Grid::Threadgroups { groups: (n, 1, 1), threadgroup: (256, 1, 1) },
        );
    }
    crate::kernels::norm::layernorm_bf16(ctx, pass, x, w, b, dst, eps)
}

/// Dequantizes an MLX affine-quantized [`QuantWeights`] (`bits` in
/// `{2, 3, 4, 5, 6, 8}`, BF16 scales and biases) into a `[out, in]` BF16
/// tensor on GPU. Matrix-free SPIR-V (works across M1–M5).
pub fn dequant_affine_vision_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    dst: &Tensor,
) -> Result<()> {
    let out_f = w.out_features();
    let in_f = w.in_features();
    let packed_cols = w.codes.shape()[1];
    ensure!(
        out_f > 0
            && in_f > 0
            && packed_cols.checked_mul(32) == in_f.checked_mul(w.bits),
        "vision affine dequant invalid dimensions out={out_f} in={in_f} bits={} packed_cols={packed_cols}",
        w.bits
    );
    ensure!(
        matches!(w.bits, 2 | 3 | 4 | 5 | 6 | 8),
        "vision affine dequant unsupported bit width {}",
        w.bits
    );
    ensure!(
        w.group_size.is_power_of_two()
            && w.group_size >= 8
            && in_f.is_multiple_of(w.group_size),
        "vision affine dequant invalid group_size {} for in_features {in_f}",
        w.group_size
    );
    ensure!(
        w.codes.dtype() == DType::U32
            && w.scales.dtype() == DType::BF16
            && w.biases.dtype() == DType::BF16,
        "vision affine dequant expects U32 codes and BF16 scales/biases"
    );
    ensure!(
        dst.dtype() == DType::BF16 && dst.numel() == out_f * in_f,
        "vision affine dequant dst {:?} [{:?}] != BF16 [{out_f}, {in_f}]",
        dst.dtype(),
        dst.shape()
    );
    let pipeline =
        ctx.pipeline("vision_dequant_affine_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[w.codes.binding(), w.scales.binding(), w.biases.binding(), dst.binding()],
        &[
            Param::U32(out_f as u32),
            Param::U32(in_f as u32),
            Param::U32(w.bits as u32),
            Param::U32(w.group_size as u32),
            Param::U32(packed_cols as u32),
        ],
        Grid::Threads { grid: (in_f, out_f, 1), threadgroup: (256.min(in_f), 1, 1) },
    )
}

/// Full bidirectional attention over all `N` rows of `qkv` `[N, 3H]`
/// (q | k | v, `heads` heads of [`ATTN_D`]), softmax in f32, into `out`
/// `[N, H]`. Uses the NAX tensor-op flash kernel on M5+ GPUs, and the
/// zero-barrier 4-query-rows-per-subgroup kernel (`vision_attn_row4_d72`) on
/// non-matrix-unit M1–M4 GPUs (with `vision_attn_scalar_d72` for tiny `N < 4`).
pub fn attention_full_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    out: &Tensor,
    heads: usize,
    scale: f32,
) -> Result<()> {
    ensure!(qkv.shape().len() == 2, "qkv must be [N, 3H], got {:?}", qkv.shape());
    let (n, h3) = (qkv.shape()[0], qkv.shape()[1]);
    ensure!(h3.is_multiple_of(3), "qkv width {h3} is not 3H");
    let h = h3 / 3;
    ensure!(n > 0, "attention over zero rows");
    ensure!(
        heads * ATTN_D == h,
        "H {h} is not {heads} heads of the compiled head dim {ATTN_D}"
    );
    ensure!(out.numel() == n * h, "out numel {} != [{n}, {h}]", out.numel());
    ensure!(
        qkv.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "attention expects BF16"
    );
    let (pipeline, groups, tg_threads) =
        if cfg!(target_os = "linux") && !ctx.matrix_units() {
            if ctx.matrix8_bf16() && n >= 8 {
                (
                    ctx.pipeline("vision_attn_m8_d72", SOURCE, MslVersion::V3_1)?,
                    (n.div_ceil(ATTN_BQ), heads, 1),
                    ATTN_THREADS,
                )
            } else if n >= 4
                && qkv.binding().1.is_multiple_of(4)
                && out.binding().1.is_multiple_of(4)
            {
                (
                    ctx.pipeline("vision_attn_row4_d72", SOURCE, MslVersion::V3_1)?,
                    (n.div_ceil(16), heads, 1),
                    ATTN_THREADS,
                )
            } else {
                (
                    ctx.pipeline("vision_attn_scalar_d72", SOURCE, MslVersion::V3_1)?,
                    (n, heads, 1),
                    ATTN_THREADS,
                )
            }
        } else {
            (
                ctx.pipeline("vision_attn_nax_d72", SOURCE, MslVersion::V4_0)?,
                (n.div_ceil(ATTN_BQ), heads, 1),
                64,
            )
        };
    pass.dispatch_with(
        &pipeline,
        &[qkv.binding(), out.binding()],
        &[Param::U32(n as u32), Param::U32(h as u32), Param::F32(scale)],
        Grid::Threadgroups { groups, threadgroup: (tg_threads, 1, 1) },
    )
}

/// Fused-epilogue BF16 vision GEMM:
/// `C[M, N] = epilogue(A[M, K] * B[N, K]^T + bias[N], C[M, N])`.
///
/// Routes to:
/// - `vision_gemm_nax_shb8` on 80-core M5 Ultra for large saturated shapes,
/// - `vision_gemm_nax_p32` (2-subgroup 64x64) on M5/M5U when
///   `K % 16 == 0` and 4-byte aligned,
/// - `vision_gemm_m8` (8x8x8 BF16 coopmat) on M4 (`matrix8_bf16`),
/// - `vision_gemm_fp16` (FP16-FMA with exact-FP32 fallback) on M1/M2.
///
/// Falls back to `gemm_bf16_nt_bias` + elementwise op only if an unsupported
/// alignment/shape is passed.
#[allow(clippy::too_many_arguments)]
pub fn gemm_vision_bf16_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    c: &Tensor,
    epilogue: VisionGemmEpilogue,
) -> Result<()> {
    ensure!(a.shape().len() == 2 && b.shape().len() == 2, "vision gemm expects 2D A/B");
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.shape()[0];
    ensure!(b.shape() == [n, k], "B shape {:?} != [{n}, {k}]", b.shape());
    ensure!(bias.numel() == n, "bias numel {} != N {n}", bias.numel());
    ensure!(c.numel() == m * n, "C numel {} != {m}x{n}", c.numel());
    for t in [a, b, bias, c] {
        ensure!(t.dtype() == DType::BF16, "vision gemm expects BF16");
    }

    #[cfg(target_os = "linux")]
    {
        let a_ok = a.binding().1.is_multiple_of(4);
        let b_ok = b.binding().1.is_multiple_of(4);
        let k8 = k / 8;
        let idx32_ok = m.checked_mul(k8).is_some_and(|v| v <= u32::MAX as usize)
            && n.checked_mul(k8).is_some_and(|v| v <= u32::MAX as usize);
        if ctx.matrix_units() && k.is_multiple_of(16) && a_ok && b_ok && idx32_ok {
            let shb8_wgs = m.div_ceil(256).saturating_mul(n.div_ceil(64));
            let use_shb8 = ctx.is_m5_ultra()
                && m >= 1024
                && n >= 1024
                && k >= 512
                && shb8_wgs >= 256
                && ctx.max_workgroup_shared_memory() >= 16_384;
            let (name, m_tile, n_tile, tg) = if use_shb8 {
                ("vision_gemm_nax_shb8", 256usize, 64usize, 256usize)
            } else {
                ("vision_gemm_nax_p32", 64usize, 64usize, 64usize)
            };
            let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V4_0)?;
            return pass.dispatch_with(
                &pipeline,
                &[a.binding(), b.binding(), c.binding(), bias.binding()],
                &[
                    Param::U32(k as u32),
                    Param::U32(n as u32),
                    Param::U32(m as u32),
                    Param::U32(epilogue as u32),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(n_tile), m.div_ceil(m_tile), 1),
                    threadgroup: (tg, 1, 1),
                },
            );
        }
        if !ctx.matrix_units() && ctx.matrix8_bf16() {
            let pipeline = ctx.pipeline("vision_gemm_m8", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_with(
                &pipeline,
                &[a.binding(), b.binding(), c.binding(), bias.binding()],
                &[
                    Param::U32(k as u32),
                    Param::U32(n as u32),
                    Param::U32(m as u32),
                    Param::U32(epilogue as u32),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(64), m.div_ceil(64), 1),
                    threadgroup: (128, 1, 1),
                },
            );
        }
        if !ctx.matrix_units() && ctx.max_workgroup_invocations() >= 256 {
            let pipeline =
                ctx.pipeline("vision_gemm_fp16", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_with(
                &pipeline,
                &[a.binding(), b.binding(), c.binding(), bias.binding()],
                &[
                    Param::U32(k as u32),
                    Param::U32(n as u32),
                    Param::U32(m as u32),
                    Param::U32(epilogue as u32),
                ],
                Grid::Threadgroups {
                    groups: (n.div_ceil(128), m.div_ceil(64), 1),
                    threadgroup: (256, 1, 1),
                },
            );
        }
    }

    // Fallback for tiny odd-K shapes on NAX or non-Linux targets.
    match epilogue {
        VisionGemmEpilogue::Bias => {
            crate::kernels::gemm::gemm_bf16_nt_bias(ctx, pass, a, b, bias, c)
        }
        VisionGemmEpilogue::BiasGeluTanh => {
            crate::kernels::gemm::gemm_bf16_nt_bias(ctx, pass, a, b, bias, c)?;
            crate::kernels::elementwise::gelu_bf16(
                ctx,
                pass,
                c,
                crate::kernels::elementwise::Gelu::Tanh,
            )
        }
        VisionGemmEpilogue::BiasGeluErf => {
            crate::kernels::gemm::gemm_bf16_nt_bias(ctx, pass, a, b, bias, c)?;
            crate::kernels::elementwise::gelu_bf16(
                ctx,
                pass,
                c,
                crate::kernels::elementwise::Gelu::Erf,
            )
        }
        VisionGemmEpilogue::BiasResidualAdd => {
            anyhow::bail!(
                "VisionGemmEpilogue::BiasResidualAdd requires fused GPU path (K={k}, N={n}, M={m})"
            )
        }
    }
}

/// Non-NAX row-own sliding-window attention over BF16 KV caches
/// (`attention_swa_non_nax.comp`): replaces the 2-barriers-per-token scalar
/// loop of `sdpa_masked_bf16` with coalesced vector loads and zero in-loop
/// workgroup barriers.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_swa_non_nax_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &KvCache,
    v_cache: &KvCache,
    out: &Tensor,
    base_pos: usize,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> Result<()> {
    let kv_fmt = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    ensure!(
        kv_fmt == KvFormat::Bf16,
        "sdpa_swa_non_nax_bf16 expects KvFormat::Bf16, got {kv_fmt:?}"
    );
    let (kvh, max_seq, d) = k_cache.kv().shape();
    ensure!(
        d > 0 && d <= 256 && d.is_multiple_of(4),
        "sdpa_swa_non_nax_bf16 expects 0 < D <= 256 divisible by 4, got {d}"
    );
    ensure!(
        q.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "sdpa_swa_non_nax_bf16 expects BF16 q and out"
    );
    ensure!(
        q.binding().1.is_multiple_of(4) && out.binding().1.is_multiple_of(4),
        "sdpa_swa_non_nax_bf16 expects 4-byte-aligned q and out buffers"
    );
    ensure!(
        q.shape().len() == 3 && out.shape() == q.shape(),
        "sdpa_swa_non_nax_bf16 expects matching [m, nq, D] q and out"
    );
    let (m, nq, qd) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    ensure!(m > 0 && nq > 0 && qd == d, "sdpa_swa_non_nax_bf16 q shape mismatch");
    ensure!(
        nq <= u16::MAX as usize && m <= u16::MAX as usize,
        "sdpa_swa_non_nax_bf16 grid dimensions nq={nq}, m={m} exceed 65535"
    );
    ensure!(kvh > 0 && nq.is_multiple_of(kvh), "nq {nq} not a multiple of kvh {kvh}");
    let end = base_pos
        .checked_add(m)
        .ok_or_else(|| anyhow::anyhow!("sdpa_swa_non_nax_bf16 position overflow"))?;
    ensure!(end <= max_seq, "positions {base_pos}+{m} exceed max_seq {max_seq}");
    let window = sliding_window.unwrap_or(0);
    let window_u32 = if window >= max_seq { 0 } else { window };
    let cap = logit_softcap.unwrap_or(0.0);
    let active_keys = if window_u32 > 0 { end.min(window_u32) } else { end };
    let use_decode_split =
        m <= 4 && active_keys >= 64 && ctx.max_workgroup_invocations() >= 256;
    let (name, grid) = if use_decode_split {
        (
            "sdpa_swa_decode_bf16",
            Grid::Threadgroups { groups: (nq, m, 1), threadgroup: (256, 1, 1) },
        )
    } else {
        (
            "sdpa_swa_row_own_bf16",
            Grid::Threadgroups {
                groups: (nq, m.div_ceil(8), 1),
                threadgroup: (128, 1, 1),
            },
        )
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            k_cache.values.binding(),
            v_cache.values.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(base_pos),
            &u32_bytes(m),
            &u32_bytes(nq),
            &u32_bytes(nq / kvh),
            &scale.to_ne_bytes(),
            &u32_bytes(window_u32),
            &cap.to_ne_bytes(),
        ],
        grid,
    )
}

/// Non-NAX row-own sliding-window attention over affine Q4 block-32 KV caches
/// (`attention_swa_non_nax.comp`).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_swa_non_nax_q4(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &KvCache,
    v_cache: &KvCache,
    out: &Tensor,
    base_pos: usize,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> Result<()> {
    let kv_fmt = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
    ensure!(
        kv_fmt == KvFormat::Q4,
        "sdpa_swa_non_nax_q4 expects KvFormat::Q4, got {kv_fmt:?}"
    );
    let (kvh, max_seq, d) = k_cache.kv().shape();
    ensure!(
        d > 0 && d <= 256 && d.is_multiple_of(KV_Q4_GROUP),
        "sdpa_swa_non_nax_q4 expects 0 < D <= 256 divisible by {KV_Q4_GROUP}, got {d}"
    );
    ensure!(
        q.dtype() == DType::BF16 && out.dtype() == DType::BF16,
        "sdpa_swa_non_nax_q4 expects BF16 q and out"
    );
    ensure!(
        q.binding().1.is_multiple_of(4) && out.binding().1.is_multiple_of(4),
        "sdpa_swa_non_nax_q4 expects 4-byte-aligned q and out buffers"
    );
    ensure!(
        q.shape().len() == 3 && out.shape() == q.shape(),
        "sdpa_swa_non_nax_q4 expects matching [m, nq, D] q and out"
    );
    let (m, nq, qd) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    ensure!(m > 0 && nq > 0 && qd == d, "sdpa_swa_non_nax_q4 q shape mismatch");
    ensure!(
        nq <= u16::MAX as usize && m <= u16::MAX as usize,
        "sdpa_swa_non_nax_q4 grid dimensions nq={nq}, m={m} exceed 65535"
    );
    ensure!(kvh > 0 && nq.is_multiple_of(kvh), "nq {nq} not a multiple of kvh {kvh}");
    let end = base_pos
        .checked_add(m)
        .ok_or_else(|| anyhow::anyhow!("sdpa_swa_non_nax_q4 position overflow"))?;
    ensure!(end <= max_seq, "positions {base_pos}+{m} exceed max_seq {max_seq}");
    let window = sliding_window.unwrap_or(0);
    let window_u32 = if window >= max_seq { 0 } else { window };
    let cap = logit_softcap.unwrap_or(0.0);
    let active_keys = if window_u32 > 0 { end.min(window_u32) } else { end };
    let use_decode_split =
        m <= 4 && active_keys >= 64 && ctx.max_workgroup_invocations() >= 256;
    let (name, grid) = if use_decode_split {
        (
            "sdpa_swa_decode_q4",
            Grid::Threadgroups { groups: (nq, m, 1), threadgroup: (256, 1, 1) },
        )
    } else {
        (
            "sdpa_swa_row_own_q4",
            Grid::Threadgroups {
                groups: (nq, m.div_ceil(8), 1),
                threadgroup: (128, 1, 1),
            },
        )
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            k_cache.values.binding(),
            k_cache.kv().scales()?.binding(),
            v_cache.values.binding(),
            v_cache.kv().scales()?.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(base_pos),
            &u32_bytes(m),
            &u32_bytes(nq),
            &u32_bytes(nq / kvh),
            &scale.to_ne_bytes(),
            &u32_bytes(window_u32),
            &cap.to_ne_bytes(),
        ],
        grid,
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/vision.rs"]
mod tests;
