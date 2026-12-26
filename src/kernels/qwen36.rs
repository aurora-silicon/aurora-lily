//! Qwen3.6 kernels (`vulkan/qwen36.comp`): the embedding, the Gated
//! DeltaNet in f32 with the GGUF's tiled value heads, the attention's
//! norm/RoPE prep and output gate, the softmax router and the FFN's end.
//! GEMVs, GEMMs, RMSNorm and the routed experts are GLM's
//! (`kernels::glm53`); the attention itself is Qwen3.8's
//! (`kernels::attention`). The CPU reference is `crate::qwen36::reference`.

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::kernels::glm53::QWeight;
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// GLSL only (see `kernels::glm53`).
const SOURCE: &str = "";

/// The GDN head width the kernels are written for.
pub const GDN_DIM: usize = 128;
/// State columns one GDN scan threadgroup takes (4 subgroups of `COLS`).
const GDN_SCAN_COLS: usize = 16;
/// The attention head width the kernels are written for.
pub const HEAD_DIM: usize = 256;
/// Maximum rows supported by [`gdn_replay_batched`].
pub const GDN_REPLAY_BATCHED_MAX_ROWS: usize = 16;
/// Number of `u64` device addresses per GDN layer in the batched replay
/// pointer table (`qkv_base`, `conv_w`, `conv_state`, `ga_base`, `gb_base`,
/// `ssm_a`, `dt_bias`, `s_state`).
#[cfg(target_os = "linux")]
pub const GDN_REPLAY_PTRS_PER_LAYER: usize = 8;

/// Maximum rows for which multi-layer batched GDN rollback replay beats the
/// per-layer loop on this device (`0` when disabled or unsupported):
/// - Matrix-unit GPUs (M5 Max): `16` (1.77x faster at 3 rows, 2.43x at 7 rows).
/// - Non-matrix-unit GPUs (M4/M1): `4` (1.54x faster at 3 rows; at 5+ rows,
///   barrier-free `k::gdn` beats 1024-thread workgroups on narrower GPUs).
///
/// Disable with `LILY_QWEN36_GDN_REPLAY_BATCHED=0`.
pub fn gdn_replay_batched_max_rows(ctx: &MetalContext) -> usize {
    #[cfg(target_os = "linux")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let env_on = *ENABLED.get_or_init(|| {
            std::env::var_os("LILY_QWEN36_GDN_REPLAY_BATCHED").is_none_or(|v| v != "0")
        });
        if !env_on || ctx.max_workgroup_invocations() < 1024 {
            return 0;
        }
        if ctx.matrix_units() { GDN_REPLAY_BATCHED_MAX_ROWS } else { 4 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = ctx;
        0
    }
}

/// `snap_row` meaning "no snapshot".
pub const NO_SNAPSHOT: u32 = u32::MAX;

fn check(ts: &[(&Tensor, DType)]) -> Result<()> {
    for (t, d) in ts {
        ensure!(t.dtype() == *d, "Qwen3.6 kernel takes {d:?}, got {:?}", t.dtype());
    }
    Ok(())
}

/// `out[i]` = row `tokens[i]` of the embedding table, for `m` tokens.
pub fn embed(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    table: &QWeight,
    tokens: &Tensor,
    out: &Tensor,
    m: usize,
) -> Result<()> {
    if let Some(ref qw) = table.mlx {
        return crate::kernels::mlx_f32::embed(ctx, pass, qw, tokens, out, m, 1.0, 1);
    }
    check(&[(tokens, DType::U32), (out, DType::F32)])?;
    ensure!(out.numel() >= m * table.cols && tokens.numel() >= m, "embed of {m} rows");
    let name = match table.ty {
        GgmlType::Q4K => "qwen36_embed_q4_k",
        GgmlType::Q8_0 => "qwen36_embed_q8_0",
        t => anyhow::bail!("no embedding kernel for {t:?}"),
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[table.t.binding(), tokens.binding(), out.binding()],
        &[&u32_bytes(table.cols), &u32_bytes(table.row_bytes)],
        Grid::Threads { grid: (table.cols / 32, m, 1), threadgroup: (64, 1, 1) },
    )
}

/// One GDN layer's parameters on the GPU (f32, the GGUF's tensors).
pub struct GdnParams<'a> {
    /// `[C][4]` conv taps.
    pub conv_w: &'a Tensor,
    /// `[H]`: `-exp(A_log)`.
    pub ssm_a: &'a Tensor,
    pub dt_bias: &'a Tensor,
    /// `[128]` the output RMSNorm's weight.
    pub norm: &'a Tensor,
}

/// A GDN layer's recurrent state: the conv window and the delta-rule state.
pub struct GdnState<'a> {
    /// `[3][C]`.
    pub conv: &'a Tensor,
    /// `[H][128][128]`.
    pub s: &'a Tensor,
}

/// Where a run of rows also leaves the GDN state as it was after one of its
/// rows (speculative decoding's rollback point).
pub struct GdnSnapshot<'a> {
    pub row: usize,
    pub conv: &'a Tensor,
    pub s: &'a Tensor,
}

/// Staging for [`gdn`]'s chunked delta rule (prompt runs of
/// [`GDN_CHUNK_MIN_ROWS`] rows or more, on a GPU with matrix units): the
/// conv's rows as bf16 operands and the WY pass's per-chunk tiles, for up to
/// `rows` rows ([`gdn_chunk_shapes`]).
pub struct GdnChunk<'a> {
    /// BF16 `[rows][C]`: q (scaled) and k L2-normed, v.
    pub qkv: &'a Tensor,
    /// BF16 `[rows][H][128]` staging (`W` in legacy `2pass`/`nm` modes, or
    /// lower-triangular `T_w [rows/64, H, 64, 64]` in the first half in the
    /// default `_tw` reordered-`WS` path) and `U`.
    pub w: &'a Tensor,
    pub u: &'a Tensor,
    /// BF16 `[rows][H][64]`: the chunk's decayed causal Q K^T.
    pub p: &'a Tensor,
    /// F32 `[rows][H]`: the chunk's cumulative log-decay.
    pub g: &'a Tensor,
}

/// Tokens a chunk of the chunked delta rule takes (`GDN_CHUNK` in gdn.comp).
pub const GDN_CHUNK: usize = 64;
/// Rows from which a prompt run takes the chunked delta rule.
pub const GDN_CHUNK_MIN_ROWS: usize = 128;
/// Tokens a chunk of the non-NAX M8 chunked delta rule takes (`M8_C` in
/// `qwen36_gdn_m8.comp`).
pub const GDN_M8_CHUNK: usize = 32;
/// Minimum rows from which a non-NAX prompt run without a snapshot takes the
/// M8 32-row chunked delta rule (`qwen36_gdn_wy_m8` + `qwen36_gdn_scan_m8`).
pub const GDN_M8_CHUNK_MIN_ROWS: usize = 64;

/// Whether the device can run the non-NAX 32-row M8 chunked GDN scan
/// (`qwen36_gdn_wy_m8` + `qwen36_gdn_scan_m8`): subgroup 8x8x8 FP16 -> FP32
/// cooperative matrices without 16x16 matrix units, and workgroups of at
/// least 128 threads and 16 KiB shared memory.
pub fn gdn_m8_chunk_supported(ctx: &MetalContext) -> bool {
    !ctx.matrix_units()
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 128
        && ctx.max_workgroup_shared_memory() >= 16_384
}

/// Staging for the non-NAX M8 32-row two-pass chunked GDN scan (`qwen36_gdn_m8.comp`).
pub struct GdnM8Chunk<'a> {
    /// F16 `[m_pad][C]`: L2-normed q, L2-normed k, raw v (zero-padded past `m`).
    pub qkv_f16: &'a Tensor,
    /// F16 `[m_pad/32][H][32][32]`: lower-triangular WY matrix `T_w`.
    pub tw_f16: &'a Tensor,
    /// F16 `[m_pad][H][128]`: `U = T_u * V`.
    pub u_f16: &'a Tensor,
    /// F16 `[m_pad/32][H][32][32]`: lower-triangular decayed `Q * K^T`.
    pub p_f16: &'a Tensor,
    /// F32 `[m_pad][H]`: per-chunk cumulative log-decay `G`.
    pub g_cum: &'a Tensor,
}

/// Optional hoisted preparation and M8 chunked scan staging for
/// [`gdn_with_prep`].
pub struct GdnPrep<'a> {
    /// F32 `[rows][H][2]` (or `[m_pad][H][2]` when `m8` is `Some`): `(decay,
    /// beta)` for the exact Phase 1 serial scan or `(log_decay, beta)` for the
    /// Phase 2 M8 chunked scan.
    pub gates: &'a Tensor,
    /// Optional 5-tensor staging for the non-NAX M8 32-row two-pass chunked
    /// scan (`qwen36_gdn_wy_m8` + `qwen36_gdn_scan_m8`).
    pub m8: Option<&'a GdnM8Chunk<'a>>,
}

/// Element counts and types of [`GdnM8Chunk`]'s 5 tensors (`qkv_f16`,
/// `tw_f16`, `u_f16`, `p_f16`, `g_cum`) for `rows` rows (padded up to a
/// multiple of [`GDN_M8_CHUNK`]) of `k_heads` key and `h` value heads.
pub fn gdn_m8_chunk_shapes(
    rows: usize,
    k_heads: usize,
    h: usize,
) -> [(usize, DType); 5] {
    let m_pad = rows.next_multiple_of(GDN_M8_CHUNK);
    let ch = (2 * k_heads + h) * GDN_DIM;
    [
        (m_pad * ch, DType::F16),
        (m_pad * h * GDN_M8_CHUNK, DType::F16),
        (m_pad * h * GDN_DIM, DType::F16),
        (m_pad * h * GDN_M8_CHUNK, DType::F16),
        (m_pad * h, DType::F32),
    ]
}

/// Element counts and types of [`GdnChunk`]'s tensors (`qkv`, `w`, `u`,
/// `p`, `g`) for `rows` rows of `k_heads` key and `h` value heads.
pub fn gdn_chunk_shapes(rows: usize, k_heads: usize, h: usize) -> [(usize, DType); 5] {
    let ch = (2 * k_heads + h) * GDN_DIM;
    [
        (rows * ch, DType::BF16),
        (rows * h * GDN_DIM, DType::BF16),
        (rows * h * GDN_DIM, DType::BF16),
        (rows * h * GDN_CHUNK, DType::BF16),
        (rows * h, DType::F32),
    ]
}

/// The GDN over `m` consecutive rows: the conv of the mixed projection
/// `qkv` (`[m][C]`) into `c` (silu'd), the delta rule into `o`
/// (`[m][H][128]`), the gated RMSNorm with `z` into `y` (`[m][H][128]`).
/// With `snap`, the conv window and state after row `snap.row` are also
/// written there. With `chunk`, a prompt run of [`GDN_CHUNK_MIN_ROWS`] or
/// more rows without a snapshot takes the delta rule a chunk of
/// [`GDN_CHUNK`] rows at a time on the matrix units (gdn.comp's chunked
/// passes, bf16 operands; a ragged tail continues token by token).
#[allow(clippy::too_many_arguments)]
pub fn gdn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &GdnParams<'_>,
    st: &GdnState<'_>,
    snap: Option<&GdnSnapshot<'_>>,
    chunk: Option<&GdnChunk<'_>>,
    qkv: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    z: &Tensor,
    c: &Tensor,
    o: &Tensor,
    y: &Tensor,
    m: usize,
    k_heads: usize,
    eps: f32,
) -> Result<()> {
    gdn_with_prep(
        ctx, pass, p, st, snap, chunk, None, qkv, alpha, beta, z, c, o, y, m, k_heads,
        eps,
    )
}

/// [`gdn`] with optional hoisted gate preparation and non-NAX M8 8-row
/// chunked scan staging (`prep`).
///
/// For `m > 4` on non-NAX GPUs:
/// - When `snap.is_none()`, `m >= GDN_M8_CHUNK_MIN_ROWS`,
///   [`gdn_m8_chunk_supported`] holds, `prep` provides `qkv_f16`, and
///   `LILY_GDN_SCAN_KERNEL` is not `"serial"`, runs `qwen36_gdn_conv_rows_prep_f16`
///   and `qwen36_gdn_chunk_m8` (8-row FP16->FP32 cooperative-matrix WY scan with
///   FP32 recurrent state, handling ragged tails in-kernel).
/// - Otherwise runs the exact Phase 1 path (`qwen36_gdn_conv_rows_prep_f32` and
///   `qwen36_gdn_scan_prepped_gates` when `prep` is given, or
///   `qwen36_gdn_scan_prepped` when `prep` is `None`), which hoists Q/K L2
///   normalization and scalar gate math out of the 32 value-column subgroups
///   while preserving the exact FP32 recurrence and reduction order.
#[allow(clippy::too_many_arguments)]
pub fn gdn_with_prep(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &GdnParams<'_>,
    st: &GdnState<'_>,
    snap: Option<&GdnSnapshot<'_>>,
    chunk: Option<&GdnChunk<'_>>,
    prep: Option<&GdnPrep<'_>>,
    qkv: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    z: &Tensor,
    c: &Tensor,
    o: &Tensor,
    y: &Tensor,
    m: usize,
    k_heads: usize,
    eps: f32,
) -> Result<()> {
    let h = p.ssm_a.numel();
    ensure!(k_heads > 0 && h.is_multiple_of(k_heads), "{h} value heads over {k_heads}");
    let ch = (2 * k_heads + h) * GDN_DIM;
    for t in [qkv, alpha, beta, z, c, o, p.conv_w, p.ssm_a, p.dt_bias, p.norm] {
        check(&[(t, DType::F32)])?;
    }
    ensure!(
        matches!(y.dtype(), DType::F32 | DType::BF16),
        "Qwen3.6 kernel takes F32 or BF16 y, got {:?}",
        y.dtype()
    );
    check(&[(st.conv, DType::F32), (st.s, DType::F32)])?;
    ensure!(qkv.numel() >= m * ch && c.numel() >= m * ch, "GDN qkv of {m} rows");
    ensure!(alpha.numel() >= m * h && beta.numel() >= m * h, "GDN gates of {m} rows");
    let inner = h * GDN_DIM;
    ensure!(
        z.numel() >= m * inner && o.numel() >= m * inner && y.numel() >= m * inner,
        "GDN outputs of {m} rows"
    );
    ensure!(p.conv_w.numel() == 4 * ch && st.conv.numel() == 3 * ch, "GDN conv shapes");
    ensure!(st.s.numel() == h * GDN_DIM * GDN_DIM, "GDN state of {}", st.s.numel());
    ensure!(p.norm.numel() == GDN_DIM, "GDN norm of {}", p.norm.numel());
    let snap_row = snap.map_or(NO_SNAPSHOT, |s| s.row as u32);
    if let Some(s) = snap {
        ensure!(s.row < m, "snapshot after row {} of {m}", s.row);
        ensure!(
            s.conv.numel() == st.conv.numel() && s.s.numel() == st.s.numel(),
            "snapshot shapes"
        );
    }
    let conv_bindings = [
        qkv.binding(),
        p.conv_w.binding(),
        st.conv.binding(),
        c.binding(),
        snap.map_or(st.conv, |s| s.conv).binding(),
    ];
    let conv_params: [&[u8]; 3] =
        [&u32_bytes(ch), &u32_bytes(m), &snap_row.to_ne_bytes()];
    // Prompt runs: the conv row-parallel, its window moved beside the scan.
    let rows = m > 4;
    let chunk = chunk.filter(|_| {
        rows && snap.is_none() && m >= GDN_CHUNK_MIN_ROWS && ctx.matrix_units()
    });
    static Q36_SCAN_MODE: std::sync::OnceLock<Option<String>> =
        std::sync::OnceLock::new();
    let forced_mode =
        Q36_SCAN_MODE.get_or_init(|| std::env::var("LILY_GDN_SCAN_KERNEL").ok());
    let m8_allowed = match forced_mode.as_deref() {
        Some("serial") => false,
        Some("gdn_chunk_m8") => true,
        _ => true,
    };
    let m8_chunk = if chunk.is_none()
        && rows
        && snap.is_none()
        && m8_allowed
        && m >= GDN_M8_CHUNK_MIN_ROWS
        && gdn_m8_chunk_supported(ctx)
        && let Some(pr) = prep
        && let Some(mc) = pr.m8
    {
        Some((pr.gates, mc))
    } else {
        None
    };
    let m_pad = m.next_multiple_of(GDN_M8_CHUNK);
    let prep_gates = prep.map(|pr| pr.gates);
    if let Some(g) = prep_gates {
        check(&[(g, DType::F32)])?;
        let need_rows = if m8_chunk.is_some() { m_pad } else { m };
        ensure!(g.numel() >= need_rows * h * 2, "GDN prep gates of {need_rows} rows");
    }
    if let Some((_, mc)) = m8_chunk {
        for (t, (n, ty)) in [mc.qkv_f16, mc.tw_f16, mc.u_f16, mc.p_f16, mc.g_cum]
            .into_iter()
            .zip(gdn_m8_chunk_shapes(m, k_heads, h))
        {
            ensure!(
                t.numel() >= n && t.dtype() == ty,
                "GDN M8 chunk staging of {m} rows"
            );
        }
    }
    let (wy_name, scan_name) = match forced_mode.as_deref() {
        Some("gdn_chunk_2pass") => ("gdn_chunk_wy3_q36", "gdn_chunk_scan_q36"),
        Some("gdn_chunk_nm") => ("gdn_chunk_wy3_nm_q36", "gdn_chunk_scan_v2_q36"),
        Some("gdn_chunk") | Some("gdn_chunk_tw") | Some("gdn_chunk_m8")
        | Some("serial") | None => ("gdn_chunk_wy3_tw_q36", "gdn_chunk_scan_tw_q36"),
        Some(other) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                eprintln!(
                    "qwen36::gdn: unrecognized LILY_GDN_SCAN_KERNEL={other:?}, using gdn_chunk_tw"
                );
            });
            ("gdn_chunk_wy3_tw_q36", "gdn_chunk_scan_tw_q36")
        }
    };
    let m_main = m - m % GDN_CHUNK;
    if let Some(chunk) = chunk {
        for (t, (n, ty)) in [chunk.qkv, chunk.w, chunk.u, chunk.p, chunk.g]
            .into_iter()
            .zip(gdn_chunk_shapes(m, k_heads, h))
        {
            ensure!(t.numel() >= n && t.dtype() == ty, "GDN chunk staging of {m} rows");
        }
        // The conv with the chunked passes' bf16 operands; c for the tail.
        let conv =
            ctx.pipeline("qwen36_gdn_conv_rows_prep", SOURCE, MslVersion::V3_1)?;
        let mut bindings = conv_bindings.to_vec();
        bindings.push(chunk.qkv.binding());
        pass.dispatch_at(
            &conv,
            &bindings,
            &[
                &u32_bytes(ch),
                &u32_bytes(k_heads),
                &u32_bytes(h),
                &f32_bytes(eps),
                &u32_bytes(m_main),
            ],
            Grid::Threadgroups {
                groups: ((2 * k_heads + h).div_ceil(8), m, 1),
                threadgroup: (256, 1, 1),
            },
        )?;
    } else if let Some((gates, mc)) = m8_chunk {
        let conv =
            ctx.pipeline("qwen36_gdn_conv_rows_prep_f16", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &conv,
            &[
                qkv.binding(),
                p.conv_w.binding(),
                st.conv.binding(),
                mc.qkv_f16.binding(),
                alpha.binding(),
                beta.binding(),
                p.ssm_a.binding(),
                p.dt_bias.binding(),
                gates.binding(),
            ],
            &[
                &u32_bytes(ch),
                &u32_bytes(k_heads),
                &u32_bytes(h),
                &f32_bytes(eps),
                &u32_bytes(1),
                &u32_bytes(m),
            ],
            Grid::Threadgroups {
                groups: ((2 * k_heads + h).div_ceil(8), m_pad, 1),
                threadgroup: (256, 1, 1),
            },
        )?;
    } else if rows {
        let write_gates = u32::from(prep_gates.is_some());
        let gates_buf = prep_gates.unwrap_or(alpha);
        let conv =
            ctx.pipeline("qwen36_gdn_conv_rows_prep_f32", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &conv,
            &[
                qkv.binding(),
                p.conv_w.binding(),
                st.conv.binding(),
                c.binding(),
                alpha.binding(),
                beta.binding(),
                p.ssm_a.binding(),
                p.dt_bias.binding(),
                gates_buf.binding(),
            ],
            &[
                &u32_bytes(ch),
                &u32_bytes(k_heads),
                &u32_bytes(h),
                &f32_bytes(eps),
                &write_gates.to_ne_bytes(),
                &u32_bytes(m),
            ],
            Grid::Threadgroups {
                groups: ((2 * k_heads + h).div_ceil(8), m, 1),
                threadgroup: (256, 1, 1),
            },
        )?;
    } else {
        let conv = ctx.pipeline("qwen36_gdn_conv", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &conv,
            &conv_bindings,
            &conv_params,
            Grid::Threads { grid: (ch, 1, 1), threadgroup: (128, 1, 1) },
        )?;
    }
    pass.memory_barrier()?;
    if rows {
        let window =
            ctx.pipeline("qwen36_gdn_conv_window", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &window,
            &conv_bindings,
            &conv_params,
            Grid::Threads { grid: (ch, 1, 1), threadgroup: (256, 1, 1) },
        )?;
    }
    // The token-serial scan of unnormalized `c` rows `t0..m` (used for `m <= 4`
    // and for the NAX chunked ragged tail where `qwen36_gdn_conv_rows_prep`
    // leaves `c` unnormalized).
    let serial_raw = |t0: usize| -> Result<()> {
        let n = m - t0;
        let (cv, av, bv, ov) = (
            c.view(t0 * ch, &[n * ch])?,
            alpha.view(t0 * h, &[n * h])?,
            beta.view(t0 * h, &[n * h])?,
            o.view(t0 * inner, &[n * inner])?,
        );
        let scan = ctx.pipeline("qwen36_gdn_scan", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &scan,
            &[
                cv.binding(),
                av.binding(),
                bv.binding(),
                p.ssm_a.binding(),
                p.dt_bias.binding(),
                st.s.binding(),
                ov.binding(),
                snap.map_or(st.s, |s| s.s).binding(),
            ],
            &[
                &u32_bytes(k_heads),
                &u32_bytes(h),
                &u32_bytes(n),
                &snap_row.to_ne_bytes(),
                &f32_bytes(eps),
            ],
            Grid::Threadgroups {
                groups: (h, GDN_DIM / GDN_SCAN_COLS, 1),
                threadgroup: (128, 1, 1),
            },
        )
    };
    if let Some(chunk) = chunk {
        // Beside the window move: the WY pass (4-block masked Neumann by default).
        let vpk = h / k_heads;
        let wy = ctx.pipeline(wy_name, SOURCE, MslVersion::V3_1)?;
        ensure!(
            vpk <= 3,
            "the chunked WY pass takes up to 3 value heads a key head, not {vpk}"
        );
        pass.dispatch_at(
            &wy,
            &[
                chunk.qkv.binding(),
                chunk.qkv.binding(),
                alpha.binding(),
                beta.binding(),
                p.ssm_a.binding(),
                p.dt_bias.binding(),
                chunk.w.binding(),
                chunk.u.binding(),
                chunk.p.binding(),
                chunk.g.binding(),
            ],
            &[&u32_bytes(m_main), &u32_bytes(h), &u32_bytes(vpk)],
            Grid::Threadgroups {
                groups: (m_main / GDN_CHUNK, k_heads, 1),
                threadgroup: (256, 1, 1),
            },
        )?;
        pass.memory_barrier()?;
        let scan = ctx.pipeline(scan_name, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &scan,
            &[
                chunk.qkv.binding(),
                chunk.w.binding(),
                chunk.u.binding(),
                chunk.p.binding(),
                chunk.g.binding(),
                st.s.binding(),
                o.binding(),
            ],
            &[&u32_bytes(m_main), &u32_bytes(h), &u32_bytes(vpk)],
            Grid::Threadgroups {
                groups: (GDN_DIM / 16, h, 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.memory_barrier()?;
        if m_main < m {
            serial_raw(m_main)?;
            pass.memory_barrier()?;
        }
    } else if let Some((gates, mc)) = m8_chunk {
        // Beside the window move: parallel 32-row WY preparation.
        let wy = ctx.pipeline("qwen36_gdn_wy_m8", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &wy,
            &[
                mc.qkv_f16.binding(),
                gates.binding(),
                mc.tw_f16.binding(),
                mc.u_f16.binding(),
                mc.p_f16.binding(),
                mc.g_cum.binding(),
            ],
            &[&u32_bytes(k_heads), &u32_bytes(h), &u32_bytes(m_pad)],
            Grid::Threadgroups {
                groups: (m_pad / GDN_M8_CHUNK, k_heads, 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.memory_barrier()?;
        let scan = ctx.pipeline("qwen36_gdn_scan_m8", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &scan,
            &[
                mc.qkv_f16.binding(),
                mc.tw_f16.binding(),
                mc.u_f16.binding(),
                mc.p_f16.binding(),
                mc.g_cum.binding(),
                st.s.binding(),
                o.binding(),
            ],
            &[&u32_bytes(k_heads), &u32_bytes(h), &u32_bytes(m), &u32_bytes(m_pad)],
            Grid::Threadgroups {
                groups: (GDN_DIM / 16, h, 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.memory_barrier()?;
    } else if rows {
        let (scan_kernel, b1) = if let Some(gates) = prep_gates {
            ("qwen36_gdn_scan_prepped_gates", gates.binding())
        } else {
            ("qwen36_gdn_scan_prepped", alpha.binding())
        };
        let scan = ctx.pipeline(scan_kernel, SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &scan,
            &[
                c.binding(),
                b1,
                beta.binding(),
                p.ssm_a.binding(),
                p.dt_bias.binding(),
                st.s.binding(),
                o.binding(),
                snap.map_or(st.s, |s| s.s).binding(),
            ],
            &[
                &u32_bytes(k_heads),
                &u32_bytes(h),
                &u32_bytes(m),
                &snap_row.to_ne_bytes(),
            ],
            Grid::Threadgroups {
                groups: (h, GDN_DIM / GDN_SCAN_COLS, 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        pass.memory_barrier()?;
    } else {
        serial_raw(0)?;
        pass.memory_barrier()?;
    }
    let out_rows = m * h;
    let out_name =
        if y.dtype() == DType::BF16 { "qwen36_gdn_out_bf16" } else { "qwen36_gdn_out" };
    let out = ctx.pipeline(out_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &out,
        &[o.binding(), z.binding(), p.norm.binding(), y.binding()],
        &[&u32_bytes(out_rows), &f32_bytes(eps)],
        Grid::Threadgroups {
            groups: (out_rows.div_ceil(4), 1, 1),
            threadgroup: (GDN_DIM, 1, 1),
        },
    )
}

/// Direct dispatch of the non-NAX M8 32-row two-pass chunked GDN path (for any
/// `m >= 1` without a snapshot, bypassing `GDN_M8_CHUNK_MIN_ROWS` and
/// `LILY_GDN_SCAN_KERNEL`), used by unit tests and microbenchmarks.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdn_m8_chunk_direct(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &GdnParams<'_>,
    st: &GdnState<'_>,
    mc: &GdnM8Chunk<'_>,
    gates: &Tensor,
    qkv: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    z: &Tensor,
    o: &Tensor,
    y: &Tensor,
    m: usize,
    k_heads: usize,
    eps: f32,
) -> Result<()> {
    let h = p.ssm_a.numel();
    let ch = (2 * k_heads + h) * GDN_DIM;
    let m_pad = m.next_multiple_of(GDN_M8_CHUNK);
    ensure!(gdn_m8_chunk_supported(ctx), "M8 chunked GDN not supported on this GPU");
    let conv =
        ctx.pipeline("qwen36_gdn_conv_rows_prep_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &conv,
        &[
            qkv.binding(),
            p.conv_w.binding(),
            st.conv.binding(),
            mc.qkv_f16.binding(),
            alpha.binding(),
            beta.binding(),
            p.ssm_a.binding(),
            p.dt_bias.binding(),
            gates.binding(),
        ],
        &[
            &u32_bytes(ch),
            &u32_bytes(k_heads),
            &u32_bytes(h),
            &f32_bytes(eps),
            &u32_bytes(1),
            &u32_bytes(m),
        ],
        Grid::Threadgroups {
            groups: ((2 * k_heads + h).div_ceil(8), m_pad, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    let window = ctx.pipeline("qwen36_gdn_conv_window", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &window,
        &[
            qkv.binding(),
            p.conv_w.binding(),
            st.conv.binding(),
            qkv.binding(),
            st.conv.binding(),
        ],
        &[&u32_bytes(ch), &u32_bytes(m), &NO_SNAPSHOT.to_ne_bytes()],
        Grid::Threads { grid: (ch, 1, 1), threadgroup: (256, 1, 1) },
    )?;
    let wy = ctx.pipeline("qwen36_gdn_wy_m8", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &wy,
        &[
            mc.qkv_f16.binding(),
            gates.binding(),
            mc.tw_f16.binding(),
            mc.u_f16.binding(),
            mc.p_f16.binding(),
            mc.g_cum.binding(),
        ],
        &[&u32_bytes(k_heads), &u32_bytes(h), &u32_bytes(m_pad)],
        Grid::Threadgroups {
            groups: (m_pad / GDN_M8_CHUNK, k_heads, 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.memory_barrier()?;
    let scan = ctx.pipeline("qwen36_gdn_scan_m8", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &scan,
        &[
            mc.qkv_f16.binding(),
            mc.tw_f16.binding(),
            mc.u_f16.binding(),
            mc.p_f16.binding(),
            mc.g_cum.binding(),
            st.s.binding(),
            o.binding(),
        ],
        &[&u32_bytes(k_heads), &u32_bytes(h), &u32_bytes(m), &u32_bytes(m_pad)],
        Grid::Threadgroups { groups: (GDN_DIM / 16, h, 1), threadgroup: (128, 1, 1) },
    )?;
    pass.memory_barrier()?;
    let out_rows = m * h;
    let out_name =
        if y.dtype() == DType::BF16 { "qwen36_gdn_out_bf16" } else { "qwen36_gdn_out" };
    let out = ctx.pipeline(out_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &out,
        &[o.binding(), z.binding(), p.norm.binding(), y.binding()],
        &[&u32_bytes(out_rows), &f32_bytes(eps)],
        Grid::Threadgroups {
            groups: (out_rows.div_ceil(4), 1, 1),
            threadgroup: (GDN_DIM, 1, 1),
        },
    )
}

/// The attention inputs of `m` rows at positions `pos0..`: q (the q halves
/// of `qg`'s `[q | gate]` heads) and k RMSNormed with their head weights and
/// rotated (NeoX, first `rot` dims), v converted, all to bfloat.
#[allow(clippy::too_many_arguments)]
pub fn attn_prep(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    q_out: &Tensor,
    k_out: &Tensor,
    v_out: &Tensor,
    m: usize,
    nq: usize,
    nkv: usize,
    pos0: usize,
    rot: usize,
    base: f32,
    eps: f32,
) -> Result<()> {
    let d = HEAD_DIM;
    for t in [qg, k, v, q_norm, k_norm] {
        check(&[(t, DType::F32)])?;
    }
    for t in [q_out, k_out, v_out] {
        check(&[(t, DType::BF16)])?;
    }
    ensure!(
        qg.numel() >= m * nq * 2 * d && q_out.numel() >= m * nq * d,
        "q of {m} rows"
    );
    ensure!(
        k.numel() >= m * nkv * d
            && v.numel() >= m * nkv * d
            && k_out.numel() >= m * nkv * d
            && v_out.numel() >= m * nkv * d,
        "k/v of {m} rows"
    );
    ensure!(rot.is_multiple_of(2) && rot <= d, "rotary dims {rot}");
    if rot.is_multiple_of(64) {
        let name = crate::kernels::attention::bits(
            ctx,
            "qwen36_attn_prep_sg",
            "qwen36_attn_prep_sg_bits",
        );
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        let total_heads = m * (nq + nkv);
        return pass.dispatch_at(
            &pipeline,
            &[
                qg.binding(),
                k.binding(),
                v.binding(),
                q_norm.binding(),
                k_norm.binding(),
                q_out.binding(),
                k_out.binding(),
                v_out.binding(),
            ],
            &[
                &u32_bytes(nq),
                &u32_bytes(nkv),
                &u32_bytes(pos0),
                &u32_bytes(rot),
                &f32_bytes(base),
                &f32_bytes(eps),
                &u32_bytes(m),
            ],
            Grid::Threadgroups {
                groups: (total_heads.div_ceil(4), 1, 1),
                threadgroup: (128, 1, 1),
            },
        );
    }
    let name = crate::kernels::attention::bits(
        ctx,
        "qwen36_attn_prep",
        "qwen36_attn_prep_bits",
    );
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            qg.binding(),
            k.binding(),
            v.binding(),
            q_norm.binding(),
            k_norm.binding(),
            q_out.binding(),
            k_out.binding(),
            v_out.binding(),
        ],
        &[
            &u32_bytes(nq),
            &u32_bytes(nkv),
            &u32_bytes(pos0),
            &u32_bytes(rot),
            &f32_bytes(base),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups { groups: (m, nq + nkv, 1), threadgroup: (d, 1, 1) },
    )
}

/// Zero-barrier fused BF16 attention prep: splits `qg` (`[m, nq, 2 * 256]`
/// per-head `[q | gate]`) into raw BF16 `gate_out` and subgroup-RMSNormed
/// (gain `w_bias + norm`), NeoX-rotated BF16 `q_out`, and similarly norms and
/// rotates `k_in` into `k_out` (`[m, nkv, 256]`).
#[allow(clippy::too_many_arguments)]
pub fn attn_prep_bf16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    k_in: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    q_out: &Tensor,
    k_out: &Tensor,
    gate_out: &Tensor,
    m: usize,
    nq: usize,
    nkv: usize,
    pos0: usize,
    rot: usize,
    base: f32,
    eps: f32,
    w_bias: f32,
) -> Result<()> {
    let d = HEAD_DIM;
    for t in [qg, k_in, q_norm, k_norm, q_out, k_out, gate_out] {
        check(&[(t, DType::BF16)])?;
    }
    ensure!(m > 0 && nq > 0 && nkv > 0, "attn_prep_bf16 empty shape");
    ensure!(rot > 0 && rot <= d && rot.is_multiple_of(64), "rotary dims {rot}");
    ensure!(
        qg.numel() >= m * nq * 2 * d
            && q_out.numel() >= m * nq * d
            && gate_out.numel() >= m * nq * d,
        "q/gate of {m} rows"
    );
    ensure!(
        k_in.numel() >= m * nkv * d && k_out.numel() >= m * nkv * d,
        "k of {m} rows"
    );
    ensure!(q_norm.numel() >= d && k_norm.numel() >= d, "q/k norm weights");
    #[cfg(target_os = "linux")]
    {
        crate::kernels::ensure_disjoint(qg, q_out, "attn_prep_bf16 qg/q_out")?;
        crate::kernels::ensure_disjoint(qg, gate_out, "attn_prep_bf16 qg/gate_out")?;
        crate::kernels::ensure_disjoint(
            q_out,
            gate_out,
            "attn_prep_bf16 q_out/gate_out",
        )?;
        crate::kernels::ensure_disjoint(qg, k_out, "attn_prep_bf16 qg/k_out")?;
        crate::kernels::ensure_disjoint(k_in, q_out, "attn_prep_bf16 k_in/q_out")?;
        crate::kernels::ensure_disjoint(
            k_in,
            gate_out,
            "attn_prep_bf16 k_in/gate_out",
        )?;
        crate::kernels::ensure_disjoint(q_out, k_out, "attn_prep_bf16 q_out/k_out")?;
        crate::kernels::ensure_disjoint(
            k_out,
            gate_out,
            "attn_prep_bf16 k_out/gate_out",
        )?;
        crate::kernels::ensure_disjoint(q_norm, q_out, "attn_prep_bf16 q_norm/q_out")?;
        crate::kernels::ensure_disjoint(q_norm, k_out, "attn_prep_bf16 q_norm/k_out")?;
        crate::kernels::ensure_disjoint(
            q_norm,
            gate_out,
            "attn_prep_bf16 q_norm/gate_out",
        )?;
        crate::kernels::ensure_disjoint(k_norm, q_out, "attn_prep_bf16 k_norm/q_out")?;
        crate::kernels::ensure_disjoint(k_norm, k_out, "attn_prep_bf16 k_norm/k_out")?;
        crate::kernels::ensure_disjoint(
            k_norm,
            gate_out,
            "attn_prep_bf16 k_norm/gate_out",
        )?;
        // Exact in-place k_in == k_out is safe because each subgroup loads its
        // head's 256 elements into registers before writing back.
        let (kb, ko) = k_in.binding();
        let (ob, oo) = k_out.binding();
        let same_k = kb.address() + ko as u64 == ob.address() + oo as u64
            && k_in.byte_len() == k_out.byte_len();
        if !same_k {
            crate::kernels::ensure_disjoint(k_in, k_out, "attn_prep_bf16 k_in/k_out")?;
        }
    }
    let pipeline = ctx.pipeline("qwen36_attn_prep_bf16", SOURCE, MslVersion::V3_1)?;
    let total_heads = m * (nq + nkv);
    pass.dispatch_at(
        &pipeline,
        &[
            qg.binding(),
            k_in.binding(),
            q_norm.binding(),
            k_norm.binding(),
            q_out.binding(),
            k_out.binding(),
            gate_out.binding(),
        ],
        &[
            &u32_bytes(nq),
            &u32_bytes(nkv),
            &u32_bytes(pos0),
            &u32_bytes(rot),
            &f32_bytes(base),
            &f32_bytes(eps),
            &u32_bytes(m),
            &f32_bytes(w_bias),
        ],
        Grid::Threadgroups {
            groups: (total_heads.div_ceil(4), 1, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// `y = attn * sigmoid(gate)` over `m` rows of `nq` heads.
pub fn attn_gate(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    attn: &Tensor,
    qg: &Tensor,
    y: &Tensor,
    m: usize,
    nq: usize,
) -> Result<()> {
    check(&[(attn, DType::BF16), (qg, DType::F32), (y, DType::F32)])?;
    let n = nq * HEAD_DIM;
    ensure!(
        attn.numel() >= m * n && y.numel() >= m * n && qg.numel() >= 2 * m * n,
        "gate"
    );
    let name = crate::kernels::attention::bits(
        ctx,
        "qwen36_attn_gate",
        "qwen36_attn_gate_bits",
    );
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[attn.binding(), qg.binding(), y.binding()],
        &[&u32_bytes(nq)],
        Grid::Threads { grid: (n, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// The softmax router's top `k` of `n_expert` per row, weights normalized.
#[allow(clippy::too_many_arguments)]
pub fn router(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    m: usize,
    n_expert: usize,
    k: usize,
) -> Result<()> {
    check(&[(logits, DType::F32), (sel, DType::U32), (weights, DType::F32)])?;
    ensure!(
        n_expert <= 256 && k <= 32 && k <= n_expert,
        "router of {n_expert}, top {k}"
    );
    ensure!(
        logits.numel() >= m * n_expert
            && sel.numel() >= m * k
            && weights.numel() >= m * k,
        "router of {m} rows"
    );
    let pipeline = ctx.pipeline("qwen36_router", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), sel.binding(), weights.binding()],
        &[&u32_bytes(n_expert), &u32_bytes(k)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// `x += moe + shared * sigmoid(g)` over `m` rows of `hidden`.
#[allow(clippy::too_many_arguments)]
pub fn ffn_residual(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    moe: &Tensor,
    shared: &Tensor,
    g: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<()> {
    for t in [x, moe, shared, g] {
        check(&[(t, DType::F32)])?;
    }
    ensure!(
        x.numel() >= m * hidden
            && moe.numel() >= m * hidden
            && shared.numel() >= m * hidden,
        "residual of {m} rows"
    );
    let pipeline = ctx.pipeline("qwen36_ffn_residual", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), moe.binding(), shared.binding(), g.binding()],
        &[&u32_bytes(hidden)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Router logits (`out[t][e] = router[e] . x[t]`) and the shared expert's
/// gate logit (`gout[t]`) of `m` rows in f32.
#[allow(clippy::too_many_arguments)]
pub fn router_logits(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    router: &QWeight,
    shared_gate: &QWeight,
    x: &Tensor,
    out: &Tensor,
    gout: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(
        router.ty == GgmlType::F32 && shared_gate.ty == GgmlType::F32,
        "router weights must be F32"
    );
    let (kk, e) = (router.cols, router.rows);
    ensure!(
        shared_gate.cols == kk && shared_gate.rows == 1,
        "shared expert gate shape"
    );
    ensure!(kk.is_multiple_of(4), "router rows of {kk}");
    check(&[(x, DType::F32), (out, DType::F32), (gout, DType::F32)])?;
    ensure!(
        x.numel() >= m * kk && out.numel() >= m * e && gout.numel() >= m,
        "router rows"
    );
    let pipeline = ctx.pipeline("qwen36_router_logits", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            router.t.binding(),
            shared_gate.t.binding(),
            x.binding(),
            out.binding(),
            gout.binding(),
        ],
        &[&u32_bytes(kk), &u32_bytes(e), &u32_bytes(m)],
        Grid::Threadgroups {
            groups: (m.div_ceil(4), (e + 1).div_ceil(8), 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// `y = shared * sigmoid(g)` over `m` rows of `hidden` (the prompt path's
/// shared expert, before the grouped routed sum is added to it).
pub fn shared_gate(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    shared: &Tensor,
    g: &Tensor,
    y: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<()> {
    check(&[(shared, DType::F32), (g, DType::F32), (y, DType::F32)])?;
    ensure!(
        shared.numel() >= m * hidden && y.numel() >= m * hidden,
        "shared gate rows"
    );
    let pipeline = ctx.pipeline("qwen36_shared_gate", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[shared.binding(), g.binding(), y.binding()],
        &[&u32_bytes(hidden)],
        Grid::Threads { grid: (hidden, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Routed experts' down projection summed over each row's `used` slots
/// (`glm53::moe_down` without `add`) for rows of 256 or 512 values: all
/// lanes at work. The model's 8 slots of rows of 512 take the wide kernel
/// (`wide`; a thread a slot and task, the sum regrouped), others the one
/// whose lanes walk the slots.
#[allow(clippy::too_many_arguments)]
pub fn moe_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    mid: &Tensor,
    sel: &Tensor,
    out: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    let wide = used == 8 && down.cols == 512;
    moe_down_with(ctx, pass, down, hidden, mid, sel, out, m, used, wide)
}

/// [`moe_down`] through the wide kernel (`wide`: 8 slots of rows of 512)
/// or the lane-walk one.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    down: &QWeight,
    hidden: usize,
    mid: &Tensor,
    sel: &Tensor,
    out: &Tensor,
    m: usize,
    used: usize,
    wide: bool,
) -> Result<()> {
    if let Some(ref d) = down.mlx {
        return crate::kernels::mlx_f32::moe_down(
            ctx, pass, d, hidden, mid, sel, None, None, out, m, used,
        );
    }
    check(&[(mid, DType::F32), (out, DType::F32), (sel, DType::U32)])?;
    ensure!(down.cols == 256 || down.cols == 512, "down rows of {}", down.cols);
    ensure!(down.rows.is_multiple_of(hidden), "down rows {} of {hidden}", down.rows);
    ensure!(
        out.numel() >= m * hidden && mid.numel() >= m * used * down.cols,
        "down shapes"
    );
    ensure!(
        !wide || (used == 8 && down.cols == 512),
        "the wide down kernel takes 8 slots of 512"
    );
    let name = match (down.ty, wide) {
        (GgmlType::Q4K, true) => "qwen36_moe_down_wide_q4_k",
        (GgmlType::Q8_0, true) => "qwen36_moe_down_wide_q8_0",
        (GgmlType::Q4K, false) => "qwen36_moe_down_q4_k",
        (GgmlType::Q8_0, false) => "qwen36_moe_down_q8_0",
        (t, _) => anyhow::bail!("no Qwen3.6 expert down kernel for {t:?}"),
    };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    if wide {
        return pass.dispatch_at(
            &pipeline,
            &[down.t.binding(), mid.binding(), sel.binding(), out.binding()],
            &[&u32_bytes(down.cols), &u32_bytes(hidden), &u32_bytes(down.row_bytes)],
            Grid::Threadgroups {
                groups: (hidden.div_ceil(2), m, 1),
                threadgroup: (256, 1, 1),
            },
        );
    }
    let rows_per_tg = 8 * 32 / (down.cols / 32);
    pass.dispatch_at(
        &pipeline,
        &[down.t.binding(), mid.binding(), sel.binding(), out.binding()],
        &[
            &u32_bytes(down.cols),
            &u32_bytes(hidden),
            &u32_bytes(down.row_bytes),
            &u32_bytes(used),
        ],
        Grid::Threadgroups {
            groups: (hidden.div_ceil(rows_per_tg), m, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// The MTP head's input rows: `cat[r] = [rmsnorm(e[r]) * enorm |
/// rmsnorm(h[r]) * hnorm]` over `m` rows of `hidden`.
#[allow(clippy::too_many_arguments)]
pub fn mtp_cat(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    e: &Tensor,
    h: &Tensor,
    enorm: &Tensor,
    hnorm: &Tensor,
    cat: &Tensor,
    m: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    for t in [e, h, enorm, hnorm, cat] {
        check(&[(t, DType::F32)])?;
    }
    ensure!(
        e.numel() >= m * hidden
            && h.numel() >= m * hidden
            && cat.numel() >= 2 * m * hidden,
        "MTP input of {m} rows"
    );
    let pipeline = ctx.pipeline("qwen36_mtp_cat", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[e.binding(), h.binding(), enorm.binding(), hnorm.binding(), cat.binding()],
        &[&u32_bytes(hidden), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (m, 2, 1), threadgroup: (256, 1, 1) },
    )
}

/// `x += a`, then `out = rmsnorm(x) * w` (`glm53::add` then
/// `glm53::rmsnorm`; the residual the same bits, the normed rows within
/// 1e-6, as [`rmsnorm`]) over `m` rows of 2048, 2560, or 5120;
/// with `shared`, `x += a + shared * sigmoid(g)` (`ffn_residual`).
#[allow(clippy::too_many_arguments)]
pub fn residual_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    a: &Tensor,
    shared: Option<(&Tensor, &Tensor)>,
    w: &Tensor,
    out: &Tensor,
    m: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    for t in [x, a, w, out] {
        check(&[(t, DType::F32)])?;
    }
    ensure!(
        matches!((hidden, shared.is_some()), (2048, _) | (2560 | 5120, false))
            && w.numel() >= hidden,
        "residual norm of rows of {hidden}"
    );
    ensure!(
        x.numel() >= m * hidden && a.numel() >= m * hidden && out.numel() >= m * hidden,
        "residual norm of {m} rows"
    );
    let (s, g) = shared.unwrap_or((a, a));
    check(&[(s, DType::F32), (g, DType::F32)])?;
    let name = if shared.is_some() {
        ensure!(s.numel() >= m * hidden && g.numel() >= m, "residual norm shared rows");
        "qwen36_ffn_residual_norm"
    } else if hidden == 5120 {
        "qwen36_add_norm_h5120"
    } else if hidden == 2560 {
        "qwen36_add_norm_h2560"
    } else {
        "qwen36_add_norm"
    };
    let threads = if hidden == 2048 { 1024 } else { 256 };
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            x.binding(),
            a.binding(),
            s.binding(),
            g.binding(),
            w.binding(),
            out.binding(),
        ],
        &[&u32_bytes(hidden), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (threads, 1, 1) },
    )
}

/// `glm53::rmsnorm` with its weight for rows of 2048 (the model's hidden
/// width; other widths take GLM's): a thread's 8 loads in flight at once
/// where GLM's loop waits for each. The sum of squares rounds as the
/// compiler fuses it here (normed values within 1e-6 of GLM's).
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    out: &Tensor,
    m: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if hidden != 2048 {
        return crate::kernels::glm53::rmsnorm(
            ctx,
            pass,
            x,
            Some(w),
            out,
            m,
            hidden,
            eps,
        );
    }
    for t in [x, w, out] {
        check(&[(t, DType::F32)])?;
    }
    ensure!(w.numel() >= hidden, "rmsnorm weight shorter than {hidden}");
    ensure!(
        x.numel() >= m * hidden && out.numel() >= m * hidden,
        "rmsnorm of {m} rows"
    );
    let pipeline = ctx.pipeline("qwen36_rmsnorm_h2048", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            x.binding(),
            x.binding(),
            x.binding(),
            x.binding(),
            w.binding(),
            out.binding(),
        ],
        &[&u32_bytes(hidden), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (1024, 1, 1) },
    )
}

/// Moves the GDN conv window past `m` rows of `qkv` (and writes the window
/// after row `snap.row` to the snapshot), `qwen36_gdn_conv_window`: what
/// [`gdn_step`] leaves undone. It must run in a level after the step (which
/// reads the window in every threadgroup) and before the next step.
pub fn gdn_conv_window(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &GdnParams<'_>,
    st: &GdnState<'_>,
    snap: Option<&GdnSnapshot<'_>>,
    qkv: &Tensor,
    m: usize,
) -> Result<()> {
    let ch = st.conv.numel() / 3;
    check(&[(qkv, DType::F32), (st.conv, DType::F32)])?;
    ensure!(
        st.conv.numel() == 3 * ch
            && p.conv_w.numel() == 4 * ch
            && qkv.numel() >= m * ch,
        "GDN conv window shapes"
    );
    let snap_row = snap.map_or(NO_SNAPSHOT, |s| s.row as u32);
    if let Some(s) = snap {
        ensure!(s.row < m && s.conv.numel() == st.conv.numel(), "window snapshot");
    }
    // The kernel's buffers are the conv's: 0 qkv, 1 conv w, 2 window, 3 c
    // (unused), 4 snapshot.
    let window = ctx.pipeline("qwen36_gdn_conv_window", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &window,
        &[
            qkv.binding(),
            p.conv_w.binding(),
            st.conv.binding(),
            qkv.binding(),
            snap.map_or(st.conv, |s| s.conv).binding(),
        ],
        &[&u32_bytes(ch), &u32_bytes(m), &snap_row.to_ne_bytes()],
        Grid::Threads { grid: (ch, 1, 1), threadgroup: (256, 1, 1) },
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_gdn_step(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    kernel: &'static str,
    max_m: usize,
    p: &GdnParams<'_>,
    st: &GdnState<'_>,
    snap: Option<&GdnSnapshot<'_>>,
    qkv: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    z: &Tensor,
    y: &Tensor,
    m: usize,
    k_heads: usize,
    eps: f32,
) -> Result<()> {
    let h = p.ssm_a.numel();
    ensure!((1..=max_m).contains(&m), "a GDN step of {m} rows (max {max_m})");
    ensure!(k_heads > 0 && h.is_multiple_of(k_heads), "{h} value heads over {k_heads}");
    let ch = (2 * k_heads + h) * GDN_DIM;
    for t in [qkv, alpha, beta, z, p.conv_w, p.ssm_a, p.dt_bias, p.norm] {
        check(&[(t, DType::F32)])?;
    }
    ensure!(
        matches!(y.dtype(), DType::F32 | DType::BF16),
        "Qwen3.6 kernel takes F32 or BF16 y, got {:?}",
        y.dtype()
    );
    check(&[(st.conv, DType::F32), (st.s, DType::F32)])?;
    ensure!(qkv.numel() >= m * ch, "GDN qkv of {m} rows");
    ensure!(alpha.numel() >= m * h && beta.numel() >= m * h, "GDN gates of {m} rows");
    let inner = h * GDN_DIM;
    ensure!(
        z.numel() >= m * inner && y.numel() >= m * inner,
        "GDN outputs of {m} rows"
    );
    ensure!(p.conv_w.numel() == 4 * ch && st.conv.numel() == 3 * ch, "GDN conv shapes");
    ensure!(st.s.numel() == h * GDN_DIM * GDN_DIM, "GDN state of {}", st.s.numel());
    ensure!(p.norm.numel() == GDN_DIM, "GDN norm of {}", p.norm.numel());
    let snap_row = snap.map_or(NO_SNAPSHOT, |s| s.row as u32);
    if let Some(s) = snap {
        ensure!(s.row < m, "snapshot after row {} of {m}", s.row);
        ensure!(
            s.conv.numel() == st.conv.numel() && s.s.numel() == st.s.numel(),
            "snapshot shapes"
        );
    }
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            qkv.binding(),
            p.conv_w.binding(),
            st.conv.binding(),
            snap.map_or(st.conv, |s| s.conv).binding(),
            alpha.binding(),
            beta.binding(),
            p.ssm_a.binding(),
            p.dt_bias.binding(),
            st.s.binding(),
            snap.map_or(st.s, |s| s.s).binding(),
            z.binding(),
            p.norm.binding(),
            y.binding(),
        ],
        &[
            &u32_bytes(k_heads),
            &u32_bytes(h),
            &u32_bytes(m),
            &snap_row.to_ne_bytes(),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups { groups: (h, 1, 1), threadgroup: (1024, 1, 1) },
    )
}

/// [`gdn`] of up to 4 rows (decode and verify) in one dispatch and level
/// (`qwen36_gdn_step`: the conv, the delta rule and the gated norm of a
/// value head in one threadgroup), the same bits; no `c` or `o` written.
/// It only reads the conv window (value heads sharing a key head read the
/// same channels): [`gdn_conv_window`] moves it in a later level.
#[allow(clippy::too_many_arguments)]
pub fn gdn_step(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    p: &GdnParams<'_>,
    st: &GdnState<'_>,
    snap: Option<&GdnSnapshot<'_>>,
    qkv: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    z: &Tensor,
    y: &Tensor,
    m: usize,
    k_heads: usize,
    eps: f32,
) -> Result<()> {
    let kernel = if y.dtype() == DType::BF16 {
        "qwen36_gdn_step_bf16"
    } else {
        "qwen36_gdn_step"
    };
    dispatch_gdn_step(
        ctx, pass, kernel, 4, p, st, snap, qkv, alpha, beta, z, y, m, k_heads, eps,
    )
}

/// Multi-layer batched GDN rollback replay (`qwen36_gdn_replay_batched`):
/// replays `rows` (`1..=16`) accepted draft rows starting at `row_offset`
/// across all `layers` GDN layers in a single dispatch using `ptrs` (8 `u64`
/// base addresses per layer: `qkv_base`, `conv_w`, `conv_state`, `ga_base`,
/// `gb_base`, `ssm_a`, `dt_bias`, `s_state`). Only updates each layer's `s`
/// state (skipping Q conv, O dot products, norm, Z gate, and Y output).
/// Follow with one barrier and [`gdn_conv_window_batched`].
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_replay_batched(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ptrs: &Tensor,
    layers: usize,
    k_heads: usize,
    v_heads: usize,
    rows: usize,
    row_offset: usize,
    eps: f32,
) -> Result<()> {
    if layers == 0 || rows == 0 {
        return Ok(());
    }
    ensure!(
        rows <= GDN_REPLAY_BATCHED_MAX_ROWS,
        "gdn_replay_batched supports rows <= {GDN_REPLAY_BATCHED_MAX_ROWS}, got {rows}"
    );
    ensure!(
        k_heads > 0 && v_heads.is_multiple_of(k_heads),
        "{v_heads} value heads over {k_heads}"
    );
    ensure!(
        ptrs.dtype() == DType::U32
            && ptrs.numel() >= layers * GDN_REPLAY_PTRS_PER_LAYER * 2
            && ptrs.binding().1.is_multiple_of(8),
        "gdn_replay_batched ptrs invalid (dtype {:?}, numel {}, offset {})",
        ptrs.dtype(),
        ptrs.numel(),
        ptrs.binding().1
    );
    let pipeline =
        ctx.pipeline("qwen36_gdn_replay_batched", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[ptrs.binding()],
        &[
            &u32_bytes(k_heads),
            &u32_bytes(v_heads),
            &u32_bytes(rows),
            &u32_bytes(row_offset),
            &f32_bytes(eps),
        ],
        Grid::Threadgroups { groups: (v_heads, layers, 1), threadgroup: (1024, 1, 1) },
    )
}

/// Multi-layer batched GDN conv-window advance
/// (`qwen36_gdn_conv_window_batched`): advances every GDN layer's `[3][C]`
/// conv window past `rows` tokens starting at `row_offset` using the same
/// 8-`u64`-per-layer pointer table as [`gdn_replay_batched`].
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_conv_window_batched(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ptrs: &Tensor,
    layers: usize,
    k_heads: usize,
    v_heads: usize,
    rows: usize,
    row_offset: usize,
) -> Result<()> {
    if layers == 0 || rows == 0 {
        return Ok(());
    }
    ensure!(
        rows <= GDN_REPLAY_BATCHED_MAX_ROWS,
        "gdn_conv_window_batched supports rows <= {GDN_REPLAY_BATCHED_MAX_ROWS}, got {rows}"
    );
    ensure!(
        k_heads > 0 && v_heads.is_multiple_of(k_heads),
        "{v_heads} value heads over {k_heads}"
    );
    ensure!(
        ptrs.dtype() == DType::U32
            && ptrs.numel() >= layers * GDN_REPLAY_PTRS_PER_LAYER * 2
            && ptrs.binding().1.is_multiple_of(8),
        "gdn_conv_window_batched ptrs invalid (dtype {:?}, numel {}, offset {})",
        ptrs.dtype(),
        ptrs.numel(),
        ptrs.binding().1
    );
    let ch = (2 * k_heads + v_heads) * GDN_DIM;
    let pipeline =
        ctx.pipeline("qwen36_gdn_conv_window_batched", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[ptrs.binding()],
        &[&u32_bytes(ch), &u32_bytes(rows), &u32_bytes(row_offset)],
        Grid::Threadgroups {
            groups: (ch.div_ceil(256), layers, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// The routed experts' gate and up at decode (`glm53::moe_gate_up` without
/// the clamp, each row over two subgroups: the sums regrouped, a row's bits
/// the same at any `m`) for rows of 2048 values (the model's hidden width)
/// over Q4_K or Q8_0 experts; other widths take GLM's kernel.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    ff: usize,
    x: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    mid: &Tensor,
    m: usize,
    used: usize,
) -> Result<()> {
    if let Some(ref g) = gate.mlx {
        let u = up.mlx.as_ref().ok_or_else(|| {
            anyhow::anyhow!("qwen36::moe_gate_up: gate and up must both be MLX weights")
        })?;
        return crate::kernels::mlx_f32::moe_gate_up(
            ctx,
            pass,
            g,
            u,
            ff,
            x,
            sel,
            Some(weights),
            mid,
            m,
            used,
            false,
            crate::kernels::mlx_f32::MoeAct::SwiGlu,
            0.0,
        );
    }
    ensure!(
        up.mlx.is_none(),
        "qwen36::moe_gate_up: gate and up must both be MLX weights"
    );
    let name = match gate.ty {
        GgmlType::Q4K => "qwen36_moe_gate_up_q4_k_k2048",
        GgmlType::Q8_0 => "qwen36_moe_gate_up_q8_0_k2048",
        _ => "",
    };
    if gate.cols != 2048 || name.is_empty() {
        return crate::kernels::glm53::moe_gate_up(
            ctx, pass, gate, up, ff, x, sel, weights, mid, m, used, 0.0,
        );
    }
    check(&[
        (x, DType::F32),
        (mid, DType::F32),
        (sel, DType::U32),
        (weights, DType::F32),
    ])?;
    ensure!(sel.numel() >= m * used && weights.numel() >= m * used, "selection");
    ensure!(
        gate.ty == up.ty && gate.cols == up.cols && gate.rows == up.rows,
        "gate and up experts differ"
    );
    ensure!(gate.rows.is_multiple_of(ff), "expert rows {} of {ff}", gate.rows);
    ensure!(
        mid.numel() >= m * used * ff && x.numel() >= m * gate.cols,
        "gate/up shapes"
    );
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate.t.binding(),
            up.t.binding(),
            x.binding(),
            sel.binding(),
            weights.binding(),
            mid.binding(),
        ],
        &[
            &u32_bytes(gate.cols),
            &u32_bytes(ff),
            &u32_bytes(gate.row_bytes),
            &u32_bytes(used),
        ],
        Grid::Threadgroups {
            groups: (ff.div_ceil(4), m * used, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// [`router`] for 8 of 256 experts, one subgroup a row and no threadgroup
/// barriers (`qwen36_router_sg`): the same picks and weights, bit for bit.
pub fn router_sg(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    logits: &Tensor,
    sel: &Tensor,
    weights: &Tensor,
    m: usize,
) -> Result<()> {
    check(&[(logits, DType::F32), (sel, DType::U32), (weights, DType::F32)])?;
    ensure!(
        logits.numel() >= m * 256 && sel.numel() >= m * 8 && weights.numel() >= m * 8,
        "router of {m} rows of 256 logits, top 8"
    );
    let pipeline = ctx.pipeline("qwen36_router_sg", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[logits.binding(), sel.binding(), weights.binding()],
        &[&u32_bytes(256), &u32_bytes(8)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (32, 1, 1) },
    )
}

/// Whether [`gemv_q8_0_k4096`] takes `w`: Q8_0 rows of 4096 values.
pub fn gemv_q8_0_k4096_takes(w: &QWeight) -> bool {
    w.mlx.is_none() && w.ty == GgmlType::Q8_0 && w.cols == 4096
}

/// `y[i] = w x[i]` for `m` rows of x (1 to 4) through Q8_0 rows of 4096
/// values, each row over four subgroups (the sum regrouped against
/// `glm53::gemv`; a row's sums are the same bits at any `m`, so a verify
/// row is a decode step's).
pub fn gemv_q8_0_k4096(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!(
        gemv_q8_0_k4096_takes(w),
        "no K-split GEMV over {:?} rows of {}",
        w.ty,
        w.cols
    );
    check(&[(x, DType::F32), (y, DType::F32)])?;
    ensure!((1..=4).contains(&m), "K-split GEMV of {m} rows");
    ensure!(x.numel() >= m * w.cols && y.numel() >= m * w.rows, "K-split GEMV shapes");
    let ks = 4;
    let name = [
        "qwen36_gemv_q8_0_k4096_s4",
        "qwen36_gemv_q8_0_k4096_s4_m2",
        "qwen36_gemv_q8_0_k4096_s4_m3",
        "qwen36_gemv_q8_0_k4096_s4_m4",
    ][m - 1];
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), w.t.binding(), y.binding()],
        &[&u32_bytes(w.rows)],
        Grid::Threadgroups {
            groups: (w.rows.div_ceil(8 / ks), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )
}

/// Whether [`gemv_k2048`] takes `w`: F32 or Q8_0 rows of 2048 values.
pub fn gemv_k2048_takes(w: &QWeight) -> bool {
    w.mlx.is_none()
        && w.cols == 2048
        && match w.ty {
            GgmlType::F32 => w.row_bytes == 2048 * 4,
            GgmlType::Q8_0 => w.row_bytes == 64 * 34,
            _ => false,
        }
}

/// `y_s[i] = w_s x[i]` for one to four weights of rows of 2048 values, each
/// F32 or Q8_0, over `m` rows of x (1 to 4) in one dispatch
/// (`qwen36_gemv_k2048_m<m>`): each row over two subgroups (the sum
/// regrouped against `glm53::gemv_sets`; a row's sums are the same bits at
/// any `m`, so a verify row is a decode step's).
pub fn gemv_k2048(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    ensure!((1..=4).contains(&sets.len()), "K = 2048 GEMV of {} sets", sets.len());
    ensure!((1..=4).contains(&m), "K = 2048 GEMV of {m} rows");
    check(&[(x, DType::F32)])?;
    ensure!(x.numel() >= m * 2048, "K = 2048 GEMV input of {}", x.numel());
    let mut groups = 0;
    let mut f32_sets = 0;
    for (s, &(w, y)) in sets.iter().enumerate() {
        ensure!(
            gemv_k2048_takes(w),
            "no K = 2048 GEMV over {:?} rows of {}",
            w.ty,
            w.cols
        );
        check(&[(y, DType::F32)])?;
        ensure!(y.numel() >= m * w.rows, "K = 2048 GEMV output of {}", y.numel());
        groups += w.rows.div_ceil(4);
        if w.ty == GgmlType::F32 {
            f32_sets |= 1 << s;
        }
    }
    let name = [
        "qwen36_gemv_k2048_m1",
        "qwen36_gemv_k2048_m2",
        "qwen36_gemv_k2048_m3",
        "qwen36_gemv_k2048_m4",
    ][m - 1];
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let mut bindings = vec![x.binding()];
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x.binding(), |(w, _)| w.t.binding()));
    }
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(x.binding(), |(_, y)| y.binding()));
    }
    let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &[&rows(0), &rows(1), &rows(2), &rows(3), &u32_bytes(f32_sets)],
        Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (256, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/qwen36.rs"]
mod tests;
