//! Gated DeltaNet execution for batched layouts and the host fallback.

use super::projection::{
    dispatch_gdn_f32_proj, dispatch_gguf_gemv_grouped, dispatch_linear,
    dispatch_linear_pass, gdn_f32_proj_gpu_ok, gguf_part_if_gemv,
    linear_uses_dequant_scratch, linear_uses_f32_scratch, linear_uses_gpu_for,
};
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gdn_block_layout<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    gdn: &LoadedGdn,
    runs: &[SessionRun<'_>],
    kv_count: usize,
    gdn_index: usize,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    scratch: Option<&GdnScratch>,
    snap_row: Option<usize>,
    gdn_replay: Option<&GdnReplayScratch>,
    #[cfg(target_os = "linux")] mut ane_ctx: Option<AneGdnCtx<'_, 'a>>,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;
    let scratch_bytes = dequant_scratch.byte_len();
    let f32_scratch_elems = f32_gemm_scratch.numel();

    if gdn.head_dim == qwen36::GDN_DIM
        && gdn.conv_kernel == 4
        && gdn.k_heads > 0
        && gdn.v_heads.is_multiple_of(gdn.k_heads)
        && let Some(gdn_sc) = scratch
    {
        #[cfg(target_os = "linux")]
        let (use_ane_in, use_ane_out) = match ane_ctx.as_ref() {
            Some(ac) => {
                let common =
                    m <= ac.ane.chunk_m && runs.len() == 1 && snap_row.is_none();
                let u_in = common
                    && ac.ane.has_mixer_in(ac.layer_idx)
                    && ac.scratch.xn_f32.numel() >= m * h
                    && gdn_sc.tiled.as_ref().is_some_and(|gs| {
                        gs.qkv_f32.numel() >= m * qkv_dim
                            && gs.gate_f32.numel() >= m * v_dim
                    });
                let u_out = common
                    && ac.ane.has_mixer_out(ac.layer_idx)
                    && ac.scratch.sout_f32.numel() >= m * h
                    && ac
                        .scratch
                        .gdn_y_f32
                        .as_ref()
                        .is_some_and(|t| t.numel() >= m * v_dim);
                (u_in, u_out)
            }
            None => (false, false),
        };
        #[cfg(not(target_os = "linux"))]
        let (use_ane_in, use_ane_out) = (false, false);

        if gdn.tiled_key_heads
            && let Some(gs) = &gdn_sc.tiled
            && (use_ane_in
                || (gdn_f32_proj_gpu_ok(
                    ctx,
                    &gdn.qkv,
                    inp,
                    m,
                    scratch_bytes,
                    f32_scratch_elems,
                    gs.proj_bf16.numel(),
                ) && gdn_f32_proj_gpu_ok(
                    ctx,
                    &gdn.gate,
                    inp,
                    m,
                    scratch_bytes,
                    f32_scratch_elems,
                    gs.proj_bf16.numel(),
                )))
            && gdn_f32_proj_gpu_ok(
                ctx,
                &gdn.alpha,
                inp,
                m,
                scratch_bytes,
                f32_scratch_elems,
                gs.proj_bf16.numel(),
            )
            && gdn_f32_proj_gpu_ok(
                ctx,
                &gdn.beta,
                inp,
                m,
                scratch_bytes,
                f32_scratch_elems,
                gs.proj_bf16.numel(),
            )
        {
            let rep_buf = if snap_row.is_some() && m <= MAX_BATCH_ROWS {
                gdn_replay
                    .and_then(|r| r.layers.get(gdn_index))
                    .and_then(|o| o.as_ref())
            } else {
                None
            };
            let qkv_f =
                rep_buf.map_or(&gs.qkv_f32, |b| &b.qkv_f32).view(0, &[m * qkv_dim])?;
            let gate_f =
                rep_buf.map_or(&gs.gate_f32, |b| &b.gate_f32).view(0, &[m * v_dim])?;
            let alpha_f = rep_buf
                .map_or(&gs.alpha_f32, |b| &b.alpha_f32)
                .view(0, &[m * gdn.v_heads])?;
            let beta_f = rep_buf
                .map_or(&gs.beta_f32, |b| &b.beta_f32)
                .view(0, &[m * gdn.v_heads])?;
            let y_bf = gs.y_bf16.view(0, &[m, v_dim])?;
            #[cfg(target_os = "linux")]
            let y_f32 = if use_ane_out {
                Some(
                    ane_ctx
                        .as_ref()
                        .context("ANE GDN out missing ctx")?
                        .scratch
                        .gdn_y_f32
                        .as_ref()
                        .context("ANE GDN out missing y_f32")?
                        .view(0, &[m, v_dim])?,
                )
            } else {
                None
            };
            #[cfg(not(target_os = "linux"))]
            let y_f32: Option<Tensor> = None;
            let y_target = y_f32.as_ref().unwrap_or(&y_bf);

            #[cfg(target_os = "linux")]
            if use_ane_in && let Some(ac) = ane_ctx.as_mut() {
                let xn_f32 = ac.scratch.xn_f32.view(0, &[m, h])?;
                {
                    let p = open_pass(ctx, pass)?;
                    crate::kernels::dflash2::cast_bf16_to_f32(
                        ctx,
                        p,
                        inp,
                        &xn_f32,
                        m * h,
                    )?;
                    p.memory_barrier()?;
                }
                let owned_pass = pass.take().context("ANE GDN in missing pass")?;
                let next_pass = ac.ane.run_mixer_in(
                    ctx,
                    owned_pass,
                    ac.ring,
                    |c| c.begin_concurrent(),
                    ac.layer_idx,
                    &xn_f32,
                    m,
                    &[(&qkv_f, 0, qkv_dim), (&gate_f, qkv_dim, v_dim)],
                    |p| {
                        dispatch_linear(
                            ctx,
                            p,
                            &gdn.alpha,
                            inp,
                            &alpha_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                        )?;
                        if linear_uses_dequant_scratch(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ) || linear_uses_f32_scratch(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ) {
                            p.level_barrier(&[&alpha_f])?;
                        }
                        dispatch_linear(
                            ctx,
                            p,
                            &gdn.beta,
                            inp,
                            &beta_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                        )
                    },
                )?;
                *pass = Some(next_pass);
            }
            {
                let p = open_pass(ctx, pass)?;
                if !use_ane_in {
                    if let (Some(qq), Some(qg), Some(qa), Some(qb)) = (
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.qkv,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.gate,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.beta,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                    ) {
                        dispatch_gguf_gemv_grouped(
                            ctx,
                            p,
                            inp,
                            &[
                                (qq, &qkv_f),
                                (qg, &gate_f),
                                (qa, &alpha_f),
                                (qb, &beta_f),
                            ],
                            m,
                        )?;
                    } else {
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.qkv,
                            inp,
                            &qkv_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&qkv_f])?;
                        }
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.gate,
                            inp,
                            &gate_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&gate_f])?;
                        }
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.alpha,
                            inp,
                            &alpha_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&alpha_f])?;
                        }
                        dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.beta,
                            inp,
                            &beta_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )?;
                    }
                    p.memory_barrier()?;
                }
                let params = qwen36::GdnParams {
                    conv_w: &gdn.conv_w_f32_ck,
                    ssm_a: &gdn.ssm_a_neg_exp_f32,
                    dt_bias: &gdn.dt_bias_f32,
                    norm: &gdn.norm_w_f32,
                };
                // Wave 1: run every session's recurrent step (or chunked scan)
                // in parallel against its disjoint state and activation slice.
                let mut off = 0usize;
                let mut any_short = false;
                for run in runs {
                    let st = gdn_slot(run.state, kv_count, gdn_index)?;
                    let state = qwen36::GdnState { conv: st.conv, s: st.state };
                    let snap = snap_row
                        .filter(|&row| run.len > 1 && row < run.len)
                        .and_then(|row| {
                            st.alt.map(|alt| qwen36::GdnSnapshot {
                                row,
                                conv: &alt.conv,
                                s: &alt.state,
                            })
                        });
                    let qkv_r = qkv_f.view(off * qkv_dim, &[run.len * qkv_dim])?;
                    let alpha_r =
                        alpha_f.view(off * gdn.v_heads, &[run.len * gdn.v_heads])?;
                    let beta_r =
                        beta_f.view(off * gdn.v_heads, &[run.len * gdn.v_heads])?;
                    let gate_r = gate_f.view(off * v_dim, &[run.len * v_dim])?;
                    let y_r = y_target.view(off * v_dim, &[run.len * v_dim])?;
                    if run.len <= 4 {
                        any_short = true;
                        qwen36::gdn_step(
                            ctx,
                            p,
                            &params,
                            &state,
                            snap.as_ref(),
                            &qkv_r,
                            &alpha_r,
                            &beta_r,
                            &gate_r,
                            &y_r,
                            run.len,
                            gdn.k_heads,
                            gdn.eps,
                        )?;
                    } else {
                        let c_r = gs.c_f32.view(off * qkv_dim, &[run.len * qkv_dim])?;
                        let o_r = gs.o_f32.view(off * v_dim, &[run.len * v_dim])?;
                        let gchunk_views = if runs.len() == 1
                            && snap.is_none()
                            && run.len >= qwen36::GDN_CHUNK_MIN_ROWS
                            && run.len <= gs.gchunk_max_m
                            && gdn.v_heads / gdn.k_heads <= 3
                            && let Some(gc) = &gs.gchunk
                        {
                            let shapes = qwen36::gdn_chunk_shapes(
                                run.len,
                                gdn.k_heads,
                                gdn.v_heads,
                            );
                            Some([
                                gc[0].view(0, &[shapes[0].0])?,
                                gc[1].view(0, &[shapes[1].0])?,
                                gc[2].view(0, &[shapes[2].0])?,
                                gc[3].view(0, &[shapes[3].0])?,
                                gc[4].view(0, &[shapes[4].0])?,
                            ])
                        } else {
                            None
                        };
                        let chunk_ref =
                            gchunk_views.as_ref().map(|[qkv, w, u, p, g]| {
                                qwen36::GdnChunk { qkv, w, u, p, g }
                            });
                        let m8_views = if runs.len() == 1
                            && snap.is_none()
                            && run.len >= qwen36::GDN_M8_CHUNK_MIN_ROWS
                            && run.len <= gs.m8_max_m
                            && let Some(mc) = &gs.m8_chunk
                        {
                            let shapes = qwen36::gdn_m8_chunk_shapes(
                                run.len,
                                gdn.k_heads,
                                gdn.v_heads,
                            );
                            Some([
                                mc[0].view(0, &[shapes[0].0])?,
                                mc[1].view(0, &[shapes[1].0])?,
                                mc[2].view(0, &[shapes[2].0])?,
                                mc[3].view(0, &[shapes[3].0])?,
                                mc[4].view(0, &[shapes[4].0])?,
                            ])
                        } else {
                            None
                        };
                        let gates_rows = if m8_views.is_some() {
                            run.len.next_multiple_of(qwen36::GDN_M8_CHUNK)
                        } else {
                            run.len
                        };
                        let gates_r = gs.gates_f32.view(
                            off * gdn.v_heads * 2,
                            &[gates_rows * gdn.v_heads * 2],
                        )?;
                        let m8_ref = m8_views.as_ref().map(
                            |[qkv_f16, tw_f16, u_f16, p_f16, g_cum]| {
                                qwen36::GdnM8Chunk {
                                    qkv_f16,
                                    tw_f16,
                                    u_f16,
                                    p_f16,
                                    g_cum,
                                }
                            },
                        );
                        let prep =
                            qwen36::GdnPrep { gates: &gates_r, m8: m8_ref.as_ref() };
                        qwen36::gdn_with_prep(
                            ctx,
                            p,
                            &params,
                            &state,
                            snap.as_ref(),
                            chunk_ref.as_ref(),
                            Some(&prep),
                            &qkv_r,
                            &alpha_r,
                            &beta_r,
                            &gate_r,
                            &c_r,
                            &o_r,
                            &y_r,
                            run.len,
                            gdn.k_heads,
                            gdn.eps,
                        )?;
                    }
                    off += run.len;
                }
                // Make `y` visible to `gdn.out` and finish reading `st.conv`
                // before `gdn_conv_window` updates it. `gdn_conv_window` only
                // reads `qkv_f` and writes `st.conv`, so it overlaps in parallel
                // with `gdn.out` (which reads `y_bf` and ends with its own
                // memory barrier, matching `qwen36/model.rs`).
                p.memory_barrier()?;
                // Wave 2: advance conv windows in parallel for all `len <= 4` runs.
                if any_short {
                    let mut off = 0usize;
                    for run in runs {
                        if run.len <= 4 {
                            let st = gdn_slot(run.state, kv_count, gdn_index)?;
                            let state = qwen36::GdnState { conv: st.conv, s: st.state };
                            let snap = snap_row
                                .filter(|&row| run.len > 1 && row < run.len)
                                .and_then(|row| {
                                    st.alt.map(|alt| qwen36::GdnSnapshot {
                                        row,
                                        conv: &alt.conv,
                                        s: &alt.state,
                                    })
                                });
                            let qkv_r =
                                qkv_f.view(off * qkv_dim, &[run.len * qkv_dim])?;
                            qwen36::gdn_conv_window(
                                ctx,
                                p,
                                &params,
                                &state,
                                snap.as_ref(),
                                &qkv_r,
                                run.len,
                            )?;
                        }
                        off += run.len;
                    }
                }
            }
            #[cfg(target_os = "linux")]
            if use_ane_out
                && let Some(ac) = ane_ctx.as_mut()
                && let Some(y_in) = y_f32.as_ref()
            {
                let sout_f32 = ac.scratch.sout_f32.view(0, &[m, h])?;
                let owned_pass = pass.take().context("ANE GDN out missing pass")?;
                let next_pass = ac.ane.run_mixer_out(
                    ctx,
                    owned_pass,
                    ac.ring,
                    |c| c.begin_concurrent(),
                    ac.layer_idx,
                    y_in,
                    &sout_f32,
                    m,
                )?;
                elementwise::cast_f32_to_bf16(ctx, &next_pass, &sout_f32, out)?;
                next_pass.memory_barrier()?;
                *pass = Some(next_pass);
                return Ok(());
            }
            return dispatch_linear_pass(
                ctx,
                pass,
                &gdn.out,
                &y_bf,
                out,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            );
        }

        ensure!(
            snap_row.is_none(),
            "GDN rollback snapshot requires tiled GPU GDN path"
        );

        if !gdn.tiled_key_heads
            && let Some(gs) = &gdn_sc.grouped
            && runs.iter().all(|r| {
                gdn_slot(r.state, kv_count, gdn_index)
                    .is_ok_and(|s| s.conv_bf16.is_some())
            })
            && (runs.len() == 1 || gdn.v_heads.is_multiple_of(2))
            && linear_uses_gpu_for(
                ctx,
                &gdn.qkv,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.gate,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.alpha,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.beta,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
        {
            let qkv_bf = gs.qkv_bf16.view(0, &[m, qkv_dim])?;
            let conv_out_bf = gs.conv_out_bf16.view(0, &[m, qkv_dim])?;
            let gate_bf = gs.gate_bf16.view(0, &[m, v_dim])?;
            let alpha_bf = gs.alpha_bf16.view(0, &[m, gdn.v_heads])?;
            let beta_bf = gs.beta_bf16.view(0, &[m, gdn.v_heads])?;
            let y_bf = gs.y_bf16.view(0, &[m, v_dim])?;
            let scale = (gdn::GDN_HEAD_DIM as f32).sqrt().recip();
            {
                let p = open_pass(ctx, pass)?;
                if let (Some(qq), Some(qg), Some(qa), Some(qb)) = (
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.beta,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                ) {
                    dispatch_gguf_gemv_grouped(
                        ctx,
                        p,
                        inp,
                        &[
                            (qq, &qkv_bf),
                            (qg, &gate_bf),
                            (qa, &alpha_bf),
                            (qb, &beta_bf),
                        ],
                        m,
                    )?;
                } else {
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.qkv,
                        inp,
                        &qkv_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&qkv_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.gate,
                        inp,
                        &gate_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&gate_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.alpha,
                        inp,
                        &alpha_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&alpha_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.beta,
                        inp,
                        &beta_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                }
                p.memory_barrier()?;
                let all_single = runs.iter().all(|r| r.len == 1);
                if all_single {
                    let mut fallback_runs: Vec<(usize, GdnSlotRef<'_>)> = Vec::new();
                    for (off, run) in runs.iter().enumerate() {
                        let st = gdn_slot(run.state, kv_count, gdn_index)?;
                        let conv_win =
                            st.conv_bf16.context("grouped GDN conv_bf16 missing")?;
                        let qkv1 = qkv_bf.view(off * qkv_dim, &[qkv_dim])?;
                        let conv_out1 = conv_out_bf.view(off * qkv_dim, &[qkv_dim])?;
                        let gate1 = gate_bf.view(off * v_dim, &[v_dim])?;
                        let alpha1 =
                            alpha_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                        let beta1 = beta_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                        let y1 = y_bf.view(off * v_dim, &[v_dim])?;
                        #[cfg(target_os = "linux")]
                        let fused = gdn::gdn_step_conv_gated_fused(
                            ctx,
                            p,
                            &qkv1,
                            conv_win,
                            &gdn.conv_w_bf16_kc,
                            &alpha1,
                            &beta1,
                            &gdn.a_log_f32,
                            &gdn.dt_bias_bf16,
                            st.state,
                            &gate1,
                            &gdn.norm_w_f32,
                            &y1,
                            scale,
                            gdn.k_heads,
                            gdn.eps,
                            gdn::GdnGate::Silu,
                        )?;
                        #[cfg(not(target_os = "linux"))]
                        let fused = false;
                        if !fused {
                            gdn::conv1d_step(
                                ctx,
                                p,
                                conv_win,
                                &qkv1,
                                &gdn.conv_w_bf16_kc,
                                &conv_out1,
                            )?;
                            fallback_runs.push((off, st));
                        }
                    }
                    if !fallback_runs.is_empty() {
                        p.memory_barrier()?;
                        for (r_off, st) in fallback_runs {
                            let conv_out1 =
                                conv_out_bf.view(r_off * qkv_dim, &[qkv_dim])?;
                            let gate1 = gate_bf.view(r_off * v_dim, &[v_dim])?;
                            let alpha1 =
                                alpha_bf.view(r_off * gdn.v_heads, &[gdn.v_heads])?;
                            let beta1 =
                                beta_bf.view(r_off * gdn.v_heads, &[gdn.v_heads])?;
                            let y1 = y_bf.view(r_off * v_dim, &[v_dim])?;
                            gdn::gdn_step_gated_fused(
                                ctx,
                                p,
                                &conv_out1,
                                &alpha1,
                                &beta1,
                                &gdn.a_log_f32,
                                &gdn.dt_bias_bf16,
                                st.state,
                                &gate1,
                                &gdn.norm_w_f32,
                                &y1,
                                scale,
                                gdn.k_heads,
                                gdn.eps,
                                gdn::GdnGate::Silu,
                            )?;
                        }
                    }
                } else {
                    let qk_stride = 2 * gdn.k_heads * gdn::GDN_HEAD_DIM;
                    let win_out = gs.conv_win_out_bf16.view(0, &[qkv_dim, 3])?;
                    let mut off = 0usize;
                    for run in runs {
                        let st = gdn_slot(run.state, kv_count, gdn_index)?;
                        let conv_win =
                            st.conv_bf16.context("grouped GDN conv_bf16 missing")?;
                        if run.len == 1 {
                            let qkv1 = qkv_bf.view(off * qkv_dim, &[qkv_dim])?;
                            let conv_out1 =
                                conv_out_bf.view(off * qkv_dim, &[qkv_dim])?;
                            let gate1 = gate_bf.view(off * v_dim, &[v_dim])?;
                            let alpha1 =
                                alpha_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                            let beta1 =
                                beta_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                            let y1 = y_bf.view(off * v_dim, &[v_dim])?;
                            #[cfg(target_os = "linux")]
                            let fused = gdn::gdn_step_conv_gated_fused(
                                ctx,
                                p,
                                &qkv1,
                                conv_win,
                                &gdn.conv_w_bf16_kc,
                                &alpha1,
                                &beta1,
                                &gdn.a_log_f32,
                                &gdn.dt_bias_bf16,
                                st.state,
                                &gate1,
                                &gdn.norm_w_f32,
                                &y1,
                                scale,
                                gdn.k_heads,
                                gdn.eps,
                                gdn::GdnGate::Silu,
                            )?;
                            #[cfg(not(target_os = "linux"))]
                            let fused = false;
                            if !fused {
                                gdn::conv1d_step(
                                    ctx,
                                    p,
                                    conv_win,
                                    &qkv1,
                                    &gdn.conv_w_bf16_kc,
                                    &conv_out1,
                                )?;
                                p.memory_barrier()?;
                                gdn::gdn_step_gated_fused(
                                    ctx,
                                    p,
                                    &conv_out1,
                                    &alpha1,
                                    &beta1,
                                    &gdn.a_log_f32,
                                    &gdn.dt_bias_bf16,
                                    st.state,
                                    &gate1,
                                    &gdn.norm_w_f32,
                                    &y1,
                                    scale,
                                    gdn.k_heads,
                                    gdn.eps,
                                    gdn::GdnGate::Silu,
                                )?;
                            }
                        } else {
                            let qkv_r =
                                qkv_bf.view(off * qkv_dim, &[run.len, qkv_dim])?;
                            let conv_out_r =
                                conv_out_bf.view(off * qkv_dim, &[run.len, qkv_dim])?;
                            let gate_r =
                                gate_bf.view(off * v_dim, &[run.len, v_dim])?;
                            let alpha_r = alpha_bf
                                .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                            let beta_r = beta_bf
                                .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                            let y_r = y_bf.view(off * v_dim, &[run.len, v_dim])?;
                            let conv_win_v = conv_win.view(0, &[qkv_dim, 3])?;
                            #[cfg(target_os = "linux")]
                            let fused_verify = if run.len <= gdn::GDN_VERIFY_MAX_ROWS {
                                gdn::gdn_verify_conv_gated_fused(
                                    ctx,
                                    p,
                                    &qkv_r,
                                    &conv_win_v,
                                    &win_out,
                                    &gdn.conv_w_bf16_kc,
                                    &alpha_r,
                                    &beta_r,
                                    &gdn.a_log_f32,
                                    &gdn.dt_bias_bf16,
                                    st.state,
                                    &gate_r,
                                    &gdn.norm_w_f32,
                                    &y_r,
                                    scale,
                                    gdn.k_heads,
                                    gdn::GdnVerifyRollback::None,
                                    None,
                                    true,
                                    gdn.eps,
                                    gdn::GdnGate::Silu,
                                )?
                            } else {
                                false
                            };
                            #[cfg(not(target_os = "linux"))]
                            let fused_verify = false;
                            if fused_verify {
                                p.memory_barrier()?;
                                elementwise::copy_words(ctx, p, &win_out, &conv_win_v)?;
                                if off + run.len < m {
                                    p.memory_barrier()?;
                                }
                            } else {
                                let qk_norm = gs
                                    .qk_norm_bf16
                                    .view(off * qk_stride, &[run.len, qk_stride])?;
                                let decay = gs
                                    .decay_f32
                                    .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                                let beta_f = gs
                                    .beta_f32
                                    .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                                let staging = gdn::GdnRegscanStaging {
                                    qk_norm: &qk_norm,
                                    decay: &decay,
                                    beta: &beta_f,
                                    chunk: None,
                                };
                                gdn::conv1d_prefill(
                                    ctx,
                                    p,
                                    &conv_win_v,
                                    &win_out,
                                    &qkv_r,
                                    &gdn.conv_w_bf16_kc,
                                    &conv_out_r,
                                )?;
                                p.memory_barrier()?;
                                elementwise::copy_words(ctx, p, &win_out, &conv_win_v)?;
                                gdn::gdn_prefill(
                                    ctx,
                                    p,
                                    &conv_out_r,
                                    &alpha_r,
                                    &beta_r,
                                    &gdn.a_log_f32,
                                    &gdn.dt_bias_bf16,
                                    &staging,
                                    st.state,
                                    &y_r,
                                    scale,
                                    gdn.k_heads,
                                )?;
                                p.memory_barrier()?;
                                gdn::gated_rmsnorm(
                                    ctx,
                                    p,
                                    &y_r,
                                    &gate_r,
                                    &gdn.norm_w_f32,
                                    &y_r,
                                    gdn.eps,
                                    gdn::GdnGate::Silu,
                                )?;
                                if off + run.len < m {
                                    p.memory_barrier()?;
                                }
                            }
                        }
                        off += run.len;
                    }
                }
                p.memory_barrier()?;
            }
            return dispatch_linear_pass(
                ctx,
                pass,
                &gdn.out,
                &y_bf,
                out,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            );
        }
    }

    flush_pass(pass)?;
    let mut off = 0usize;
    for run in runs {
        let inp_r = inp.view(off * h, &[run.len, h])?;
        let out_r = out.view(off * h, &[run.len, h])?;
        let st = gdn_slot(run.state, kv_count, gdn_index)?;
        run_gdn_block_host(
            ctx,
            gdn,
            &st,
            &inp_r,
            &out_r,
            run.len,
            dequant_scratch,
            f32_gemm_scratch,
        )?;
        off += run.len;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_block_host(
    ctx: &MetalContext,
    gdn: &LoadedGdn,
    st: &GdnSlotRef<'_>,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;
    let k_dim = gdn.k_heads * gdn.head_dim;
    let qkv_t = Tensor::zeros(ctx, &[m, qkv_dim], DType::BF16)?;
    let gate_t = Tensor::zeros(ctx, &[m, v_dim], DType::BF16)?;
    let alpha_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;
    let beta_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;

    let mut pass = None;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.qkv,
        inp,
        &qkv_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.gate,
        inp,
        &gate_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.alpha,
        inp,
        &alpha_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.beta,
        inp,
        &beta_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    flush_pass(&mut pass)?;

    let qkv_f = qkv_t.to_f32()?;
    let gate_f = gate_t.to_f32()?;
    let alpha_f = alpha_t.to_f32()?;
    let beta_f = beta_t.to_f32()?;
    let mut state = st.state.to_f32()?;
    let mut conv_win = st.conv.to_f32()?;
    let conv_len = st.conv_len;
    let conv_row_major =
        gdn.tiled_key_heads && gdn.head_dim == qwen36::GDN_DIM && gdn.conv_kernel == 4;
    let hd = gdn.head_dim;
    let vpk = gdn.v_heads / gdn.k_heads;
    let scale = (hd as f32).sqrt().recip();
    let mut y_bf = vec![bf16::from_f32(0.0); m * v_dim];

    for t in 0..m {
        // Depthwise causal conv1d + SiLU on qkv[t].
        let mut conv_out = vec![0.0f32; qkv_dim];
        for c in 0..qkv_dim {
            let x_c = qkv_f[t * qkv_dim + c];
            let mut acc = 0.0f32;
            for k in 0..conv_len {
                let w_prev = if conv_row_major {
                    conv_win[k * qkv_dim + c]
                } else {
                    conv_win[c * conv_len.max(1) + k]
                };
                acc += w_prev * gdn.conv_w[k * qkv_dim + c];
            }
            acc += x_c * gdn.conv_w[conv_len * qkv_dim + c];
            if conv_len > 0 {
                if conv_row_major {
                    for k in 0..conv_len - 1 {
                        conv_win[k * qkv_dim + c] = conv_win[(k + 1) * qkv_dim + c];
                    }
                    conv_win[(conv_len - 1) * qkv_dim + c] = x_c;
                } else {
                    let row = &mut conv_win[c * conv_len..(c + 1) * conv_len];
                    row.copy_within(1..conv_len, 0);
                    row[conv_len - 1] = x_c;
                }
            }
            conv_out[c] = acc / (1.0 + (-acc).exp());
        }

        let q = &conv_out[..k_dim];
        let k_vec = &conv_out[k_dim..2 * k_dim];
        let v_vec = &conv_out[2 * k_dim..];

        for vh in 0..gdn.v_heads {
            let kh = if gdn.tiled_key_heads { vh % gdn.k_heads } else { vh / vpk };
            let mut qn = q[kh * hd..(kh + 1) * hd].to_vec();
            let mut kn = k_vec[kh * hd..(kh + 1) * hd].to_vec();
            let q_norm = qn.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            let k_norm = kn.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in &mut qn {
                *x = (*x / q_norm) * scale;
            }
            for x in &mut kn {
                *x /= k_norm;
            }

            let ax = alpha_f[t * gdn.v_heads + vh] + gdn.dt_bias[vh];
            let sp = if ax > 20.0 { ax } else { (1.0 + ax.exp()).ln() };
            let neg_exp_a =
                if gdn.ssm_a_is_neg_exp { gdn.ssm_a[vh] } else { -gdn.ssm_a[vh].exp() };
            let decay = (neg_exp_a * sp).exp();
            let beta = 1.0 / (1.0 + (-beta_f[t * gdn.v_heads + vh]).exp());

            let mat = &mut state[vh * hd * hd..(vh + 1) * hd * hd];
            for x in mat.iter_mut() {
                *x *= decay;
            }
            let mut head_out = vec![0.0f32; hd];
            for vi in 0..hd {
                let mut kv = 0.0f32;
                for ki in 0..hd {
                    kv += kn[ki] * mat[ki * hd + vi];
                }
                let delta = (v_vec[vh * hd + vi] - kv) * beta;
                let mut o = 0.0f32;
                for ki in 0..hd {
                    mat[ki * hd + vi] += kn[ki] * delta;
                    o += qn[ki] * mat[ki * hd + vi];
                }
                head_out[vi] = o;
            }

            // Gated RMSNorm with SiLU(gate).
            let rms = (head_out.iter().map(|x| x * x).sum::<f32>() / (hd as f32)
                + gdn.eps)
                .sqrt();
            let g_base = t * v_dim + vh * hd;
            for vi in 0..hd {
                let gv = gate_f[g_base + vi];
                let z = gv / (1.0 + (-gv).exp());
                let norm = (head_out[vi] / rms) * gdn.norm_w[vi];
                y_bf[g_base + vi] = bf16::from_f32(norm * z);
            }
        }
    }

    st.state.write_bytes(bytemuck::cast_slice(&state))?;
    st.conv.write_bytes(bytemuck::cast_slice(&conv_win))?;

    let y_t =
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&y_bf), &[m, v_dim], DType::BF16)?;
    let mut pass = None;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.out,
        &y_t,
        out,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    flush_pass(&mut pass)
}
