//! Shared and routed expert execution for graph and MTP passes.

use super::projection::{
    dispatch_gguf_gemv_grouped, dispatch_linear, dispatch_linear_pass,
    gguf_part_if_gemv, linear_uses_gpu_for, matvec_linear_rows,
};
use super::*;

pub(super) fn gguf_moe_gate_up_supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Iq2Xxs
            | GgmlType::Q4K
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq2S
            | GgmlType::Iq2Xs
            | GgmlType::Iq1M
            | GgmlType::Iq1S
            | GgmlType::Bf16
    )
}

pub(super) fn gguf_moe_down_supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2K
            | GgmlType::Mxfp4
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Q4K
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq2S
            | GgmlType::Iq2Xs
            | GgmlType::Iq2Xxs
            | GgmlType::Bf16
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_shared_expert<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    shared_buf: &Tensor,
    shared_gate_f32: &Tensor,
    ms: &MoeScratch,
) -> Result<bool> {
    let (Some(sg), Some(su), Some(sd)) =
        (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
    else {
        return Ok(false);
    };
    let si = sg.out_features();
    let g_s =
        ms.shared_g.as_ref().context("shared_g scratch missing")?.view(0, &[m, si])?;
    let u_s =
        ms.shared_u.as_ref().context("shared_u scratch missing")?.view(0, &[m, si])?;
    let a_s =
        ms.shared_a.as_ref().context("shared_a scratch missing")?.view(0, &[m, si])?;
    dispatch_linear_pass(
        ctx,
        pass,
        sg,
        inp,
        &g_s,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        pass,
        su,
        inp,
        &u_s,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    {
        let p = open_pass(ctx, pass)?;
        elementwise::silu_mul_bf16(ctx, p, &g_s, &u_s, &a_s)?;
        p.level_barrier(&[&a_s])?;
    }
    dispatch_linear_pass(
        ctx,
        pass,
        sd,
        &a_s,
        shared_buf,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    if let Some(seg) = &m_cfg.shared_expert_gate {
        dispatch_linear_pass(
            ctx,
            pass,
            seg,
            inp,
            shared_gate_f32,
            m,
            dequant_scratch,
            f32_gemm_scratch,
        )?;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_moe_block<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    ms: &MoeScratch,
    verifying: bool,
) -> Result<()> {
    if m_cfg.relu2 {
        return run_relu2_moe_block(
            ctx,
            pass,
            m_cfg,
            inp,
            out,
            m,
            h,
            dequant_scratch,
            f32_gemm_scratch,
            ms,
            verifying,
        );
    }
    ensure!(
        m_cfg.router_bias.is_none(),
        "sigmoid routing is only implemented for ungated ReLU² experts"
    );
    let e = m_cfg.num_experts;
    let k = m_cfg.top_k;
    let inter = m_cfg.intermediate_size;

    let router_logits = ms.router_logits.view(0, &[m, e])?;
    let topk_idx = ms.topk_idx.view(0, &[m, k])?;
    let topk_scores = ms.topk_scores.view(0, &[m, k])?;
    let expert_act = ms.expert_act.view(0, &[m * k, inter])?;
    let shared_buf = ms.shared_buf.view(0, &[m, h])?;
    let shared_zero_buf = ms.shared_zero_buf.view(0, &[m, h])?;
    let shared_gate_f32 = ms.shared_gate_f32.view(0, &[m])?;
    let shared_gate_open = ms.shared_gate_open.view(0, &[m])?;

    let scratch_bytes = dequant_scratch.byte_len();
    let f32_scratch_elems = f32_gemm_scratch.numel();

    // Decode/verify MoE wave fusion: when router and shared expert input
    // projections all route through GGUF GEMV (zero scratch usage), launch them
    // in one unbarriered wave, then overlap top-k selection with either fused
    // SwiGLU+Q8_0 shared_down or shared silu_mul_bf16 before a single barrier.
    let mut shared_act_ready: Option<Tensor> = None;
    let mut shared_down_done = false;
    let fused_wave1 = if let (Some(sg), Some(su), Some(sd)) =
        (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
        && let (Some(rq), Some(sgq), Some(suq)) = (
            gguf_part_if_gemv(
                ctx,
                &m_cfg.router,
                inp,
                m,
                DType::F32,
                scratch_bytes,
                f32_scratch_elems,
            ),
            gguf_part_if_gemv(
                ctx,
                sg,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            ),
            gguf_part_if_gemv(
                ctx,
                su,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            ),
        ) {
        let seg_part = match &m_cfg.shared_expert_gate {
            Some(seg) => gguf_part_if_gemv(
                ctx,
                seg,
                inp,
                m,
                DType::F32,
                scratch_bytes,
                f32_scratch_elems,
            ),
            None => None,
        };
        if m_cfg.shared_expert_gate.is_none() || seg_part.is_some() {
            let si = sg.out_features();
            let g_s = ms
                .shared_g
                .as_ref()
                .context("shared_g scratch missing")?
                .view(0, &[m, si])?;
            let u_s = ms
                .shared_u
                .as_ref()
                .context("shared_u scratch missing")?
                .view(0, &[m, si])?;
            let a_s = ms
                .shared_a
                .as_ref()
                .context("shared_a scratch missing")?
                .view(0, &[m, si])?;
            let mut wave1: Vec<(&QWeight, &Tensor)> = Vec::with_capacity(4);
            wave1.push((rq, &router_logits));
            wave1.push((sgq, &g_s));
            wave1.push((suq, &u_s));
            if let Some(segq) = seg_part {
                wave1.push((segq, &shared_gate_f32));
            }
            let p = open_pass(ctx, pass)?;
            dispatch_gguf_gemv_grouped(ctx, p, inp, &wave1, m)?;
            if seg_part.is_some() {
                p.level_barrier(&[&router_logits, &g_s, &u_s, &shared_gate_f32])?;
            } else {
                p.level_barrier(&[&router_logits, &g_s, &u_s])?;
            }
            if m == 1 {
                let rl1 = router_logits.view(0, &[e])?;
                let idx1 = topk_idx.view(0, &[k])?;
                let sc1 = topk_scores.view(0, &[k])?;
                moe::moe_router_topk(ctx, p, &rl1, &idx1, &sc1, m_cfg.norm_topk_prob)?;
            } else {
                moe::moe_router_topk_rows(
                    ctx,
                    p,
                    &router_logits,
                    &topk_idx,
                    &topk_scores,
                    m_cfg.norm_topk_prob,
                )?;
            }
            #[cfg(target_os = "linux")]
            let fused_sd = match sd {
                LinearWeights::Gguf(gw)
                    if gw.parts.len() == 1
                        && qwen_gguf::gemv_q8_0_from_swiglu_supported(
                            ctx,
                            &gw.parts[0],
                            &g_s,
                            &u_s,
                            m,
                        ) =>
                {
                    Some(&gw.parts[0])
                }
                _ => None,
            };
            #[cfg(not(target_os = "linux"))]
            let fused_sd: Option<&QWeight> = None;
            if let Some(sdq) = fused_sd {
                #[cfg(target_os = "linux")]
                qwen_gguf::gemv_q8_0_from_swiglu(
                    ctx,
                    p,
                    &g_s,
                    &u_s,
                    sdq,
                    &shared_buf,
                    m,
                )?;
                let _ = sdq;
                shared_down_done = true;
                p.level_barrier(&[&topk_idx, &topk_scores, &shared_buf])?;
            } else {
                elementwise::silu_mul_bf16(ctx, p, &g_s, &u_s, &a_s)?;
                p.level_barrier(&[&topk_idx, &topk_scores, &a_s])?;
                shared_act_ready = Some(a_s);
            }
            true
        } else {
            false
        }
    } else {
        false
    };

    if !fused_wave1 {
        dispatch_linear_pass(
            ctx,
            pass,
            &m_cfg.router,
            inp,
            &router_logits,
            m,
            dequant_scratch,
            f32_gemm_scratch,
        )?;
        let p = open_pass(ctx, pass)?;
        if m == 1 {
            let rl1 = router_logits.view(0, &[e])?;
            let idx1 = topk_idx.view(0, &[k])?;
            let sc1 = topk_scores.view(0, &[k])?;
            moe::moe_router_topk(ctx, p, &rl1, &idx1, &sc1, m_cfg.norm_topk_prob)?;
        } else {
            moe::moe_router_topk_rows(
                ctx,
                p,
                &router_logits,
                &topk_idx,
                &topk_scores,
                m_cfg.norm_topk_prob,
            )?;
        }
        p.level_barrier(&[&topk_idx, &topk_scores])?;
    }

    let finish_shared = |pass: &mut Option<ComputePass<'a>>| -> Result<bool> {
        if shared_down_done {
            return Ok(true);
        }
        if let Some(a_s) = &shared_act_ready {
            let sd = m_cfg.shared_down.as_ref().context("shared_down missing")?;
            dispatch_linear_pass(
                ctx,
                pass,
                sd,
                a_s,
                &shared_buf,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            )?;
            return Ok(true);
        }
        dispatch_shared_expert(
            ctx,
            pass,
            m_cfg,
            inp,
            m,
            dequant_scratch,
            f32_gemm_scratch,
            &shared_buf,
            &shared_gate_f32,
            ms,
        )
    };

    #[cfg(target_os = "linux")]
    let ext_moe_ok = match (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down) {
        (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) => {
            g.mode() == QuantMode::Affine
                && u.mode() == QuantMode::Affine
                && d.mode() == QuantMode::Affine
                && matches!(g.bits, 2 | 3 | 5 | 6)
                && u.bits == g.bits
                && u.group_size == g.group_size
                && matches!(d.bits, 2 | 3 | 5 | 6)
                && matches!(g.group_size, 32 | 64 | 128)
                && matches!(d.group_size, 32 | 64 | 128)
        }
        _ => false,
    };
    #[cfg(target_os = "linux")]
    if ext_moe_ok {
        let (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) = (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        else {
            unreachable!()
        };
        {
            let p = open_pass(ctx, pass)?;
            mlx_ext::moe_mlx_gate_up_ext(
                ctx,
                p,
                &g.codes,
                &g.scales,
                &g.biases,
                &u.codes,
                &u.scales,
                &u.biases,
                g.bits,
                g.group_size,
                h,
                inter,
                inp,
                &topk_idx,
                &expert_act,
            )?;
            p.level_barrier(&[&expert_act])?;
        }
        let has_shared = finish_shared(pass)?;
        let shared_gate = if m_cfg.shared_expert_gate.is_some() {
            &shared_gate_f32
        } else {
            &shared_gate_open
        };
        let shared_pair = has_shared.then_some((&shared_buf, shared_gate));
        let p = open_pass(ctx, pass)?;
        mlx_ext::moe_mlx_down_combine_ext(
            ctx,
            p,
            &d.codes,
            &d.scales,
            &d.biases,
            d.bits,
            d.group_size,
            inter,
            h,
            &expert_act,
            &topk_idx,
            &topk_scores,
            shared_pair,
            out,
        )?;
        return p.memory_barrier();
    }

    let affine_ok = match (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down) {
        (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) => {
            let bits_ok = if cfg!(target_os = "linux") {
                g.mode() == QuantMode::Affine
                    && u.mode() == QuantMode::Affine
                    && d.mode() == QuantMode::Affine
                    && g.bits == u.bits
                    && g.bits == d.bits
                    && matches!(g.bits, 4 | 8)
            } else {
                g.mode() == QuantMode::Affine
                    && u.mode() == QuantMode::Affine
                    && d.mode() == QuantMode::Affine
                    && g.bits == 4
                    && u.bits == 4
                    && d.bits == 4
            };
            bits_ok
                && g.group_size.is_multiple_of(32)
                && u.group_size.is_multiple_of(32)
                && d.group_size.is_multiple_of(32)
                && m == 1
        }
        _ => false,
    };

    if affine_ok {
        let (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) = (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        else {
            unreachable!()
        };
        {
            let p = open_pass(ctx, pass)?;
            moe::moe_gather_gemv_gate_up(
                ctx,
                p,
                g,
                u,
                inter,
                inp,
                &topk_idx,
                &expert_act,
            )?;
            p.level_barrier(&[&expert_act])?;
        }
        let has_shared = finish_shared(pass)?;
        let shared_gate = if m_cfg.shared_expert_gate.is_some() {
            &shared_gate_f32
        } else {
            &shared_gate_open
        };
        let shared_pair = has_shared.then_some((&shared_buf, shared_gate));
        let out1 = out.view(0, &[h])?;
        let idx1 = topk_idx.view(0, &[k])?;
        let sc1 = topk_scores.view(0, &[k])?;
        let p = open_pass(ctx, pass)?;
        moe::moe_gather_gemv_down_combine(
            ctx,
            p,
            d,
            h,
            &expert_act,
            &idx1,
            &sc1,
            shared_pair,
            &out1,
        )?;
        return p.memory_barrier();
    }

    if let (LinearWeights::Gguf(g), LinearWeights::Gguf(u), LinearWeights::Gguf(d)) =
        (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        && g.parts.len() == 1
        && u.parts.len() == 1
        && d.parts.len() == 1
    {
        let (gq, uq, dq) = (&g.parts[0], &u.parts[0], &d.parts[0]);
        let shapes_match = gq.ty == uq.ty
            && gq.cols == uq.cols
            && gq.row_bytes == uq.row_bytes
            && gq.rows == e * inter
            && uq.rows == e * inter
            && dq.rows == e * h
            && inter <= dq.cols
            && inter > 0
            && h > 0
            && e > 0;
        #[cfg(target_os = "linux")]
        let grouped_i8 = m >= 16
            && shapes_match
            && e <= 512
            && ctx.matrix16_int8()
            && qwen_gguf::i8_moe_enabled(ctx)
            && qwen_gguf::moe_grouped_i8_supports(gq.ty, dq.ty)
            && inter == dq.cols
            && inter.is_multiple_of(if dq.ty == GgmlType::Q2K { 64 } else { 32 })
            && h.is_multiple_of(64)
            && gq.cols.is_multiple_of(
                if matches!(gq.ty, GgmlType::Q4K | GgmlType::Q2K | GgmlType::Iq2Xxs) {
                    256
                } else {
                    64
                },
            )
            && dq.cols.is_multiple_of(
                if matches!(dq.ty, GgmlType::Q4K | GgmlType::Q2K) { 256 } else { 64 },
            )
            && gq.t.binding().1.is_multiple_of(2)
            && uq.t.binding().1.is_multiple_of(2)
            && dq.t.binding().1.is_multiple_of(2)
            && dequant_scratch.binding().1.is_multiple_of(8)
            && qwen_gguf::moe_grouped_i8_x_bytes_for(m, gq.cols, gq.ty)
                .is_some_and(|need| dequant_scratch.byte_len() >= need)
            && ms.gguf_group(dq.cols, h).is_some_and(|sc| {
                sc.capacity() >= m * k
                    && sc.act.binding().1.is_multiple_of(8)
                    && qwen_gguf::moe_grouped_i8_x_bytes_for(
                        sc.capacity(),
                        inter,
                        dq.ty,
                    )
                    .is_some_and(|need| sc.act.byte_len() >= need)
            });
        #[cfg(not(target_os = "linux"))]
        let grouped_i8 = false;
        let grouped_cmat = m > 1
            && shapes_match
            && e <= 512
            && ctx.matrix_units()
            && qwen_gguf::moe_grouped_supports(gq.ty, dq.ty)
            && gq.cols.is_multiple_of(64)
            && dq.cols.is_multiple_of(64)
            && inter.is_multiple_of(32)
            && h.is_multiple_of(64)
            && ms.gguf_group(dq.cols, h).is_some_and(|sc| sc.capacity() >= m * k);
        let grouped_sgemm = m > 1
            && shapes_match
            && e <= 512
            && !ctx.matrix_units()
            && qwen_gguf::moe_grouped_sgemm_supports(gq.ty, dq.ty)
            && gq.cols.is_multiple_of(32)
            && dq.cols.is_multiple_of(32)
            && ms.gguf_group(dq.cols, h).is_some_and(|sc| sc.capacity() >= m * k);
        if grouped_i8 || grouped_cmat || grouped_sgemm {
            let has_shared = finish_shared(pass)?;
            let shared = if has_shared {
                let sg = if m_cfg.shared_expert_gate.is_some() {
                    &shared_gate_f32
                } else {
                    &shared_gate_open
                };
                qwen_gguf::SharedAdd { out: &shared_buf, gate: sg }
            } else {
                qwen_gguf::SharedAdd { out: &shared_zero_buf, gate: &shared_gate_open }
            };
            let sc = ms.gguf_group(dq.cols, h).context("MoE group scratch missing")?;
            let p = open_pass(ctx, pass)?;
            #[cfg(target_os = "linux")]
            if grouped_i8 {
                qwen_gguf::moe_grouped_i8(
                    ctx,
                    p,
                    gq,
                    uq,
                    dq,
                    inter,
                    h,
                    inp,
                    &topk_idx,
                    &topk_scores,
                    shared,
                    out,
                    sc,
                    dequant_scratch,
                    None,
                    None,
                    m,
                    k,
                    e,
                )?;
                return p.memory_barrier();
            }
            if grouped_cmat {
                qwen_gguf::moe_grouped(
                    ctx,
                    p,
                    gq,
                    uq,
                    dq,
                    inter,
                    h,
                    inp,
                    &topk_idx,
                    &topk_scores,
                    shared,
                    out,
                    sc,
                    None,
                    m,
                    k,
                    e,
                )?;
            } else {
                qwen_gguf::moe_grouped_sgemm(
                    ctx,
                    p,
                    gq,
                    uq,
                    dq,
                    inter,
                    h,
                    inp,
                    &topk_idx,
                    &topk_scores,
                    shared,
                    out,
                    sc,
                    None,
                    m,
                    k,
                    e,
                )?;
            }
            return p.memory_barrier();
        }
        let ungrouped_ok = shapes_match
            && gguf_moe_gate_up_supports(gq.ty)
            && gguf_moe_down_supports(dq.ty)
            && gq.cols.is_multiple_of(32)
            && inter.is_multiple_of(32);
        if ungrouped_ok {
            let has_shared = if shared_down_done {
                let p = open_pass(ctx, pass)?;
                qwen_gguf::moe_gate_up(
                    ctx,
                    p,
                    gq,
                    uq,
                    inter,
                    inp,
                    &topk_idx,
                    &expert_act,
                    m,
                    k,
                )?;
                p.level_barrier(&[&expert_act])?;
                true
            } else if let Some(a_s) = &shared_act_ready
                && let Some(sd) = &m_cfg.shared_down
                && linear_uses_gpu_for(
                    ctx,
                    sd,
                    a_s,
                    m,
                    shared_buf.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                )
            {
                let p = open_pass(ctx, pass)?;
                qwen_gguf::moe_gate_up(
                    ctx,
                    p,
                    gq,
                    uq,
                    inter,
                    inp,
                    &topk_idx,
                    &expert_act,
                    m,
                    k,
                )?;
                dispatch_linear(
                    ctx,
                    p,
                    sd,
                    a_s,
                    &shared_buf,
                    m,
                    dequant_scratch,
                    f32_gemm_scratch,
                )?;
                p.level_barrier(&[&expert_act, &shared_buf])?;
                true
            } else {
                {
                    let p = open_pass(ctx, pass)?;
                    qwen_gguf::moe_gate_up(
                        ctx,
                        p,
                        gq,
                        uq,
                        inter,
                        inp,
                        &topk_idx,
                        &expert_act,
                        m,
                        k,
                    )?;
                    p.level_barrier(&[&expert_act])?;
                }
                finish_shared(pass)?
            };
            let shared = has_shared.then(|| {
                let sg = if m_cfg.shared_expert_gate.is_some() {
                    &shared_gate_f32
                } else {
                    &shared_gate_open
                };
                qwen_gguf::SharedAdd { out: &shared_buf, gate: sg }
            });
            let p = open_pass(ctx, pass)?;
            qwen_gguf::moe_down(
                ctx,
                p,
                dq,
                inter,
                h,
                &expert_act,
                &topk_idx,
                &topk_scores,
                shared,
                out,
                m,
                k,
            )?;
            return p.memory_barrier();
        }
    }

    // Exact f32 fallback for unsupported expert formats or tiny synthetic dims.
    flush_pass(pass)?;
    let indices = topk_idx.to_u32()?;
    let scores = topk_scores.to_f32()?;
    let inp_f32 = inp.to_f32()?;
    let mut out_f32 = vec![0.0f32; m * h];
    for r in 0..m {
        let x_row = &inp_f32[r * h..(r + 1) * h];
        let acc = &mut out_f32[r * h..(r + 1) * h];
        for s in 0..k {
            let ex = indices[r * k + s] as usize;
            let w_s = scores[r * k + s];
            let mut gate_v = vec![0.0f32; inter];
            let mut up_v = vec![0.0f32; inter];
            let mut act_v = vec![0.0f32; inter];
            matvec_linear_rows(
                &m_cfg.expert_gate,
                ex * inter,
                inter,
                x_row,
                &mut gate_v,
            )?;
            matvec_linear_rows(&m_cfg.expert_up, ex * inter, inter, x_row, &mut up_v)?;
            for i in 0..inter {
                let gv = gate_v[i];
                act_v[i] = (gv / (1.0 + (-gv).exp())) * up_v[i];
            }
            let mut down_v = vec![0.0f32; h];
            matvec_linear_rows(&m_cfg.expert_down, ex * h, h, &act_v, &mut down_v)?;
            for i in 0..h {
                acc[i] += w_s * down_v[i];
            }
        }
        if let (Some(sg), Some(su), Some(sd)) =
            (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
        {
            let si = sg.out_features();
            let mut g_v = vec![0.0f32; si];
            let mut u_v = vec![0.0f32; si];
            let mut a_v = vec![0.0f32; si];
            let mut d_v = vec![0.0f32; h];
            matvec_linear_rows(sg, 0, si, x_row, &mut g_v)?;
            matvec_linear_rows(su, 0, si, x_row, &mut u_v)?;
            for i in 0..si {
                let gv = g_v[i];
                a_v[i] = (gv / (1.0 + (-gv).exp())) * u_v[i];
            }
            matvec_linear_rows(sd, 0, h, &a_v, &mut d_v)?;
            let scale = if let Some(seg) = &m_cfg.shared_expert_gate {
                let mut sg_out = [0.0f32; 1];
                matvec_linear_rows(seg, 0, 1, x_row, &mut sg_out)?;
                1.0 / (1.0 + (-sg_out[0]).exp())
            } else {
                1.0
            };
            for i in 0..h {
                acc[i] += scale * d_v[i];
            }
        }
    }
    let out_bf16: Vec<bf16> = out_f32.into_iter().map(bf16::from_f32).collect();
    out.write_bytes(bytemuck::cast_slice(&out_bf16))
}

/// The per-slot kernels accept padded down rows. Grouping and INT8 add
/// stricter requirements after this check, never instead of it.
fn relu2_gpu_eligible(
    up: &QWeight,
    down: &QWeight,
    experts: usize,
    used: usize,
    h: usize,
    inter: usize,
) -> bool {
    qwen_gguf::moe_up_relu2_supports(up.ty)
        && gguf_moe_down_supports(down.ty)
        && up.rows == experts * inter
        && down.rows == experts * h
        && inter <= down.cols
        && up.cols == h
        && h.is_multiple_of(32)
        && inter.is_multiple_of(32)
        && experts <= crate::kernels::mamba2::MAX_ROUTER_EXPERTS
        && used <= 32
}

fn relu2_grouped_eligible(
    up: &QWeight,
    down: &QWeight,
    m: usize,
    inter: usize,
    verifying: bool,
    enabled: bool,
) -> bool {
    m > 1
        && !verifying
        && enabled
        && qwen_gguf::moe_grouped_relu2_supports(up.ty, down.ty)
        && inter == down.cols
        && inter.is_multiple_of(64)
        && up.cols.is_multiple_of(64)
}

#[cfg(target_os = "linux")]
fn relu2_i8_eligible(
    up: &QWeight,
    down: &QWeight,
    m: usize,
    sc: &qwen_gguf::MoeGroupScratch,
    scratch: &Tensor,
    enabled: impl FnOnce() -> bool,
) -> bool {
    m >= 16
        && enabled()
        && qwen_gguf::moe_grouped_relu2_i8_supports(up.ty, down.ty)
        && up.t.binding().1.is_multiple_of(2)
        && down.t.binding().1.is_multiple_of(2)
        && scratch.binding().1.is_multiple_of(8)
        && qwen_gguf::moe_grouped_i8_x_bytes_for(m, up.cols, up.ty)
            .is_some_and(|need| scratch.byte_len() >= need)
        && sc.act.binding().1.is_multiple_of(8)
        && qwen_gguf::moe_grouped_i8_x_bytes_for(sc.capacity(), down.cols, down.ty)
            .is_some_and(|need| sc.act.byte_len() >= need)
}

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/runner_relu2_boundary.rs"]
mod relu2_boundary;

/// Nemotron-H MoE: sigmoid routing with a selection bias, ungated ReLU²
/// routed experts and one ungated ReLU² shared expert, summed by the routed
/// down/combine kernel (`shared_gate_open` makes the shared add unit-weight).
#[allow(clippy::too_many_arguments)]
fn run_relu2_moe_block<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    ms: &MoeScratch,
    verifying: bool,
) -> Result<()> {
    let e = m_cfg.num_experts;
    let k = m_cfg.top_k;
    let inter = m_cfg.intermediate_size;
    let bias =
        m_cfg.router_bias.as_ref().context("ReLU² MoE without sigmoid routing")?;
    let router_logits = ms.router_logits.view(0, &[m, e])?;
    let topk_idx = ms.topk_idx.view(0, &[m, k])?;
    let topk_scores = ms.topk_scores.view(0, &[m, k])?;
    let expert_act = ms.expert_act.view(0, &[m * k, inter])?;
    let shared_buf = ms.shared_buf.view(0, &[m, h])?;
    let shared_gate_open = ms.shared_gate_open.view(0, &[m])?;

    let routed_gpu = match (&m_cfg.expert_up, &m_cfg.expert_down) {
        (LinearWeights::Gguf(u), LinearWeights::Gguf(d))
            if u.parts.len() == 1 && d.parts.len() == 1 =>
        {
            let (uq, dq) = (&u.parts[0], &d.parts[0]);
            relu2_gpu_eligible(uq, dq, e, k, h, inter).then_some((uq, dq))
        }
        _ => None,
    };
    let Some((uq, dq)) = routed_gpu else {
        return relu2_moe_host(ctx, pass, m_cfg, inp, out, m, h);
    };

    dispatch_linear_pass(
        ctx,
        pass,
        &m_cfg.router,
        inp,
        &router_logits,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    // Prefill groups the (row, slot) pairs by expert so each expert's
    // weights are read once per tile of rows instead of once per pair (the
    // per-slot kernels below spend most of a long prompt re-reading them).
    // `LILY_RELU2_GROUPED=0` keeps prefill on the per-slot kernels (A/B).
    static GROUPED_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let grouped_on = *GROUPED_ON.get_or_init(|| {
        crate::kernels::linear::env_flag_default_on("LILY_RELU2_GROUPED")
    });
    // Verification must use the same per-slot reductions as single-token
    // decode. Grouped prefill changes the BF16 result before routing in the
    // next layer, even on the first (mandatory) row of a rejected draft.
    let grouped = relu2_grouped_eligible(
        uq,
        dq,
        m,
        inter,
        verifying,
        grouped_on && ctx.matrix_units(),
    )
    .then(|| ms.gguf_group(dq.cols, h))
    .flatten()
    .filter(|sc| sc.capacity() >= m * k);
    {
        let p = open_pass(ctx, pass)?;
        crate::kernels::mamba2::sigmoid_router_topk(
            ctx,
            p,
            &router_logits,
            bias,
            &topk_idx,
            &topk_scores,
            m,
            e,
            k,
            m_cfg.norm_topk_prob,
            m_cfg.routed_scale,
        )?;
        p.memory_barrier()?;
        if grouped.is_none() {
            qwen_gguf::moe_up_relu2(
                ctx,
                p,
                uq,
                inter,
                inp,
                &topk_idx,
                &expert_act,
                m,
                k,
            )?;
            p.memory_barrier()?;
        }
    }
    let has_shared =
        if let (Some(su), Some(sd)) = (&m_cfg.shared_up, &m_cfg.shared_down) {
            let si = su.out_features();
            let u_s = ms
                .shared_u
                .as_ref()
                .context("shared_u scratch missing")?
                .view(0, &[m, si])?;
            let a_s = ms
                .shared_a
                .as_ref()
                .context("shared_a scratch missing")?
                .view(0, &[m, si])?;
            dispatch_linear_pass(
                ctx,
                pass,
                su,
                inp,
                &u_s,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            )?;
            {
                let p = open_pass(ctx, pass)?;
                elementwise::squared_relu_bf16(ctx, p, &u_s, &a_s, None)?;
                p.memory_barrier()?;
            }
            dispatch_linear_pass(
                ctx,
                pass,
                sd,
                &a_s,
                &shared_buf,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            )?;
            true
        } else {
            false
        };
    if let Some(sc) = grouped {
        let shared_out = if has_shared {
            shared_buf
        } else {
            ms.shared_zero_buf.view(0, &[m, h])?
        };
        let shared = qwen_gguf::SharedAdd { out: &shared_out, gate: &shared_gate_open };
        let p = open_pass(ctx, pass)?;
        // INT8 matrix units (M5) where the formats have kernels, from 16 rows
        // (Qwen's rule; `LILY_INT8_MOE=0` keeps the bfloat GEMMs).
        #[cfg(target_os = "linux")]
        if relu2_i8_eligible(uq, dq, m, sc, dequant_scratch, || {
            ctx.matrix16_int8() && qwen_gguf::i8_moe_enabled(ctx)
        }) {
            qwen_gguf::moe_grouped_relu2_i8(
                ctx,
                p,
                uq,
                dq,
                inter,
                h,
                inp,
                &topk_idx,
                &topk_scores,
                shared,
                out,
                sc,
                dequant_scratch,
                m,
                k,
                e,
            )?;
            crate::kernels::trace_speech_route("grouped");
            crate::kernels::trace_speech_route("int8");
            return p.memory_barrier();
        }
        qwen_gguf::moe_grouped_relu2(
            ctx,
            p,
            uq,
            dq,
            inter,
            h,
            inp,
            &topk_idx,
            &topk_scores,
            shared,
            out,
            sc,
            m,
            k,
            e,
        )?;
        crate::kernels::trace_speech_route("grouped");
        return p.memory_barrier();
    }
    let shared = has_shared
        .then_some(qwen_gguf::SharedAdd { out: &shared_buf, gate: &shared_gate_open });
    let p = open_pass(ctx, pass)?;
    qwen_gguf::moe_down(
        ctx,
        p,
        dq,
        inter,
        h,
        &expert_act,
        &topk_idx,
        &topk_scores,
        shared,
        out,
        m,
        k,
    )?;
    p.memory_barrier()
}

/// Exact f32 host path of [`run_relu2_moe_block`] for expert formats without
/// a kernel (and the reference the GPU path is checked against).
fn relu2_moe_host<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
) -> Result<()> {
    flush_pass(pass)?;
    let _ = ctx;
    let e = m_cfg.num_experts;
    let k = m_cfg.top_k;
    let inter = m_cfg.intermediate_size;
    let bias = m_cfg
        .router_bias
        .as_ref()
        .context("ReLU² MoE without sigmoid routing")?
        .to_f32()?;
    let x = inp.to_f32()?;
    let relu2 = |v: f32| {
        let r = bf16::from_f32(v).to_f32().max(0.0);
        bf16::from_f32(r * r).to_f32()
    };
    let mut out_f32 = vec![0.0f32; m * h];
    for r in 0..m {
        let x_row = &x[r * h..(r + 1) * h];
        let acc = &mut out_f32[r * h..(r + 1) * h];
        let mut logits = vec![0.0f32; e];
        matvec_linear_rows(&m_cfg.router, 0, e, x_row, &mut logits)?;
        let (idx, w) = crate::kernels::mamba2::sigmoid_route_host(
            &logits,
            &bias,
            k,
            m_cfg.norm_topk_prob,
            m_cfg.routed_scale,
        );
        for (&ex, &w_s) in idx.iter().zip(&w) {
            let mut up_v = vec![0.0f32; inter];
            matvec_linear_rows(
                &m_cfg.expert_up,
                ex as usize * inter,
                inter,
                x_row,
                &mut up_v,
            )?;
            let act: Vec<f32> = up_v.iter().map(|&u| relu2(u)).collect();
            let mut down_v = vec![0.0f32; h];
            matvec_linear_rows(
                &m_cfg.expert_down,
                ex as usize * h,
                h,
                &act,
                &mut down_v,
            )?;
            for i in 0..h {
                acc[i] += w_s * down_v[i];
            }
        }
        if let (Some(su), Some(sd)) = (&m_cfg.shared_up, &m_cfg.shared_down) {
            let si = su.out_features();
            let mut u_v = vec![0.0f32; si];
            matvec_linear_rows(su, 0, si, x_row, &mut u_v)?;
            let a_v: Vec<f32> = u_v.iter().map(|&u| relu2(u)).collect();
            let mut d_v = vec![0.0f32; h];
            matvec_linear_rows(sd, 0, h, &a_v, &mut d_v)?;
            for i in 0..h {
                acc[i] += d_v[i];
            }
        }
    }
    let out_bf16: Vec<bf16> = out_f32.into_iter().map(bf16::from_f32).collect();
    out.write_bytes(bytemuck::cast_slice(&out_bf16))
}
