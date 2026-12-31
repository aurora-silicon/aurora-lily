//! Qwen3.5/3.6 and Nemotron Transcribe MTP input assembly, hidden-state
//! encoding, draft head projection, and verify-block handoff.

use super::experts::run_moe_block;
use super::projection::{dispatch_fused_linear_pass, dispatch_linear_pass};
use super::*;

impl LoadedGraph {
    /// Projects one normed MTP hidden row (`[hidden]`, F32) through the draft
    /// LM head, using the narrow 98.6k-row view when `!wide && self.draft_narrow`
    /// and falling back to the full vocabulary otherwise.
    fn draft_head_logits<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        spec_sc: &GraphSpecScratch,
        hn: &Tensor,
        wide: bool,
    ) -> Result<Tensor> {
        use crate::engine::draft_vocab::{
            DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM, QWEN38_VOCAB,
        };
        let head = self
            .draft_head
            .as_ref()
            .or_else(|| self.lm_head_qweight())
            .context("missing LM head for MTP drafting")?;
        if !wide
            && self.draft_narrow
            && head.rows == QWEN38_VOCAB
            && head.mlx.is_none()
            && (DRAFT_SPECIAL_FROM * head.row_bytes).is_multiple_of(4)
        {
            let low_bytes = DRAFT_LOW_ROWS * head.row_bytes;
            let spec_rows = QWEN38_VOCAB - DRAFT_SPECIAL_FROM;
            let spec_off = DRAFT_SPECIAL_FROM * head.row_bytes;
            let low = QWeight {
                t: head.t.view(0, &[low_bytes])?,
                ty: head.ty,
                cols: head.cols,
                rows: DRAFT_LOW_ROWS,
                row_bytes: head.row_bytes,
                layout: head.layout,
                mlx: None,
                lora: None,
                reduction: head.reduction,
            };
            let special = QWeight {
                t: head.t.view(spec_off, &[spec_rows * head.row_bytes])?,
                ty: head.ty,
                cols: head.cols,
                rows: spec_rows,
                row_bytes: head.row_bytes,
                layout: head.layout,
                mlx: None,
                lora: None,
                reduction: head.reduction,
            };
            let low_out = spec_sc.mtp_narrow_logits.view(0, &[DRAFT_LOW_ROWS])?;
            let spec_out =
                spec_sc.mtp_narrow_logits.view(DRAFT_SPECIAL_FROM, &[spec_rows])?;
            let p = open_pass(ctx, pass)?;
            if qwen36::gemv_q8_0_k4096_takes(head) {
                qwen36::gemv_q8_0_k4096(ctx, p, &low, hn, &low_out, 1)?;
                qwen36::gemv_q8_0_k4096(ctx, p, &special, hn, &spec_out, 1)?;
            } else {
                glm53::gemv_sets(
                    ctx,
                    p,
                    &[(&low, &low_out), (&special, &spec_out)],
                    hn,
                    1,
                )?;
            }
            p.memory_barrier()?;
            return Ok(spec_sc.mtp_narrow_logits.clone());
        }
        let vocab = self.spec.dims.vocab_size;
        let out = spec_sc.mtp_logits.view(0, &[vocab])?;
        let p = open_pass(ctx, pass)?;
        glm53::gemv(ctx, p, head, hn, &out, 1)?;
        p.memory_barrier()?;
        Ok(out)
    }

    /// Embeds `tokens` (`[m]` U32), combines them with `hin` (`[m * h]` F32)
    /// via `qwen36::mtp_cat`, and projects through `eh_proj` into `out_x`
    /// (`[m, h]` BF16).
    #[allow(clippy::too_many_arguments)]
    fn mtp_input<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        w: &MtpW,
        tokens: &Tensor,
        hin: &Tensor,
        out_x: &Tensor,
        m: usize,
    ) -> Result<()> {
        let h = self.spec.dims.hidden_size;
        let e_f32 = spec_sc.mtp_e_f32.view(0, &[m * h])?;
        match &self.embed {
            EmbedTable::Gguf(q) if matches!(q.ty, GgmlType::Q4K | GgmlType::Q8_0) => {
                let p = open_pass(ctx, pass)?;
                qwen36::embed(ctx, p, q, tokens, &e_f32, m)?;
                p.memory_barrier()?;
            }
            EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => {
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                let p = open_pass(ctx, pass)?;
                qwen_gguf::embed_bf16(ctx, p, q, tokens, &e_bf, m)?;
                p.memory_barrier()?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
            EmbedTable::Bf16(table) => {
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                let p = open_pass(ctx, pass)?;
                elementwise::gather_rows_bf16(ctx, p, table, tokens, &e_bf)?;
                p.memory_barrier()?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
            EmbedTable::Affine(qw) if gpu_embed_affine_ok(qw) => {
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                let p = open_pass(ctx, pass)?;
                quant::gather_rows_quant(ctx, p, qw, tokens, &e_bf)?;
                p.memory_barrier()?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
            EmbedTable::Affine(qw) => {
                flush_pass(pass)?;
                let ids = tokens.to_u32()?;
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                embed_affine_host(qw, &ids[..m], h, &e_bf)?;
                let p = open_pass(ctx, pass)?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
            EmbedTable::Gguf(q) => {
                flush_pass(pass)?;
                let ids = tokens.to_u32()?;
                let e_bf = spec_sc.mtp_e_bf16.view(0, &[m, h])?;
                embed_gguf_host(q, &ids[..m], h, &e_bf)?;
                let p = open_pass(ctx, pass)?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &e_bf,
                    &e_f32,
                    m * h,
                )?;
                p.memory_barrier()?;
            }
        }
        // The shifted pair uses this row's actual input embedding (not the
        // audio placeholder ID) and the preceding target hidden state.
        if !exec.media_rows.borrow().is_empty() {
            let p = open_pass(ctx, pass)?;
            for (row, src) in exec.media_rows.borrow().iter() {
                let dst = e_f32.view(row * h, &[src.numel()])?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    src,
                    &dst,
                    src.numel(),
                )?;
            }
            p.memory_barrier()?;
        }
        let cat_f32 = spec_sc.mtp_cat_f32.view(0, &[m * 2 * h])?;
        let cat_bf16 = spec_sc.mtp_cat_bf16.view(0, &[m, 2 * h])?;
        let p = open_pass(ctx, pass)?;
        qwen36::mtp_cat(
            ctx, p, &e_f32, hin, &w.enorm, &w.hnorm, &cat_f32, m, h, w.rms_eps,
        )?;
        p.memory_barrier()?;
        elementwise::cast_f32_to_bf16(ctx, p, &cat_f32, &cat_bf16)?;
        p.memory_barrier()?;
        dispatch_linear_pass(
            ctx,
            pass,
            &w.eh_proj,
            &cat_bf16,
            out_x,
            m,
            &exec.dequant_scratch,
            &exec.f32_gemm_scratch,
        )
    }

    /// Runs the companion MTP block (`w.layer`) over `m` tokens starting at
    /// `pos0` against `ms.k` / `ms.v`, writing `keep` normed hidden rows into
    /// `hn_out[0..keep * h]` (F32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_hidden_into<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        ms: &GenericMtpState,
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        tokens: &Tensor,
        hin: &Tensor,
        pos0: usize,
        m: usize,
        keep: usize,
        hn_out: &Tensor,
    ) -> Result<()> {
        let w = self.mtp.as_ref().context("no MTP head loaded")?;
        let h = self.spec.dims.hidden_size;
        ensure!(keep <= m.min(spec_sc.verify_rows), "{keep} hiddens of {m} MTP pairs");
        debug_assert!(keep == 0 || m <= MAX_BATCH_ROWS);
        ensure!((1..=exec.max_m).contains(&m), "MTP over {m} pairs");
        ensure!(pos0 + m <= ms.capacity(), "MTP rows past the state's capacity");
        let mut pool = exec.acts.state();
        let x_in = pool.alloc_out("mtp_x", h, m, &[])?;
        self.mtp_input(ctx, pass, exec, spec_sc, w, tokens, hin, &x_in, m)?;
        if keep == 0 {
            // Only the KV cache rows are observable when `keep == 0`
            // (prompt catch-up and non-drafting pending updates): skip Q,
            // SDPA, attention output projection, FFN, and head_norm.
            let xn = pool.alloc_out("mtp_xn", h, m, &["mtp_x"])?;
            let p = open_pass(ctx, pass)?;
            norm::rmsnorm_bf16(ctx, p, &x_in, &w.attn_norm, &xn, w.rms_eps, 0.0)?;
            p.memory_barrier()?;
            let kv_w = w.kv_heads * w.head_dim;
            let k_out = pool.alloc_out("mtp_k", kv_w, m, &["mtp_xn"])?;
            let v_out = pool.alloc_out("mtp_v", kv_w, m, &["mtp_xn"])?;
            dispatch_fused_linear_pass(
                ctx,
                pass,
                None,
                &w.kv_weight,
                &xn,
                &[k_out, v_out.clone()],
                2 * kv_w,
                m,
                exec,
            )?;
            let k_in = pool.get("mtp_k", m)?.view(0, &[m * w.kv_heads, w.head_dim])?;
            let p = open_pass(ctx, pass)?;
            let k_rope = if let MtpNorm::Qwen { k_norm } = &w.norm {
                let k_normed = pool
                    .alloc_out("mtp_k", kv_w, m, &["mtp_k"])?
                    .view(0, &[m * w.kv_heads, w.head_dim])?;
                norm::rmsnorm_bf16(ctx, p, &k_in, k_norm, &k_normed, w.rms_eps, 0.0)?;
                p.memory_barrier()?;
                let k_rope = k_normed.view(0, &[m, w.kv_heads, w.head_dim])?;
                attention::rope_neox(
                    ctx,
                    p,
                    &k_rope,
                    w.kv_heads,
                    w.rope_dim,
                    pos0,
                    w.rope_theta,
                    Rope::Delta(0),
                )?;
                p.memory_barrier()?;
                k_rope
            } else {
                k_in.view(0, &[m, w.kv_heads, w.head_dim])?
            };
            let v_sc = v_out.view(0, &[m, w.kv_heads, w.head_dim])?;
            attention::scatter_kv(ctx, p, &ms.k, &k_rope, pos0)?;
            attention::scatter_kv(ctx, p, &ms.v, &v_sc, pos0)?;
            p.level_barrier(&[&ms.k.values, &ms.v.values])?;
            return Ok(());
        }
        let hn_bf = spec_sc.mtp_hn_bf16.view(0, &[keep, h])?;
        let mut head_norm_done = false;
        let mut op_idx = 0usize;
        while op_idx < w.layer.ops.len() {
            if op_idx + 2 < w.layer.ops.len()
                && let (
                    LoadedOp::SplitQGate {
                        input: qg_name,
                        q: sq_q,
                        gate: sq_gate,
                        num_q_heads: sq_nq,
                        head_dim: sq_hd,
                    },
                    LoadedOp::QkNorm {
                        q: qn_q,
                        k: qn_k,
                        q_weight,
                        k_weight,
                        head_dim: qn_hd,
                        num_q_heads: qn_nq,
                        num_kv_heads: qn_nkv,
                        eps,
                        w_bias,
                    },
                    LoadedOp::Rope {
                        q: rp_q,
                        k: rp_k,
                        head_dim: rp_hd,
                        num_q_heads: rp_nq,
                        num_kv_heads: rp_nkv,
                        rot,
                    },
                ) = (
                    &w.layer.ops[op_idx],
                    &w.layer.ops[op_idx + 1],
                    &w.layer.ops[op_idx + 2],
                )
                && sq_q == qn_q
                && qn_q == rp_q
                && qn_k == rp_k
                && sq_q != qn_k
                && sq_gate != qn_k
                && sq_q != sq_gate
                && qg_name != qn_k
                && qg_name != sq_q
                && qg_name != sq_gate
                && sq_nq == qn_nq
                && qn_nq == rp_nq
                && qn_nkv == rp_nkv
                && *sq_hd == qwen36::HEAD_DIM
                && *qn_hd == qwen36::HEAD_DIM
                && *rp_hd == qwen36::HEAD_DIM
                && !self.spec.rope.traditional
                && *rot > 0
                && *rot <= qwen36::HEAD_DIM
                && rot.is_multiple_of(64)
                && q_weight.dtype() == DType::BF16
                && k_weight.dtype() == DType::BF16
            {
                let q_stride = sq_nq * sq_hd;
                let kv_stride = qn_nkv * qn_hd;
                let qg_t = pool.get(qg_name, m)?.view(0, &[m, *sq_nq, 2 * *sq_hd])?;
                let k_in_t = pool.get(qn_k, m)?.view(0, &[m, *qn_nkv, *qn_hd])?;
                let q_out_t = pool
                    .alloc_out(sq_q, q_stride, m, &[qg_name, qn_k])?
                    .view(0, &[m, *sq_nq, *sq_hd])?;
                let gate_out_t = pool
                    .alloc_out(sq_gate, q_stride, m, &[qg_name, qn_k, sq_q])?
                    .view(0, &[m, *sq_nq, *sq_hd])?;
                let k_out_t = pool
                    .alloc_out(qn_k, kv_stride, m, &[qg_name, qn_k, sq_q, sq_gate])?
                    .view(0, &[m, *qn_nkv, *qn_hd])?;
                let p = open_pass(ctx, pass)?;
                qwen36::attn_prep_bf16(
                    ctx,
                    p,
                    &qg_t,
                    &k_in_t,
                    q_weight,
                    k_weight,
                    &q_out_t,
                    &k_out_t,
                    &gate_out_t,
                    m,
                    *sq_nq,
                    *qn_nkv,
                    pos0,
                    *rot,
                    w.rope_theta,
                    *eps,
                    *w_bias,
                )?;
                p.memory_barrier()?;
                op_idx += 3;
                continue;
            }
            match &w.layer.ops[op_idx] {
                LoadedOp::RmsNorm { input, output, weight, eps, w_bias } => {
                    let inp = pool.get(input, m)?;
                    let width = inp.shape()[1];
                    let out = pool.alloc_out(output, width, m, &[input])?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(ctx, p, &inp, weight, &out, *eps, *w_bias)?;
                    p.memory_barrier()?;
                }
                LoadedOp::Linear { input, output, weight, bias } => {
                    let inp = pool.get(input, m)?;
                    let out_f = weight.out_features();
                    let out = pool.alloc_out(output, out_f, m, &[input])?;
                    dispatch_linear_pass(
                        ctx,
                        pass,
                        weight,
                        &inp,
                        &out,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )?;
                    ensure!(
                        bias.is_none(),
                        "companion MTP linear op does not support bias"
                    );
                }
                LoadedOp::FusedLinear { input, outputs, weight, total_out } => {
                    let inp = pool.get(input, m)?;
                    let mut out_tensors = Vec::with_capacity(outputs.len());
                    for (out_name, out_f) in outputs {
                        out_tensors.push(pool.alloc_out(
                            out_name,
                            *out_f,
                            m,
                            &[input],
                        )?);
                    }
                    dispatch_fused_linear_pass(
                        ctx,
                        pass,
                        None,
                        weight,
                        &inp,
                        &out_tensors,
                        *total_out,
                        m,
                        exec,
                    )?;
                }
                LoadedOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                    let inp_v = pool
                        .get(input, m)?
                        .view(0, &[m * num_q_heads, 2 * head_dim])?;
                    let width = num_q_heads * head_dim;
                    let q_v = pool
                        .alloc_out(q, width, m, &[input])?
                        .view(0, &[m * num_q_heads, *head_dim])?;
                    let gate_v = pool
                        .alloc_out(gate, width, m, &[input, q])?
                        .view(0, &[m * num_q_heads, *head_dim])?;
                    let p = open_pass(ctx, pass)?;
                    attention::split_q_gate(ctx, p, &inp_v, &q_v, &gate_v)?;
                    p.memory_barrier()?;
                }
                LoadedOp::QkNorm {
                    q,
                    k,
                    q_weight,
                    k_weight,
                    head_dim,
                    num_q_heads,
                    num_kv_heads,
                    eps,
                    w_bias,
                } => {
                    let q_in =
                        pool.get(q, m)?.view(0, &[m * num_q_heads, *head_dim])?;
                    let q_out = pool
                        .alloc_out(q, num_q_heads * head_dim, m, &[q])?
                        .view(0, &[m * num_q_heads, *head_dim])?;
                    let k_in =
                        pool.get(k, m)?.view(0, &[m * num_kv_heads, *head_dim])?;
                    let k_out = pool
                        .alloc_out(k, num_kv_heads * head_dim, m, &[k])?
                        .view(0, &[m * num_kv_heads, *head_dim])?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(ctx, p, &q_in, q_weight, &q_out, *eps, *w_bias)?;
                    norm::rmsnorm_bf16(ctx, p, &k_in, k_weight, &k_out, *eps, *w_bias)?;
                    p.memory_barrier()?;
                }
                LoadedOp::Rope { q, k, head_dim, num_q_heads, num_kv_heads, rot } => {
                    let q_v = pool.get(q, m)?.view(0, &[m, *num_q_heads, *head_dim])?;
                    let k_v =
                        pool.get(k, m)?.view(0, &[m, *num_kv_heads, *head_dim])?;
                    let p = open_pass(ctx, pass)?;
                    attention::rope_neox(
                        ctx,
                        p,
                        &q_v,
                        *num_q_heads,
                        *rot,
                        pos0,
                        w.rope_theta,
                        Rope::Delta(0),
                    )?;
                    attention::rope_neox(
                        ctx,
                        p,
                        &k_v,
                        *num_kv_heads,
                        *rot,
                        pos0,
                        w.rope_theta,
                        Rope::Delta(0),
                    )?;
                    p.memory_barrier()?;
                }
                LoadedOp::GqaAttention {
                    q,
                    k,
                    v,
                    output,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    gate,
                    ..
                } => {
                    let q_t = pool.get(q, m)?;
                    let k_t = pool.get(k, m)?;
                    let v_t = pool.get(v, m)?;
                    let gate_t = match gate.as_deref() {
                        Some(gn) => Some((gn, pool.get(gn, m)?)),
                        None => None,
                    };
                    let q_stride = num_q_heads * head_dim;
                    let out_t = match gate.as_deref() {
                        Some(gn) => {
                            pool.alloc_out(output, q_stride, m, &[q, k, v, gn])?
                        }
                        None => pool.alloc_out(output, q_stride, m, &[q, k, v])?,
                    };
                    let p = open_pass(ctx, pass)?;
                    let k_v = k_t.view(0, &[m, *num_kv_heads, *head_dim])?;
                    let v_v = v_t.view(0, &[m, *num_kv_heads, *head_dim])?;
                    attention::scatter_kv(ctx, p, &ms.k, &k_v, pos0)?;
                    attention::scatter_kv(ctx, p, &ms.v, &v_v, pos0)?;
                    p.level_barrier(&[&ms.k.values, &ms.v.values])?;
                    let q_v = q_t.view(0, &[m, *num_q_heads, *head_dim])?;
                    let out_v = out_t.view(0, &[m, *num_q_heads, *head_dim])?;
                    let mut gate_fused = false;
                    if m <= MAX_BATCH_ROWS {
                        if let Some((_, ref g_t)) = gate_t {
                            let g_m = g_t.view(0, &[m, *num_q_heads, *head_dim])?;
                            attention::sdpa_decode_split64_bf16_gated_rows(
                                ctx,
                                p,
                                &q_v,
                                |r| Ok(((&ms.k).into(), (&ms.v).into(), pos0 + r + 1)),
                                &g_m,
                                &out_v,
                                &exec.attn_gated_scratch,
                                exec.attn_gated_scratch_per_slot,
                                *scale,
                                &exec.split_partials,
                                exec.split_partials_per_slot,
                                &exec.split_stats,
                                exec.split_stats_per_slot,
                            )?;
                            gate_fused = true;
                        } else {
                            for r in 0..m {
                                let q_r =
                                    q_v.view(r * q_stride, &[*num_q_heads, *head_dim])?;
                                let o_r = out_v
                                    .view(r * q_stride, &[*num_q_heads, *head_dim])?;
                                let sp = exec.split_partials.view(
                                    r * exec.split_partials_per_slot,
                                    &[exec.split_partials_per_slot],
                                )?;
                                let ss = exec.split_stats.view(
                                    r * exec.split_stats_per_slot,
                                    &[exec.split_stats_per_slot],
                                )?;
                                attention::sdpa_decode_split64(
                                    ctx,
                                    p,
                                    &q_r,
                                    &ms.k,
                                    &ms.v,
                                    &o_r,
                                    pos0 + r + 1,
                                    *scale,
                                    (&sp, &ss),
                                )?;
                            }
                        }
                    } else if *head_dim == 256 && *num_q_heads / *num_kv_heads <= 8 {
                        attention::sdpa_prefill(
                            ctx,
                            p,
                            &q_v,
                            &ms.k.values,
                            &ms.v.values,
                            &out_v,
                            pos0,
                            *scale,
                        )?;
                    } else {
                        for t in 0..m {
                            let q_row =
                                q_v.view(t * q_stride, &[*num_q_heads, *head_dim])?;
                            let o_row =
                                out_v.view(t * q_stride, &[*num_q_heads, *head_dim])?;
                            attention::sdpa_decode(
                                ctx,
                                p,
                                &q_row,
                                &ms.k,
                                &ms.v,
                                &o_row,
                                pos0 + t + 1,
                                *scale,
                                Some((&exec.split_partials, &exec.split_stats)),
                            )?;
                            if pos0 + t + 1 > attention::SDPA_SPLIT {
                                p.level_barrier(&[
                                    &exec.split_partials,
                                    &exec.split_stats,
                                ])?;
                            }
                        }
                    }
                    p.memory_barrier()?;
                    if !gate_fused && let Some((gate_name, g_t)) = gate_t {
                        let gated =
                            pool.alloc_out(output, q_stride, m, &[output, gate_name])?;
                        let o_flat = out_t.view(0, &[m, q_stride])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::sigmoid_mul_bf16(ctx, p, &g_t, &o_flat, &gated)?;
                        p.memory_barrier()?;
                    }
                }
                LoadedOp::SiluMul { gate, up, output } => {
                    let g = pool.get(gate, m)?;
                    let u = pool.get(up, m)?;
                    let width = g.shape()[1];
                    let out = pool.alloc_out(output, width, m, &[gate, up])?;
                    let p = open_pass(ctx, pass)?;
                    elementwise::silu_mul_bf16(ctx, p, &g, &u, &out)?;
                    p.memory_barrier()?;
                }
                LoadedOp::Add { a, b, output } => {
                    let mut fused_handled = false;
                    if a != b && (output == a || output == b) {
                        let (x_name, addend_name) =
                            if output == a { (a, b) } else { (b, a) };
                        if let Some(LoadedOp::RmsNorm {
                            input: norm_in,
                            output: norm_out,
                            weight,
                            eps,
                            w_bias,
                        }) = w.layer.ops.get(op_idx + 1)
                            && norm_in == x_name
                            && norm_out != x_name
                            && norm_out != addend_name
                        {
                            let x_t = pool.get(x_name, m)?;
                            let add_t = pool.get(addend_name, m)?;
                            let width = x_t.shape()[1];
                            if width == add_t.shape()[1]
                                && !same_binding(&x_t, &add_t)
                                && x_t.dtype() == DType::BF16
                                && add_t.dtype() == DType::BF16
                                && weight.dtype() == DType::BF16
                                && weight.numel() == width
                            {
                                let out_t = pool.alloc_out(
                                    norm_out,
                                    width,
                                    m,
                                    &[x_name, addend_name],
                                )?;
                                ensure!(
                                    !same_binding(&out_t, &x_t)
                                        && !same_binding(&out_t, &add_t),
                                    "MTP add_rmsnorm_bf16 output aliases an input"
                                );
                                let p = open_pass(ctx, pass)?;
                                norm::add_rmsnorm_bf16(
                                    ctx, p, &x_t, &add_t, weight, &out_t, *eps, *w_bias,
                                )?;
                                p.memory_barrier()?;
                                op_idx += 2;
                                fused_handled = true;
                            }
                        } else if op_idx + 1 == w.layer.ops.len()
                            && output == "mtp_x"
                            && matches!(w.norm, MtpNorm::Qwen { .. })
                        {
                            let x_t = pool.get(x_name, m)?;
                            let add_t = pool.get(addend_name, m)?;
                            let width = x_t.shape()[1];
                            if width == h
                                && add_t.shape()[1] == h
                                && x_t.dtype() == DType::BF16
                                && add_t.dtype() == DType::BF16
                                && w.head_norm.dtype() == DType::BF16
                                && w.head_norm.numel() == h
                            {
                                let row_off = (m - keep) * h;
                                let x_tail = x_t.view(row_off, &[keep, h])?;
                                let add_tail = add_t.view(row_off, &[keep, h])?;
                                if !same_binding(&x_tail, &add_tail)
                                    && !same_binding(&hn_bf, &x_tail)
                                    && !same_binding(&hn_bf, &add_tail)
                                {
                                    // `x_tail` is dead after this op, so fuse
                                    // the final residual add directly into `head_norm`.
                                    let p = open_pass(ctx, pass)?;
                                    norm::add_rmsnorm_bf16(
                                        ctx,
                                        p,
                                        &x_tail,
                                        &add_tail,
                                        &w.head_norm,
                                        &hn_bf,
                                        w.rms_eps,
                                        0.0,
                                    )?;
                                    p.memory_barrier()?;
                                    head_norm_done = true;
                                    op_idx += 1;
                                    fused_handled = true;
                                }
                            }
                        }
                    }
                    if fused_handled {
                        continue;
                    }
                    let ta = pool.get(a, m)?;
                    let tb = pool.get(b, m)?;
                    let width = ta.shape()[1];
                    let out = pool.alloc_out(output, width, m, &[a, b])?;
                    let p = open_pass(ctx, pass)?;
                    elementwise::add_bf16(ctx, p, &ta, &tb, &out)?;
                    p.memory_barrier()?;
                }
                LoadedOp::MoeBlock { input, output, moe: m_cfg } => {
                    let inp = pool.get(input, m)?;
                    let out = pool.alloc_out(output, h, m, &[input])?;
                    run_moe_block(
                        ctx,
                        pass,
                        m_cfg,
                        &inp,
                        &out,
                        m,
                        h,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                        exec.moe.as_ref().context("MoE scratch missing")?,
                        false,
                    )?;
                }
                _ => bail!("unsupported op inside companion MTP layer"),
            }
            op_idx += 1;
        }
        let hn_dst = hn_out.view(0, &[keep * h])?;
        let p = open_pass(ctx, pass)?;
        if !head_norm_done {
            let x_final = pool.get("mtp_x", m)?;
            let x_tail = x_final.view((m - keep) * h, &[keep, h])?;
            match &w.norm {
                MtpNorm::Qwen { .. } => norm::rmsnorm_bf16(
                    ctx,
                    p,
                    &x_tail,
                    &w.head_norm,
                    &hn_bf,
                    w.rms_eps,
                    0.0,
                )?,
                MtpNorm::Nemotron { zero_bias, eps } => norm::layernorm_bf16(
                    ctx,
                    p,
                    &x_tail,
                    &w.head_norm,
                    zero_bias,
                    &hn_bf,
                    *eps,
                )?,
            }
            p.memory_barrier()?;
        }
        crate::kernels::dflash2::cast_bf16_to_f32(ctx, p, &hn_bf, &hn_dst, keep * h)?;
        p.memory_barrier()
    }

    /// Chains `limit` MTP proposals inside a single command buffer, starting
    /// from the already-computed normed MTP hidden row `spec_sc.mtp_hn[row0]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_chain<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        ms: &GenericMtpState,
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        sampler: &crate::kernels::sample::SamplerScratch,
        row0: usize,
        next_pos: usize,
        limit: usize,
        wide: bool,
        params: &crate::kernels::sample::SamplingParams,
        step0: usize,
    ) -> Result<()> {
        if limit == 0 {
            return Ok(());
        }
        let max_chain = MTP_MAX_DRAFTS.min(spec_sc.verify_rows.saturating_sub(1));
        ensure!(limit <= max_chain, "MTP chain of {limit} exceeds {max_chain}");
        let h = self.spec.dims.hidden_size;
        let head_params = crate::kernels::sample::draft_params(params);
        for i in 0..limit {
            let hn = if i == 0 {
                spec_sc.mtp_hn.view(row0 * h, &[h])?
            } else {
                spec_sc.mtp_hn_step.clone()
            };
            let logits = self.draft_head_logits(ctx, pass, spec_sc, &hn, wide)?;
            let out = spec_sc.mtp_io.view(1 + i, &[1])?;
            let prob = spec_sc.mtp_prob.view(i, &[1])?;
            let dist = spec_sc.draft_dists.slot(i)?;
            let p = open_pass(ctx, pass)?;
            crate::kernels::sample::sample_draft_prob_f32(
                ctx,
                p,
                &logits,
                sampler,
                &head_params,
                crate::kernels::sample::draft_step(step0 + i),
                &out,
                &dist,
                &prob,
                &spec_sc.mtp_draft_argmax_sums,
            )?;
            p.memory_barrier()?;
            if i + 1 < limit {
                self.encode_mtp_hidden_into(
                    ctx,
                    pass,
                    ms,
                    exec,
                    spec_sc,
                    &out,
                    &hn,
                    next_pos + i,
                    1,
                    1,
                    &spec_sc.mtp_hn_step,
                )?;
            }
        }
        Ok(())
    }

    /// For a prompt run with the MTP head: `spec_sc.mtp_hidden_norm_bf16`
    /// already holds the `m` normed trunk hidden rows (and `spec_sc.mtp_hbuf[0..h]`
    /// holds the session's `pending_h`). Casts rows `0..m` into `mtp_hbuf[h..]`
    /// and runs the MTP block over `(tokens[0..m], mtp_hbuf[0..m])` at `pos0..`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_prompt<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        ms: &GenericMtpState,
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        tokens: &Tensor,
        pos0: usize,
        m: usize,
    ) -> Result<()> {
        let h = self.spec.dims.hidden_size;
        let norm_bf = spec_sc.mtp_hidden_norm_bf16.view(0, &[m * h])?;
        let norm_dst = spec_sc.mtp_hbuf.view(h, &[m * h])?;
        let p = open_pass(ctx, pass)?;
        crate::kernels::dflash2::cast_bf16_to_f32(ctx, p, &norm_bf, &norm_dst, m * h)?;
        // No barrier here: `mtp_input`'s embedding gather does not read
        // `mtp_hbuf`, and the barrier after `embed` orders both before `mtp_cat`.
        let hin = spec_sc.mtp_hbuf.view(0, &[m * h])?;
        self.encode_mtp_hidden_into(
            ctx,
            pass,
            ms,
            exec,
            spec_sc,
            tokens,
            &hin,
            pos0,
            m,
            0,
            &spec_sc.mtp_hn,
        )
    }

    /// Batched MTP prefix update for packed multi-session decode/verify passes:
    /// computes only the MTP K/V projections (+ QK norm and RoPE on K), scatters
    /// each session's rows into its `GenericMtpState` KV cache, and updates
    /// single-row `pending_h`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mtp_sessions<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        runs: &[SessionRun<'_>],
        mtp_states: &[Option<&GenericMtpState>],
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        ids: &Tensor,
    ) -> Result<()> {
        let Some(w) = self.mtp.as_ref() else {
            return Ok(());
        };
        ensure!(runs.len() == mtp_states.len(), "MTP session slice length mismatch");
        let h = self.spec.dims.hidden_size;
        let m: usize = runs.iter().map(|r| r.len).sum();
        if m == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        for (run, ms_opt) in runs.iter().zip(mtp_states.iter()) {
            let ms = ms_opt.as_ref().context("missing MTP state in batch")?;
            let start = off * h;
            let p = open_pass(ctx, pass)?;
            elementwise::copy_words(
                ctx,
                p,
                &ms.pending_h,
                &spec_sc.mtp_hbuf.view(start, &[h])?,
            )?;
            if run.len > 1 {
                let width = (run.len - 1) * h;
                let src_bf = spec_sc.mtp_hidden_norm_bf16.view(start, &[width])?;
                let dst_f = spec_sc.mtp_hbuf.view(start + h, &[width])?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx, p, &src_bf, &dst_f, width,
                )?;
            }
            off += run.len;
        }
        let mut pool = exec.acts.state();
        let x_in = pool.alloc_out("mtp_x", h, m, &[])?;
        let hin = spec_sc.mtp_hbuf.view(0, &[m * h])?;
        // No barrier before `mtp_input`: `embed` does not read `mtp_hbuf`,
        // and the barrier after `embed` orders both before `mtp_cat`.
        self.mtp_input(ctx, pass, exec, spec_sc, w, ids, &hin, &x_in, m)?;
        let xn = pool.alloc_out("mtp_xn", h, m, &["mtp_x"])?;
        let p = open_pass(ctx, pass)?;
        norm::rmsnorm_bf16(ctx, p, &x_in, &w.attn_norm, &xn, w.rms_eps, 0.0)?;
        p.memory_barrier()?;
        let kv_w = w.kv_heads * w.head_dim;
        let k_out = pool.alloc_out("mtp_k", kv_w, m, &["mtp_xn"])?;
        let v_out = pool.alloc_out("mtp_v", kv_w, m, &["mtp_xn"])?;
        dispatch_fused_linear_pass(
            ctx,
            pass,
            None,
            &w.kv_weight,
            &xn,
            &[k_out.clone(), v_out.clone()],
            2 * kv_w,
            m,
            exec,
        )?;
        let k_normed = if let MtpNorm::Qwen { k_norm } = &w.norm {
            let k_in = k_out.view(0, &[m * w.kv_heads, w.head_dim])?;
            let k_normed = pool
                .alloc_out("mtp_k", kv_w, m, &["mtp_k"])?
                .view(0, &[m * w.kv_heads, w.head_dim])?;
            let p = open_pass(ctx, pass)?;
            norm::rmsnorm_bf16(ctx, p, &k_in, k_norm, &k_normed, w.rms_eps, 0.0)?;
            p.memory_barrier()?;
            k_normed
        } else {
            k_out
        };
        // Stage 1: RoPE on every session that will append new KV rows.
        let mut run_off = 0usize;
        let mut any_kv = false;
        let p = open_pass(ctx, pass)?;
        for (run, ms_opt) in runs.iter().zip(mtp_states.iter()) {
            let ms = ms_opt.as_ref().context("missing MTP state in batch")?;
            let skip = usize::from(ms.pos > run.pos);
            if run.len > skip && matches!(w.norm, MtpNorm::Qwen { .. }) {
                let k_view = k_normed
                    .view(run_off * kv_w, &[run.len, w.kv_heads, w.head_dim])?;
                attention::rope_neox(
                    ctx,
                    p,
                    &k_view,
                    w.kv_heads,
                    w.rope_dim,
                    run.pos,
                    w.rope_theta,
                    Rope::Delta(0),
                )?;
                any_kv = true;
            }
            run_off += run.len;
        }
        if any_kv {
            p.memory_barrier()?;
        }
        // Stage 2: Scatter K/V rows for every session with new rows.
        let mut run_off = 0usize;
        let mut barriers: Vec<&Tensor> = Vec::with_capacity(runs.len() * 2);
        for (run, ms_opt) in runs.iter().zip(mtp_states.iter()) {
            let ms = ms_opt.as_ref().context("missing MTP state in batch")?;
            let skip = usize::from(ms.pos > run.pos);
            if run.len > skip {
                let k_sc = k_normed.view(
                    (run_off + skip) * kv_w,
                    &[run.len - skip, w.kv_heads, w.head_dim],
                )?;
                let v_sc = v_out.view(
                    (run_off + skip) * kv_w,
                    &[run.len - skip, w.kv_heads, w.head_dim],
                )?;
                attention::scatter_kv(ctx, p, &ms.k, &k_sc, run.pos + skip)?;
                attention::scatter_kv(ctx, p, &ms.v, &v_sc, run.pos + skip)?;
                barriers.push(&ms.k.values);
                barriers.push(&ms.v.values);
            }
            run_off += run.len;
        }
        if !barriers.is_empty() {
            p.level_barrier(&barriers)?;
        }
        // Stage 3: Update pending_h for every single-row decode session.
        let mut run_off = 0usize;
        let mut any_pending = false;
        for (run, ms_opt) in runs.iter().zip(mtp_states.iter()) {
            let ms = ms_opt.as_ref().context("missing MTP state in batch")?;
            if run.len == 1 {
                let src_bf = spec_sc.mtp_hidden_norm_bf16.view(run_off * h, &[h])?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &src_bf,
                    &ms.pending_h,
                    h,
                )?;
                any_pending = true;
            }
            run_off += run.len;
        }
        if any_pending {
            p.memory_barrier()?;
        }
        Ok(())
    }

    /// Run one chunk chosen by the graph engine. Only the caller polls
    /// cancellation, so one permitted chunk always makes progress.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_mtp_chunk(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        exec: &ExecScratch,
        logits_buf: &Tensor,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        chunk: &[u32],
    ) -> Result<()> {
        let chunk_len = chunk.len();
        debug_assert!((1..=exec.max_m()).contains(&chunk_len));
        let h = self.spec.dims.hidden_size;
        let has_mtp = self.mtp.is_some() && spec_state.mtp.is_some();
        let has_df2 = self.dflash2.is_some()
            && spec_state.dflash2.is_some()
            && spec_sc.dflash2.is_some();
        let pos0 = state.pos();
        spec_state.note_input(pos0, chunk);
        if has_mtp {
            spec_state.ensure_capacity(ctx, self, pos0 + chunk_len, pos0)?;
            let m = spec_state.mtp.as_ref().context("missing MTP state")?;
            spec_sc.mtp_hbuf.view(0, &[h])?.write_bytes(m.pending_h.contents())?;
            spec_sc
                .mtp_tokens_buf
                .view(0, &[chunk_len])?
                .write_bytes(bytemuck::cast_slice(chunk))?;
        }
        let df_aux =
            spec_sc.dflash2.as_ref().map(|dsc| (&dsc.aux_prefill, 0usize, chunk_len));
        let mtp_hidden_out = has_mtp.then_some(&spec_sc.mtp_hidden_norm_bf16);
        let mut pass = None;
        let run = SessionRun { state: &*state, pos: pos0, len: chunk_len };
        self.forward_layout_pass_inner(
            ctx,
            &mut pass,
            None,
            &[run],
            exec,
            None,
            Some(chunk),
            logits_buf,
            LogitsMode::None,
            None,
            df_aux,
            None,
            mtp_hidden_out,
        )?;
        if has_df2 {
            let p = open_pass(ctx, &mut pass)?;
            self.materialize_dflash2_prefill(
                ctx, p, spec_state, spec_sc, pos0, chunk_len,
            )?;
        }
        if has_mtp {
            let tok_v = spec_sc.mtp_tokens_buf.view(0, &[chunk_len])?;
            let ms = spec_state.mtp.as_ref().context("missing MTP state")?;
            self.encode_mtp_prompt(
                ctx, &mut pass, ms, exec, spec_sc, &tok_v, pos0, chunk_len,
            )?;
        }
        if let Some(p) = pass.take() {
            p.commit_wait()?;
        }
        if let Some(ms) = &mut spec_state.mtp {
            let last_bf =
                spec_sc.mtp_hidden_norm_bf16.view((chunk_len - 1) * h, &[h])?;
            let last_f32: Vec<f32> =
                bytemuck::cast_slice::<u8, bf16>(last_bf.contents())
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
            ms.pending_h.write_bytes(bytemuck::cast_slice(&last_f32))?;
            ms.pos = pos0 + chunk_len;
        }
        state.advance(chunk_len);
        if let Some(h) = &mut spec_state.hybrid {
            h.reset_for_generation();
        }
        Ok(())
    }

    pub(super) fn collect_mtp_proposals(
        &self,
        spec_state: &mut GraphSpecState,
        spec_sc: &GraphSpecScratch,
        limit: usize,
        params: &crate::kernels::sample::SamplingParams,
    ) -> Result<Vec<u32>> {
        crate::engine::proposals::Proposals::after_anchor(
            &spec_sc.mtp_io,
            &spec_sc.mtp_prob,
        )
        .stage_chain(limit, &mut spec_state.last_drafts, |ids, probs| {
            if crate::kernels::sample::samples(params) {
                return ids.to_vec();
            }
            let chain_floor = chain_min_prob();
            let mut cum_prob = 1.0f32;
            for (i, &prob) in probs.iter().enumerate() {
                cum_prob *= prob;
                let floor = if i == 0 { self.draft_min_prob } else { chain_floor };
                if cum_prob < floor {
                    return ids[..i].to_vec();
                }
            }
            ids.to_vec()
        })
    }

    /// [`Self::finish_verify_block`] that also updates `spec_state`'s companion
    /// MTP `pending_h` row when `total_rows > 1` and notes verified tokens in
    /// `draft_vocab`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_verify_block_with_mtp(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        spec_state: &mut GraphSpecState,
        spec_sc: &GraphSpecScratch,
        offset: usize,
        total_rows: usize,
        kept: usize,
        pending_token: u32,
        accepted_drafts: &[u32],
    ) -> Result<()> {
        self.finish_verify_block(ctx, state, spec_sc, offset, total_rows, kept)?;
        if total_rows > 1
            && let Some(ms) = &mut spec_state.mtp
        {
            let h = self.spec.dims.hidden_size;
            let row_bf =
                spec_sc.mtp_hidden_norm_bf16.view((offset + kept - 1) * h, &[h])?;
            let row_f32: Vec<f32> = bytemuck::cast_slice::<u8, bf16>(row_bf.contents())
                .iter()
                .map(|v| v.to_f32())
                .collect();
            ms.pending_h.write_bytes(bytemuck::cast_slice(&row_f32))?;
            ms.pos = state.pos();
        }
        let pos = state.pos().saturating_sub(kept);
        spec_state.draft_vocab.note(pos, &[pending_token]);
        spec_state.draft_vocab.note(pos + 1, accepted_drafts);
        spec_state.last_verified_dflash2 = spec_state.last_draft_dflash2;
        spec_state.last_drafts.clear();
        Ok(())
    }

    /// Evaluates whether a companion MTP checkpoint should be loaded or skipped
    /// to avoid wasting VRAM and load time when MTP drafting is idle (oMLX #6852).
    #[allow(dead_code)]
    pub(crate) fn decide_companion_mtp_load(
        has_mtp_file: bool,
        requested_drafts: usize,
        has_dflash2: bool,
        memory_limited: bool,
        dflash2_window: Option<usize>,
        max_seq: usize,
    ) -> std::result::Result<bool, crate::spec::control::MtpSkipReason> {
        crate::spec::control::decide_mtp_load(
            has_mtp_file,
            requested_drafts > 0,
            has_dflash2,
            memory_limited,
            dflash2_window,
            max_seq,
            crate::spec::control::dflash2_hybrid_env(),
            crate::spec::control::dflash2_hybrid_forced_env(),
        )
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/mtp_skip.rs"]
mod tests;
