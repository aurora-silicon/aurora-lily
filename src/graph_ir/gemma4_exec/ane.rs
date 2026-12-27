//! Gemma 4 split prefill. Keep encoder boundaries, ANE submission and
//! completion waits together so changes preserve the overlap with Vulkan.

use super::*;

impl Gemma4GraphExec {
    /// Runs a prompt prefill chunk (`m > sc.verify_rows && m >= ane.min_rows`)
    /// with Linux H16/H17 ANE offloading of dense GeGLU MLPs and attention
    /// Q/K/O projections.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_rows_ext_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        ane: &Gemma4AnePrefill,
        st: &Gemma4GraphState,
        core: &UnifiedScratch,
        sc: &Gemma4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        ple_tokens: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
        non_causal_k_max: usize,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let n = cfg.n_layer;
        let pos0 = st.core.pos();
        ensure!((1..=sc.rows).contains(&m), "step of {m} rows exceeds {}", sc.rows);
        ensure!(logits != Logits::All || m <= sc.verify_rows, "logits of {m} rows");
        ensure!(
            pos0 + m <= st.core.capacity(),
            "state capacity {} for position {}",
            st.core.capacity(),
            pos0 + m
        );

        let gated = self.expert_cache.is_some();
        let begin_pass = |c: &'a MetalContext| -> Result<ComputePass<'a>> {
            let p = self.begin(c)?;
            if gated {
                p.gate_host_waits();
            }
            Ok(p)
        };
        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = begin_pass(ctx)?;

        g4::embed(
            ctx,
            &pass,
            &self.embed,
            &core.batch_tokens,
            &sc.x,
            m,
            self.embed_scale,
        )?;
        if let Some((soft_f32, dst_rows, n_soft)) = soft
            && n_soft > 0
        {
            pass.memory_barrier()?;
            g4::scatter_soft(
                ctx, &pass, soft_f32, dst_rows, &sc.x, cfg.hidden, n_soft,
            )?;
        }
        pass.memory_barrier()?;
        if let (Some(ple_w), Some(ple_sc)) = (&self.ple, &sc.ple) {
            let pt = ple_tokens.unwrap_or(&core.batch_tokens);
            let tok_scale = (cfg.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
            g4::embed(ctx, &pass, &ple_w.tok_embd, pt, &ple_sc.tok, m, tok_scale)?;
            self.proj(ctx, &pass, sc, &[(&ple_w.model_proj, &ple_sc.proj)], &sc.x, m)?;
            pass.memory_barrier()?;
            g4::ple_combine(
                ctx,
                &pass,
                &ple_sc.proj,
                &ple_sc.tok,
                &ple_w.proj_norm,
                &ple_sc.ple,
                cfg.n_layer,
                cfg.ple_dim,
                m,
                cfg.rms_eps * cfg.hidden as f32,
            )?;
            pass.memory_barrier()?;
        }
        g4::rmsnorm_q8x(
            ctx,
            &pass,
            &sc.x,
            &self.layers[0].attn_norm,
            &sc.h,
            m,
            cfg.hidden,
            cfg.rms_eps,
            None,
        )?;
        pass.memory_barrier()?;

        for il in 0..n {
            pass = self.encode_layer_ane(
                ctx,
                ane,
                pass,
                &mut ring,
                &begin_pass,
                st,
                sc,
                il,
                m,
                non_causal_k_max,
            )?;
            if il + 1 < n {
                ring.push(pass.commit()?)?;
                pass = begin_pass(ctx)?;
            } else {
                let h_last = st.core.aux_tensor(cfg.n_layer)?;
                g4::copy(
                    ctx,
                    &pass,
                    &sc.h_row(m - 1, cfg.hidden)?,
                    h_last,
                    cfg.hidden,
                )?;
                self.encode_head(ctx, &pass, core, sc, m, logits, out_logits)?;
                tail(&pass)?;
                ring.push(pass.commit()?)?;
                return ring.wait_all();
            }
        }
        ring.wait_all()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        ane: &Gemma4AnePrefill,
        mut pass: ComputePass<'a>,
        ring: &mut crate::ane_ffn::PendingRing<'a>,
        begin_pass: &impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        st: &Gemma4GraphState,
        sc: &Gemma4GraphScratch,
        il: usize,
        m: usize,
        non_causal_k_max: usize,
    ) -> Result<ComputePass<'a>> {
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let kv_il = self.kv_source[il];
        let (k_cache, v_cache) = st.core.row_major_kv(kv_il)?;
        let swa = cfg.swa[kv_il];
        let slots = if swa { self.swa_ring_slots } else { st.core.capacity() };
        let k_norm = self.layers[kv_il]
            .k_norm
            .as_ref()
            .with_context(|| format!("kv source layer {kv_il} missing k_norm"))?;
        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let pos0 = st.core.pos();
        let kw = cfg.kv_width(il);
        let (qw, d) = (cfg.q_width(il), cfg.head_dim_of(il));
        let a = AttnShape {
            head_dim: d,
            heads: cfg.n_head,
            kv_heads: cfg.n_head_kv[il],
            ring: slots,
            window: if swa { cfg.window } else { 0 },
            k_cache,
            v_cache,
            k_rot: cfg.k_rot[il],
            k_norm,
        };
        let freqs = (!swa).then_some(self.rope_freqs.as_ref()).flatten();
        let layer_k_max = if swa { non_causal_k_max } else { 0 };
        let turn = ATTN_ROWS;

        // 1. Attention Q/K/V projections (ANE + concurrent GPU V or K overlap).
        if cfg.has_kv(il) {
            let k_w =
                l.k.as_ref()
                    .with_context(|| format!("KV layer {il} missing attn_k"))?;
            if ane.has_qk(il) {
                let fused_k = ane.qk_is_fused_k(il) && l.v.is_some();
                if fused_k {
                    let v_w = l.v.as_ref().expect("fused_k implies v");
                    pass = ane.run_qk(
                        ctx,
                        pass,
                        ring,
                        begin_pass,
                        il,
                        &sc.h,
                        &sc.q,
                        Some(&sc.kv),
                        qw,
                        kw,
                        m,
                        |p, sub, _| {
                            if sub == 0 {
                                self.proj(ctx, p, sc, &[(v_w, &sc.vraw)], &sc.h, m)?;
                            }
                            Ok(())
                        },
                    )?;
                } else {
                    pass = ane.run_qk(
                        ctx,
                        pass,
                        ring,
                        begin_pass,
                        il,
                        &sc.h,
                        &sc.q,
                        None,
                        qw,
                        kw,
                        m,
                        |p, sub, _| {
                            if sub == 0 {
                                match &l.v {
                                    Some(v_w) => self.proj(
                                        ctx,
                                        p,
                                        sc,
                                        &[(k_w, &sc.kv), (v_w, &sc.vraw)],
                                        &sc.h,
                                        m,
                                    )?,
                                    None => self.proj(
                                        ctx,
                                        p,
                                        sc,
                                        &[(k_w, &sc.kv)],
                                        &sc.h,
                                        m,
                                    )?,
                                }
                            }
                            Ok(())
                        },
                    )?;
                }
            } else {
                match &l.v {
                    Some(v) => self.proj(
                        ctx,
                        &pass,
                        sc,
                        &[(&l.q, &sc.q), (k_w, &sc.kv), (v, &sc.vraw)],
                        &sc.h,
                        m,
                    )?,
                    None => self.proj(
                        ctx,
                        &pass,
                        sc,
                        &[(&l.q, &sc.q), (k_w, &sc.kv)],
                        &sc.h,
                        m,
                    )?,
                }
                pass.memory_barrier()?;
            }

            if layer_k_max > 0 {
                let q_all = sc.q.view(0, &[m * qw])?;
                let qo_all = sc.qo.view(0, &[m * qw])?;
                let k_all = sc.kv.view(0, &[m * kw])?;
                let v_all = if l.v.is_some() {
                    sc.vraw.view(0, &[m * kw])?
                } else {
                    k_all.clone()
                };
                g4::qkv(
                    ctx,
                    &pass,
                    &a,
                    &q_all,
                    &k_all,
                    &v_all,
                    kw,
                    0,
                    &l.q_norm,
                    k_norm,
                    freqs,
                    &qo_all,
                    pos0,
                    m,
                    l.rope_base,
                    eps,
                )?;
                pass.memory_barrier()?;
                for off in (0..m).step_by(turn) {
                    let n = turn.min(m - off);
                    let qo = sc.qo.view(off * qw, &[n * qw])?;
                    let heads = sc.heads.view(off * qw, &[n * qw])?;
                    ensure!(
                        n > sc.verify_rows
                            || g4::attn_chunks_kmax(&a, pos0 + off, n, layer_k_max)
                                <= sc.chunks,
                        "attention past the scratch's {} chunks",
                        sc.chunks
                    );
                    g4::attention_q8x_kmax(
                        ctx,
                        &pass,
                        &a,
                        &qo,
                        &sc.partial,
                        &heads,
                        pos0 + off,
                        n,
                        sc.verify_rows,
                        None,
                        layer_k_max,
                    )?;
                    pass.memory_barrier()?;
                }
            } else {
                for off in (0..m).step_by(turn) {
                    let n = turn.min(m - off);
                    let rows = |t: &Tensor, w: usize| t.view(off * w, &[n * w]);
                    let (q, qo, heads) =
                        (rows(&sc.q, qw)?, rows(&sc.qo, qw)?, rows(&sc.heads, qw)?);
                    let k_raw = rows(&sc.kv, kw)?;
                    let v_raw =
                        if l.v.is_some() { rows(&sc.vraw, kw)? } else { k_raw.clone() };
                    g4::qkv(
                        ctx,
                        &pass,
                        &a,
                        &q,
                        &k_raw,
                        &v_raw,
                        kw,
                        0,
                        &l.q_norm,
                        k_norm,
                        freqs,
                        &qo,
                        pos0 + off,
                        n,
                        l.rope_base,
                        eps,
                    )?;
                    pass.memory_barrier()?;
                    ensure!(
                        n > sc.verify_rows
                            || g4::attn_chunks_kmax(&a, pos0 + off, n, 0) <= sc.chunks,
                        "attention past the scratch's {} chunks",
                        sc.chunks
                    );
                    g4::attention_q8x_kmax(
                        ctx,
                        &pass,
                        &a,
                        &qo,
                        &sc.partial,
                        &heads,
                        pos0 + off,
                        n,
                        sc.verify_rows,
                        None,
                        0,
                    )?;
                    pass.memory_barrier()?;
                }
            }
        } else {
            if ane.has_qk(il) {
                pass = ane.run_qk(
                    ctx,
                    pass,
                    ring,
                    begin_pass,
                    il,
                    &sc.h,
                    &sc.q,
                    None,
                    qw,
                    kw,
                    m,
                    |_, _, _| Ok(()),
                )?;
            } else {
                self.proj(ctx, &pass, sc, &[(&l.q, &sc.q)], &sc.h, m)?;
                pass.memory_barrier()?;
            }
            let q_all = sc.q.view(0, &[m * qw])?;
            let qo_all = sc.qo.view(0, &[m * qw])?;
            g4::qkv_queries_batch(
                ctx,
                &pass,
                &a,
                &q_all,
                &l.q_norm,
                freqs,
                &qo_all,
                pos0,
                m,
                l.rope_base,
                eps,
            )?;
            pass.memory_barrier()?;
            for off in (0..m).step_by(turn) {
                let n = turn.min(m - off);
                let qo = sc.qo.view(off * qw, &[n * qw])?;
                let heads = sc.heads.view(off * qw, &[n * qw])?;
                ensure!(
                    n > sc.verify_rows
                        || g4::attn_chunks_kmax(&a, pos0 + off, n, layer_k_max)
                            <= sc.chunks,
                    "attention past the scratch's {} chunks",
                    sc.chunks
                );
                g4::attention_q8x_kmax(
                    ctx,
                    &pass,
                    &a,
                    &qo,
                    &sc.partial,
                    &heads,
                    pos0 + off,
                    n,
                    sc.verify_rows,
                    None,
                    layer_k_max,
                )?;
                pass.memory_barrier()?;
            }
        }

        // 2. Attention output projection (ANE / GPU row split).
        if ane.has_o(il) {
            pass = ane.run_o(
                ctx,
                pass,
                ring,
                begin_pass,
                il,
                &sc.heads,
                &sc.attn,
                m,
                |p, start, srows| {
                    let x_sub = sc.heads.view(start * qw, &[srows * qw])?;
                    let y_sub = sc.attn.view(start * h, &[srows * h])?;
                    self.proj(ctx, p, sc, &[(&l.o, &y_sub)], &x_sub, srows)
                },
            )?;
        } else {
            self.proj(ctx, &pass, sc, &[(&l.o, &sc.attn)], &sc.heads, m)?;
            pass.memory_barrier()?;
        }

        // 3. FFN sublayer: MoE (overlapped ANE dense GeGLU + GPU routed MoE) or dense.
        let next = self.layers.get(il + 1).map_or(&self.output_norm, |n| &n.attn_norm);
        if let (Some(mw), Some(ms)) = (&l.moe, &sc.moe) {
            let is_mlx_moe =
                mw.gate_up_exps.mlx.is_some() || mw.down_exps.mlx.is_some();
            g4::post_attn_q8x(
                ctx,
                &pass,
                &sc.attn,
                &l.post_attn_norm,
                &sc.x,
                &sc.r,
                [&l.ffn_norm, &mw.pre_ffw_norm_2, &mw.router_w],
                [&sc.n1, &sc.n2, &sc.t],
                m,
                h,
                eps,
                [None, None],
                None,
            )?;
            pass.memory_barrier()?;

            if ane.has_dense_ffn(il) {
                let (p_moe, ffn_state) =
                    ane.kick_dense_ffn(ctx, pass, ring, begin_pass, il, &sc.n1, m)?;
                pass = p_moe;

                self.proj(ctx, &pass, sc, &[(&mw.router, &ms.rlogits)], &sc.t, m)?;
                pass.memory_barrier()?;
                g4::router(
                    ctx,
                    &pass,
                    &ms.rlogits,
                    &mw.down_scale,
                    &ms.sel,
                    &ms.rw,
                    m,
                    cfg.n_expert,
                    cfg.n_expert_used,
                )?;
                pass.memory_barrier()?;
                if let Some(cache) = &self.expert_cache
                    && mw.slot_of.is_some()
                {
                    let link = cache.link();
                    let seq = link.enqueue(il, &ms.sel, m * cfg.n_expert_used);
                    pass.on_abandon(link.canceller(seq));
                    pass.signal_event(&link.routed, seq)?;
                    pass.wait_event(&link.ready, seq)?;
                }
                if is_mlx_moe {
                    ensure!(
                        mw.slot_of.is_none(),
                        "MLX MoE does not support GGUF expert cache slots"
                    );
                    for (r0, nr) in row_chunks(m, sc.verify_rows) {
                        let n2 = sc.n2.view(r0 * h, &[nr * h])?;
                        let sel = ms
                            .sel
                            .view(r0 * cfg.n_expert_used, &[nr * cfg.n_expert_used])?;
                        let rw = ms
                            .rw
                            .view(r0 * cfg.n_expert_used, &[nr * cfg.n_expert_used])?;
                        let m2 = sc.m2.view(r0 * h, &[nr * h])?;
                        g4::moe_gate_up_q8x(
                            ctx,
                            &pass,
                            &mw.gate_up_exps,
                            cfg.ff_expert,
                            &n2,
                            &sel,
                            &ms.emid,
                            nr,
                            cfg.n_expert_used,
                            None,
                        )?;
                        pass.memory_barrier()?;
                        g4::moe_down(
                            ctx,
                            &pass,
                            &mw.down_exps,
                            h,
                            &ms.emid,
                            &sel,
                            &rw,
                            &m2,
                            nr,
                            cfg.n_expert_used,
                        )?;
                        if r0 + nr < m {
                            pass.memory_barrier()?;
                        }
                    }
                } else {
                    let slot_arg = mw.slot_of.as_ref().map(|t| (t, mw.n_slots));
                    g4::moe_grouped_slotted(
                        ctx,
                        &pass,
                        &mw.gate_up_exps,
                        &mw.down_exps,
                        cfg.ff_expert,
                        &sc.n2,
                        &ms.sel,
                        &ms.rw,
                        &sc.m2,
                        &ms.moe_group,
                        slot_arg,
                        m,
                        cfg.n_expert_used,
                        cfg.n_expert,
                    )?;
                }
                let (first_cm, total_m) =
                    ane.unpack_dense_ffn(ctx, &pass, il, &sc.m1, ffn_state)?;
                // Commit the pass carrying `signal_event(routed)` /
                // `wait_event(ready)` before `run_dense_ffn_tail` starts
                // new sub-chunk passes (`on_abandon` disarms on commit).
                if first_cm < total_m {
                    ring.push(pass.commit()?)?;
                    pass = begin_pass(ctx)?;
                    pass = ane.run_dense_ffn_tail(
                        ctx, pass, ring, begin_pass, il, &sc.n1, &sc.m1, first_cm,
                        total_m,
                    )?;
                }
            } else {
                // Fallback for layers whose dense_ffn stayed on GPU.
                self.proj(ctx, &pass, sc, &[(&mw.router, &ms.rlogits)], &sc.t, m)?;
                pass.memory_barrier()?;
                g4::router(
                    ctx,
                    &pass,
                    &ms.rlogits,
                    &mw.down_scale,
                    &ms.sel,
                    &ms.rw,
                    m,
                    cfg.n_expert,
                    cfg.n_expert_used,
                )?;
                let cached_seq = if let Some(cache) = &self.expert_cache
                    && mw.slot_of.is_some()
                {
                    let link = cache.link();
                    let seq = link.enqueue(il, &ms.sel, m * cfg.n_expert_used);
                    pass.on_abandon(link.canceller(seq));
                    pass.signal_event(&link.routed, seq)?;
                    Some((link, seq))
                } else {
                    pass.memory_barrier()?;
                    None
                };
                self.proj(
                    ctx,
                    &pass,
                    sc,
                    &[(&l.gate, &sc.g), (&l.up, &sc.u)],
                    &sc.n1,
                    m,
                )?;
                pass.memory_barrier()?;
                g4::geglu(ctx, &pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
                pass.memory_barrier()?;
                self.proj(ctx, &pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
                if let Some((link, seq)) = cached_seq {
                    pass.wait_event(&link.ready, seq)?;
                }
                if is_mlx_moe {
                    ensure!(
                        mw.slot_of.is_none(),
                        "MLX MoE does not support GGUF expert cache slots"
                    );
                    for (r0, nr) in row_chunks(m, sc.verify_rows) {
                        let n2 = sc.n2.view(r0 * h, &[nr * h])?;
                        let sel = ms
                            .sel
                            .view(r0 * cfg.n_expert_used, &[nr * cfg.n_expert_used])?;
                        let rw = ms
                            .rw
                            .view(r0 * cfg.n_expert_used, &[nr * cfg.n_expert_used])?;
                        let m2 = sc.m2.view(r0 * h, &[nr * h])?;
                        g4::moe_gate_up_q8x(
                            ctx,
                            &pass,
                            &mw.gate_up_exps,
                            cfg.ff_expert,
                            &n2,
                            &sel,
                            &ms.emid,
                            nr,
                            cfg.n_expert_used,
                            None,
                        )?;
                        pass.memory_barrier()?;
                        g4::moe_down(
                            ctx,
                            &pass,
                            &mw.down_exps,
                            h,
                            &ms.emid,
                            &sel,
                            &rw,
                            &m2,
                            nr,
                            cfg.n_expert_used,
                        )?;
                        if r0 + nr < m {
                            pass.memory_barrier()?;
                        }
                    }
                } else {
                    let slot_arg = mw.slot_of.as_ref().map(|t| (t, mw.n_slots));
                    g4::moe_grouped_slotted(
                        ctx,
                        &pass,
                        &mw.gate_up_exps,
                        &mw.down_exps,
                        cfg.ff_expert,
                        &sc.n2,
                        &ms.sel,
                        &ms.rw,
                        &sc.m2,
                        &ms.moe_group,
                        slot_arg,
                        m,
                        cfg.n_expert_used,
                        cfg.n_expert,
                    )?;
                }
                pass.memory_barrier()?;
            }

            g4::ffn_out_q8x(
                ctx,
                &pass,
                &sc.m1,
                &sc.m2,
                [&mw.post_ffw_norm_1, &mw.post_ffw_norm_2, &l.post_ffw_norm],
                &sc.r,
                &l.out_scale,
                &sc.x,
                Some((next, &sc.h)),
                m,
                h,
                eps,
                None,
            )?;
            pass.memory_barrier()?;
            Ok(pass)
        } else {
            g4::post_attn_dense(
                ctx,
                &pass,
                &sc.attn,
                &l.post_attn_norm,
                &sc.x,
                &sc.r,
                &l.ffn_norm,
                &sc.n1,
                m,
                h,
                eps,
            )?;
            pass.memory_barrier()?;
            if ane.has_dense_ffn(il) {
                pass = ane.run_dense_ffn(
                    ctx, pass, ring, begin_pass, il, &sc.n1, &sc.m1, m,
                )?;
            } else {
                self.proj(
                    ctx,
                    &pass,
                    sc,
                    &[(&l.gate, &sc.g), (&l.up, &sc.u)],
                    &sc.n1,
                    m,
                )?;
                pass.memory_barrier()?;
                g4::geglu(ctx, &pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
                pass.memory_barrier()?;
                self.proj(ctx, &pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
                pass.memory_barrier()?;
            }
            if let (Some(ple_l), Some(ple_sc)) = (&l.ple, &sc.ple) {
                g4::ffn_residual(
                    ctx,
                    &pass,
                    &sc.m1,
                    &l.post_ffw_norm,
                    &sc.r,
                    &sc.n2,
                    m,
                    h,
                    eps,
                )?;
                pass.memory_barrier()?;
                self.proj(ctx, &pass, sc, &[(&ple_l.inp_gate, &ple_sc.g)], &sc.n2, m)?;
                pass.memory_barrier()?;
                let ple_il =
                    ple_sc.ple.view(il * m * cfg.ple_dim, &[m * cfg.ple_dim])?;
                g4::ple_gate_mul(ctx, &pass, &ple_sc.g, &ple_il, m * cfg.ple_dim)?;
                pass.memory_barrier()?;
                self.proj(ctx, &pass, sc, &[(&ple_l.proj, &ple_sc.p)], &ple_sc.g, m)?;
                pass.memory_barrier()?;
                g4::ffn_out1(
                    ctx,
                    &pass,
                    &ple_sc.p,
                    &ple_l.post_norm,
                    &sc.n2,
                    &l.out_scale,
                    &sc.x,
                    Some((next, &sc.h)),
                    m,
                    h,
                    eps,
                )?;
                pass.memory_barrier()?;
            } else {
                g4::ffn_out1(
                    ctx,
                    &pass,
                    &sc.m1,
                    &l.post_ffw_norm,
                    &sc.r,
                    &l.out_scale,
                    &sc.x,
                    Some((next, &sc.h)),
                    m,
                    h,
                    eps,
                )?;
                pass.memory_barrier()?;
            }
            Ok(pass)
        }
    }
}
