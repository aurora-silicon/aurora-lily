//! Routing, hidden-state, trunk, and expert-prediction diagnostic logging
//! helpers for [`Qwen4ExpModel`]. Extracted from `model.rs`.

use super::*;

impl Qwen4ExpModel {
    /// Records which experts every position of every MoE layer was routed
    /// to, into `U32 [layers, capacity, top_k]` scratch (measurement: expert
    /// usage skew for weight offloading), from the batched passes (prefill,
    /// verify) and the plain single-token decode step, each position at its
    /// sequence index. The log covers positions below `capacity`; the draft
    /// head's own routing and batched decode across sessions are not logged.
    pub fn enable_expert_log(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        capacity: usize,
    ) -> Result<()> {
        let layers = self.weights.layers.len();
        let top_k = self.config.num_experts_per_tok;
        scratch.expert_log =
            Some(Tensor::zeros(ctx, &[layers, capacity, top_k], DType::U32)?);
        Ok(())
    }

    /// The routing log enabled by [`Self::enable_expert_log`].
    pub fn expert_log<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.expert_log.as_ref()
    }

    /// [`Self::enable_expert_log`] plus the cross-layer prediction log
    /// (measurement: can expert loads be issued a layer or two ahead?).
    /// After each MoE layer `l` the two variants (`EXPERT_PRED_VARIANTS`)
    /// predict layers `l + 1` and `l + 2` through the real router's kernels
    /// (`moe_ffn::route_rows` in the batched passes, `route_decode` in the
    /// decode step) and the real read-in's (`hc_read_rows`, `hc_read_one`),
    /// and log their top `EXPERT_PRED_WIDTH * top_k` with scores at the
    /// layer they predict ([`Self::expert_pred_log`],
    /// [`Self::expert_pred_scores`]). Batched passes may not exceed the
    /// prefill chunk set at this call. Off by default; disabled, no pass
    /// encodes anything for it.
    pub fn enable_expert_prediction(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        capacity: usize,
    ) -> Result<()> {
        self.enable_expert_log(ctx, scratch, capacity)?;
        let cfg = &self.config;
        let layers = self.weights.layers.len();
        let (e, w) = (cfg.num_experts, EXPERT_PRED_WIDTH * cfg.num_experts_per_tok);
        ensure!(w <= e, "a prediction of {w} picks from {e} experts");
        let rows = self.prefill_chunk;
        let shape = [EXPERT_PRED_VARIANTS, EXPERT_PRED_LOOKAHEADS, layers, capacity, w];
        scratch.expert_pred = Some(ExpertPredLog {
            log: Tensor::zeros(ctx, &shape, DType::U32)?,
            scores: Tensor::zeros(ctx, &shape, DType::F32)?,
            rows_logits: Tensor::zeros(ctx, &[rows, e], DType::BF16)?,
            rows_indices: Tensor::zeros(ctx, &[rows, w], DType::U32)?,
            rows_scores: Tensor::zeros(ctx, &[rows, w], DType::F32)?,
            rows_hc: HcScratch::new(ctx, cfg, rows)?,
            logits: Tensor::zeros(ctx, &[e], DType::F32)?,
            indices: Tensor::zeros(ctx, &[w], DType::U32)?,
            picked_scores: Tensor::zeros(ctx, &[w], DType::F32)?,
            hc: HcScratch::new(ctx, cfg, 1)?,
        });
        Ok(())
    }

    /// Records every prefilled position's final hidden state (the LM head's
    /// input: the final hyper-connection read, its norm included) into
    /// `BF16 [capacity, hidden]` scratch, for measurement (the input of a
    /// whole-token expert predictor trained offline): prefill passes then
    /// run the final read over all their rows, where normally only the last
    /// row's feeds the head. Off by default; disabled, no pass encodes
    /// anything for it.
    pub fn enable_hidden_log(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        capacity: usize,
    ) -> Result<()> {
        scratch.hidden_log = Some(Tensor::zeros(
            ctx,
            &[capacity, self.config.hidden_size],
            DType::BF16,
        )?);
        Ok(())
    }

    /// The log enabled by [`Self::enable_hidden_log`].
    pub fn hidden_log<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.hidden_log.as_ref()
    }

    /// Measurement only (no-op unless [`Self::enable_hidden_log`]), after a
    /// prefill chunk's last layer: the final read over its rows into the
    /// chunk's own read scratch (free by then, as in a verify pass; what
    /// follows reads only the streams), copied into the hidden log at
    /// positions `pos..pos + ps.m`. Ends ordered.
    pub(in crate::qwen4exp) fn encode_hidden_log(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        ps: &PrefillScratch,
        pos: usize,
    ) -> Result<()> {
        let Some(log) = &s.hidden_log else { return Ok(()) };
        let (h, m) = (self.config.hidden_size, ps.m);
        let capacity = log.shape()[0];
        ensure!(pos + m <= capacity, "hidden log holds {capacity} positions");
        // Ends with a barrier on the mixed rows.
        self.hc_read_batched(ctx, pass, &self.weights.final_mixer, &ps.hyper, s, ps)?;
        copy_words(
            ctx,
            pass,
            &ps.hc.mixed.view(0, &[m * h])?,
            &log.view(pos * h, &[m * h])?,
        )?;
        pass.level_barrier(&[log])
    }

    /// Records, for measurement (the input and soft targets of an expert
    /// predictor trained offline), every position's read after each layer
    /// in `cuts` and, for `router_width > 0`, every layer's top
    /// `router_width` router picks with their scores ([`TrunkLog`]).
    /// Batched passes only (a prefill, or a verify pass, as the routing log
    /// records them), of at most the prefill chunk set at this call. Off by default; disabled, no pass encodes anything for
    /// it.
    pub fn enable_trunk_log(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        capacity: usize,
        cuts: &[usize],
        router_width: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let (layers, e, h) =
            (self.weights.layers.len(), cfg.num_experts, cfg.hidden_size);
        ensure!(
            cuts.windows(2).all(|w| w[0] < w[1])
                && cuts.iter().all(|&c| c + 1 < layers),
            "cuts {cuts:?}: ascending, each before the last of {layers} layers"
        );
        ensure!(
            router_width <= e.min(ROUTER_MAX_K),
            "a router log of {router_width} picks: at most {} (of {e} experts)",
            ROUTER_MAX_K
        );
        let rows = self.prefill_chunk;
        let w = router_width.max(1);
        let router = if router_width > 0 {
            let shape = [layers, capacity, router_width];
            Some((
                Tensor::zeros(ctx, &shape, DType::U32)?,
                Tensor::zeros(ctx, &shape, DType::F32)?,
            ))
        } else {
            None
        };
        scratch.trunk_log = Some(TrunkLog {
            cuts: cuts.to_vec(),
            capacity,
            reads: if cuts.is_empty() {
                None
            } else {
                Some(Tensor::zeros(ctx, &[cuts.len(), capacity, h], DType::BF16)?)
            },
            router,
            rows_hc: HcScratch::new(ctx, cfg, rows)?,
            rows_logits: Tensor::zeros(ctx, &[rows, e], DType::BF16)?,
            rows_indices: Tensor::zeros(ctx, &[rows, w], DType::U32)?,
            rows_scores: Tensor::zeros(ctx, &[rows, w], DType::F32)?,
        });
        Ok(())
    }

    /// The reads of [`Self::enable_trunk_log`], `BF16 [cuts, capacity,
    /// hidden]`.
    pub fn trunk_reads<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.trunk_log.as_ref().and_then(|t| t.reads.as_ref())
    }

    /// The router picks and scores of [`Self::enable_trunk_log`], `U32` and
    /// `F32 [layers, capacity, w]`.
    pub fn trunk_router<'s>(
        &self,
        scratch: &'s Scratch,
    ) -> Option<(&'s Tensor, &'s Tensor)> {
        scratch.trunk_log.as_ref()?.router.as_ref().map(|(i, s)| (i, s))
    }

    /// Measurement only (no-op unless [`Self::enable_trunk_log`]), after
    /// layer `layer`'s MoE inject in a batched pass of `ps.m` rows at
    /// positions `pos..`: the layer's router over its gate input
    /// (`ps.hc.mixed`, as the routing log reads it) and, at a cut, the next
    /// layer's MoE read-in over the streams, each into the log's own
    /// scratch and copied out. Must come before the next layer overwrites
    /// the gate input; ends ordered.
    pub(in crate::qwen4exp) fn encode_trunk_log(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        ps: &PrefillScratch,
        layer: usize,
        pos: usize,
    ) -> Result<()> {
        let Some(t) = &s.trunk_log else { return Ok(()) };
        let m = ps.m;
        let rows = t.rows_logits.shape()[0];
        ensure!(
            m <= rows,
            "trunk log scratch holds {rows} rows (enable after set_prefill_chunk)"
        );
        let capacity = t.capacity;
        ensure!(pos + m <= capacity, "trunk log holds {capacity} positions");
        if let Some((ids, scores)) = &t.router {
            let dims = moe_dims(&self.config);
            let (e, w) = (dims.num_experts, ids.shape()[2]);
            let picked = t.rows_indices.view(0, &[m, w])?;
            let picked_scores = t.rows_scores.view(0, &[m, w])?;
            route_rows(
                ctx,
                pass,
                &dims,
                &self.weights.layers[layer].ffn.gate,
                &ps.hc.mixed,
                &t.rows_logits.view(0, &[m, e])?,
                &picked,
                &picked_scores,
                &s.dequant,
            )?;
            pass.level_barrier(&[&picked, &picked_scores])?;
            let at = (layer * capacity + pos) * w;
            copy_words(
                ctx,
                pass,
                &picked.view(0, &[m * w])?,
                &ids.view(at, &[m * w])?,
            )?;
            copy_words(
                ctx,
                pass,
                &picked_scores.view(0, &[m * w])?,
                &scores.view(at, &[m * w])?,
            )?;
            pass.level_barrier(&[ids, scores])?;
        }
        if let (Some(c), Some(reads)) =
            (t.cuts.iter().position(|&k| k == layer), &t.reads)
        {
            let h = self.config.hidden_size;
            let out = t.rows_hc.rows(m)?;
            let hc = &self.weights.layers[layer + 1].mlp_hc;
            self.hc_read_rows(ctx, pass, hc, &ps.hyper, &out, m, &s.dequant)?;
            copy_words(
                ctx,
                pass,
                &out.mixed.view(0, &[m * h])?,
                &reads.view((c * capacity + pos) * h, &[m * h])?,
            )?;
            pass.level_barrier(&[reads])?;
        }
        Ok(())
    }

    /// The prediction log enabled by [`Self::enable_expert_prediction`]:
    /// the predicted ids, `U32 [EXPERT_PRED_VARIANTS,
    /// EXPERT_PRED_LOOKAHEADS, layers, capacity, EXPERT_PRED_WIDTH *
    /// top_k]`.
    pub fn expert_pred_log<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.expert_pred.as_ref().map(|p| &p.log)
    }

    /// The router scores of [`Self::expert_pred_log`]'s picks, `F32` of
    /// the same shape.
    pub fn expert_pred_scores<'s>(&self, scratch: &'s Scratch) -> Option<&'s Tensor> {
        scratch.expert_pred.as_ref().map(|p| &p.scores)
    }

    /// Routes `x` (`m` rows at positions `pos..pos + m`) through layer
    /// `target`'s router on the route the layer itself takes for `m` rows
    /// (`decode`: the single-token GEMV, f32 logits; else the chunk's GEMM,
    /// bf16 logits) and logs the picks and their scores at `(variant,
    /// lookahead, target)`. Ends ordered.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn log_prediction(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        pred: &ExpertPredLog,
        (variant, lookahead): (usize, usize),
        target: usize,
        x: &Tensor,
        pos: usize,
        m: usize,
        decode: bool,
    ) -> Result<()> {
        let dims = moe_dims(&self.config);
        let e = dims.num_experts;
        let layers = self.weights.layers.len();
        let (capacity, w) = (pred.log.shape()[3], pred.log.shape()[4]);
        ensure!(pos + m <= capacity, "prediction log holds {capacity} positions");
        let gate = &self.weights.layers[target].ffn.gate;
        let (picked, scores) = if decode {
            route_decode(
                ctx,
                pass,
                &dims,
                gate,
                x,
                &pred.logits,
                &pred.indices,
                &pred.picked_scores,
            )?;
            (pred.indices.view(0, &[w])?, pred.picked_scores.view(0, &[w])?)
        } else {
            let rows = pred.rows_indices.shape()[0];
            ensure!(
                m <= rows,
                "prediction scratch holds {rows} rows (enable after set_prefill_chunk)"
            );
            let picked = pred.rows_indices.view(0, &[m, w])?;
            let scores = pred.rows_scores.view(0, &[m, w])?;
            route_rows(
                ctx,
                pass,
                &dims,
                gate,
                x,
                &pred.rows_logits.view(0, &[m, e])?,
                &picked,
                &scores,
                &s.dequant,
            )?;
            (picked, scores)
        };
        pass.level_barrier(&[&picked, &scores])?;
        let plane = (variant * EXPERT_PRED_LOOKAHEADS + lookahead) * layers + target;
        let at = (plane * capacity + pos) * w;
        copy_words(
            ctx,
            pass,
            &picked.view(0, &[m * w])?,
            &pred.log.view(at, &[m * w])?,
        )?;
        copy_words(
            ctx,
            pass,
            &scores.view(0, &[m * w])?,
            &pred.scores.view(at, &[m * w])?,
        )?;
        // The next prediction's router rewrites the scratch the copies read.
        pass.level_barrier(&[&pred.log, &pred.scores])
    }

    /// Variant B's input: layer `target`'s MoE read-in over the streams
    /// `hyper` (`m` rows) into the prediction's own read scratch, on the
    /// route the real read takes for `m` rows. Returns the mixed view,
    /// ordered.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn prediction_read(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        pred: &ExpertPredLog,
        target: usize,
        hyper: &Tensor,
        m: usize,
        decode: bool,
    ) -> Result<Tensor> {
        let hc = &self.weights.layers[target].mlp_hc;
        if decode {
            self.hc_read_one(ctx, pass, hc, hyper, &pred.hc)?;
            return pred.hc.mixed.view(0, pred.hc.mixed.shape());
        }
        let rows = pred.rows_indices.shape()[0];
        ensure!(
            m <= rows,
            "prediction scratch holds {rows} rows (enable after set_prefill_chunk)"
        );
        let out = pred.rows_hc.rows(m)?;
        self.hc_read_rows(ctx, pass, hc, hyper, &out, m, &s.dequant)?;
        Ok(out.mixed)
    }

    /// Measurement, before layer `layer`'s MoE inject (no-op unless
    /// [`Self::enable_expert_prediction`]): variant B's lookahead-0 check,
    /// the layer's own read-in and router rerun on the streams `hyper` its
    /// real read consumed. Ends ordered.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn encode_read_check(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        layer: usize,
        hyper: &Tensor,
        pos: usize,
        m: usize,
        decode: bool,
    ) -> Result<()> {
        let Some(pred) = &s.expert_pred else { return Ok(()) };
        let x = self.prediction_read(ctx, pass, s, pred, layer, hyper, m, decode)?;
        self.log_prediction(ctx, pass, s, pred, (1, 0), layer, &x, pos, m, decode)
    }

    /// Measurement only (no-op unless [`Self::enable_expert_log`]), after
    /// layer `layer`'s MoE inject: copies the layer's routed ids
    /// (`indices`, `m` rows at positions `pos..pos + m`) into the routing
    /// log; with the prediction log enabled, logs variant A (lookaheads 0
    /// to 2: routers on the layer's gate input `x`) and variant B
    /// (lookaheads 1 and 2: the later layers' read-ins on the streams
    /// `hyper`, then their routers). `decode` selects the single-token
    /// kernels, as the layer itself ran. Must come before the next layer
    /// overwrites `x` and `indices`; ends ordered.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn encode_routing_log(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        layer: usize,
        x: &Tensor,
        hyper: &Tensor,
        indices: &Tensor,
        pos: usize,
        m: usize,
        decode: bool,
    ) -> Result<()> {
        let Some(log) = &s.expert_log else { return Ok(()) };
        let k = self.config.num_experts_per_tok;
        let capacity = log.shape()[1];
        ensure!(pos + m <= capacity, "expert log holds {capacity} positions");
        copy_words(
            ctx,
            pass,
            &indices.view(0, &[m * k])?,
            &log.view((layer * capacity + pos) * k, &[m * k])?,
        )?;
        pass.level_barrier(&[log])?;
        let Some(pred) = &s.expert_pred else { return Ok(()) };
        let layers = self.weights.layers.len();
        for d in 0..EXPERT_PRED_LOOKAHEADS {
            let target = layer + d;
            if target >= layers {
                break;
            }
            self.log_prediction(ctx, pass, s, pred, (0, d), target, x, pos, m, decode)?;
        }
        for d in 1..EXPERT_PRED_LOOKAHEADS {
            let target = layer + d;
            if target >= layers {
                break;
            }
            let read =
                self.prediction_read(ctx, pass, s, pred, target, hyper, m, decode)?;
            self.log_prediction(
                ctx,
                pass,
                s,
                pred,
                (1, d),
                target,
                &read,
                pos,
                m,
                decode,
            )?;
        }
        Ok(())
    }
}
