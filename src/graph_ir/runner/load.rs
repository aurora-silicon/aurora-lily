//! Model loading, GGUF/MLX weight decoding, MTP and DFlash2 attachment,
//! memory fitting, and GDN layout permutation for [`LoadedGraph`].

#[cfg(target_os = "linux")]
use super::forward::find_dense_ffn_qweights;
use super::projection::{linear_uses_gpu_for, qweight_route};
use super::*;

/// Resolves the attention K/V cache format for the generic GraphIR runner
/// (`Qwen3.5/3.6` and wired `lily-graph.json` checkpoints). Activates
/// [`KvFormat::Q4`] when requested via `--kv-cache q4` or `LILY_KV_CACHE=q4`,
/// and keeps [`KvFormat::Bf16`] otherwise so existing default/`q8` baselines
/// stay bit-identical.
fn resolve_generic_kv_format(
    options: &GraphLoadOptions,
    kv_shapes: &[(usize, usize)],
) -> Result<KvFormat> {
    let env_kv = match std::env::var("LILY_KV_CACHE") {
        Ok(v) if !v.trim().is_empty() => Some(v.trim().parse::<KvFormat>()?),
        _ => None,
    };
    let requested = env_kv.unwrap_or(options.kv_format);
    if requested == KvFormat::Q4 {
        for &(kvh, hd) in kv_shapes {
            ensure!(
                hd > 0 && hd <= 256 && hd.is_multiple_of(attention::KV_Q4_GROUP),
                "--kv-cache q4 requires KV head_dim <= 256 divisible by {}, got {hd} (kvh={kvh})",
                attention::KV_Q4_GROUP
            );
        }
        Ok(KvFormat::Q4)
    } else {
        Ok(KvFormat::Bf16)
    }
}

impl GraphLoadOptions {
    fn checkpoints(&self) -> usize {
        self.session_checkpoints.unwrap_or(
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        )
    }
}

#[cfg(target_os = "linux")]
impl GraphLoadOptions {
    fn dense_ane_ceiling(&self, live: Option<u64>) -> Option<u64> {
        // An explicit limit can only reduce the room for optional programs.
        self.memory_limit.into_iter().chain(live).min()
    }

    fn dense_ane_scratch_capacity(&self, context_cap: usize) -> usize {
        // The server sizes split attention scratch for its request limit.
        // Tools have no such bound, and fit_memory probes the whole window.
        if self.memory_limit.is_some() {
            context_cap
        } else {
            self.session_max_seq.unwrap_or(context_cap).min(context_cap)
        }
    }

    fn dense_ane_session(
        &self,
        context_cap: usize,
        room: u64,
        bytes: impl Fn(usize, usize) -> u64,
    ) -> (usize, u64) {
        let floor = 4096.min(context_cap);
        let requested = self.session_max_seq.unwrap_or(floor).clamp(floor, context_cap);
        let checkpoints = self.checkpoints().max(1);
        let reserve = bytes(requested, checkpoints);
        // Without a fitted memory limit, --max-seq bounds requests but
        // allocates no KV on startup. If even GPU-only growth cannot fit,
        // keep the same minimum session as for probes, including growth
        // and checkpoints. Leave the actual server limits unchanged.
        if self.memory_limit.is_none() && requested > floor && reserve > room {
            (floor, bytes(floor, checkpoints))
        } else {
            (requested, reserve)
        }
    }
}

impl LoadedGraph {
    /// Rejects schema fields that require a specialized GraphIR executor and
    /// are not implemented by the generic runner.
    fn ensure_generic_runner_supported(spec: &ModelGraphSpec) -> Result<()> {
        if spec.embeddings.embed_norm_eps.is_some() {
            bail!(
                "embeddings.embed_norm_eps requires a specialized GraphIR executor \
                 and is not supported by the generic runner"
            );
        }
        for (tpl_name, ops) in &spec.layer_templates {
            for op in ops {
                match op {
                    GraphOp::Rope { theta: Some(_), .. } => bail!(
                        "template {tpl_name:?}: rope.theta requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::Rope { freqs_weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: rope.freqs_weight requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::QkNorm { v: Some(_), .. } => bail!(
                        "template {tpl_name:?}: qk_norm.v requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::Scale { weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: scale.weight requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::MoeBlock { gate_up_weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: moe_block.gate_up_weight requires a \
                         specialized GraphIR executor and is not supported by the \
                         generic runner"
                    ),
                    GraphOp::MoeBlock { gelu: true, .. } => bail!(
                        "template {tpl_name:?}: moe_block.gelu requires a specialized \
                         GraphIR executor and is not supported by the generic runner"
                    ),
                    GraphOp::MoeBlock { router_scale_weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: moe_block.router_scale_weight requires a \
                         specialized GraphIR executor and is not supported by the \
                         generic runner"
                    ),
                    GraphOp::MoeBlock { expert_scale_weight: Some(_), .. } => bail!(
                        "template {tpl_name:?}: moe_block.expert_scale_weight requires a \
                         specialized GraphIR executor and is not supported by the \
                         generic runner"
                    ),
                    GraphOp::HyperConnect { .. }
                    | GraphOp::MlaAttention { .. }
                    | GraphOp::KdaBlock { .. }
                    | GraphOp::QsaAttention { .. }
                    | GraphOp::GdpBlock { .. }
                    | GraphOp::DsaAttention { .. }
                    | GraphOp::ShortConv { .. }
                    | GraphOp::AttnResMix { .. }
                    | GraphOp::PerLayerEmbedding { .. } => bail!(
                        "template {tpl_name:?}: op requires a specialized GraphIR \
                         executor and is not yet supported by the generic runner"
                    ),
                    GraphOp::GdnBlock { gate_sigmoid: true, .. }
                    | GraphOp::GqaAttention { rel_pos: true, .. }
                    | GraphOp::GqaAttention { zero_sink: true, .. }
                    | GraphOp::GqaAttention { l2_clip: Some(_), .. }
                    | GraphOp::GqaAttention { log_tau: true, .. }
                    | GraphOp::MoeBlock { situ: true, .. }
                    | GraphOp::MoeBlock { concurrent_shortcut: true, .. }
                    | GraphOp::MoeBlock {
                        routed_scaling_factor: Some(_),
                        sigmoid_router: false,
                        ..
                    }
                    | GraphOp::MoeBlock {
                        relu2: true, sigmoid_router: false, ..
                    }
                    | GraphOp::MoeBlock {
                        relu2: false, sigmoid_router: true, ..
                    } => {
                        bail!(
                            "template {tpl_name:?}: specialized op flag requires a \
                         specialized GraphIR executor and is not yet supported by the \
                         generic runner"
                        )
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Loads all weights described by `spec` from `ckpt` onto `ctx`.
    pub(crate) fn load(
        ctx: &MetalContext,
        ckpt: Checkpoint,
        spec: &ModelGraphSpec,
    ) -> Result<Self> {
        Self::load_inner(ctx, ckpt, spec, &GraphLoadOptions::default(), false)
    }

    /// Loads all weights described by `spec` from `ckpt` onto `ctx` honoring `options`.
    pub(crate) fn load_with_options(
        ctx: &MetalContext,
        ckpt: Checkpoint,
        spec: &ModelGraphSpec,
        options: &GraphLoadOptions,
    ) -> Result<Self> {
        Self::load_inner(ctx, ckpt, spec, options, false)
    }

    /// Optimizes and loads a Qwen3.5/3.6 (or general safetensors/MLX)
    /// checkpoint directory described by `spec` with strict tensor coverage
    /// and optional DFlash2 speculative drafter configuration.
    ///
    /// Note: `AneDenseFfn::maybe_load` currently accepts GGUF checkpoints only,
    /// so `options.enable_ane` is a no-op for safetensors/MLX directories.
    pub(crate) fn load_mlx_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: ModelGraphSpec,
        options: &GraphLoadOptions,
    ) -> Result<Self> {
        let ckpt = Checkpoint::open(dir)?;
        let opt = crate::graph_ir::optimize::optimize_spec(&spec, &ckpt);
        Self::load_inner(ctx, ckpt, &opt, options, true)
    }

    fn load_inner(
        ctx: &MetalContext,
        ckpt: Checkpoint,
        spec: &ModelGraphSpec,
        options: &GraphLoadOptions,
        strict_coverage: bool,
    ) -> Result<Self> {
        Self::ensure_generic_runner_supported(spec)?;
        let skip_refs: Vec<&str> = if strict_coverage {
            spec.skip_prefixes.iter().map(String::as_str).collect()
        } else {
            Vec::new()
        };
        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(std::rc::Rc::new))
            .transpose()?;
        let loader = Loader::new(
            ctx,
            ckpt,
            crate::config::QuantizationConfig { group_size: 64, bits: 4 },
            &skip_refs,
            Box::new(|_| 4),
        )
        .with_inferred_bits()
        .with_lora(lora_set.clone());
        #[cfg(target_os = "linux")]
        let loader = loader.with_native_ext_bits();

        let h = spec.dims.hidden_size;
        let vocab = spec.dims.vocab_size;
        let mut max_dequant_elems = h * h;

        // Load embeddings (BF16 or MLX affine).
        let embed_base = strip_weight_suffix(&spec.embeddings.embed_tokens);
        let embed = if loader
            .checkpoint()
            .meta(&format!("{embed_base}.scales"))
            .is_some()
        {
            match loader.linear(&[embed_base], h)? {
                LinearWeights::Affine(qw) => {
                    ensure!(
                        qw.out_features() == vocab && qw.in_features() == h,
                        "embed_tokens shape [{}, {}] != [{vocab}, {h}]",
                        qw.out_features(),
                        qw.in_features()
                    );
                    EmbedTable::Affine(qw)
                }
                LinearWeights::Gguf(_) => {
                    bail!("unexpected non-affine embed_tokens")
                }
            }
        } else {
            let w_name = format!("{embed_base}.weight");
            let meta = loader
                .checkpoint()
                .meta(&w_name)
                .with_context(|| format!("tensor {w_name} not in checkpoint"))?;
            ensure!(
                matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
                "embed_tokens must be BF16 or F16, got {:?}",
                meta.dtype
            );
            let t = loader.tensor_bf16(&w_name)?;
            ensure!(
                t.shape() == [vocab, h],
                "embed_tokens must have shape [{vocab}, {h}], got {:?}",
                t.shape()
            );
            EmbedTable::Bf16(t)
        };

        let final_norm = load_norm_bf16(ctx, &loader, &spec.embeddings.final_norm)?;

        let lm_head = if let Some(ref head_name) = spec.embeddings.lm_head {
            let base = strip_weight_suffix(head_name);
            let w = load_linear_any(ctx, &loader, &[base], vocab, h)?;
            if !is_plain_bf16_linear(&w) {
                max_dequant_elems = max_dequant_elems.max(vocab.saturating_mul(h));
            }
            Some(w)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(spec.dims.num_layers);
        let mut kv_shapes = Vec::new();
        let mut layer_to_kv: HashMap<usize, usize> = HashMap::new();
        let mut gdn_shapes = Vec::new();
        let mut max_linear_k = h;
        let mut max_fused_out = 1usize;
        let mut max_out_features = 0usize;
        let mut max_nq = spec.dims.num_attention_heads;
        let mut max_hd = spec.dims.head_dim;
        let mut max_decode_splits = attention::sdpa_decode_scratch_splits(
            ctx,
            max_nq.max(1),
            spec.dims.num_key_value_heads.max(1),
            max_hd.max(1),
        );
        let mut gdn_scratch_cfg = GdnScratchCfg::default();
        let mut moe_scratch_cfg = MoeScratchCfg::default();
        let mut has_gdn = false;
        let mut has_moe = false;

        for (layer_idx, tpl_name) in spec.layer_schedule.iter().enumerate() {
            let ops_spec = spec.layer_templates.get(tpl_name).with_context(|| {
                format!("layer {layer_idx}: unknown template {tpl_name:?}")
            })?;
            let mut ops = Vec::with_capacity(ops_spec.len());
            for op in ops_spec {
                let loaded = match op {
                    GraphOp::RmsNorm { input, output, weight, eps, zero_centered } => {
                        let full = expand_layer_template(weight, layer_idx);
                        let w = load_norm_bf16(ctx, &loader, &full)?;
                        LoadedOp::RmsNorm {
                            input: input.clone(),
                            output: output.clone(),
                            weight: w,
                            eps: *eps,
                            w_bias: if *zero_centered { 1.0 } else { 0.0 },
                        }
                    }
                    GraphOp::Linear {
                        input,
                        output,
                        weight,
                        bias,
                        out_features,
                        in_features,
                    } => {
                        let full = expand_layer_template(weight, layer_idx);
                        let base = strip_weight_suffix(&full);
                        max_linear_k = max_linear_k.max(*in_features);
                        max_out_features = max_out_features.max(*out_features);
                        let w = load_linear_any(
                            ctx,
                            &loader,
                            &[base],
                            *out_features,
                            *in_features,
                        )?;
                        if matches!(w, LinearWeights::Affine(_)) {
                            max_dequant_elems =
                                max_dequant_elems.max(out_features * in_features);
                        }
                        let b = if let Some(b_tpl) = bias {
                            let b_full = expand_layer_template(b_tpl, layer_idx);
                            Some(load_norm_bf16(ctx, &loader, &b_full)?)
                        } else {
                            None
                        };
                        LoadedOp::Linear {
                            input: input.clone(),
                            output: output.clone(),
                            weight: w,
                            bias: b,
                        }
                    }
                    GraphOp::FusedLinear { input, outputs, weights, in_features } => {
                        let expanded: Vec<String> = weights
                            .iter()
                            .map(|w| {
                                strip_weight_suffix(&expand_layer_template(
                                    w, layer_idx,
                                ))
                                .to_string()
                            })
                            .collect();
                        let bases: Vec<&str> =
                            expanded.iter().map(String::as_str).collect();
                        let total_out: usize = outputs.iter().map(|(_, n)| *n).sum();
                        max_fused_out = max_fused_out.max(total_out);
                        max_out_features = max_out_features.max(total_out);
                        max_linear_k = max_linear_k.max(*in_features);
                        let w = load_linear_any(
                            ctx,
                            &loader,
                            &bases,
                            total_out,
                            *in_features,
                        )?;
                        if matches!(w, LinearWeights::Affine(_)) {
                            max_dequant_elems =
                                max_dequant_elems.max(total_out * in_features);
                        }
                        LoadedOp::FusedLinear {
                            input: input.clone(),
                            outputs: outputs.clone(),
                            weight: w,
                            total_out,
                        }
                    }
                    GraphOp::Rope {
                        q,
                        k,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        partial_rotary_factor,
                        ..
                    } => {
                        let rot_raw = ((*head_dim as f32) * partial_rotary_factor)
                            .round() as usize;
                        let rot = (rot_raw & !1).clamp(2.min(*head_dim), *head_dim);
                        LoadedOp::Rope {
                            q: q.clone(),
                            k: k.clone(),
                            head_dim: *head_dim,
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            rot,
                        }
                    }
                    GraphOp::QkNorm {
                        q,
                        k,
                        q_weight,
                        k_weight,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        eps,
                        zero_centered,
                        ..
                    } => {
                        let qw = load_norm_bf16(
                            ctx,
                            &loader,
                            &expand_layer_template(q_weight, layer_idx),
                        )?;
                        let kw = load_norm_bf16(
                            ctx,
                            &loader,
                            &expand_layer_template(k_weight, layer_idx),
                        )?;
                        LoadedOp::QkNorm {
                            q: q.clone(),
                            k: k.clone(),
                            q_weight: qw,
                            k_weight: kw,
                            head_dim: *head_dim,
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            eps: *eps,
                            w_bias: if *zero_centered { 1.0 } else { 0.0 },
                        }
                    }
                    GraphOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                        LoadedOp::SplitQGate {
                            input: input.clone(),
                            q: q.clone(),
                            gate: gate.clone(),
                            num_q_heads: *num_q_heads,
                            head_dim: *head_dim,
                        }
                    }
                    GraphOp::GqaAttention {
                        q,
                        k,
                        v,
                        output,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        scale,
                        sliding_window,
                        logit_softcap,
                        gate,
                        kv_source_layer,
                        ..
                    } => {
                        let (kv_index, shared_kv) = if let Some(src) = kv_source_layer {
                            let idx = *layer_to_kv.get(src).with_context(|| {
                                format!(
                                    "layer {layer_idx}: kv_source_layer {src} has no KV cache"
                                )
                            })?;
                            (idx, true)
                        } else {
                            let idx = kv_shapes.len();
                            kv_shapes.push((*num_kv_heads, *head_dim));
                            layer_to_kv.insert(layer_idx, idx);
                            (idx, false)
                        };
                        max_nq = max_nq.max(*num_q_heads);
                        max_hd = max_hd.max(*head_dim);
                        max_decode_splits = max_decode_splits.max(
                            attention::sdpa_decode_scratch_splits(
                                ctx,
                                *num_q_heads,
                                *num_kv_heads,
                                *head_dim,
                            ),
                        );
                        LoadedOp::GqaAttention {
                            kv_index,
                            shared_kv,
                            q: q.clone(),
                            k: k.clone(),
                            v: v.clone(),
                            output: output.clone(),
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            head_dim: *head_dim,
                            scale: scale
                                .unwrap_or_else(|| 1.0 / (*head_dim as f32).sqrt()),
                            sliding_window: *sliding_window,
                            logit_softcap: *logit_softcap,
                            gate: gate.clone(),
                        }
                    }
                    GraphOp::SiluMul { gate, up, output } => LoadedOp::SiluMul {
                        gate: gate.clone(),
                        up: up.clone(),
                        output: output.clone(),
                    },
                    GraphOp::GeluMul { gate, up, output } => LoadedOp::GeluMul {
                        gate: gate.clone(),
                        up: up.clone(),
                        output: output.clone(),
                    },
                    GraphOp::SigmoidMul { input, gate, output } => {
                        LoadedOp::SigmoidMul {
                            input: input.clone(),
                            gate: gate.clone(),
                            output: output.clone(),
                        }
                    }
                    GraphOp::SquaredRelu { input, output, tanh_clamp_scale } => {
                        LoadedOp::SquaredRelu {
                            input: input.clone(),
                            output: output.clone(),
                            tanh_clamp_scale: *tanh_clamp_scale,
                        }
                    }
                    GraphOp::GdnBlock {
                        input,
                        output,
                        qkv_weight,
                        gate_weight,
                        alpha_weight,
                        beta_weight,
                        out_weight,
                        conv_weight,
                        ssm_a,
                        dt_bias,
                        norm_weight,
                        k_heads,
                        v_heads,
                        head_dim,
                        conv_kernel,
                        eps,
                        ssm_a_is_neg_exp,
                        tiled_key_heads,
                        ..
                    } => {
                        let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                        let v_dim = v_heads * head_dim;
                        let gdn_index = gdn_shapes.len();
                        gdn_shapes.push((qkv_dim, *conv_kernel, *v_heads, *head_dim));
                        has_gdn = true;
                        let qkv_f = expand_layer_template(qkv_weight, layer_idx);
                        let gate_f = expand_layer_template(gate_weight, layer_idx);
                        let alpha_f = expand_layer_template(alpha_weight, layer_idx);
                        let beta_f = expand_layer_template(beta_weight, layer_idx);
                        let out_f = expand_layer_template(out_weight, layer_idx);
                        let mut qkv = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&qkv_f)],
                            qkv_dim,
                            h,
                        )?;
                        let mut gate = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&gate_f)],
                            v_dim,
                            h,
                        )?;
                        let mut alpha = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&alpha_f)],
                            *v_heads,
                            h,
                        )?;
                        let mut beta = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&beta_f)],
                            *v_heads,
                            h,
                        )?;
                        let mut out = load_linear_any(
                            ctx,
                            &loader,
                            &[strip_weight_suffix(&out_f)],
                            h,
                            v_dim,
                        )?;
                        for (lw, rows, cols) in [
                            (&qkv, qkv_dim, h),
                            (&gate, v_dim, h),
                            (&alpha, *v_heads, h),
                            (&beta, *v_heads, h),
                            (&out, h, v_dim),
                        ] {
                            if !is_plain_bf16_linear(lw) {
                                max_dequant_elems =
                                    max_dequant_elems.max(rows.saturating_mul(cols));
                            }
                        }
                        max_linear_k = max_linear_k.max(v_dim);
                        max_out_features = max_out_features
                            .max(qkv_dim)
                            .max(v_dim)
                            .max(*v_heads)
                            .max(h);
                        let conv_name = expand_layer_template(conv_weight, layer_idx);
                        let conv_meta =
                            loader.checkpoint().meta(&conv_name).or_else(|| {
                                loader.checkpoint().meta(&format!("{conv_name}.weight"))
                            });
                        let mut conv_is_channel_major = conv_meta.is_some_and(|meta| {
                            let non_one: Vec<usize> = meta
                                .shape
                                .iter()
                                .copied()
                                .filter(|&d| d != 1)
                                .collect();
                            non_one == [qkv_dim, *conv_kernel]
                        });
                        let mut conv_w = load_f32_vec(&loader, &conv_name)?;
                        let mut ssm_a = load_f32_vec(
                            &loader,
                            &expand_layer_template(ssm_a, layer_idx),
                        )?;
                        let mut dt_bias = load_f32_vec(
                            &loader,
                            &expand_layer_template(dt_bias, layer_idx),
                        )?;
                        let norm_w = load_f32_vec(
                            &loader,
                            &expand_layer_template(norm_weight, layer_idx),
                        )?;
                        // Losslessly reorder HF/MLX grouped value heads into
                        // tiled order on load so `qwen36::gdn` handles decode,
                        // WY chunked prefill, odd `v_heads` batching, and
                        // DFlash2 rollback snapshots natively.
                        let mut loaded_tiled_key_heads = *tiled_key_heads;
                        if !loaded_tiled_key_heads
                            && can_permute_gdn_to_tiled(
                                &qkv,
                                &gate,
                                &alpha,
                                &beta,
                                &out,
                                *k_heads,
                                *v_heads,
                                *head_dim,
                                *conv_kernel,
                            )
                        {
                            let kd = k_heads * head_dim;
                            qkv = permute_linear_rows(
                                ctx,
                                qkv,
                                2 * kd,
                                *k_heads,
                                *v_heads,
                                *head_dim,
                            )?;
                            gate = permute_linear_rows(
                                ctx, gate, 0, *k_heads, *v_heads, *head_dim,
                            )?;
                            alpha = permute_linear_rows(
                                ctx, alpha, 0, *k_heads, *v_heads, 1,
                            )?;
                            beta = permute_linear_rows(
                                ctx, beta, 0, *k_heads, *v_heads, 1,
                            )?;
                            out = permute_linear_cols(
                                ctx, out, *k_heads, *v_heads, *head_dim,
                            )?;
                            conv_w = permute_conv_to_tiled(
                                conv_w,
                                &mut conv_is_channel_major,
                                *k_heads,
                                *v_heads,
                                *head_dim,
                                *conv_kernel,
                            )?;
                            if *v_heads != *k_heads {
                                ssm_a = (0..*v_heads)
                                    .map(|t| {
                                        ssm_a[crate::qwen36::mlx::v_head_src(
                                            t, *k_heads, *v_heads,
                                        )]
                                    })
                                    .collect();
                                dt_bias = (0..*v_heads)
                                    .map(|t| {
                                        dt_bias[crate::qwen36::mlx::v_head_src(
                                            t, *k_heads, *v_heads,
                                        )]
                                    })
                                    .collect();
                            }
                            loaded_tiled_key_heads = true;
                        }
                        let gdn = build_loaded_gdn(
                            ctx,
                            qkv,
                            gate,
                            alpha,
                            beta,
                            out,
                            conv_w,
                            conv_is_channel_major,
                            ssm_a,
                            dt_bias,
                            norm_w,
                            *k_heads,
                            *v_heads,
                            *head_dim,
                            *conv_kernel,
                            *eps,
                            *ssm_a_is_neg_exp,
                            loaded_tiled_key_heads,
                        )?;
                        gdn_scratch_cfg.record(&gdn);
                        LoadedOp::GdnBlock {
                            gdn_index,
                            input: input.clone(),
                            output: output.clone(),
                            gdn: Box::new(gdn),
                        }
                    }
                    GraphOp::Add { a, b, output } => LoadedOp::Add {
                        a: a.clone(),
                        b: b.clone(),
                        output: output.clone(),
                    },
                    GraphOp::Scale { input, output, factor, .. } => LoadedOp::Scale {
                        input: input.clone(),
                        output: output.clone(),
                        factor: *factor,
                    },
                    GraphOp::Mamba2Block { .. }
                    | GraphOp::MoeBlock { relu2: true, .. } => {
                        bail!(
                            "layer {layer_idx}: Mamba-2 and ReLU² MoE layers load from GGUF only"
                        )
                    }
                    GraphOp::MoeBlock {
                        input,
                        output,
                        router_weight,
                        gate_weight,
                        up_weight,
                        down_weight,
                        num_experts,
                        top_k,
                        intermediate_size,
                        norm_topk_prob,
                        shared_gate_weight,
                        shared_up_weight,
                        shared_down_weight,
                        shared_expert_gate,
                        ..
                    } => {
                        let r_base = strip_weight_suffix(&expand_layer_template(
                            router_weight,
                            layer_idx,
                        ))
                        .to_string();
                        let g_base = strip_weight_suffix(&expand_layer_template(
                            gate_weight,
                            layer_idx,
                        ))
                        .to_string();
                        let u_base = strip_weight_suffix(&expand_layer_template(
                            up_weight, layer_idx,
                        ))
                        .to_string();
                        let d_base = strip_weight_suffix(&expand_layer_template(
                            down_weight,
                            layer_idx,
                        ))
                        .to_string();
                        let router = if strict_coverage {
                            load_linear_f32_or_affine(
                                ctx,
                                &loader,
                                &r_base,
                                *num_experts,
                                h,
                            )?
                        } else {
                            load_linear_any(ctx, &loader, &[&r_base], *num_experts, h)?
                        };
                        if !is_plain_bf16_linear(&router) {
                            max_dequant_elems =
                                max_dequant_elems.max(num_experts.saturating_mul(h));
                        }
                        max_out_features = max_out_features.max(*num_experts);
                        let expert_gate = load_linear_any(
                            ctx,
                            &loader,
                            &[&g_base],
                            num_experts * intermediate_size,
                            h,
                        )?;
                        let expert_up = load_linear_any(
                            ctx,
                            &loader,
                            &[&u_base],
                            num_experts * intermediate_size,
                            h,
                        )?;
                        let expert_down = load_linear_any(
                            ctx,
                            &loader,
                            &[&d_base],
                            num_experts * h,
                            *intermediate_size,
                        )?;
                        max_linear_k = max_linear_k.max(*intermediate_size);

                        let (shared_gate, shared_up, shared_down) = match (
                            shared_gate_weight,
                            shared_up_weight,
                            shared_down_weight,
                        ) {
                            (Some(sg), Some(su), Some(sd)) => {
                                let sg_f = expand_layer_template(sg, layer_idx);
                                let su_f = expand_layer_template(su, layer_idx);
                                let sd_f = expand_layer_template(sd, layer_idx);
                                let sg_b = strip_weight_suffix(&sg_f);
                                let su_b = strip_weight_suffix(&su_f);
                                let sd_b = strip_weight_suffix(&sd_f);
                                let s_inter = loader
                                    .checkpoint()
                                    .meta(&format!("{sg_b}.weight"))
                                    .map(|m| {
                                        m.shape[..m.shape.len() - 1].iter().product()
                                    })
                                    .unwrap_or(*intermediate_size);
                                let sg_w =
                                    load_linear_any(ctx, &loader, &[sg_b], s_inter, h)?;
                                let su_w =
                                    load_linear_any(ctx, &loader, &[su_b], s_inter, h)?;
                                let sd_w =
                                    load_linear_any(ctx, &loader, &[sd_b], h, s_inter)?;
                                for (lw, rows, cols) in [
                                    (&sg_w, s_inter, h),
                                    (&su_w, s_inter, h),
                                    (&sd_w, h, s_inter),
                                ] {
                                    if !is_plain_bf16_linear(lw) {
                                        max_dequant_elems = max_dequant_elems
                                            .max(rows.saturating_mul(cols));
                                    }
                                }
                                max_linear_k = max_linear_k.max(s_inter);
                                max_out_features = max_out_features.max(s_inter).max(h);
                                (Some(sg_w), Some(su_w), Some(sd_w))
                            }
                            _ => (None, None, None),
                        };
                        let shared_expert_gate = match shared_expert_gate {
                            Some(seg) => {
                                let seg_f = expand_layer_template(seg, layer_idx);
                                let seg_b = strip_weight_suffix(&seg_f);
                                max_out_features = max_out_features.max(1);
                                let w = if strict_coverage {
                                    load_linear_f32_or_affine(
                                        ctx, &loader, seg_b, 1, h,
                                    )?
                                } else {
                                    load_linear_any(ctx, &loader, &[seg_b], 1, h)?
                                };
                                if !is_plain_bf16_linear(&w) {
                                    max_dequant_elems = max_dequant_elems.max(h);
                                }
                                Some(w)
                            }
                            None => None,
                        };

                        let loaded_moe = LoadedMoe {
                            router,
                            expert_gate,
                            expert_up,
                            expert_down,
                            num_experts: *num_experts,
                            top_k: *top_k,
                            intermediate_size: *intermediate_size,
                            norm_topk_prob: *norm_topk_prob,
                            shared_gate,
                            shared_up,
                            shared_down,
                            shared_expert_gate,
                            relu2: false,
                            router_bias: None,
                            routed_scale: 1.0,
                        };
                        has_moe = true;
                        moe_scratch_cfg.record(&loaded_moe, h);
                        LoadedOp::MoeBlock {
                            input: input.clone(),
                            output: output.clone(),
                            moe: Box::new(loaded_moe),
                        }
                    }
                    GraphOp::HyperConnect { .. }
                    | GraphOp::MlaAttention { .. }
                    | GraphOp::KdaBlock { .. }
                    | GraphOp::QsaAttention { .. }
                    | GraphOp::GdpBlock { .. }
                    | GraphOp::DsaAttention { .. }
                    | GraphOp::ShortConv { .. }
                    | GraphOp::AttnResMix { .. }
                    | GraphOp::PerLayerEmbedding { .. } => {
                        bail!(
                            "layer {layer_idx} ({tpl_name}): op requires a specialized \
                             GraphIR executor and is not supported by the generic \
                             safetensors loader"
                        );
                    }
                };
                ops.push(loaded);
            }
            layers.push(LoadedLayer { ops });
        }

        if strict_coverage {
            loader.finish()?;
        }
        let shards: BTreeSet<&Path> = loader
            .checkpoint()
            .names()
            .filter_map(|n| loader.checkpoint().meta(n).map(|m| m.shard()))
            .collect();
        let mut checkpoint_id = if shards.is_empty() {
            compute_checkpoint_id(&spec.name, spec.dims.num_layers as u64, 0)
        } else {
            shards_checkpoint_id(&shards, &spec.name)
        };
        let spec_hash = compute_spec_hash(spec)?;
        let act_slots = collect_act_slots(spec, &layers);
        drop(loader);
        if let Some(ref lora) = lora_set {
            lora.finish()?;
            checkpoint_id = format!("{checkpoint_id};lora={}", lora.identity());
        }
        let cached_states = crate::kernels::state_codec::CachedStates::from_env()?
            .unwrap_or(options.cached_states);
        let constrained_memory = options.memory_limit.is_some();
        let prefill_chunk = choose_prefill_chunk(
            ctx,
            spec.dims.max_position_embeddings,
            constrained_memory,
        );
        let context_cap = spec.dims.max_position_embeddings.min(attention::MAX_SEQ);
        let kv_format = resolve_generic_kv_format(options, &kv_shapes)?;
        let mut graph = Self {
            spec: spec.clone(),
            checkpoint_id,
            spec_hash,
            embed,
            final_norm,
            lm_head,
            layers,
            kv_shapes,
            gdn_shapes,
            max_nq,
            max_hd,
            max_decode_splits,
            max_dequant_elems,
            max_linear_k,
            max_fused_out,
            max_out_features,
            prefill_chunk,
            act_slots,
            gdn_scratch_cfg: has_gdn.then_some(gdn_scratch_cfg),
            moe_scratch_cfg: has_moe.then_some(moe_scratch_cfg),
            dflash2: None,
            mtp: None,
            draft_head: None,
            draft_narrow: false,
            draft_min_prob: DRAFT_MIN_PROB,
            draft_depth: 0,
            verify_max_drafts: 0,
            memory_limit: options.memory_limit,
            acquire_reserve: None,
            context_cap,
            cached_states,
            kv_format,
            #[cfg(target_os = "linux")]
            ane_ffn: None,
            #[cfg(target_os = "linux")]
            ane_gpu_ffn: Vec::new(),
            #[cfg(target_os = "linux")]
            ane_attn_norms: Vec::new(),
        };
        graph.attach_dflash2(ctx, h, vocab, options)?;
        graph.plan_drafts(ctx, options);
        graph.fit_memory(ctx, &spec.arch_family, options)?;
        Ok(graph)
    }

    fn attach_dflash2(
        &mut self,
        ctx: &MetalContext,
        h: usize,
        vocab: usize,
        options: &GraphLoadOptions,
    ) -> Result<()> {
        let requested_drafts = if options.mtp_drafts > 0 {
            options.mtp_drafts
        } else {
            options.draft_depth
        };
        let max_spec_rows = self.max_spec_verify_rows(ctx);
        let max_spec_drafts = max_spec_rows.saturating_sub(1);
        let dflash2_dir = if requested_drafts > 0 && max_spec_drafts > 0 {
            options.dflash2.clone().or_else(crate::dflash2::dflash2_dir_from_env)
        } else {
            if requested_drafts > 0
                && (options.dflash2.is_some()
                    || crate::dflash2::dflash2_dir_from_env().is_some())
            {
                eprintln!(
                    "graph_ir: disabling DFlash2 (GDN rollback requires tiled GPU GDN layers)"
                );
            }
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }
        let dflash2 = if let Some(df_dir) = &dflash2_dir {
            let target_info = crate::dflash2::DFlash2TargetInfo {
                hidden_size: h,
                vocab_size: vocab,
                valid_vocab_size: vocab,
                num_hidden_layers: self.spec.dims.num_layers,
                allow_final_norm_tap: false,
            };
            let pack = crate::dflash2::resolve_dflash2_pack(
                options.memory_limit.is_some() && !ctx.matrix_units(),
            );
            let df = crate::dflash2::DFlash2Weights::load_with_pack(
                ctx,
                df_dir,
                target_info,
                pack,
            )?;
            let kind = if df.config.is_v2 { "dflash2" } else { "dflash" };
            eprintln!(
                "graph_ir {kind}: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            Some(Box::new(df))
        } else {
            None
        };
        self.dflash2 = dflash2;
        Ok(())
    }

    fn plan_drafts(&mut self, ctx: &MetalContext, options: &GraphLoadOptions) {
        let requested_drafts = if options.mtp_drafts > 0 {
            options.mtp_drafts
        } else {
            options.draft_depth
        };
        let max_spec_rows = self.max_spec_verify_rows(ctx);
        let max_spec_drafts = max_spec_rows.saturating_sub(1);
        let wide_ok = crate::engine::calibration::wide_verify_ok(
            self.memory_limit,
            ctx.recommended_working_set() as u64,
        );
        let (draft_depth, verify_max_drafts) = if let Some(df) = &self.dflash2 {
            let depth = if max_spec_drafts == 0 {
                0
            } else {
                requested_drafts.clamp(
                    1,
                    df.config.max_drafts().min(WIDE_MAX_DRAFTS).min(max_spec_drafts),
                )
            };
            let vmax = max_spec_drafts.min(if wide_ok {
                WIDE_MAX_DRAFTS.max(depth)
            } else {
                depth
            });
            (depth, vmax)
        } else if self.mtp.is_some() {
            let (depth, vmax) = plan_draft_limits(
                true,
                requested_drafts,
                self.memory_limit,
                ctx.recommended_working_set() as u64,
            );
            (depth.min(max_spec_drafts), vmax.min(max_spec_drafts))
        } else {
            (
                0,
                max_spec_drafts.min(if wide_ok {
                    WIDE_MAX_DRAFTS
                } else {
                    MTP_MAX_DRAFTS
                }),
            )
        };
        self.draft_depth = draft_depth;
        self.verify_max_drafts = verify_max_drafts;
    }

    #[cfg(target_os = "linux")]
    fn dense_ane_budget(
        &mut self,
        chunk_m: usize,
        ctx: &MetalContext,
        options: &GraphLoadOptions,
        limit: Option<u64>,
    ) -> Result<Option<u64>> {
        let Some(limit) = limit else { return Ok(None) };
        // A successful offload caps the GPU chunk before scratch allocation.
        // Restore the uncapped setting even if the probe fails and we fall back.
        let gpu_chunk = self.prefill_chunk;
        self.prefill_chunk = gpu_chunk.min(chunk_m.max(1));
        // Probe the same scratch as the engine, including sampler, batch logits
        // and draft buffers. The ANE-specific tensors are charged separately.
        let capacity = options.dense_ane_scratch_capacity(self.context_cap);
        let before = ctx.current_allocated();
        let scratch =
            crate::experts::expert_cache::plan::scratch_bytes(ctx, before, || {
                crate::graph_ir::engine::GenericGraphScratch::new(
                    ctx, self, capacity, true,
                )
            });
        self.prefill_chunk = gpu_chunk;
        let room = limit.saturating_sub(before as u64).saturating_sub(scratch?);
        let (context, session) =
            options.dense_ane_session(self.context_cap, room, |tokens, checkpoints| {
                self.rotation_reserve(tokens, checkpoints)
                    .map(|n| n as u64)
                    .unwrap_or_else(|| {
                        self.session_bytes_for(capacity_cap(tokens), checkpoints)
                    })
            });
        let budget = room.saturating_sub(session);
        eprintln!(
            "ane_ffn: dense prefill budget {} MiB after weights, scratch and one {context}-token session",
            budget >> 20
        );
        Ok(Some(budget))
    }

    fn fit_memory(
        &mut self,
        ctx: &MetalContext,
        arch: &str,
        options: &GraphLoadOptions,
    ) -> Result<()> {
        if let Some(limit) = self.memory_limit {
            let before = ctx.current_allocated();
            let probe_exec = ExecScratch::new(ctx, self, self.context_cap)?;
            let probe_spec = GraphSpecScratch::new(ctx, self)?;
            let scratch = ctx.current_allocated().saturating_sub(before);
            drop(probe_spec);
            drop(probe_exec);
            let ane = self.ane_non_vulkan_bytes();
            let allocated = before + scratch + ane;
            let checkpoints = options.checkpoints();
            let context = self.fit_context(limit, allocated as u64, checkpoints)?;
            let ane_note = if ane > 0 {
                format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
            } else {
                String::new()
            };
            eprintln!(
                "{arch}: --memory-limit-gb {:.1} ({:.1} GB) leaves {:.2} GB after {:.1} GB of weights and \
                 scratch{ane_note}: contexts of up to {context} tokens (one session of {:.2} GB with \
                 {checkpoints} snapshots); --max-seq is capped there",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                limit.saturating_sub(allocated as u64) as f64 / 1e9,
                allocated as f64 / 1e9,
                self.session_bytes_for(capacity_cap(context), checkpoints) as f64 / 1e9,
            );
        }
        Ok(())
    }

    /// Discovers the companion `mtp-*.gguf` file for a `qwen35`/`qwen35moe`
    /// model at `path`: honors `LILY_QWEN36_MTP`, inline `blk.<n_layer>.nextn.eh_proj.weight`,
    /// or the first sorted `mtp-*.gguf` in `path.parent()` with matching
    /// architecture and embedding width.
    pub(crate) fn find_mtp(
        &self,
        gguf: &Gguf,
        path: &Path,
        qcfg: &crate::qwen36::config::Config,
    ) -> Result<Option<std::path::PathBuf>> {
        if let Some(p) = std::env::var_os("LILY_QWEN36_MTP") {
            return Ok(Some(p.into()));
        }
        if gguf.tensor(&format!("blk.{}.nextn.eh_proj.weight", qcfg.n_layer)).is_some()
        {
            return Ok(Some(path.to_path_buf()));
        }
        let Some(dir) = path.parent() else { return Ok(None) };
        let mut found = Vec::new();
        for e in std::fs::read_dir(dir)? {
            let p = e?.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !(name.starts_with("mtp-") && name.ends_with(".gguf")) {
                continue;
            }
            let g = Gguf::open(&p)?;
            let arch = qcfg.arch;
            if g.architecture()? == arch
                && g.u64(&format!("{arch}.embedding_length"))? as usize == qcfg.hidden
            {
                found.push(p);
            }
        }
        found.sort();
        Ok(found.into_iter().next())
    }

    /// Maps the companion MTP block (`blk.<n_layer>`) of `path` and updates
    /// graph scratch caps, activation slots, and optional compact Q4_0 draft head.
    pub(crate) fn load_mtp(
        &mut self,
        ctx: &MetalContext,
        path: &Path,
        qcfg: &crate::qwen36::config::Config,
    ) -> Result<()> {
        let generation = crate::engine::checkpoint::file_generation(path)?;
        let g = Gguf::open(path)?;
        let arch = qcfg.arch;
        ensure!(g.architecture()? == arch, "{} is not a {arch} GGUF", path.display());
        ensure!(
            g.u64(&format!("{arch}.nextn_predict_layers"))? == 1,
            "{} has no single MTP layer",
            path.display()
        );
        let il = qcfg.n_layer;
        validate_mtp_gguf(&g, qcfg, il)?;
        let prefix = format!("blk.{il}.");
        let mapped = gguf::Mapped::map_only(ctx, &g, |t| t.name.starts_with(&prefix))?;
        let n = |s: &str| format!("blk.{il}.{s}");
        let nextn = |s: &str| format!("blk.{il}.nextn.{s}.weight");
        let h = qcfg.hidden;
        let q_heads = qcfg.n_head;
        let kv_heads = qcfg.n_head_kv;
        let head_dim = qcfg.head_dim;
        let q_gate = qcfg.q_gate();
        let kv_w = qcfg.kv_width();
        let q_w = q_heads * head_dim;
        let eps = qcfg.rms_eps;
        let rope_dim = (qcfg.rope_dim & !1).clamp(2.min(head_dim), head_dim);
        let rope_theta = qcfg.rope_theta;

        let attn_norm = load_gguf_norm_bf16(ctx, &g, &n("attn_norm.weight"))?;
        let post_norm = load_gguf_norm_bf16(ctx, &g, &n("post_attention_norm.weight"))?;
        let q_norm = load_gguf_norm_bf16(ctx, &g, &n("attn_q_norm.weight"))?;
        let k_norm = load_gguf_norm_bf16(ctx, &g, &n("attn_k_norm.weight"))?;
        let head_norm = load_gguf_norm_bf16(ctx, &g, &nextn("shared_head_norm"))?;
        let enorm = mapped.f32(&nextn("enorm"))?;
        let hnorm = mapped.f32(&nextn("hnorm"))?;
        let eh_proj_q = load_gguf_qweight(&g, &mapped, &nextn("eh_proj"), h, 2 * h)?;
        let attn_q = load_gguf_qweight(&g, &mapped, &n("attn_q.weight"), q_gate, h)?;
        let attn_k = load_gguf_qweight(&g, &mapped, &n("attn_k.weight"), kv_w, h)?;
        let attn_v = load_gguf_qweight(&g, &mapped, &n("attn_v.weight"), kv_w, h)?;
        let attn_o = load_gguf_qweight(&g, &mapped, &n("attn_output.weight"), h, q_w)?;

        self.max_linear_k = self.max_linear_k.max(2 * h).max(q_w);
        self.max_out_features = self.max_out_features.max(q_gate).max(kv_w).max(h);
        self.max_dequant_elems = self
            .max_dequant_elems
            .max(h * 2 * h)
            .max(q_gate * h)
            .max(kv_w * h)
            .max(h * q_w);
        self.max_nq = self.max_nq.max(q_heads);
        self.max_hd = self.max_hd.max(head_dim);
        self.max_decode_splits = self.max_decode_splits.max(
            attention::sdpa_decode_scratch_splits(ctx, q_heads, kv_heads, head_dim),
        );

        let kv_weight = LinearWeights::Gguf(GgufLinear {
            parts: vec![attn_k.clone(), attn_v.clone()],
        });
        let qkv_out = q_gate + 2 * kv_w;
        self.max_fused_out = self.max_fused_out.max(qkv_out);

        let mut ops = vec![
            LoadedOp::RmsNorm {
                input: "mtp_x".into(),
                output: "mtp_xn".into(),
                weight: attn_norm.clone(),
                eps,
                w_bias: 0.0,
            },
            LoadedOp::FusedLinear {
                input: "mtp_xn".into(),
                outputs: vec![
                    ("mtp_qg".into(), q_gate),
                    ("mtp_k".into(), kv_w),
                    ("mtp_v".into(), kv_w),
                ],
                weight: LinearWeights::Gguf(GgufLinear {
                    parts: vec![attn_q, attn_k, attn_v],
                }),
                total_out: qkv_out,
            },
            LoadedOp::SplitQGate {
                input: "mtp_qg".into(),
                q: "mtp_q".into(),
                gate: "mtp_gate".into(),
                num_q_heads: q_heads,
                head_dim,
            },
            LoadedOp::QkNorm {
                q: "mtp_q".into(),
                k: "mtp_k".into(),
                q_weight: q_norm,
                k_weight: k_norm.clone(),
                head_dim,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                eps,
                w_bias: 0.0,
            },
            LoadedOp::Rope {
                q: "mtp_q".into(),
                k: "mtp_k".into(),
                head_dim,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                rot: rope_dim,
            },
            LoadedOp::GqaAttention {
                kv_index: 0,
                shared_kv: false,
                q: "mtp_q".into(),
                k: "mtp_k".into(),
                v: "mtp_v".into(),
                output: "mtp_attn".into(),
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim,
                scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                logit_softcap: None,
                gate: Some("mtp_gate".into()),
            },
            LoadedOp::Linear {
                input: "mtp_attn".into(),
                output: "mtp_ao".into(),
                weight: LinearWeights::Gguf(GgufLinear { parts: vec![attn_o] }),
                bias: None,
            },
            LoadedOp::Add {
                a: "mtp_x".into(),
                b: "mtp_ao".into(),
                output: "mtp_x".into(),
            },
            LoadedOp::RmsNorm {
                input: "mtp_x".into(),
                output: "mtp_fn".into(),
                weight: post_norm,
                eps,
                w_bias: 0.0,
            },
        ];

        if qcfg.is_moe() {
            let e = qcfg.n_expert;
            let k = qcfg.n_expert_used;
            let inter = qcfg.ff_expert;
            let s_inter = qcfg.ff_shared;
            let router = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_gate_inp.weight"),
                    e,
                    h,
                )?],
            });
            let expert_gate = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_gate_exps.weight"),
                    e * inter,
                    h,
                )?],
            });
            let expert_up = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_up_exps.weight"),
                    e * inter,
                    h,
                )?],
            });
            let expert_down = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_down_exps.weight"),
                    e * h,
                    inter,
                )?],
            });
            let shared_gate = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_gate_shexp.weight"),
                    s_inter,
                    h,
                )?],
            });
            let shared_up = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_up_shexp.weight"),
                    s_inter,
                    h,
                )?],
            });
            let shared_down = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_down_shexp.weight"),
                    h,
                    s_inter,
                )?],
            });
            let shared_expert_gate = LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(
                    &g,
                    &mapped,
                    &n("ffn_gate_inp_shexp.weight"),
                    1,
                    h,
                )?],
            });
            self.max_linear_k = self.max_linear_k.max(inter).max(s_inter);
            self.max_out_features = self.max_out_features.max(e).max(s_inter);
            self.max_dequant_elems =
                self.max_dequant_elems.max(e * h).max(s_inter * h).max(h * s_inter);
            let loaded_moe = LoadedMoe {
                router,
                expert_gate,
                expert_up,
                expert_down,
                num_experts: e,
                top_k: k,
                intermediate_size: inter,
                norm_topk_prob: true,
                shared_gate: Some(shared_gate),
                shared_up: Some(shared_up),
                shared_down: Some(shared_down),
                shared_expert_gate: Some(shared_expert_gate),
                relu2: false,
                router_bias: None,
                routed_scale: 1.0,
            };
            self.moe_scratch_cfg
                .get_or_insert_with(MoeScratchCfg::default)
                .record(&loaded_moe, h);
            ops.push(LoadedOp::MoeBlock {
                input: "mtp_fn".into(),
                output: "mtp_fo".into(),
                moe: Box::new(loaded_moe),
            });
        } else {
            let inter = qcfg.ff_dense;
            let fg = load_gguf_qweight(&g, &mapped, &n("ffn_gate.weight"), inter, h)?;
            let fu = load_gguf_qweight(&g, &mapped, &n("ffn_up.weight"), inter, h)?;
            let fd = load_gguf_qweight(&g, &mapped, &n("ffn_down.weight"), h, inter)?;
            self.max_linear_k = self.max_linear_k.max(inter);
            self.max_out_features = self.max_out_features.max(inter);
            self.max_dequant_elems =
                self.max_dequant_elems.max(inter * h).max(h * inter);
            let gate_up_out = 2 * inter;
            self.max_fused_out = self.max_fused_out.max(gate_up_out);
            ops.extend([
                LoadedOp::FusedLinear {
                    input: "mtp_fn".into(),
                    outputs: vec![("mtp_fg".into(), inter), ("mtp_fu".into(), inter)],
                    weight: LinearWeights::Gguf(GgufLinear { parts: vec![fg, fu] }),
                    total_out: gate_up_out,
                },
                LoadedOp::SiluMul {
                    gate: "mtp_fg".into(),
                    up: "mtp_fu".into(),
                    output: "mtp_fa".into(),
                },
                LoadedOp::Linear {
                    input: "mtp_fa".into(),
                    output: "mtp_fo".into(),
                    weight: LinearWeights::Gguf(GgufLinear { parts: vec![fd] }),
                    bias: None,
                },
            ]);
        }
        ops.push(LoadedOp::Add {
            a: "mtp_x".into(),
            b: "mtp_fo".into(),
            output: "mtp_x".into(),
        });

        let mtp_layer = LoadedLayer { ops };
        add_mtp_slots(&mut self.act_slots, collect_layer_act_slots(h, &mtp_layer));

        let checkpoint_id =
            crate::engine::checkpoint::checkpoint_identity(&g, &generation)?;
        self.mtp = Some(Box::new(MtpW {
            layer: mtp_layer,
            attn_norm,
            kv_weight,
            norm: MtpNorm::Qwen { k_norm },
            eh_proj: LinearWeights::Gguf(GgufLinear { parts: vec![eh_proj_q] }),
            enorm,
            hnorm,
            head_norm,
            kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps: eps,
            mapped,
            checkpoint_id,
        }));
        self.draft_narrow = self.spec.dims.vocab_size
            == crate::engine::draft_vocab::QWEN38_VOCAB
            && crate::engine::draft_vocab::narrow_head_env();
        if std::env::var_os("LILY_NO_DRAFT_HEAD").is_none_or(|v| v == "0")
            && let Some(w) = self.lm_head_qweight()
            && w.ty == GgmlType::Q8_0
            && w.rows >= 65536
        {
            // Best-effort compact Q4_0 draft head (halves MTP LM-head DRAM
            // traffic on large vocabularies; falls back to the exact LM head
            // if tight on GPU memory).
            let _ = self.build_draft_head(ctx);
        }
        Ok(())
    }

    /// Returns the single GGUF `QWeight` backing `lm_head` (or the tied GGUF
    /// embedding table when `lm_head` is absent).
    pub(super) fn lm_head_qweight(&self) -> Option<&QWeight> {
        match &self.lm_head {
            Some(LinearWeights::Gguf(gw)) if gw.parts.len() == 1 => gw.parts.first(),
            Some(_) => None,
            None => match &self.embed {
                EmbedTable::Gguf(q) => Some(q),
                _ => None,
            },
        }
    }

    /// Requantizes a Q8_0 output head to Q4_0 for MTP draft proposals only.
    /// Verification always runs against the exact LM head, so emitted tokens
    /// are unchanged.
    pub(crate) fn build_draft_head(&mut self, ctx: &MetalContext) -> Result<()> {
        let Some(w) = self.lm_head_qweight() else {
            return Ok(());
        };
        if w.ty != GgmlType::Q8_0 || !w.cols.is_multiple_of(32) {
            return Ok(());
        }
        let src = w.t.contents();
        let blocks = w.rows * w.cols / 32;
        ensure!(src.len() >= blocks * 34, "Q8_0 head of {} bytes", src.len());
        let mut dst = vec![0u8; blocks * 18];
        let threads =
            std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let per = blocks.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, out) in dst.chunks_mut(per * 18).enumerate() {
                let src = &src[t * per * 34..];
                scope.spawn(move || {
                    for (b, o) in out.chunks_mut(18).enumerate() {
                        q8_0_to_q4_0(&src[b * 34..b * 34 + 34], o);
                    }
                });
            }
        });
        self.draft_head =
            Some(QWeight::from_bytes(ctx, &dst, GgmlType::Q4_0, w.cols, w.rows)?);
        Ok(())
    }

    /// Loads all weights described by `spec` directly from a GGUF file onto `ctx`,
    /// zero-copy mapping quantized weight tensors via [`gguf::Mapped`].
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
    ) -> Result<Self> {
        Self::load_gguf_inner(ctx, gguf, spec, &GraphLoadOptions::default())
    }

    fn load_gguf_inner(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        options: &GraphLoadOptions,
    ) -> Result<Self> {
        Self::ensure_generic_runner_supported(spec)?;
        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(std::rc::Rc::new))
            .transpose()?;
        // Mapping can pin the weights. Snapshot available RAM first, without
        // turning a ceiling on optional offload into a global memory limit.
        #[cfg(target_os = "linux")]
        let dense_ane = options.enable_ane
            && options.lora.is_none()
            && spec.arch_family == "qwen35"
            && !ctx.matrix_units();
        #[cfg(target_os = "linux")]
        let ane_limit = if dense_ane {
            use crate::engine::memory::{
                aurora_gpu_budget, available_memory, gguf_memory_ceiling,
                physical_memory,
            };
            options.dense_ane_ceiling(gguf_memory_ceiling(
                physical_memory(),
                available_memory(),
                ctx.recommended_working_set() as u64,
                aurora_gpu_budget(ctx),
                false,
            ))
        } else {
            None
        };
        let draft_prefix = format!("blk.{}.", spec.dims.num_layers);
        let nt_ops = if spec.arch_family == crate::nemotron_h::ARCH
            && gguf.get("nemo_speech.speech_model").is_some()
            && options.mtp_drafts > 0
            && options.transcribe_mtp
        {
            ensure!(
                options.mtp_drafts == 1
                    && options.dflash2.is_none()
                    && crate::dflash2::dflash2_dir_from_env().is_none()
                    && options.lora.is_none(),
                "Transcribe MTP supports one native draft without DFlash2 or LoRA"
            );
            let cfg = crate::nemotron_h::Config::from_gguf(gguf)?;
            ensure!(
                cfg.n_mtp == 1
                    && cfg.n_layer == spec.dims.num_layers
                    && cfg.hidden == spec.dims.hidden_size
                    && cfg.n_head_kv == spec.dims.num_key_value_heads
                    && cfg.head_dim == spec.dims.head_dim
                    && cfg.n_head == spec.dims.num_attention_heads,
                "Transcribe MTP requires a matching native single-block head"
            );
            Some(nemotron_mtp_ops(&cfg)?)
        } else {
            None
        };
        let mapped = gguf::Mapped::map_only(ctx, gguf, |t| {
            nt_ops.is_some() || !t.name.starts_with(&draft_prefix)
        })?
        .with_lora(lora_set.clone());
        let h = spec.dims.hidden_size;
        let vocab = spec.dims.vocab_size;
        let mut max_dequant_elems = h * h;

        let embed_q =
            load_gguf_qweight(gguf, &mapped, &spec.embeddings.embed_tokens, vocab, h)?;
        let embed = EmbedTable::Gguf(embed_q);
        let final_norm = load_gguf_norm_bf16(ctx, gguf, &spec.embeddings.final_norm)?;
        let lm_head = match &spec.embeddings.lm_head {
            Some(name) => Some(LinearWeights::Gguf(GgufLinear {
                parts: vec![load_gguf_qweight(gguf, &mapped, name, vocab, h)?],
            })),
            None => None,
        };

        let mut layers = Vec::with_capacity(spec.dims.num_layers);
        let mut kv_shapes = Vec::new();
        let mut layer_to_kv: HashMap<usize, usize> = HashMap::new();
        let mut gdn_shapes = Vec::new();
        let mut max_linear_k = h;
        let mut max_fused_out = 1usize;
        let mut max_out_features = 0usize;
        let mut max_nq = spec.dims.num_attention_heads;
        let mut max_hd = spec.dims.head_dim;
        let mut max_decode_splits = attention::sdpa_decode_scratch_splits(
            ctx,
            max_nq.max(1),
            spec.dims.num_key_value_heads.max(1),
            max_hd.max(1),
        );
        let mut gdn_scratch_cfg = GdnScratchCfg::default();
        let mut moe_scratch_cfg = MoeScratchCfg::default();
        let mut has_gdn = false;
        let mut has_moe = false;

        // Load the optional NoPE + ReLU² block through the exact same GGUF
        // paths and scratch planning as the trunk. Detach it before computing
        // the target's activation slots and state layout.
        let schedule = spec
            .layer_schedule
            .iter()
            .map(String::as_str)
            .chain(nt_ops.iter().map(|_| "nextn"));
        for (layer_idx, tpl_name) in schedule.enumerate() {
            let ops_spec = if layer_idx == spec.layer_schedule.len() {
                nt_ops.as_ref().context("missing Transcribe MTP ops")?
            } else {
                spec.layer_templates.get(tpl_name).with_context(|| {
                    format!("layer {layer_idx}: unknown template {tpl_name:?}")
                })?
            };
            let mut ops = Vec::with_capacity(ops_spec.len());
            for op in ops_spec {
                let loaded = match op {
                    GraphOp::RmsNorm { input, output, weight, eps, zero_centered } => {
                        let w = load_gguf_norm_bf16(
                            ctx,
                            gguf,
                            &expand_layer_template(weight, layer_idx),
                        )?;
                        LoadedOp::RmsNorm {
                            input: input.clone(),
                            output: output.clone(),
                            weight: w,
                            eps: *eps,
                            w_bias: if *zero_centered { 1.0 } else { 0.0 },
                        }
                    }
                    GraphOp::Linear {
                        input,
                        output,
                        weight,
                        bias,
                        out_features,
                        in_features,
                    } => {
                        let q = load_gguf_qweight(
                            gguf,
                            &mapped,
                            &expand_layer_template(weight, layer_idx),
                            *out_features,
                            *in_features,
                        )?;
                        max_linear_k = max_linear_k.max(*in_features);
                        max_out_features = max_out_features.max(*out_features);
                        max_dequant_elems =
                            max_dequant_elems.max(out_features * in_features);
                        let b = if let Some(b_tpl) = bias {
                            Some(load_gguf_norm_bf16(
                                ctx,
                                gguf,
                                &expand_layer_template(b_tpl, layer_idx),
                            )?)
                        } else {
                            None
                        };
                        LoadedOp::Linear {
                            input: input.clone(),
                            output: output.clone(),
                            weight: LinearWeights::Gguf(GgufLinear { parts: vec![q] }),
                            bias: b,
                        }
                    }
                    GraphOp::FusedLinear { input, outputs, weights, in_features } => {
                        ensure!(
                            outputs.len() == weights.len() && !outputs.is_empty(),
                            "layer {layer_idx}: fused_linear must have equal non-empty outputs and weights"
                        );
                        let total_out: usize = outputs.iter().map(|(_, n)| *n).sum();
                        max_fused_out = max_fused_out.max(total_out);
                        max_out_features = max_out_features.max(total_out);
                        max_linear_k = max_linear_k.max(*in_features);
                        let mut parts = Vec::with_capacity(weights.len());
                        for ((_, out_f), w) in outputs.iter().zip(weights.iter()) {
                            max_dequant_elems =
                                max_dequant_elems.max(out_f * in_features);
                            parts.push(load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(w, layer_idx),
                                *out_f,
                                *in_features,
                            )?);
                        }
                        ensure!(
                            parts.len() == outputs.len(),
                            "layer {layer_idx}: fused_linear loaded {} parts for {} outputs",
                            parts.len(),
                            outputs.len()
                        );
                        LoadedOp::FusedLinear {
                            input: input.clone(),
                            outputs: outputs.clone(),
                            weight: LinearWeights::Gguf(GgufLinear { parts }),
                            total_out,
                        }
                    }
                    GraphOp::Rope {
                        q,
                        k,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        partial_rotary_factor,
                        ..
                    } => {
                        let rot_raw = ((*head_dim as f32) * partial_rotary_factor)
                            .round() as usize;
                        let rot = (rot_raw & !1).clamp(2.min(*head_dim), *head_dim);
                        LoadedOp::Rope {
                            q: q.clone(),
                            k: k.clone(),
                            head_dim: *head_dim,
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            rot,
                        }
                    }
                    GraphOp::QkNorm {
                        q,
                        k,
                        q_weight,
                        k_weight,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        eps,
                        zero_centered,
                        ..
                    } => {
                        let qw = load_gguf_norm_bf16(
                            ctx,
                            gguf,
                            &expand_layer_template(q_weight, layer_idx),
                        )?;
                        let kw = load_gguf_norm_bf16(
                            ctx,
                            gguf,
                            &expand_layer_template(k_weight, layer_idx),
                        )?;
                        LoadedOp::QkNorm {
                            q: q.clone(),
                            k: k.clone(),
                            q_weight: qw,
                            k_weight: kw,
                            head_dim: *head_dim,
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            eps: *eps,
                            w_bias: if *zero_centered { 1.0 } else { 0.0 },
                        }
                    }
                    GraphOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                        LoadedOp::SplitQGate {
                            input: input.clone(),
                            q: q.clone(),
                            gate: gate.clone(),
                            num_q_heads: *num_q_heads,
                            head_dim: *head_dim,
                        }
                    }
                    GraphOp::GqaAttention {
                        q,
                        k,
                        v,
                        output,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        scale,
                        sliding_window,
                        logit_softcap,
                        gate,
                        kv_source_layer,
                        ..
                    } => {
                        let (kv_index, shared_kv) = if let Some(src) = kv_source_layer {
                            let idx = *layer_to_kv.get(src).with_context(|| {
                                format!(
                                    "layer {layer_idx}: kv_source_layer {src} has no KV cache"
                                )
                            })?;
                            (idx, true)
                        } else {
                            let idx = kv_shapes.len();
                            kv_shapes.push((*num_kv_heads, *head_dim));
                            layer_to_kv.insert(layer_idx, idx);
                            (idx, false)
                        };
                        max_nq = max_nq.max(*num_q_heads);
                        max_hd = max_hd.max(*head_dim);
                        max_decode_splits = max_decode_splits.max(
                            attention::sdpa_decode_scratch_splits(
                                ctx,
                                *num_q_heads,
                                *num_kv_heads,
                                *head_dim,
                            ),
                        );
                        LoadedOp::GqaAttention {
                            kv_index,
                            shared_kv,
                            q: q.clone(),
                            k: k.clone(),
                            v: v.clone(),
                            output: output.clone(),
                            num_q_heads: *num_q_heads,
                            num_kv_heads: *num_kv_heads,
                            head_dim: *head_dim,
                            scale: scale
                                .unwrap_or_else(|| 1.0 / (*head_dim as f32).sqrt()),
                            sliding_window: *sliding_window,
                            logit_softcap: *logit_softcap,
                            gate: gate.clone(),
                        }
                    }
                    GraphOp::SiluMul { gate, up, output } => LoadedOp::SiluMul {
                        gate: gate.clone(),
                        up: up.clone(),
                        output: output.clone(),
                    },
                    GraphOp::GeluMul { gate, up, output } => LoadedOp::GeluMul {
                        gate: gate.clone(),
                        up: up.clone(),
                        output: output.clone(),
                    },
                    GraphOp::SigmoidMul { input, gate, output } => {
                        LoadedOp::SigmoidMul {
                            input: input.clone(),
                            gate: gate.clone(),
                            output: output.clone(),
                        }
                    }
                    GraphOp::SquaredRelu { input, output, tanh_clamp_scale } => {
                        LoadedOp::SquaredRelu {
                            input: input.clone(),
                            output: output.clone(),
                            tanh_clamp_scale: *tanh_clamp_scale,
                        }
                    }
                    GraphOp::Add { a, b, output } => LoadedOp::Add {
                        a: a.clone(),
                        b: b.clone(),
                        output: output.clone(),
                    },
                    GraphOp::Scale { input, output, factor, .. } => LoadedOp::Scale {
                        input: input.clone(),
                        output: output.clone(),
                        factor: *factor,
                    },
                    GraphOp::GdnBlock {
                        input,
                        output,
                        qkv_weight,
                        gate_weight,
                        alpha_weight,
                        beta_weight,
                        out_weight,
                        conv_weight,
                        ssm_a,
                        dt_bias,
                        norm_weight,
                        k_heads,
                        v_heads,
                        head_dim,
                        conv_kernel,
                        eps,
                        ssm_a_is_neg_exp,
                        tiled_key_heads,
                        ..
                    } => {
                        let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                        let v_dim = v_heads * head_dim;
                        let gdn_index = gdn_shapes.len();
                        gdn_shapes.push((qkv_dim, *conv_kernel, *v_heads, *head_dim));
                        has_gdn = true;
                        let mut qkv_q = load_gguf_qweight(
                            gguf,
                            &mapped,
                            &expand_layer_template(qkv_weight, layer_idx),
                            qkv_dim,
                            h,
                        )?;
                        let mut gate_q = load_gguf_qweight(
                            gguf,
                            &mapped,
                            &expand_layer_template(gate_weight, layer_idx),
                            v_dim,
                            h,
                        )?;
                        let mut alpha_q = load_gguf_qweight(
                            gguf,
                            &mapped,
                            &expand_layer_template(alpha_weight, layer_idx),
                            *v_heads,
                            h,
                        )?;
                        let mut beta_q = load_gguf_qweight(
                            gguf,
                            &mapped,
                            &expand_layer_template(beta_weight, layer_idx),
                            *v_heads,
                            h,
                        )?;
                        let mut out_q = load_gguf_qweight(
                            gguf,
                            &mapped,
                            &expand_layer_template(out_weight, layer_idx),
                            h,
                            v_dim,
                        )?;
                        if *tiled_key_heads && *v_heads != *k_heads {
                            let kd = *k_heads * *head_dim;
                            if let Some(ref l) = qkv_q.lora {
                                qkv_q.lora = Some(l.permute_gdn_out_rows(
                                    ctx,
                                    2 * kd,
                                    *k_heads,
                                    *v_heads,
                                    *head_dim,
                                )?);
                            }
                            if let Some(ref l) = gate_q.lora {
                                gate_q.lora = Some(l.permute_gdn_out_rows(
                                    ctx, 0, *k_heads, *v_heads, *head_dim,
                                )?);
                            }
                            if let Some(ref l) = alpha_q.lora {
                                alpha_q.lora = Some(l.permute_gdn_out_rows(
                                    ctx, 0, *k_heads, *v_heads, 1,
                                )?);
                            }
                            if let Some(ref l) = beta_q.lora {
                                beta_q.lora = Some(l.permute_gdn_out_rows(
                                    ctx, 0, *k_heads, *v_heads, 1,
                                )?);
                            }
                            if let Some(ref l) = out_q.lora {
                                out_q.lora = Some(l.permute_gdn_in_cols(
                                    ctx, *k_heads, *v_heads, *head_dim,
                                )?);
                            }
                        }
                        let qkv =
                            LinearWeights::Gguf(GgufLinear { parts: vec![qkv_q] });
                        let gate =
                            LinearWeights::Gguf(GgufLinear { parts: vec![gate_q] });
                        let alpha =
                            LinearWeights::Gguf(GgufLinear { parts: vec![alpha_q] });
                        let beta =
                            LinearWeights::Gguf(GgufLinear { parts: vec![beta_q] });
                        let out =
                            LinearWeights::Gguf(GgufLinear { parts: vec![out_q] });
                        max_linear_k = max_linear_k.max(v_dim);
                        max_out_features = max_out_features
                            .max(qkv_dim)
                            .max(v_dim)
                            .max(*v_heads)
                            .max(h);
                        max_dequant_elems = max_dequant_elems
                            .max(qkv_dim * h)
                            .max(v_dim * h)
                            .max(h * v_dim);
                        let conv_resolved = resolve_gguf_name(
                            gguf,
                            &expand_layer_template(conv_weight, layer_idx),
                        );
                        let conv_info =
                            gguf.require(&conv_resolved).with_context(|| {
                                format!("missing GGUF tensor {conv_resolved}")
                            })?;
                        let conv_is_ck = conv_info.dims.len() == 2
                            && conv_info.dims[0] == *conv_kernel as u64
                            && conv_info.dims[1] == qkv_dim as u64;
                        let conv_w = load_gguf_f32_vec(gguf, &conv_resolved)?;
                        let ssm_a = load_gguf_f32_vec(
                            gguf,
                            &expand_layer_template(ssm_a, layer_idx),
                        )?;
                        let dt_bias = load_gguf_f32_vec(
                            gguf,
                            &expand_layer_template(dt_bias, layer_idx),
                        )?;
                        let norm_w = load_gguf_f32_vec(
                            gguf,
                            &expand_layer_template(norm_weight, layer_idx),
                        )?;
                        let gdn = build_loaded_gdn(
                            ctx,
                            qkv,
                            gate,
                            alpha,
                            beta,
                            out,
                            conv_w,
                            conv_is_ck,
                            ssm_a,
                            dt_bias,
                            norm_w,
                            *k_heads,
                            *v_heads,
                            *head_dim,
                            *conv_kernel,
                            *eps,
                            *ssm_a_is_neg_exp,
                            *tiled_key_heads,
                        )?;
                        gdn_scratch_cfg.record(&gdn);
                        LoadedOp::GdnBlock {
                            gdn_index,
                            input: input.clone(),
                            output: output.clone(),
                            gdn: Box::new(gdn),
                        }
                    }
                    GraphOp::MoeBlock {
                        input,
                        output,
                        router_weight,
                        gate_weight,
                        up_weight,
                        down_weight,
                        num_experts,
                        top_k,
                        intermediate_size,
                        norm_topk_prob,
                        shared_gate_weight,
                        shared_up_weight,
                        shared_down_weight,
                        shared_expert_gate,
                        relu2,
                        sigmoid_router,
                        router_bias,
                        routed_scaling_factor,
                        ..
                    } => {
                        let router = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(router_weight, layer_idx),
                                *num_experts,
                                h,
                            )?],
                        });
                        max_out_features = max_out_features.max(*num_experts);
                        let expert_up = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(up_weight, layer_idx),
                                num_experts * intermediate_size,
                                h,
                            )?],
                        });
                        let expert_gate = if *relu2 {
                            ensure!(
                                gate_weight.is_empty() && shared_gate_weight.is_none(),
                                "layer {layer_idx}: ReLU² experts take no gate"
                            );
                            // The GPU path never reads the gate of ReLU² experts.
                            match &expert_up {
                                LinearWeights::Gguf(g) => {
                                    LinearWeights::Gguf(g.clone())
                                }
                                LinearWeights::Affine(_) => {
                                    bail!("GGUF experts loaded as affine weights")
                                }
                            }
                        } else {
                            LinearWeights::Gguf(GgufLinear {
                                parts: vec![load_gguf_qweight(
                                    gguf,
                                    &mapped,
                                    &expand_layer_template(gate_weight, layer_idx),
                                    num_experts * intermediate_size,
                                    h,
                                )?],
                            })
                        };
                        let expert_down = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(down_weight, layer_idx),
                                num_experts * h,
                                *intermediate_size,
                            )?],
                        });
                        max_linear_k = max_linear_k.max(*intermediate_size);
                        max_dequant_elems = max_dequant_elems.max(num_experts * h);
                        let (shared_gate, shared_up, shared_down) = match (
                            shared_gate_weight,
                            shared_up_weight,
                            shared_down_weight,
                        ) {
                            (Some(sg), Some(su), Some(sd)) => {
                                let sg_f = expand_layer_template(sg, layer_idx);
                                let sg_r = resolve_gguf_name(gguf, &sg_f);
                                let s_inter = gguf
                                    .tensor(&sg_r)
                                    .map_or(*intermediate_size, |t| t.rows());
                                max_linear_k = max_linear_k.max(s_inter);
                                max_out_features = max_out_features.max(s_inter).max(h);
                                max_dequant_elems =
                                    max_dequant_elems.max(s_inter * h).max(h * s_inter);
                                (
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            gguf, &mapped, &sg_f, s_inter, h,
                                        )?],
                                    })),
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            gguf,
                                            &mapped,
                                            &expand_layer_template(su, layer_idx),
                                            s_inter,
                                            h,
                                        )?],
                                    })),
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            gguf,
                                            &mapped,
                                            &expand_layer_template(sd, layer_idx),
                                            h,
                                            s_inter,
                                        )?],
                                    })),
                                )
                            }
                            (None, Some(su), Some(sd)) if *relu2 => {
                                let su_f = expand_layer_template(su, layer_idx);
                                let su_r = resolve_gguf_name(gguf, &su_f);
                                let s_inter = gguf
                                    .tensor(&su_r)
                                    .map_or(*intermediate_size, |t| t.rows());
                                max_linear_k = max_linear_k.max(s_inter);
                                max_out_features = max_out_features.max(s_inter).max(h);
                                max_dequant_elems =
                                    max_dequant_elems.max(s_inter * h).max(h * s_inter);
                                (
                                    None,
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            gguf, &mapped, &su_f, s_inter, h,
                                        )?],
                                    })),
                                    Some(LinearWeights::Gguf(GgufLinear {
                                        parts: vec![load_gguf_qweight(
                                            gguf,
                                            &mapped,
                                            &expand_layer_template(sd, layer_idx),
                                            h,
                                            s_inter,
                                        )?],
                                    })),
                                )
                            }
                            _ => (None, None, None),
                        };
                        let router_bias = if *sigmoid_router {
                            let b = match router_bias.as_deref() {
                                Some(b) => load_gguf_f32_vec(
                                    gguf,
                                    &expand_layer_template(b, layer_idx),
                                )?,
                                None => vec![0.0; *num_experts],
                            };
                            ensure!(
                                b.len() == *num_experts,
                                "layer {layer_idx}: router bias of {} for {num_experts} experts",
                                b.len()
                            );
                            Some(Tensor::from_f32(ctx, &b, &[*num_experts])?)
                        } else {
                            None
                        };
                        let shared_expert_gate = match shared_expert_gate {
                            Some(seg) => {
                                max_out_features = max_out_features.max(1);
                                Some(LinearWeights::Gguf(GgufLinear {
                                    parts: vec![load_gguf_qweight(
                                        gguf,
                                        &mapped,
                                        &expand_layer_template(seg, layer_idx),
                                        1,
                                        h,
                                    )?],
                                }))
                            }
                            None => None,
                        };
                        let loaded_moe = LoadedMoe {
                            router,
                            expert_gate,
                            expert_up,
                            expert_down,
                            num_experts: *num_experts,
                            top_k: *top_k,
                            intermediate_size: *intermediate_size,
                            norm_topk_prob: *norm_topk_prob,
                            shared_gate,
                            shared_up,
                            shared_down,
                            shared_expert_gate,
                            relu2: *relu2,
                            router_bias,
                            routed_scale: routed_scaling_factor.unwrap_or(1.0),
                        };
                        has_moe = true;
                        moe_scratch_cfg.record(&loaded_moe, h);
                        LoadedOp::MoeBlock {
                            input: input.clone(),
                            output: output.clone(),
                            moe: Box::new(loaded_moe),
                        }
                    }
                    GraphOp::Mamba2Block {
                        input,
                        output,
                        in_weight,
                        conv_weight,
                        conv_bias,
                        ssm_a,
                        ssm_d,
                        dt_bias,
                        norm_weight,
                        out_weight,
                        heads,
                        head_dim,
                        groups,
                        state_size,
                        conv_kernel,
                        eps,
                    } => {
                        let dims = crate::kernels::mamba2::ScanDims {
                            heads: *heads,
                            head_dim: *head_dim,
                            groups: *groups,
                            state: *state_size,
                        };
                        ensure!(
                            crate::graph_ir::validate::supports_mamba2_block(
                                dims,
                                *conv_kernel
                            ),
                            "layer {layer_idx}: unsupported Mamba-2 geometry {dims:?}, \
                             conv {conv_kernel}"
                        );
                        let inner = dims.inner();
                        let conv_dim = dims.conv_dim();
                        let proj_dim = inner + conv_dim + *heads;
                        let in_proj = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(in_weight, layer_idx),
                                proj_dim,
                                h,
                            )?],
                        });
                        let out_proj = LinearWeights::Gguf(GgufLinear {
                            parts: vec![load_gguf_qweight(
                                gguf,
                                &mapped,
                                &expand_layer_template(out_weight, layer_idx),
                                h,
                                inner,
                            )?],
                        });
                        max_linear_k = max_linear_k.max(inner);
                        max_out_features = max_out_features.max(proj_dim).max(h);
                        max_dequant_elems =
                            max_dequant_elems.max(proj_dim * h).max(h * inner);
                        let f32_tensor = |tpl: &str,
                                          len: usize,
                                          what: &str|
                         -> Result<Tensor> {
                            let v = load_gguf_f32_vec(
                                gguf,
                                &expand_layer_template(tpl, layer_idx),
                            )?;
                            ensure!(
                                v.len() == len,
                                "layer {layer_idx}: Mamba-2 {what} has {} values, expected {len}",
                                v.len()
                            );
                            Tensor::from_f32(ctx, &v, &[len])
                        };
                        let mamba = LoadedMamba {
                            in_proj,
                            out_proj,
                            conv_w: f32_tensor(
                                conv_weight,
                                conv_dim * conv_kernel,
                                "conv",
                            )?,
                            conv_b: f32_tensor(conv_bias, conv_dim, "conv bias")?,
                            a: f32_tensor(ssm_a, *heads, "A")?,
                            d: f32_tensor(ssm_d, *heads, "D")?,
                            dt_bias: f32_tensor(dt_bias, *heads, "dt bias")?,
                            norm_w: f32_tensor(norm_weight, inner, "norm")?,
                            dims,
                            conv_kernel: *conv_kernel,
                            eps: *eps,
                        };
                        // The state `[heads, head_dim, state]` rides in a GDN
                        // slot of `[inner / state, state, state]` (equal size).
                        let gdn_index = gdn_shapes.len();
                        gdn_shapes.push((
                            conv_dim,
                            *conv_kernel,
                            inner / dims.state,
                            dims.state,
                        ));
                        LoadedOp::Mamba2Block {
                            gdn_index,
                            input: input.clone(),
                            output: output.clone(),
                            mamba: Box::new(mamba),
                        }
                    }
                    GraphOp::HyperConnect { .. }
                    | GraphOp::MlaAttention { .. }
                    | GraphOp::KdaBlock { .. }
                    | GraphOp::QsaAttention { .. }
                    | GraphOp::GdpBlock { .. }
                    | GraphOp::DsaAttention { .. }
                    | GraphOp::ShortConv { .. }
                    | GraphOp::AttnResMix { .. }
                    | GraphOp::PerLayerEmbedding { .. } => {
                        bail!(
                            "layer {layer_idx} ({tpl_name}): op requires a specialized \
                             GraphIR executor and is not supported by the generic GGUF \
                             loader"
                        );
                    }
                };
                ops.push(loaded);
            }
            layers.push(LoadedLayer { ops });
        }

        let nt_layer = if nt_ops.is_some() {
            kv_shapes.pop().context("missing Transcribe MTP KV layout")?;
            max_linear_k = max_linear_k.max(2 * h);
            max_fused_out = max_fused_out
                .max(2 * spec.dims.num_key_value_heads * spec.dims.head_dim);
            max_dequant_elems = max_dequant_elems.max(2 * h * h);
            Some(layers.pop().context("missing Transcribe MTP block")?)
        } else {
            None
        };
        let mut checkpoint_id = path_checkpoint_id(&gguf.path, &spec.name);
        let spec_hash = compute_spec_hash(spec)?;
        let act_slots = collect_act_slots(spec, &layers);
        if let Some(ref lora) = lora_set {
            lora.finish()?;
            checkpoint_id = format!("{checkpoint_id};lora={}", lora.identity());
        }
        let cached_states = crate::kernels::state_codec::CachedStates::from_env()?
            .unwrap_or(options.cached_states);
        let constrained_memory = options.memory_limit.is_some();
        let prefill_chunk = choose_prefill_chunk(
            ctx,
            spec.dims.max_position_embeddings,
            constrained_memory,
        );
        let context_cap = spec.dims.max_position_embeddings.min(attention::MAX_SEQ);
        let kv_format = resolve_generic_kv_format(options, &kv_shapes)?;
        let mut graph = Self {
            spec: spec.clone(),
            checkpoint_id,
            spec_hash,
            embed,
            final_norm,
            lm_head,
            layers,
            kv_shapes,
            gdn_shapes,
            max_nq,
            max_hd,
            max_decode_splits,
            max_dequant_elems,
            max_linear_k,
            max_fused_out,
            max_out_features,
            prefill_chunk,
            act_slots,
            gdn_scratch_cfg: has_gdn.then_some(gdn_scratch_cfg),
            moe_scratch_cfg: has_moe.then_some(moe_scratch_cfg),
            dflash2: None,
            mtp: None,
            draft_head: None,
            draft_narrow: false,
            draft_min_prob: DRAFT_MIN_PROB,
            draft_depth: 0,
            verify_max_drafts: 0,
            memory_limit: options.memory_limit,
            acquire_reserve: None,
            context_cap,
            cached_states,
            kv_format,
            #[cfg(target_os = "linux")]
            ane_ffn: None,
            #[cfg(target_os = "linux")]
            ane_gpu_ffn: Vec::new(),
            #[cfg(target_os = "linux")]
            ane_attn_norms: Vec::new(),
        };
        if let Some(layer) = nt_layer {
            graph.load_nemotron_mtp(ctx, gguf, mapped, layer)?;
        }
        graph.attach_dflash2(ctx, h, vocab, options)?;
        let requested_drafts = if options.mtp_drafts > 0 {
            options.mtp_drafts
        } else {
            options.draft_depth
        };
        let model_path = options.source_path.as_deref().unwrap_or(gguf.path.as_path());
        let arch = gguf.architecture().unwrap_or(&spec.arch_family).to_string();
        if crate::qwen36::config::is_arch(&arch)
            && requested_drafts > 0
            && let Ok(qcfg) = crate::qwen36::config::Config::from_gguf(gguf)
        {
            if graph.dflash2.is_some() {
                let load_hybrid_mtp = graph.memory_limit.is_none()
                    && crate::spec::control::dflash2_hybrid_env();
                if load_hybrid_mtp
                    && let Some(p) = graph.find_mtp(gguf, model_path, &qcfg)?
                {
                    graph.load_mtp(ctx, &p, &qcfg)?;
                    if let Some(df) = graph.dflash2.as_deref_mut() {
                        df.hybrid_path = Some(p.clone());
                    }
                    eprintln!(
                        "{arch}: MTP head from {} (hybrid fallback)",
                        p.display()
                    );
                }
            } else {
                match graph.find_mtp(gguf, model_path, &qcfg)? {
                    Some(p) => {
                        graph.load_mtp(ctx, &p, &qcfg)?;
                        eprintln!("{arch}: MTP head from {}", p.display());
                    }
                    None => eprintln!(
                        "{arch}: no mtp-*.gguf beside {}: decoding without drafts",
                        model_path.display()
                    ),
                }
            }
        }
        // This loader and its optional MTP head only construct GGUF linears.
        // Only matrix-unit GGUF routes and grouped int8 MoE stage weights or
        // activations here. DFlash2 owns separate scratch. Size the graph before
        // probing it so admission sees the same allocation as serving.
        #[cfg(target_os = "linux")]
        if !ctx.matrix_units() && !ctx.matrix16_int8() {
            graph.max_dequant_elems = 0;
        }
        graph.plan_drafts(ctx, options);
        if nt_ops.is_some() {
            ensure!(
                graph.draft_depth == 1,
                "Transcribe MTP requires a GPU-capable two-row verifier"
            );
        }
        #[cfg(target_os = "linux")]
        let (ane_ffn, ane_gpu_ffn, ane_attn_norms) = if dense_ane
            && !has_moe
            && let Ok(qcfg) = crate::qwen36::config::Config::from_gguf(gguf)
            && !qcfg.is_moe()
        {
            match crate::ane_ffn::AneDenseFfn::maybe_load_with_budget(
                ctx,
                gguf,
                &qcfg,
                |chunk_m| graph.dense_ane_budget(chunk_m, ctx, options, ane_limit),
            ) {
                Ok(Some(ane)) => {
                    let layers = &graph.layers;
                    let mut slices: Vec<Option<AneGpuFfnSlice>> =
                        (0..layers.len()).map(|_| None).collect();
                    let mut slice_ok = true;
                    if ane.i_gpu > 0 {
                        let i_ane = ane.i_ane;
                        let i_gpu = ane.i_gpu;
                        for (il, layer) in layers.iter().enumerate() {
                            if !ane.has_layer(il) {
                                continue;
                            }
                            let Some((gate, up, down)) =
                                find_dense_ffn_qweights(&layer.ops)
                            else {
                                eprintln!(
                                    "ane_ffn: layer {il} does not match dense SwiGLU FFN; falling back to GPU prefill"
                                );
                                slice_ok = false;
                                break;
                            };
                            let build = (|| -> Result<AneGpuFfnSlice> {
                                let g_off = i_ane * gate.row_bytes;
                                let g_bytes = i_gpu * gate.row_bytes;
                                let u_off = i_ane * up.row_bytes;
                                let u_bytes = i_gpu * up.row_bytes;
                                let gate_s = QWeight::new(
                                    gate.t.view(g_off, &[g_bytes])?,
                                    gate.ty,
                                    gate.cols,
                                    i_gpu,
                                )?;
                                let up_s = QWeight::new(
                                    up.t.view(u_off, &[u_bytes])?,
                                    up.ty,
                                    up.cols,
                                    i_gpu,
                                )?;
                                let down_raw =
                                    crate::ane_ffn::calibration::slice_quant_cols(
                                        down.t.contents(),
                                        down.ty,
                                        down.rows,
                                        down.cols,
                                        i_ane,
                                        i_gpu,
                                    )?;
                                let down_s = QWeight::from_bytes(
                                    ctx, &down_raw, down.ty, i_gpu, down.rows,
                                )?;
                                Ok(AneGpuFfnSlice {
                                    gate: gate_s,
                                    up: up_s,
                                    down: down_s,
                                    i_gpu,
                                })
                            })();
                            match build {
                                Ok(gs) => slices[il] = Some(gs),
                                Err(e) => {
                                    eprintln!(
                                        "ane_ffn: failed to build GPU slice for layer {il} ({e:#}); falling back to GPU prefill"
                                    );
                                    slice_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if slice_ok {
                        let mut attn_norms: Vec<Option<(Tensor, Tensor)>> =
                            (0..layers.len()).map(|_| None).collect();
                        for (il, tpl_name) in spec.layer_schedule.iter().enumerate() {
                            if !ane.has_mixer_in(il) {
                                continue;
                            }
                            let Some(tpl_ops) = spec.layer_templates.get(tpl_name)
                            else {
                                continue;
                            };
                            let Some((q_w_name, k_w_name)) =
                                tpl_ops.iter().find_map(|op| match op {
                                    GraphOp::QkNorm {
                                        q_weight,
                                        k_weight,
                                        zero_centered: false,
                                        ..
                                    } => Some((q_weight.as_str(), k_weight.as_str())),
                                    _ => None,
                                })
                            else {
                                continue;
                            };
                            let load_pair = (|| -> Result<(Tensor, Tensor)> {
                                let qv = load_gguf_f32_vec(
                                    gguf,
                                    &expand_layer_template(q_w_name, il),
                                )?;
                                let kv = load_gguf_f32_vec(
                                    gguf,
                                    &expand_layer_template(k_w_name, il),
                                )?;
                                let qt = Tensor::from_f32(ctx, &qv, &[qv.len()])?;
                                let kt = Tensor::from_f32(ctx, &kv, &[kv.len()])?;
                                Ok((qt, kt))
                            })();
                            match load_pair {
                                Ok(pair) => {
                                    if let Some(slot) = attn_norms.get_mut(il) {
                                        *slot = Some(pair);
                                    }
                                }
                                Err(e) => {
                                    eprintln!(
                                        "ane_ffn: failed to load F32 QK norms for layer {il} ({e:#}); attention in_proj staying on GPU"
                                    );
                                }
                            }
                        }
                        let checkpoint_id = &mut graph.checkpoint_id;
                        checkpoint_id.push_str(&format!(
                            "-ane-{}-{}-{}-",
                            ane.quant.name(),
                            ane.chunk_m,
                            ane.min_rows
                        ));
                        if ane.i_gpu > 0 {
                            checkpoint_id.push_str(&format!("split-{}-", ane.i_ane));
                        }
                        for il in 0..qcfg.n_layer {
                            let mask = u8::from(ane.has_layer(il))
                                | (u8::from(ane.has_mixer_in(il)) << 1)
                                | (u8::from(ane.has_mixer_out(il)) << 2);
                            checkpoint_id.push(char::from(b'0' + mask));
                        }
                        (Some(ane), slices, attn_norms)
                    } else {
                        (None, Vec::new(), Vec::new())
                    }
                }
                Ok(None) => (None, Vec::new(), Vec::new()),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: initialization failed ({e:#}); falling back to GPU prefill"
                    );
                    (None, Vec::new(), Vec::new())
                }
            }
        } else {
            (None, Vec::new(), Vec::new())
        };
        #[cfg(target_os = "linux")]
        if let Some(ane) = ane_ffn {
            graph.prefill_chunk = graph.prefill_chunk.min(ane.chunk_m.max(1));
            graph.ane_ffn = Some(ane);
            graph.ane_gpu_ffn = ane_gpu_ffn;
            graph.ane_attn_norms = ane_attn_norms;
        }
        graph.fit_memory(ctx, &arch, options)?;
        Ok(graph)
    }

    /// Optimizes and loads an already-validated [`ValidatedGraph`] from an open
    /// [`Gguf`] with optional ANE prefill and DFlash2 speculative drafter
    /// configuration, without reopening or revalidating the checkpoint.
    pub(crate) fn load_validated_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        validated: &crate::graph_ir::validate::ValidatedGraph,
        options: &GraphLoadOptions,
    ) -> Result<Self> {
        let (opt, _report) =
            crate::graph_ir::optimize::optimize_spec_gguf(&validated.spec, gguf);
        Self::load_gguf_inner(ctx, gguf, &opt, options)
    }

    /// Returns `true` iff every op in `self` executes entirely on the GPU
    /// (never calling `flush_pass`) for all packed row counts `1..=max_rows`
    /// when token IDs are supplied on-device.
    pub(crate) fn is_fully_gpu_for_rows(
        &self,
        ctx: &MetalContext,
        max_rows: usize,
    ) -> bool {
        if max_rows == 0 || max_rows > MAX_BATCH_ROWS {
            return false;
        }
        let Ok(dummy_x) = Tensor::zeros(ctx, &[1], DType::BF16) else {
            return false;
        };
        let (scratch_bytes, f32_scratch_elems) =
            exec_scratch_caps(ctx, self, self.prefill_chunk_rows());
        (1..=max_rows).all(|m| {
            self.is_fully_gpu_for_m(
                ctx,
                &dummy_x,
                m,
                false,
                scratch_bytes,
                f32_scratch_elems,
            )
        })
    }

    /// Returns `true` iff embeddings, all layer ops, and final norm/`lm_head`
    /// execute entirely on the GPU for packed row count `m` when token IDs are
    /// supplied on-device. When `single_run` is `true`, grouped GDN layers do
    /// not require `v_heads` to be even.
    fn is_fully_gpu_for_m(
        &self,
        ctx: &MetalContext,
        dummy_x: &Tensor,
        m: usize,
        single_run: bool,
        scratch_bytes: usize,
        f32_scratch_elems: usize,
    ) -> bool {
        let embed_ok = match &self.embed {
            EmbedTable::Bf16(_) => true,
            EmbedTable::Affine(qw) => gpu_embed_affine_ok(qw),
            EmbedTable::Gguf(q) => gpu_embed_gguf_ok(q),
        };
        if !embed_ok {
            return false;
        }
        self.layers_fully_gpu_for_m(
            ctx,
            dummy_x,
            m,
            single_run,
            scratch_bytes,
            f32_scratch_elems,
        ) && self.logits_fully_gpu_for_m(
            ctx,
            dummy_x,
            m,
            scratch_bytes,
            f32_scratch_elems,
        )
    }

    /// Returns `true` iff every layer op and final norm/`lm_head` (at `m = 1`
    /// for [`LogitsMode::Last`]) executes entirely on the GPU without calling
    /// `flush_pass` during a single-run prefill of `m` rows.
    ///
    /// Host token embedding (e.g. `EmbedTable::Affine`) runs before the layer
    /// loop and therefore does not prevent pipelining passes across layers.
    pub(super) fn layers_fully_gpu_for_prefill(
        &self,
        ctx: &MetalContext,
        dummy_x: &Tensor,
        m: usize,
        scratch_bytes: usize,
        f32_scratch_elems: usize,
    ) -> bool {
        self.layers_fully_gpu_for_m(
            ctx,
            dummy_x,
            m,
            true,
            scratch_bytes,
            f32_scratch_elems,
        ) && self.logits_fully_gpu_for_m(
            ctx,
            dummy_x,
            1,
            scratch_bytes,
            f32_scratch_elems,
        )
    }

    fn layers_fully_gpu_for_m(
        &self,
        ctx: &MetalContext,
        dummy_x: &Tensor,
        m: usize,
        single_run: bool,
        scratch_bytes: usize,
        f32_scratch_elems: usize,
    ) -> bool {
        let linear_ok = |w: &LinearWeights, out_dtype: DType| {
            linear_uses_gpu_for(
                ctx,
                w,
                dummy_x,
                m,
                out_dtype,
                scratch_bytes,
                f32_scratch_elems,
            )
        };
        let h = self.spec.dims.hidden_size;

        for layer in &self.layers {
            for op in &layer.ops {
                let op_ok = match op {
                    LoadedOp::Linear { weight, .. } => linear_ok(weight, DType::BF16),
                    LoadedOp::FusedLinear { weight, outputs, .. } => {
                        let gguf_parts_ok = matches!(
                            weight,
                            LinearWeights::Gguf(gw)
                                if gw.parts.len() == outputs.len()
                                    && gw.parts.iter().all(|part| {
                                        qweight_route(
                                            ctx,
                                            part,
                                            dummy_x,
                                            m,
                                            DType::BF16,
                                            scratch_bytes,
                                            f32_scratch_elems,
                                        )
                                        .is_some()
                                    })
                        );
                        gguf_parts_ok
                            || ((2..=4).contains(&outputs.len())
                                && linear_ok(weight, DType::BF16))
                    }
                    LoadedOp::GdnBlock { gdn, .. } => {
                        let shape_ok = gdn.head_dim == qwen36::GDN_DIM
                            && gdn.head_dim == gdn::GDN_HEAD_DIM
                            && gdn.conv_kernel == 4
                            && gdn.k_heads > 0
                            && gdn.v_heads.is_multiple_of(gdn.k_heads);
                        if !shape_ok {
                            false
                        } else if gdn.tiled_key_heads {
                            self.gdn_scratch_cfg.as_ref().is_some_and(|c| c.has_tiled)
                                && linear_ok(&gdn.qkv, DType::F32)
                                && linear_ok(&gdn.gate, DType::F32)
                                && linear_ok(&gdn.alpha, DType::F32)
                                && linear_ok(&gdn.beta, DType::F32)
                                && linear_ok(&gdn.out, DType::BF16)
                        } else {
                            self.gdn_scratch_cfg.as_ref().is_some_and(|c| c.has_grouped)
                                && (single_run
                                    || m == 1
                                    || gdn.v_heads.is_multiple_of(2))
                                && linear_ok(&gdn.qkv, DType::BF16)
                                && linear_ok(&gdn.gate, DType::BF16)
                                && linear_ok(&gdn.alpha, DType::BF16)
                                && linear_ok(&gdn.beta, DType::BF16)
                                && linear_ok(&gdn.out, DType::BF16)
                        }
                    }
                    LoadedOp::MoeBlock { moe, .. } => {
                        let Some(moe_cfg) = self.moe_scratch_cfg.as_ref() else {
                            return false;
                        };
                        let shared_ok = match (
                            &moe.shared_gate,
                            &moe.shared_up,
                            &moe.shared_down,
                        ) {
                            (Some(sg), Some(su), Some(sd)) => {
                                linear_ok(sg, DType::BF16)
                                    && linear_ok(su, DType::BF16)
                                    && linear_ok(sd, DType::BF16)
                            }
                            _ => true,
                        } && moe
                            .shared_expert_gate
                            .as_ref()
                            .is_none_or(|seg| linear_ok(seg, DType::F32));
                        let experts_ok = moe_experts_use_gpu(ctx, moe, moe_cfg, m, h);
                        linear_ok(&moe.router, DType::F32) && shared_ok && experts_ok
                    }
                    LoadedOp::Mamba2Block { mamba, .. } => {
                        linear_ok(&mamba.in_proj, DType::BF16)
                            && linear_ok(&mamba.out_proj, DType::BF16)
                    }
                    LoadedOp::RmsNorm { .. }
                    | LoadedOp::Rope { .. }
                    | LoadedOp::QkNorm { .. }
                    | LoadedOp::SplitQGate { .. }
                    | LoadedOp::GqaAttention { .. }
                    | LoadedOp::SiluMul { .. }
                    | LoadedOp::GeluMul { .. }
                    | LoadedOp::SigmoidMul { .. }
                    | LoadedOp::SquaredRelu { .. }
                    | LoadedOp::Add { .. }
                    | LoadedOp::Scale { .. } => true,
                };
                if !op_ok {
                    return false;
                }
            }
        }
        true
    }

    fn logits_fully_gpu_for_m(
        &self,
        ctx: &MetalContext,
        dummy_x: &Tensor,
        m: usize,
        scratch_bytes: usize,
        f32_scratch_elems: usize,
    ) -> bool {
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        match &self.lm_head {
            Some(w) => linear_uses_gpu_for(
                ctx,
                w,
                dummy_x,
                m,
                DType::F32,
                scratch_bytes,
                f32_scratch_elems,
            ),
            None => match &self.embed {
                EmbedTable::Affine(_) => m <= skinny::DENSE_SMALLM_THRESHOLD,
                EmbedTable::Bf16(table) => {
                    let Ok(q) = QWeight::new(table.clone(), GgmlType::Bf16, h, vocab)
                    else {
                        return false;
                    };
                    qweight_route(
                        ctx,
                        &q,
                        dummy_x,
                        m,
                        DType::F32,
                        scratch_bytes,
                        f32_scratch_elems,
                    )
                    .is_some()
                }
                EmbedTable::Gguf(q) => qweight_route(
                    ctx,
                    q,
                    dummy_x,
                    m,
                    DType::F32,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some(),
            },
        }
    }

    /// Collects every unique backing weight buffer owned by this graph (for `WeightPin`).
    pub(crate) fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        fn push_tensor(
            seen: &mut HashSet<usize>,
            out: &mut Vec<crate::metal::Buffer>,
            t: &Tensor,
        ) {
            let b = t.shared_buffer();
            let key = b.contents().as_ptr() as usize;
            if seen.insert(key) {
                out.push(b);
            }
        }
        fn push_linear(
            seen: &mut HashSet<usize>,
            out: &mut Vec<crate::metal::Buffer>,
            w: &LinearWeights,
        ) {
            match w {
                LinearWeights::Affine(qw) => {
                    push_tensor(seen, out, &qw.codes);
                    push_tensor(seen, out, &qw.scales);
                    push_tensor(seen, out, &qw.biases);
                }
                LinearWeights::Gguf(gw) => {
                    for p in &gw.parts {
                        push_tensor(seen, out, &p.t);
                    }
                }
            }
        }
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        match &self.embed {
            EmbedTable::Bf16(t) => push_tensor(&mut seen, &mut out, t),
            EmbedTable::Affine(qw) => {
                push_tensor(&mut seen, &mut out, &qw.codes);
                push_tensor(&mut seen, &mut out, &qw.scales);
                push_tensor(&mut seen, &mut out, &qw.biases);
            }
            EmbedTable::Gguf(q) => push_tensor(&mut seen, &mut out, &q.t),
        }
        push_tensor(&mut seen, &mut out, &self.final_norm);
        if let Some(lm) = &self.lm_head {
            push_linear(&mut seen, &mut out, lm);
        }
        for layer in &self.layers {
            for op in &layer.ops {
                match op {
                    LoadedOp::RmsNorm { weight, .. } => {
                        push_tensor(&mut seen, &mut out, weight)
                    }
                    LoadedOp::Linear { weight, bias, .. } => {
                        push_linear(&mut seen, &mut out, weight);
                        if let Some(b) = bias {
                            push_tensor(&mut seen, &mut out, b);
                        }
                    }
                    LoadedOp::FusedLinear { weight, .. } => {
                        push_linear(&mut seen, &mut out, weight)
                    }
                    LoadedOp::QkNorm { q_weight, k_weight, .. } => {
                        push_tensor(&mut seen, &mut out, q_weight);
                        push_tensor(&mut seen, &mut out, k_weight);
                    }
                    LoadedOp::Mamba2Block { mamba, .. } => {
                        push_linear(&mut seen, &mut out, &mamba.in_proj);
                        push_linear(&mut seen, &mut out, &mamba.out_proj);
                        for t in [
                            &mamba.conv_w,
                            &mamba.conv_b,
                            &mamba.a,
                            &mamba.d,
                            &mamba.dt_bias,
                            &mamba.norm_w,
                        ] {
                            push_tensor(&mut seen, &mut out, t);
                        }
                    }
                    LoadedOp::GdnBlock { gdn, .. } => {
                        push_linear(&mut seen, &mut out, &gdn.qkv);
                        push_linear(&mut seen, &mut out, &gdn.gate);
                        push_linear(&mut seen, &mut out, &gdn.alpha);
                        push_linear(&mut seen, &mut out, &gdn.beta);
                        push_linear(&mut seen, &mut out, &gdn.out);
                        push_tensor(&mut seen, &mut out, &gdn.conv_w_f32_ck);
                        push_tensor(&mut seen, &mut out, &gdn.conv_w_bf16_kc);
                        push_tensor(&mut seen, &mut out, &gdn.ssm_a_neg_exp_f32);
                        push_tensor(&mut seen, &mut out, &gdn.a_log_f32);
                        push_tensor(&mut seen, &mut out, &gdn.dt_bias_f32);
                        push_tensor(&mut seen, &mut out, &gdn.dt_bias_bf16);
                        push_tensor(&mut seen, &mut out, &gdn.norm_w_f32);
                    }
                    LoadedOp::MoeBlock { moe, .. } => {
                        push_linear(&mut seen, &mut out, &moe.router);
                        push_linear(&mut seen, &mut out, &moe.expert_gate);
                        push_linear(&mut seen, &mut out, &moe.expert_up);
                        push_linear(&mut seen, &mut out, &moe.expert_down);
                        if let Some(b) = &moe.router_bias {
                            push_tensor(&mut seen, &mut out, b);
                        }
                        if let Some(w) = &moe.shared_gate {
                            push_linear(&mut seen, &mut out, w);
                        }
                        if let Some(w) = &moe.shared_up {
                            push_linear(&mut seen, &mut out, w);
                        }
                        if let Some(w) = &moe.shared_down {
                            push_linear(&mut seen, &mut out, w);
                        }
                        if let Some(w) = &moe.shared_expert_gate {
                            push_linear(&mut seen, &mut out, w);
                        }
                    }
                    LoadedOp::Rope { .. }
                    | LoadedOp::SplitQGate { .. }
                    | LoadedOp::GqaAttention { .. }
                    | LoadedOp::SiluMul { .. }
                    | LoadedOp::GeluMul { .. }
                    | LoadedOp::SigmoidMul { .. }
                    | LoadedOp::SquaredRelu { .. }
                    | LoadedOp::Add { .. }
                    | LoadedOp::Scale { .. } => {}
                }
            }
        }
        if let Some(m) = &self.mtp {
            for b in m.mapped.buffers() {
                let key = b.contents().as_ptr() as usize;
                if seen.insert(key) {
                    out.push(b);
                }
            }
            push_tensor(&mut seen, &mut out, &m.attn_norm);
            match &m.norm {
                MtpNorm::Qwen { k_norm } => push_tensor(&mut seen, &mut out, k_norm),
                MtpNorm::Nemotron { zero_bias, .. } => {
                    push_tensor(&mut seen, &mut out, zero_bias)
                }
            }
            push_tensor(&mut seen, &mut out, &m.head_norm);
            push_tensor(&mut seen, &mut out, &m.enorm);
            push_tensor(&mut seen, &mut out, &m.hnorm);
            push_linear(&mut seen, &mut out, &m.eh_proj);
        }
        if let Some(dh) = &self.draft_head {
            push_tensor(&mut seen, &mut out, &dh.t);
        }
        if let Some(df) = &self.dflash2 {
            for b in &df.buffers {
                let key = b.contents().as_ptr() as usize;
                if seen.insert(key) {
                    out.push(b.clone());
                }
            }
        }
        out
    }

    /// Returns resident bytes owned by the Linux ANE runtime outside Vulkan.
    pub(crate) fn ane_non_vulkan_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.ane_ffn.as_ref().map_or(0, |a| a.non_vulkan_resident_bytes())
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Preferred prefill chunk size chosen at load time (up to
    /// [`PREFILL_CHUNK`] on unconstrained matrix-unit GPUs,
    /// [`PREFILL_CHUNK_LIMITED`] on non-MU or constrained GPUs, capped by
    /// `max_position_embeddings` and Linux ANE `chunk_m`).
    pub(crate) fn prefill_chunk_rows(&self) -> usize {
        self.prefill_chunk
    }

    pub(crate) fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    pub(crate) fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub(crate) fn has_drafter(&self) -> bool {
        self.mtp.is_some() || self.dflash2.is_some()
    }

    pub(crate) fn mtp_checkpoint_id(&self) -> Option<&str> {
        self.mtp.as_ref().map(|m| m.checkpoint_id.as_str())
    }

    pub(crate) fn context_cap(&self) -> usize {
        self.context_cap
    }

    pub(crate) fn cached_states(&self) -> crate::kernels::state_codec::CachedStates {
        self.cached_states
    }

    /// Maximum concurrent batch rows (`0` when fitted under `--memory-limit-gb`,
    /// else [`MAX_ROWS`] = 16).
    pub(crate) fn max_batch_rows(&self) -> usize {
        if self.memory_limit.is_some() { 0 } else { MAX_ROWS }
    }

    /// Maximum draft count allowed inside one packed verify block.
    pub(crate) fn max_verify_block_drafts(&self) -> usize {
        self.verify_max_drafts.clamp(1, MAX_ROWS - 1)
    }

    /// GPU bytes one session holds with caches for `capacity` tokens and
    /// `checkpoints` snapshots (KV caches including optional MTP head, GDN
    /// windows/states and verify alternates, MTP `pending_h`, and DFlash2 KV rings).
    pub(crate) fn session_bytes_for(&self, capacity: usize, checkpoints: usize) -> u64 {
        let Some(cap) = capacity.checked_next_multiple_of(4) else {
            return u64::MAX;
        };
        let mut kv_row_bytes_total = 0u64;
        for &(kvh, hd) in &self.kv_shapes {
            kv_row_bytes_total = kv_row_bytes_total.saturating_add(
                (kvh as u64).saturating_mul(self.kv_format.row_bytes(hd) as u64),
            );
        }
        if let Some(m) = &self.mtp {
            kv_row_bytes_total = kv_row_bytes_total.saturating_add(
                (m.kv_heads as u64)
                    .saturating_mul(KvFormat::Bf16.row_bytes(m.head_dim) as u64),
            );
        }
        let kv = kv_row_bytes_total.saturating_mul(2).saturating_mul(cap as u64);
        let mut gdn_conv = 0u64;
        let mut gdn_state = 0u64;
        let mut gdn_state_snap = 0u64;
        for &(qkv_dim, ck, vh, hd) in &self.gdn_shapes {
            let conv_taps = ck.saturating_sub(1);
            let conv_bf16 = if hd == crate::kernels::gdn::GDN_HEAD_DIM && ck == 4 {
                2 * (3 * qkv_dim) as u64
            } else {
                0
            };
            gdn_conv = gdn_conv
                .saturating_add(4 * (conv_taps * qkv_dim) as u64)
                .saturating_add(conv_bf16);
            let st_bytes = 4 * (vh * hd * hd) as u64;
            gdn_state = gdn_state.saturating_add(st_bytes);
            gdn_state_snap = gdn_state_snap.saturating_add(match self.cached_states {
                crate::kernels::state_codec::CachedStates::Exact => st_bytes,
                crate::kernels::state_codec::CachedStates::Int8 => {
                    crate::kernels::state_codec::state_codec_layer_bytes(vh * hd, hd)
                        as u64
                }
            });
        }
        let gdn_live = gdn_conv.saturating_add(gdn_state);
        let gdn_snap = gdn_conv.saturating_add(gdn_state_snap);
        let pending =
            if self.mtp.is_some() { 4 * self.spec.dims.hidden_size as u64 } else { 0 };
        let df_ring = self.dflash2.as_ref().map_or(0u64, |df| {
            let full_slots = if df.config.has_full_attention() {
                let Ok(slots) = crate::dflash2::full_ring_slots_for_tokens(
                    capacity.max(df.config.sliding_window),
                ) else {
                    return u64::MAX;
                };
                slots
            } else {
                df.config.ring_slots
            };
            df.config
                .layer_sliding_window
                .iter()
                .map(|w| {
                    let slots =
                        if w.is_some() { df.config.ring_slots } else { full_slots };
                    (slots as u64).saturating_mul(
                        4 * df.config.num_key_value_heads as u64
                            * df.config.head_dim as u64,
                    )
                })
                .fold(0, u64::saturating_add)
        });
        crate::engine::memory::with_snapshots(
            kv.saturating_add(gdn_live.saturating_mul(2))
                .saturating_add(pending)
                .saturating_add(df_ring),
            gdn_snap.saturating_add(pending).saturating_add(df_ring),
            checkpoints,
        )
    }

    /// Under `--memory-limit-gb`: binary searches the longest context whose
    /// session (with `checkpoints` snapshots, growth to full capacity, and
    /// speculative lookahead) fits what `limit` leaves after `allocated` bytes
    /// (weights + scratch + optional ANE non-Vulkan memory).
    pub(crate) fn fit_context(
        &mut self,
        limit: u64,
        allocated: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let room = limit.saturating_sub(allocated);
        let max_ctx =
            self.spec.dims.max_position_embeddings.min(attention::MAX_SEQ) / 4 * 4;
        let mut lo = 0usize;
        let mut hi = max_ctx / 4;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let ctx_cand = mid * 4;
            if self.session_bytes_for(capacity_cap(ctx_cand), checkpoints) <= room {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let context = lo * 4;
        ensure!(
            context >= 4096,
            "--memory-limit-gb {:.1} leaves {:.2} GB after {:.1} GB of weights and scratch: a context \
             of {context} tokens (lily wants at least 4096)",
            limit as f64 / (1u64 << 30) as f64,
            room as f64 / 1e9,
            allocated as f64 / 1e9
        );
        self.context_cap = context;
        self.acquire_reserve =
            Some(self.session_bytes_for(capacity_cap(context), checkpoints));
        Ok(context)
    }

    /// Memory reserve required for session rotation on unconstrained loads
    /// (`None` when fitted under `--memory-limit-gb`).
    pub(crate) fn rotation_reserve(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> Option<usize> {
        if self.memory_limit.is_some() {
            return None;
        }
        let need = max_seq.checked_add(self.verify_max_drafts)?.checked_add(2)?;
        let capacity = need
            .checked_mul(2)?
            .checked_next_multiple_of(4)?
            .min(capacity_cap(self.context_cap));
        usize::try_from(self.session_bytes_for(capacity, checkpoints)).ok()
    }

    /// Persistence format key for `qwen35`/`qwen35moe` sessions (includes MTP
    /// checkpoint identity and `cached_states`). Returns `None` when DFlash2 is
    /// attached (DFlash2 sessions are not persisted).
    pub(crate) fn persistence_format_for(
        &self,
        arch: &str,
        kv: KvFormat,
    ) -> Option<String> {
        if self.dflash2.is_some() {
            return None;
        }
        let states_part = match self.cached_states {
            crate::kernels::state_codec::CachedStates::Exact => "",
            crate::kernels::state_codec::CachedStates::Int8 => ";states=int8",
        };
        let identity = format!(
            "{};spec={};os={};mtp={};rows={};kv={:?};hidden={};gdn={:?}{states_part}",
            self.checkpoint_id,
            self.spec_hash,
            std::env::consts::OS,
            self.mtp_checkpoint_id().unwrap_or("none"),
            self.prefill_chunk,
            self.kv_shapes,
            self.spec.dims.hidden_size,
            self.gdn_shapes,
        );
        let hash = crate::sha256::hex(&crate::sha256::sha256(identity.as_bytes()));
        let suffix = match self.cached_states {
            crate::kernels::state_codec::CachedStates::Exact => "",
            crate::kernels::state_codec::CachedStates::Int8 => "-int8",
        };
        Some(format!("qwen36-v1-{arch}-{}{suffix}-{hash}", kv.name()))
    }

    /// Builds the flat [`LayerStatePlan`] blueprint consumed by
    /// [`UnifiedState`]. Slots `0..self.kv_shapes.len()` hold append-only BF16
    /// linear KV caches and slots `self.kv_shapes.len()..` hold GDN recurrent
    /// state buffers.
    pub(crate) fn state_plans(&self) -> Vec<LayerStatePlan> {
        let mut plans =
            Vec::with_capacity(self.kv_shapes.len() + self.gdn_shapes.len());
        for &(kvh, hd) in &self.kv_shapes {
            plans.push(LayerStatePlan::LinearKv {
                kv_heads: kvh,
                head_dim: hd,
                format: self.kv_format,
            });
        }
        let with_alt = self.has_dflash2() || self.has_mtp();
        for &(qkv_dim, ck, vh, hd) in &self.gdn_shapes {
            plans.push(LayerStatePlan::Gdn {
                qkv_dim,
                conv_kernel: ck,
                v_heads: vh,
                head_dim: hd,
                with_alt,
            });
        }
        plans
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn dflash2_weights_mut(
        &mut self,
    ) -> Option<&mut crate::dflash2::DFlash2Weights> {
        self.dflash2.as_deref_mut()
    }
}

/// Converts one Q8_0 block (f16 scale, 32 int8) into a Q4_0 block (f16 scale,
/// 16 bytes of nibbles: value `j` low, `j + 16` high), matching llama.cpp's
/// `quantize_row_q4_0_ref`.
fn q8_0_to_q4_0(b: &[u8], out: &mut [u8]) {
    let d8 = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let x: [f32; 32] = std::array::from_fn(|i| d8 * f32::from(b[2 + i] as i8));
    let max =
        x.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    let q = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
    for j in 0..16 {
        out[2 + j] = q(x[j]) | (q(x[j + 16]) << 4);
    }
}

fn resolve_gguf_name(gguf: &Gguf, name: &str) -> String {
    if gguf.tensor(name).is_some() {
        name.to_string()
    } else {
        let with_w = format!("{name}.weight");
        if gguf.tensor(&with_w).is_some() { with_w } else { name.to_string() }
    }
}

/// The inline Nemotron draft block combines two ordinary trunk mixers at
/// the same layer index. Only the second norm has a different tensor name.
fn nemotron_mtp_ops(cfg: &crate::nemotron_h::Config) -> Result<Vec<GraphOp>> {
    let mut preset = crate::graph_ir::presets::nemotron_h_spec_from_config(cfg);
    let mut ops =
        preset.layer_templates.remove("attn").context("missing Nemotron attention")?;
    let mut moe =
        preset.layer_templates.remove("moe").context("missing Nemotron MoE")?;
    let Some(GraphOp::RmsNorm { weight, .. }) = moe.first_mut() else {
        bail!("missing Nemotron MoE norm");
    };
    *weight = "blk.{layer}.post_attention_norm.weight".into();
    ops.extend(moe);
    for op in &mut ops {
        match op {
            GraphOp::RmsNorm { input, .. } => *input = "mtp_x".into(),
            GraphOp::Add { a, output, .. } => {
                *a = "mtp_x".into();
                *output = "mtp_x".into();
            }
            _ => {}
        }
    }
    Ok(ops)
}

impl LoadedGraph {
    fn load_nemotron_mtp(
        &mut self,
        ctx: &MetalContext,
        g: &Gguf,
        mapped: gguf::Mapped,
        layer: LoadedLayer,
    ) -> Result<()> {
        let d = &self.spec.dims;
        let h = d.hidden_size;
        let kv = d.num_key_value_heads * d.head_dim;
        let name = |s: &str| format!("blk.{}.{s}.weight", d.num_layers);
        let norm_weight = |s: &str| -> Result<Tensor> {
            let t = mapped.f32(&name(s))?;
            ensure!(t.numel() == h, "wrong width for {s}");
            Ok(t)
        };
        let enorm = norm_weight("nextn.enorm")?;
        let hnorm = norm_weight("nextn.hnorm")?;
        let head_norm = load_gguf_norm_bf16(ctx, g, &name("nextn.shared_head_norm"))?;
        ensure!(head_norm.numel() == h, "wrong Transcribe MTP head norm width");
        let eps = g.f32("nemotron_h_moe.attention.layer_norm_epsilon")?;
        ensure!(eps.is_finite() && eps > 0.0, "invalid MTP LayerNorm epsilon");
        let Some(LoadedOp::RmsNorm { weight: attn_norm, .. }) = layer.ops.first()
        else {
            bail!("missing MTP attention norm");
        };
        let kv_weight = LinearWeights::Gguf(GgufLinear {
            parts: vec![
                load_gguf_qweight(g, &mapped, &name("attn_k"), kv, h)?,
                load_gguf_qweight(g, &mapped, &name("attn_v"), kv, h)?,
            ],
        });
        let eh_proj = LinearWeights::Gguf(GgufLinear {
            parts: vec![load_gguf_qweight(
                g,
                &mapped,
                &name("nextn.eh_proj"),
                h,
                2 * h,
            )?],
        });
        add_mtp_slots(&mut self.act_slots, collect_layer_act_slots(h, &layer));
        add_mtp_slots(
            &mut self.act_slots,
            vec![("mtp_xn".into(), h), ("mtp_k".into(), kv), ("mtp_v".into(), kv)],
        );
        self.mtp = Some(Box::new(MtpW {
            attn_norm: attn_norm.clone(),
            layer,
            kv_weight,
            norm: MtpNorm::Nemotron {
                zero_bias: Tensor::zeros(ctx, &[h], DType::BF16)?,
                eps,
            },
            eh_proj,
            enorm,
            hnorm,
            head_norm,
            kv_heads: d.num_key_value_heads,
            head_dim: d.head_dim,
            rope_dim: 0,
            rope_theta: 0.0,
            rms_eps: d.rms_norm_eps,
            mapped,
            checkpoint_id: format!("{}:nextn-nope-v1", self.checkpoint_id),
        }));
        Ok(())
    }
}

fn load_gguf_qweight(
    gguf: &Gguf,
    mapped: &gguf::Mapped,
    name: &str,
    out_rows: usize,
    in_cols: usize,
) -> Result<QWeight> {
    let resolved = resolve_gguf_name(gguf, name);
    let (_, _, info) = mapped.get(&resolved)?;
    ensure!(
        info.row_len() == in_cols && info.rows() == out_rows,
        "GGUF tensor {resolved}: [{}, {}] != expected [{in_cols}, {out_rows}]",
        info.row_len(),
        info.rows()
    );
    mapped.q(&resolved)
}

fn load_gguf_f32_vec(gguf: &Gguf, name: &str) -> Result<Vec<f32>> {
    let resolved = resolve_gguf_name(gguf, name);
    let info = gguf
        .require(&resolved)
        .with_context(|| format!("missing GGUF tensor {resolved}"))?;
    let total: usize = info.dims.iter().map(|&d| d as usize).product();
    let raw = gguf.read_bytes(info.offset, info.bytes as usize)?;
    let mut out = vec![0.0f32; total];
    gguf::dequantize(info.ty, &raw, &mut out)?;
    Ok(out)
}

/// Validates the companion Qwen3.5/3.6 MTP block (`blk.<il>`) in `g`:
/// required tensors present, expected ggml dimensions, supported types,
/// 32-byte offset alignment, and matching routed-expert gate/up types.
fn validate_mtp_gguf(
    g: &Gguf,
    c: &crate::qwen36::config::Config,
    il: usize,
) -> Result<()> {
    const ALIGNMENT: u64 = 32;
    const F32: &[GgmlType] = &[GgmlType::F32];
    const DENSE: &[GgmlType] = &[
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Nl,
        GgmlType::Bf16,
    ];
    let check_spec = |name: String, dims: &[usize], types: &[GgmlType]| -> Result<()> {
        let t = g.require(&name)?;
        let expected: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        ensure!(
            t.dims == expected,
            "tensor {name} has dimensions {:?}, MTP needs {expected:?}",
            t.dims
        );
        ensure!(
            types.contains(&t.ty),
            "tensor {name} is {}, MTP kernels expect one of {:?}",
            t.ty.name(),
            types.iter().map(|ty| ty.name()).collect::<Vec<_>>()
        );
        ensure!(
            t.offset.is_multiple_of(ALIGNMENT),
            "tensor {name} is at offset {}, not a multiple of {ALIGNMENT}",
            t.offset
        );
        Ok(())
    };
    let h = c.hidden;
    let n = |s: &str| format!("blk.{il}.{s}");
    check_spec(n("attn_norm.weight"), &[h], F32)?;
    check_spec(n("post_attention_norm.weight"), &[h], F32)?;
    check_spec(n("attn_q.weight"), &[h, c.q_gate()], DENSE)?;
    check_spec(n("attn_k.weight"), &[h, c.kv_width()], DENSE)?;
    check_spec(n("attn_v.weight"), &[h, c.kv_width()], DENSE)?;
    check_spec(n("attn_q_norm.weight"), &[c.head_dim], F32)?;
    check_spec(n("attn_k_norm.weight"), &[c.head_dim], F32)?;
    check_spec(n("attn_output.weight"), &[c.n_head * c.head_dim, h], DENSE)?;
    if c.is_moe() {
        check_spec(n("ffn_gate_inp.weight"), &[h, c.n_expert], F32)?;
        check_spec(n("ffn_gate_exps.weight"), &[h, c.ff_expert, c.n_expert], DENSE)?;
        check_spec(n("ffn_up_exps.weight"), &[h, c.ff_expert, c.n_expert], DENSE)?;
        check_spec(n("ffn_down_exps.weight"), &[c.ff_expert, h, c.n_expert], DENSE)?;
        check_spec(n("ffn_gate_inp_shexp.weight"), &[h], F32)?;
        check_spec(n("ffn_gate_shexp.weight"), &[h, c.ff_shared], DENSE)?;
        check_spec(n("ffn_up_shexp.weight"), &[h, c.ff_shared], DENSE)?;
        check_spec(n("ffn_down_shexp.weight"), &[c.ff_shared, h], DENSE)?;
        let g_ty = g.require(&n("ffn_gate_exps.weight"))?.ty;
        let u_ty = g.require(&n("ffn_up_exps.weight"))?.ty;
        ensure!(
            g_ty == u_ty,
            "MTP expert gate ({}) and up ({}) types must match",
            g_ty.name(),
            u_ty.name()
        );
    } else {
        check_spec(n("ffn_gate.weight"), &[h, c.ff_dense], DENSE)?;
        check_spec(n("ffn_up.weight"), &[h, c.ff_dense], DENSE)?;
        check_spec(n("ffn_down.weight"), &[c.ff_dense, h], DENSE)?;
    }
    check_spec(n("nextn.eh_proj.weight"), &[2 * h, h], DENSE)?;
    for s in ["enorm", "hnorm", "shared_head_norm"] {
        check_spec(n(&format!("nextn.{s}.weight")), &[h], F32)?;
    }
    Ok(())
}

fn load_gguf_norm_bf16(ctx: &MetalContext, gguf: &Gguf, name: &str) -> Result<Tensor> {
    let vals = load_gguf_f32_vec(gguf, name)?;
    let n = vals.len();
    Tensor::from_f32_as_bf16(ctx, &vals, &[n])
}

fn load_norm_bf16(
    _ctx: &MetalContext,
    loader: &Loader<'_>,
    name: &str,
) -> Result<Tensor> {
    let resolved = if loader.checkpoint().meta(name).is_some() {
        name.to_string()
    } else {
        format!("{name}.weight")
    };
    loader.tensor_bf16(&resolved)
}

fn is_plain_bf16_linear(w: &LinearWeights) -> bool {
    matches!(w, LinearWeights::Gguf(gw) if gw.parts.len() == 1 && gw.parts[0].ty == GgmlType::Bf16)
}

/// Reads a BF16, F16, or F32 safetensors tensor directly into host `Vec<f32>`
/// without losing precision to a BF16 round-trip.
fn load_f32_vec(loader: &Loader<'_>, name: &str) -> Result<Vec<f32>> {
    let resolved = if loader.checkpoint().meta(name).is_some() {
        name.to_string()
    } else {
        format!("{name}.weight")
    };
    loader.mark_consumed(&resolved);
    let ckpt = loader.checkpoint();
    let meta = ckpt
        .meta(&resolved)
        .with_context(|| format!("tensor {resolved} not in checkpoint"))?;
    let bytes = ckpt.read(&resolved)?;
    match meta.dtype {
        SafetensorsDType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()),
        SafetensorsDType::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect()),
        SafetensorsDType::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect()),
        ref other => {
            bail!("{resolved} has dtype {other:?}, expected BF16, F16, or F32")
        }
    }
}

/// Loads an MLX quantized linear weight, or widens an unquantized BF16/F16/F32
/// matrix to `GgmlType::F32` (matching `src/qwen36/mlx.rs` for MoE routers and
/// `shared_expert_gate`).
fn load_linear_f32_or_affine(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    base: &str,
    out_rows: usize,
    in_cols: usize,
) -> Result<LinearWeights> {
    if loader.checkpoint().meta(&format!("{base}.scales")).is_some() {
        let lw = loader.linear(&[base], in_cols)?;
        ensure!(
            lw.out_features() == out_rows && lw.in_features() == in_cols,
            "{base}: loaded [{}, {}] != expected [{out_rows}, {in_cols}]",
            lw.out_features(),
            lw.in_features()
        );
        return Ok(lw);
    }
    let w_name = format!("{base}.weight");
    let meta = loader
        .checkpoint()
        .meta(&w_name)
        .with_context(|| format!("missing tensor {w_name}"))?;
    ensure!(
        meta.shape.len() >= 2,
        "{w_name} shape {:?} must have rank >= 2",
        meta.shape
    );
    let rows: usize = meta.shape[..meta.shape.len() - 1].iter().product();
    let cols = *meta.shape.last().context("rank >= 2")?;
    ensure!(
        rows == out_rows && cols == in_cols,
        "{w_name}: [{rows}, {cols}] != expected [{out_rows}, {in_cols}]"
    );
    let vals = load_f32_vec(loader, &w_name)?;
    let t = Tensor::from_f32(ctx, &vals, &[out_rows, in_cols])?;
    let mut q = QWeight::new(t, GgmlType::F32, in_cols, out_rows)?;
    q.lora = loader.match_lora(&[(base, out_rows)], in_cols)?;
    Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }))
}

fn load_linear_any(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    bases: &[&str],
    out_rows: usize,
    in_cols: usize,
) -> Result<LinearWeights> {
    ensure!(!bases.is_empty(), "empty linear base list");
    let first_scales = format!("{}.scales", bases[0]);
    if loader.checkpoint().meta(&first_scales).is_some() {
        let lw = loader.linear(bases, in_cols)?;
        ensure!(
            lw.out_features() == out_rows && lw.in_features() == in_cols,
            "{}: loaded [{}, {}] != expected [{out_rows}, {in_cols}]",
            bases[0],
            lw.out_features(),
            lw.in_features()
        );
        return Ok(lw);
    }
    if bases.len() == 1 {
        let w_name = format!("{}.weight", bases[0]);
        let meta = loader
            .checkpoint()
            .meta(&w_name)
            .with_context(|| format!("missing tensor {w_name}"))?;
        if meta.dtype == SafetensorsDType::F32 {
            ensure!(
                meta.shape.len() >= 2,
                "{w_name} shape {:?} must have rank >= 2",
                meta.shape
            );
            let rows: usize = meta.shape[..meta.shape.len() - 1].iter().product();
            let cols = *meta.shape.last().context("rank >= 2")?;
            ensure!(
                rows == out_rows && cols == in_cols,
                "{w_name}: [{rows}, {cols}] != expected [{out_rows}, {in_cols}]"
            );
            loader.mark_consumed(&w_name);
            let raw = loader.checkpoint().read(&w_name)?;
            ensure!(
                raw.len() == out_rows * in_cols * 4,
                "{w_name}: byte len {} != expected {}",
                raw.len(),
                out_rows * in_cols * 4
            );
            let t = Tensor::from_bytes(ctx, &raw, &[out_rows, in_cols], DType::F32)?;
            let mut q = QWeight::new(t, GgmlType::F32, in_cols, out_rows)?;
            q.lora = loader.match_lora(&[(bases[0], out_rows)], in_cols)?;
            return Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }));
        }
        if meta.shape.len() > 2
            && matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
        {
            let rows: usize = meta.shape[..meta.shape.len() - 1].iter().product();
            let cols = *meta.shape.last().context("rank >= 2")?;
            ensure!(
                rows == out_rows && cols == in_cols,
                "{w_name}: [{rows}, {cols}] != expected [{out_rows}, {in_cols}]"
            );
            let t = loader.tensor_bf16(&w_name)?.view(0, &[out_rows, in_cols])?;
            let mut q = QWeight::new(t, GgmlType::Bf16, in_cols, out_rows)?;
            q.lora = loader.match_lora(&[(bases[0], out_rows)], in_cols)?;
            return Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }));
        }
        return loader.linear_bf16(bases[0], out_rows, in_cols);
    }
    // Concatenate multiple raw BF16/F16 matrices along the row dimension (converting F16 -> BF16).
    let buf = ctx.new_buffer(out_rows * in_cols * DType::BF16.size())?;
    let mut offset = 0usize;
    let mut lora_parts: Vec<(&str, usize)> = Vec::with_capacity(bases.len());
    for base in bases {
        let w_name = format!("{base}.weight");
        let meta = loader
            .checkpoint()
            .meta(&w_name)
            .with_context(|| format!("missing tensor {w_name}"))?;
        ensure!(
            matches!(meta.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{w_name} must be BF16 or F16, got {:?}",
            meta.dtype
        );
        let is_f16 = meta.dtype == SafetensorsDType::F16;
        let len = meta.byte_len();
        let part_rows: usize = meta.shape[..meta.shape.len() - 1].iter().product();
        lora_parts.push((base, part_rows));
        loader.mark_consumed(&w_name);
        loader.checkpoint().read_with(&w_name, |m| {
            let start = offset;
            // SAFETY: freshly allocated buffer; disjoint row range for each matrix.
            Ok(unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>().add(start),
                    m.byte_len(),
                )
            })
        })?;
        if is_f16 {
            // SAFETY: freshly allocated buffer; disjoint row range for this matrix.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>().add(offset),
                    len,
                )
            };
            crate::weights::f16_bytes_to_bf16_in_place(dst);
        }
        offset += len;
    }
    ensure!(offset == out_rows * in_cols * 2, "fused BF16 byte count mismatch");
    let t = Tensor::from_buffer(buf, &[out_rows, in_cols], DType::BF16)?;
    let mut q = QWeight::new(t, GgmlType::Bf16, in_cols, out_rows)?;
    q.lora = loader.match_lora(&lora_parts, in_cols)?;
    Ok(LinearWeights::Gguf(GgufLinear { parts: vec![q] }))
}

fn compute_checkpoint_id(label: &str, size_hint: u64, mtime_ns: u128) -> String {
    let mut h = crate::sha256::Sha256::new();
    h.update(label.as_bytes());
    h.update(&size_hint.to_le_bytes());
    h.update(&mtime_ns.to_le_bytes());
    let digest = h.finish();
    crate::sha256::hex(&digest)[..16].to_string()
}

fn compute_spec_hash(spec: &ModelGraphSpec) -> Result<String> {
    let bytes = serde_json::to_vec(spec)
        .context("serializing ModelGraphSpec for persistence hash")?;
    let digest = crate::sha256::sha256(&bytes);
    Ok(crate::sha256::hex(&digest)[..16].to_string())
}

fn shard_meta(path: &Path) -> (u64, u128) {
    match std::fs::metadata(path) {
        Ok(m) => {
            let t = m
                .modified()
                .ok()
                .and_then(|st| st.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            (m.len(), t)
        }
        Err(_) => (0, 0),
    }
}

fn shards_checkpoint_id(shards: &BTreeSet<&Path>, spec_name: &str) -> String {
    let mut h = crate::sha256::Sha256::new();
    h.update(spec_name.as_bytes());
    for shard in shards {
        let (size, mtime_ns) = shard_meta(shard);
        h.update(shard.display().to_string().as_bytes());
        h.update(&size.to_le_bytes());
        h.update(&mtime_ns.to_le_bytes());
    }
    let digest = h.finish();
    crate::sha256::hex(&digest)[..16].to_string()
}

fn path_checkpoint_id(path: &Path, spec_name: &str) -> String {
    let (size, mtime_ns) = shard_meta(path);
    let label = format!("{spec_name}:{}", path.display());
    compute_checkpoint_id(&label, size, mtime_ns)
}

fn permute_tensor_rows(
    ctx: &MetalContext,
    src: &Tensor,
    start_row: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    if v_heads == k_heads {
        return Ok(src.clone());
    }
    let shape = src.shape();
    let total_rows = shape[0];
    ensure!(total_rows > 0, "cannot permute 0 rows");
    let row_bytes = src.byte_len() / total_rows;
    let out = crate::qwen36::mlx::permute_head_rows_bytes(
        src.contents(),
        total_rows,
        row_bytes,
        start_row,
        k_heads,
        v_heads,
        head_dim,
    )?;
    Tensor::from_bytes(ctx, &out, shape, src.dtype())
}

fn permute_tensor_cols(
    ctx: &MetalContext,
    src: &Tensor,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    logical_cols: usize,
) -> Result<Tensor> {
    if v_heads == k_heads {
        return Ok(src.clone());
    }
    ensure!(
        src.shape().len() == 2,
        "column permute expects 2D tensor, got {:?}",
        src.shape()
    );
    ensure!(
        logical_cols == v_heads * head_dim,
        "column permute logical_cols {logical_cols} != {v_heads} * {head_dim}"
    );
    let rows = src.shape()[0];
    let stored_cols = src.shape()[1];
    ensure!(
        stored_cols.is_multiple_of(v_heads),
        "stored column count {stored_cols} not divisible by v_heads={v_heads}"
    );
    let head_bytes = (stored_cols / v_heads) * src.dtype().size();
    let out = crate::qwen36::mlx::permute_head_cols_bytes(
        src.contents(),
        rows,
        k_heads,
        v_heads,
        head_bytes,
    )?;
    Tensor::from_bytes(ctx, &out, src.shape(), src.dtype())
}

#[allow(clippy::too_many_arguments)]
fn can_permute_gdn_to_tiled(
    qkv: &LinearWeights,
    gate: &LinearWeights,
    alpha: &LinearWeights,
    beta: &LinearWeights,
    out: &LinearWeights,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
) -> bool {
    if head_dim != qwen36::GDN_DIM
        || conv_kernel != 4
        || k_heads == 0
        || !v_heads.is_multiple_of(k_heads)
    {
        return false;
    }
    if v_heads == k_heads {
        return true;
    }
    if !head_dim.is_multiple_of(32) {
        return false;
    }
    let row_ok = |w: &LinearWeights| match w {
        LinearWeights::Affine(_) => true,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && matches!(
                    gw.parts[0].ty,
                    GgmlType::Bf16 | GgmlType::F16 | GgmlType::F32
                )
        }
    };
    let out_ok = match out {
        LinearWeights::Affine(qw) => {
            head_dim.is_multiple_of(qw.group_size)
                && qw.codes.shape().len() == 2
                && qw.codes.shape()[1].is_multiple_of(v_heads)
                && qw.scales.shape().len() == 2
                && qw.scales.shape()[1].is_multiple_of(v_heads)
                && (qw.biases.numel() == 0
                    || (qw.biases.shape().len() == 2
                        && qw.biases.shape()[1].is_multiple_of(v_heads)))
        }
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && matches!(
                    gw.parts[0].ty,
                    GgmlType::Bf16 | GgmlType::F16 | GgmlType::F32
                )
                && gw.parts[0].row_bytes.is_multiple_of(v_heads)
        }
    };
    row_ok(qkv) && row_ok(gate) && row_ok(alpha) && row_ok(beta) && out_ok
}

fn permute_linear_rows(
    ctx: &MetalContext,
    w: LinearWeights,
    start_row: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<LinearWeights> {
    if v_heads == k_heads {
        return Ok(w);
    }
    match w {
        LinearWeights::Affine(qw) => {
            let codes = permute_tensor_rows(
                ctx, &qw.codes, start_row, k_heads, v_heads, head_dim,
            )?;
            let scales = permute_tensor_rows(
                ctx, &qw.scales, start_row, k_heads, v_heads, head_dim,
            )?;
            let biases = if qw.biases.numel() > 0 {
                permute_tensor_rows(
                    ctx, &qw.biases, start_row, k_heads, v_heads, head_dim,
                )?
            } else {
                qw.biases
            };
            let lora = qw
                .lora
                .as_ref()
                .map(|l| {
                    l.permute_gdn_out_rows(ctx, start_row, k_heads, v_heads, head_dim)
                })
                .transpose()?;
            Ok(LinearWeights::Affine(QuantWeights {
                codes,
                scales,
                biases,
                group_size: qw.group_size,
                bits: qw.bits,
                lora,
            }))
        }
        LinearWeights::Gguf(mut gw) => {
            ensure!(gw.parts.len() == 1, "expected single-part GDN linear weight");
            let q = gw.parts.remove(0);
            let permuted = crate::qwen36::mlx::permute_head_rows_bytes(
                q.t.contents(),
                q.rows,
                q.row_bytes,
                start_row,
                k_heads,
                v_heads,
                head_dim,
            )?;
            let new_t = Tensor::from_bytes(ctx, &permuted, q.t.shape(), q.t.dtype())?;
            let mut new_q = QWeight::new(new_t, q.ty, q.cols, q.rows)?;
            new_q.lora = q
                .lora
                .as_ref()
                .map(|l| {
                    l.permute_gdn_out_rows(ctx, start_row, k_heads, v_heads, head_dim)
                })
                .transpose()?;
            Ok(LinearWeights::Gguf(GgufLinear { parts: vec![new_q] }))
        }
    }
}

fn permute_linear_cols(
    ctx: &MetalContext,
    w: LinearWeights,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<LinearWeights> {
    if v_heads == k_heads {
        return Ok(w);
    }
    let logical_cols = v_heads * head_dim;
    match w {
        LinearWeights::Affine(qw) => {
            let codes = permute_tensor_cols(
                ctx,
                &qw.codes,
                k_heads,
                v_heads,
                head_dim,
                logical_cols,
            )?;
            let scales = permute_tensor_cols(
                ctx,
                &qw.scales,
                k_heads,
                v_heads,
                head_dim,
                logical_cols,
            )?;
            let biases = if qw.biases.numel() > 0 {
                permute_tensor_cols(
                    ctx,
                    &qw.biases,
                    k_heads,
                    v_heads,
                    head_dim,
                    logical_cols,
                )?
            } else {
                qw.biases
            };
            let lora = qw
                .lora
                .as_ref()
                .map(|l| l.permute_gdn_in_cols(ctx, k_heads, v_heads, head_dim))
                .transpose()?;
            Ok(LinearWeights::Affine(QuantWeights {
                codes,
                scales,
                biases,
                group_size: qw.group_size,
                bits: qw.bits,
                lora,
            }))
        }
        LinearWeights::Gguf(mut gw) => {
            ensure!(gw.parts.len() == 1, "expected single-part GDN out weight");
            let q = gw.parts.remove(0);
            ensure!(
                q.row_bytes.is_multiple_of(v_heads),
                "GDN out row_bytes {} not divisible by v_heads={v_heads}",
                q.row_bytes
            );
            let head_bytes = q.row_bytes / v_heads;
            let permuted = crate::qwen36::mlx::permute_head_cols_bytes(
                q.t.contents(),
                q.rows,
                k_heads,
                v_heads,
                head_bytes,
            )?;
            let new_t = Tensor::from_bytes(ctx, &permuted, q.t.shape(), q.t.dtype())?;
            let mut new_q = QWeight::new(new_t, q.ty, q.cols, q.rows)?;
            new_q.lora = q
                .lora
                .as_ref()
                .map(|l| l.permute_gdn_in_cols(ctx, k_heads, v_heads, head_dim))
                .transpose()?;
            Ok(LinearWeights::Gguf(GgufLinear { parts: vec![new_q] }))
        }
    }
}

fn permute_conv_to_tiled(
    conv_raw: Vec<f32>,
    conv_is_channel_major: &mut bool,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
) -> Result<Vec<f32>> {
    if v_heads == k_heads {
        return Ok(conv_raw);
    }
    let ch = (2 * k_heads + v_heads) * head_dim;
    ensure!(
        conv_raw.len() == ch * conv_kernel,
        "GDN conv weight len {} != ch({ch}) * conv_kernel({conv_kernel})",
        conv_raw.len()
    );
    let ck = if *conv_is_channel_major {
        conv_raw
    } else {
        let mut transposed = vec![0.0f32; ch * conv_kernel];
        for k in 0..conv_kernel {
            for c in 0..ch {
                transposed[c * conv_kernel + k] = conv_raw[k * ch + c];
            }
        }
        *conv_is_channel_major = true;
        transposed
    };
    let raw_bytes: Vec<u8> = ck.iter().flat_map(|v| v.to_le_bytes()).collect();
    let permuted = crate::qwen36::mlx::permute_head_rows_bytes(
        &raw_bytes,
        ch,
        conv_kernel * 4,
        2 * k_heads * head_dim,
        k_heads,
        v_heads,
        head_dim,
    )?;
    Ok(permuted
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn build_loaded_gdn(
    ctx: &MetalContext,
    qkv: LinearWeights,
    gate: LinearWeights,
    alpha: LinearWeights,
    beta: LinearWeights,
    out: LinearWeights,
    conv_raw: Vec<f32>,
    conv_is_channel_major: bool,
    ssm_a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
    eps: f32,
    ssm_a_is_neg_exp: bool,
    tiled_key_heads: bool,
) -> Result<LoadedGdn> {
    let qkv_dim = (2 * k_heads + v_heads) * head_dim;
    ensure!(
        conv_raw.len() == qkv_dim * conv_kernel,
        "GDN conv weight len {} != qkv_dim({qkv_dim}) * conv_kernel({conv_kernel})",
        conv_raw.len()
    );
    ensure!(
        ssm_a.len() == v_heads && dt_bias.len() == v_heads,
        "GDN ssm_a/dt_bias len mismatch for v_heads={v_heads}"
    );
    ensure!(
        norm_w.len() == head_dim,
        "GDN norm_w len {} != head_dim({head_dim})",
        norm_w.len()
    );
    let (conv_w_ck, conv_w_kc) = if conv_is_channel_major {
        let mut kc = vec![0.0f32; qkv_dim * conv_kernel];
        for c in 0..qkv_dim {
            for k in 0..conv_kernel {
                kc[k * qkv_dim + c] = conv_raw[c * conv_kernel + k];
            }
        }
        (conv_raw, kc)
    } else {
        let mut ck = vec![0.0f32; qkv_dim * conv_kernel];
        for k in 0..conv_kernel {
            for c in 0..qkv_dim {
                ck[c * conv_kernel + k] = conv_raw[k * qkv_dim + c];
            }
        }
        (ck, conv_raw)
    };
    let (ssm_a_neg_exp, a_log) = if ssm_a_is_neg_exp {
        let al = ssm_a.iter().map(|&a| (-a).max(1e-30).ln()).collect::<Vec<_>>();
        (ssm_a.clone(), al)
    } else {
        let ne = ssm_a.iter().map(|&a| -a.exp()).collect::<Vec<_>>();
        (ne, ssm_a.clone())
    };
    let conv_w_f32_ck = Tensor::from_f32(ctx, &conv_w_ck, &[qkv_dim, conv_kernel])?;
    let conv_w_bf16_kc =
        Tensor::from_f32_as_bf16(ctx, &conv_w_kc, &[conv_kernel, qkv_dim])?;
    let ssm_a_neg_exp_f32 = Tensor::from_f32(ctx, &ssm_a_neg_exp, &[v_heads])?;
    let a_log_f32 = Tensor::from_f32(ctx, &a_log, &[v_heads])?;
    let dt_bias_f32 = Tensor::from_f32(ctx, &dt_bias, &[v_heads])?;
    let dt_bias_bf16 = Tensor::from_f32_as_bf16(ctx, &dt_bias, &[v_heads])?;
    let norm_w_f32 = Tensor::from_f32(ctx, &norm_w, &[head_dim])?;
    Ok(LoadedGdn {
        qkv,
        gate,
        alpha,
        beta,
        out,
        conv_w_f32_ck,
        conv_w_bf16_kc,
        ssm_a_neg_exp_f32,
        a_log_f32,
        dt_bias_f32,
        dt_bias_bf16,
        norm_w_f32,
        conv_w: conv_w_kc,
        ssm_a,
        dt_bias,
        norm_w,
        k_heads,
        v_heads,
        head_dim,
        conv_kernel,
        eps,
        ssm_a_is_neg_exp,
        tiled_key_heads,
    })
}

impl crate::graph_ir::engine::ExecutorMemory for LoadedGraph {
    fn bytes_per_token(&self) -> usize {
        self.kv_shapes
            .iter()
            .map(|&(kvh, hd)| 2 * kvh * self.kv_format.row_bytes(hd))
            .sum()
    }

    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    fn weight_buffer_handles(&self) -> Vec<crate::metal::Buffer> {
        self.weight_buffers()
    }

    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> u64 {
        self.session_bytes_for(capacity, checkpoints)
    }

    fn cache_budget_floor(&self) -> usize {
        self.bytes_per_token().saturating_mul(256)
    }

    fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    fn kv_format_name(&self) -> &'static str {
        self.kv_format.name()
    }

    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/runner_nemotron_mtp.rs"]
mod nemotron_mtp_tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "../../../tests/unit/graph_ir/runner_load.rs"]
mod tests;
