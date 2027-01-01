//! Map Gemma 4 GGUF tensors and bind routed expert slabs. Only the
//! resident weight set belongs in the mapping when experts stream from disk.

use super::*;
use crate::experts::expert_store::GgufExpertStore;
use crate::graph_ir::spec::strip_weight_suffix;

/// Returns true for routed expert weight tensors that can be streamed from SSD
/// through an [`ExpertCache`].
fn is_routed_expert_tensor(name: &str) -> bool {
    name.ends_with(".ffn_gate_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
}

/// Resolves a spec tensor reference (with or without trailing `.weight`) to an
/// exact GGUF tensor name.
fn resolve_optional_name(gguf: &Gguf, raw: &str) -> Option<String> {
    if gguf.tensor(raw).is_some() {
        return Some(raw.to_string());
    }
    let base = strip_weight_suffix(raw);
    if base != raw && gguf.tensor(base).is_some() {
        return Some(base.to_string());
    }
    let with_weight = format!("{base}.weight");
    if gguf.tensor(&with_weight).is_some() {
        return Some(with_weight);
    }
    None
}

/// Resolves a required spec tensor reference to an exact GGUF tensor name.
fn resolve_tensor_name(gguf: &Gguf, raw: &str, role: &str) -> Result<String> {
    resolve_optional_name(gguf, raw)
        .with_context(|| format!("GGUF has no tensor for {role} (spec name {raw:?})"))
}

/// Loads a required `QWeight` and checks its `(cols, rows)` shape.
fn load_q_checked(
    mapped: &Mapped,
    name: &str,
    expected_cols: usize,
    expected_rows: usize,
) -> Result<QWeight> {
    let w = mapped.q(name)?;
    ensure!(
        w.cols == expected_cols && w.rows == expected_rows,
        "{name} has shape [cols={}, rows={}], expected [cols={expected_cols}, rows={expected_rows}]",
        w.cols,
        w.rows
    );
    Ok(w)
}

/// Loads a required F32 tensor and checks its element count.
fn load_f32_checked(
    mapped: &Mapped,
    name: &str,
    expected_len: usize,
) -> Result<Tensor> {
    let t = mapped.f32(name)?;
    ensure!(
        t.numel() == expected_len,
        "{name} has {} elements, expected {expected_len}",
        t.numel()
    );
    Ok(t)
}

impl Gemma4GraphExec {
    /// Opens and zero-copy maps a Gemma 4 GGUF using the validated
    /// [`ModelGraphSpec`]'s tensor names, layer schedule, and dimensions with
    /// default [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, &LoadOptions::default())
    }

    /// Opens and zero-copy maps a Gemma 4 GGUF with full [`LoadOptions`]
    /// (optional `mmproj` vision/audio tower, `gemma4-assistant` draft model,
    /// memory limit, and Linux H16/H17 ANE prefill accelerator).
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            options.mmproj.is_none() || options.vision != VisionMode::Off,
            "--mmproj cannot be combined with --vision off"
        );
        ensure!(
            spec.arch_family == GEMMA4_ARCH,
            "Gemma4GraphExec expected arch_family {GEMMA4_ARCH:?}, got {:?}",
            spec.arch_family
        );
        let cfg = Config::from_gguf(gguf)?;
        ensure!(
            spec.dims.num_layers == cfg.n_layer
                && spec.layer_schedule.len() == cfg.n_layer,
            "spec layer count ({} / schedule {}) does not match GGUF block_count {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.n_layer
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden && spec.dims.vocab_size == cfg.vocab,
            "spec dims (hidden={}, vocab={}) do not match GGUF (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden,
            cfg.vocab
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.n_head,
            "spec num_attention_heads {} does not match GGUF {}",
            spec.dims.num_attention_heads,
            cfg.n_head
        );
        if spec.dims.tie_word_embeddings {
            ensure!(
                gguf.tensor("output.weight").is_none(),
                "spec ties embeddings, but GGUF contains untied output.weight"
            );
        }

        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        );
        let explicit_slots = plan::explicit_slots(options);
        let mut effective_limit = plan::memory_limit(
            ctx,
            &gguf.path,
            options.memory_limit,
            options.mmproj.as_deref(),
        );

        // Decide before mapping whether a MoE checkpoint needs SSD expert
        // streaming (`--expert-slots` / `LILY_EXPERT_SLOTS`, or an explicit or
        // auto-derived memory limit too tight to hold all routed experts
        // resident alongside non-expert weights, scratch, and a minimum
        // 4096-token session). Dense checkpoints cannot stream experts, so an
        // auto-derived limit is dropped for them (explicit `--memory-limit-gb`
        // still applies).
        let stream_store = if explicit_slots.is_some() || effective_limit.is_some() {
            if cfg.is_moe() {
                let store = GgufExpertStore::open_fused_gate_up(
                    gguf,
                    cfg.n_layer,
                    cfg.n_expert,
                    cfg.ff_expert,
                    cfg.hidden,
                )?;
                let non_expert_bytes: u64 = gguf
                    .tensors
                    .iter()
                    .filter(|t| !is_routed_expert_tensor(&t.name))
                    .map(|t| t.bytes)
                    .sum();
                let swa_est = ring_slots(&cfg);
                let min_session = session_peak_with_ring(
                    &cfg,
                    capacity_cap(4096),
                    checkpoints,
                    swa_est,
                )
                .saturating_add(4096u64.saturating_mul(partial_bytes_per_token(&cfg)));
                let min_scratch = (256u64 << 20).saturating_add(PASS_ARENAS as u64);
                let need_streaming = explicit_slots.is_some()
                    || effective_limit.is_some_and(|limit| {
                        non_expert_bytes
                            .saturating_add(store.total_expert_bytes())
                            .saturating_add(min_scratch)
                            .saturating_add(min_session)
                            > limit
                    });
                if need_streaming { Some(store) } else { None }
            } else {
                if options.memory_limit.is_none() {
                    effective_limit = None;
                }
                None
            }
        } else {
            None
        };
        if options.memory_limit.is_none()
            && let Some(limit) = effective_limit
        {
            eprintln!(
                "gemma4: auto memory limit {:.1} GiB ({:.1} GB) from available RAM / GPU working set",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
            );
        }

        let skip_routed_experts = stream_store.is_some() && cfg.is_moe();
        let generation = checkpoint::file_generation(&gguf.path)?;
        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(std::rc::Rc::new))
            .transpose()?;
        let mapped = if skip_routed_experts {
            Mapped::map_only(ctx, gguf, |t| !is_routed_expert_tensor(&t.name))?
        } else {
            Mapped::map(ctx, gguf)?
        }
        .with_lora(lora_set.clone());
        // Placeholder tiny 1-byte tensor used only when `skip_routed_experts` is
        // true; replaced with the ExpertCache slab views before any pass runs.
        let placeholder_q = |ty: GgmlType, cols: usize| -> Result<QWeight> {
            let t = Tensor::zeros(ctx, &[1], DType::I8)?;
            Ok(QWeight {
                t,
                ty,
                cols,
                rows: 0,
                row_bytes: 0,
                layout: QWeightLayout::RowMajor,
                mlx: None,
                lora: None,
                reduction: Default::default(),
            })
        };
        let h = cfg.hidden;
        let ones_scale = Tensor::from_f32(ctx, &[1.0], &[1])?;

        let embed_name =
            resolve_tensor_name(gguf, &spec.embeddings.embed_tokens, "embed_tokens")?;
        let embed = load_q_checked(&mapped, &embed_name, h, cfg.vocab)?;

        let lm_head = if !spec.dims.tie_word_embeddings {
            match &spec.embeddings.lm_head {
                Some(raw) => {
                    let name = resolve_tensor_name(gguf, raw, "lm_head")?;
                    Some(load_q_checked(&mapped, &name, h, cfg.vocab)?)
                }
                None => None,
            }
        } else {
            None
        };

        let output_norm_name =
            resolve_tensor_name(gguf, &spec.embeddings.final_norm, "final_norm")?;
        let output_norm = load_f32_checked(&mapped, &output_norm_name, h)?;

        let rope_freqs =
            if let Some(name) = resolve_optional_name(gguf, "rope_freqs.weight") {
                Some(load_f32_checked(&mapped, &name, cfg.head_dim / 2)?)
            } else {
                None
            };

        let ple = if cfg.has_ple() {
            let total_ple = cfg.ple_dim * cfg.n_layer;
            Some(PleGlobalW {
                tok_embd: load_q_checked(
                    &mapped,
                    "per_layer_token_embd.weight",
                    total_ple,
                    cfg.vocab,
                )?,
                model_proj: load_q_checked(
                    &mapped,
                    "per_layer_model_proj.weight",
                    h,
                    total_ple,
                )?,
                proj_norm: load_f32_checked(
                    &mapped,
                    "per_layer_proj_norm.weight",
                    cfg.ple_dim,
                )?,
            })
        } else {
            None
        };

        let mut kv_source = Vec::with_capacity(cfg.n_layer);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut spec_rope_freqs: Option<String> = None;
        for il in 0..cfg.n_layer {
            let names = extract_layer_names(spec, il)?;
            if spec_rope_freqs.is_none() {
                spec_rope_freqs = names.rope_freqs.clone();
            }
            let src_il = names.kv_source_override.unwrap_or(cfg.kv_source[il]);
            ensure!(
                src_il == cfg.kv_source[il],
                "layer {il}: spec kv_source_layer {src_il} != GGUF kv_source {}",
                cfg.kv_source[il]
            );
            kv_source.push(src_il);

            let d = cfg.head_dim_of(il);
            let qw = cfg.q_width(il);
            let kw = cfg.kv_width(il);
            let ff = cfg.ff_of(il);
            let rope_base =
                names.rope_base_override.unwrap_or_else(|| cfg.rope_base_of(il));

            let attn_norm_name =
                resolve_tensor_name(gguf, &names.attn_norm, "attn_norm")?;
            let q_name = resolve_tensor_name(gguf, &names.q, "attn_q")?;
            let o_name = resolve_tensor_name(gguf, &names.o, "attn_output")?;
            let q_norm_name = resolve_tensor_name(gguf, &names.q_norm, "attn_q_norm")?;
            let post_attn_norm_name = resolve_tensor_name(
                gguf,
                &names.post_attn_norm,
                "post_attention_norm",
            )?;
            let ffn_norm_name = resolve_tensor_name(gguf, &names.ffn_norm, "ffn_norm")?;
            let gate_name = resolve_tensor_name(gguf, &names.gate, "ffn_gate")?;
            let up_name = resolve_tensor_name(gguf, &names.up, "ffn_up")?;
            let down_name = resolve_tensor_name(gguf, &names.down, "ffn_down")?;
            let post_ffw_norm_name =
                resolve_tensor_name(gguf, &names.post_ffw_norm, "post_ffw_norm")?;

            let (k_w, v_w, k_norm) = if cfg.has_kv(il) {
                let k_name = resolve_tensor_name(gguf, &names.k, "attn_k")?;
                let k_norm_name =
                    resolve_tensor_name(gguf, &names.k_norm, "attn_k_norm")?;
                let v_w = if let Some(v_name) = resolve_optional_name(gguf, &names.v) {
                    Some(load_q_checked(&mapped, &v_name, h, kw)?)
                } else {
                    ensure!(
                        !cfg.swa[il],
                        "layer {il}: sliding-window layer missing attn_v.weight"
                    );
                    None
                };
                (
                    Some(load_q_checked(&mapped, &k_name, h, kw)?),
                    v_w,
                    Some(load_f32_checked(&mapped, &k_norm_name, d)?),
                )
            } else {
                (None, None, None)
            };

            let moe = if cfg.is_moe() {
                let e = cfg.n_expert;
                let router_name =
                    resolve_tensor_name(gguf, &names.router, "ffn_gate_inp")?;
                let router_scale_name =
                    resolve_optional_name(gguf, &names.router_scale)
                        .or_else(|| {
                            resolve_optional_name(
                                gguf,
                                &format!("blk.{il}.ffn_gate_inp.scale.weight"),
                            )
                        })
                        .with_context(|| {
                            format!(
                                "GGUF has no tensor for layer {il} ffn_gate_inp.scale"
                            )
                        })?;
                let down_scale_name = resolve_optional_name(gguf, &names.down_scale)
                    .or_else(|| {
                        resolve_optional_name(
                            gguf,
                            &format!("blk.{il}.ffn_down_exps.scale.weight"),
                        )
                    })
                    .with_context(|| {
                        format!("GGUF has no tensor for layer {il} ffn_down_exps.scale")
                    })?;
                let gate_up_name =
                    resolve_tensor_name(gguf, &names.gate_up_exps, "ffn_gate_up_exps")?;
                let down_exps_name =
                    resolve_tensor_name(gguf, &names.down_exps, "ffn_down_exps")?;
                let post_ffw_norm_1_name = resolve_tensor_name(
                    gguf,
                    &names.post_ffw_norm_1,
                    "post_ffw_norm_1",
                )?;
                let pre_ffw_norm_2_name =
                    resolve_tensor_name(gguf, &names.pre_ffw_norm_2, "pre_ffw_norm_2")?;
                let post_ffw_norm_2_name = resolve_tensor_name(
                    gguf,
                    &names.post_ffw_norm_2,
                    "post_ffw_norm_2",
                )?;

                let scale_vals =
                    load_f32_checked(&mapped, &router_scale_name, h)?.to_f32()?;
                let inv_sqrt_h = 1.0 / (h as f32).sqrt();
                let router_w_vals: Vec<f32> =
                    scale_vals.iter().map(|&v| v * inv_sqrt_h).collect();

                let (gate_up_exps, down_exps) = if skip_routed_experts {
                    ensure!(
                        is_routed_expert_tensor(&gate_up_name)
                            && is_routed_expert_tensor(&down_exps_name),
                        "layer {il}: streaming routed experts requires canonical names, got {gate_up_name:?} and {down_exps_name:?}"
                    );
                    let gu_info = gguf.require(&gate_up_name)?;
                    let dn_info = gguf.require(&down_exps_name)?;
                    (
                        placeholder_q(gu_info.ty, gu_info.row_len())?,
                        placeholder_q(dn_info.ty, dn_info.row_len())?,
                    )
                } else {
                    (
                        load_q_checked(
                            &mapped,
                            &gate_up_name,
                            h,
                            2 * cfg.ff_expert * e,
                        )?,
                        load_q_checked(&mapped, &down_exps_name, cfg.ff_expert, h * e)?,
                    )
                };

                Some(MoeLayerW {
                    post_ffw_norm_1: load_f32_checked(
                        &mapped,
                        &post_ffw_norm_1_name,
                        h,
                    )?,
                    router: load_q_checked(&mapped, &router_name, h, e)?,
                    router_w: Tensor::from_f32(ctx, &router_w_vals, &[h])?,
                    pre_ffw_norm_2: load_f32_checked(&mapped, &pre_ffw_norm_2_name, h)?,
                    gate_up_exps,
                    down_exps,
                    slot_of: None,
                    n_slots: e,
                    down_scale: load_f32_checked(&mapped, &down_scale_name, e)?,
                    post_ffw_norm_2: load_f32_checked(
                        &mapped,
                        &post_ffw_norm_2_name,
                        h,
                    )?,
                })
            } else {
                None
            };

            let ple_layer = if cfg.has_ple() {
                let inp_gate_name =
                    resolve_tensor_name(gguf, &names.ple_inp_gate, "inp_gate")?;
                let proj_name = resolve_tensor_name(gguf, &names.ple_proj, "proj")?;
                let post_norm_name =
                    resolve_tensor_name(gguf, &names.ple_post_norm, "post_norm")?;
                Some(PleLayerW {
                    inp_gate: load_q_checked(&mapped, &inp_gate_name, h, cfg.ple_dim)?,
                    proj: load_q_checked(&mapped, &proj_name, cfg.ple_dim, h)?,
                    post_norm: load_f32_checked(&mapped, &post_norm_name, h)?,
                })
            } else {
                None
            };

            let out_scale = if let Some(scale_name) =
                resolve_optional_name(gguf, &names.out_scale)
            {
                load_f32_checked(&mapped, &scale_name, 1)?
            } else {
                ones_scale.clone()
            };

            layers.push(LayerW {
                attn_norm: load_f32_checked(&mapped, &attn_norm_name, h)?,
                q: load_q_checked(&mapped, &q_name, h, qw)?,
                k: k_w,
                v: v_w,
                o: load_q_checked(&mapped, &o_name, qw, h)?,
                q_norm: load_f32_checked(&mapped, &q_norm_name, d)?,
                k_norm,
                post_attn_norm: load_f32_checked(&mapped, &post_attn_norm_name, h)?,
                ffn_norm: load_f32_checked(&mapped, &ffn_norm_name, h)?,
                gate: load_q_checked(&mapped, &gate_name, h, ff)?,
                up: load_q_checked(&mapped, &up_name, h, ff)?,
                down: load_q_checked(&mapped, &down_name, ff, h)?,
                moe,
                post_ffw_norm: load_f32_checked(&mapped, &post_ffw_norm_name, h)?,
                ple: ple_layer,
                out_scale,
                rope_base,
            });
        }

        let rope_freqs = match spec_rope_freqs.as_deref() {
            Some(raw) => {
                let name = resolve_tensor_name(gguf, raw, "rope_freqs")?;
                Some(load_f32_checked(&mapped, &name, cfg.head_dim / 2)?)
            }
            None => rope_freqs,
        };

        // G16 GPUs (M4) keep their own Q5_K GEMVs (`gemv_g16.comp`); non-G16
        // GPUs (M5 Max) use the int8 `q8x` activation fast path for Q5_K MoE
        // projections and f16 `xh` activations for IQ2_XXS/IQ4_NL experts.
        let q8x = cfg.is_moe()
            && !ctx.g16()
            && layers
                .first()
                .is_some_and(|l| l.q.mlx.is_none() && l.q.ty == GgmlType::Q5K);
        let q8x_experts = !ctx.g16()
            && layers.first().and_then(|l| l.moe.as_ref()).is_some_and(|m| {
                m.gate_up_exps.mlx.is_none() && m.gate_up_exps.ty == GgmlType::Q5K
            });

        // Load companion `mmproj` (vision + audio) before sizing ANE, the SSD
        // expert slab, or fitting `--memory-limit-gb` so its Vulkan-mapped
        // buffers are counted in `ctx.current_allocated()`.
        let (vision, _mmproj_path) =
            Self::load_mmproj_if_enabled(ctx, &gguf.path, cfg.hidden, options)?;
        let has_nc_vision = cfg.vision_non_causal() && vision.has_non_causal_vision();
        let swa_ring_slots = ring_slots_for(&cfg, has_nc_vision);
        let embed_scale =
            spec.embeddings.embed_scale.unwrap_or((cfg.hidden as f32).sqrt());
        let softcap = spec.embeddings.logit_softcap.unwrap_or(cfg.softcap);
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        let checkpoint_id = checkpoint::checkpoint_identity(gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let checkpoint_id = if let Some(ref lora) = lora_set {
            lora.finish()?;
            format!("{checkpoint_id};lora={}", lora.identity())
        } else {
            checkpoint_id
        };
        let stop_ids = tokenizer::stop_ids(gguf).unwrap_or_else(|_| {
            if spec.dims.eos_token_ids.is_empty() {
                vec![cfg.eos]
            } else {
                spec.dims.eos_token_ids.clone()
            }
        });

        let (loaded_draft, max_drafts, verify_max_rows, draft_min_prob) =
            Self::load_optional_draft(
                ctx,
                &gguf.path,
                &cfg,
                &kv_source,
                options,
                effective_limit,
                stream_store.is_some(),
            )?;

        // Load optional H16/H17 ANE prefill accelerator before sizing the SSD
        // expert slab so total ANE resident RAM (Vulkan surfaces + non-Vulkan
        // kernel HWX/snapshot memory) is accounted cleanly against
        // `--memory-limit-gb`.
        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        let ane = if options.lora.is_some() {
            None
        } else {
            let skip_auto_ane = ane_auto
                && stream_store.as_ref().is_some_and(|store| {
                    let Some(limit) = effective_limit else {
                        return false;
                    };
                    let used = ctx.current_allocated() as u64;
                    let min_session = session_peak_with_ring(
                        &cfg,
                        capacity_cap(4096),
                        checkpoints,
                        swa_ring_slots,
                    )
                    .saturating_add(
                        4096u64.saturating_mul(partial_bytes_per_token(&cfg)),
                    );
                    let min_scratch = (384u64 << 20).saturating_add(PASS_ARENAS as u64);
                    let avail = limit.saturating_sub(
                        used.saturating_add(min_scratch).saturating_add(min_session),
                    );
                    // Under tight SSD expert streaming (< 75% of routed experts
                    // fit resident), stealing RAM from the GPU expert slab for
                    // ANE increases SSD misses on both prefill and decode while
                    // Borealis already hides the dense GeGLU MLP behind SSD
                    // expert reads. Keep the full headroom for resident experts
                    // unless the user explicitly sets `LILY_ANE_PREFILL`.
                    avail.saturating_mul(4)
                        < store.total_expert_bytes().saturating_mul(3)
                });
            if skip_auto_ane {
                eprintln!(
                    "gemma4 ane: skipped under tight SSD expert streaming (<75% resident); set LILY_ANE_PREFILL to force"
                );
                None
            } else {
                Self::maybe_load_ane(
                    ctx,
                    &cfg,
                    &layers,
                    effective_limit,
                    checkpoints,
                    swa_ring_slots,
                    verify_max_rows,
                    stream_store.as_ref().map(|s| s.min_slab_bytes()),
                )
            }
        };

        let mut model = Self {
            cfg,
            kv_source,
            checkpoint_id,
            mapped: Some(mapped),
            mlx_buffers: Vec::new(),
            stop_ids,
            layers,
            embed,
            lm_head,
            ple,
            output_norm,
            rope_freqs,
            embed_scale,
            softcap,
            swa_ring_slots,
            prefill_rows: PREFILL_CHUNK,
            layer_group: 0,
            verify_max_rows,
            draft: loaded_draft,
            vision,
            drafts: max_drafts,
            draft_min_prob,
            memory_limit: effective_limit,
            acquire_reserve: None,
            context_cap,
            expert_cache: None,
            q8x,
            q8x_experts,
            xh_experts: !ctx.g16(),
            #[cfg(target_os = "linux")]
            ane,
        };
        // A layer-major prefill, for experts that miss their slots.
        #[cfg(target_os = "linux")]
        let runs_ane = model.ane.is_some();
        #[cfg(not(target_os = "linux"))]
        let runs_ane = false;
        let mut group = layer_major::configured_group_rows();
        if runs_ane || model.cfg.has_ple() {
            group = 0;
        }
        let streams = layer_major::group_bytes(group, model.cfg.hidden);
        if let Some(store) = stream_store {
            let resident =
                (ctx.current_allocated() + model.ane_non_vulkan_bytes()) as u64;
            // On M4 Air (2026-12-09), 1024 rows cut SSD sweeps per 1.6K
            // prompt by 33-50% for ~180 MiB of extra scratch. Prefer that
            // width while the minimum slab still fits.
            let slab = SlabPlan {
                explicit_slots,
                limit: model.memory_limit,
                resident: resident.saturating_add(PASS_ARENAS as u64),
                full_rows: PREFILL_CHUNK,
                max_seq: options.session_context.map(|s| s.max_seq),
            };
            let mut slots = slab.slots(
                &store,
                &mut model,
                |m, rows| {
                    m.prefill_rows = rows;
                    let scratch =
                        plan::scratch_bytes(ctx, ctx.current_allocated(), || {
                            m.new_batch_scratch(ctx, 1)
                        });
                    m.prefill_rows = PREFILL_CHUNK;
                    scratch
                },
                |m, tokens| {
                    (m.session_peak(capacity_cap(tokens), checkpoints) as u64)
                        .saturating_add(
                            (tokens as u64)
                                .saturating_mul(partial_bytes_per_token(&m.cfg)),
                        )
                },
            )?;
            if store.slab_bytes(&slots) >= store.total_expert_bytes() {
                group = 0;
            } else if group > 0 && explicit_slots.is_none() {
                // The streams come out of the planned slots, so the run width
                // and the context stay what they were.
                match layer_major::slots_beside_group(&store, &slots, streams) {
                    Some(fewer) => {
                        slots = fewer;
                        model.layer_group = group;
                    }
                    None => group = 0,
                }
            }
            let target_ctx = options
                .session_context
                .map(|s| s.max_seq)
                .unwrap_or(model.context_cap)
                .min(model.context_cap)
                .max(4096.min(model.context_cap));
            let kv_reserved =
                model.session_peak(capacity_cap(target_ctx), checkpoints) as u64;
            let vision_reserved = match model.vision_tower() {
                Some(VisionTower::Loaded { bytes, .. }) => {
                    (bytes as u64).clamp(64 << 20, 256 << 20)
                }
                _ => 0,
            };
            let borrow_budget = BorrowBudget {
                total_budget_bytes: model
                    .memory_limit
                    .unwrap_or(ctx.recommended_working_set() as u64),
                fixed_resident_bytes: resident.saturating_add(PASS_ARENAS as u64),
                kv_reserved_bytes: kv_reserved,
                vision_reserved_bytes: vision_reserved,
                safety_margin_bytes: 0,
            };
            let cache = ExpertCacheBuilder::from_options(&gguf.path, options)
                .with_borrow_budget(borrow_budget)
                .build_fused(
                    ctx,
                    store,
                    model.memory_limit,
                    model.cfg.n_expert_used,
                    &slots,
                    "gemma4",
                )?;
            model.attach_expert_cache(cache)?;
        }
        if let Some(limit) = model.memory_limit {
            let (_, allocated, context) = fit_with_ane_fallback(
                &mut model,
                "gemma4 ane",
                |m| Self::fit_memory_limit(m, ctx, limit, checkpoints, "gemma4"),
                |m, _| {
                    #[cfg(target_os = "linux")]
                    if ane_auto && m.ane.is_some() {
                        m.ane = None;
                        return true;
                    }
                    let _ = m;
                    false
                },
            )?;
            // Slots asked for by number stay as they are: the streams then
            // take context, down to what the run width was chosen for.
            if model.expert_cache.is_some() && group > 0 && model.layer_group == 0 {
                match model.fit_context(limit, allocated + streams, checkpoints) {
                    Ok(left) if left >= context.min(RUN_CONTEXT) => {
                        model.layer_group = group;
                        eprintln!(
                            "gemma4: prompts run layer by layer in groups of {group} \
                             tokens, {:.2} GB of them leave contexts of up to {left} tokens",
                            streams as f64 / 1e9
                        );
                    }
                    _ => {
                        model.fit_context(limit, allocated, checkpoints)?;
                    }
                }
            }
        } else if model.expert_cache.is_some() {
            model.layer_group = group;
        }
        Ok(model)
    }
}
