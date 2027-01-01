//! Load native Gemma 4 safetensors. Keep quantization inference and the
//! consumed-tensor audit beside the reader that interprets each projection.

use super::*;
use crate::gemma4::mlx::parse_hf_dir;
use crate::safetensors::{Checkpoint, SafetensorsDType, TensorMeta};
use crate::weights::QuantWeights;
use half::{bf16, f16};
use std::cell::RefCell;
use std::collections::HashSet;
use std::fs::File;
use std::io::{Seek, SeekFrom};

/// Tensor name prefixes skipped cleanly when loading text-only MLX weights.
const SKIP_PREFIXES: &[&str] = &[
    "vision_tower.",
    "model.vision_tower.",
    "embed_vision.",
    "model.embed_vision.",
    "audio_tower.",
    "model.audio_tower.",
    "embed_audio.",
    "model.embed_audio.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "language_model.mtp.",
    "model.language_model.mtp.",
    "mtp.",
];

impl Gemma4GraphExec {
    /// Loads a native oMLX / MLX safetensors Gemma 4 checkpoint directory with
    /// full [`LoadOptions`] (affine 2/3/4/5/6/8-bit, MXFP8, BF16/F16/F32, PLE,
    /// MoE `switch_glu`, dense, shared KV, optional `gemma4-assistant` draft,
    /// ANE for unquantized dense layers, and `--memory-limit-gb` fitting).
    ///
    /// Native MLX directories reject `--mmproj`.
    pub(crate) fn load_mlx_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            options.mmproj.is_none() || options.vision != VisionMode::Off,
            "--mmproj cannot be combined with --vision off"
        );
        ensure!(
            options.mmproj.is_none(),
            "--mmproj is not supported for native MLX Gemma 4 directories"
        );
        ensure!(
            options.lora.is_none(),
            "--lora is currently supported for GGUF Gemma 4 checkpoints (not native MLX Gemma 4 directories yet)"
        );
        ensure!(
            spec.arch_family == GEMMA4_ARCH,
            "Gemma4GraphExec expected arch_family {GEMMA4_ARCH:?}, got {:?}",
            spec.arch_family
        );
        let hf = parse_hf_dir(dir)?;
        let mut cfg = hf.cfg;
        ensure!(
            spec.dims.num_layers == cfg.n_layer
                && spec.layer_schedule.len() == cfg.n_layer,
            "spec layer count ({} / schedule {}) does not match HF num_hidden_layers {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.n_layer
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden && spec.dims.vocab_size == cfg.vocab,
            "spec dims (hidden={}, vocab={}) do not match HF (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden,
            cfg.vocab
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.n_head,
            "spec num_attention_heads {} does not match HF {}",
            spec.dims.num_attention_heads,
            cfg.n_head
        );

        let ckpt = Checkpoint::open(dir)?;
        ensure!(
            !ckpt.names().any(|n| n.contains(".experts.gate_up_proj")),
            "Gemma 4 MLX directory {} uses raw-HF experts.gate_up_proj layout, expected switch_glu",
            dir.display()
        );
        let (pfx, head_pfx) = detect_prefixes(&ckpt)?;
        let checkpoint_id = dir_checkpoint_id(ctx, dir)?;
        let loader = MlxLoader::new(ctx, ckpt);

        let h = cfg.hidden;
        let embed = loader.qweight(&format!("{pfx}embed_tokens"), cfg.vocab, h)?;
        let lm_head = if hf.tie_word_embeddings {
            None
        } else {
            let base = format!("{head_pfx}lm_head");
            let alt = format!("{pfx}lm_head");
            let chosen = if loader.has_weight(&base) { base } else { alt };
            Some(loader.qweight(&chosen, cfg.vocab, h)?)
        };
        let output_norm = loader.f32(&format!("{pfx}norm.weight"), h)?;
        let rope_freqs = Tensor::from_f32(ctx, &hf.rope_freqs, &[hf.rope_freqs.len()])?;
        loader.track_buffer(&rope_freqs);
        let ones_scale = Tensor::from_f32(ctx, &[1.0], &[1])?;
        loader.track_buffer(&ones_scale);

        let ple = if cfg.has_ple() {
            Some(PleGlobalW {
                tok_embd: loader.qweight(
                    &format!("{pfx}embed_tokens_per_layer"),
                    cfg.vocab,
                    cfg.n_layer * cfg.ple_dim,
                )?,
                model_proj: loader.qweight(
                    &format!("{pfx}per_layer_model_projection"),
                    cfg.n_layer * cfg.ple_dim,
                    h,
                )?,
                proj_norm: loader.f32(
                    &format!("{pfx}per_layer_projection_norm.weight"),
                    cfg.ple_dim,
                )?,
            })
        } else {
            None
        };

        let mut kv_source = Vec::with_capacity(cfg.n_layer);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let names = extract_layer_names(spec, il)?;
            let src_il = names.kv_source_override.unwrap_or(cfg.kv_source[il]);
            ensure!(
                src_il == cfg.kv_source[il],
                "layer {il}: spec kv_source_layer {src_il} != HF kv_source {}",
                cfg.kv_source[il]
            );
            kv_source.push(src_il);

            let lp = format!("{pfx}layers.{il}");
            let d = cfg.head_dim_of(il);
            let qw = cfg.q_width(il);
            let kw = cfg.kv_width(il);
            let attn = format!("{lp}.self_attn");

            let q = loader.qweight(&format!("{attn}.q_proj"), qw, h)?;
            let q_norm = loader.f32(&format!("{attn}.q_norm.weight"), d)?;
            let (k, v, k_norm) = if cfg.has_kv(il) {
                let k_w = loader.qweight(&format!("{attn}.k_proj"), kw, h)?;
                let v_base = format!("{attn}.v_proj");
                let v_w = if loader.has_weight(&v_base) {
                    Some(loader.qweight(&v_base, kw, h)?)
                } else if !cfg.swa[il] && hf.attention_k_eq_v {
                    None
                } else {
                    bail!(
                        "layer {il}: missing {v_base}.weight (attention_k_eq_v={}, swa={})",
                        hf.attention_k_eq_v,
                        cfg.swa[il]
                    );
                };
                let kn = loader.f32(&format!("{attn}.k_norm.weight"), d)?;
                let k_ff =
                    (!cfg.swa[il] && v_w.is_none()).then_some(hf.rope_freqs.as_slice());
                cfg.k_rot[il] = k_rot_of(d, k_ff);
                (Some(k_w), v_w, Some(kn))
            } else {
                cfg.k_rot[il] = cfg.k_rot[cfg.kv_source[il]];
                (None, None, None)
            };
            let o = loader.qweight(&format!("{attn}.o_proj"), h, qw)?;

            let ff = cfg.ff_of(il);
            let mlp = format!("{lp}.mlp");
            let gate = loader.qweight(&format!("{mlp}.gate_proj"), ff, h)?;
            let up = loader.qweight(&format!("{mlp}.up_proj"), ff, h)?;
            let down = loader.qweight(&format!("{mlp}.down_proj"), h, ff)?;

            let moe = if cfg.is_moe() {
                let router =
                    loader.qweight(&format!("{lp}.router.proj"), cfg.n_expert, h)?;
                let r_scale = loader.read_f32_vec(&format!("{lp}.router.scale"), h)?;
                let inv_sqrt_h = 1.0 / (h as f32).sqrt();
                let rw_vec: Vec<f32> =
                    r_scale.iter().map(|&v| v * inv_sqrt_h).collect();
                let router_w = Tensor::from_f32(ctx, &rw_vec, &[h])?;
                loader.track_buffer(&router_w);
                let down_scale = loader
                    .f32(&format!("{lp}.router.per_expert_scale"), cfg.n_expert)?;
                let (gate_up_exps, down_exps) = loader.switch_glu_experts(
                    &format!("{lp}.experts.switch_glu"),
                    cfg.n_expert,
                    cfg.ff_expert,
                    h,
                )?;
                Some(MoeLayerW {
                    post_ffw_norm_1: loader
                        .f32(&format!("{lp}.post_feedforward_layernorm_1.weight"), h)?,
                    router,
                    router_w,
                    pre_ffw_norm_2: loader
                        .f32(&format!("{lp}.pre_feedforward_layernorm_2.weight"), h)?,
                    gate_up_exps,
                    down_exps,
                    slot_of: None,
                    n_slots: cfg.n_expert,
                    down_scale,
                    post_ffw_norm_2: loader
                        .f32(&format!("{lp}.post_feedforward_layernorm_2.weight"), h)?,
                })
            } else {
                None
            };

            let ple_layer = if cfg.has_ple() {
                Some(PleLayerW {
                    inp_gate: loader.qweight(
                        &format!("{lp}.per_layer_input_gate"),
                        cfg.ple_dim,
                        h,
                    )?,
                    proj: loader.qweight(
                        &format!("{lp}.per_layer_projection"),
                        h,
                        cfg.ple_dim,
                    )?,
                    post_norm: loader
                        .f32(&format!("{lp}.post_per_layer_input_norm.weight"), h)?,
                })
            } else {
                None
            };

            let out_scale_name = format!("{lp}.layer_scalar");
            let out_scale = if loader.ckpt.meta(&out_scale_name).is_some() {
                loader.f32_scalar(&out_scale_name)?
            } else {
                ones_scale.clone()
            };

            let rope_base =
                names.rope_base_override.unwrap_or_else(|| cfg.rope_base_of(il));
            layers.push(LayerW {
                attn_norm: loader.f32(&format!("{lp}.input_layernorm.weight"), h)?,
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                post_attn_norm: loader
                    .f32(&format!("{lp}.post_attention_layernorm.weight"), h)?,
                ffn_norm: loader
                    .f32(&format!("{lp}.pre_feedforward_layernorm.weight"), h)?,
                gate,
                up,
                down,
                moe,
                post_ffw_norm: loader
                    .f32(&format!("{lp}.post_feedforward_layernorm.weight"), h)?,
                ple: ple_layer,
                out_scale,
                rope_base,
            });
        }

        loader.finish()?;
        let stop_ids = tokenizer::stop_ids_from_dir(dir, &hf.eos_ids);
        let swa_ring_slots = ring_slots(&cfg);
        let embed_scale =
            spec.embeddings.embed_scale.unwrap_or((cfg.hidden as f32).sqrt());
        let softcap = spec.embeddings.logit_softcap.unwrap_or(cfg.softcap);
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        let mlx_buffers = loader.into_buffers();
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        );
        let effective_limit = options.memory_limit.map(|limit| {
            #[cfg(target_os = "linux")]
            let limit = crate::engine::memory::cap_limit_to_working_set(
                limit,
                ctx.recommended_working_set() as u64,
            );
            limit
        });

        let (loaded_draft, max_drafts, verify_max_rows, draft_min_prob) =
            Self::load_optional_draft(
                ctx,
                dir,
                &cfg,
                &kv_source,
                options,
                effective_limit,
                false,
            )?;

        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        let ane = {
            // `dequant_qweight_f32` only supports unquantized/GGUF weights;
            // enable ANE on MLX directories only when all dense projections
            // are unquantized BF16/F32.
            let dense_unquant = layers.iter().all(|l| {
                l.q.mlx.is_none()
                    && l.k.as_ref().is_none_or(|k| k.mlx.is_none())
                    && l.v.as_ref().is_none_or(|v| v.mlx.is_none())
                    && l.o.mlx.is_none()
                    && l.gate.mlx.is_none()
                    && l.up.mlx.is_none()
                    && l.down.mlx.is_none()
            });
            if dense_unquant {
                Self::maybe_load_ane(
                    ctx,
                    &cfg,
                    &layers,
                    effective_limit,
                    checkpoints,
                    swa_ring_slots,
                    verify_max_rows,
                    None,
                )
            } else {
                None
            }
        };

        let mut model = Self {
            cfg,
            kv_source,
            checkpoint_id,
            mapped: None,
            mlx_buffers,
            stop_ids,
            layers,
            embed,
            lm_head,
            ple,
            output_norm,
            rope_freqs: Some(rope_freqs),
            embed_scale,
            softcap,
            swa_ring_slots,
            prefill_rows: PREFILL_CHUNK,
            // This loader keeps every expert resident.
            layer_group: 0,
            verify_max_rows,
            draft: loaded_draft,
            vision: MultimodalTower::None,
            drafts: max_drafts,
            draft_min_prob,
            memory_limit: effective_limit,
            acquire_reserve: None,
            context_cap,
            expert_cache: None,
            q8x: false,
            q8x_experts: false,
            xh_experts: !ctx.g16(),
            #[cfg(target_os = "linux")]
            ane,
        };
        if let Some(limit) = model.memory_limit {
            fit_with_ane_fallback(
                &mut model,
                "gemma4 ane",
                |m| Self::fit_memory_limit(m, ctx, limit, checkpoints, "gemma4 mlx"),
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
        }
        Ok(model)
    }
}

/// Detects the text-model prefix (`"language_model.model."`,
/// `"model.language_model."`, or `"model."`) and matching `lm_head` prefix.
fn detect_prefixes(ckpt: &Checkpoint) -> Result<(&'static str, &'static str)> {
    if ckpt.meta("language_model.model.embed_tokens.weight").is_some() {
        Ok(("language_model.model.", "language_model."))
    } else if ckpt.meta("model.language_model.embed_tokens.weight").is_some() {
        Ok(("model.language_model.", "model.language_model."))
    } else if ckpt.meta("model.embed_tokens.weight").is_some() {
        Ok(("model.", ""))
    } else {
        bail!(
            "Gemma 4 MLX checkpoint has neither language_model.model.embed_tokens.weight, \
             model.language_model.embed_tokens.weight, nor model.embed_tokens.weight"
        )
    }
}

/// Computes a stable identity tag from `config.json` and shard generations
/// (dev, inode, ctime, size) so in-place re-conversions invalidate disk cache.
fn dir_checkpoint_id(ctx: &MetalContext, dir: &Path) -> Result<String> {
    let mut key = Vec::new();
    key.extend_from_slice(b"gemma4-mlx-v1:");
    let cfg_bytes = std::fs::read(dir.join("config.json"))
        .with_context(|| format!("reading {}/config.json", dir.display()))?;
    key.extend_from_slice(&crate::sha256::sha256(&cfg_bytes));
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| {
            let n = e.file_name();
            let s = n.to_string_lossy();
            s.ends_with(".safetensors") || s == "model.safetensors.index.json"
        })
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let meta = entry.metadata()?;
        key.extend_from_slice(entry.file_name().to_string_lossy().as_bytes());
        key.extend_from_slice(&meta.len().to_le_bytes());
        key.extend_from_slice(checkpoint::file_generation(&path)?.as_bytes());
    }
    let hash = crate::sha256::hex(&crate::sha256::sha256(&key));
    let id = format!("gemma4-mlx-{hash}");
    #[cfg(target_os = "linux")]
    let id = format!("{id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
    #[cfg(not(target_os = "linux"))]
    let _ = ctx;
    Ok(id)
}

/// Infers MLX affine `(bits, group_size)` from packed `U32` width and
/// `[rows, groups]` scale/bias shapes, enforcing `mlx_f32`'s supported domain.
fn infer_affine_spec(
    name: &str,
    packed_words: usize,
    scale_shape: &[usize],
    bias_shape: &[usize],
    rows: usize,
    cols: usize,
) -> Result<(usize, usize)> {
    ensure!(
        cols > 0 && cols.is_multiple_of(32),
        "{name}: affine in_features {cols} must be a positive multiple of 32"
    );
    let num = packed_words
        .checked_mul(32)
        .with_context(|| format!("{name}: packed_words {packed_words} overflow"))?;
    ensure!(
        num.is_multiple_of(cols),
        "{name}: packed width {packed_words} U32 words does not match in_features={cols}"
    );
    let bits = num / cols;
    ensure!(
        matches!(bits, 2 | 3 | 4 | 5 | 6 | 8),
        "{name}: inferred affine bits={bits} not supported (expected 2, 3, 4, 5, 6, or 8)"
    );
    ensure!(
        scale_shape == bias_shape && scale_shape.len() == 2 && scale_shape[0] == rows,
        "{name}: scales {scale_shape:?} / biases {bias_shape:?} must both be [{rows}, groups]"
    );
    let groups = scale_shape[1];
    ensure!(
        groups > 0 && cols.is_multiple_of(groups),
        "{name}: in_features {cols} not divisible by groups={groups}"
    );
    let gs = cols / groups;
    ensure!(
        matches!(gs, 32 | 64 | 128),
        "{name}: inferred affine group_size={gs} not supported (expected 32, 64, or 128)"
    );
    Ok((bits, gs))
}

struct MlxLoader<'a> {
    ctx: &'a MetalContext,
    ckpt: Checkpoint,
    consumed: RefCell<HashSet<String>>,
    buffers: RefCell<Vec<Buffer>>,
}

impl<'a> MlxLoader<'a> {
    fn new(ctx: &'a MetalContext, ckpt: Checkpoint) -> Self {
        Self {
            ctx,
            ckpt,
            consumed: RefCell::new(HashSet::new()),
            buffers: RefCell::new(Vec::new()),
        }
    }

    fn has_weight(&self, base: &str) -> bool {
        self.ckpt.meta(&format!("{base}.weight")).is_some()
    }

    fn track_buffer(&self, t: &Tensor) {
        self.buffers.borrow_mut().push(t.shared_buffer());
    }

    fn into_buffers(self) -> Vec<Buffer> {
        self.buffers.into_inner()
    }

    fn require(&self, name: &str) -> Result<&TensorMeta> {
        self.ckpt
            .meta(name)
            .with_context(|| format!("missing tensor {name} in Gemma 4 MLX checkpoint"))
    }

    fn mark(&self, name: &str) {
        self.consumed.borrow_mut().insert(name.to_string());
    }

    fn read_to_buffer(
        &self,
        name: &str,
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        self.mark(name);
        let meta = self.require(name)?;
        let buf = self.ctx.new_buffer(meta.byte_len())?;
        self.ckpt.read_with(name, |m| {
            // SAFETY: freshly allocated shared buffer of exactly `m.byte_len()` bytes.
            Ok(unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>(),
                    m.byte_len(),
                )
            })
        })?;
        self.buffers.borrow_mut().push(buf.clone());
        Tensor::from_buffer(buf, shape, dtype)
    }

    fn read_bf16_to_buffer(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.mark(name);
        let meta = self.require(name)?;
        match meta.dtype {
            SafetensorsDType::BF16 => self.read_to_buffer(name, shape, DType::BF16),
            SafetensorsDType::F16 => {
                let buf = self.ctx.new_buffer(meta.byte_len())?;
                self.ckpt.read_with(name, |m| {
                    // SAFETY: freshly allocated shared buffer of exactly `m.byte_len()` bytes.
                    Ok(unsafe {
                        core::slice::from_raw_parts_mut(
                            buf.contents().as_ptr().cast::<u8>(),
                            m.byte_len(),
                        )
                    })
                })?;
                // SAFETY: freshly allocated buffer not yet shared with the GPU.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        buf.contents().as_ptr().cast::<u8>(),
                        meta.byte_len(),
                    )
                };
                crate::weights::f16_bytes_to_bf16_in_place(dst);
                self.buffers.borrow_mut().push(buf.clone());
                Tensor::from_buffer(buf, shape, DType::BF16)
            }
            ref other => bail!("{name} has dtype {other:?}, expected BF16 or F16"),
        }
    }

    fn read_f32_vec(&self, name: &str, expected_numel: usize) -> Result<Vec<f32>> {
        self.mark(name);
        let meta = self.require(name)?;
        let numel: usize = meta.shape.iter().product();
        ensure!(
            numel == expected_numel,
            "{name} has shape {:?} ({numel} elems), expected {expected_numel}",
            meta.shape
        );
        let raw = self.ckpt.read(name)?;
        match meta.dtype {
            SafetensorsDType::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            SafetensorsDType::BF16 => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            SafetensorsDType::F16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            ref other => {
                bail!("{name} has dtype {other:?}, expected F32, BF16, or F16")
            }
        }
    }

    fn f32(&self, name: &str, expected_len: usize) -> Result<Tensor> {
        let meta = self.require(name)?;
        ensure!(
            meta.shape == [expected_len],
            "{name} has shape {:?}, expected [{expected_len}]",
            meta.shape
        );
        let vals = self.read_f32_vec(name, expected_len)?;
        let t = Tensor::from_f32(self.ctx, &vals, &[expected_len])?;
        self.track_buffer(&t);
        Ok(t)
    }

    fn f32_scalar(&self, name: &str) -> Result<Tensor> {
        let meta = self.require(name)?;
        ensure!(
            meta.shape.is_empty() || meta.shape == [1],
            "{name} has shape {:?}, expected scalar [] or [1]",
            meta.shape
        );
        let vals = self.read_f32_vec(name, 1)?;
        let t = Tensor::from_f32(self.ctx, &vals, &[1])?;
        self.track_buffer(&t);
        Ok(t)
    }

    /// Loads one 2D linear matrix (`[rows, cols]`): MLX affine, OCP MXFP8, or
    /// unquantized BF16/F16/F32.
    fn qweight(&self, base: &str, rows: usize, cols: usize) -> Result<QWeight> {
        let w_name = format!("{base}.weight");
        let s_name = format!("{base}.scales");
        let b_name = format!("{base}.biases");
        if let Some(sm) = self.ckpt.meta(&s_name) {
            if self.ckpt.meta(&b_name).is_none() && sm.dtype == SafetensorsDType::U8 {
                let qw = self.load_mxfp8_2d(&w_name, &s_name, rows, cols)?;
                return QWeight::from_mlx(qw);
            }
            let qw = self.load_affine_2d(&w_name, &s_name, &b_name, rows, cols)?;
            return QWeight::from_mlx(qw);
        }
        let wm = self.require(&w_name)?;
        ensure!(
            wm.shape == [rows, cols],
            "{w_name} has shape {:?}, expected [{rows}, {cols}]",
            wm.shape
        );
        let (t, ty) = match wm.dtype {
            SafetensorsDType::BF16 => (
                self.read_to_buffer(&w_name, &[rows, cols], DType::BF16)?,
                GgmlType::Bf16,
            ),
            SafetensorsDType::F16 => {
                (self.read_bf16_to_buffer(&w_name, &[rows, cols])?, GgmlType::Bf16)
            }
            SafetensorsDType::F32 => (
                self.read_to_buffer(&w_name, &[rows, cols], DType::F32)?,
                GgmlType::F32,
            ),
            ref other => bail!("{w_name} has unsupported unquantized dtype {other:?}"),
        };
        QWeight::new(t, ty, cols, rows)
    }

    fn load_affine_2d(
        &self,
        w_name: &str,
        s_name: &str,
        b_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<QuantWeights> {
        let wm = self.require(w_name)?;
        let sm = self.require(s_name)?;
        let bm = self.require(b_name)?;
        ensure!(
            wm.dtype == SafetensorsDType::U32,
            "{w_name} must be U32, got {:?}",
            wm.dtype
        );
        ensure!(
            matches!(sm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
                && matches!(bm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{s_name}/{b_name} must be BF16 or F16, got {:?}/{:?}",
            sm.dtype,
            bm.dtype
        );
        ensure!(
            wm.shape.len() == 2 && wm.shape[0] == rows,
            "{w_name} shape {:?}, expected [{rows}, packed]",
            wm.shape
        );
        let (bits, gs) = infer_affine_spec(
            w_name,
            wm.shape[1],
            sm.shape.as_slice(),
            bm.shape.as_slice(),
            rows,
            cols,
        )?;
        let codes = self.read_to_buffer(w_name, &[rows, wm.shape[1]], DType::U32)?;
        let scales = self.read_bf16_to_buffer(s_name, &[rows, cols / gs])?;
        let biases = self.read_bf16_to_buffer(b_name, &[rows, cols / gs])?;
        Ok(QuantWeights { codes, scales, biases, group_size: gs, bits, lora: None })
    }

    fn load_mxfp8_2d(
        &self,
        w_name: &str,
        s_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<QuantWeights> {
        let wm = self.require(w_name)?;
        let sm = self.require(s_name)?;
        ensure!(
            cols.is_multiple_of(32),
            "{w_name}: MXFP8 cols {cols} not divisible by 32"
        );
        let w_words = cols / 4;
        let s_cols = cols / 32;
        ensure!(
            wm.shape.len() == 2 && wm.shape[0] == rows,
            "{w_name} shape {:?}, expected [{rows}, {w_words}|{cols}]",
            wm.shape
        );
        match wm.dtype {
            SafetensorsDType::U32 => ensure!(
                wm.shape[1] == w_words,
                "{w_name} U32 cols {} != expected {w_words}",
                wm.shape[1]
            ),
            SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => ensure!(
                wm.shape[1] == cols,
                "{w_name} byte cols {} != expected {cols}",
                wm.shape[1]
            ),
            ref other => {
                bail!("{w_name}: MXFP8 codes must be U32/U8/F8E4M3, got {other:?}")
            }
        }
        ensure!(
            sm.dtype == SafetensorsDType::U8 && sm.shape == [rows, s_cols],
            "{s_name}: MXFP8 scales must be U8 [{rows}, {s_cols}], got {:?} {:?}",
            sm.dtype,
            sm.shape
        );
        let codes = self.read_to_buffer(w_name, &[rows, w_words], DType::U32)?;
        let scales = self.read_to_buffer(s_name, &[rows, s_cols], DType::I8)?;
        let biases = Tensor::zeros(self.ctx, &[rows, 0], DType::BF16)?;
        self.track_buffer(&biases);
        Ok(QuantWeights { codes, scales, biases, group_size: 32, bits: 8, lora: None })
    }

    /// Streams two 3D `[E, ff, cols]` expert tensors (`gate_proj`, `up_proj`)
    /// directly into a single interleaved `[E * 2 * ff, cols]` GPU buffer
    /// (for each expert `e`: its `ff` gate rows followed by its `ff` up rows).
    #[allow(clippy::too_many_arguments)]
    fn interleave_3d_to_buffer(
        &self,
        g_name: &str,
        u_name: &str,
        n_expert: usize,
        ff: usize,
        cols: usize,
        elem_size: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        self.mark(g_name);
        self.mark(u_name);
        let gm = self.require(g_name)?;
        let um = self.require(u_name)?;
        let expert_bytes = ff
            .checked_mul(cols)
            .and_then(|v| v.checked_mul(elem_size))
            .context("expert byte size overflow")?;
        let total_bytes = n_expert
            .checked_mul(2)
            .and_then(|v| v.checked_mul(expert_bytes))
            .context("interleaved gate_up byte size overflow")?;
        ensure!(
            gm.byte_len() == n_expert * expert_bytes
                && um.byte_len() == n_expert * expert_bytes,
            "{g_name}/{u_name} byte size mismatch ({}/{}, expected {})",
            gm.byte_len(),
            um.byte_len(),
            n_expert * expert_bytes
        );

        let buf = self.ctx.new_buffer(total_bytes)?;
        let mut g_file = File::open(gm.shard())
            .with_context(|| format!("opening {}", gm.shard().display()))?;
        let mut u_file = File::open(um.shard())
            .with_context(|| format!("opening {}", um.shard().display()))?;
        g_file.seek(SeekFrom::Start(gm.start()))?;
        u_file.seek(SeekFrom::Start(um.start()))?;

        let g_is_f16 = dtype == DType::BF16 && gm.dtype == SafetensorsDType::F16;
        let u_is_f16 = dtype == DType::BF16 && um.dtype == SafetensorsDType::F16;
        let base = buf.contents().as_ptr().cast::<u8>();
        for e in 0..n_expert {
            let g_off = (2 * e) * expert_bytes;
            let u_off = (2 * e + 1) * expert_bytes;
            // SAFETY: freshly allocated buffer of `total_bytes`; each expert's
            // gate and up slices are strictly disjoint.
            let g_dst = unsafe {
                core::slice::from_raw_parts_mut(base.add(g_off), expert_bytes)
            };
            g_file
                .read_exact(g_dst)
                .with_context(|| format!("reading {g_name} expert {e}"))?;
            if g_is_f16 {
                crate::weights::f16_bytes_to_bf16_in_place(g_dst);
            }
            let u_dst = unsafe {
                core::slice::from_raw_parts_mut(base.add(u_off), expert_bytes)
            };
            u_file
                .read_exact(u_dst)
                .with_context(|| format!("reading {u_name} expert {e}"))?;
            if u_is_f16 {
                crate::weights::f16_bytes_to_bf16_in_place(u_dst);
            }
        }
        self.buffers.borrow_mut().push(buf.clone());
        Tensor::from_buffer(buf, &[n_expert * 2 * ff, cols], dtype)
    }

    /// Loads `experts.switch_glu.{gate_proj, up_proj, down_proj}` as fused
    /// `gate_up: [E * 2 * ff, H]` and `down: [E * H, ff]` [`QWeight`]s.
    fn switch_glu_experts(
        &self,
        base: &str,
        n_expert: usize,
        ff: usize,
        hidden: usize,
    ) -> Result<(QWeight, QWeight)> {
        let g_base = format!("{base}.gate_proj");
        let u_base = format!("{base}.up_proj");
        let d_base = format!("{base}.down_proj");

        let gate_up = {
            let gw = format!("{g_base}.weight");
            let uw = format!("{u_base}.weight");
            let gs = format!("{g_base}.scales");
            let us = format!("{u_base}.scales");
            let gb = format!("{g_base}.biases");
            let ub = format!("{u_base}.biases");
            if let Some(gsm) = self.ckpt.meta(&gs) {
                let usm = self.require(&us)?;
                let gwm = self.require(&gw)?;
                let uwm = self.require(&uw)?;
                ensure!(
                    gwm.shape.len() == 3
                        && gwm.shape[0] == n_expert
                        && gwm.shape[1] == ff
                        && uwm.shape == gwm.shape
                        && gwm.dtype == uwm.dtype
                        && gsm.dtype == usm.dtype
                        && gsm.shape == usm.shape,
                    "{g_base}/{u_base} 3D shapes/dtypes do not match"
                );
                if self.ckpt.meta(&gb).is_none() && gsm.dtype == SafetensorsDType::U8 {
                    ensure!(
                        self.ckpt.meta(&ub).is_none(),
                        "{g_base} is MXFP8 but {ub} exists"
                    );
                    ensure!(
                        hidden.is_multiple_of(32),
                        "MXFP8 hidden {hidden} not multiple of 32"
                    );
                    let w_words = hidden / 4;
                    let s_cols = hidden / 32;
                    match gwm.dtype {
                        SafetensorsDType::U32 => ensure!(gwm.shape[2] == w_words),
                        SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => {
                            ensure!(gwm.shape[2] == hidden)
                        }
                        ref other => bail!(
                            "{gw}: MXFP8 codes must be U32/U8/F8E4M3, got {other:?}"
                        ),
                    }
                    ensure!(
                        gsm.shape == [n_expert, ff, s_cols],
                        "{gs} shape {:?}, expected [{n_expert}, {ff}, {s_cols}]",
                        gsm.shape
                    );
                    let codes = self.interleave_3d_to_buffer(
                        &gw,
                        &uw,
                        n_expert,
                        ff,
                        w_words,
                        4,
                        DType::U32,
                    )?;
                    let scales = self.interleave_3d_to_buffer(
                        &gs,
                        &us,
                        n_expert,
                        ff,
                        s_cols,
                        1,
                        DType::I8,
                    )?;
                    let biases =
                        Tensor::zeros(self.ctx, &[n_expert * 2 * ff, 0], DType::BF16)?;
                    self.track_buffer(&biases);
                    QWeight::from_mlx(QuantWeights {
                        codes,
                        scales,
                        biases,
                        group_size: 32,
                        bits: 8,
                        lora: None,
                    })?
                } else {
                    let gbm = self.require(&gb)?;
                    let ubm = self.require(&ub)?;
                    ensure!(
                        gwm.dtype == SafetensorsDType::U32
                            && matches!(
                                gsm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && matches!(
                                gbm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && matches!(
                                ubm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && gbm.shape == gsm.shape
                            && ubm.shape == usm.shape,
                        "{g_base}/{u_base}: affine scales/biases must be matching BF16/F16"
                    );
                    let (bits, group_size) = infer_affine_spec(
                        &gw,
                        gwm.shape[2],
                        &[n_expert * ff, gsm.shape[2]],
                        &[n_expert * ff, gbm.shape[2]],
                        n_expert * ff,
                        hidden,
                    )?;
                    let s_cols = hidden / group_size;
                    let codes = self.interleave_3d_to_buffer(
                        &gw,
                        &uw,
                        n_expert,
                        ff,
                        gwm.shape[2],
                        4,
                        DType::U32,
                    )?;
                    let scales = self.interleave_3d_to_buffer(
                        &gs,
                        &us,
                        n_expert,
                        ff,
                        s_cols,
                        2,
                        DType::BF16,
                    )?;
                    let biases = self.interleave_3d_to_buffer(
                        &gb,
                        &ub,
                        n_expert,
                        ff,
                        s_cols,
                        2,
                        DType::BF16,
                    )?;
                    QWeight::from_mlx(QuantWeights {
                        codes,
                        scales,
                        biases,
                        group_size,
                        bits,
                        lora: None,
                    })?
                }
            } else {
                let gwm = self.require(&gw)?;
                let uwm = self.require(&uw)?;
                ensure!(
                    gwm.shape == [n_expert, ff, hidden]
                        && uwm.shape == [n_expert, ff, hidden]
                        && gwm.dtype == uwm.dtype,
                    "{gw}/{uw} shapes {:?}/{:?}, expected [{n_expert}, {ff}, {hidden}]",
                    gwm.shape,
                    uwm.shape
                );
                let (dt, ty, elem) = match gwm.dtype {
                    SafetensorsDType::BF16 | SafetensorsDType::F16 => {
                        (DType::BF16, GgmlType::Bf16, 2)
                    }
                    SafetensorsDType::F32 => (DType::F32, GgmlType::F32, 4),
                    ref other => bail!("{gw} unsupported dtype {other:?}"),
                };
                let t = self.interleave_3d_to_buffer(
                    &gw, &uw, n_expert, ff, hidden, elem, dt,
                )?;
                QWeight::new(t, ty, hidden, n_expert * 2 * ff)?
            }
        };

        let down = {
            let dw = format!("{d_base}.weight");
            let ds = format!("{d_base}.scales");
            let db = format!("{d_base}.biases");
            let dwm = self.require(&dw)?;
            ensure!(
                dwm.shape.len() == 3
                    && dwm.shape[0] == n_expert
                    && dwm.shape[1] == hidden,
                "{dw} shape {:?}, expected [{n_expert}, {hidden}, packed]",
                dwm.shape
            );
            let flat_rows = n_expert * hidden;
            if let Some(dsm) = self.ckpt.meta(&ds) {
                ensure!(
                    dsm.shape.len() == 3
                        && dsm.shape[0] == n_expert
                        && dsm.shape[1] == hidden,
                    "{ds} shape {:?}, expected [{n_expert}, {hidden}, groups]",
                    dsm.shape
                );
                if self.ckpt.meta(&db).is_none() && dsm.dtype == SafetensorsDType::U8 {
                    ensure!(ff.is_multiple_of(32), "MXFP8 ff {ff} not multiple of 32");
                    let w_words = ff / 4;
                    let s_cols = ff / 32;
                    match dwm.dtype {
                        SafetensorsDType::U32 => ensure!(dwm.shape[2] == w_words),
                        SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => {
                            ensure!(dwm.shape[2] == ff)
                        }
                        ref other => bail!(
                            "{dw}: MXFP8 codes must be U32/U8/F8E4M3, got {other:?}"
                        ),
                    }
                    ensure!(
                        dsm.shape[2] == s_cols,
                        "{ds} cols {} != {s_cols}",
                        dsm.shape[2]
                    );
                    let codes =
                        self.read_to_buffer(&dw, &[flat_rows, w_words], DType::U32)?;
                    let scales =
                        self.read_to_buffer(&ds, &[flat_rows, s_cols], DType::I8)?;
                    let biases = Tensor::zeros(self.ctx, &[flat_rows, 0], DType::BF16)?;
                    self.track_buffer(&biases);
                    QWeight::from_mlx(QuantWeights {
                        codes,
                        scales,
                        biases,
                        group_size: 32,
                        bits: 8,
                        lora: None,
                    })?
                } else {
                    let dbm = self.require(&db)?;
                    ensure!(
                        dwm.dtype == SafetensorsDType::U32
                            && matches!(
                                dsm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && matches!(
                                dbm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && dbm.shape == dsm.shape,
                        "{d_base}: affine scales/biases must be matching BF16/F16"
                    );
                    let (bits, group_size) = infer_affine_spec(
                        &dw,
                        dwm.shape[2],
                        &[flat_rows, dsm.shape[2]],
                        &[flat_rows, dbm.shape[2]],
                        flat_rows,
                        ff,
                    )?;
                    let s_cols = ff / group_size;
                    let codes = self.read_to_buffer(
                        &dw,
                        &[flat_rows, dwm.shape[2]],
                        DType::U32,
                    )?;
                    let scales = self.read_bf16_to_buffer(&ds, &[flat_rows, s_cols])?;
                    let biases = self.read_bf16_to_buffer(&db, &[flat_rows, s_cols])?;
                    QWeight::from_mlx(QuantWeights {
                        codes,
                        scales,
                        biases,
                        group_size,
                        bits,
                        lora: None,
                    })?
                }
            } else {
                ensure!(
                    dwm.shape[2] == ff,
                    "{dw} shape {:?}, expected [{n_expert}, {hidden}, {ff}]",
                    dwm.shape
                );
                let (t, ty) = match dwm.dtype {
                    SafetensorsDType::BF16 => (
                        self.read_to_buffer(&dw, &[flat_rows, ff], DType::BF16)?,
                        GgmlType::Bf16,
                    ),
                    SafetensorsDType::F16 => (
                        self.read_bf16_to_buffer(&dw, &[flat_rows, ff])?,
                        GgmlType::Bf16,
                    ),
                    SafetensorsDType::F32 => (
                        self.read_to_buffer(&dw, &[flat_rows, ff], DType::F32)?,
                        GgmlType::F32,
                    ),
                    ref other => bail!("{dw} unsupported dtype {other:?}"),
                };
                QWeight::new(t, ty, ff, flat_rows)?
            }
        };

        ensure!(
            gate_up.mlx.is_some() == down.mlx.is_some(),
            "{base}: gate_up and down must both be MLX-quantized or both unquantized"
        );
        Ok((gate_up, down))
    }

    fn finish(&self) -> Result<()> {
        let consumed = self.consumed.borrow();
        let mut unexpected: Vec<&str> = self
            .ckpt
            .names()
            .filter(|n| {
                !consumed.contains(*n)
                    && !SKIP_PREFIXES.iter().any(|p| n.starts_with(p))
            })
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort_unstable();
            let sample: Vec<&str> = unexpected.iter().take(12).copied().collect();
            bail!(
                "Gemma 4 MLX checkpoint has {} unconsumed tensor(s), starting with {sample:?}",
                unexpected.len()
            );
        }
        Ok(())
    }
}
