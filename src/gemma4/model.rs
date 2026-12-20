//! Gemma 4 on the GPU: weights mapped read-only from the GGUF, the
//! per-session K/V caches, and the forward pass over up to
//! [`PREFILL_ROWS`] consecutive tokens (decode is one row; verify passes
//! up to [`MAX_ROWS`]).
//!
//! The graph is llama.cpp's (`src/models/gemma4.cpp`): per layer
//! attention (sliding-window or global), then a dense GeGLU MLP and the
//! routed experts side by side, each with its own norms, summed, normed,
//! added to the residual and scaled by the layer's output scale.

use std::path::Path;

use anyhow::{Context as _, Result, ensure};

use super::config::Config;
use crate::engine::rows::Layout;
use crate::gguf::Gguf;
use crate::gguf::Mapped;
use crate::kernels::gemma4::{self as g4, AttnShape};
use crate::kernels::glm53::{self as k, QWeight};
use crate::kernels::projection::{ProjectionRows, gemv_chunks, row_chunks};
use crate::kernels::sample::{SamplerScratch, SamplingParams};
use crate::metal::{Buffer, ComputePass, MetalContext};
use crate::tensor::{DType, Tensor};

/// Rows one step takes on the GEMV path (decode, verify, scoring) on
/// narrow-RAM / memory-limited devices (4-row default: 1 pending + 3 drafts).
pub const MAX_ROWS: usize = k::GEMV_MAX_ROWS;

/// Maximum verify rows on full-resident `>= 48 GiB` devices (1 pending token
/// plus up to 15 verbatim `ContextCopy` drafts, or up to 7 external drafts).
pub const WIDE_VERIFY_ROWS: usize = 16;

pub use crate::engine::calibration::WIDE_VERIFY_MIN_RAM;
pub(crate) use crate::engine::calibration::wide_verify_ok;

/// The most rows a prompt run takes ([`Gemma4Model::prefill_rows`]: fewer
/// under a memory limit, the scratch growing ~0.3 MB a row). Each routed
/// expert's weights are decoded once a run, so longer runs pay: 4K-token
/// prompts 2366 -> 3462 tok/s (UD-IQ2_M) and 2111 -> 3184 (UD-Q5_K_M) at
/// 1024 rows against 256 (2026-11-15).
pub const PREFILL_ROWS: usize = 1024;

/// Maximum rows a single forward pass may take when a non-causal vision span
/// runs as one chunk (`crate::embeddinggemma2::media::MAX_SOFT_TOKENS = 1120`).
pub const MAX_RUN_ROWS: usize = crate::embeddinggemma2::media::MAX_SOFT_TOKENS;

pub use crate::engine::media::MediaSpan;

/// The rows a prompt run's K/V store and attention take at a time (in
/// turn within each layer): the sliding-window layers' rings hold the
/// window plus this many, whatever the run.
pub const ATTN_ROWS: usize = 256;

/// The longest context lily serves Gemma at: the server's limit (positions
/// and cache offsets fit the kernels' u32 arithmetic well past it).
pub const MAX_SEQ: usize = crate::kernels::attention::MAX_SEQ;

/// Rows a state holds past its context: a verify pass at the context's last
/// position feeds the pending token and up to three drafts (narrow default).
pub const LOOKAHEAD: usize = MAX_ROWS;

/// The rows a state of `context` tokens may grow to with `lookahead` verify
/// rows of headroom.
pub(crate) fn capacity_cap_for(context: usize, lookahead: usize) -> usize {
    (context + lookahead).min(MAX_SEQ)
}

/// The rows a state of `context` tokens may grow to.
pub fn capacity_cap(context: usize) -> usize {
    capacity_cap_for(context, LOOKAHEAD)
}

/// Fails on a token id outside the vocabulary (the embedding would read
/// past its rows).
pub fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        anyhow::bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

pub(super) struct MoeLayerW {
    pub(super) post_ffw_norm_1: Tensor,
    pub(super) router: QWeight,
    /// `ffn_gate_inp.scale / sqrt(hidden)`: the router input's norm weight.
    pub(super) router_w: Tensor,
    pub(super) pre_ffw_norm_2: Tensor,
    pub(super) gate_up_exps: QWeight,
    pub(super) down_exps: QWeight,
    /// Expert-cache slot table (`U32 [n_expert]`) when streaming experts from
    /// SSD (`None` when all experts are resident in GPU memory).
    pub(super) slot_of: Option<Tensor>,
    /// Number of expert slots present in `gate_up_exps` / `down_exps`
    /// (`cfg.n_expert` when resident, bucket `n_slots` when streaming).
    pub(super) n_slots: usize,
    pub(super) down_scale: Tensor,
    pub(super) post_ffw_norm_2: Tensor,
}

pub(super) struct PleLayerW {
    pub(super) inp_gate: QWeight,
    pub(super) proj: QWeight,
    pub(super) post_norm: Tensor,
}

pub(super) struct PleGlobalW {
    pub(super) tok_embd: QWeight,
    pub(super) model_proj: QWeight,
    pub(super) proj_norm: Tensor,
}

pub(super) struct LayerW {
    pub(super) attn_norm: Tensor,
    pub(super) q: QWeight,
    /// None when `!cfg.has_kv(il)` (shared KV layer).
    pub(super) k: Option<QWeight>,
    /// None when V is the K projection (`attention_k_eq_v`) or shared KV layer.
    pub(super) v: Option<QWeight>,
    pub(super) o: QWeight,
    pub(super) q_norm: Tensor,
    /// None when `!cfg.has_kv(il)`.
    pub(super) k_norm: Option<Tensor>,
    pub(super) post_attn_norm: Tensor,
    pub(super) ffn_norm: Tensor,
    pub(super) gate: QWeight,
    pub(super) up: QWeight,
    pub(super) down: QWeight,
    pub(super) moe: Option<MoeLayerW>,
    pub(super) post_ffw_norm: Tensor,
    pub(super) ple: Option<PleLayerW>,
    pub(super) out_scale: Tensor,
}

/// The model's weights on the GPU.
pub struct Gemma4Model {
    pub cfg: Config,
    pub(super) checkpoint_id: String,
    pub gguf: Option<Gguf>,
    pub(super) mapped: Option<Mapped>,
    pub(super) mlx_buffers: Vec<Buffer>,
    pub(super) stop_ids: Vec<u32>,
    pub(super) layers: Vec<LayerW>,
    /// The token embedding, also the LM head when tied.
    pub(super) embed: QWeight,
    /// Optional untied LM head (MLX checkpoints with `tie_word_embeddings: false`).
    pub(super) lm_head: Option<QWeight>,
    /// Per-layer embedding global weights (E4B / E2B).
    pub(super) ple: Option<PleGlobalW>,
    pub(super) output_norm: Tensor,
    pub(super) rope_freqs: Tensor,
    /// The draft model (`--mtp-drafts`), when one was found and loaded.
    pub draft: Option<super::draft::Gemma4Draft>,
    /// Multimodal projector (`gemma4v` vision and/or `gemma4a` audio tower),
    /// when loaded from a companion `mmproj` GGUF.
    pub mmproj: Option<crate::embeddinggemma2::multimodal::MmProj>,
    /// Slots allocated in each sliding-window layer's ring buffer.
    pub swa_ring_slots: usize,
    /// Drafts a speculative step proposes.
    pub drafts: usize,
    /// Maximum rows a single verify pass and `Scratch` support on the exact
    /// GEMV path ([`MAX_ROWS`] = 4 on narrow/memory-limited devices, widened
    /// to [`WIDE_VERIFY_ROWS`] = 16 on full-resident `>= 48 GiB` devices when
    /// speculation is active).
    pub(crate) verify_max_rows: usize,
    /// A draft is proposed only when the draft model's softmax probability
    /// of it is at least this (the chain stops at the first that is not).
    pub draft_min_prob: f32,
    /// `--memory-limit-gb` in bytes: the footprint the server keeps to.
    pub memory_limit: Option<u64>,
    /// Rows a prompt run takes (at most [`PREFILL_ROWS`]; scratches are
    /// sized by it).
    pub prefill_rows: usize,
    /// Q5_K attention and dense weights (UD-IQ2_M), not on a G16 GPU:
    /// steps of up to MAX_ROWS rows run their projections over int8
    /// activations, which the kernels before them write.
    pub(super) q8x: bool,
    /// Q5_K routed experts' gate/up (UD-Q5_K_M), not on a G16 GPU: steps of
    /// up to MAX_ROWS rows run them over the int8 form of their input, which
    /// the residual's norms write.
    pub(super) q8x_experts: bool,
    /// Not a G16 GPU: steps of up to MAX_ROWS rows run a layer's IQ2_XXS
    /// expert gate/up and IQ4_NL down (UD-IQ2_M) over f16 activations.
    pub(super) xh_experts: bool,
    /// The longest context served: the file's, the server's limit, or what
    /// fits the memory limit ([`Gemma4Model::fit_context`]).
    pub context_cap: usize,
    /// What the session store keeps free for the request's session under a
    /// fitted `--memory-limit-gb`: the session's peak at the fitted context.
    pub acquire_reserve: Option<u64>,
    /// Optional SSD expert cache for low-RAM machines whose memory limit cannot
    /// hold all routed experts resident.
    pub(crate) expert_cache: Option<crate::experts::expert_cache::ExpertCache>,
    /// Optional H16/H17 ANE prefill accelerator for dense GeGLU and attention
    /// projections on Linux non-matrix-unit Apple Silicon GPUs.
    #[cfg(target_os = "linux")]
    pub(crate) ane: Option<super::ane_prefill::Gemma4AnePrefill>,
}

/// Returns true for routed expert weight tensors that can be streamed from SSD
/// through an [`crate::experts::expert_cache::ExpertCache`].
pub(crate) fn is_routed_expert_tensor(name: &str) -> bool {
    name.ends_with(".ffn_gate_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
}

impl Gemma4Model {
    /// Opens and maps `path` (the GGUF file), after taking the instance
    /// lock (one model on this machine at a time).
    pub fn load(ctx: &MetalContext, path: &Path) -> Result<Self> {
        Self::load_locked(ctx, path, crate::instance::acquire)
    }

    /// Opens and maps `path` plus an optional multimodal projector (`mmproj`).
    /// When `load_mmproj` is true and `mmproj` is `None`, auto-discovers a
    /// compatible `mmproj` GGUF beside `path`.
    pub fn load_with_mmproj(
        ctx: &MetalContext,
        path: &Path,
        mmproj: Option<&Path>,
        load_mmproj: bool,
    ) -> Result<Self> {
        let mut model = Self::load(ctx, path)?;
        if load_mmproj {
            let mp = match mmproj {
                Some(p) => Some(p.to_path_buf()),
                None => crate::embeddinggemma2::mmproj::find_mmproj_beside(
                    path,
                    model.cfg.hidden,
                )?,
            };
            if let Some(mp) = mp {
                let mm = crate::embeddinggemma2::multimodal::MmProj::load(
                    ctx,
                    &mp,
                    model.cfg.hidden,
                )
                .with_context(|| format!("loading mmproj {}", mp.display()))?;
                mm.prewarm(ctx)?;
                model.mmproj = Some(mm);
                model.swa_ring_slots =
                    ring_slots_for(&model.cfg, model.has_non_causal_vision());
            }
        }
        Ok(model)
    }

    pub(crate) fn load_locked(
        ctx: &MetalContext,
        path: &Path,
        lock: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        if path.is_dir() {
            return super::mlx::load_model(ctx, path, lock);
        }
        Self::load_locked_with_mapped(ctx, path, lock, false)
    }

    pub(crate) fn load_locked_with_mapped(
        ctx: &MetalContext,
        path: &Path,
        lock: impl FnOnce() -> Result<()>,
        skip_routed_experts: bool,
    ) -> Result<Self> {
        lock()?;
        let generation = crate::engine::checkpoint::file_generation(path)?;
        let gguf = Gguf::open(path)?;
        let cfg = Config::from_gguf(&gguf)?;
        ensure!(
            gguf.tensor("output.weight").is_none(),
            "an untied output.weight (lily ties the head to token_embd as Gemma does)"
        );
        super::schema::validate_gguf(&super::schema::target(&cfg), &gguf)?;
        let mapped = if skip_routed_experts && cfg.is_moe() {
            Mapped::map_only(ctx, &gguf, |t| !is_routed_expert_tensor(&t.name))?
        } else {
            Mapped::map(ctx, &gguf)?
        };
        let h = cfg.hidden;
        let ones_scale = Tensor::from_f32(ctx, &[1.0], &[1])?;
        // Placeholder tiny 1-byte tensor used only when `skip_routed_experts` is
        // true; replaced with the ExpertCache slab views before any pass runs.
        let placeholder_q =
            |ty: crate::gguf::GgmlType, cols: usize| -> Result<QWeight> {
                let t = Tensor::zeros(ctx, &[1], DType::I8)?;
                Ok(QWeight {
                    t,
                    ty,
                    cols,
                    rows: 0,
                    row_bytes: 0,
                    layout: crate::kernels::glm53::QWeightLayout::RowMajor,
                    mlx: None,
                })
            };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let q = |s: &str| mapped.q(&n(s));
            // Shapes and types as the schema checked them.
            let f = |s: &str, len: usize| -> Result<Tensor> {
                let t = mapped.f32(&n(s))?;
                debug_assert_eq!(t.numel(), len, "{}", n(s));
                Ok(t)
            };
            let d = cfg.head_dim_of(il);
            let (k_w, v_w, k_norm) = if cfg.has_kv(il) {
                (
                    Some(q("attn_k.weight")?),
                    if gguf.tensor(&n("attn_v.weight")).is_some() {
                        Some(q("attn_v.weight")?)
                    } else {
                        None
                    },
                    Some(f("attn_k_norm.weight", d)?),
                )
            } else {
                (None, None, None)
            };
            let moe = if cfg.is_moe() {
                let (gate_up_exps, down_exps) = if skip_routed_experts {
                    let gu_info = gguf.require(&n("ffn_gate_up_exps.weight"))?;
                    let dn_info = gguf.require(&n("ffn_down_exps.weight"))?;
                    (
                        placeholder_q(gu_info.ty, gu_info.row_len())?,
                        placeholder_q(dn_info.ty, dn_info.row_len())?,
                    )
                } else {
                    (q("ffn_gate_up_exps.weight")?, q("ffn_down_exps.weight")?)
                };
                Some(MoeLayerW {
                    post_ffw_norm_1: f("post_ffw_norm_1.weight", h)?,
                    router: q("ffn_gate_inp.weight")?,
                    router_w: {
                        let s = f("ffn_gate_inp.scale", h)?.to_f32()?;
                        let r = 1.0 / (h as f32).sqrt();
                        let w: Vec<f32> = s.iter().map(|&v| v * r).collect();
                        Tensor::from_f32(ctx, &w, &[h])?
                    },
                    pre_ffw_norm_2: f("pre_ffw_norm_2.weight", h)?,
                    gate_up_exps,
                    down_exps,
                    slot_of: None,
                    n_slots: cfg.n_expert,
                    down_scale: f("ffn_down_exps.scale", cfg.n_expert)?,
                    post_ffw_norm_2: f("post_ffw_norm_2.weight", h)?,
                })
            } else {
                None
            };
            let ple = if cfg.has_ple() {
                Some(PleLayerW {
                    inp_gate: q("inp_gate.weight")?,
                    proj: q("proj.weight")?,
                    post_norm: f("post_norm.weight", h)?,
                })
            } else {
                None
            };
            let out_scale = if gguf.tensor(&n("layer_output_scale.weight")).is_some() {
                f("layer_output_scale.weight", 1)?
            } else {
                ones_scale.clone()
            };
            let l = LayerW {
                attn_norm: f("attn_norm.weight", h)?,
                q: q("attn_q.weight")?,
                k: k_w,
                v: v_w,
                o: q("attn_output.weight")?,
                q_norm: f("attn_q_norm.weight", d)?,
                k_norm,
                post_attn_norm: f("post_attention_norm.weight", h)?,
                ffn_norm: f("ffn_norm.weight", h)?,
                gate: q("ffn_gate.weight")?,
                up: q("ffn_up.weight")?,
                down: q("ffn_down.weight")?,
                moe,
                post_ffw_norm: f("post_ffw_norm.weight", h)?,
                ple,
                out_scale,
            };
            layers.push(l);
        }
        // A G16 GPU (an M4) keeps its own Q5_K GEMVs (`gemv_g16.comp`).
        // The int8 activation fast path is wired for the MoE graph's fused norms.
        let q8x = cfg.is_moe()
            && !ctx.g16()
            && layers.first().is_some_and(|l| {
                l.q.mlx.is_none() && l.q.ty == crate::gguf::GgmlType::Q5K
            });
        let q8x_experts = !ctx.g16()
            && layers.first().and_then(|l| l.moe.as_ref()).is_some_and(|m| {
                m.gate_up_exps.mlx.is_none()
                    && m.gate_up_exps.ty == crate::gguf::GgmlType::Q5K
            });
        let embed = mapped.q("token_embd.weight")?;
        let ple = if cfg.has_ple() {
            Some(PleGlobalW {
                tok_embd: mapped.q("per_layer_token_embd.weight")?,
                model_proj: mapped.q("per_layer_model_proj.weight")?,
                proj_norm: mapped.f32("per_layer_proj_norm.weight")?,
            })
        } else {
            None
        };
        let output_norm = mapped.f32("output_norm.weight")?;
        let rope_freqs = mapped.f32("rope_freqs.weight")?;
        let swa_ring_slots = ring_slots(&cfg);
        let checkpoint_id =
            crate::engine::checkpoint::checkpoint_identity(&gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let stop_ids =
            super::tokenizer::stop_ids(&gguf).unwrap_or_else(|_| vec![cfg.eos]);
        Ok(Self {
            checkpoint_id,
            gguf: Some(gguf),
            mapped: Some(mapped),
            mlx_buffers: Vec::new(),
            stop_ids,
            layers,
            embed,
            lm_head: None,
            ple,
            output_norm,
            rope_freqs,
            context_cap: cfg.context_length.min(MAX_SEQ),
            cfg,
            draft: None,
            mmproj: None,
            swa_ring_slots,
            drafts: 0,
            verify_max_rows: MAX_ROWS,
            draft_min_prob: 0.0,
            memory_limit: None,
            acquire_reserve: None,
            prefill_rows: PREFILL_ROWS,
            q8x,
            q8x_experts,
            xh_experts: !ctx.g16(),
            expert_cache: None,
            #[cfg(target_os = "linux")]
            ane: None,
        })
    }

    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()`.
    pub fn ane_non_vulkan_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.ane.as_ref().map_or(0, |a| a.non_vulkan_resident_bytes())
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Attaches a running GGUF [`crate::experts::expert_cache::ExpertCache`]
    /// and binds every MoE layer's `gate_up_exps` / `down_exps` views and
    /// `slot_of` tables to its bucket slabs.
    pub(crate) fn attach_expert_cache(
        &mut self,
        cache: crate::experts::expert_cache::ExpertCache,
    ) -> Result<()> {
        for (il, l) in self.layers.iter_mut().enumerate() {
            let Some(mw) = l.moe.as_mut() else {
                continue;
            };
            let (gu, dn, slot_of, n_slots) = cache.gguf_fused_layer_weights(il)?;
            mw.gate_up_exps = gu;
            mw.down_exps = dn;
            mw.slot_of = Some(slot_of);
            mw.n_slots = n_slots;
        }
        self.expert_cache = Some(cache);
        Ok(())
    }

    /// Whether a vision tower is loaded on a model that runs non-causal SWA
    /// attention across image spans (26B-A4B / 31B).
    pub fn has_non_causal_vision(&self) -> bool {
        self.cfg.vision_non_causal()
            && self.mmproj.as_ref().is_some_and(|m| m.vision.is_some())
    }

    /// Loaded vision tower hyperparameters, if any.
    pub fn vision_config(
        &self,
    ) -> Option<&crate::embeddinggemma2::mmproj::VisionConfig> {
        self.mmproj.as_ref().and_then(|m| m.cfg.vision.as_ref())
    }

    /// Loaded audio tower hyperparameters, if any.
    pub fn audio_config(&self) -> Option<&crate::embeddinggemma2::mmproj::AudioConfig> {
        self.mmproj.as_ref().and_then(|m| m.cfg.audio.as_ref())
    }

    /// Maximum rows a single forward pass needs in `Scratch`.
    pub fn max_run_rows(&self) -> usize {
        if self.has_non_causal_vision() {
            self.prefill_rows.max(MAX_RUN_ROWS)
        } else {
            self.prefill_rows.max(self.verify_max_rows)
        }
    }

    /// The buffers holding the mapped file or MLX weights (and any loaded
    /// `mmproj` weights).
    pub fn weight_buffers(&self) -> Vec<Buffer> {
        let mut out = match &self.mapped {
            Some(m) => m.buffers(),
            None => self.mlx_buffers.clone(),
        };
        if let Some(mm) = &self.mmproj {
            out.extend(mm.weight_buffers());
        }
        out
    }

    /// The token embedding (also the head).
    pub(crate) fn embed(&self) -> &QWeight {
        &self.embed
    }

    /// Layer `il`'s K norm weight (attention reads the keys its K cache
    /// leaves out as V times it).
    pub(crate) fn k_norm(&self, il: usize) -> &Tensor {
        self.layers[self.cfg.kv_source[il]]
            .k_norm
            .as_ref()
            .expect("kv source layer has k_norm")
    }

    /// The layer whose caches the draft model's sliding-window (or global)
    /// layers read: the target's last KV-owning layer of that kind.
    pub(crate) fn shared_kv_layer(&self, swa: bool) -> Result<usize> {
        self.cfg
            .last_kv_layer(swa)
            .context("the target has no layer of the kind the draft model reads")
    }

    /// Maximum rows a single verify pass accepts on this loaded model.
    pub fn verify_max_rows(&self) -> usize {
        self.verify_max_rows
    }

    pub fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Gemma4State> {
        Gemma4State::new_with_ring(
            ctx,
            &self.cfg,
            capacity,
            capacity_cap_for(self.context_cap, self.verify_max_rows),
            self.swa_ring_slots,
        )
    }

    pub fn new_scratch(&self, ctx: &MetalContext, capacity: usize) -> Result<Scratch> {
        #[cfg(target_os = "linux")]
        let separate_m2 = self.ane.is_some();
        #[cfg(not(target_os = "linux"))]
        let separate_m2 = false;
        Scratch::new_with_verify_and_m2(
            ctx,
            &self.cfg,
            capacity,
            self.max_run_rows(),
            self.verify_max_rows,
            separate_m2,
        )
    }
}

/// Slots of a sliding-window layer's ring. Models with trailing shared-KV
/// layers (E4B) keep `window + PREFILL_ROWS` slots so a full prefill chunk's
/// K/V stays intact for trailing SWA layers that read the earlier ring.
pub fn ring_slots(cfg: &Config) -> usize {
    if cfg.shared_kv_layers > 0 {
        cfg.window + PREFILL_ROWS
    } else {
        cfg.window + ATTN_ROWS
    }
}

/// Ring slots accounting for non-causal vision spans (up to [`MAX_RUN_ROWS`]
/// tokens) on models with `cfg.vision_non_causal()`.
pub fn ring_slots_for(cfg: &Config, has_non_causal_vision: bool) -> usize {
    if has_non_causal_vision && cfg.vision_non_causal() {
        cfg.window + MAX_RUN_ROWS
    } else {
        ring_slots(cfg)
    }
}

/// GPU bytes of one session's caches for `capacity` tokens (the global
/// layers' f16 K and V), its sliding-window rings and the draft model's
/// input, and `checkpoints` snapshots of the rings' windows and that input.
pub fn session_bytes(cfg: &Config, capacity: usize, checkpoints: usize) -> u64 {
    session_bytes_with_ring(cfg, capacity, checkpoints, ring_slots(cfg))
}

/// [`session_bytes`] with an explicit sliding-window ring slot count.
pub fn session_bytes_with_ring(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
    swa_ring_slots: usize,
) -> u64 {
    let per_row = |swa: bool| -> usize {
        (0..cfg.n_kv_layers())
            .filter(|&il| cfg.swa[il] == swa)
            .map(|il| 2 * (cfg.k_cache_width(il) + cfg.kv_width(il)))
            .sum()
    };
    // Each snapshot also keeps the draft model's input (4 B a hidden value).
    (per_row(false) * capacity
        + per_row(true) * (swa_ring_slots + checkpoints * cfg.window)
        + 4 * cfg.hidden * (1 + checkpoints)) as u64
}

/// The most GPU memory one session holds on its way to `capacity` rows
/// with `checkpoints` snapshots: [`session_bytes`] plus the one global
/// layer's K and V that growth holds twice while it replaces them (the old
/// ones are freed layer by layer, after the copy).
pub fn session_peak(cfg: &Config, capacity: usize, checkpoints: usize) -> u64 {
    session_peak_with_ring(cfg, capacity, checkpoints, ring_slots(cfg))
}

/// [`session_peak`] with an explicit sliding-window ring slot count.
pub fn session_peak_with_ring(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
    swa_ring_slots: usize,
) -> u64 {
    let widest = (0..cfg.n_kv_layers())
        .filter(|&il| !cfg.swa[il])
        .map(|il| cfg.k_cache_width(il) + cfg.kv_width(il))
        .max()
        .unwrap_or(0);
    session_bytes_with_ring(cfg, capacity, checkpoints, swa_ring_slots)
        + (2 * widest * capacity) as u64
}

/// One layer's K and V caches, f16 `[slots][kv heads][head dim]` (K: the
/// layer's `Config::k_rot` pairs a head).
pub struct LayerCache {
    pub k: Tensor,
    pub v: Tensor,
    /// Slots: the state's capacity (global layers) or the ring's.
    pub slots: usize,
    pub swa: bool,
}

/// A session: the caches at position `pos`.
pub struct Gemma4State {
    /// Furthest speculative write, including rejected rows still in the rings.
    pub(crate) verified_end: usize,
    pub pos: usize,
    pub capacity: usize,
    /// The rows the global layers' caches may grow to.
    pub max_capacity: usize,
    pub layers: Vec<LayerCache>,
    /// F32 [hidden]: the post-norm hidden of the last fed position, the
    /// draft model's input (a snapshot keeps it, so a restored or forked
    /// state drafts as the state it was taken from).
    pub h_last: Tensor,
    /// A verify pass that fed rows from this position and the draws of its
    /// rows, until `finish_speculation` decides what stays.
    pub(crate) spec: Option<(usize, usize, Vec<u32>, usize, SamplingParams, usize)>,
    /// Last proposals whose kept distributions live in `Gemma4Draft::draft_dists`.
    pub(crate) last_drafts: Vec<u32>,
    /// The sliding window: what a snapshot keeps of each ring.
    pub window: usize,
}

impl Gemma4State {
    pub fn new(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        max_capacity: usize,
    ) -> Result<Self> {
        Self::new_with_ring(ctx, cfg, capacity, max_capacity, ring_slots(cfg))
    }

    pub fn new_with_ring(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        max_capacity: usize,
        swa_ring_slots: usize,
    ) -> Result<Self> {
        ensure!(
            capacity <= max_capacity && max_capacity <= capacity_cap(MAX_SEQ),
            "a session of {capacity} tokens exceeds the {max_capacity} rows this model serves"
        );
        let layers = (0..cfg.n_kv_layers())
            .map(|il| -> Result<LayerCache> {
                let swa = cfg.swa[il];
                let slots = if swa { swa_ring_slots } else { capacity };
                Ok(LayerCache {
                    k: Tensor::zeros(
                        ctx,
                        &[slots * cfg.k_cache_width(il)],
                        DType::F16,
                    )?,
                    v: Tensor::zeros(ctx, &[slots * cfg.kv_width(il)], DType::F16)?,
                    slots,
                    swa,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            pos: 0,
            capacity,
            max_capacity,
            layers,
            verified_end: 0,
            h_last: Tensor::zeros(ctx, &[cfg.hidden], DType::F32)?,
            spec: None,
            last_drafts: Vec::new(),
            window: cfg.window,
        })
    }

    /// Bytes of the caches and the draft model's input.
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.k.byte_len() + l.v.byte_len()).sum::<usize>()
            + self.h_last.byte_len()
    }
}

struct MoeScratch {
    rlogits: Tensor,
    sel: Tensor,
    /// Expert-cache remapped slot ids (`U32 [verify_rows * n_expert_used]`).
    slots: Tensor,
    rw: Tensor,
    emid: Tensor,
    /// A step's expert input (n2) and mid as f16 (the IQ2_XXS gate/up's
    /// and the IQ4_NL down's pairings).
    n2h: Tensor,
    emid_h: Tensor,
    moe_group: g4::MoeGroupScratch,
}

struct PleScratch {
    /// U32[m]: per-row token IDs for `per_layer_token_embd` (0 for multimodal soft tokens).
    pub(crate) tokens: Tensor,
    /// F32[m * n_layer * ple_dim]: token PLE lookup output.
    tok: Tensor,
    /// F32[m * n_layer * ple_dim]: model projection output.
    proj: Tensor,
    /// F32[n_layer * m * ple_dim]: combined per-layer inputs, layer-major.
    ple: Tensor,
    /// F32[m * ple_dim]: per-layer gate projection / gated values.
    g: Tensor,
    /// F32[m * hidden]: per-layer projection back to hidden.
    p: Tensor,
}

/// Per-step intermediates for up to `rows` rows (and up to `verify_rows`
/// exact-GEMV verify rows).
pub struct Scratch {
    /// The rows a run may take.
    rows: usize,
    /// Active exact GEMV cutoff. Only the packed verifier may raise the
    /// cutoff beyond the single-session limit, even if more buffers fit.
    pub(super) verify_rows: usize,
    pub tokens: Tensor,
    pub x: Tensor,
    h: Tensor,
    /// BF16: a prompt run's projection input (the bfloat-input GEMMs';
    /// matrix units only).
    xb: Tensor,
    /// A step's projection input as int8 codes and per 32 values (scale,
    /// sum of codes), rows of [`q8_width`] values.
    xq8: Tensor,
    xds: Tensor,
    q8_width: usize,
    /// The routed experts' input (n2) as int8, rows of `hidden` values.
    eq8: Tensor,
    eds: Tensor,
    q: Tensor,
    kv: Tensor,
    vraw: Tensor,
    qo: Tensor,
    heads: Tensor,
    attn: Tensor,
    r: Tensor,
    n1: Tensor,
    n2: Tensor,
    t: Tensor,
    g: Tensor,
    u: Tensor,
    mid: Tensor,
    m1: Tensor,
    m2: Tensor,
    moe: Option<MoeScratch>,
    ple: Option<PleScratch>,
    partial: Tensor,
    /// The partials' capacity in key chunks.
    chunks: usize,
    pub logits: Tensor,
    /// The last (or only) row's logits: `logits[0..vocab]`.
    pub logits_last: Tensor,
    pub(super) sampler: SamplerScratch,
    pub(super) session_samplers: Vec<SamplerScratch>,
    /// U32[2]: the ping-pong slots the in-graph sampler draws into.
    pub next_token: Tensor,
    /// One draw per activation, including spare rows for shared verification.
    pub draws: Tensor,
    /// External `ContextCopy` drafts staged by `set_copy_draft_dists` for the
    /// immediately following `verify` pass under stochastic sampling.
    pub(crate) copy_drafts: Vec<u32>,
    /// Lazy multimodal encoder workspaces and soft-token staging buffers
    /// (allocated only when multimodal inputs are processed).
    pub(crate) vision: Option<crate::embeddinggemma2::vision::VisionScratch>,
    pub(crate) audio: Option<crate::embeddinggemma2::audio::AudioScratch>,
    soft_buf: Option<Tensor>,
    soft_rows: Option<Tensor>,
    vocab: usize,
    hidden: usize,
}

/// The widest input a step's projections may take as int8 (a row of
/// [`Scratch`]'s int8 buffers): the layer's input and the residual's norms
/// (hidden), the attention's heads (the query width) and the dense MLP's
/// down projection's (the widest layer's ff).
pub(crate) fn q8_width(cfg: &Config) -> usize {
    cfg.hidden.max(cfg.max_q_width()).max(cfg.max_ff())
}

impl Scratch {
    /// The int8 buffers' row width, code bytes and scale floats.
    #[cfg(test)]
    pub(crate) fn q8_buffers(&self) -> (usize, usize, usize) {
        (self.q8_width, self.xq8.byte_len(), self.xds.numel())
    }

    /// Scratch for states of up to `capacity` tokens and runs of up to
    /// `rows` rows, with narrow [`MAX_ROWS`] verify buffers.
    pub fn new(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        rows: usize,
    ) -> Result<Self> {
        Self::new_with_verify_and_m2(ctx, cfg, capacity, rows, MAX_ROWS, false)
    }

    /// Scratch for states of up to `capacity` tokens, runs of up to `rows`
    /// rows, and verify passes of up to `verify_rows` exact-GEMV rows.
    pub fn new_with_verify(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        rows: usize,
        verify_rows: usize,
    ) -> Result<Self> {
        Self::new_with_verify_and_m2(ctx, cfg, capacity, rows, verify_rows, false)
    }

    /// Like [`Self::new_with_verify`], optionally giving `m2` its own buffer
    /// (instead of aliasing `n1`) when dense ANE FFN tail sub-chunks read `n1`
    /// after `moe_grouped_slotted` writes `m2`.
    pub fn new_with_verify_and_m2(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        rows: usize,
        verify_rows: usize,
        separate_m2: bool,
    ) -> Result<Self> {
        ensure!(
            (MAX_ROWS..=WIDE_VERIFY_ROWS).contains(&verify_rows),
            "verify scratch of {verify_rows} rows"
        );
        ensure!((verify_rows..=MAX_RUN_ROWS).contains(&rows), "runs of {rows} rows");
        let m = rows;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let h = cfg.hidden;
        let chunks = capacity.max(1).div_ceil(g4::ATTN_CHUNK);
        let partial = g4::attn_partial_len(
            verify_rows,
            cfg.n_head,
            cfg.head_dim.max(cfg.head_dim_swa),
            chunks,
        );
        let logits = f(verify_rows * cfg.vocab)?;
        // One pool for the attention's q, qo, heads and raw K/V and the
        // grouped experts' f32 outputs: the experts run after the attention
        // output projection has read heads, and the next layer's q waits
        // for the experts (each ~0.1 MB a run row).
        let (qw, kvw) = (cfg.max_q_width(), cfg.max_kv_width());
        let moe_pool = if cfg.is_moe() {
            g4::MoeGroupScratch::pool_len(m, cfg.n_expert_used, cfg.ff_expert, h)
        } else {
            0
        };
        let pool = f((3 * m * qw + 2 * m * kvw).max(moe_pool))?;
        // Within a layer: h (its input) is dead from the projections to
        // the FFN's end, so it holds the attention output; n1 and t are
        // dead after the dense gate/up and the router read them, so they
        // hold the dense MLP's and the experts' outputs; GeGLU writes its
        // gate in place.
        let (hb, n1, t, g) = (f(m * h)?, f(m * h)?, f(m * h)?, f(m * cfg.max_ff())?);
        let moe = if cfg.is_moe() {
            Some(MoeScratch {
                rlogits: f(m * cfg.n_expert)?,
                sel: Tensor::zeros(ctx, &[m * cfg.n_expert_used], DType::U32)?,
                slots: Tensor::zeros(
                    ctx,
                    &[verify_rows * cfg.n_expert_used],
                    DType::U32,
                )?,
                rw: f(m * cfg.n_expert_used)?,
                emid: f(verify_rows * cfg.n_expert_used * cfg.ff_expert)?,
                n2h: Tensor::zeros(ctx, &[verify_rows * h], DType::F16)?,
                emid_h: Tensor::zeros(
                    ctx,
                    &[verify_rows * cfg.n_expert_used * cfg.ff_expert],
                    DType::F16,
                )?,
                moe_group: g4::MoeGroupScratch::in_pool(
                    ctx,
                    m,
                    cfg.n_expert_used,
                    cfg.n_expert,
                    cfg.ff_expert,
                    h,
                    &pool,
                )?,
            })
        } else {
            None
        };
        let ple = if cfg.has_ple() {
            let total = m * cfg.n_layer * cfg.ple_dim;
            Some(PleScratch {
                tokens: Tensor::zeros(ctx, &[m], DType::U32)?,
                tok: f(total)?,
                proj: f(total)?,
                ple: f(total)?,
                g: f(m * cfg.ple_dim)?,
                p: f(m * h)?,
            })
        } else {
            None
        };
        Ok(Self {
            rows: m,
            verify_rows,
            logits_last: logits.view(0, &[cfg.vocab])?,
            tokens: Tensor::zeros(ctx, &[m], DType::U32)?,
            x: f(m * h)?,
            h: hb.clone(),
            xq8: Tensor::zeros(ctx, &[verify_rows * q8_width(cfg)], DType::I8)?,
            xds: f(verify_rows * q8_width(cfg).div_ceil(32) * 2)?,
            q8_width: q8_width(cfg),
            eq8: Tensor::zeros(ctx, &[verify_rows * h], DType::I8)?,
            eds: f(verify_rows * h.div_ceil(32) * 2)?,
            xb: Tensor::zeros(
                ctx,
                &[if ctx.matrix_units() {
                    m * cfg.max_q_width().max(cfg.max_ff()).max(h)
                } else {
                    2
                }],
                DType::BF16,
            )?,
            q: pool.view(0, &[m * qw])?,
            kv: pool.view(3 * m * qw, &[m * kvw])?,
            vraw: pool.view(3 * m * qw + m * kvw, &[m * kvw])?,
            qo: pool.view(m * qw, &[m * qw])?,
            heads: pool.view(2 * m * qw, &[m * qw])?,
            attn: hb,
            r: f(m * h)?,
            n2: f(m * h)?,
            u: f(m * cfg.max_ff())?,
            mid: g.clone(),
            g,
            m1: t.clone(),
            // When dense ANE FFN is active on chunks > ANE chunk_m (e.g. 1024
            // rows with 512-row ANE), `run_dense_ffn_tail` reads `n1` rows
            // `chunk_m..m` after `moe_grouped_slotted` writes `m2`, so keep
            // `m2` disjoint from `n1`. Non-ANE runs keep the zero-cost alias.
            m2: if separate_m2 { f(m * h)? } else { n1.clone() },
            n1,
            t,
            moe,
            ple,
            partial: f(partial)?,
            chunks,
            logits,
            session_samplers: Vec::new(),
            sampler: SamplerScratch::new(ctx, cfg.vocab)?,
            next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
            draws: Tensor::zeros(ctx, &[verify_rows], DType::U32)?,
            copy_drafts: Vec::new(),
            vision: None,
            audio: None,
            soft_buf: None,
            soft_rows: None,
            vocab: cfg.vocab,
            hidden: cfg.hidden,
        })
    }

    /// Reserve one prediction per session when the engine budgets multiple
    /// slots. The activation buffers already cover a prompt. Grow only the
    /// smaller exact GEMV workspaces, leaving solo dispatch unchanged.
    pub(super) fn reserve_packed_rows(&mut self, ctx: &MetalContext) -> Result<()> {
        let width = k::GEMV_MAX_ROWS_WIDE;
        let old = self.draws.numel();
        if old >= width || self.rows < width {
            return Ok(());
        }
        let grow = |t: &mut Tensor| -> Result<()> {
            *t = Tensor::zeros(ctx, &[t.numel() / old * width], t.dtype())?;
            Ok(())
        };
        for t in [&mut self.xq8, &mut self.xds, &mut self.eq8, &mut self.eds] {
            grow(t)?;
        }
        if let Some(ms) = &mut self.moe {
            grow(&mut ms.emid)?;
            grow(&mut ms.n2h)?;
            grow(&mut ms.emid_h)?;
        }
        // A single-chunk scratch has no spare partials. Larger contexts
        // already have space for eight rows up to half the key capacity.
        if self.chunks == 1 {
            grow(&mut self.partial)?;
        }
        grow(&mut self.logits)?;
        self.logits_last = self.logits.view(0, &[self.vocab])?;
        grow(&mut self.draws)
    }

    /// Reserve for the largest global attention layer at the longest
    /// request. Narrow the pass near capacity instead of doubling context-
    /// sized partials (128 MiB more at 262K tokens on 26B-A4B).
    pub(super) fn packed_rows_at(&self, cfg: &Config, end: usize) -> usize {
        let chunks = end.max(1).div_ceil(g4::ATTN_CHUNK);
        if chunks > self.chunks {
            return 0;
        }
        let stride = g4::attn_partial_len(
            1,
            cfg.n_head,
            cfg.head_dim.max(cfg.head_dim_swa),
            chunks,
        );
        self.draws.numel().min(self.partial.numel() / stride)
    }

    /// Exact GEMV width for a single sequence.
    pub fn verify_rows(&self) -> usize {
        self.verify_rows
    }

    /// Stages a run's token ids (at most the scratch's rows, each in the
    /// vocabulary).
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        ensure!(tokens.len() <= self.rows, "a run of {} tokens", tokens.len());
        check_tokens(tokens, self.vocab)?;
        crate::glm53::model::write_words(&self.tokens, tokens)
    }

    /// Stages per-row PLE token overrides (0 on multimodal soft-token rows).
    pub(crate) fn stage_ple_tokens(&self, tokens: &[u32]) -> Result<Option<&Tensor>> {
        let Some(ple) = &self.ple else {
            return Ok(None);
        };
        ensure!(tokens.len() <= self.rows, "PLE tokens of {} rows", tokens.len());
        check_tokens(tokens, self.vocab)?;
        crate::glm53::model::write_words(&ple.tokens, tokens)?;
        Ok(Some(&ple.tokens))
    }

    /// Stages chunk-local multimodal soft-token embeddings (`[n_soft * hidden]`
    /// F32) and destination row indices (`[n_soft]` U32), growing lazy buffers
    /// as needed.
    pub(crate) fn stage_soft(
        &mut self,
        ctx: &MetalContext,
        soft_f32: &[f32],
        rows: &[u32],
    ) -> Result<()> {
        let n_soft = rows.len();
        ensure!(
            soft_f32.len() == n_soft * self.hidden,
            "soft_f32 len {} != {} * {}",
            soft_f32.len(),
            n_soft,
            self.hidden
        );
        if n_soft == 0 {
            return Ok(());
        }
        let need_f32 = soft_f32.len();
        if self.soft_buf.as_ref().is_none_or(|t| t.numel() < need_f32) {
            self.soft_buf = Some(Tensor::uninit(ctx, &[need_f32], DType::F32)?);
        }
        if self.soft_rows.as_ref().is_none_or(|t| t.numel() < n_soft) {
            self.soft_rows = Some(Tensor::uninit(ctx, &[n_soft], DType::U32)?);
        }
        let sb = self.soft_buf.as_ref().expect("allocated above");
        let sr = self.soft_rows.as_ref().expect("allocated above");
        sb.view(0, &[need_f32])?.write_bytes(bytemuck::cast_slice(soft_f32))?;
        sr.view(0, &[n_soft])?.write_bytes(bytemuck::cast_slice(rows))?;
        Ok(())
    }

    /// The sampler's buffers.
    pub fn sampler(&self) -> &SamplerScratch {
        &self.sampler
    }

    /// The decode attention's partials (the draft model's attention uses
    /// them too).
    pub(crate) fn partial(&self) -> &Tensor {
        &self.partial
    }

    /// Row `row` of `h`: a position's post-norm hidden after a step.
    pub fn h_row(&self, row: usize, hidden: usize) -> Result<Tensor> {
        self.h.view(row * hidden, &[hidden])
    }
}

/// Which rows' logits a forward step computes into `Scratch::logits`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Logits {
    None,
    /// The last row's, at `logits[0..vocab]`.
    Last,
    /// Every row's, row `i` at `logits[i * vocab..]` (at most MAX_ROWS).
    All,
}

impl Gemma4Model {
    /// The pass a step is encoded into: concurrent, its dependency levels
    /// separated by barriers; `LILY_GEMMA4_SERIAL=1` makes every dispatch
    /// its own level.
    pub fn begin<'c>(&self, ctx: &'c MetalContext) -> Result<ComputePass<'c>> {
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SERIAL.get_or_init(|| std::env::var_os("LILY_GEMMA4_SERIAL").is_some()) {
            ctx.begin()
        } else {
            ctx.begin_concurrent()
        }
    }

    /// Projections of one input `x`: GEMVs (weights of one type and width
    /// share a dispatch, up to four) for up to MAX_ROWS rows, the
    /// matrix-unit GEMM beyond.
    fn proj(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
    ) -> Result<()> {
        self.proj_q8(ctx, pass, sc, sets, x, m, false)
    }

    /// [`Self::proj`]; `pre`: the step's producer left `x` as int8 in the
    /// scratch already.
    #[allow(clippy::too_many_arguments)]
    fn proj_q8(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
        pre: bool,
    ) -> Result<()> {
        let policy = ProjectionRows { len: m, gemv_limit: sc.verify_rows };
        // Q5_K projections over int8 activations (chunked to GEMV_MAX_ROWS_WIDE = 8
        // per dispatch for wide verify passes so every row matches m = 1 bit-exact).
        // On Linux matrix-unit GPUs, bypass `q8x` when `LILY_GLM53_CMAT_Q5K_RAW`
        // (`m8` default, `m5`, `m3`, or `all`) routes the whole set through
        // `glm53_cmat_q5_k_raw_n16_*` directly from F32 activations; `0` and
        // `m9` keep `q8x` for `m <= 8`.
        let cols = sets[0].0.cols;
        let cmat_q5k_raw = k::cmat_q5_k_raw_takes(ctx, sets, x, m);
        if m <= sc.verify_rows
            && self.q8x
            && !cmat_q5k_raw
            && cols.is_multiple_of(256)
            && cols >= 1024
            && cols <= sc.q8_width
            && sets
                .iter()
                .all(|(w, _)| w.ty == crate::gguf::GgmlType::Q5K && w.cols == cols)
        {
            if !pre {
                g4::quant_q8x(ctx, pass, x, &sc.xq8, &sc.xds, m, cols)?;
                pass.memory_barrier()?;
            }
            let ds_stride = cols / 16;
            return gemv_chunks(
                sets,
                &sc.xq8,
                m,
                k::GEMV_MAX_ROWS_WIDE,
                |outputs, xq8, off, rows| {
                    let xds = sc.xds.view(off * ds_stride, &[rows * ds_stride])?;
                    for group in outputs.chunks(4) {
                        g4::gemv_q5_k_q8x(ctx, pass, group, xq8, &xds, rows)?;
                    }
                    Ok(())
                },
            );
        }
        // Preserve the all-or-none prompt conversion. The bfloat-input
        // GEMMs give the same products as rounding X in every column tile:
        // UD-IQ2_M 4K prefill 2115 -> 2378 tok/s, 2026-11-15.
        let xb = if m > sc.verify_rows
            && sets.iter().all(|(w, _)| w.cols == cols && k::gemm_bx_takes(w))
        {
            policy.prepare(ctx, pass, x, cols, &sc.xb)?
        } else {
            None
        };
        policy.project(ctx, pass, sets, x, xb, k::GemvMode::Standard)
    }

    /// Feeds `tokens` (at most the scratch's rows) at the state's position,
    /// computes the logits `logits` asks for, and advances the state.
    pub fn forward(
        &self,
        ctx: &MetalContext,
        st: &mut Gemma4State,
        sc: &Scratch,
        tokens: &[u32],
        logits: Logits,
    ) -> Result<()> {
        let m = tokens.len();
        sc.stage_tokens(tokens)?;
        self.run_rows(ctx, st, sc, m, logits, |_| Ok(()))?;
        st.pos += m;
        Ok(())
    }

    /// Runs a step of the `m` rows staged in `sc.tokens` at the state's
    /// position (without advancing it), `tail` encoded at its end, and
    /// waits: one pass for a step of up to MAX_ROWS rows, a pass a layer
    /// (two in flight) for a prompt run.
    pub fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Gemma4State,
        sc: &Scratch,
        m: usize,
        logits: Logits,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        self.run_rows_ext(ctx, st, sc, m, logits, None, None, 0, tail)
    }

    /// Extended [`Self::run_rows`] with optional PLE token override, multimodal
    /// soft-token scatter, and non-causal SWA `non_causal_k_max`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_rows_ext(
        &self,
        ctx: &MetalContext,
        st: &Gemma4State,
        sc: &Scratch,
        m: usize,
        logits: Logits,
        ple_tokens: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
        non_causal_k_max: usize,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let n = self.cfg.n_layer;
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position((m <= sc.verify_rows).then_some(st.pos));
        }
        if m <= sc.verify_rows {
            let pass = self.begin(ctx)?;
            self.encode_layers_ext(
                ctx,
                &pass,
                st,
                sc,
                &sc.tokens,
                ple_tokens,
                soft,
                m,
                logits,
                0..n,
                non_causal_k_max,
            )?;
            tail(&pass)?;
            return pass.commit()?.wait();
        }
        let mut pending: std::collections::VecDeque<crate::metal::PendingPass<'_>> =
            std::collections::VecDeque::new();
        let mut tail = Some(tail);
        #[cfg(target_os = "linux")]
        if let Some(ane) = &self.ane
            && m >= ane.min_rows
        {
            return self.run_rows_ext_ane(
                ctx,
                ane,
                st,
                sc,
                m,
                logits,
                ple_tokens,
                soft,
                non_causal_k_max,
                tail.take().expect("tail runs once"),
            );
        }
        for il in 0..n {
            let pass = self.begin(ctx)?;
            if self.expert_cache.is_some() {
                pass.gate_host_waits();
            }
            self.encode_layers_ext(
                ctx,
                &pass,
                st,
                sc,
                &sc.tokens,
                ple_tokens,
                soft,
                m,
                logits,
                il..il + 1,
                non_causal_k_max,
            )?;
            while pending.len() >= 2 {
                pending.pop_front().expect("in flight").wait()?;
            }
            if il + 1 == n {
                (tail.take().expect("tail runs once"))(&pass)?;
                pass.commit()?.wait()?;
            } else {
                pending.push_back(pass.commit()?);
            }
        }
        for p in pending {
            p.wait()?;
        }
        Ok(())
    }

    /// Encodes layers `layers` of a step of `m` rows at the state's position
    /// (token ids in `tokens`, U32): the embedding when they start at layer
    /// 0, the head when they end at the last one.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layers(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Gemma4State,
        sc: &Scratch,
        tokens: &Tensor,
        m: usize,
        logits: Logits,
        layers: std::ops::Range<usize>,
    ) -> Result<()> {
        self.encode_layers_ext(
            ctx, pass, st, sc, tokens, None, None, m, logits, layers, 0,
        )
    }

    /// Extended [`Self::encode_layers`] supporting multimodal soft-token scatter,
    /// per-layer embedding token overrides (`0` for soft-token rows), and
    /// non-causal sliding-window attention (`non_causal_k_max > 0`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_layers_ext(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        st: &Gemma4State,
        sc: &Scratch,
        tokens: &Tensor,
        ple_tokens: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
        m: usize,
        logits: Logits,
        layers: std::ops::Range<usize>,
        non_causal_k_max: usize,
    ) -> Result<()> {
        ensure!(st.pos + m <= st.capacity, "Gemma step exceeds cache capacity");
        self.encode_rows(
            ctx,
            pass,
            &Layout::Sequence { state: st, len: m },
            sc,
            tokens,
            ple_tokens,
            soft,
            logits,
            layers,
            non_causal_k_max,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &Layout<'_, Gemma4State>,
        sc: &Scratch,
        tokens: &Tensor,
        ple_tokens: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
        logits: Logits,
        layers: std::ops::Range<usize>,
        non_causal_k_max: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.len();
        ensure!((1..=sc.rows).contains(&m), "step of {m} rows");
        ensure!(logits != Logits::All || m <= sc.verify_rows, "logits of {m} rows");
        ensure!(layers.end <= cfg.n_layer, "layers {layers:?}");
        if layers.start == 0 {
            g4::embed(
                ctx,
                pass,
                &self.embed,
                tokens,
                &sc.x,
                m,
                (cfg.hidden as f32).sqrt(),
            )?;
            if let Some((soft_f32, dst_rows, n_soft)) = soft
                && n_soft > 0
            {
                pass.memory_barrier()?;
                g4::scatter_soft(
                    ctx, pass, soft_f32, dst_rows, &sc.x, cfg.hidden, n_soft,
                )?;
            }
            pass.memory_barrier()?;
            if let (Some(ple_w), Some(ple_sc)) = (&self.ple, &sc.ple) {
                let pt = ple_tokens.unwrap_or(tokens);
                let tok_scale = (cfg.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
                g4::embed(ctx, pass, &ple_w.tok_embd, pt, &ple_sc.tok, m, tok_scale)?;
                self.proj(
                    ctx,
                    pass,
                    sc,
                    &[(&ple_w.model_proj, &ple_sc.proj)],
                    &sc.x,
                    m,
                )?;
                pass.memory_barrier()?;
                g4::ple_combine(
                    ctx,
                    pass,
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
            // The first layer's input; each layer's FFN end writes the next
            // one's (and the last layer's the head's).
            let w = &self.layers[0].attn_norm;
            let q8 = (self.q8x && m <= sc.verify_rows).then_some((&sc.xq8, &sc.xds));
            g4::rmsnorm_q8x(
                ctx,
                pass,
                &sc.x,
                w,
                &sc.h,
                m,
                cfg.hidden,
                cfg.rms_eps,
                q8,
            )?;
            pass.memory_barrier()?;
        }
        for il in layers.clone() {
            self.encode_layer(ctx, pass, layout, sc, il, non_causal_k_max)?;
        }
        if layers.end == cfg.n_layer {
            // The head and each session's checkpoint read the same output.
            for run in layout.runs() {
                let last = sc.h_row(run.offset + run.len - 1, cfg.hidden)?;
                g4::copy(ctx, pass, &last, &run.state.h_last, cfg.hidden)?;
            }
            self.encode_head(ctx, pass, sc, m, logits)?;
        }
        Ok(())
    }

    /// One layer of a step, from its input `sc.h` (rmsnorm(x) attn_norm)
    /// and the residual `sc.x` to the next layer's.
    #[allow(clippy::too_many_arguments)]
    fn encode_layer<'a>(
        &'a self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &Layout<'a, Gemma4State>,
        sc: &Scratch,
        il: usize,
        non_causal_k_max: usize,
    ) -> Result<()> {
        let m = layout.len();
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let kv_il = cfg.kv_source[il];
        let k_norm = self.layers[kv_il].k_norm.as_ref().expect("kv source has k_norm");
        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let kw = cfg.kv_width(il);
        let (qw, d) = (cfg.q_width(il), cfg.head_dim_of(il));
        // The producers of the Q5_K projections' inputs write them as int8
        // too (the layer's input norm, the attention's merge, the residual's
        // norms).
        let q8 = (self.q8x && m <= sc.verify_rows).then_some((&sc.xq8, &sc.xds));
        let q8e =
            (self.q8x_experts && m <= sc.verify_rows).then_some((&sc.eq8, &sc.eds));
        let xh = self.xh_experts
            && m <= sc.verify_rows
            && l.moe.as_ref().is_some_and(|mw| {
                mw.gate_up_exps.mlx.is_none()
                    && mw.down_exps.mlx.is_none()
                    && mw.gate_up_exps.ty == crate::gguf::GgmlType::Iq2Xxs
                    && mw.down_exps.ty == crate::gguf::GgmlType::Iq4Nl
            });
        let pre = q8.is_some();
        if cfg.has_kv(il) {
            let k_w = l.k.as_ref().expect("kv layer has k");
            match &l.v {
                Some(v) => self.proj_q8(
                    ctx,
                    pass,
                    sc,
                    &[(&l.q, &sc.q), (k_w, &sc.kv), (v, &sc.vraw)],
                    &sc.h,
                    m,
                    pre,
                )?,
                None => self.proj_q8(
                    ctx,
                    pass,
                    sc,
                    &[(&l.q, &sc.q), (k_w, &sc.kv)],
                    &sc.h,
                    m,
                    pre,
                )?,
            }
        } else {
            self.proj_q8(ctx, pass, sc, &[(&l.q, &sc.q)], &sc.h, m, pre)?;
        }
        pass.memory_barrier()?;

        // A non-causal image span must populate all keys before any query.
        // Ordinary causal prompts store and attend one ring-safe turn at
        // a time. Each independent request gets its own source layer.
        let shape = |state: &'a Gemma4State| {
            let c = &state.layers[kv_il];
            AttnShape {
                head_dim: d,
                heads: cfg.n_head,
                kv_heads: cfg.n_head_kv[il],
                ring: c.slots,
                window: if c.swa { cfg.window } else { 0 },
                k_cache: &c.k,
                v_cache: &c.v,
                k_rot: cfg.k_rot[il],
                k_norm,
            }
        };
        let sessions = matches!(layout, Layout::Sessions(_) | Layout::Blocks(_));
        let turn = if m > sc.verify_rows { ATTN_ROWS } else { m };
        for (run, within) in layout.chunks(turn) {
            let a = shape(run.state);
            let c = &run.state.layers[kv_il];
            let layer_k_max = if c.swa { non_causal_k_max } else { 0 };
            let pos = run.state.pos + within;
            let off = run.offset;
            let n = run.len;
            let qo = sc.qo.view(off * qw, &[n * qw])?;
            if cfg.has_kv(il) {
                if layer_k_max == 0 || within == 0 {
                    let count = if layer_k_max == 0 { n } else { m };
                    let q = sc.q.view(off * qw, &[count * qw])?;
                    let k_raw = sc.kv.view(off * kw, &[count * kw])?;
                    let v_raw = if l.v.is_some() {
                        sc.vraw.view(off * kw, &[count * kw])?
                    } else {
                        k_raw.clone()
                    };
                    g4::qkv(
                        ctx,
                        pass,
                        &a,
                        &q,
                        &k_raw,
                        &v_raw,
                        kw,
                        0,
                        &l.q_norm,
                        k_norm,
                        (!c.swa).then_some(&self.rope_freqs),
                        if layer_k_max == 0 { &qo } else { &sc.qo },
                        pos,
                        count,
                        cfg.rope_base_of(il),
                        eps,
                    )?;
                    if !sessions {
                        pass.memory_barrier()?;
                    }
                }
            } else if within == 0 {
                // Shared KV layers only rotate queries. A prompt can rotate
                // all of them in a single dispatch before the attention turns.
                let count = if sessions { n } else { m };
                g4::qkv_queries_batch(
                    ctx,
                    pass,
                    &a,
                    &sc.q.view(off * qw, &[count * qw])?,
                    &l.q_norm,
                    (!c.swa).then_some(&self.rope_freqs),
                    &sc.qo.view(off * qw, &[count * qw])?,
                    pos,
                    count,
                    cfg.rope_base_of(il),
                    eps,
                )?;
                if !sessions {
                    pass.memory_barrier()?;
                }
            }
            ensure!(
                n > sc.verify_rows
                    || g4::attn_chunks_kmax(&a, pos, n, layer_k_max) <= sc.chunks,
                "attention past the scratch's {} chunks",
                sc.chunks
            );
            if sessions {
                continue;
            }
            let heads = sc.heads.view(off * qw, &[n * qw])?;
            g4::attention_q8x_kmax(
                ctx,
                pass,
                &a,
                &qo,
                &sc.partial,
                &heads,
                pos,
                n,
                sc.verify_rows,
                q8,
                layer_k_max,
            )?;
            pass.memory_barrier()?;
        }
        if sessions {
            // A verifier run fits in a single ring turn. Each run wrote
            // its own cache and queries, so one barrier covers all stores.
            pass.memory_barrier()?;
            g4::attention_sessions(
                ctx,
                pass,
                layout.runs().map(|r| (shape(r.state), r.state.pos, r.len)),
                &sc.qo,
                &sc.partial,
                &sc.heads,
                q8,
            )?;
            pass.memory_barrier()?;
        }
        self.proj_q8(ctx, pass, sc, &[(&l.o, &sc.attn)], &sc.heads, m, pre)?;
        pass.memory_barrier()?;
        let next = self.layers.get(il + 1).map_or(&self.output_norm, |n| &n.attn_norm);
        if let (Some(mw), Some(ms)) = (&l.moe, &sc.moe) {
            // MoE layer (26B-A4B): residual + dense MLP + routed experts in parallel.
            g4::post_attn_q8x(
                ctx,
                pass,
                &sc.attn,
                &l.post_attn_norm,
                &sc.x,
                &sc.r,
                [&l.ffn_norm, &mw.pre_ffw_norm_2, &mw.router_w],
                [&sc.n1, &sc.n2, &sc.t],
                m,
                h,
                eps,
                [q8, q8e],
                xh.then_some(&ms.n2h),
            )?;
            pass.memory_barrier()?;
            // When streaming experts from SSD, run the tiny router projection
            // first and signal `routed` immediately so the host SSD read threads
            // fetch missed experts in parallel while the GPU executes the dense
            // GeGLU MLP (`gate`, `up`, `geglu`, `down`).
            let cached_seq = if let Some(cache) = &self.expert_cache
                && mw.slot_of.is_some()
            {
                self.proj(ctx, pass, sc, &[(&mw.router, &ms.rlogits)], &sc.t, m)?;
                pass.memory_barrier()?;
                g4::router(
                    ctx,
                    pass,
                    &ms.rlogits,
                    &mw.down_scale,
                    &ms.sel,
                    &ms.rw,
                    m,
                    cfg.n_expert,
                    cfg.n_expert_used,
                )?;
                let link = cache.link();
                let seq = link.enqueue(il, &ms.sel, m * cfg.n_expert_used);
                pass.on_abandon(link.canceller(seq));
                pass.signal_event(&link.routed, seq)?;
                self.proj_q8(
                    ctx,
                    pass,
                    sc,
                    &[(&l.gate, &sc.g), (&l.up, &sc.u)],
                    &sc.n1,
                    m,
                    pre,
                )?;
                pass.memory_barrier()?;
                g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
                Some((link, seq))
            } else {
                self.proj_q8(
                    ctx,
                    pass,
                    sc,
                    &[(&l.gate, &sc.g), (&l.up, &sc.u)],
                    &sc.n1,
                    m,
                    pre,
                )?;
                // Prompt runs share `sc.xb` across `proj_q8` / `proj` when
                // `gemm_bx_takes` converts the input to bfloat16; finish reading
                // `sc.xb` in gate/up before the router projection overwrites it.
                if m > MAX_ROWS
                    || (self.q8x && mw.router.ty == crate::gguf::GgmlType::Q5K)
                {
                    pass.memory_barrier()?;
                }
                self.proj(ctx, pass, sc, &[(&mw.router, &ms.rlogits)], &sc.t, m)?;
                pass.memory_barrier()?;
                g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
                g4::router(
                    ctx,
                    pass,
                    &ms.rlogits,
                    &mw.down_scale,
                    &ms.sel,
                    &ms.rw,
                    m,
                    cfg.n_expert,
                    cfg.n_expert_used,
                )?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
                None
            };
            if let Some((link, seq)) = cached_seq {
                pass.wait_event(&link.ready, seq)?;
            }
            let is_mlx_moe =
                mw.gate_up_exps.mlx.is_some() || mw.down_exps.mlx.is_some();
            if m > sc.verify_rows && !is_mlx_moe {
                // A prompt run: grouped by expert on the matrix units (or SGEMM).
                let slot_arg = mw.slot_of.as_ref().map(|t| (t, mw.n_slots));
                g4::moe_grouped_slotted(
                    ctx,
                    pass,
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
            } else if is_mlx_moe {
                // Native MLX F32 MoE path: chunk into `sc.verify_rows` so
                // `ms.emid` stays bounded across prefill, verify, and decode.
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
                        pass,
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
                        pass,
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
                let sel_eff = if let Some(slot_of) = &mw.slot_of {
                    crate::kernels::moe::moe_remap_slots(
                        ctx,
                        pass,
                        &ms.sel,
                        slot_of,
                        &ms.slots,
                        m * cfg.n_expert_used,
                    )?;
                    pass.memory_barrier()?;
                    &ms.slots
                } else {
                    &ms.sel
                };
                if xh {
                    g4::moe_gate_up_xh(
                        ctx,
                        pass,
                        &mw.gate_up_exps,
                        cfg.ff_expert,
                        &ms.n2h,
                        sel_eff,
                        &ms.emid,
                        &ms.emid_h,
                        m,
                        cfg.n_expert_used,
                    )?;
                    pass.memory_barrier()?;
                    g4::moe_down_xh(
                        ctx,
                        pass,
                        &mw.down_exps,
                        h,
                        &ms.emid_h,
                        sel_eff,
                        &ms.rw,
                        &sc.m2,
                        m,
                        cfg.n_expert_used,
                    )?;
                } else {
                    g4::moe_gate_up_q8x(
                        ctx,
                        pass,
                        &mw.gate_up_exps,
                        cfg.ff_expert,
                        &sc.n2,
                        sel_eff,
                        &ms.emid,
                        m,
                        cfg.n_expert_used,
                        q8e,
                    )?;
                    pass.memory_barrier()?;
                    g4::moe_down(
                        ctx,
                        pass,
                        &mw.down_exps,
                        h,
                        &ms.emid,
                        sel_eff,
                        &ms.rw,
                        &sc.m2,
                        m,
                        cfg.n_expert_used,
                    )?;
                }
            }
            pass.memory_barrier()?;
            // The FFN's end, with the next layer's input norm (or the head's).
            g4::ffn_out_q8x(
                ctx,
                pass,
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
                q8,
            )?;
            pass.memory_barrier()
        } else {
            // Dense layer (E2B / E4B / 31B): attention residual + dense GeGLU MLP + optional PLE.
            g4::post_attn_dense(
                ctx,
                pass,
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
            self.proj(ctx, pass, sc, &[(&l.gate, &sc.g), (&l.up, &sc.u)], &sc.n1, m)?;
            pass.memory_barrier()?;
            g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
            pass.memory_barrier()?;
            self.proj(ctx, pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
            pass.memory_barrier()?;
            if let (Some(ple_l), Some(ple_sc)) = (&l.ple, &sc.ple) {
                g4::ffn_residual(
                    ctx,
                    pass,
                    &sc.m1,
                    &l.post_ffw_norm,
                    &sc.r,
                    &sc.n2,
                    m,
                    h,
                    eps,
                )?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, sc, &[(&ple_l.inp_gate, &ple_sc.g)], &sc.n2, m)?;
                pass.memory_barrier()?;
                let ple_il =
                    ple_sc.ple.view(il * m * cfg.ple_dim, &[m * cfg.ple_dim])?;
                g4::ple_gate_mul(ctx, pass, &ple_sc.g, &ple_il, m * cfg.ple_dim)?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, sc, &[(&ple_l.proj, &ple_sc.p)], &ple_sc.g, m)?;
                pass.memory_barrier()?;
                g4::ffn_out1(
                    ctx,
                    pass,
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
                pass.memory_barrier()
            } else {
                g4::ffn_out1(
                    ctx,
                    pass,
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
                pass.memory_barrier()
            }
        }
    }

    /// Runs a prompt prefill chunk (`m > sc.verify_rows && m >= ane.min_rows`)
    /// with Linux H16/H17 ANE offloading of dense GeGLU MLPs (overlapping GPU
    /// routed MoE and SSD expert reads) and attention Q/K/O projections.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_rows_ext_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        ane: &super::ane_prefill::Gemma4AnePrefill,
        st: &Gemma4State,
        sc: &Scratch,
        m: usize,
        logits: Logits,
        ple_tokens: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
        non_causal_k_max: usize,
        tail: impl FnOnce(&ComputePass<'a>) -> Result<()>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let n = cfg.n_layer;
        let pos0 = st.pos;
        ensure!((1..=sc.rows).contains(&m), "step of {m} rows");
        ensure!(logits != Logits::All || m <= sc.verify_rows, "logits of {m} rows");
        ensure!(
            pos0 + m <= st.capacity,
            "state capacity {} for position {}",
            st.capacity,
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

        // Embed + optional multimodal soft scatter + optional PLE + layer 0 norm.
        g4::embed(
            ctx,
            &pass,
            &self.embed,
            &sc.tokens,
            &sc.x,
            m,
            (cfg.hidden as f32).sqrt(),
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
            let pt = ple_tokens.unwrap_or(&sc.tokens);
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
                g4::copy(
                    ctx,
                    &pass,
                    &sc.h_row(m - 1, cfg.hidden)?,
                    &st.h_last,
                    cfg.hidden,
                )?;
                self.encode_head(ctx, &pass, sc, m, logits)?;
                tail(&pass)?;
                ring.push(pass.commit()?)?;
                return ring.wait_all();
            }
        }
        ring.wait_all()
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn encode_layer_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        ane: &super::ane_prefill::Gemma4AnePrefill,
        mut pass: ComputePass<'a>,
        ring: &mut crate::ane_ffn::PendingRing<'a>,
        begin_pass: &impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        st: &Gemma4State,
        sc: &Scratch,
        il: usize,
        m: usize,
        non_causal_k_max: usize,
    ) -> Result<ComputePass<'a>> {
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let kv_il = cfg.kv_source[il];
        let c = &st.layers[kv_il];
        let k_norm = self.layers[kv_il].k_norm.as_ref().expect("kv source has k_norm");
        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let pos0 = st.pos;
        let kw = cfg.kv_width(il);
        let (qw, d) = (cfg.q_width(il), cfg.head_dim_of(il));
        let a = AttnShape {
            head_dim: d,
            heads: cfg.n_head,
            kv_heads: cfg.n_head_kv[il],
            ring: c.slots,
            window: if c.swa { cfg.window } else { 0 },
            k_cache: &c.k,
            v_cache: &c.v,
            k_rot: cfg.k_rot[il],
            k_norm,
        };
        let layer_k_max = if c.swa { non_causal_k_max } else { 0 };
        let turn = ATTN_ROWS;

        // 1. Attention Q/K/V projections (ANE + concurrent GPU V or K overlap).
        if cfg.has_kv(il) {
            let k_w = l.k.as_ref().expect("kv layer has k");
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
                    // Global layer (k == v) or unfused: ANE computes Q while GPU
                    // computes K (and V if present).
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
                    (!c.swa).then_some(&self.rope_freqs),
                    &qo_all,
                    pos0,
                    m,
                    cfg.rope_base_of(il),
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
                        (!c.swa).then_some(&self.rope_freqs),
                        &qo,
                        pos0 + off,
                        n,
                        cfg.rope_base_of(il),
                        eps,
                    )?;
                    pass.memory_barrier()?;
                    ensure!(
                        n > sc.verify_rows
                            || g4::attn_chunks(&a, pos0 + off, n) <= sc.chunks,
                        "attention past the scratch's {} chunks",
                        sc.chunks
                    );
                    g4::attention_q8x(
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
                (!c.swa).then_some(&self.rope_freqs),
                &qo_all,
                pos0,
                m,
                cfg.rope_base_of(il),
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

        // 2. Attention output projection (75% ANE / 25% GPU row split).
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
                // Kick fused GeGLU MLP (`2816 -> 2112 -> 2816`) onto ANE so it
                // runs 100% concurrently with GPU router, SSD expert reads, and
                // `moe_grouped_slotted`.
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
                let (first_cm, total_m) =
                    ane.unpack_dense_ffn(ctx, &pass, il, &sc.m1, ffn_state)?;
                if first_cm < total_m {
                    // Commit the pass carrying `signal_event(routed)` /
                    // `wait_event(ready)` before `run_dense_ffn_tail` starts
                    // new sub-chunk passes (`on_abandon` disarms on commit).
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

    fn encode_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Scratch,
        m: usize,
        logits: Logits,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if logits == Logits::None {
            return Ok(());
        }
        let (first, rows) = if logits == Logits::All { (0, m) } else { (m - 1, 1) };
        // The last layer's FFN end left rmsnorm(x) output_norm in sc.h.
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let chunk = k::gemv_max_rows(head.ty);
        for (c0, n) in row_chunks(rows, chunk) {
            let hn = sc.h.view((first + c0) * cfg.hidden, &[n * cfg.hidden])?;
            let lo = sc.logits.view(c0 * cfg.vocab, &[n * cfg.vocab])?;
            k::gemv(ctx, pass, head, &hn, &lo, n)?;
        }
        pass.memory_barrier()?;
        if cfg.softcap > 0.0 {
            g4::softcap(ctx, pass, &sc.logits, rows * cfg.vocab, cfg.softcap)?;
            pass.memory_barrier()?;
        }
        Ok(())
    }

    /// Encodes one or more preprocessed Gemma 4 vision inputs through the loaded
    /// `gemma4v` vision tower, returning flat F32 soft tokens `[total_soft * hidden]`.
    pub fn encode_vision(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        inputs: &[&crate::embeddinggemma2::media::VisionInput],
    ) -> Result<Vec<f32>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let mm = self
            .mmproj
            .as_ref()
            .context("vision input provided, but no mmproj is loaded")?;
        let tower =
            mm.vision.as_ref().context("loaded mmproj has no vision encoder")?;
        let v_sc = match &mut sc.vision {
            Some(s) => s,
            None => sc.vision.insert(tower.new_scratch(
                ctx,
                crate::embeddinggemma2::vision::MAX_VISION_PATCHES.min(4096),
            )?),
        };
        tower.encode_batch(ctx, v_sc, inputs)
    }

    /// Encodes one or more preprocessed Gemma 4 log-mel audio chunks through the
    /// loaded `gemma4a` Conformer tower, returning flat F32 soft tokens
    /// `[total_soft * hidden]`.
    pub fn encode_audio(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        chunks: &[crate::embeddinggemma2::media::AudioMelChunk],
    ) -> Result<Vec<f32>> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let mm = self
            .mmproj
            .as_ref()
            .context("audio input provided, but no mmproj is loaded")?;
        let tower = mm.audio.as_ref().context("loaded mmproj has no audio encoder")?;
        let a_sc = match &mut sc.audio {
            Some(s) => s,
            None => sc.audio.insert(tower.new_scratch(
                ctx,
                crate::embeddinggemma2::audio::DEFAULT_AUDIO_MAX_FRAMES,
            )?),
        };
        let mut out = Vec::new();
        for chunk in chunks {
            let emb = tower.encode_chunk(ctx, a_sc, chunk)?;
            out.extend_from_slice(&emb);
        }
        Ok(out)
    }

    /// Feeds a whole prompt in runs of `prefill_rows`, leaving the last
    /// row's logits.
    pub fn prefill(
        &self,
        ctx: &MetalContext,
        st: &mut Gemma4State,
        sc: &Scratch,
        tokens: &[u32],
    ) -> Result<()> {
        ensure!(!tokens.is_empty(), "empty prefill");
        let n = tokens.len().div_ceil(self.prefill_rows);
        for (i, chunk) in tokens.chunks(self.prefill_rows).enumerate() {
            let l = if i + 1 == n { Logits::Last } else { Logits::None };
            self.forward(ctx, st, sc, chunk, l)
                .with_context(|| format!("prefill run {i} at {}", st.pos))?;
        }
        Ok(())
    }

    /// Feeds `tokens` starting at `st.pos`, scattering any intersecting
    /// multimodal soft-token embeddings (`media`, in full-prompt coordinates)
    /// into layer 0's residual, zeroing PLE token IDs on soft-token rows, and
    /// running each non-causal image span (`span.non_causal && cfg.vision_non_causal()`)
    /// as its own chunk with non-causal SWA attention.
    ///
    /// Stops before the next chunk if `stop()` returns true; returns the number
    /// of tokens fed.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with_media(
        &self,
        ctx: &MetalContext,
        st: &mut Gemma4State,
        sc: &mut Scratch,
        tokens: &[u32],
        media: &[(MediaSpan, &[f32])],
        want_last_logits: bool,
        draw: Option<crate::engine::Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prefill");
        let pos0 = st.pos;
        let end = pos0 + tokens.len();
        let h = self.cfg.hidden;

        // Collect and validate spans overlapping `pos0..end`.
        let mut active: Vec<(MediaSpan, &[f32])> = media
            .iter()
            .copied()
            .filter(|(sp, _)| sp.len > 0 && sp.end() > pos0 && sp.start < end)
            .collect();
        active.sort_by_key(|(sp, _)| sp.start);
        for pair in active.windows(2) {
            ensure!(
                pair[0].0.end() <= pair[1].0.start,
                "overlapping media spans {:?} and {:?}",
                pair[0].0,
                pair[1].0
            );
        }
        for &(sp, embs) in &active {
            ensure!(
                embs.len() == sp.len * h,
                "media span {:?} embeddings len {} != {} * {}",
                sp,
                embs.len(),
                sp.len,
                h
            );
        }

        let use_non_causal = self.cfg.vision_non_causal();
        let mut fed = 0usize;
        let mut chunk_soft_f32: Vec<f32> = Vec::new();
        let mut chunk_soft_rows: Vec<u32> = Vec::new();
        let mut ple_toks: Vec<u32> = Vec::new();

        while fed < tokens.len() {
            if stop() {
                return Ok(fed);
            }
            let cur = pos0 + fed;
            let next_nc = if use_non_causal {
                active
                    .iter()
                    .map(|(sp, _)| *sp)
                    .find(|sp| sp.non_causal && sp.end() > cur)
            } else {
                None
            };
            let (m, non_causal_k_max) = match next_nc {
                Some(nc) if cur < nc.start => {
                    (self.prefill_rows.min(nc.start - cur), 0usize)
                }
                Some(nc) => {
                    ensure!(
                        cur == nc.start && nc.end() <= end,
                        "non-causal media span {:?} cannot be split across prefill range {pos0}..{end} (at {cur})",
                        nc
                    );
                    ensure!(
                        nc.len <= sc.rows,
                        "non-causal media span of {} tokens exceeds scratch rows {}",
                        nc.len,
                        sc.rows
                    );
                    (nc.len, nc.end())
                }
                None => (self.prefill_rows.min(end - cur), 0usize),
            };

            let chunk = &tokens[fed..fed + m];
            let chunk_end = cur + m;
            let last = fed + m == tokens.len();

            chunk_soft_f32.clear();
            chunk_soft_rows.clear();
            for &(sp, embs) in &active {
                if sp.end() <= cur || sp.start >= chunk_end {
                    continue;
                }
                let ov_lo = sp.start.max(cur);
                let ov_hi = sp.end().min(chunk_end);
                for p in ov_lo..ov_hi {
                    chunk_soft_rows.push((p - cur) as u32);
                    let src = (p - sp.start) * h;
                    chunk_soft_f32.extend_from_slice(&embs[src..src + h]);
                }
            }

            sc.stage_tokens(chunk)?;
            let n_soft = chunk_soft_rows.len();
            if n_soft > 0 {
                sc.stage_soft(ctx, &chunk_soft_f32, &chunk_soft_rows)?;
            }
            let use_ple_override = self.cfg.has_ple() && n_soft > 0;
            if use_ple_override {
                ple_toks.clear();
                ple_toks.extend_from_slice(chunk);
                for &r in &chunk_soft_rows {
                    ple_toks[r as usize] = 0;
                }
                sc.stage_ple_tokens(&ple_toks)?;
            }

            let logits = if last && (want_last_logits || draw.is_some()) {
                Logits::Last
            } else {
                Logits::None
            };
            let sc_ref: &Scratch = sc;
            let ple_override = if use_ple_override {
                sc_ref.ple.as_ref().map(|p| &p.tokens)
            } else {
                None
            };
            let soft_arg = if n_soft > 0 {
                Some((
                    sc_ref.soft_buf.as_ref().expect("soft_buf staged"),
                    sc_ref.soft_rows.as_ref().expect("soft_rows staged"),
                    n_soft,
                ))
            } else {
                None
            };

            self.run_rows_ext(
                ctx,
                st,
                sc_ref,
                m,
                logits,
                ple_override,
                soft_arg,
                non_causal_k_max,
                |pass| {
                    if let (true, Some(d)) = (last, draw) {
                        let out = sc_ref.next_token.view(0, &[1])?;
                        crate::kernels::sample::sample_f32(
                            ctx,
                            pass,
                            &sc_ref.logits_last,
                            sc_ref.sampler(),
                            d.params,
                            d.step,
                            &out,
                        )?;
                    }
                    Ok(())
                },
            )?;
            st.pos += m;
            fed += m;
        }
        Ok(fed)
    }

    /// Feeds a full multimodal prompt, leaving the last row's logits in
    /// `sc.logits_last`.
    pub fn prefill_media_logits(
        &self,
        ctx: &MetalContext,
        st: &mut Gemma4State,
        sc: &mut Scratch,
        tokens: &[u32],
        media: &[(MediaSpan, &[f32])],
    ) -> Result<()> {
        self.prefill_with_media(ctx, st, sc, tokens, media, true, None, &|| false)?;
        Ok(())
    }
}
