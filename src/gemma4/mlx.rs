//! Native oMLX / MLX safetensors checkpoint loader for Gemma 4 (`gemma4`).
//!
//! Loads published mixed-precision MLX directories such as
//! `Jundot/gemma-4-26B-A4B-it-oQ6e-mtp` directly into Lily's F32-graph
//! [`Gemma4Model`] via [`QWeight::from_mlx`] with zero GGUF repacking:
//! - Affine packed weights (`bits ∈ {2, 3, 4, 5, 6, 8}`, `group_size ∈ {32, 64, 128}`)
//!   stay packed in `U32` codes + `BF16` scales/biases on the GPU.
//! - OCP MXFP8 weights (`E4M3FN` codes + `UE8M0` byte scales, `group_size = 32`)
//!   stay in native byte-packed form on the GPU.
//! - Unquantized `BF16` / `F32` linear matrices (e.g. `router.proj.weight`) are
//!   loaded as `GgmlType::Bf16` / `GgmlType::F32` `QWeight`s.
//! - 3D stacked MoE `experts.switch_glu.{gate_proj, up_proj}` (`[E, ff, words]`)
//!   are streamed expert-by-expert into `[E * 2 * ff, words]` (per expert:
//!   `ff` gate rows followed by `ff` up rows) with zero full-tensor host copy,
//!   matching [`crate::kernels::gemma4::moe_gate_up`]'s fused layout.
//! - Gemma 4 HF/oMLX `Gemma4RMSNorm` stores raw `gamma` weights directly
//!   (no `+ 1.0` offset, unlike Gemma 1/2/3).
//! - Vision tower (`vision_tower.*`, `embed_vision.*`, ...) and MTP tensors
//!   (`language_model.mtp.*`, `mtp.*`) are skipped cleanly when present; any
//!   other unconsumed tensor fails loudly so schema drift is never silent.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use serde_json::Value;

use super::config::{Config, k_rot_of, resolve_kv_source};
use super::model::{
    Gemma4Model, LayerW, MAX_SEQ, MoeLayerW, PREFILL_ROWS, PleGlobalW, PleLayerW,
    ring_slots,
};
#[cfg(target_os = "macos")]
use objc2_metal::MTLBuffer;

use crate::gguf::GgmlType;
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, MetalContext};
use crate::safetensors::{Checkpoint, SafetensorsDType, TensorMeta};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

/// Tensor name prefixes skipped cleanly when loading text-only weights.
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

/// Returns `true` when `dir` is a Gemma 4 MLX / oMLX safetensors directory
/// compatible with this loader (has `config.json` with `model_type` `gemma4` or
/// `gemma4_text`, safetensors shards, and does not use raw-HF `experts.gate_up_proj`).
pub fn is_mlx_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let has_weights = dir.join("model.safetensors.index.json").is_file()
        || dir.join("model.safetensors").is_file();
    if !has_weights || parse_hf_dir(dir).is_err() {
        return false;
    }
    let Ok(ckpt) = Checkpoint::open(dir) else {
        return false;
    };
    if detect_prefixes(&ckpt).is_err() {
        return false;
    }
    !ckpt.names().any(|n| n.contains(".experts.gate_up_proj"))
}

/// Parsed HuggingFace / oMLX Gemma 4 configuration and derived RoPE factors.
#[derive(Clone, Debug)]
pub struct HfConfig {
    pub cfg: Config,
    pub attention_k_eq_v: bool,
    pub tie_word_embeddings: bool,
    pub eos_ids: Vec<u32>,
    /// Global-attention RoPE frequency factors (`[head_dim / 2]`): `1.0` for
    /// rotated pairs and `1e30` for unrotated pairs under proportional RoPE.
    pub rope_freqs: Vec<f32>,
}

/// Parses `config.json` from an MLX / HF Gemma 4 directory.
pub fn parse_hf_dir(dir: &Path) -> Result<HfConfig> {
    let path = dir.join("config.json");
    let bytes =
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let root: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing {}", path.display()))?;
    parse_hf_value(&root)
}

/// Parses a Gemma 4 HF / oMLX `config.json` value.
pub fn parse_hf_value(root: &Value) -> Result<HfConfig> {
    let top_type = root.get("model_type").and_then(Value::as_str);
    let tc = root.get("text_config").filter(|v| v.is_object()).unwrap_or(root);
    let text_type = tc.get("model_type").and_then(Value::as_str);
    ensure!(
        matches!(top_type, Some("gemma4" | "gemma4_text"))
            || matches!(text_type, Some("gemma4" | "gemma4_text")),
        "expected model_type \"gemma4\", got top={top_type:?}, text={text_type:?}"
    );

    if let Some(q) =
        root.get("quantization").or_else(|| root.get("quantization_config"))
    {
        validate_quant_json(q)?;
    }

    let get_val = |k: &str| tc.get(k).or_else(|| root.get(k));
    let get_usize = |k: &str| -> Result<usize> {
        let v = get_val(k)
            .with_context(|| format!("config.json missing {k}"))?
            .as_u64()
            .with_context(|| {
                format!("config.json {k} is not a non-negative integer")
            })?;
        usize::try_from(v)
            .with_context(|| format!("config.json {k}={v} overflows usize"))
    };
    let get_usize_or = |k: &str, default: usize| -> Result<usize> {
        if get_val(k).is_some() { get_usize(k) } else { Ok(default) }
    };
    let get_f32_or = |k: &str, default: f32| -> Result<f32> {
        match get_val(k) {
            Some(v) => {
                let f = v
                    .as_f64()
                    .with_context(|| format!("config.json {k} is not a number"))?
                    as f32;
                ensure!(f.is_finite(), "config.json {k} is non-finite ({f})");
                Ok(f)
            }
            None => Ok(default),
        }
    };
    let get_bool_or = |k: &str, default: bool| -> Result<bool> {
        match get_val(k) {
            Some(v) => {
                v.as_bool().with_context(|| format!("config.json {k} is not a bool"))
            }
            None => Ok(default),
        }
    };

    let n_layer = get_usize("num_hidden_layers")?;
    ensure!(n_layer > 0, "num_hidden_layers is 0");
    let hidden = get_usize("hidden_size")?;
    let vocab = get_usize("vocab_size")?;
    let n_head = get_usize("num_attention_heads")?;
    let head_dim_swa = get_usize("head_dim")?;
    let head_dim = get_usize_or("global_head_dim", head_dim_swa)?;
    let kv_swa = get_usize_or("num_key_value_heads", n_head)?;
    let kv_global = get_usize_or("num_global_key_value_heads", kv_swa)?;
    let window = get_usize_or("sliding_window", 1024)?;
    let attention_k_eq_v = get_bool_or("attention_k_eq_v", false)?;
    let tie_word_embeddings = get_bool_or("tie_word_embeddings", true)?;
    let rms_eps = get_f32_or("rms_norm_eps", 1e-6)?;
    let softcap = get_f32_or("final_logit_softcapping", 0.0)?;
    let context_length = get_usize_or("max_position_embeddings", MAX_SEQ)?;
    let ple_dim = get_usize_or("hidden_size_per_layer_input", 0)?;
    let shared_kv_layers = get_usize_or("num_kv_shared_layers", 0)?;

    let layer_types = get_val("layer_types")
        .context("config.json missing layer_types")?
        .as_array()
        .context("config.json layer_types is not an array")?;
    ensure!(
        layer_types.len() == n_layer,
        "layer_types has {} entries for {n_layer} layers",
        layer_types.len()
    );
    let swa: Vec<bool> = layer_types
        .iter()
        .enumerate()
        .map(|(il, v)| match v.as_str() {
            Some("sliding_attention") => Ok(true),
            Some("full_attention") => Ok(false),
            other => bail!("layer {il}: unsupported layer_type {other:?}"),
        })
        .collect::<Result<_>>()?;
    let n_head_kv: Vec<usize> =
        swa.iter().map(|&s| if s { kv_swa } else { kv_global }).collect();
    let kv_source = resolve_kv_source(n_layer, shared_kv_layers, &swa)?;

    let ff = match get_val("intermediate_size")
        .context("config.json missing intermediate_size")?
    {
        Value::Array(arr) => {
            ensure!(
                arr.len() == n_layer,
                "intermediate_size has {} entries for {n_layer} layers",
                arr.len()
            );
            arr.iter()
                .map(|x| {
                    let v = x.as_u64().context(
                        "intermediate_size entry is not a non-negative integer",
                    )?;
                    usize::try_from(v)
                        .context("intermediate_size entry overflows usize")
                })
                .collect::<Result<Vec<_>>>()?
        }
        v => {
            let n = v.as_u64().context(
                "config.json intermediate_size is not a non-negative integer",
            )?;
            vec![
                usize::try_from(n).context("intermediate_size overflows usize")?;
                n_layer
            ]
        }
    };

    let n_expert_raw = get_usize_or("num_experts", 0)?;
    let enable_moe = get_bool_or("enable_moe_block", n_expert_raw > 0)?;
    let (n_expert, n_expert_used, ff_expert) = if enable_moe {
        let e = n_expert_raw;
        let k = get_usize("top_k_experts")?;
        let mff = get_usize("moe_intermediate_size")?;
        ensure!(e > 0, "enable_moe_block is true but num_experts is 0");
        (e, k, mff)
    } else {
        (0, 0, 0)
    };

    let (rope_base, rope_base_swa, partial_rotary_factor) =
        parse_rope_params(tc, root)?;
    let rope_freqs = build_rope_freqs(head_dim, partial_rotary_factor)?;

    let bos = match get_val("bos_token_id") {
        Some(v) => u32::try_from(
            v.as_u64()
                .context("config.json bos_token_id is not a non-negative integer")?,
        )
        .context("config.json bos_token_id overflows u32")?,
        None => 2,
    };
    let eos_ids = match get_val("eos_token_id") {
        Some(Value::Array(arr)) => {
            let mut ids = Vec::with_capacity(arr.len());
            for x in arr {
                let id = u32::try_from(
                    x.as_u64()
                        .context("eos_token_id entry is not a non-negative integer")?,
                )
                .context("eos_token_id entry overflows u32")?;
                ids.push(id);
            }
            ensure!(!ids.is_empty(), "config.json eos_token_id array is empty");
            ids
        }
        Some(v) => {
            let id =
                u32::try_from(v.as_u64().context(
                    "config.json eos_token_id is not a non-negative integer",
                )?)
                .context("config.json eos_token_id overflows u32")?;
            vec![id]
        }
        None => vec![1],
    };
    let eos = eos_ids[0];

    let mut k_rot = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        if il < n_layer - shared_kv_layers {
            let ff = (!swa[il] && attention_k_eq_v).then_some(rope_freqs.as_slice());
            let d = if swa[il] { head_dim_swa } else { head_dim };
            k_rot.push(k_rot_of(d, ff));
        } else {
            k_rot.push(k_rot[kv_source[il]]);
        }
    }

    let cfg = Config {
        n_layer,
        hidden,
        vocab,
        ff,
        ff_expert,
        n_expert,
        n_expert_used,
        ple_dim,
        shared_kv_layers,
        kv_source,
        n_head,
        swa,
        n_head_kv,
        head_dim,
        head_dim_swa,
        window,
        rope_base,
        rope_base_swa,
        rms_eps,
        softcap,
        context_length,
        bos,
        eos,
        k_rot,
    };
    cfg.validate()?;

    Ok(HfConfig { cfg, attention_k_eq_v, tie_word_embeddings, eos_ids, rope_freqs })
}

fn validate_quant_json(q: &Value) -> Result<()> {
    let Some(obj) = q.as_object() else {
        bail!("config.json quantization must be an object");
    };
    let check_spec = |label: &str, m: &serde_json::Map<String, Value>| -> Result<()> {
        let mode = m.get("mode").and_then(Value::as_str).unwrap_or("affine");
        match mode {
            "affine" => {
                if let Some(bits) = m.get("bits").and_then(Value::as_u64) {
                    ensure!(
                        matches!(bits, 2 | 3 | 4 | 5 | 6 | 8),
                        "{label}: unsupported affine bits={bits} (expected 2, 3, 4, 5, 6, or 8)"
                    );
                }
                if let Some(gs) = m.get("group_size").and_then(Value::as_u64) {
                    ensure!(
                        matches!(gs, 32 | 64 | 128),
                        "{label}: unsupported affine group_size={gs} (expected 32, 64, or 128)"
                    );
                }
            }
            "mxfp8" => {
                if let Some(gs) = m.get("group_size").and_then(Value::as_u64) {
                    ensure!(
                        gs == 32,
                        "{label}: MXFP8 requires group_size=32, got {gs}"
                    );
                }
            }
            other => bail!("{label}: unsupported MLX quantization mode {other:?}"),
        }
        Ok(())
    };
    check_spec("quantization", obj)?;
    for (k, v) in obj {
        if let Some(sub) = v.as_object() {
            check_spec(&format!("quantization[{k}]"), sub)?;
        }
    }
    Ok(())
}

fn parse_rope_params(tc: &Value, root: &Value) -> Result<(f32, f32, f64)> {
    let get = |k: &str| tc.get(k).or_else(|| root.get(k));
    if let Some(rp) = get("rope_parameters").and_then(Value::as_object) {
        let (full_theta, partial) = match rp
            .get("full_attention")
            .and_then(Value::as_object)
        {
            Some(fa) => {
                let rtype =
                    fa.get("rope_type").and_then(Value::as_str).unwrap_or("default");
                ensure!(
                    matches!(rtype, "default" | "proportional"),
                    "unsupported full_attention rope_type {rtype:?}"
                );
                let theta =
                    fa.get("rope_theta").and_then(Value::as_f64).unwrap_or(1_000_000.0)
                        as f32;
                let partial = fa
                    .get("partial_rotary_factor")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                ensure!(
                    rtype == "proportional" || (partial - 1.0).abs() < 1e-6,
                    "unsupported full_attention rope_type={rtype:?} with partial_rotary_factor={partial}"
                );
                (theta, partial)
            }
            None => (1_000_000.0, 1.0),
        };
        let swa_theta = match rp.get("sliding_attention").and_then(Value::as_object) {
            Some(sa) => {
                let rtype =
                    sa.get("rope_type").and_then(Value::as_str).unwrap_or("default");
                ensure!(
                    rtype == "default",
                    "unsupported sliding_attention rope_type {rtype:?}"
                );
                let p = sa
                    .get("partial_rotary_factor")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                ensure!(
                    (p - 1.0).abs() < 1e-6,
                    "sliding_attention partial_rotary_factor {p} is not supported"
                );
                sa.get("rope_theta").and_then(Value::as_f64).unwrap_or(10_000.0) as f32
            }
            None => 10_000.0,
        };
        return Ok((full_theta, swa_theta, partial));
    }
    let full_theta =
        get("rope_theta").and_then(Value::as_f64).unwrap_or(1_000_000.0) as f32;
    let swa_theta =
        get("rope_local_base_freq").and_then(Value::as_f64).unwrap_or(10_000.0) as f32;
    let partial = get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0);
    Ok((full_theta, swa_theta, partial))
}

/// Builds `[head_dim / 2]` RoPE frequency factors for Gemma 4 proportional RoPE:
/// `1.0` for the first `rot_pairs` pairs and `1e30` for unrotated pairs, matching
/// `gemma4_qkv_*`'s `ff < 1e20` check.
pub(crate) fn build_rope_freqs(
    head_dim: usize,
    partial_rotary_factor: f64,
) -> Result<Vec<f32>> {
    ensure!(
        partial_rotary_factor.is_finite()
            && partial_rotary_factor > 0.0
            && partial_rotary_factor <= 1.0,
        "invalid partial_rotary_factor {partial_rotary_factor}"
    );
    let half = head_dim / 2;
    if (partial_rotary_factor - 1.0).abs() < 1e-6 {
        return Ok(vec![1.0; half]);
    }
    let rot_f = head_dim as f64 * partial_rotary_factor;
    let rot_dim = rot_f.round() as usize;
    ensure!(
        (rot_f - rot_dim as f64).abs() < 1e-6
            && rot_dim >= 2
            && rot_dim.is_multiple_of(2),
        "partial_rotary_factor {partial_rotary_factor} gives invalid rot_dim={rot_f} for head_dim={head_dim}"
    );
    let rot_pairs = rot_dim / 2;
    ensure!(rot_pairs < half, "rot_pairs {rot_pairs} >= half {half}");
    let mut ff = vec![1e30f32; half];
    for v in &mut ff[..rot_pairs] {
        *v = 1.0;
    }
    Ok(ff)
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
        key.extend_from_slice(
            crate::engine::checkpoint::file_generation(&path)?.as_bytes(),
        );
    }
    let hash = crate::sha256::hex(&crate::sha256::sha256(&key));
    let id = format!("gemma4-mlx-{hash}");
    #[cfg(target_os = "linux")]
    let id = format!("{id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
    #[cfg(not(target_os = "linux"))]
    let _ = ctx;
    Ok(id)
}

/// Loads a Gemma 4 oMLX / MLX safetensors directory checkpoint onto `ctx`.
pub fn load_model(
    ctx: &MetalContext,
    dir: &Path,
    lock: impl FnOnce() -> Result<()>,
) -> Result<Gemma4Model> {
    lock()?;
    let hf = parse_hf_dir(dir)?;
    let mut cfg = hf.cfg;
    let ckpt = Checkpoint::open(dir)?;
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
            proj_norm: loader
                .f32(&format!("{pfx}per_layer_projection_norm.weight"), cfg.ple_dim)?,
        })
    } else {
        None
    };

    let mut layers = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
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
            let rw_vec: Vec<f32> = r_scale.iter().map(|&v| v * inv_sqrt_h).collect();
            let router_w = Tensor::from_f32(ctx, &rw_vec, &[h])?;
            loader.track_buffer(&router_w);
            let down_scale =
                loader.f32(&format!("{lp}.router.per_expert_scale"), cfg.n_expert)?;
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
        });
    }

    loader.finish()?;
    let stop_ids = super::tokenizer::stop_ids_from_dir(dir, &hf.eos_ids);
    let swa_ring_slots = ring_slots(&cfg);
    let context_cap = cfg.context_length.min(MAX_SEQ);
    let mlx_buffers = loader.into_buffers();

    Ok(Gemma4Model {
        cfg,
        checkpoint_id,
        gguf: None,
        mapped: None,
        mlx_buffers,
        stop_ids,
        layers,
        embed,
        lm_head,
        ple,
        output_norm,
        rope_freqs,
        draft: None,
        mmproj: None,
        swa_ring_slots,
        drafts: 0,
        verify_max_rows: super::model::MAX_ROWS,
        draft_min_prob: 0.0,
        memory_limit: None,
        acquire_reserve: None,
        prefill_rows: PREFILL_ROWS,
        q8x: false,
        q8x_experts: false,
        xh_experts: false,
        context_cap,
        expert_cache: None,
        #[cfg(target_os = "linux")]
        ane: None,
    })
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
                .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
                .collect()),
            SafetensorsDType::BF16 => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes(c.try_into().expect("2 bytes")).to_f32())
                .collect()),
            SafetensorsDType::F16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes(c.try_into().expect("2 bytes")).to_f32())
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
    /// unquantized BF16/F32.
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
        Ok(QuantWeights { codes, scales, biases, group_size: gs, bits })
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
        Ok(QuantWeights { codes, scales, biases, group_size: 32, bits: 8 })
    }

    /// Streams two 3D `[E, ff, cols]` expert tensors (`gate_proj`, `up_proj`)
    /// directly into a single interleaved `[E * 2 * ff, cols]` GPU buffer
    /// (for each expert `e`: its `ff` gate rows followed by its `ff` up rows).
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

#[cfg(test)]
#[path = "../../tests/unit/gemma4/mlx.rs"]
mod tests;
