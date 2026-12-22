//! Native oMLX / MLX safetensors configuration and directory detection helpers
//! for Gemma 4 (`gemma4`). Execution runs through [`crate::graph_ir`].

use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use serde_json::Value;

use super::config::{Config, k_rot_of, resolve_kv_source};
use crate::kernels::attention::MAX_SEQ;
use crate::safetensors::Checkpoint;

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

#[cfg(test)]
#[path = "../../tests/unit/gemma4/mlx.rs"]
mod tests;
