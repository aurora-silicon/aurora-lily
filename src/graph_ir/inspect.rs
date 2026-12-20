//! Compact checkpoint structural summarizer for MLX safetensors directories.
//!
//! Collapses repeated numbered layer names (`.layers.0.` .. `.layers.N-1.`)
//! and groups MLX `{weight, scales, biases}` triples into one line per logical
//! tensor template, plus condenses `config.json` quantization maps into
//! `(bits, group_size, mode)` counts. A 3,200-tensor checkpoint typically fits
//! in well under 3 KB so a local LLM can inspect it in a single prompt.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::safetensors::{Checkpoint, SafetensorsDType, TensorMeta};

/// Keys preserved verbatim (when present) from `config.json`.
const CONFIG_KEEP_KEYS: &[&str] = &[
    "architectures",
    "model_type",
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "rms_norm_eps",
    "max_position_embeddings",
    "rope_theta",
    "partial_rotary_factor",
    "tie_word_embeddings",
    "eos_token_id",
    "bos_token_id",
    "num_experts",
    "num_local_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "norm_topk_prob",
    "sliding_window",
    "attn_logit_softcapping",
    "final_logit_softcapping",
    "attention_bias",
    "mlp_bias",
    "hidden_act",
    "hidden_activation",
    "layer_types",
    "rope_parameters",
];

/// Layer path segments recognized when collapsing repeated layer indices.
const LAYER_MARKERS: &[&str] = &["layers", "blocks", "h"];

/// Compact structural summary of one safetensors checkpoint directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointSummary {
    pub total_tensors: usize,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub config: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quantization: Vec<QuantEntrySummary>,
    pub tensors: Vec<TensorPatternSummary>,
}

/// Condensed count of `(bits, group_size, mode)` entries from `config.json`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct QuantEntrySummary {
    pub bits: u64,
    pub group_size: u64,
    pub mode: String,
    pub count: usize,
}

/// One collapsed tensor or affine-projection pattern.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorPatternSummary {
    /// Name template with `{layer}` where a repeated layer index appeared.
    pub pattern: String,
    /// Compact layer range expression (e.g. `"0..40"` or `"0,2,4"`), or `None`
    /// for non-layer tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<String>,
    /// Storage descriptor (e.g. `"BF16"`, `"affine 4b gs=64"`, `"affine 8b gs=64"`).
    pub dtype: String,
    /// Logical shape (`[out, in]` for affine 2D triples, `[E, out, in]` for 3D).
    pub shape: Vec<usize>,
}

impl CheckpointSummary {
    /// Renders a terse human/LLM-readable summary (typically < 3 KB even for
    /// 40+ layer checkpoints).
    pub fn to_compact_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "total_tensors: {}", self.total_tensors);
        if !self.config.is_empty() {
            let _ = writeln!(out, "config:");
            for (k, v) in &self.config {
                let _ = writeln!(out, "  {k}: {v}");
            }
        }
        if !self.quantization.is_empty() {
            let _ = write!(out, "quantization:");
            for q in &self.quantization {
                let _ = write!(
                    out,
                    " {}b/gs={}/{}(x{})",
                    q.bits, q.group_size, q.mode, q.count
                );
            }
            out.push('\n');
        }
        let _ = writeln!(out, "tensors:");
        for t in &self.tensors {
            if let Some(ref layers) = t.layers {
                let _ = writeln!(
                    out,
                    "  {} [layers={layers}] {} {:?}",
                    t.pattern, t.dtype, t.shape
                );
            } else {
                let _ = writeln!(out, "  {} {} {:?}", t.pattern, t.dtype, t.shape);
            }
        }
        out
    }

    /// Serializes the summary as compact JSON.
    pub fn to_compact_json(&self) -> Result<String> {
        serde_json::to_string(self).context("serializing checkpoint summary")
    }
}

/// Summarizes `model_dir` (`config.json` if present plus safetensors headers).
pub fn summarize_checkpoint(model_dir: &Path) -> Result<CheckpointSummary> {
    let config_path = model_dir.join("config.json");
    let (config, quantization) = if config_path.exists() {
        let raw = std::fs::read(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
        let json: Value = serde_json::from_slice(&raw)
            .with_context(|| format!("parsing {}", config_path.display()))?;
        summarize_config(&json)
    } else {
        (BTreeMap::new(), Vec::new())
    };

    let ckpt = Checkpoint::open(model_dir)?;
    Ok(summarize_loaded_checkpoint(&ckpt, config, quantization))
}

/// Summarizes an already-opened [`Checkpoint`] with optional config metadata.
pub fn summarize_loaded_checkpoint(
    ckpt: &Checkpoint,
    config: BTreeMap<String, Value>,
    quantization: Vec<QuantEntrySummary>,
) -> CheckpointSummary {
    let mut names: Vec<&str> = ckpt.names().collect();
    names.sort_unstable();
    let total_tensors = names.len();

    let name_set: BTreeSet<&str> = names.iter().copied().collect();
    let mut skip_aux: BTreeSet<String> = BTreeSet::new();

    // Group key: (pattern, dtype_label, logical_shape) -> set of layer indices.
    let mut groups: BTreeMap<(String, String, Vec<usize>), BTreeSet<usize>> =
        BTreeMap::new();
    let mut non_layer_groups: BTreeMap<(String, String, Vec<usize>), ()> =
        BTreeMap::new();

    for &name in &names {
        if skip_aux.contains(name) {
            continue;
        }
        let Some(meta) = ckpt.meta(name) else {
            continue;
        };

        let (key_name, dtype_label, shape) = if let Some(base) =
            name.strip_suffix(".weight")
        {
            let scales_name = format!("{base}.scales");
            let biases_name = format!("{base}.biases");
            if let (Some(sm), Some(bm)) = (
                name_set
                    .contains(scales_name.as_str())
                    .then(|| ckpt.meta(&scales_name))
                    .flatten(),
                name_set
                    .contains(biases_name.as_str())
                    .then(|| ckpt.meta(&biases_name))
                    .flatten(),
            ) {
                if let Some((bits, gs, logical_shape)) = infer_affine_info(meta, sm, bm)
                {
                    skip_aux.insert(scales_name);
                    skip_aux.insert(biases_name);
                    (base.to_string(), format!("affine {bits}b gs={gs}"), logical_shape)
                } else {
                    (name.to_string(), dtype_str(&meta.dtype), meta.shape.clone())
                }
            } else {
                (name.to_string(), dtype_str(&meta.dtype), meta.shape.clone())
            }
        } else {
            (name.to_string(), dtype_str(&meta.dtype), meta.shape.clone())
        };

        if let Some((pattern, layer_idx)) = collapse_layer_name(&key_name) {
            groups.entry((pattern, dtype_label, shape)).or_default().insert(layer_idx);
        } else {
            non_layer_groups.insert((key_name, dtype_label, shape), ());
        }
    }

    let mut tensors = Vec::with_capacity(non_layer_groups.len() + groups.len());
    for (pattern, dtype, shape) in non_layer_groups.into_keys() {
        tensors.push(TensorPatternSummary { pattern, layers: None, dtype, shape });
    }
    for ((pattern, dtype, shape), layer_set) in groups {
        let layers = Some(format_layer_ranges(&layer_set));
        tensors.push(TensorPatternSummary { pattern, layers, dtype, shape });
    }

    CheckpointSummary { total_tensors, config, quantization, tensors }
}

/// Extracts concise architecture fields and condenses `quantization` dicts.
fn summarize_config(json: &Value) -> (BTreeMap<String, Value>, Vec<QuantEntrySummary>) {
    let mut kept = BTreeMap::new();
    let mut quant_counts: BTreeMap<(u64, u64, String), usize> = BTreeMap::new();

    if let Some(obj) = json.as_object() {
        // Unwrap nested `text_config` for multimodal checkpoints (e.g. Qwen3.5/Gemma4).
        let sources: Vec<&serde_json::Map<String, Value>> =
            match obj.get("text_config").and_then(Value::as_object) {
                Some(tc) => vec![obj, tc],
                None => vec![obj],
            };
        for src in sources {
            for &key in CONFIG_KEEP_KEYS {
                if let Some(val) = src.get(key) {
                    // Condense huge `layer_types` lists into run-length notation if long.
                    if key == "layer_types" {
                        kept.insert(key.to_string(), condense_layer_types(val));
                    } else {
                        kept.insert(key.to_string(), val.clone());
                    }
                }
            }
            if let Some(qval) = src.get("quantization") {
                collect_quant_entries(qval, &mut quant_counts);
            }
        }
    }

    let quantization = quant_counts
        .into_iter()
        .map(|((bits, group_size, mode), count)| QuantEntrySummary {
            bits,
            group_size,
            mode,
            count,
        })
        .collect();
    (kept, quantization)
}

fn condense_layer_types(val: &Value) -> Value {
    let Some(arr) = val.as_array() else {
        return val.clone();
    };
    if arr.len() <= 8 {
        return val.clone();
    }
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for item in arr {
        let label =
            item.as_str().map(str::to_string).unwrap_or_else(|| item.to_string());
        *counts.entry(label).or_insert(0) += 1;
    }
    let summary = counts
        .into_iter()
        .map(|(k, v)| format!("{k}x{v}"))
        .collect::<Vec<_>>()
        .join(",");
    Value::String(summary)
}

fn collect_quant_entries(
    val: &Value,
    counts: &mut BTreeMap<(u64, u64, String), usize>,
) {
    let Some(obj) = val.as_object() else {
        return;
    };
    if let (Some(bits), Some(gs)) = (
        obj.get("bits").and_then(Value::as_u64),
        obj.get("group_size").and_then(Value::as_u64),
    ) {
        let mode =
            obj.get("mode").and_then(Value::as_str).unwrap_or("affine").to_string();
        *counts.entry((bits, gs, mode)).or_insert(0) += 1;
    }
    for (k, v) in obj {
        if matches!(k.as_str(), "bits" | "group_size" | "mode") {
            continue;
        }
        collect_quant_entries(v, counts);
    }
}

/// Replaces the first `.layers.<N>.`, `.blocks.<N>.`, or `.h.<N>.` segment
/// (or leading `layers.<N>.`) with `{layer}` and returns `(<pattern>, N)`.
pub(crate) fn collapse_layer_name(name: &str) -> Option<(String, usize)> {
    let parts: Vec<&str> = name.split('.').collect();
    for i in 0..parts.len().saturating_sub(1) {
        if LAYER_MARKERS.contains(&parts[i])
            && !parts[i + 1].is_empty()
            && parts[i + 1].bytes().all(|b| b.is_ascii_digit())
            && let Ok(idx) = parts[i + 1].parse::<usize>()
        {
            let mut out = parts.clone();
            out[i + 1] = "{layer}";
            return Some((out.join("."), idx));
        }
    }
    None
}

/// Formats sorted layer indices into compact ranges like `"0..40"` or `"0..4,8,12..16"`.
pub(crate) fn format_layer_ranges(indices: &BTreeSet<usize>) -> String {
    let mut iter = indices.iter().copied();
    let Some(first) = iter.next() else {
        return String::new();
    };
    let mut ranges = Vec::new();
    let (mut start, mut end) = (first, first);
    for idx in iter {
        if idx == end + 1 {
            end = idx;
        } else {
            ranges.push(format_one_range(start, end));
            start = idx;
            end = idx;
        }
    }
    ranges.push(format_one_range(start, end));
    ranges.join(",")
}

fn format_one_range(start: usize, end: usize) -> String {
    if start == end { start.to_string() } else { format!("{start}..{}", end + 1) }
}

/// Infers `(bits, group_size, logical_shape)` for an MLX affine triple.
pub(crate) fn infer_affine_info(
    w: &TensorMeta,
    s: &TensorMeta,
    b: &TensorMeta,
) -> Option<(usize, usize, Vec<usize>)> {
    if w.dtype != SafetensorsDType::U32
        || s.dtype != SafetensorsDType::BF16
        || b.dtype != SafetensorsDType::BF16
    {
        return None;
    }
    if w.shape.len() < 2 || s.shape.len() != w.shape.len() || s.shape != b.shape {
        return None;
    }
    let rank = w.shape.len();
    if w.shape[..rank - 1] != s.shape[..rank - 1] {
        return None;
    }
    let w_cols = w.shape[rank - 1];
    let s_cols = s.shape[rank - 1];
    if w_cols == 0 || s_cols == 0 {
        return None;
    }
    let (bits, in_features) = if (w_cols * 32).is_multiple_of(8)
        && {
            let in_f = w_cols * 4;
            in_f.is_multiple_of(s_cols)
                && (in_f / s_cols).is_power_of_two()
                && (in_f / s_cols) >= 8
        }
        && is_likely_q8_vs_q4(w_cols, s_cols)
    {
        (8, w_cols * 4)
    } else if {
        let in_f = w_cols * 8;
        in_f.is_multiple_of(s_cols)
            && (in_f / s_cols).is_power_of_two()
            && (in_f / s_cols) >= 8
    } {
        (4, w_cols * 8)
    } else if (w_cols * 32).is_multiple_of(6) {
        let in_f = (w_cols * 32) / 6;
        if in_f.is_multiple_of(s_cols)
            && (in_f / s_cols).is_power_of_two()
            && (in_f / s_cols) >= 8
        {
            (6, in_f)
        } else {
            return None;
        }
    } else {
        return None;
    };
    let gs = in_features / s_cols;
    let mut logical = w.shape[..rank - 1].to_vec();
    logical.push(in_features);
    Some((bits, gs, logical))
}

/// Disambiguates packed U32 columns between 4-bit and 8-bit when `group_size`
/// is unknown: standard MLX group sizes are `{32, 64, 128}` (`ratio = w_cols / s_cols`).
/// - For 4-bit (`8` elems/u32): `ratio = gs / 8` -> `gs=32: 4`, `gs=64: 8`, `gs=128: 16`.
/// - For 8-bit (`4` elems/u32): `ratio = gs / 4` -> `gs=32: 8`, `gs=64: 16`, `gs=128: 32`.
/// When `config.json` is unavailable and `w_cols / s_cols` is ambiguous, we
/// report the canonical 4-bit interpretation unless `w_cols / s_cols >= 16` or
/// odd-power-of-two ratios point cleanly to 8-bit; exact validation in
/// `validate.rs` always knows the true `in_features` from the spec!
fn is_likely_q8_vs_q4(w_cols: usize, s_cols: usize) -> bool {
    if !w_cols.is_multiple_of(s_cols) {
        return false;
    }
    let ratio = w_cols / s_cols;
    // ratio 16 -> gs=64 at 8-bit (or gs=128 at 4-bit); ratio 32 -> gs=128 at 8-bit.
    // ratio 8 -> gs=64 at 4-bit (the far more common default).
    ratio >= 16
}

fn dtype_str(dtype: &SafetensorsDType) -> String {
    match dtype {
        SafetensorsDType::BF16 => "BF16".into(),
        SafetensorsDType::F32 => "F32".into(),
        SafetensorsDType::U32 => "U32".into(),
        SafetensorsDType::U8 => "U8".into(),
        SafetensorsDType::F8E4M3 => "F8_E4M3".into(),
        SafetensorsDType::I64 => "I64".into(),
        SafetensorsDType::Other(s) => s.clone(),
    }
}
