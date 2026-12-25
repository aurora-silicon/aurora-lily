//! Shared runtime LoRA adapter loader and low-rank projection side-branch.
//!
//! Supports both HuggingFace PEFT (`adapter_config.json` and
//! `adapter_model.safetensors`, `lora_A`/`lora_B`, `scale = lora_alpha / r` or
//! `lora_alpha / sqrt(r)` with `use_rslora`) and MLX-LM (`adapter_config.json`
//! and `adapters.safetensors`, `lora_a`/`lora_b`, `lora_parameters.scale` or
//! top-level `scale`).
//!
//! Quantized base weights are never dequantized or re-quantized: each matched
//! projection attaches an `Option<LoraAttachment>` holding BF16 low-rank
//! factors `A: [r, K]` and `B: [N, r]` plus `scale: f32`, executing
//! `y += scale * (x @ A^T) @ B^T` in two tiny dispatches on top of the base
//! output. When `--lora` is omitted, every attachment is `None` with zero extra
//! GPU memory, zero extra dispatches, and zero hot-path overhead.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use serde::Deserialize;

use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{Buffer, ComputePass, Grid, MetalContext, MslVersion};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// Number of concurrent LoRA scratch slots shared across one adapter load.
const SCRATCH_SLOTS: usize = 4;

/// Default F32 elements per scratch slot (262,144 f32 = 1 MiB per slot,
/// 4 MiB total across the model when `--lora` is active; 0 bytes otherwise).
const DEFAULT_SLOT_ELEMS: usize = 262_144;

/// Recognized LoRA adapter serialization format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterFormat {
    /// HuggingFace PEFT (`adapter_model.safetensors`, `lora_A.weight` `[r, K]`
    /// and `lora_B.weight` `[N, r]`).
    Peft,
    /// MLX-LM (`adapters.safetensors`, `lora_a` `[K, r]` and `lora_b` `[r, N]`).
    Mlx,
}

impl AdapterFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Peft => "PEFT",
            Self::Mlx => "MLX-LM",
        }
    }
}

#[derive(Deserialize, Default)]
struct RawMlxLoraParams {
    #[serde(default)]
    rank: Option<usize>,
    #[serde(default)]
    r: Option<usize>,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    lora_alpha: Option<f32>,
}

#[derive(Deserialize, Default)]
struct RawAdapterConfig {
    #[serde(default)]
    peft_type: Option<String>,
    #[serde(default)]
    fine_tune_type: Option<String>,
    #[serde(default)]
    r: Option<usize>,
    #[serde(default)]
    rank: Option<usize>,
    #[serde(default)]
    lora_alpha: Option<f32>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    use_rslora: bool,
    #[serde(default)]
    fan_in_fan_out: bool,
    #[serde(default)]
    lora_parameters: Option<RawMlxLoraParams>,
    #[serde(default)]
    rank_pattern: HashMap<String, usize>,
    #[serde(default)]
    alpha_pattern: HashMap<String, f32>,
}

/// Parsed configuration from `adapter_config.json`.
#[derive(Clone, Debug)]
pub struct LoraConfig {
    pub format: AdapterFormat,
    /// Declared rank (`r` / `rank`), when specified in config.
    pub rank: Option<usize>,
    /// Explicit scaling factor (`scale`), when specified directly (MLX-LM).
    pub explicit_scale: Option<f32>,
    /// Declared alpha (`lora_alpha` / `alpha`), used when `explicit_scale` is absent.
    pub lora_alpha: Option<f32>,
    /// PEFT rank-stabilized LoRA (`scale = alpha / sqrt(r)`).
    pub use_rslora: bool,
    /// Optional PEFT per-module rank overrides (`module_suffix -> rank`).
    pub rank_pattern: HashMap<String, usize>,
    /// Optional PEFT per-module alpha overrides (`module_suffix -> alpha`).
    pub alpha_pattern: HashMap<String, f32>,
}

impl LoraConfig {
    /// Parses `adapter_config.json` bytes with an optional format hint inferred
    /// from the weights filename present in the adapter directory.
    pub fn from_json_bytes(bytes: &[u8], mlx_hint: bool) -> Result<Self> {
        let raw: RawAdapterConfig =
            serde_json::from_slice(bytes).context("parsing adapter_config.json")?;
        if let Some(ref pt) = raw.peft_type {
            ensure!(
                pt.eq_ignore_ascii_case("lora"),
                "unsupported PEFT adapter type {pt:?}; only LoRA is supported"
            );
        }
        if let Some(ref ft) = raw.fine_tune_type {
            ensure!(
                ft.eq_ignore_ascii_case("lora"),
                "unsupported MLX fine_tune_type {ft:?}; only lora is supported"
            );
        }
        ensure!(
            !raw.fan_in_fan_out,
            "adapter_config.json: fan_in_fan_out=true is not supported"
        );
        let is_mlx = raw.lora_parameters.is_some()
            || raw.fine_tune_type.is_some()
            || (raw.scale.is_some() && raw.peft_type.is_none())
            || (mlx_hint && raw.peft_type.is_none());
        let format = if is_mlx { AdapterFormat::Mlx } else { AdapterFormat::Peft };

        let params = raw.lora_parameters.as_ref();
        let rank = raw.r.or(raw.rank).or_else(|| params.and_then(|p| p.rank.or(p.r)));
        if let Some(r) = rank {
            ensure!(r > 0, "adapter_config.json: LoRA rank must be > 0");
        }
        let explicit_scale = raw.scale.or_else(|| params.and_then(|p| p.scale));
        if let Some(s) = explicit_scale {
            ensure!(
                s.is_finite(),
                "adapter_config.json: LoRA scale {s} must be finite"
            );
        }
        let lora_alpha = raw
            .lora_alpha
            .or(raw.alpha)
            .or_else(|| params.and_then(|p| p.lora_alpha.or(p.alpha)));
        if let Some(a) = lora_alpha {
            ensure!(
                a.is_finite(),
                "adapter_config.json: lora_alpha {a} must be finite"
            );
        }
        for (k, &v) in &raw.rank_pattern {
            ensure!(v > 0, "adapter_config.json: rank_pattern[{k:?}] must be > 0");
        }
        for (k, &v) in &raw.alpha_pattern {
            ensure!(
                v.is_finite(),
                "adapter_config.json: alpha_pattern[{k:?}] = {v} must be finite"
            );
        }
        Ok(Self {
            format,
            rank,
            explicit_scale,
            lora_alpha,
            use_rslora: raw.use_rslora,
            rank_pattern: raw.rank_pattern,
            alpha_pattern: raw.alpha_pattern,
        })
    }

    /// Expected rank override for `canonical_target`, if declared in config.
    pub fn expected_rank_for(&self, canonical_target: &str) -> Option<usize> {
        lookup_pattern(&self.rank_pattern, canonical_target).copied().or(self.rank)
    }

    /// Computes the effective LoRA scaling factor for `canonical_target` and
    /// validated rank `rank`.
    pub fn scale_for(&self, canonical_target: &str, rank: usize) -> Result<f32> {
        ensure!(rank > 0, "LoRA rank must be > 0 for {canonical_target}");
        if let Some(alpha) = lookup_pattern(&self.alpha_pattern, canonical_target) {
            let denom =
                if self.use_rslora { (rank as f32).sqrt() } else { rank as f32 };
            let s = *alpha / denom;
            ensure!(s.is_finite(), "non-finite LoRA scale for {canonical_target}");
            return Ok(s);
        }
        if let Some(scale) = self.explicit_scale {
            ensure!(scale.is_finite(), "non-finite LoRA scale for {canonical_target}");
            return Ok(scale);
        }
        let alpha = self.lora_alpha.unwrap_or(rank as f32);
        let denom = if self.use_rslora { (rank as f32).sqrt() } else { rank as f32 };
        let s = alpha / denom;
        ensure!(s.is_finite(), "non-finite LoRA scale for {canonical_target}");
        Ok(s)
    }
}

fn lookup_pattern<'a, T>(map: &'a HashMap<String, T>, target: &str) -> Option<&'a T> {
    if map.is_empty() {
        return None;
    }
    if let Some(v) = map.get(target) {
        return Some(v);
    }
    // PEFT patterns may match either a full normalized key or a trailing suffix
    // such as `"layers.0.self_attn.q_proj"` or `"q_proj"`.
    let mut best: Option<(usize, &'a T)> = None;
    for (pat, val) in map {
        let norm_pat = canonicalize_module_path(pat);
        let matched = target == norm_pat
            || target.ends_with(&format!(".{norm_pat}"))
            || target == pat
            || target.ends_with(&format!(".{pat}"));
        if matched && best.is_none_or(|(len, _)| pat.len() > len) {
            best = Some((pat.len(), val));
        }
    }
    best.map(|(_, v)| v)
}

/// Which tensor of a LoRA `(A, B)` pair a safetensors key represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoraFactor {
    A,
    B,
}

/// Parses a LoRA tensor key into `(canonical_target, factor, is_mlx_key)`.
///
/// Recognized endings:
/// - PEFT: `<path>.lora_A.weight`, `<path>.lora_A.<adapter>.weight`,
///   `<path>.lora_A`, `<path>.lora_B.weight`, `<path>.lora_B.<adapter>.weight`,
///   `<path>.lora_B`
/// - MLX-LM: `<path>.lora_a`, `<path>.lora_a.weight`, `<path>.lora_b`,
///   `<path>.lora_b.weight`
pub(crate) fn parse_lora_tensor_key(name: &str) -> Option<(String, LoraFactor, bool)> {
    let trimmed = name.strip_suffix(".weight").unwrap_or(name);
    if let Some(base) = trimmed.strip_suffix(".lora_A") {
        return Some((canonicalize_module_path(base), LoraFactor::A, false));
    }
    if let Some(base) = trimmed.strip_suffix(".lora_B") {
        return Some((canonicalize_module_path(base), LoraFactor::B, false));
    }
    if let Some(base) = trimmed.strip_suffix(".lora_a") {
        return Some((canonicalize_module_path(base), LoraFactor::A, true));
    }
    if let Some(base) = trimmed.strip_suffix(".lora_b") {
        return Some((canonicalize_module_path(base), LoraFactor::B, true));
    }
    // Multi-adapter PEFT keys: `<path>.lora_A.<adapter_name>.weight`.
    if let Some(idx) = trimmed.rfind(".lora_A.") {
        let rest = &trimmed[idx + ".lora_A.".len()..];
        if !rest.is_empty() && !rest.contains('.') {
            return Some((
                canonicalize_module_path(&trimmed[..idx]),
                LoraFactor::A,
                false,
            ));
        }
    }
    if let Some(idx) = trimmed.rfind(".lora_B.") {
        let rest = &trimmed[idx + ".lora_B.".len()..];
        if !rest.is_empty() && !rest.contains('.') {
            return Some((
                canonicalize_module_path(&trimmed[..idx]),
                LoraFactor::B,
                false,
            ));
        }
    }
    None
}

/// Normalizes an adapter or model module path to a model-prefix-independent
/// canonical form (e.g. `layers.0.self_attn.q_proj` or `lm_head`).
pub fn canonicalize_module_path(raw: &str) -> String {
    let mut s = raw.trim().trim_end_matches(".weight");
    loop {
        if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("base_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.language_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("language_model.model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("language_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.") {
            s = rest;
        } else {
            break;
        }
    }
    if let Some(rest) = s.strip_prefix("blk.")
        && let Some((idx, leaf)) = rest.split_once('.')
        && idx.chars().all(|c| c.is_ascii_digit())
        && let Some(hf_leaf) = gguf_leaf_to_primary_hf(leaf)
    {
        return format!("layers.{idx}.{hf_leaf}");
    }
    if s == "output" {
        return "lm_head".to_owned();
    }
    s.to_owned()
}

fn gguf_leaf_to_primary_hf(leaf: &str) -> Option<&'static str> {
    match leaf {
        "attn_q" => Some("self_attn.q_proj"),
        "attn_k" => Some("self_attn.k_proj"),
        "attn_v" => Some("self_attn.v_proj"),
        "attn_output" => Some("self_attn.o_proj"),
        "attn_qkv" => Some("linear_attn.in_proj_qkv"),
        "attn_gate" => Some("linear_attn.in_proj_z"),
        "ssm_alpha" => Some("linear_attn.in_proj_a"),
        "ssm_beta" => Some("linear_attn.in_proj_b"),
        "ssm_out" => Some("linear_attn.out_proj"),
        "ffn_gate" => Some("mlp.gate_proj"),
        "ffn_up" => Some("mlp.up_proj"),
        "ffn_down" => Some("mlp.down_proj"),
        "ffn_gate_up" => Some("mlp.gate_up_proj"),
        "ffn_gate_shexp" => Some("mlp.shared_expert.gate_proj"),
        "ffn_up_shexp" => Some("mlp.shared_expert.up_proj"),
        "ffn_down_shexp" => Some("mlp.shared_expert.down_proj"),
        "ffn_gate_inp" => Some("mlp.gate"),
        "ffn_gate_inp_shexp" => Some("mlp.shared_expert_gate"),
        "attn_q_a" => Some("self_attn.q_a_proj"),
        "attn_q_b" => Some("self_attn.q_b_proj"),
        "attn_kv_a_mqa" => Some("self_attn.kv_a_proj_with_mqa"),
        "attn_kv_b" => Some("self_attn.kv_b_proj"),
        "ple_key" => Some("ple.key_proj"),
        "ple_value" => Some("ple.value_proj"),
        _ => None,
    }
}

/// Candidate canonical keys for a loaded model tensor name (supports both
/// HuggingFace/MLX/oMLX paths and GGUF `blk.<n>.*` names).
pub(crate) fn candidate_canonical_keys(model_tensor_name: &str) -> Vec<String> {
    let trimmed = model_tensor_name.trim().trim_end_matches(".weight");
    let primary = canonicalize_module_path(trimmed);
    let mut out = vec![primary.clone()];
    if let Some(rest) = trimmed.strip_prefix("blk.")
        && let Some((idx, leaf)) = rest.split_once('.')
        && idx.chars().all(|c| c.is_ascii_digit())
    {
        // Secondary HF aliases where one GGUF tensor name maps to different
        // module names across model families.
        let extras: &[&str] = match leaf {
            "attn_qkv" => &["self_attn.qkv_proj"],
            "attn_gate" => &["self_attn.gate_proj"],
            "attn_output" => &["self_attn.wo"],
            "attn_q" => &["self_attn.wq"],
            "attn_k" => &["self_attn.wk"],
            "attn_v" => &["self_attn.wv"],
            "ffn_gate" => &["feed_forward.w1"],
            "ffn_up" => &["feed_forward.w3"],
            "ffn_down" => &["feed_forward.w2"],
            "ffn_gate_shexp" => &["mlp.shared_experts.gate_proj"],
            "ffn_up_shexp" => &["mlp.shared_experts.up_proj"],
            "ffn_down_shexp" => &["mlp.shared_experts.down_proj"],
            _ => &[],
        };
        for extra in extras {
            let cand = format!("layers.{idx}.{extra}");
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
        // Also allow direct raw GGUF keys (`blk.<n>.<leaf>`).
        let raw = trimmed.to_owned();
        if !out.contains(&raw) {
            out.push(raw);
        }
    } else if primary != trimmed {
        // Also allow raw unstripped name if an adapter used a literal prefix.
        let raw = trimmed.to_owned();
        if !out.contains(&raw) {
            out.push(raw);
        }
    }
    // oMLX/HF checkpoints sometimes spell `shared_experts` vs `shared_expert`.
    if primary.contains(".shared_experts.") {
        let alt = primary.replace(".shared_experts.", ".shared_expert.");
        if !out.contains(&alt) {
            out.push(alt);
        }
    } else if primary.contains(".shared_expert.") {
        let alt = primary.replace(".shared_expert.", ".shared_experts.");
        if !out.contains(&alt) {
            out.push(alt);
        }
    }
    out
}

/// Metadata for one parsed `(lora_A, lora_B)` pair before GPU upload.
#[derive(Clone, Debug)]
pub struct RawLoraPair {
    pub canonical_target: String,
    pub a_name: String,
    pub b_name: String,
    pub a_shape: [usize; 2],
    pub b_shape: [usize; 2],
    /// Whether the source tensors use MLX `(K, r)` / `(r, N)` orientation.
    pub mlx_transposed: bool,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scale: f32,
}

/// CPU-parsed LoRA adapter directory (config + safetensors index + validated
/// pair table). Can be inspected and unit-tested without a GPU context.
pub struct LoraAdapter {
    pub dir: PathBuf,
    pub config: LoraConfig,
    pub identity: String,
    ckpt: Checkpoint,
    pairs: BTreeMap<String, RawLoraPair>,
}

impl LoraAdapter {
    /// Opens and validates a PEFT or MLX-LM LoRA adapter directory.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        ensure!(
            dir.is_dir(),
            "--lora path {} is not an existing directory",
            dir.display()
        );
        let cfg_path = dir.join("adapter_config.json");
        ensure!(
            cfg_path.is_file(),
            "--lora directory {} is missing adapter_config.json",
            dir.display()
        );
        let cfg_bytes = std::fs::read(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;

        let peft_index = dir.join("adapter_model.safetensors.index.json");
        let peft_single = dir.join("adapter_model.safetensors");
        let mlx_single = dir.join("adapters.safetensors");
        let mlx_index = dir.join("adapters.safetensors.index.json");

        let (ckpt, mlx_hint) = if peft_index.is_file() {
            (
                Checkpoint::open_index(dir, "adapter_model.safetensors.index.json")?,
                false,
            )
        } else if peft_single.is_file() {
            (Checkpoint::open_file(&peft_single)?, false)
        } else if mlx_index.is_file() {
            (Checkpoint::open_index(dir, "adapters.safetensors.index.json")?, true)
        } else if mlx_single.is_file() {
            (Checkpoint::open_file(&mlx_single)?, true)
        } else {
            bail!(
                "--lora directory {} has no adapter_model.safetensors or adapters.safetensors",
                dir.display()
            );
        };

        let mut config = LoraConfig::from_json_bytes(&cfg_bytes, mlx_hint)?;

        // Collect all (A, B) tensor names by canonical target.
        let mut a_keys: BTreeMap<String, (String, bool)> = BTreeMap::new();
        let mut b_keys: BTreeMap<String, (String, bool)> = BTreeMap::new();
        let mut saw_mlx_key = false;
        let mut saw_peft_key = false;
        let mut sorted_names: Vec<&str> = ckpt.names().collect();
        sorted_names.sort_unstable();

        for name in &sorted_names {
            let Some((target, factor, is_mlx_key)) = parse_lora_tensor_key(name) else {
                bail!(
                    "unrecognized tensor {name:?} in LoRA adapter {} \
                     (expected *.lora_A.weight / *.lora_B.weight or *.lora_a / *.lora_b)",
                    dir.display()
                );
            };
            if is_mlx_key {
                saw_mlx_key = true;
            } else {
                saw_peft_key = true;
            }
            match factor {
                LoraFactor::A => {
                    ensure!(
                        a_keys
                            .insert(target.clone(), ((*name).to_owned(), is_mlx_key))
                            .is_none(),
                        "duplicate LoRA A tensor for target {target:?} ({name})"
                    );
                }
                LoraFactor::B => {
                    ensure!(
                        b_keys
                            .insert(target.clone(), ((*name).to_owned(), is_mlx_key))
                            .is_none(),
                        "duplicate LoRA B tensor for target {target:?} ({name})"
                    );
                }
            }
        }
        ensure!(
            !a_keys.is_empty() || !b_keys.is_empty(),
            "LoRA adapter {} contains no LoRA tensors",
            dir.display()
        );
        if saw_mlx_key && !saw_peft_key {
            config.format = AdapterFormat::Mlx;
        } else if saw_peft_key && !saw_mlx_key {
            config.format = AdapterFormat::Peft;
        }

        // Verify every A has a matching B and vice versa.
        for target in a_keys.keys() {
            ensure!(
                b_keys.contains_key(target),
                "LoRA target {target:?} in {} has lora_A without matching lora_B",
                dir.display()
            );
        }
        for target in b_keys.keys() {
            ensure!(
                a_keys.contains_key(target),
                "LoRA target {target:?} in {} has lora_B without matching lora_A",
                dir.display()
            );
        }

        // Validate dtypes, ranks, shapes, and compute a deterministic identity hash.
        let mut hasher = crate::sha256::Sha256::new();
        hasher.update(&cfg_bytes);
        let mut pairs = BTreeMap::new();
        for (target, (a_name, a_mlx)) in a_keys {
            let (b_name, b_mlx) =
                b_keys.remove(&target).context("missing paired lora_B")?;
            let a_meta = ckpt.meta(&a_name).context("missing lora_A meta")?;
            let b_meta = ckpt.meta(&b_name).context("missing lora_B meta")?;
            ensure!(
                matches!(
                    a_meta.dtype,
                    SafetensorsDType::BF16
                        | SafetensorsDType::F16
                        | SafetensorsDType::F32
                ),
                "{a_name} has unsupported dtype {:?} (expected BF16, F16, or F32)",
                a_meta.dtype
            );
            ensure!(
                matches!(
                    b_meta.dtype,
                    SafetensorsDType::BF16
                        | SafetensorsDType::F16
                        | SafetensorsDType::F32
                ),
                "{b_name} has unsupported dtype {:?} (expected BF16, F16, or F32)",
                b_meta.dtype
            );
            ensure!(
                a_meta.shape.len() == 2 && b_meta.shape.len() == 2,
                "LoRA target {target:?} tensors must be 2D, got A={:?}, B={:?}",
                a_meta.shape,
                b_meta.shape
            );
            let a_shape = [a_meta.shape[0], a_meta.shape[1]];
            let b_shape = [b_meta.shape[0], b_meta.shape[1]];
            ensure!(
                a_shape[0] > 0 && a_shape[1] > 0 && b_shape[0] > 0 && b_shape[1] > 0,
                "LoRA target {target:?} has zero dimension: A={a_shape:?}, B={b_shape:?}"
            );

            let prefer_mlx = a_mlx || b_mlx || config.format == AdapterFormat::Mlx;
            let cfg_rank = config.expected_rank_for(&target);
            let (mlx_transposed, rank, in_features, out_features) =
                resolve_pair_orientation(
                    &target, a_shape, b_shape, prefer_mlx, cfg_rank,
                )?;
            if let Some(expected_r) = cfg_rank {
                ensure!(
                    rank == expected_r,
                    "LoRA target {target:?}: tensor rank {rank} != config rank {expected_r} \
                     (A={a_shape:?}, B={b_shape:?})"
                );
            }
            let scale = config.scale_for(&target, rank)?;

            hasher.update(target.as_bytes());
            hasher.update(&(a_shape[0] as u64).to_le_bytes());
            hasher.update(&(a_shape[1] as u64).to_le_bytes());
            hasher.update(&(b_shape[0] as u64).to_le_bytes());
            hasher.update(&(b_shape[1] as u64).to_le_bytes());
            hasher.update(&scale.to_le_bytes());
            // Include tensor byte offsets/lengths and file size in identity so
            // replacing weights in place invalidates disk session caches.
            hasher.update(&a_meta.start().to_le_bytes());
            hasher.update(&(a_meta.byte_len() as u64).to_le_bytes());
            hasher.update(&b_meta.start().to_le_bytes());
            hasher.update(&(b_meta.byte_len() as u64).to_le_bytes());
            if let Ok(md) = std::fs::metadata(a_meta.shard()) {
                hasher.update(&md.len().to_le_bytes());
                if let Ok(mtime) = md.modified()
                    && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
                {
                    hasher.update(&dur.as_nanos().to_le_bytes());
                }
            }
            if b_meta.shard() != a_meta.shard()
                && let Ok(md) = std::fs::metadata(b_meta.shard())
            {
                hasher.update(&md.len().to_le_bytes());
                if let Ok(mtime) = md.modified()
                    && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
                {
                    hasher.update(&dur.as_nanos().to_le_bytes());
                }
            }

            pairs.insert(
                target.clone(),
                RawLoraPair {
                    canonical_target: target,
                    a_name,
                    b_name,
                    a_shape,
                    b_shape,
                    mlx_transposed,
                    rank,
                    in_features,
                    out_features,
                    scale,
                },
            );
        }

        let digest = hasher.finish();
        let identity = crate::sha256::hex(&digest)[..16].to_owned();
        Ok(Self { dir: dir.to_path_buf(), config, identity, ckpt, pairs })
    }

    pub fn pairs(&self) -> &BTreeMap<String, RawLoraPair> {
        &self.pairs
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Reads `name` from the adapter safetensors and converts it to canonical
    /// BF16 row-major `[rows, cols]`, transposing `[cols, rows] -> [rows, cols]`
    /// when `transpose` is true.
    fn read_bf16_matrix(
        &self,
        name: &str,
        src_shape: [usize; 2],
        transpose: bool,
    ) -> Result<Vec<bf16>> {
        let meta = self
            .ckpt
            .meta(name)
            .with_context(|| format!("missing adapter tensor {name}"))?;
        let raw = self.ckpt.read(name)?;
        let (r0, c0) = (src_shape[0], src_shape[1]);
        let numel = r0 * c0;
        let src_bf16: Vec<bf16> = match meta.dtype {
            SafetensorsDType::BF16 => {
                ensure!(raw.len() == numel * 2, "{name} byte length mismatch");
                bytemuck::cast_slice::<u8, bf16>(&raw).to_vec()
            }
            SafetensorsDType::F16 => {
                ensure!(raw.len() == numel * 2, "{name} byte length mismatch");
                bytemuck::cast_slice::<u8, f16>(&raw)
                    .iter()
                    .map(|v| bf16::from_f32(v.to_f32()))
                    .collect()
            }
            SafetensorsDType::F32 => {
                ensure!(raw.len() == numel * 4, "{name} byte length mismatch");
                bytemuck::cast_slice::<u8, f32>(&raw)
                    .iter()
                    .map(|&v| bf16::from_f32(v))
                    .collect()
            }
            ref other => bail!("{name} has unsupported dtype {other:?}"),
        };
        if !transpose {
            return Ok(src_bf16);
        }
        let mut out = vec![bf16::ZERO; numel];
        for i in 0..r0 {
            for j in 0..c0 {
                out[j * r0 + i] = src_bf16[i * c0 + j];
            }
        }
        Ok(out)
    }
}

/// Resolves `(mlx_transposed, rank, in_features, out_features)` from `(a_shape, b_shape)`.
///
/// PEFT layout: `A: [r, K]`, `B: [N, r]` (`a_shape[0] == b_shape[1]`).
/// MLX layout: `A: [K, r]`, `B: [r, N]` (`a_shape[1] == b_shape[0]`).
fn resolve_pair_orientation(
    target: &str,
    a_shape: [usize; 2],
    b_shape: [usize; 2],
    prefer_mlx: bool,
    cfg_rank: Option<usize>,
) -> Result<(bool, usize, usize, usize)> {
    let peft_ok = a_shape[0] == b_shape[1];
    let mlx_ok = a_shape[1] == b_shape[0];
    ensure!(
        peft_ok || mlx_ok,
        "LoRA target {target:?}: incompatible factor shapes A={a_shape:?}, B={b_shape:?} \
         (expected PEFT [r, K] & [N, r] or MLX [K, r] & [r, N])"
    );
    let use_mlx = match (peft_ok, mlx_ok) {
        (true, false) => false,
        (false, true) => true,
        (true, true) => {
            if let Some(r) = cfg_rank {
                if a_shape[1] == r && a_shape[0] != r {
                    true
                } else if a_shape[0] == r && a_shape[1] != r {
                    false
                } else {
                    prefer_mlx
                }
            } else {
                prefer_mlx
            }
        }
        (false, false) => unreachable!(),
    };
    if use_mlx {
        Ok((true, a_shape[1], a_shape[0], b_shape[1]))
    } else {
        Ok((false, a_shape[0], a_shape[1], b_shape[0]))
    }
}

/// Shared GPU scratch pool for the low-rank intermediate `H = X @ A^T` (`[M, r]` F32).
///
/// Allocated once per [`LoraSet`] (~4 MiB total across the entire model); never
/// allocated when `--lora` is omitted.
#[derive(Clone)]
pub struct LoraScratch {
    buf: Tensor,
    num_slots: usize,
    slot_elems: usize,
}

impl LoraScratch {
    pub fn new(ctx: &MetalContext, max_rank: usize) -> Result<Self> {
        let slot_elems = DEFAULT_SLOT_ELEMS.max(max_rank.max(1));
        let total = SCRATCH_SLOTS
            .checked_mul(slot_elems)
            .context("LoRA scratch size overflow")?;
        let buf = Tensor::zeros(ctx, &[total], DType::F32)?;
        Ok(Self { buf, num_slots: SCRATCH_SLOTS, slot_elems })
    }

    pub fn slot(&self, slot_idx: usize, elems: usize) -> Result<Tensor> {
        ensure!(slot_idx < self.num_slots, "LoRA scratch slot {slot_idx} out of range");
        ensure!(
            elems <= self.slot_elems,
            "LoRA scratch request {elems} > slot capacity {}",
            self.slot_elems
        );
        self.buf.view(slot_idx * self.slot_elems, &[elems])
    }

    pub fn slot_max_m(&self, rank: usize) -> usize {
        (self.slot_elems / rank.max(1)).max(1)
    }

    pub fn buffer(&self) -> Buffer {
        self.buf.shared_buffer()
    }
}

/// One GPU-resident LoRA low-rank factor pair: `A: [rank, in_features]` and
/// `B: [out_features, rank]` in BF16, plus `scale: f32`.
#[derive(Clone)]
pub struct LoraPair {
    pub a: Tensor,
    pub b: Tensor,
    pub scale: f32,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scratch: LoraScratch,
}

impl LoraPair {
    /// Constructs a GPU-resident [`LoraPair`] from BF16 tensors `a` (`[r, K]`)
    /// and `b` (`[N, r]`).
    pub fn new(a: Tensor, b: Tensor, scale: f32, scratch: LoraScratch) -> Result<Self> {
        ensure!(a.dtype() == DType::BF16, "LoRA A must be BF16, got {:?}", a.dtype());
        ensure!(b.dtype() == DType::BF16, "LoRA B must be BF16, got {:?}", b.dtype());
        ensure!(a.shape().len() == 2 && b.shape().len() == 2, "LoRA A/B must be 2D");
        let (rank, in_features) = (a.shape()[0], a.shape()[1]);
        let (out_features, b_rank) = (b.shape()[0], b.shape()[1]);
        ensure!(rank > 0 && rank == b_rank, "LoRA rank mismatch: A={rank}, B={b_rank}");
        ensure!(in_features > 0 && out_features > 0, "empty LoRA dimensions");
        ensure!(scale.is_finite(), "LoRA scale {scale} must be finite");
        Ok(Self { a, b, scale, rank, in_features, out_features, scratch })
    }

    /// Row-slices `B` (`[out_features, rank]`) to `[sub_start .. sub_start + sub_rows]`.
    fn view_out_rows(&self, sub_start: usize, sub_rows: usize) -> Result<Self> {
        ensure!(
            sub_start + sub_rows <= self.out_features,
            "LoRA B row view {sub_start}..{} exceeds {}",
            sub_start + sub_rows,
            self.out_features
        );
        let b = self.b.view(sub_start * self.rank, &[sub_rows, self.rank])?;
        Ok(Self {
            a: self.a.clone(),
            b,
            scale: self.scale,
            rank: self.rank,
            in_features: self.in_features,
            out_features: sub_rows,
            scratch: self.scratch.clone(),
        })
    }
}

/// One LoRA factor pair positioned at column offset `col_offset` inside a
/// single or fused projection's output matrix.
#[derive(Clone)]
pub struct LoraSlice {
    pub col_offset: usize,
    pub pair: LoraPair,
}

/// Optional runtime LoRA attachment carried by [`crate::weights::QuantWeights`]
/// and [`crate::kernels::glm53::QWeight`].
///
/// Cloning is a single `Arc` refcount bump; when unused, `Option<LoraAttachment>`
/// is `None` with zero allocations.
#[derive(Clone)]
pub struct LoraAttachment {
    slices: Arc<[LoraSlice]>,
}

impl LoraAttachment {
    pub fn single(pair: LoraPair) -> Self {
        Self { slices: Arc::from([LoraSlice { col_offset: 0, pair }]) }
    }

    pub fn from_slices(slices: Vec<LoraSlice>) -> Option<Self> {
        if slices.is_empty() { None } else { Some(Self { slices: Arc::from(slices) }) }
    }

    pub fn slices(&self) -> &[LoraSlice] {
        &self.slices
    }

    /// Extracts the slices intersecting output rows `[start_row .. start_row + rows)`,
    /// shifting each `col_offset` relative to `start_row`.
    pub fn view_rows(&self, start_row: usize, rows: usize) -> Result<Option<Self>> {
        let end_row = start_row + rows;
        let mut out = Vec::new();
        for s in self.slices.iter() {
            let s_start = s.col_offset;
            let s_end = s_start + s.pair.out_features;
            let ov_start = s_start.max(start_row);
            let ov_end = s_end.min(end_row);
            if ov_start >= ov_end {
                continue;
            }
            let sub_start = ov_start - s_start;
            let sub_rows = ov_end - ov_start;
            let pair = if sub_start == 0 && sub_rows == s.pair.out_features {
                s.pair.clone()
            } else {
                s.pair.view_out_rows(sub_start, sub_rows)?
            };
            out.push(LoraSlice { col_offset: ov_start - start_row, pair });
        }
        Ok(Self::from_slices(out))
    }

    /// Permutes GDN value-head output rows from grouped HF/MLX order into tiled
    /// GGUF order (`v_head_src`), matching `runner/load.rs::permute_linear_rows`.
    pub fn permute_gdn_out_rows(
        &self,
        ctx: &MetalContext,
        start_row: usize,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if v_heads == k_heads {
            return Ok(self.clone());
        }
        let mut out = Vec::with_capacity(self.slices.len());
        let span_end = start_row + v_heads * head_dim;
        for s in self.slices.iter() {
            let s_start = s.col_offset;
            let s_end = s_start + s.pair.out_features;
            if s_end <= start_row || s_start >= span_end {
                out.push(s.clone());
                continue;
            }
            ensure!(
                s_start <= start_row && s_end >= span_end,
                "LoRA slice [{s_start}..{s_end}) partially overlaps GDN head span [{start_row}..{span_end})"
            );
            let b_raw = s.pair.b.raw_bytes();
            let row_bytes = s.pair.rank * DType::BF16.size();
            let local_start = start_row - s_start;
            let perm = crate::qwen36::mlx::permute_head_rows_bytes(
                b_raw,
                s.pair.out_features,
                row_bytes,
                local_start,
                k_heads,
                v_heads,
                head_dim,
            )?;
            let b_new = Tensor::from_bytes(
                ctx,
                &perm,
                &[s.pair.out_features, s.pair.rank],
                DType::BF16,
            )?;
            out.push(LoraSlice {
                col_offset: s.col_offset,
                pair: LoraPair { b: b_new, ..s.pair.clone() },
            });
        }
        Ok(Self { slices: Arc::from(out) })
    }

    /// Permutes GDN value-head input columns of `A` (`[r, K]`) from grouped
    /// HF/MLX order into tiled GGUF order, matching
    /// `runner/load.rs::permute_linear_cols`.
    pub fn permute_gdn_in_cols(
        &self,
        ctx: &MetalContext,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if v_heads == k_heads {
            return Ok(self.clone());
        }
        let head_bytes = head_dim * DType::BF16.size();
        let mut out = Vec::with_capacity(self.slices.len());
        for s in self.slices.iter() {
            ensure!(
                s.pair.in_features == v_heads * head_dim,
                "LoRA GDN out_proj in_features {} != v_heads({v_heads}) * head_dim({head_dim})",
                s.pair.in_features
            );
            let perm = crate::qwen36::mlx::permute_head_cols_bytes(
                s.pair.a.raw_bytes(),
                s.pair.rank,
                k_heads,
                v_heads,
                head_bytes,
            )?;
            let a_new = Tensor::from_bytes(
                ctx,
                &perm,
                &[s.pair.rank, s.pair.in_features],
                DType::BF16,
            )?;
            out.push(LoraSlice {
                col_offset: s.col_offset,
                pair: LoraPair { a: a_new, ..s.pair.clone() },
            });
        }
        Ok(Self { slices: Arc::from(out) })
    }
}

/// Summary returned by [`LoraSet::finish`].
#[derive(Clone, Debug)]
pub struct LoraSummary {
    pub format: AdapterFormat,
    pub matched: usize,
    pub total: usize,
    pub unmatched: Vec<String>,
    pub bytes: usize,
}

/// Loaded LoRA adapter set used during model weight loading to match and attach
/// GPU-resident adapter factors onto linear projections.
pub struct LoraSet {
    adapter: LoraAdapter,
    uploaded: HashMap<String, LoraPair>,
    matched: RefCell<HashSet<String>>,
    buffers: RefCell<Vec<Buffer>>,
    bytes: RefCell<usize>,
}

impl LoraSet {
    /// Opens a LoRA adapter directory, uploads its BF16 factors to `ctx`, and
    /// allocates its shared GPU scratch pool.
    pub fn load(ctx: &MetalContext, dir: impl AsRef<Path>) -> Result<Self> {
        let adapter = LoraAdapter::open(dir)?;
        let max_rank = adapter.pairs().values().map(|p| p.rank).max().unwrap_or(1);
        let scratch = LoraScratch::new(ctx, max_rank)?;
        let scratch_buf = scratch.buffer();
        let scratch_bytes = scratch_buf.length();
        let mut uploaded = HashMap::with_capacity(adapter.len());
        for (target, raw) in adapter.pairs() {
            let a_bf16 = adapter.read_bf16_matrix(
                &raw.a_name,
                raw.a_shape,
                raw.mlx_transposed,
            )?;
            let b_bf16 = adapter.read_bf16_matrix(
                &raw.b_name,
                raw.b_shape,
                raw.mlx_transposed,
            )?;
            let a_tensor = Tensor::from_bytes(
                ctx,
                bytemuck::cast_slice(&a_bf16),
                &[raw.rank, raw.in_features],
                DType::BF16,
            )?;
            let b_tensor = Tensor::from_bytes(
                ctx,
                bytemuck::cast_slice(&b_bf16),
                &[raw.out_features, raw.rank],
                DType::BF16,
            )?;
            uploaded.insert(
                target.clone(),
                LoraPair::new(a_tensor, b_tensor, raw.scale, scratch.clone())?,
            );
        }
        Ok(Self {
            adapter,
            uploaded,
            matched: RefCell::new(HashSet::new()),
            buffers: RefCell::new(vec![scratch_buf]),
            bytes: RefCell::new(scratch_bytes),
        })
    }

    /// Short deterministic fingerprint of this adapter's config and tensor layout
    /// for disk-tier session cache isolation.
    pub fn identity(&self) -> &str {
        &self.adapter.identity
    }

    pub fn format(&self) -> AdapterFormat {
        self.adapter.config.format
    }

    /// GPU buffers owned by matched adapter tensors plus shared scratch.
    pub fn buffers(&self) -> Vec<Buffer> {
        self.buffers.borrow().clone()
    }

    /// Matches a single model projection (`out_features x in_features`), returning
    /// its GPU-resident [`LoraAttachment`] on hit.
    pub fn match_tensor(
        &self,
        model_tensor_name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<LoraAttachment>> {
        let Some(pair) =
            self.take_matching_pair(model_tensor_name, out_features, in_features)?
        else {
            return Ok(None);
        };
        Ok(Some(LoraAttachment::single(pair)))
    }

    /// Matches each segment `(name, seg_out_rows)` of a fused projection sharing
    /// `in_features`, placing each matched LoRA slice at its output column offset.
    pub fn match_fused(
        &self,
        parts: &[(&str, usize)],
        in_features: usize,
    ) -> Result<Option<LoraAttachment>> {
        let mut slices = Vec::new();
        let mut col_offset = 0usize;
        for &(name, rows) in parts {
            if let Some(pair) = self.take_matching_pair(name, rows, in_features)? {
                slices.push(LoraSlice { col_offset, pair });
            }
            col_offset += rows;
        }
        Ok(LoraAttachment::from_slices(slices))
    }

    fn take_matching_pair(
        &self,
        model_tensor_name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<LoraPair>> {
        let candidates = candidate_canonical_keys(model_tensor_name);
        let Some(raw) = candidates.iter().find_map(|cand| self.adapter.pairs.get(cand))
        else {
            return Ok(None);
        };
        ensure!(
            raw.in_features == in_features && raw.out_features == out_features,
            "LoRA shape mismatch for {model_tensor_name} (adapter target {:?}): \
             adapter expects [out={}, in={}] (A={:?}, B={:?}), base weight is [{out_features}, {in_features}]",
            raw.canonical_target,
            raw.out_features,
            raw.in_features,
            raw.a_shape,
            raw.b_shape,
        );
        let pair = self
            .uploaded
            .get(&raw.canonical_target)
            .context("missing uploaded LoRA pair")?
            .clone();
        if self.matched.borrow_mut().insert(raw.canonical_target.clone()) {
            let pair_bytes = pair.a.byte_len() + pair.b.byte_len();
            let mut bufs = self.buffers.borrow_mut();
            bufs.push(pair.a.shared_buffer());
            bufs.push(pair.b.shared_buffer());
            *self.bytes.borrow_mut() += pair_bytes;
        }
        Ok(Some(pair))
    }

    /// Finalizes adapter matching after all model weights are loaded.
    ///
    /// Fails loudly if zero adapter targets matched the loaded model; logs
    /// matched counts and warns on any unmatched adapter targets.
    pub fn finish(&self) -> Result<LoraSummary> {
        let matched = self.matched.borrow();
        let total = self.adapter.len();
        let mut unmatched: Vec<String> = self
            .adapter
            .pairs()
            .keys()
            .filter(|k| !matched.contains(*k))
            .cloned()
            .collect();
        unmatched.sort_unstable();
        let matched_count = matched.len();
        if matched_count == 0 {
            let sample: Vec<&str> =
                unmatched.iter().take(6).map(String::as_str).collect();
            bail!(
                "LoRA adapter at {} ({}) matched 0 of {total} target projections in the loaded model \
                 (adapter targets include: {sample:?})",
                self.adapter.dir.display(),
                self.adapter.config.format.label(),
            );
        }
        let bytes = *self.bytes.borrow();
        eprintln!(
            "lora: loaded {} ({} format): matched {matched_count}/{total} target projections ({:.2} MiB)",
            self.adapter.dir.display(),
            self.adapter.config.format.label(),
            bytes as f64 / (1024.0 * 1024.0),
        );
        if !unmatched.is_empty() {
            let preview: Vec<&str> =
                unmatched.iter().take(8).map(String::as_str).collect();
            let suffix = if unmatched.len() > 8 {
                format!(" (+{} more)", unmatched.len() - 8)
            } else {
                String::new()
            };
            eprintln!(
                "lora: warning: {} adapter target(s) did not match any loaded projection: {preview:?}{suffix}",
                unmatched.len(),
            );
        }
        Ok(LoraSummary {
            format: self.adapter.config.format,
            matched: matched_count,
            total,
            unmatched,
            bytes,
        })
    }
}

/// One LoRA side-branch invocation targeting columns `y_col_offset..` of `y`.
pub struct LoraDispatch<'a> {
    pub lora: &'a LoraAttachment,
    pub x: &'a Tensor,
    pub y: &'a Tensor,
    pub x_row_stride: usize,
    pub y_col_offset: usize,
    pub y_row_stride: usize,
}

/// Applies one [`LoraAttachment`] on top of an already-computed base output `y`
/// (`m` rows, contiguous or strided).
#[allow(clippy::too_many_arguments)]
pub fn apply_lora_single(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    lora: &LoraAttachment,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    x_row_stride: usize,
    y_row_stride: usize,
) -> Result<()> {
    apply_lora_batch(
        ctx,
        pass,
        &[LoraDispatch { lora, x, y, x_row_stride, y_col_offset: 0, y_row_stride }],
        m,
    )
}

/// Applies LoRA attachments for every `QWeight` in `sets` that carries one.
///
/// Fast no-op (single pointer check per weight, zero GPU dispatches) when no
/// weight in `sets` has a LoRA attached.
pub fn apply_lora_qweight_sets(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&crate::kernels::glm53::QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    if !sets.iter().any(|(w, _)| w.lora.is_some()) {
        return Ok(());
    }
    let mut items = Vec::new();
    for &(w, y) in sets {
        if let Some(ref lora) = w.lora {
            items.push(LoraDispatch {
                lora,
                x,
                y,
                x_row_stride: w.cols,
                y_col_offset: 0,
                y_row_stride: w.rows,
            });
        }
    }
    apply_lora_batch(ctx, pass, &items, m)
}

/// Batches LoRA side-branch dispatches across `items` for `m` rows.
///
/// Runs up to [`SCRATCH_SLOTS`] Step-1 (`H = X @ A^T`) dispatches in parallel
/// (overlapping with the base projection dispatches that preceded this call),
/// emits one memory barrier covering both base `Y` writes and `H` writes, and
/// then runs all corresponding Step-2 (`Y += scale * H @ B^T`) dispatches in
/// parallel.
pub fn apply_lora_batch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    items: &[LoraDispatch<'_>],
    m: usize,
) -> Result<()> {
    if m == 0 || items.is_empty() {
        return Ok(());
    }
    struct FlatWork<'a> {
        pair: &'a LoraPair,
        x: &'a Tensor,
        y: &'a Tensor,
        x_row_stride: usize,
        y_col_off: usize,
        y_row_stride: usize,
    }
    let mut work: Vec<FlatWork<'_>> = Vec::new();
    for item in items {
        for slice in item.lora.slices() {
            let p = &slice.pair;
            ensure!(
                matches!(item.x.dtype(), DType::BF16 | DType::F32),
                "LoRA input x must be BF16 or F32, got {:?}",
                item.x.dtype()
            );
            ensure!(
                matches!(item.y.dtype(), DType::BF16 | DType::F32),
                "LoRA output y must be BF16 or F32, got {:?}",
                item.y.dtype()
            );
            ensure!(
                item.x_row_stride >= p.in_features,
                "LoRA x_row_stride {} < in_features {}",
                item.x_row_stride,
                p.in_features
            );
            let y_col_off = item.y_col_offset + slice.col_offset;
            ensure!(
                y_col_off + p.out_features <= item.y_row_stride,
                "LoRA slice {}..{} exceeds y_row_stride {}",
                y_col_off,
                y_col_off + p.out_features,
                item.y_row_stride
            );
            ensure!(
                item.x.numel() >= (m - 1) * item.x_row_stride + p.in_features,
                "LoRA input x numel {} too small for m={m}, stride={}, K={}",
                item.x.numel(),
                item.x_row_stride,
                p.in_features
            );
            ensure!(
                item.y.numel()
                    >= (m - 1) * item.y_row_stride + y_col_off + p.out_features,
                "LoRA output y numel {} too small for m={m}, stride={}, col_end={}",
                item.y.numel(),
                item.y_row_stride,
                y_col_off + p.out_features
            );
            work.push(FlatWork {
                pair: p,
                x: item.x,
                y: item.y,
                x_row_stride: item.x_row_stride,
                y_col_off,
                y_row_stride: item.y_row_stride,
            });
        }
    }
    if work.is_empty() {
        return Ok(());
    }

    let mut need_pre_barrier = false;
    for batch in work.chunks(SCRATCH_SLOTS) {
        let max_chunk_m = batch
            .iter()
            .map(|w| w.pair.scratch.slot_max_m(w.pair.rank))
            .min()
            .unwrap_or(1)
            .max(1);
        let mut row_off = 0usize;
        while row_off < m {
            let chunk_m = (m - row_off).min(max_chunk_m);
            if need_pre_barrier {
                pass.memory_barrier()?;
            }
            let mut h_slots: Vec<Tensor> = Vec::with_capacity(batch.len());
            for (slot_idx, w) in batch.iter().enumerate() {
                let h = w.pair.scratch.slot(slot_idx, chunk_m * w.pair.rank)?;
                let kernel_a = match w.x.dtype() {
                    DType::BF16 => "lora_proj_a_bf16",
                    DType::F32 => "lora_proj_a_f32",
                    _ => unreachable!(),
                };
                let pipe_a = ctx.pipeline(kernel_a, SOURCE, MslVersion::V3_1)?;
                pass.dispatch_at(
                    &pipe_a,
                    &[w.x.binding(), w.pair.a.binding(), h.binding()],
                    &[
                        &u32_bytes(chunk_m),
                        &u32_bytes(w.pair.in_features),
                        &u32_bytes(w.pair.rank),
                        &u32_bytes(w.x_row_stride),
                        &u32_bytes(row_off),
                    ],
                    Grid::Threadgroups {
                        groups: (w.pair.rank, chunk_m, 1),
                        threadgroup: (32, 1, 1),
                    },
                )?;
                h_slots.push(h);
            }
            // Wait for both preceding base projection writes to `y` and Step-1 `h` writes.
            pass.memory_barrier()?;
            for (w, h) in batch.iter().zip(&h_slots) {
                let kernel_b = match w.y.dtype() {
                    DType::BF16 => "lora_proj_b_add_bf16",
                    DType::F32 => "lora_proj_b_add_f32",
                    _ => unreachable!(),
                };
                let pipe_b = ctx.pipeline(kernel_b, SOURCE, MslVersion::V3_1)?;
                pass.dispatch_at(
                    &pipe_b,
                    &[h.binding(), w.pair.b.binding(), w.y.binding()],
                    &[
                        &u32_bytes(chunk_m),
                        &u32_bytes(w.pair.out_features),
                        &u32_bytes(w.pair.rank),
                        &f32_bytes(w.pair.scale),
                        &u32_bytes(w.y_col_off),
                        &u32_bytes(w.y_row_stride),
                        &u32_bytes(row_off),
                    ],
                    Grid::Threadgroups {
                        groups: (w.pair.out_features.div_ceil(256), chunk_m, 1),
                        threadgroup: (256, 1, 1),
                    },
                )?;
            }
            need_pre_barrier = true;
            row_off += chunk_m;
        }
    }
    // Order Step 2 reads of the shared LoraScratch slots before any subsequent
    // same-level apply_lora_batch call reuses slot 0. Only runs when a LoRA
    // batch was actually dispatched (zero cost when --lora is omitted).
    pass.memory_barrier()?;
    Ok(())
}

/// Host fallback applying [`LoraAttachment`] in place onto `y_f` (`[m, y_row_stride]` F32)
/// from `x_f` (`[m, x_row_stride]` F32), used by `dispatch_linear_host`.
pub fn apply_lora_host(
    lora: &LoraAttachment,
    x_f: &[f32],
    y_f: &mut [f32],
    m: usize,
    x_row_stride: usize,
    y_col_offset: usize,
    y_row_stride: usize,
) -> Result<()> {
    for slice in lora.slices() {
        let p = &slice.pair;
        let a_bf: &[bf16] = bytemuck::cast_slice(p.a.raw_bytes());
        let b_bf: &[bf16] = bytemuck::cast_slice(p.b.raw_bytes());
        let mut h = vec![0.0f32; p.rank];
        for row in 0..m {
            let xr = &x_f[row * x_row_stride..row * x_row_stride + p.in_features];
            for (j, hj) in h.iter_mut().enumerate() {
                let ar = &a_bf[j * p.in_features..(j + 1) * p.in_features];
                let mut acc = 0.0f32;
                for (xv, av) in xr.iter().zip(ar) {
                    acc += *xv * av.to_f32();
                }
                *hj = acc;
            }
            let y_base = row * y_row_stride + y_col_offset + slice.col_offset;
            for n in 0..p.out_features {
                let br = &b_bf[n * p.rank..(n + 1) * p.rank];
                let mut acc = 0.0f32;
                for (&hj, bv) in h.iter().zip(br) {
                    acc += hj * bv.to_f32();
                }
                let delta = p.scale * acc;
                if delta != 0.0 {
                    y_f[y_base + n] += delta;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/lora.rs"]
mod tests;
