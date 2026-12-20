//! The shape of a Qwen3.5-family hybrid model, read from the GGUF metadata
//! and checked against what lily's kernels are written for: `qwen35moe.*`
//! (the architecture llama.cpp's converter writes for Qwen3.5/3.6 MoE
//! models, Qwen3.6-35B-A3B) or `qwen35.*` (the dense ones; Agnes 3.0 Flash
//! as `tools/convert/convert_agnes3_flash.py` writes it). The two differ
//! only in the MLP: routed experts with a gated shared expert, or one
//! SwiGLU.

use anyhow::{Context, Result, ensure};

use crate::gguf::{Gguf, Value};

/// The GGUF architecture name of the MoE models.
pub const ARCH: &str = "qwen35moe";
/// The GGUF architecture name of the dense models.
pub const ARCH_DENSE: &str = "qwen35";

/// Whether `arch` is one of the architectures this module loads.
pub fn is_arch(arch: &str) -> bool {
    arch == ARCH || arch == ARCH_DENSE
}

/// Whether a HuggingFace / MLX `config.json` `model_type` names a Qwen3.5/3.6
/// dense or MoE model supported by [`Config::from_mlx_json`].
pub fn is_mlx_model_type(model_type: &str) -> bool {
    matches!(
        model_type,
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen35" | "qwen35moe"
    )
}

#[derive(Clone, Debug)]
pub struct Config {
    /// [`ARCH`] (MoE) or [`ARCH_DENSE`].
    pub arch: &'static str,
    /// Trunk layers (the MTP block, in a separate file, is not counted).
    pub n_layer: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    /// Full attention: query heads, KV heads, head width, rotary dims.
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    /// The MoE's experts, experts a token, and the routed and shared
    /// experts' widths (all 0 in a dense model).
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub ff_expert: usize,
    pub ff_shared: usize,
    /// The dense MLP's width (0 in a MoE model).
    pub ff_dense: usize,
    /// Gated DeltaNet: key heads (q and k), value heads, head width (keys
    /// and values alike), causal conv taps.
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_dim: usize,
    pub gdn_conv: usize,
    /// Per trunk layer: Gated DeltaNet (true) or full attention.
    pub recurrent: Vec<bool>,
    pub context_length: usize,
    /// `<|im_end|>`, the end of a turn.
    pub eos: u32,
    /// `<|endoftext|>`.
    pub pad: u32,
}

/// Trunk layers lily takes at most (the published models have 40 to 60):
/// the layer table is sized from `block_count` before any tensor is read.
pub const MAX_LAYERS: usize = 256;
/// The largest vocabulary taken (the embedding's row count).
pub const MAX_VOCAB: usize = 1 << 21;

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let vocab = g
            .require("token_embd.weight")?
            .dims
            .get(1)
            .copied()
            .context("token_embd.weight is not a matrix")?;
        Self::from_metadata(&g.metadata, vocab)
    }

    /// The shape from a GGUF's metadata and the embedding's row count. Every
    /// number is bounded before anything is sized from it; a key of the
    /// wrong type is an error (not absent), and metadata lily's graph does
    /// not implement (RoPE or attention scaling, another expert gating) is
    /// refused rather than ignored.
    pub fn from_metadata(
        meta: &std::collections::BTreeMap<String, Value>,
        vocab: u64,
    ) -> Result<Self> {
        let get = |k: &str| meta.get(k);
        let arch = match get("general.architecture").and_then(Value::as_str) {
            Some(ARCH) => ARCH,
            Some(ARCH_DENSE) => ARCH_DENSE,
            other => anyhow::bail!(
                "GGUF architecture {other:?}, expected {ARCH:?} or {ARCH_DENSE:?}"
            ),
        };
        let moe = arch == ARCH;
        let key = |k: &str| format!("{arch}.{k}");
        let int = |k: &str| -> Result<u64> {
            get(k)
                .with_context(|| format!("GGUF metadata {k} missing"))?
                .as_u64()
                .with_context(|| {
                    format!("GGUF metadata {k} is not a non-negative integer")
                })
        };
        // Bounded to `max` before it sizes anything.
        let u = |k: &str, max: usize| -> Result<usize> {
            let v = int(&key(k))?;
            ensure!(v <= max as u64, "{arch}.{k} is {v}, lily takes at most {max}");
            Ok(v as usize)
        };
        let f = |k: &str| -> Result<f32> {
            let k = key(k);
            let v = get(&k)
                .with_context(|| format!("GGUF metadata {k} missing"))?
                .as_f32()
                .with_context(|| format!("GGUF metadata {k} is not a float"))?;
            ensure!(v.is_finite(), "{k} is {v}");
            Ok(v)
        };
        let blocks = u("block_count", MAX_LAYERS)?;
        let drafts = if get(&key("nextn_predict_layers")).is_some() {
            u("nextn_predict_layers", blocks)?
        } else {
            0
        };
        let n_layer = blocks - drafts;
        ensure!(n_layer > 0, "{arch}.block_count is 0");
        let recurrent = match get(&key("attention.recurrent_layers")) {
            Some(Value::Array(v)) => {
                ensure!(
                    v.len() >= n_layer,
                    "recurrent_layers has {} entries for {n_layer} layers",
                    v.len()
                );
                // Entries past the trunk are the MTP blocks' (a separate file).
                v[..n_layer]
                    .iter()
                    .map(|t| match t {
                        Value::Bool(b) => Ok(*b),
                        other => anyhow::bail!("recurrent_layers entry {other:?}"),
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            Some(other) => {
                anyhow::bail!("{arch}.attention.recurrent_layers is {other:?}")
            }
            // llama.cpp's default: every `full_attention_interval`-th layer
            // is full attention.
            None => {
                let every = u("full_attention_interval", MAX_LAYERS)?;
                ensure!(every > 0, "full_attention_interval 0");
                (0..n_layer).map(|il| (il + 1) % every != 0).collect()
            }
        };
        ensure!(vocab <= MAX_VOCAB as u64, "a vocabulary of {vocab} tokens");
        let tok = |k: &str| -> Result<u32> {
            let k = format!("tokenizer.ggml.{k}");
            let v = int(&k)?;
            u32::try_from(v).with_context(|| format!("{k} {v} is not a token id"))
        };
        // Semantics the graph does not implement.
        if let Some(v) = get(&key("rope.scaling.type")) {
            ensure!(
                v.as_str() == Some("none"),
                "{arch}.rope.scaling.type {v:?} is not supported"
            );
        }
        for k in ["rope.scaling.factor", "attention.scale"] {
            if get(&key(k)).is_some() {
                let v = f(k)?;
                let neutral = if k == "attention.scale" {
                    v == 0.0
                } else {
                    v == 1.0 || v == 0.0
                };
                ensure!(neutral, "{arch}.{k} {v} is not supported");
            }
        }
        if get(&key("expert_weights_scale")).is_some() {
            let v = f("expert_weights_scale")?;
            ensure!(
                v == 0.0 || v == 1.0,
                "{arch}.expert_weights_scale {v} is not supported"
            );
        }
        if get(&key("expert_gating_func")).is_some() {
            // LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX.
            let v = int(&key("expert_gating_func"))?;
            ensure!(v == 1, "{arch}.expert_gating_func {v} is not softmax");
        }
        let v_heads = u("ssm.time_step_rank", 1024)?;
        let inner = u("ssm.inner_size", 1 << 20)?;
        ensure!(v_heads > 0 && inner % v_heads == 0, "ssm.inner_size {inner}");
        // The MLP: experts (`qwen35moe`) or one SwiGLU (`qwen35`).
        let (n_expert, n_expert_used, ff_expert, ff_shared, ff_dense) = if moe {
            (
                u("expert_count", 1 << 12)?,
                u("expert_used_count", 1 << 12)?,
                u("expert_feed_forward_length", 1 << 16)?,
                u("expert_shared_feed_forward_length", 1 << 16)?,
                0,
            )
        } else {
            ensure!(
                get(&key("expert_count")).is_none(),
                "{arch} (dense) metadata has {arch}.expert_count"
            );
            (0, 0, 0, 0, u("feed_forward_length", 1 << 17)?)
        };
        let c = Self {
            arch,
            n_layer,
            hidden: u("embedding_length", 1 << 16)?,
            vocab: vocab as usize,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            n_head: u("attention.head_count", 1024)?,
            n_head_kv: u("attention.head_count_kv", 1024)?,
            head_dim: u("attention.key_length", 1 << 12)?,
            rope_dim: u("rope.dimension_count", 1 << 12)?,
            rope_theta: f("rope.freq_base")?,
            n_expert,
            n_expert_used,
            ff_expert,
            ff_shared,
            ff_dense,
            gdn_k_heads: u("ssm.group_count", 1024)?,
            gdn_v_heads: v_heads,
            gdn_dim: u("ssm.state_size", 1 << 12)?,
            gdn_conv: u("ssm.conv_kernel", 64)?,
            recurrent,
            context_length: u("context_length", 1 << 30)?,
            eos: tok("eos_token_id")?,
            pad: tok("padding_token_id")?,
        };
        ensure!(
            u("attention.value_length", 1 << 12)? == c.head_dim,
            "attention key and value widths differ"
        );
        ensure!(
            inner / v_heads == c.gdn_dim,
            "GDN value width {} != key width",
            inner / v_heads
        );
        c.validate()?;
        Ok(c)
    }

    /// Reads and validates a Qwen3.5 / Qwen3.6 configuration from an MLX / oMLX
    /// checkpoint directory's `config.json`.
    pub fn from_mlx_dir(dir: &std::path::Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let root: serde_json::Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        Self::from_mlx_json(&root)
    }

    /// Parses and validates a Qwen3.5 / Qwen3.6 configuration from a decoded
    /// HuggingFace / MLX `config.json` value. Accepts multimodal wrappers with
    /// `text_config` as well as text-only top-level configs, and validates any
    /// `quantization` / `quantization_config` block (default and per-tensor
    /// overrides).
    pub fn from_mlx_json(root: &serde_json::Value) -> Result<Self> {
        let root_obj =
            root.as_object().context("MLX config.json must be a JSON object")?;
        let text_obj = match root_obj.get("text_config") {
            Some(v) => v.as_object().context("text_config must be a JSON object")?,
            None => root_obj,
        };
        let get = |k: &str| text_obj.get(k).or_else(|| root_obj.get(k));
        let model_type = root_obj
            .get("model_type")
            .or_else(|| text_obj.get("model_type"))
            .and_then(|v| v.as_str())
            .context("MLX config.json missing string model_type")?;
        ensure!(
            is_mlx_model_type(model_type),
            "MLX model_type {model_type:?} is not a Qwen3.5/3.6 architecture"
        );
        validate_mlx_quant_block(root_obj)?;

        let u_opt = |k: &str, max: usize| -> Result<Option<usize>> {
            match get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => {
                    let n = v.as_u64().with_context(|| {
                        format!("{k} must be a non-negative integer")
                    })?;
                    ensure!(n <= max as u64, "{k} is {n}, lily takes at most {max}");
                    Ok(Some(n as usize))
                }
            }
        };
        let u_req = |k: &str, max: usize| -> Result<usize> {
            u_opt(k, max)?.with_context(|| format!("MLX config.json missing {k}"))
        };
        let f_opt = |k: &str| -> Result<Option<f32>> {
            match get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => {
                    let x =
                        v.as_f64().with_context(|| format!("{k} must be a number"))?
                            as f32;
                    ensure!(x.is_finite(), "{k} is {x}");
                    Ok(Some(x))
                }
            }
        };

        let n_layer = u_req("num_hidden_layers", MAX_LAYERS)?;
        let hidden = u_req("hidden_size", 1 << 16)?;
        let vocab = u_req("vocab_size", MAX_VOCAB)?;
        let rms_eps = f_opt("rms_norm_eps")?.unwrap_or(1e-6);
        let n_head = u_req("num_attention_heads", 1024)?;
        let n_head_kv = u_req("num_key_value_heads", 1024)?;
        let head_dim = u_opt("head_dim", 1 << 12)?
            .unwrap_or_else(|| if n_head > 0 { hidden / n_head } else { 0 });
        let context_length =
            u_opt("max_position_embeddings", 1 << 30)?.unwrap_or(262144);

        let rope_obj = get("rope_parameters")
            .filter(|v| !v.is_null())
            .map(|v| v.as_object().context("rope_parameters must be a JSON object"))
            .transpose()?;
        if let Some(rs) = get("rope_scaling").filter(|v| !v.is_null()) {
            let ty = rs
                .as_object()
                .and_then(|o| o.get("type").or_else(|| o.get("rope_type")))
                .and_then(|v| v.as_str());
            ensure!(
                matches!(ty, None | Some("none" | "default")),
                "rope_scaling type {ty:?} is not supported"
            );
        }
        let rope_theta = match rope_obj.and_then(|o| o.get("rope_theta")) {
            Some(v) => {
                v.as_f64().context("rope_parameters.rope_theta must be a number")?
                    as f32
            }
            None => {
                f_opt("rope_theta")?.context("MLX config.json missing rope_theta")?
            }
        };
        let partial_rotary_factor =
            match rope_obj.and_then(|o| o.get("partial_rotary_factor")) {
                Some(v) => v
                    .as_f64()
                    .context("rope_parameters.partial_rotary_factor must be a number")?
                    as f32,
                None => f_opt("partial_rotary_factor")?.unwrap_or(1.0),
            };
        ensure!(
            partial_rotary_factor.is_finite()
                && partial_rotary_factor > 0.0
                && partial_rotary_factor <= 1.0,
            "partial_rotary_factor {partial_rotary_factor} is out of (0, 1]"
        );
        let rope_dim =
            (head_dim as f64 * partial_rotary_factor as f64).round() as usize;

        let gdn_k_heads = u_req("linear_num_key_heads", 1024)?;
        let gdn_v_heads = u_req("linear_num_value_heads", 1024)?;
        let gdn_dim = u_req("linear_key_head_dim", 1 << 12)?;
        let gdn_v_dim = u_opt("linear_value_head_dim", 1 << 12)?.unwrap_or(gdn_dim);
        ensure!(
            gdn_v_dim == gdn_dim,
            "linear_value_head_dim {gdn_v_dim} != linear_key_head_dim {gdn_dim}"
        );
        let gdn_conv = u_opt("linear_conv_kernel_dim", 64)?.unwrap_or(4);

        let recurrent = match get("layer_types") {
            Some(serde_json::Value::Array(arr)) => {
                ensure!(
                    arr.len() >= n_layer,
                    "layer_types has {} entries for {n_layer} layers",
                    arr.len()
                );
                arr[..n_layer]
                    .iter()
                    .map(|v| match v.as_str() {
                        Some("linear_attention") => Ok(true),
                        Some("full_attention") => Ok(false),
                        other => {
                            anyhow::bail!("unsupported layer_types entry {other:?}")
                        }
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            Some(serde_json::Value::Null) | None => {
                let interval =
                    u_opt("full_attention_interval", MAX_LAYERS)?.unwrap_or(4);
                ensure!(interval > 0, "full_attention_interval 0");
                (0..n_layer).map(|il| (il + 1) % interval != 0).collect()
            }
            Some(other) => anyhow::bail!("layer_types must be an array, got {other:?}"),
        };

        let (eos, eos_second) = parse_eos_token_ids(get("eos_token_id"))?;
        let pad = match get("pad_token_id") {
            Some(v) if !v.is_null() => u32::try_from(
                v.as_u64().context("pad_token_id must be a non-negative integer")?,
            )
            .context("pad_token_id does not fit in u32")?,
            _ => eos_second.unwrap_or(eos),
        };

        let raw_n_expert = u_opt("num_experts", 1 << 12)?;
        let is_moe = model_type.contains("moe") || raw_n_expert.unwrap_or(0) > 0;
        let (arch, n_expert, n_expert_used, ff_expert, ff_shared, ff_dense) = if is_moe
        {
            if let Some(v) = get("norm_topk_prob") {
                ensure!(
                    v.as_bool() == Some(true),
                    "norm_topk_prob {v:?} is not supported (qwen36 always normalizes top-k weights)"
                );
            }
            (
                ARCH,
                raw_n_expert.unwrap_or(0),
                u_req("num_experts_per_tok", 1 << 12)?,
                u_req("moe_intermediate_size", 1 << 16)?,
                u_req("shared_expert_intermediate_size", 1 << 16)?,
                0,
            )
        } else {
            (ARCH_DENSE, 0, 0, 0, 0, u_req("intermediate_size", 1 << 17)?)
        };

        let c = Self {
            arch,
            n_layer,
            hidden,
            vocab,
            rms_eps,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_theta,
            n_expert,
            n_expert_used,
            ff_expert,
            ff_shared,
            ff_dense,
            gdn_k_heads,
            gdn_v_heads,
            gdn_dim,
            gdn_conv,
            recurrent,
            context_length,
            eos,
            pad,
        };
        c.validate()?;
        Ok(c)
    }

    /// Reads `tie_word_embeddings` from `text_config` or top level of an MLX
    /// `config.json` (defaults to `false`).
    pub fn mlx_tie_word_embeddings(root: &serde_json::Value) -> bool {
        let root_obj = match root.as_object() {
            Some(o) => o,
            None => return false,
        };
        root_obj
            .get("text_config")
            .and_then(|v| v.as_object())
            .and_then(|o| o.get("tie_word_embeddings"))
            .or_else(|| root_obj.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }

    /// Qwen3.6-35B-A3B's shape as ggml-org's GGUFs declare it (tests build
    /// small variants from it).
    pub fn qwen36_35b_a3b() -> Self {
        Self {
            arch: ARCH,
            n_layer: 40,
            hidden: 2048,
            vocab: 248320,
            rms_eps: 1e-6,
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 1e7,
            n_expert: 256,
            n_expert_used: 8,
            ff_expert: 512,
            ff_shared: 512,
            ff_dense: 0,
            gdn_k_heads: 16,
            gdn_v_heads: 32,
            gdn_dim: 128,
            gdn_conv: 4,
            recurrent: (0..40).map(|il| il % 4 != 3).collect(),
            context_length: 262144,
            eos: 248046,
            pad: 248044,
        }
    }

    /// Agnes 3.0 Flash's shape as `tools/convert/convert_agnes3_flash.py`
    /// writes it (64 layers once the untrained ones are left out; tests
    /// build small variants from it).
    pub fn agnes3_flash() -> Self {
        Self {
            arch: ARCH_DENSE,
            n_layer: 64,
            hidden: 5120,
            vocab: 248320,
            rms_eps: 1e-6,
            n_head: 24,
            n_head_kv: 4,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 1e7,
            n_expert: 0,
            n_expert_used: 0,
            ff_expert: 0,
            ff_shared: 0,
            ff_dense: 17408,
            gdn_k_heads: 16,
            gdn_v_heads: 48,
            gdn_dim: 128,
            gdn_conv: 4,
            recurrent: (0..64).map(|il| il % 4 != 3).collect(),
            context_length: 262144,
            eos: 248046,
            pad: 248044,
        }
    }

    /// Whether the MLP is the MoE (else one SwiGLU of [`Self::ff_dense`]).
    pub fn is_moe(&self) -> bool {
        self.arch == ARCH
    }

    /// The shapes the kernels take, checked before anything is mapped.
    pub fn validate(&self) -> Result<()> {
        let fixed: [(&str, usize, usize); 3] = [
            ("attention.key_length", self.head_dim, 256),
            ("ssm.state_size", self.gdn_dim, 128),
            ("ssm.conv_kernel", self.gdn_conv, 4),
        ];
        for (name, got, expected) in fixed {
            ensure!(got == expected, "{name} is {got}, lily's kernels need {expected}");
        }
        ensure!(
            (1..=MAX_LAYERS).contains(&self.n_layer)
                && self.recurrent.len() == self.n_layer,
            "{} layers, {} recurrent_layers entries",
            self.n_layer,
            self.recurrent.len()
        );
        ensure!(
            (256..=1 << 16).contains(&self.hidden) && self.hidden.is_multiple_of(256),
            "embedding_length {} (lily takes multiples of 256)",
            self.hidden
        );
        ensure!(
            (1..=MAX_VOCAB).contains(&self.vocab),
            "a vocabulary of {}",
            self.vocab
        );
        ensure!(
            self.n_head > 0
                && self.n_head_kv > 0
                && self.n_head.is_multiple_of(self.n_head_kv),
            "{} query heads over {} KV heads",
            self.n_head,
            self.n_head_kv
        );
        ensure!(
            self.gdn_k_heads > 0 && self.gdn_v_heads.is_multiple_of(self.gdn_k_heads),
            "{} GDN value heads over {} key heads",
            self.gdn_v_heads,
            self.gdn_k_heads
        );
        ensure!(
            self.rope_dim > 0
                && self.rope_dim.is_multiple_of(2)
                && self.rope_dim <= self.head_dim,
            "rotary dims {}",
            self.rope_dim
        );
        ensure!(
            self.rope_theta.is_finite() && self.rope_theta > 1.0,
            "rope.freq_base {}",
            self.rope_theta
        );
        ensure!(
            self.rms_eps.is_finite() && self.rms_eps > 0.0 && self.rms_eps < 1.0,
            "rms epsilon {}",
            self.rms_eps
        );
        ensure!(self.context_length > 0, "context_length 0");
        for (name, id) in [("eos", self.eos), ("pad", self.pad)] {
            ensure!(
                (id as usize) < self.vocab,
                "{name} token {id} is outside the vocabulary of {}",
                self.vocab
            );
        }
        if !self.is_moe() {
            // The down projection's rows (Q4_K blocks of 256), and a width
            // the decode GEMVs split over subgroups (as the shared
            // expert's of 1024 and up).
            ensure!(
                self.ff_dense >= 1024 && self.ff_dense.is_multiple_of(256),
                "feed_forward_length {} (lily takes multiples of 256 from 1024)",
                self.ff_dense
            );
            ensure!(
                self.n_expert == 0 && self.ff_expert == 0 && self.ff_shared == 0,
                "a dense model with expert shapes"
            );
            return Ok(());
        }
        // The router takes at most 256 experts; the grouped prompt GEMMs a
        // power of two used; the decode down kernel rows of 256 or 512.
        ensure!(
            (1..=256).contains(&self.n_expert)
                && self.n_expert_used.is_power_of_two()
                && self.n_expert_used <= 8
                && self.n_expert_used <= self.n_expert,
            "{} experts, {} used (lily takes 1, 2, 4 or 8 of at most 256)",
            self.n_expert,
            self.n_expert_used
        );
        ensure!(
            self.ff_expert == 256 || self.ff_expert == 512,
            "expert_feed_forward_length {} (lily's kernels take 256 or 512)",
            self.ff_expert
        );
        // The shared expert's down GEMV: rows of 8 or 16 tasks, or 32 and up.
        ensure!(
            self.ff_shared == 256
                || self.ff_shared == 512
                || (self.ff_shared >= 1024 && self.ff_shared.is_multiple_of(256)),
            "expert_shared_feed_forward_length {}",
            self.ff_shared
        );
        Ok(())
    }

    /// Width of the GDN's mixed q|k|v projection (the conv's channels).
    pub fn gdn_qkv(&self) -> usize {
        (2 * self.gdn_k_heads + self.gdn_v_heads) * self.gdn_dim
    }

    /// Width of the GDN's value heads (z, the output).
    pub fn gdn_inner(&self) -> usize {
        self.gdn_v_heads * self.gdn_dim
    }

    /// Width of the attention's query+gate projection.
    pub fn q_gate(&self) -> usize {
        2 * self.n_head * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    pub fn attn_layers(&self) -> usize {
        self.recurrent.iter().filter(|r| !**r).count()
    }
}

fn parse_eos_token_ids(v: Option<&serde_json::Value>) -> Result<(u32, Option<u32>)> {
    match v {
        None | Some(serde_json::Value::Null) => Ok((248046, Some(248044))),
        Some(serde_json::Value::Number(n)) => {
            let id = u32::try_from(
                n.as_u64().context("eos_token_id must be a non-negative integer")?,
            )
            .context("eos_token_id does not fit in u32")?;
            Ok((id, None))
        }
        Some(serde_json::Value::Array(arr)) => {
            ensure!(!arr.is_empty(), "eos_token_id array is empty");
            let first = u32::try_from(
                arr[0]
                    .as_u64()
                    .context("eos_token_id entry must be a non-negative integer")?,
            )
            .context("eos_token_id entry does not fit in u32")?;
            let second = if arr.len() >= 2 {
                Some(
                    u32::try_from(arr[1].as_u64().context(
                        "eos_token_id entry must be a non-negative integer",
                    )?)
                    .context("eos_token_id entry does not fit in u32")?,
                )
            } else {
                None
            };
            Ok((first, second))
        }
        Some(other) => {
            anyhow::bail!("eos_token_id must be an integer or array, got {other:?}")
        }
    }
}

fn validate_mlx_quant_entry(
    obj: &serde_json::Map<String, serde_json::Value>,
    label: &str,
) -> Result<()> {
    let mode = obj.get("mode").and_then(|v| v.as_str()).unwrap_or("affine");
    ensure!(
        matches!(mode, "affine" | "mxfp8"),
        "{label}: unsupported MLX quantization mode {mode:?} (expected \"affine\" or \"mxfp8\")"
    );
    if let Some(bits_v) = obj.get("bits") {
        let bits = bits_v
            .as_u64()
            .with_context(|| format!("{label}: bits must be an integer"))?;
        if mode == "affine" {
            ensure!(
                matches!(bits, 2 | 3 | 4 | 5 | 6 | 8),
                "{label}: unsupported MLX affine bits {bits} (expected 2, 3, 4, 5, 6, or 8)"
            );
        } else {
            ensure!(bits == 8, "{label}: MXFP8 requires bits=8, got {bits}");
        }
    }
    if let Some(gs_v) = obj.get("group_size") {
        let gs = gs_v
            .as_u64()
            .with_context(|| format!("{label}: group_size must be an integer"))?;
        if mode == "affine" {
            ensure!(
                matches!(gs, 32 | 64 | 128),
                "{label}: unsupported MLX affine group_size {gs} (expected 32, 64, or 128)"
            );
        } else {
            ensure!(gs == 32, "{label}: MXFP8 requires group_size=32, got {gs}");
        }
    }
    Ok(())
}

fn validate_mlx_quant_block(
    root: &serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    let Some(qval) =
        root.get("quantization").or_else(|| root.get("quantization_config"))
    else {
        return Ok(());
    };
    if qval.is_null() {
        return Ok(());
    }
    let qobj = qval.as_object().context("quantization config must be a JSON object")?;
    validate_mlx_quant_entry(qobj, "quantization")?;
    for (k, v) in qobj {
        if let Some(entry) = v.as_object() {
            validate_mlx_quant_entry(entry, &format!("quantization.{k}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/qwen36/config.rs"]
mod tests;
