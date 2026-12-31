//! NVIDIA Nemotron-H hybrid Mamba-2 / MoE / attention models in llama.cpp's
//! `nemotron_h_moe` GGUF layout (Nemotron 3.5 Lightning 30B-A3B), run by the
//! generic graph runner (`crate::graph_ir::presets::nemotron_h_spec_from_config`,
//! docs/nemotron-h.md).
//!
//! Every trunk block is one pre-normalized residual mixer: a Mamba-2 layer
//! (`ssm_*` tensors), a sparse MoE (`ffn_*_exps`, ungated ReLU² experts with
//! sigmoid routing and one shared expert) or a GQA attention layer without
//! positional encoding. The layer kind is read from the per-layer metadata
//! arrays (`attention.head_count_kv` non-zero: attention; `feed_forward_length`
//! non-zero: MoE; otherwise Mamba-2), as llama.cpp does. Blocks past the trunk
//! (`nextn_predict_layers`) are a separate MTP head, loaded only for
//! explicitly opted-in Transcribe checkpoints.

use anyhow::{Context, Result, bail, ensure};

use crate::gguf::{Gguf, Value};

/// The GGUF architecture name.
pub const ARCH: &str = "nemotron_h_moe";

/// Trunk layers taken at most (Nemotron 3.5 Lightning has 52).
pub const MAX_LAYERS: usize = 256;
/// The largest vocabulary taken.
pub const MAX_VOCAB: usize = 1 << 21;

/// One trunk block's mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Mamba,
    Moe,
    Attention,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Trunk layers (the MTP blocks are not counted).
    pub n_layer: usize,
    /// MTP blocks after the trunk (`blk.{n_layer}.*`), not target layers.
    pub n_mtp: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub kinds: Vec<LayerKind>,
    /// Attention: query heads, KV heads, head width.
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// MoE: experts, experts a token, routed and shared expert widths, the
    /// routed output scale and whether the chosen weights are renormalized.
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub ff_expert: usize,
    pub ff_shared: usize,
    pub expert_scale: f32,
    pub expert_norm: bool,
    /// Mamba-2: heads, head width, B/C groups, state width, conv taps.
    pub ssm_heads: usize,
    pub ssm_head_dim: usize,
    pub ssm_groups: usize,
    pub ssm_state: usize,
    pub ssm_conv: usize,
    pub context_length: usize,
    /// `<|im_end|>`, the end of a turn.
    pub eos: u32,
}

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

    /// The shape from the metadata, every number bounded before it sizes
    /// anything; metadata the graph does not implement is refused.
    pub fn from_metadata(
        meta: &std::collections::BTreeMap<String, Value>,
        vocab: u64,
    ) -> Result<Self> {
        let get = |k: &str| meta.get(k);
        let arch = get("general.architecture").and_then(Value::as_str);
        ensure!(arch == Some(ARCH), "GGUF architecture {arch:?}, expected {ARCH:?}");
        let key = |k: &str| format!("{ARCH}.{k}");
        let int = |k: &str| -> Result<u64> {
            get(k)
                .with_context(|| format!("GGUF metadata {k} missing"))?
                .as_u64()
                .with_context(|| format!("GGUF metadata {k} is not an integer"))
        };
        let u = |k: &str, max: usize| -> Result<usize> {
            let v = int(&key(k))?;
            ensure!(v <= max as u64, "{ARCH}.{k} is {v}, lily takes at most {max}");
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
        // A per-layer array, or one value for every layer.
        let per_layer = |k: &str, n: usize| -> Result<Vec<u64>> {
            match get(&key(k)) {
                Some(Value::Array(v)) => {
                    ensure!(v.len() >= n, "{ARCH}.{k} has {} entries for {n}", v.len());
                    v.iter()
                        .map(|x| {
                            x.as_u64()
                                .with_context(|| format!("{ARCH}.{k} entry {x:?}"))
                        })
                        .collect()
                }
                Some(v) => {
                    let x =
                        v.as_u64().with_context(|| format!("{ARCH}.{k} is {v:?}"))?;
                    Ok(vec![x; n])
                }
                None => bail!("GGUF metadata {ARCH}.{k} missing"),
            }
        };

        let blocks = u("block_count", MAX_LAYERS)?;
        let n_mtp = if get(&key("nextn_predict_layers")).is_some() {
            u("nextn_predict_layers", blocks)?
        } else {
            0
        };
        let n_layer = blocks - n_mtp;
        ensure!(n_layer > 0, "{ARCH}.block_count leaves no trunk layer");
        let kv = per_layer("attention.head_count_kv", blocks)?;
        let ff = per_layer("feed_forward_length", blocks)?;
        let kinds: Vec<LayerKind> = (0..n_layer)
            .map(|il| {
                if kv[il] > 0 {
                    LayerKind::Attention
                } else if ff[il] > 0 {
                    LayerKind::Moe
                } else {
                    LayerKind::Mamba
                }
            })
            .collect();
        let n_head_kv = kv[..n_layer].iter().copied().max().unwrap_or(0) as usize;
        ensure!(
            kv[..n_layer].iter().all(|&x| x == 0 || x as usize == n_head_kv),
            "attention layers with different KV head counts"
        );
        ensure!(vocab <= MAX_VOCAB as u64, "a vocabulary of {vocab} tokens");

        // Semantics the graph does not implement.
        if let Some(v) = get(&key("rope.scaling.type")) {
            ensure!(v.as_str() == Some("none"), "{ARCH}.rope.scaling.type {v:?}");
        }
        if get(&key("expert_gating_func")).is_some() {
            // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID.
            let v = int(&key("expert_gating_func"))?;
            ensure!(v == 2, "{ARCH}.expert_gating_func {v} is not sigmoid");
        }
        for k in ["expert_group_count", "expert_group_used_count"] {
            if get(&key(k)).is_some() {
                let v = u(k, 1 << 16)?;
                ensure!(v <= 1, "{ARCH}.{k} {v}: grouped expert selection");
            }
        }
        if get(&key("moe_latent_size")).is_some() {
            let v = u("moe_latent_size", 1 << 20)?;
            ensure!(v == 0, "{ARCH}.moe_latent_size {v} is not supported");
        }

        let hidden = u("embedding_length", 1 << 16)?;
        let n_head = u("attention.head_count", 1024)?;
        let head_dim = if get(&key("attention.key_length")).is_some() {
            u("attention.key_length", 1024)?
        } else {
            hidden / n_head.max(1)
        };
        if get(&key("attention.value_length")).is_some() {
            let vl = u("attention.value_length", 1024)?;
            ensure!(vl == head_dim, "value_length {vl} != key_length {head_dim}");
        }
        let has_moe = kinds.contains(&LayerKind::Moe);
        let (n_expert, n_expert_used, ff_expert, ff_shared) = if has_moe {
            (
                u("expert_count", 4096)?,
                u("expert_used_count", 64)?,
                u("expert_feed_forward_length", 1 << 16)?,
                if get(&key("expert_shared_feed_forward_length")).is_some() {
                    u("expert_shared_feed_forward_length", 1 << 16)?
                } else {
                    0
                },
            )
        } else {
            (0, 0, 0, 0)
        };
        let expert_scale = if get(&key("expert_weights_scale")).is_some() {
            f("expert_weights_scale")?
        } else {
            1.0
        };
        let expert_norm = match get(&key("expert_weights_norm")) {
            Some(Value::Bool(b)) => *b,
            Some(v) => bail!("{ARCH}.expert_weights_norm is {v:?}"),
            None => false,
        };
        let ssm_inner = u("ssm.inner_size", 1 << 18)?;
        let ssm_heads = u("ssm.time_step_rank", 4096)?;
        let ssm_groups = u("ssm.group_count", 1024)?;
        let ssm_state = u("ssm.state_size", 1024)?;
        let ssm_conv = u("ssm.conv_kernel", 16)?;
        ensure!(
            ssm_heads > 0 && ssm_inner.is_multiple_of(ssm_heads),
            "ssm.inner_size {ssm_inner} over {ssm_heads} heads"
        );
        ensure!(
            ssm_groups > 0 && ssm_heads.is_multiple_of(ssm_groups),
            "{ssm_heads} SSM heads in {ssm_groups} groups"
        );
        ensure!(ssm_conv >= 2, "ssm.conv_kernel {ssm_conv}");
        let ssm_head_dim = ssm_inner / ssm_heads;
        // The recurrent state rides in a Gated DeltaNet slot of
        // `[v_heads, state, state]` (`presets::nemotron_h_spec_from_config`).
        ensure!(
            ssm_state > 0 && ssm_inner.is_multiple_of(ssm_state),
            "ssm.inner_size {ssm_inner} is not a multiple of state_size {ssm_state}"
        );
        let eos = u32::try_from(int("tokenizer.ggml.eos_token_id")?)
            .context("tokenizer.ggml.eos_token_id is not a token id")?;
        let context_length = u("context_length", 1 << 24)?;
        Ok(Self {
            n_layer,
            n_mtp,
            hidden,
            vocab: vocab as usize,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            kinds,
            n_head,
            n_head_kv,
            head_dim,
            n_expert,
            n_expert_used,
            ff_expert,
            ff_shared,
            expert_scale,
            expert_norm,
            ssm_heads,
            ssm_head_dim,
            ssm_groups,
            ssm_state,
            ssm_conv,
            context_length,
            eos,
        })
    }
}

/// The `pixtral` pre-tokenizer split (Mistral's Tekken regex, the
/// `tokenizer.json` of Nemotron 3.5 and llama.cpp's
/// `LLAMA_VOCAB_PRE_TYPE_PIXTRAL`).
pub(crate) const PIXTRAL_SPLIT: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The `tokenizer.json` of the file's vocabulary: byte-level BPE with
/// `ignore_merges` (as NVIDIA's `tokenizer.json` sets it) and no normalizer.
pub fn tokenizer_json(g: &Gguf) -> Result<String> {
    let vocab = Config::from_gguf(g)?.vocab;
    crate::glm53::tokenizer::bpe_json_with_options(
        g,
        "pixtral",
        &[PIXTRAL_SPLIT],
        vocab,
        serde_json::Value::Null,
        true,
        false,
    )
}

/// The file's ChatML template (`enable_thinking`, Qwen3-Coder-style
/// `<tool_call><function=...>` tool calls). lily renders a request without
/// tools as `tools = none`, which the template only defaults to `[]` when
/// undefined (and then measures with `length`), so `none` gets the same
/// default.
pub fn chat_template(g: &Gguf) -> Result<String> {
    const UNDEFINED: &str = "{%- if not tools is defined %}";
    let t = g.str("tokenizer.chat_template")?;
    Ok(t.replace(UNDEFINED, "{%- if tools is not defined or tools is none %}"))
}

/// Turn-ending ids: `<|im_end|>` (the file's eos) and `</s>` when the
/// vocabulary has it (`generation_config.json` lists both).
pub fn stop_ids(g: &Gguf) -> Result<Vec<u32>> {
    let c = Config::from_gguf(g)?;
    let mut ids = vec![c.eos];
    if let Some(Value::Array(toks)) = g.get("tokenizer.ggml.tokens")
        && let Some(id) = toks.iter().position(|t| t.as_str() == Some("</s>"))
        && let Ok(id) = u32::try_from(id)
        && id != c.eos
    {
        ids.push(id);
    }
    Ok(ids)
}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_h.rs"]
mod tests;
