//! GLM 5.3 Flash's shape, read from the GGUF metadata (`glm5-next.*`) and
//! checked against the numbers the kernels are written for (ds4's
//! `DS4_SHAPE_GLM53` and `config_validate_glm53_model`).

use anyhow::{Context, Result, ensure};

use crate::gguf::{Gguf, Value};

/// The GGUF architecture name.
pub const ARCH: &str = "glm5-next";

/// What a trunk layer's attention is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Kimi delta attention (linear, recurrent state per head).
    Kda,
    /// DeepSeek sparse attention: MLA latent cache plus the pooled indexer.
    Dsa,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Trunk layers plus the MTP block.
    pub n_layer: usize,
    pub n_trunk: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub ff_dense: usize,
    pub ff_expert: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_leading_dense: usize,
    pub expert_weight_scale: f32,
    pub swiglu_limit: f32,
    pub rms_eps: f32,
    pub n_head: usize,
    /// Per-head query/key width of the absorbed attention (no RoPE part).
    pub key_dim: usize,
    pub value_dim: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_pool: usize,
    pub kda_heads: usize,
    pub kda_dim: usize,
    pub kda_conv: usize,
    pub kda_gate_lower_bound: f32,
    pub n_hc: usize,
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub context_length: usize,
    /// Per layer (MTP block included).
    pub kinds: Vec<LayerKind>,
    pub bos: u32,
    pub eos: u32,
    pub eot: u32,
    pub eom: u32,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture()?;
        ensure!(arch == ARCH, "GGUF architecture {arch:?}, expected {ARCH:?}");
        let u = |k: &str| -> Result<usize> {
            let v = g.u64(&format!("{ARCH}.{k}"))?;
            usize::try_from(v).with_context(|| format!("{ARCH}.{k} {v}"))
        };
        let f = |k: &str| g.f32(&format!("{ARCH}.{k}"));
        let n_layer = u("block_count")?;
        let n_trunk = u("trunk_block_count")?;
        ensure!(
            n_trunk <= n_layer,
            "trunk_block_count {n_trunk} exceeds block_count {n_layer}"
        );
        ensure!(
            u("nextn_predict_layers")? == n_layer - n_trunk,
            "nextn_predict_layers does not match block counts"
        );
        let kinds = match g.get(&format!("{ARCH}.layer_types")) {
            Some(Value::Array(v)) => v
                .iter()
                .map(|t| match t.as_u64() {
                    Some(0) => Ok(LayerKind::Kda),
                    Some(1) => Ok(LayerKind::Dsa),
                    other => anyhow::bail!("layer type {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => anyhow::bail!("{ARCH}.layer_types missing"),
        };
        // Checked before narrowing; validate() then checks the vocabulary.
        let tok = |k: &str| -> Result<u32> {
            let v = g.u64(&format!("tokenizer.ggml.{k}"))?;
            u32::try_from(v).with_context(|| format!("{k} {v} is not a token id"))
        };
        let c = Self {
            n_layer,
            n_trunk,
            hidden: u("embedding_length")?,
            vocab: u("vocab_size")?,
            ff_dense: u("feed_forward_length")?,
            ff_expert: u("expert_feed_forward_length")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_leading_dense: u("leading_dense_block_count")?,
            expert_weight_scale: f("expert_weights_scale")?,
            swiglu_limit: f("swiglu_limit")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            n_head: u("attention.head_count")?,
            key_dim: u("attention.key_length")?,
            value_dim: u("attention.value_length")?,
            q_lora: u("attention.q_lora_rank")?,
            kv_lora: u("attention.kv_lora_rank")?,
            indexer_heads: u("attention.indexer.head_count")?,
            indexer_dim: u("attention.indexer.key_length")?,
            indexer_top_k: u("attention.indexer.top_k")?,
            indexer_pool: u("attention.indexer.pool_size")?,
            kda_heads: u("linear_attention.head_count")?,
            kda_dim: u("linear_attention.head_dimension")?,
            kda_conv: u("linear_attention.conv_kernel")?,
            kda_gate_lower_bound: f("linear_attention.gate_lower_bound")?,
            n_hc: u("hyper_connection.count")?,
            sinkhorn_iters: u("hyper_connection.sinkhorn_iterations")?,
            hc_eps: f("hyper_connection.epsilon")?,
            context_length: u("context_length")?,
            kinds,
            bos: tok("bos_token_id")?,
            eos: tok("eos_token_id")?,
            eot: tok("eot_token_id")?,
            eom: tok("eom_token_id")?,
        };
        c.validate()?;
        Ok(c)
    }

    /// Parses GLM 5.3 Flash's shape from a HuggingFace / oMLX `config.json`
    /// (`model_type: "glm5_next"`, reading dimensions from `text_config` when
    /// present or from the top level) and validates it against the kernel
    /// dimensions.
    pub fn from_config_json(val: &serde_json::Value) -> Result<Self> {
        let c = Self::from_config_json_unchecked(val)?;
        c.validate()?;
        Ok(c)
    }

    /// Parses `config.json` without enforcing the full-model dimensions (used
    /// by small synthetic loader tests).
    pub(crate) fn from_config_json_unchecked(val: &serde_json::Value) -> Result<Self> {
        let tc = val.get("text_config").unwrap_or(val);
        let model_type = tc
            .get("model_type")
            .or_else(|| val.get("model_type"))
            .and_then(|v| v.as_str())
            .context("config.json missing model_type")?;
        ensure!(
            model_type == "glm5_next",
            "config.json model_type is {model_type:?}, expected \"glm5_next\""
        );
        let u = |k: &str| -> Result<usize> {
            let v = tc
                .get(k)
                .or_else(|| val.get(k))
                .and_then(|v| v.as_u64())
                .with_context(|| format!("config.json missing integer {k}"))?;
            usize::try_from(v).with_context(|| format!("{k} {v}"))
        };
        let u_opt = |keys: &[&str], default: usize| -> Result<usize> {
            for k in keys {
                if let Some(v) = tc.get(*k).or_else(|| val.get(*k)) {
                    let n = v.as_u64().with_context(|| {
                        format!("config.json {k} is not an integer")
                    })?;
                    return usize::try_from(n).with_context(|| format!("{k} {n}"));
                }
            }
            Ok(default)
        };
        let f_opt = |keys: &[&str], default: f32| -> Result<f32> {
            for k in keys {
                if let Some(v) = tc.get(*k).or_else(|| val.get(*k)) {
                    let x = v
                        .as_f64()
                        .with_context(|| format!("config.json {k} is not a number"))?;
                    return Ok(x as f32);
                }
            }
            Ok(default)
        };
        let n_trunk = u("num_hidden_layers")?;
        let nextn = u_opt(&["num_nextn_predict_layers", "mtp_layers"], 1)?;
        let n_layer = n_trunk.checked_add(nextn).context("layer count overflow")?;
        let mut kinds = match tc.get("layer_types").or_else(|| val.get("layer_types")) {
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .map(|t| match t.as_str() {
                    Some("linear_attention") | Some("kda") => Ok(LayerKind::Kda),
                    Some("deepseek_sparse_attention")
                    | Some("full_attention")
                    | Some("dsa") => Ok(LayerKind::Dsa),
                    other => {
                        anyhow::bail!("unsupported glm5_next layer_type {other:?}")
                    }
                })
                .collect::<Result<Vec<_>>>()?,
            Some(_) => anyhow::bail!("config.json layer_types must be an array"),
            None => (0..n_layer)
                .map(|il| {
                    if il < n_trunk && il % 4 != 3 {
                        LayerKind::Kda
                    } else {
                        LayerKind::Dsa
                    }
                })
                .collect(),
        };
        if kinds.len() == n_trunk && nextn > 0 {
            kinds.resize(n_layer, LayerKind::Dsa);
        }
        let key_dim = match tc.get("key_dim").or_else(|| val.get("key_dim")) {
            Some(v) => v.as_u64().context("key_dim is not an integer")? as usize,
            None => {
                let nope = u_opt(&["qk_nope_head_dim"], 0)?;
                let rope = u_opt(&["qk_rope_head_dim"], 0)?;
                if nope + rope > 0 {
                    nope + rope
                } else {
                    u_opt(&["qk_head_dim", "head_dim"], 256)?
                }
            }
        };
        let value_dim = u_opt(&["v_head_dim", "value_dim", "head_dim"], 256)?;
        let n_head = u("num_attention_heads")?;
        let kda_heads = u_opt(&["linear_num_heads", "kda_num_heads"], n_head)?;
        let kda_dim =
            u_opt(&["linear_head_dim", "linear_key_head_dim", "kda_head_dim"], 128)?;
        let kda_conv = u_opt(
            &["linear_conv_kernel_dim", "conv_kernel_size", "kda_conv_kernel"],
            4,
        )?;
        let parse_eos = |v: &serde_json::Value| -> Result<(u32, u32, u32)> {
            match v {
                serde_json::Value::Number(n) => {
                    let id = u32::try_from(
                        n.as_u64().context("eos_token_id must be unsigned")?,
                    )
                    .context("eos_token_id out of u32 range")?;
                    Ok((id, 154827, 154829))
                }
                serde_json::Value::Array(arr) if !arr.is_empty() => {
                    let id = |i: usize, fallback: u32| -> Result<u32> {
                        match arr.get(i) {
                            Some(x) => u32::try_from(
                                x.as_u64().context("eos_token_id entry must be u64")?,
                            )
                            .context("eos_token_id entry out of u32 range"),
                            None => Ok(fallback),
                        }
                    };
                    let eos = id(0, 154820)?;
                    let eot = id(1, eos)?;
                    let eom = id(2, eot)?;
                    Ok((eos, eot, eom))
                }
                other => anyhow::bail!("invalid eos_token_id {other:?}"),
            }
        };
        let (eos, eot, eom) =
            match tc.get("eos_token_id").or_else(|| val.get("eos_token_id")) {
                Some(v) => parse_eos(v)?,
                None => (154820, 154827, 154829),
            };
        let bos = u_opt(&["bos_token_id"], 154822)?;
        let bos = u32::try_from(bos).context("bos_token_id out of u32 range")?;
        Ok(Self {
            n_layer,
            n_trunk,
            hidden: u("hidden_size")?,
            vocab: u("vocab_size")?,
            ff_dense: u("intermediate_size")?,
            ff_expert: u("moe_intermediate_size")?,
            n_expert: u("n_routed_experts")?,
            n_expert_used: u("num_experts_per_tok")?,
            n_leading_dense: u_opt(&["first_k_dense_replace"], 3)?,
            expert_weight_scale: f_opt(&["routed_scaling_factor"], 2.5)?,
            swiglu_limit: f_opt(&["swiglu_limit", "swiglu_clamp_exp"], 10.0)?,
            rms_eps: f_opt(&["rms_norm_eps"], 1e-5)?,
            n_head,
            key_dim,
            value_dim,
            q_lora: u("q_lora_rank")?,
            kv_lora: u("kv_lora_rank")?,
            indexer_heads: u_opt(&["index_n_heads"], 32)?,
            indexer_dim: u_opt(&["index_head_dim"], 128)?,
            indexer_top_k: u_opt(&["index_topk"], 2048)?,
            indexer_pool: u_opt(&["index_kpool"], 4)?,
            kda_heads,
            kda_dim,
            kda_conv,
            kda_gate_lower_bound: f_opt(
                &["kda_gate_lower_bound", "gate_lower_bound"],
                -5.0,
            )?,
            n_hc: u_opt(&["hc_mult"], 4)?,
            sinkhorn_iters: u_opt(&["hc_sinkhorn_iters"], 20)?,
            hc_eps: f_opt(&["hc_eps"], 1e-6)?,
            context_length: u_opt(&["max_position_embeddings"], 1 << 20)?,
            kinds,
            bos,
            eos,
            eot,
            eom,
        })
    }

    /// GLM 5.3 Flash's shape as the published GGUF declares it (tests build
    /// small variants from it).
    pub fn glm53_flash() -> Self {
        Self {
            n_layer: 46,
            n_trunk: 45,
            hidden: 4096,
            vocab: 154880,
            ff_dense: 12288,
            ff_expert: 2048,
            n_expert: 288,
            n_expert_used: 8,
            n_leading_dense: 3,
            expert_weight_scale: 2.5,
            swiglu_limit: 10.0,
            rms_eps: 1e-5,
            n_head: 64,
            key_dim: 256,
            value_dim: 256,
            q_lora: 1536,
            kv_lora: 512,
            indexer_heads: 32,
            indexer_dim: 128,
            indexer_top_k: 2048,
            indexer_pool: 4,
            kda_heads: 64,
            kda_dim: 128,
            kda_conv: 4,
            kda_gate_lower_bound: -5.0,
            n_hc: 4,
            sinkhorn_iters: 20,
            hc_eps: 1e-6,
            context_length: 1 << 20,
            kinds: (0..46)
                .map(|il| {
                    if il < 45 && il % 4 != 3 { LayerKind::Kda } else { LayerKind::Dsa }
                })
                .collect(),
            bos: 154822,
            eos: 154820,
            eot: 154827,
            eom: 154829,
        }
    }

    /// The shape GLM 5.3 Flash has; the kernels assume these numbers.
    pub fn validate(&self) -> Result<()> {
        let want: [(&str, usize, usize); 22] = [
            ("block_count", self.n_layer, 46),
            ("trunk_block_count", self.n_trunk, 45),
            ("embedding_length", self.hidden, 4096),
            ("vocab_size", self.vocab, 154880),
            ("feed_forward_length", self.ff_dense, 12288),
            ("expert_feed_forward_length", self.ff_expert, 2048),
            ("expert_count", self.n_expert, 288),
            ("expert_used_count", self.n_expert_used, 8),
            ("leading_dense_block_count", self.n_leading_dense, 3),
            ("attention.head_count", self.n_head, 64),
            ("attention.key_length", self.key_dim, 256),
            ("attention.value_length", self.value_dim, 256),
            ("attention.q_lora_rank", self.q_lora, 1536),
            ("attention.kv_lora_rank", self.kv_lora, 512),
            ("attention.indexer.head_count", self.indexer_heads, 32),
            ("attention.indexer.key_length", self.indexer_dim, 128),
            ("attention.indexer.top_k", self.indexer_top_k, 2048),
            ("attention.indexer.pool_size", self.indexer_pool, 4),
            ("linear_attention.head_count", self.kda_heads, 64),
            ("linear_attention.head_dimension", self.kda_dim, 128),
            ("linear_attention.conv_kernel", self.kda_conv, 4),
            ("hyper_connection.count", self.n_hc, 4),
        ];
        for (name, got, expected) in want {
            ensure!(
                got == expected,
                "GLM 5.3 Flash {name} is {got}, lily's kernels need {expected}"
            );
        }
        ensure!(
            self.kinds.len() == self.n_layer,
            "layer_types has {} entries",
            self.kinds.len()
        );
        for (il, kind) in self.kinds.iter().enumerate() {
            let expected = if il < self.n_trunk && il % 4 != 3 {
                LayerKind::Kda
            } else {
                LayerKind::Dsa
            };
            ensure!(*kind == expected, "layer {il} is {kind:?}, expected {expected:?}");
        }
        ensure!(
            self.sinkhorn_iters >= 1,
            "Sinkhorn iterations {}",
            self.sinkhorn_iters
        );
        for (name, id) in
            [("bos", self.bos), ("eos", self.eos), ("eot", self.eot), ("eom", self.eom)]
        {
            ensure!(
                (id as usize) < self.vocab,
                "{name} token {id} is outside the vocabulary of {}",
                self.vocab
            );
        }
        ensure!(self.rms_eps > 0.0 && self.hc_eps > 0.0, "epsilons must be positive");
        Ok(())
    }

    /// Tokens the indexer selects at most: `top_k` plus an incomplete pool.
    pub fn indexer_selected_limit(&self) -> usize {
        self.indexer_top_k + self.indexer_pool - 1
    }

    pub fn kda_projection(&self) -> usize {
        self.kda_heads * self.kda_dim
    }

    pub fn hc_dim(&self) -> usize {
        self.n_hc * self.hidden
    }

    /// `pre[n_hc]`, `post[n_hc]`, `comb[n_hc * n_hc]`.
    pub fn hc_mix(&self) -> usize {
        self.n_hc * (self.n_hc + 2)
    }

    /// The MTP block's layer index.
    pub fn mtp_layer(&self) -> usize {
        self.n_trunk
    }

    pub fn is_moe(&self, il: usize) -> bool {
        il >= self.n_leading_dense
    }
}

#[cfg(test)]
#[path = "../../tests/unit/glm53/config.rs"]
mod tests;
