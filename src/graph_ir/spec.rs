//! Versioned declarative `ModelGraphSpec` (`schema_version = 1`).
//!
//! The schema is intentionally compact and self-describing so a local LLM can
//! author, read, and repair it in a single short conversation turn.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Current `ModelGraphSpec` JSON schema version.
pub const SCHEMA_VERSION: u32 = 1;

/// Default `partial_rotary_factor` (full head rotation).
fn default_partial_rotary() -> f32 {
    1.0
}

/// Complete declarative specification for a transformer model checkpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelGraphSpec {
    pub schema_version: u32,
    pub name: String,
    pub arch_family: String,
    pub dims: ModelDims,
    pub rope: RopeSpec,
    pub embeddings: EmbeddingsSpec,
    #[serde(default)]
    pub skip_prefixes: Vec<String>,
    /// Named per-layer op sequences. Tensor paths may include `{layer}` which
    /// is expanded to the 0-based layer index.
    pub layer_templates: BTreeMap<String, Vec<GraphOp>>,
    /// Maps each layer `0..dims.num_layers` to a key in `layer_templates`.
    pub layer_schedule: Vec<String>,
}

/// Core architectural dimensions and defaults shared across layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDims {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub eos_token_ids: Vec<u32>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

/// Rotary position embedding parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RopeSpec {
    pub theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// `false` = NeoX half-split (`[x_0..x_{d/2}, x_{d/2}..x_d]`).
    /// `true` = interleaved pairs (`[x_0, x_1, x_2, x_3, ...]`).
    #[serde(default)]
    pub traditional: bool,
}

/// Input embedding, final norm, and output head bindings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingsSpec {
    /// Embedding weight tensor or MLX projection base.
    pub embed_tokens: String,
    /// Final RMSNorm weight tensor name.
    pub final_norm: String,
    /// `true` for `(1 + w)` zero-centered gains (Gemma / Qwen3.5+ style).
    #[serde(default)]
    pub final_norm_zero_centered: bool,
    /// Output projection weight (`None` when `dims.tie_word_embeddings` is true).
    #[serde(default)]
    pub lm_head: Option<String>,
    /// Optional final logit multiplier applied before `logit_softcap`.
    #[serde(default)]
    pub logit_scale: Option<f32>,
    /// Optional final logit softcap: `c * tanh(x / c)`.
    #[serde(default)]
    pub logit_softcap: Option<f32>,
    /// Optional multiplier applied to token embeddings immediately after lookup
    /// (Gemma 4: `sqrt(hidden_size)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_scale: Option<f32>,
    /// Optional unweighted RMSNorm epsilon applied immediately after embedding
    /// lookup (and optional `embed_scale`), used by Muse Glimmer (`1e-5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_norm_eps: Option<f32>,
}

/// One typed compute operation inside a layer template.
///
/// The initial residual stream activation entering every layer is named `"x"`.
/// The final op (or last op writing `"x"`) supplies the residual stream to the
/// next layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum GraphOp {
    RmsNorm {
        input: String,
        output: String,
        weight: String,
        eps: f32,
        #[serde(default)]
        zero_centered: bool,
    },
    /// Linear projection `output = input @ W^T (+ bias)`. Auto-resolves MLX
    /// affine `{w.weight, w.scales, w.biases}` (4/6/8-bit) or raw BF16.
    Linear {
        input: String,
        output: String,
        weight: String,
        #[serde(default)]
        bias: Option<String>,
        out_features: usize,
        in_features: usize,
    },
    /// Emitted by [`crate::graph_ir::optimize`] when fusing compatible
    /// [`GraphOp::Linear`] projections sharing the same input and storage.
    FusedLinear {
        input: String,
        /// `(output_activation_name, out_features)` segments in row order.
        outputs: Vec<(String, usize)>,
        /// Weight bases corresponding to `outputs` in row order.
        weights: Vec<String>,
        in_features: usize,
    },
    /// Applies rotary position embeddings in-place to `q` (and `k` when non-empty).
    Rope {
        q: String,
        k: String,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        #[serde(default = "default_partial_rotary")]
        partial_rotary_factor: f32,
        /// Optional per-layer override of `spec.rope.theta` (e.g. Gemma 4 SWA
        /// `10_000` vs global `1_000_000`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        theta: Option<f32>,
        /// Optional proportional RoPE frequency divisor tensor name (Gemma 4
        /// `rope_freqs.weight`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        freqs_weight: Option<String>,
    },
    /// Applies per-head RMSNorm in-place to `q`, optionally `k` (when `k` and
    /// `k_weight` are non-empty), and optionally weightless per-head RMSNorm to
    /// `v` (Gemma 4 KV-owning layers).
    QkNorm {
        q: String,
        k: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        v: Option<String>,
        q_weight: String,
        k_weight: String,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        #[serde(default)]
        zero_centered: bool,
    },
    /// Splits per-head interleaved `[Q | gate]` (`[m, 2 * num_q_heads * head_dim]`)
    /// into separate `q` and `gate` activations (`[m, num_q_heads * head_dim]` each),
    /// as used by Qwen3.5/3.6 gated attention.
    SplitQGate {
        input: String,
        q: String,
        gate: String,
        num_q_heads: usize,
        head_dim: usize,
    },
    GqaAttention {
        q: String,
        k: String,
        v: String,
        output: String,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        #[serde(default)]
        scale: Option<f32>,
        #[serde(default)]
        sliding_window: Option<usize>,
        #[serde(default)]
        logit_softcap: Option<f32>,
        /// Optional output gate activation (`out = out * sigmoid(gate)`), used
        /// by gated attention models such as Muse Glimmer.
        #[serde(default)]
        gate: Option<String>,
        /// Optional earlier layer index whose KV cache this layer reuses
        /// (Gemma 4 `shared_kv_layers`).
        #[serde(default)]
        kv_source_layer: Option<usize>,
    },
    SiluMul {
        gate: String,
        up: String,
        output: String,
    },
    GeluMul {
        gate: String,
        up: String,
        output: String,
    },
    /// Elementwise `output = input * sigmoid(gate)`.
    SigmoidMul {
        input: String,
        gate: String,
        output: String,
    },
    /// Squared ReLU (`relu(x)^2`), optionally followed by symmetric tanh
    /// clamping `scale * tanh(v / scale)` (Mistral 5 Nano dense FFN).
    SquaredRelu {
        input: String,
        output: String,
        #[serde(default)]
        tanh_clamp_scale: Option<f32>,
    },
    /// Gated DeltaNet recurrent linear-attention block (Qwen3.5/3.6 hybrid
    /// GGUF layers). Owns one `[v_heads, head_dim, head_dim]` FP32 recurrent
    /// state and one causal depthwise conv window per layer instance.
    GdnBlock {
        input: String,
        output: String,
        qkv_weight: String,
        gate_weight: String,
        alpha_weight: String,
        beta_weight: String,
        out_weight: String,
        conv_weight: String,
        ssm_a: String,
        dt_bias: String,
        norm_weight: String,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        conv_kernel: usize,
        eps: f32,
        /// True when `ssm_a` already stores `-exp(A_log)` (llama.cpp GGUF), false
        /// when it stores `A_log` (HuggingFace / MLX).
        #[serde(default)]
        ssm_a_is_neg_exp: bool,
        /// True when GDN value head `h` reads key head `h % k_heads` (llama.cpp GGUF
        /// tiled order), false when it reads `h / (v_heads / k_heads)` (HF / MLX).
        #[serde(default)]
        tiled_key_heads: bool,
    },
    Add {
        a: String,
        b: String,
        output: String,
    },
    Scale {
        input: String,
        output: String,
        factor: f32,
        /// Optional per-layer scalar tensor multiplier (e.g. Gemma 4
        /// `blk.{layer}.layer_output_scale.weight`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight: Option<String>,
    },
    MoeBlock {
        input: String,
        output: String,
        router_weight: String,
        gate_weight: String,
        up_weight: String,
        /// Optional fused 3D `[num_experts, 2 * inter, h]` (ggml
        /// `[h, 2 * inter, num_experts]`) gate+up tensor used when
        /// `gate_weight` and `up_weight` are empty (e.g. Gemma 4
        /// `blk.{layer}.ffn_gate_up_exps`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_up_weight: Option<String>,
        down_weight: String,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        #[serde(default)]
        norm_topk_prob: bool,
        /// When `true`, apply GeGLU inside routed experts (Gemma 4); `false`
        /// selects SiLU (default).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        gelu: bool,
        /// Optional router input scale tensor (Gemma 4
        /// `blk.{layer}.ffn_gate_inp.scale`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        router_scale_weight: Option<String>,
        /// Optional per-expert down-projection scale tensor (Gemma 4
        /// `blk.{layer}.ffn_down_exps.scale`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expert_scale_weight: Option<String>,
        #[serde(default)]
        shared_gate_weight: Option<String>,
        #[serde(default)]
        shared_up_weight: Option<String>,
        #[serde(default)]
        shared_down_weight: Option<String>,
        #[serde(default)]
        shared_expert_gate: Option<String>,
    },
}

/// Expands `{layer}` placeholders inside a tensor template string.
pub fn expand_layer_template(template: &str, layer: usize) -> String {
    template.replace("{layer}", &layer.to_string())
}

/// Strips a trailing `.weight`, `.scales`, or `.biases` suffix so specs can
/// refer to a linear projection either by base path (`...q_proj`) or by tensor
/// name (`...q_proj.weight`).
pub fn strip_weight_suffix(name: &str) -> &str {
    name.strip_suffix(".weight")
        .or_else(|| name.strip_suffix(".scales"))
        .or_else(|| name.strip_suffix(".biases"))
        .unwrap_or(name)
}

/// Compact canonical Llama-style dense transformer example used in tests and
/// as a few-shot prompt for [`crate::graph_ir::wire`].
pub fn example_llama_spec() -> ModelGraphSpec {
    let h = 256;
    let inter = 512;
    let nq = 4;
    let nkv = 2;
    let hd = 64;
    let eps = 1e-5;
    let num_layers = 2;
    let ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "model.layers.{layer}.input_layernorm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "q".into(),
            weight: "model.layers.{layer}.self_attn.q_proj".into(),
            bias: None,
            out_features: nq * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "k".into(),
            weight: "model.layers.{layer}.self_attn.k_proj".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "v".into(),
            weight: "model.layers.{layer}.self_attn.v_proj".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::Rope {
            q: "q".into(),
            k: "k".into(),
            head_dim: hd,
            num_q_heads: nq,
            num_kv_heads: nkv,
            partial_rotary_factor: 1.0,
            theta: None,
            freqs_weight: None,
        },
        GraphOp::GqaAttention {
            q: "q".into(),
            k: "k".into(),
            v: "v".into(),
            output: "attn".into(),
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            scale: None,
            sliding_window: None,
            logit_softcap: None,
            gate: None,
            kv_source_layer: None,
        },
        GraphOp::Linear {
            input: "attn".into(),
            output: "o".into(),
            weight: "model.layers.{layer}.self_attn.o_proj".into(),
            bias: None,
            out_features: h,
            in_features: nq * hd,
        },
        GraphOp::Add { a: "x".into(), b: "o".into(), output: "x".into() },
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "model.layers.{layer}.post_attention_layernorm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "gate".into(),
            weight: "model.layers.{layer}.mlp.gate_proj".into(),
            bias: None,
            out_features: inter,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "up".into(),
            weight: "model.layers.{layer}.mlp.up_proj".into(),
            bias: None,
            out_features: inter,
            in_features: h,
        },
        GraphOp::SiluMul { gate: "gate".into(), up: "up".into(), output: "act".into() },
        GraphOp::Linear {
            input: "act".into(),
            output: "mlp_out".into(),
            weight: "model.layers.{layer}.mlp.down_proj".into(),
            bias: None,
            out_features: h,
            in_features: inter,
        },
        GraphOp::Add { a: "x".into(), b: "mlp_out".into(), output: "x".into() },
    ];
    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("dense".into(), ops);
    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "example-llama".into(),
        arch_family: "llama".into(),
        dims: ModelDims {
            vocab_size: 1024,
            hidden_size: h,
            num_layers,
            num_attention_heads: nq,
            num_key_value_heads: nkv,
            head_dim: hd,
            intermediate_size: inter,
            rms_norm_eps: eps,
            max_position_embeddings: 2048,
            eos_token_ids: vec![2],
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: 500_000.0,
            partial_rotary_factor: 1.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "model.embed_tokens".into(),
            final_norm: "model.norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("lm_head".into()),
            logit_scale: None,
            logit_softcap: None,
            embed_scale: None,
            embed_norm_eps: None,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule: vec!["dense".into(); num_layers],
    }
}

/// Compact canonical Qwen-style sparse-MoE example with QK-norm used in tests
/// and as a few-shot prompt for [`crate::graph_ir::wire`].
pub fn example_qwen_moe_spec() -> ModelGraphSpec {
    let h = 256;
    let inter = 128;
    let nq = 4;
    let nkv = 2;
    let hd = 64;
    let eps = 1e-6;
    let num_layers = 2;
    let ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "model.layers.{layer}.input_layernorm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "q".into(),
            weight: "model.layers.{layer}.self_attn.q_proj".into(),
            bias: None,
            out_features: nq * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "k".into(),
            weight: "model.layers.{layer}.self_attn.k_proj".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "v".into(),
            weight: "model.layers.{layer}.self_attn.v_proj".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::QkNorm {
            q: "q".into(),
            k: "k".into(),
            v: None,
            q_weight: "model.layers.{layer}.self_attn.q_norm.weight".into(),
            k_weight: "model.layers.{layer}.self_attn.k_norm.weight".into(),
            head_dim: hd,
            num_q_heads: nq,
            num_kv_heads: nkv,
            eps,
            zero_centered: false,
        },
        GraphOp::Rope {
            q: "q".into(),
            k: "k".into(),
            head_dim: hd,
            num_q_heads: nq,
            num_kv_heads: nkv,
            partial_rotary_factor: 1.0,
            theta: None,
            freqs_weight: None,
        },
        GraphOp::GqaAttention {
            q: "q".into(),
            k: "k".into(),
            v: "v".into(),
            output: "attn".into(),
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            scale: None,
            sliding_window: None,
            logit_softcap: None,
            gate: None,
            kv_source_layer: None,
        },
        GraphOp::Linear {
            input: "attn".into(),
            output: "o".into(),
            weight: "model.layers.{layer}.self_attn.o_proj".into(),
            bias: None,
            out_features: h,
            in_features: nq * hd,
        },
        GraphOp::Add { a: "x".into(), b: "o".into(), output: "x".into() },
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "model.layers.{layer}.post_attention_layernorm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::MoeBlock {
            input: "h".into(),
            output: "moe_out".into(),
            router_weight: "model.layers.{layer}.mlp.gate".into(),
            gate_weight: "model.layers.{layer}.mlp.switch_mlp.gate_proj".into(),
            up_weight: "model.layers.{layer}.mlp.switch_mlp.up_proj".into(),
            gate_up_weight: None,
            down_weight: "model.layers.{layer}.mlp.switch_mlp.down_proj".into(),
            num_experts: 8,
            top_k: 2,
            intermediate_size: inter,
            norm_topk_prob: true,
            gelu: false,
            router_scale_weight: None,
            expert_scale_weight: None,
            shared_gate_weight: None,
            shared_up_weight: None,
            shared_down_weight: None,
            shared_expert_gate: None,
        },
        GraphOp::Add { a: "x".into(), b: "moe_out".into(), output: "x".into() },
    ];
    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("moe".into(), ops);
    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "example-qwen-moe".into(),
        arch_family: "qwen_moe".into(),
        dims: ModelDims {
            vocab_size: 1024,
            hidden_size: h,
            num_layers,
            num_attention_heads: nq,
            num_key_value_heads: nkv,
            head_dim: hd,
            intermediate_size: inter,
            rms_norm_eps: eps,
            max_position_embeddings: 2048,
            eos_token_ids: vec![151645],
            tie_word_embeddings: true,
        },
        rope: RopeSpec {
            theta: 1_000_000.0,
            partial_rotary_factor: 1.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "model.embed_tokens".into(),
            final_norm: "model.norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: None,
            logit_scale: None,
            logit_softcap: None,
            embed_scale: None,
            embed_norm_eps: None,
        },
        skip_prefixes: vec!["vision_tower.".into(), "mtp.".into()],
        layer_templates,
        layer_schedule: vec!["moe".into(); num_layers],
    }
}
