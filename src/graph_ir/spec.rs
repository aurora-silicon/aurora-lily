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

/// Residual stream topology shared across the layers of a model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StreamTopology {
    /// Standard single residual stream (`[m, hidden_size]`).
    #[default]
    SingleStream,
    /// Multi-stream hyper-connection residual state (Qwen4, GLM 5.3, DeepSeek 4).
    HyperConnect { streams: usize },
    /// Wide residual streams with optional FP32 accumulation for stream 0 (Mistral 5).
    WideResidual { streams: usize, fp32_block0: bool },
    /// Looped block attention-residual topology (Inkling 2).
    LoopAttnRes { num_blocks: usize, visit_schedule: Vec<usize> },
}

impl StreamTopology {
    /// Returns `true` when the topology is the default single residual stream.
    pub fn is_single(&self) -> bool {
        matches!(self, Self::SingleStream)
    }
}

/// Sub-operation performed by [`GraphOp::HyperConnect`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HcOpKind {
    /// Reads and collapses multi-stream state into one `[m, hidden_size]` input.
    Read,
    /// Injects a sub-block output back into the multi-stream residual state.
    Inject,
    /// Applies learned post-block mixing across residual streams.
    PostMix,
    /// Prepares the multi-stream residual input for the second sub-block (e.g. FFN).
    Pre2,
    /// Collapses the final multi-stream residual state to `[m, hidden_size]`.
    OutCollapse,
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
    /// Residual stream topology across layers. Omitted when single-stream so
    /// existing `schema_version = 1` specs preserve their serialized hash.
    #[serde(default, skip_serializing_if = "StreamTopology::is_single")]
    pub stream_topology: StreamTopology,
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
    /// Round the final logits to bfloat16 (round to nearest even) before
    /// sampling, so a greedy draw takes the lowest id among logits equal in
    /// bfloat16: NeMo-Speech.cpp's `greedy_pick` for Nemotron Transcribe,
    /// whose transcripts follow the BF16 reference model.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub logits_bf16: bool,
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
        /// When `true`, apply learned relative-position bias (Inkling 2).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        rel_pos: bool,
        /// When `true`, include a learned zero-value attention sink (Inkling 2).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        zero_sink: bool,
        /// Optional per-head L2 norm clip threshold applied to Q/K (Inkling 2).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        l2_clip: Option<f32>,
        /// When `true`, apply log-scale temperature scaling on global layers (Inkling 2).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        log_tau: bool,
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
        /// When `true`, apply Sigmoid to the GDN output gate (Qwen4
        /// `GateAct::Sigmoid`); `false` selects SiLU (default).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        gate_sigmoid: bool,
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
        /// When `true`, apply SITU activation inside routed experts (Inkling 2).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        situ: bool,
        /// When `true`, run routed MoE as a concurrent shortcut branch alongside
        /// the dense/shared FFN (Mistral 5).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        concurrent_shortcut: bool,
        /// Optional multiplier applied to routed expert outputs.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        routed_scaling_factor: Option<f32>,
        /// When `true`, routed and shared experts are ungated MLPs
        /// `down(relu(up(x))^2)` (Nemotron-H); `gate_weight` and
        /// `shared_gate_weight` are then empty / `None`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        relu2: bool,
        /// When `true`, the router scores experts with `sigmoid(logit)`, picks
        /// the top-k of `sigmoid(logit) + router_bias` and weights the chosen
        /// experts by their unbiased sigmoid scores (DeepSeek-V3 style, as in
        /// Nemotron-H); `false` selects softmax routing.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        sigmoid_router: bool,
        /// Optional `[num_experts]` expert-selection correction bias for
        /// `sigmoid_router` (`blk.{layer}.exp_probs_b.bias`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        router_bias: Option<String>,
    },
    /// Multi-stream hyper-connection or wide-residual operation (Qwen4, GLM 5.3,
    /// DeepSeek 4, and Mistral 5).
    HyperConnect {
        kind: HcOpKind,
        input: String,
        output: String,
        streams: usize,
        /// Mixing or projection weights (e.g. `hc_attn_fn`, `hc_attn_down`,
        /// or `reader.read_logit`).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        weights: Vec<String>,
        /// Optional RMSNorm weight applied as part of the read/collapse stage.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        norm_weight: Option<String>,
        /// Optional low-rank bottleneck width (Qwen4 `hc_lowrank`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        low_rank: Option<usize>,
        /// Optional Sinkhorn-Knopp iterations (GLM 5.3 / DeepSeek 4).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sinkhorn_iters: Option<usize>,
        /// Optional hyper-connection normalization epsilon.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        eps: Option<f32>,
        /// `true` for `(1 + w)` zero-centered norm weights.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        zero_centered: bool,
        /// Optional per-stream retention/discount logit tensor (Mistral 5).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        retention_weight: Option<String>,
    },
    /// Multi-head Latent Attention with optional compressed KV ring and sparse
    /// indexer (covering both GLM 5.3 Flash and DeepSeek V4 Flash).
    MlaAttention {
        input: String,
        output: String,
        q_a_weight: String,
        q_a_norm_weight: String,
        q_b_weight: String,
        /// Compressed KV projection (`attn_kv_a_mqa` on GLM 5.3, `attn_kv` on DeepSeek 4).
        kv_weight: String,
        kv_norm_weight: String,
        /// Optional absorbed key projection (`attn_k_b`, GLM 5.3).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        k_b_weight: Option<String>,
        /// Optional absorbed value projection (`attn_v_b`, GLM 5.3).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        v_b_weight: Option<String>,
        /// Output projection (`attn_output` on GLM 5.3, `attn_output_b` on DeepSeek 4).
        out_weight: String,
        /// Optional grouped low-rank output projection (`attn_output_a`, DeepSeek 4).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_a_weight: Option<String>,
        /// Optional learned attention sink weights (`attn_sinks`, DeepSeek 4).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sinks_weight: Option<String>,
        /// Optional sparse indexer weights keyed by logical role.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        indexer_weights: BTreeMap<String, String>,
        /// Optional KV compressor weights keyed by logical role (DeepSeek 4).
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        compressor_weights: BTreeMap<String, String>,
        num_q_heads: usize,
        key_dim: usize,
        value_dim: usize,
        q_lora_rank: usize,
        kv_lora_rank: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        o_lora_rank: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        o_groups: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sliding_window: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        compress_ratio: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        indexer_heads: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        indexer_dim: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        indexer_top_k: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        indexer_pool: Option<usize>,
        #[serde(default)]
        eps: f32,
    },
    /// Kimi Delta Attention recurrent linear-attention block (GLM 5.3 Flash).
    KdaBlock {
        input: String,
        output: String,
        q_weight: String,
        k_weight: String,
        v_weight: String,
        f_a_weight: String,
        f_b_weight: String,
        beta_weight: String,
        g_a_weight: String,
        g_b_weight: String,
        out_weight: String,
        q_conv_weight: String,
        k_conv_weight: String,
        v_conv_weight: String,
        a_log_weight: String,
        dt_bias_weight: String,
        norm_weight: String,
        heads: usize,
        head_dim: usize,
        conv_kernel: usize,
        gate_lower_bound: f32,
        eps: f32,
    },
    /// Qwen Sparse Attention with a compressed block indexer (Qwen3.8-Flash-Next
    /// and Qwen4-35B-A3B).
    QsaAttention {
        input: String,
        output: String,
        q_weight: String,
        k_weight: String,
        v_weight: String,
        o_weight: String,
        q_norm_weight: String,
        k_norm_weight: String,
        indexer_q_weight: String,
        indexer_k_weight: String,
        indexer_q_norm_weight: String,
        indexer_k_norm_weight: String,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        /// When `true`, `q_weight` packs per-head `[Q | gate]`.
        #[serde(default)]
        gated_q: bool,
        indexer_heads: usize,
        indexer_head_dim: usize,
        indexer_budget: usize,
        indexer_compress_ratio: usize,
        eps: f32,
        #[serde(default)]
        zero_centered: bool,
        #[serde(default = "default_partial_rotary")]
        partial_rotary_factor: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        theta: Option<f32>,
    },
    /// Gated Delta Product recurrent linear-attention block (Mistral 5).
    GdpBlock {
        input: String,
        output: String,
        q_weight: String,
        k_weight: String,
        v_weight: String,
        o_weight: String,
        q_conv_weight: String,
        k_conv_weight: String,
        v_conv_weight: String,
        gate_weight: String,
        beta_weight: String,
        decay_weight: String,
        a_log_weight: String,
        dt_bias_weight: String,
        norm_weight: String,
        qk_heads: usize,
        v_heads: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        conv_kernel: usize,
        num_householder: usize,
        eps: f32,
    },
    /// Dynamic Sparse NoPE Attention with a learned top-K indexer (Mistral 5).
    DsaAttention {
        input: String,
        output: String,
        q_weight: String,
        k_weight: String,
        v_weight: String,
        o_weight: String,
        indexer_q_weight: String,
        indexer_k_weight: String,
        indexer_weights_proj: String,
        indexer_q_norm_weight: String,
        indexer_q_norm_bias: String,
        indexer_k_norm_weight: String,
        indexer_k_norm_bias: String,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        indexer_heads: usize,
        indexer_dim: usize,
        top_k: usize,
        eps: f32,
    },
    /// Mamba-2 selective state-space mixer (Nemotron-H hybrid GGUF layers).
    ///
    /// `in_weight` projects to `[z (heads * head_dim) | xBC | dt (heads)]`,
    /// where `xBC = [x (heads * head_dim) | B (groups * state_size) |
    /// C (groups * state_size)]` runs through a causal depthwise conv
    /// (`conv_kernel` taps, bias) and SiLU. Head `h` reads group
    /// `h / (heads / groups)`. Per head, `dt = softplus(dt + dt_bias)`, the state
    /// `[head_dim, state_size]` decays by `exp(dt * ssm_a)` and accumulates
    /// `dt * x ⊗ B`; the output is `state · C + ssm_d * x`, gated by `silu(z)`,
    /// RMS-normalized over groups of `heads * head_dim / groups` channels,
    /// scaled by `norm_weight` and projected by `out_weight`. Owns one FP32
    /// recurrent state and one causal conv window per layer instance.
    Mamba2Block {
        input: String,
        output: String,
        in_weight: String,
        conv_weight: String,
        conv_bias: String,
        /// Per-head `-exp(A_log)` (llama.cpp GGUF `ssm_a`).
        ssm_a: String,
        ssm_d: String,
        dt_bias: String,
        norm_weight: String,
        out_weight: String,
        heads: usize,
        head_dim: usize,
        groups: usize,
        state_size: usize,
        conv_kernel: usize,
        eps: f32,
    },
    /// Causal short depthwise convolution (Inkling 2 `sconv_l_cache = 4`).
    ShortConv {
        input: String,
        output: String,
        weight: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        proj_weight: Option<String>,
        channels: usize,
        kernel_size: usize,
    },
    /// Block attention-residual mixing query (Inkling 2).
    AttnResMix {
        input: String,
        output: String,
        query_weight: String,
        block_size: usize,
        #[serde(default)]
        hidden_size: usize,
    },
    /// Per-layer embedding injection (Gemma 4 dense PLE or Qwen4 n-gram PLE).
    PerLayerEmbedding {
        input: String,
        output: String,
        /// Optional table tensor name or shard prefix.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        table_weight: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key_weight: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_weight: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        norm_key_weight: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        norm_query_weight: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        norm_conv_weight: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        conv_weight: Option<String>,
        embed_dim: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        conv_kernel_size: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ngram_size: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        heads_per_ngram: Option<usize>,
        /// `true` when the n-gram table is paged/sharded.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        paged: bool,
        #[serde(default)]
        eps: f32,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        zero_centered: bool,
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
            rel_pos: false,
            zero_sink: false,
            l2_clip: None,
            log_tau: false,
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
            logits_bf16: false,
        },
        skip_prefixes: vec![],
        stream_topology: StreamTopology::SingleStream,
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
            rel_pos: false,
            zero_sink: false,
            l2_clip: None,
            log_tau: false,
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
            situ: false,
            concurrent_shortcut: false,
            routed_scaling_factor: None,
            relu2: false,
            sigmoid_router: false,
            router_bias: None,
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
            logits_bf16: false,
        },
        skip_prefixes: vec!["vision_tower.".into(), "mtp.".into()],
        stream_topology: StreamTopology::SingleStream,
        layer_templates,
        layer_schedule: vec!["moe".into(); num_layers],
    }
}
