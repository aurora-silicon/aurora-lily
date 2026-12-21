//! Built-in [`ModelGraphSpec`] presets for Lily's supported architectures.
//!
//! Each builder encodes exact checkpoint tensor names, layer schedules, rotary
//! settings, normalization bias, and activation functions so models can be
//! inspected, validated (safetensors or GGUF), and executed through
//! [`crate::graph_ir::GraphRunner`] without disturbing specialized M1/M4/M5
//! or ANE fast paths.

use std::collections::BTreeMap;

use crate::graph_ir::spec::{
    EmbeddingsSpec, GraphOp, ModelDims, ModelGraphSpec, RopeSpec, SCHEMA_VERSION,
};

/// Hybrid pattern for Mistral 5 Nano Preview (72 layers).
const MISTRAL5_NANO_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

/// Builds a [`ModelGraphSpec`] for Mistral 5 Nano Preview's 72-layer hybrid
/// topology (`M` = GDP, `-` = dense squared-ReLU tanh-clamped FFN, `*` = DSA
/// sparse NoPE attention, `E` = routed MoE + shared expert).
///
/// Mistral 5 Nano's production engine continues to use its specialized
/// MXFP4/GDP/DSA/wide-residual kernel path; this spec captures the exact
/// architecture schedule and dense squared-ReLU sub-block names for validation
/// and future graph-IR migration.
pub fn mistral5_nano_spec() -> ModelGraphSpec {
    let h = 3072;
    let ff = 12288;
    let nq = 16;
    let nkv = 1;
    let hd = 256;
    let eps = 1e-5;

    let dense_ffn = |ops: &mut Vec<GraphOp>| {
        ops.push(GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "layers.{layer}.ffn_norm.weight".into(),
            eps,
            zero_centered: false,
        });
        ops.push(GraphOp::Linear {
            input: "h".into(),
            output: "ff".into(),
            weight: "layers.{layer}.ffn.ffn.w1".into(),
            bias: None,
            out_features: ff,
            in_features: h,
        });
        ops.push(GraphOp::SquaredRelu {
            input: "ff".into(),
            output: "act".into(),
            tanh_clamp_scale: Some(16.0),
        });
        ops.push(GraphOp::Linear {
            input: "act".into(),
            output: "ffn_out".into(),
            weight: "layers.{layer}.ffn.ffn.w2".into(),
            bias: None,
            out_features: h,
            in_features: ff,
        });
        ops.push(GraphOp::Add {
            a: "x".into(),
            b: "ffn_out".into(),
            output: "x".into(),
        });
    };

    let mut dense_ops = Vec::new();
    dense_ffn(&mut dense_ops);

    let attn_dense_ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "layers.{layer}.attention_norm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "q".into(),
            weight: "layers.{layer}.attention.wq".into(),
            bias: None,
            out_features: nq * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "k".into(),
            weight: "layers.{layer}.attention.wk".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "v".into(),
            weight: "layers.{layer}.attention.wv".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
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
            weight: "layers.{layer}.attention.wo".into(),
            bias: None,
            out_features: h,
            in_features: nq * hd,
        },
        GraphOp::Add { a: "x".into(), b: "o".into(), output: "x".into() },
    ];

    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("dense_ffn".into(), dense_ops);
    layer_templates.insert("sparse_nope_attn".into(), attn_dense_ops);

    let layer_schedule: Vec<String> = MISTRAL5_NANO_PATTERN
        .chars()
        .map(|c| match c {
            '*' => "sparse_nope_attn".into(),
            _ => "dense_ffn".into(),
        })
        .collect();
    let num_layers = layer_schedule.len();

    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "mistral5-nano".into(),
        arch_family: "mistral5_nano".into(),
        dims: ModelDims {
            vocab_size: crate::mistral5::VOCAB,
            hidden_size: h,
            num_layers,
            num_attention_heads: nq,
            num_key_value_heads: nkv,
            head_dim: hd,
            intermediate_size: ff,
            rms_norm_eps: eps,
            max_position_embeddings: crate::mistral5::CONTEXT,
            eos_token_ids: vec![2],
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: 1_000_000.0,
            partial_rotary_factor: 0.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "tok_embeddings".into(),
            final_norm: "norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("output".into()),
            logit_scale: None,
            logit_softcap: None,
        },
        skip_prefixes: vec!["mtp_layers.".into(), "mtp_".into()],
        layer_templates,
        layer_schedule,
    }
}

/// Builds a [`ModelGraphSpec`] from a Qwen3.5/3.6 GGUF [`crate::qwen36::config::Config`]
/// using exact llama.cpp GGUF tensor names (`blk.{layer}.*`).
pub fn qwen36_spec_from_config(cfg: &crate::qwen36::config::Config) -> ModelGraphSpec {
    qwen36_spec_inner(cfg, true, true)
}

/// Builds a [`ModelGraphSpec`] from a Qwen3.5/3.6 GGUF and its parsed
/// [`crate::qwen36::config::Config`], detecting tied embeddings when
/// `output.weight` is absent (e.g. dense Qwen3.5-4B).
pub fn qwen36_spec_from_gguf(
    g: &crate::gguf::Gguf,
    cfg: &crate::qwen36::config::Config,
) -> ModelGraphSpec {
    let mut spec = qwen36_spec_from_config(cfg);
    if g.tensor("output.weight").is_none() {
        spec.dims.tie_word_embeddings = true;
        spec.embeddings.lm_head = None;
    }
    // Skip any embedded MTP / NextN blocks (`blk.{n_layer + i}.*`) when running
    // the base trunk through GraphModel.
    let mut mtp_idx = cfg.n_layer;
    loop {
        let prefix = format!("blk.{mtp_idx}.");
        if g.tensors.iter().any(|t| t.name.starts_with(&prefix)) {
            spec.skip_prefixes.push(prefix);
            mtp_idx += 1;
        } else {
            break;
        }
    }
    spec
}

fn qwen36_spec_inner(
    cfg: &crate::qwen36::config::Config,
    gated_q_attn: bool,
    gguf_gdn_layout: bool,
) -> ModelGraphSpec {
    let h = cfg.hidden;
    let eps = cfg.rms_eps;
    let nq = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let partial = if hd > 0 { cfg.rope_dim as f32 / hd as f32 } else { 1.0 };

    let append_ffn = |ops: &mut Vec<GraphOp>| {
        ops.push(GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.post_attention_norm.weight".into(),
            eps,
            zero_centered: false,
        });
        if cfg.n_expert > 0 {
            ops.push(GraphOp::MoeBlock {
                input: "h".into(),
                output: "ffn_out".into(),
                router_weight: "blk.{layer}.ffn_gate_inp".into(),
                gate_weight: "blk.{layer}.ffn_gate_exps".into(),
                up_weight: "blk.{layer}.ffn_up_exps".into(),
                down_weight: "blk.{layer}.ffn_down_exps".into(),
                num_experts: cfg.n_expert,
                top_k: cfg.n_expert_used,
                intermediate_size: cfg.ff_expert,
                norm_topk_prob: true,
                shared_gate_weight: (cfg.ff_shared > 0)
                    .then(|| "blk.{layer}.ffn_gate_shexp".into()),
                shared_up_weight: (cfg.ff_shared > 0)
                    .then(|| "blk.{layer}.ffn_up_shexp".into()),
                shared_down_weight: (cfg.ff_shared > 0)
                    .then(|| "blk.{layer}.ffn_down_shexp".into()),
                shared_expert_gate: (cfg.ff_shared > 0)
                    .then(|| "blk.{layer}.ffn_gate_inp_shexp".into()),
            });
        } else {
            ops.push(GraphOp::Linear {
                input: "h".into(),
                output: "gate".into(),
                weight: "blk.{layer}.ffn_gate".into(),
                bias: None,
                out_features: cfg.ff_dense,
                in_features: h,
            });
            ops.push(GraphOp::Linear {
                input: "h".into(),
                output: "up".into(),
                weight: "blk.{layer}.ffn_up".into(),
                bias: None,
                out_features: cfg.ff_dense,
                in_features: h,
            });
            ops.push(GraphOp::SiluMul {
                gate: "gate".into(),
                up: "up".into(),
                output: "act".into(),
            });
            ops.push(GraphOp::Linear {
                input: "act".into(),
                output: "ffn_out".into(),
                weight: "blk.{layer}.ffn_down".into(),
                bias: None,
                out_features: h,
                in_features: cfg.ff_dense,
            });
        }
        ops.push(GraphOp::Add {
            a: "x".into(),
            b: "ffn_out".into(),
            output: "x".into(),
        });
    };

    let mut gdn_ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.attn_norm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::GdnBlock {
            input: "h".into(),
            output: "gdn_out".into(),
            qkv_weight: "blk.{layer}.attn_qkv.weight".into(),
            gate_weight: "blk.{layer}.attn_gate.weight".into(),
            alpha_weight: "blk.{layer}.ssm_alpha.weight".into(),
            beta_weight: "blk.{layer}.ssm_beta.weight".into(),
            out_weight: "blk.{layer}.ssm_out.weight".into(),
            conv_weight: "blk.{layer}.ssm_conv1d.weight".into(),
            ssm_a: "blk.{layer}.ssm_a".into(),
            dt_bias: "blk.{layer}.ssm_dt.bias".into(),
            norm_weight: "blk.{layer}.ssm_norm.weight".into(),
            k_heads: cfg.gdn_k_heads,
            v_heads: cfg.gdn_v_heads,
            head_dim: cfg.gdn_dim,
            conv_kernel: cfg.gdn_conv,
            eps,
            ssm_a_is_neg_exp: gguf_gdn_layout,
            tiled_key_heads: gguf_gdn_layout,
        },
        GraphOp::Add { a: "x".into(), b: "gdn_out".into(), output: "x".into() },
    ];
    append_ffn(&mut gdn_ops);

    let mut attn_ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.attn_norm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: if gated_q_attn { "qg".into() } else { "q".into() },
            weight: "blk.{layer}.attn_q".into(),
            bias: None,
            out_features: if gated_q_attn { 2 * nq * hd } else { nq * hd },
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "k".into(),
            weight: "blk.{layer}.attn_k".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "v".into(),
            weight: "blk.{layer}.attn_v".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
    ];
    if gated_q_attn {
        attn_ops.push(GraphOp::SplitQGate {
            input: "qg".into(),
            q: "q".into(),
            gate: "q_gate".into(),
            num_q_heads: nq,
            head_dim: hd,
        });
    }
    attn_ops.extend([
        GraphOp::QkNorm {
            q: "q".into(),
            k: "k".into(),
            q_weight: "blk.{layer}.attn_q_norm.weight".into(),
            k_weight: "blk.{layer}.attn_k_norm.weight".into(),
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
            partial_rotary_factor: partial,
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
            gate: gated_q_attn.then(|| "q_gate".into()),
            kv_source_layer: None,
        },
        GraphOp::Linear {
            input: "attn".into(),
            output: "o".into(),
            weight: "blk.{layer}.attn_output".into(),
            bias: None,
            out_features: h,
            in_features: nq * hd,
        },
        GraphOp::Add { a: "x".into(), b: "o".into(), output: "x".into() },
    ]);
    append_ffn(&mut attn_ops);

    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("gdn".into(), gdn_ops);
    layer_templates.insert("full_attn".into(), attn_ops);
    let layer_schedule = cfg
        .recurrent
        .iter()
        .map(|&r| if r { "gdn".into() } else { "full_attn".into() })
        .collect();

    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: format!("{}-graph", cfg.arch),
        arch_family: cfg.arch.into(),
        dims: ModelDims {
            vocab_size: cfg.vocab,
            hidden_size: h,
            num_layers: cfg.n_layer,
            num_attention_heads: nq,
            num_key_value_heads: nkv,
            head_dim: hd,
            intermediate_size: if cfg.n_expert > 0 {
                cfg.ff_expert
            } else {
                cfg.ff_dense
            },
            rms_norm_eps: eps,
            max_position_embeddings: cfg.context_length,
            eos_token_ids: vec![cfg.eos],
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: cfg.rope_theta,
            partial_rotary_factor: partial,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd".into(),
            final_norm: "output_norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("output".into()),
            logit_scale: None,
            logit_softcap: None,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule,
    }
}

/// Builds a [`ModelGraphSpec`] from a Gemma 4 GGUF [`crate::gemma4::config::Config`]
/// using exact llama.cpp GGUF tensor names, sliding-window / global attention
/// templates, zero-centered RMSNorms, GELU-mul FFNs, shared KV cache indices,
/// and final logit softcapping.
pub fn gemma4_spec_from_config(cfg: &crate::gemma4::config::Config) -> ModelGraphSpec {
    let h = cfg.hidden;
    let eps = cfg.rms_eps;
    let nq = cfg.n_head;
    let mut layer_templates = BTreeMap::new();
    let mut layer_schedule = Vec::with_capacity(cfg.n_layer);

    for il in 0..cfg.n_layer {
        let is_swa = cfg.swa[il];
        let nkv = cfg.n_head_kv[il];
        let hd = if is_swa { cfg.head_dim_swa } else { cfg.head_dim };
        let ff = cfg.ff[il];
        let kv_src = cfg.kv_source.get(il).copied().filter(|&s| s != il);
        let tpl_name = match (is_swa, kv_src) {
            (true, None) => format!("swa_kv{nkv}_hd{hd}_ff{ff}"),
            (false, None) => format!("global_kv{nkv}_hd{hd}_ff{ff}"),
            (true, Some(s)) => format!("swa_share{s}_kv{nkv}_hd{hd}_ff{ff}"),
            (false, Some(s)) => format!("global_share{s}_kv{nkv}_hd{hd}_ff{ff}"),
        };
        layer_schedule.push(tpl_name.clone());
        if layer_templates.contains_key(&tpl_name) {
            continue;
        }
        let mut ops = vec![
            GraphOp::RmsNorm {
                input: "x".into(),
                output: "h".into(),
                weight: "blk.{layer}.attn_norm.weight".into(),
                eps,
                zero_centered: true,
            },
            GraphOp::Linear {
                input: "h".into(),
                output: "q".into(),
                weight: "blk.{layer}.attn_q".into(),
                bias: None,
                out_features: nq * hd,
                in_features: h,
            },
        ];
        if kv_src.is_none() {
            ops.push(GraphOp::Linear {
                input: "h".into(),
                output: "k".into(),
                weight: "blk.{layer}.attn_k".into(),
                bias: None,
                out_features: nkv * hd,
                in_features: h,
            });
            ops.push(GraphOp::Linear {
                input: "h".into(),
                output: "v".into(),
                weight: "blk.{layer}.attn_v".into(),
                bias: None,
                out_features: nkv * hd,
                in_features: h,
            });
            ops.push(GraphOp::QkNorm {
                q: "q".into(),
                k: "k".into(),
                q_weight: "blk.{layer}.attn_q_norm.weight".into(),
                k_weight: "blk.{layer}.attn_k_norm.weight".into(),
                head_dim: hd,
                num_q_heads: nq,
                num_kv_heads: nkv,
                eps,
                zero_centered: true,
            });
            ops.push(GraphOp::Rope {
                q: "q".into(),
                k: "k".into(),
                head_dim: hd,
                num_q_heads: nq,
                num_kv_heads: nkv,
                partial_rotary_factor: 1.0,
            });
        }
        ops.push(GraphOp::GqaAttention {
            q: "q".into(),
            k: if kv_src.is_some() { String::new() } else { "k".into() },
            v: if kv_src.is_some() { String::new() } else { "v".into() },
            output: "attn".into(),
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            scale: None,
            sliding_window: is_swa.then_some(cfg.window),
            logit_softcap: None,
            gate: None,
            kv_source_layer: kv_src,
        });
        ops.push(GraphOp::Linear {
            input: "attn".into(),
            output: "o".into(),
            weight: "blk.{layer}.attn_output".into(),
            bias: None,
            out_features: h,
            in_features: nq * hd,
        });
        ops.push(GraphOp::RmsNorm {
            input: "o".into(),
            output: "o".into(),
            weight: "blk.{layer}.post_attention_norm.weight".into(),
            eps,
            zero_centered: true,
        });
        ops.push(GraphOp::Add { a: "x".into(), b: "o".into(), output: "x".into() });
        ops.push(GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.ffn_norm.weight".into(),
            eps,
            zero_centered: true,
        });
        ops.push(GraphOp::Linear {
            input: "h".into(),
            output: "gate".into(),
            weight: "blk.{layer}.ffn_gate".into(),
            bias: None,
            out_features: ff,
            in_features: h,
        });
        ops.push(GraphOp::Linear {
            input: "h".into(),
            output: "up".into(),
            weight: "blk.{layer}.ffn_up".into(),
            bias: None,
            out_features: ff,
            in_features: h,
        });
        ops.push(GraphOp::GeluMul {
            gate: "gate".into(),
            up: "up".into(),
            output: "act".into(),
        });
        ops.push(GraphOp::Linear {
            input: "act".into(),
            output: "ffn_out".into(),
            weight: "blk.{layer}.ffn_down".into(),
            bias: None,
            out_features: h,
            in_features: ff,
        });
        ops.push(GraphOp::RmsNorm {
            input: "ffn_out".into(),
            output: "ffn_out".into(),
            weight: "blk.{layer}.post_ffw_norm.weight".into(),
            eps,
            zero_centered: true,
        });
        ops.push(GraphOp::Add {
            a: "x".into(),
            b: "ffn_out".into(),
            output: "x".into(),
        });
        layer_templates.insert(tpl_name, ops);
    }

    let first_ff = cfg.ff.first().copied().unwrap_or(0);
    let first_nkv = cfg.n_head_kv.first().copied().unwrap_or(1);

    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "gemma4-graph".into(),
        arch_family: crate::gemma4::config::ARCH.into(),
        dims: ModelDims {
            vocab_size: cfg.vocab,
            hidden_size: h,
            num_layers: cfg.n_layer,
            num_attention_heads: nq,
            num_key_value_heads: first_nkv,
            head_dim: cfg.head_dim,
            intermediate_size: first_ff,
            rms_norm_eps: eps,
            max_position_embeddings: cfg.context_length,
            eos_token_ids: vec![cfg.eos],
            tie_word_embeddings: true,
        },
        rope: RopeSpec {
            theta: cfg.rope_base,
            partial_rotary_factor: 1.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd".into(),
            final_norm: "output_norm.weight".into(),
            final_norm_zero_centered: true,
            lm_head: None,
            logit_scale: None,
            logit_softcap: (cfg.softcap > 0.0).then_some(cfg.softcap),
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule,
    }
}

/// Builds a [`ModelGraphSpec`] for Muse Glimmer 1.5 30B (GGUF `muse-glimmer`)
/// with 3:1 sliding-window+RoPE / global-NoPE schedule, output-gated GQA,
/// QK-norm, sandwich RMSNorms, logit scale `0.19611613`, and softcap `20.0`.
pub fn glimmer_spec() -> ModelGraphSpec {
    glimmer_spec_from_dims(
        crate::glimmer::VOCAB,
        crate::glimmer::H,
        52,
        32,
        2,
        128,
        19968,
        2048,
        1 << 20,
    )
}

/// Parameterized Muse Glimmer builder used by [`glimmer_spec`] and compact
/// parity tests.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_spec_from_dims(
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    sliding_window: usize,
    max_position_embeddings: usize,
) -> ModelGraphSpec {
    let eps = 1e-5;
    let build_layer = |is_local: bool| {
        let mut ops = vec![
            GraphOp::RmsNorm {
                input: "x".into(),
                output: "h".into(),
                weight: "blk.{layer}.attn_norm.weight".into(),
                eps,
                zero_centered: false,
            },
            GraphOp::Linear {
                input: "h".into(),
                output: "q".into(),
                weight: "blk.{layer}.attn_q".into(),
                bias: None,
                out_features: num_q_heads * head_dim,
                in_features: hidden_size,
            },
            GraphOp::Linear {
                input: "h".into(),
                output: "k".into(),
                weight: "blk.{layer}.attn_k".into(),
                bias: None,
                out_features: num_kv_heads * head_dim,
                in_features: hidden_size,
            },
            GraphOp::Linear {
                input: "h".into(),
                output: "v".into(),
                weight: "blk.{layer}.attn_v".into(),
                bias: None,
                out_features: num_kv_heads * head_dim,
                in_features: hidden_size,
            },
            GraphOp::Linear {
                input: "h".into(),
                output: "attn_gate".into(),
                weight: "blk.{layer}.attn_gate".into(),
                bias: None,
                out_features: num_q_heads * head_dim,
                in_features: hidden_size,
            },
            GraphOp::QkNorm {
                q: "q".into(),
                k: "k".into(),
                q_weight: "blk.{layer}.attn_q_norm.weight".into(),
                k_weight: "blk.{layer}.attn_k_norm.weight".into(),
                head_dim,
                num_q_heads,
                num_kv_heads,
                eps,
                zero_centered: false,
            },
        ];
        if is_local {
            ops.push(GraphOp::Rope {
                q: "q".into(),
                k: "k".into(),
                head_dim,
                num_q_heads,
                num_kv_heads,
                partial_rotary_factor: 1.0,
            });
        }
        ops.push(GraphOp::GqaAttention {
            q: "q".into(),
            k: "k".into(),
            v: "v".into(),
            output: "attn".into(),
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale: None,
            sliding_window: is_local.then_some(sliding_window),
            logit_softcap: None,
            gate: Some("attn_gate".into()),
            kv_source_layer: None,
        });
        ops.push(GraphOp::Linear {
            input: "attn".into(),
            output: "o".into(),
            weight: "blk.{layer}.attn_output".into(),
            bias: None,
            out_features: hidden_size,
            in_features: num_q_heads * head_dim,
        });
        ops.push(GraphOp::RmsNorm {
            input: "o".into(),
            output: "o".into(),
            weight: "blk.{layer}.post_attention_norm.weight".into(),
            eps,
            zero_centered: false,
        });
        ops.push(GraphOp::Add { a: "x".into(), b: "o".into(), output: "x".into() });
        ops.push(GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.ffn_norm.weight".into(),
            eps,
            zero_centered: false,
        });
        ops.push(GraphOp::Linear {
            input: "h".into(),
            output: "gate".into(),
            weight: "blk.{layer}.ffn_gate".into(),
            bias: None,
            out_features: intermediate_size,
            in_features: hidden_size,
        });
        ops.push(GraphOp::Linear {
            input: "h".into(),
            output: "up".into(),
            weight: "blk.{layer}.ffn_up".into(),
            bias: None,
            out_features: intermediate_size,
            in_features: hidden_size,
        });
        ops.push(GraphOp::SiluMul {
            gate: "gate".into(),
            up: "up".into(),
            output: "act".into(),
        });
        ops.push(GraphOp::Linear {
            input: "act".into(),
            output: "ffn_out".into(),
            weight: "blk.{layer}.ffn_down".into(),
            bias: None,
            out_features: hidden_size,
            in_features: intermediate_size,
        });
        ops.push(GraphOp::RmsNorm {
            input: "ffn_out".into(),
            output: "ffn_out".into(),
            weight: "blk.{layer}.post_ffw_norm.weight".into(),
            eps,
            zero_centered: false,
        });
        ops.push(GraphOp::Add {
            a: "x".into(),
            b: "ffn_out".into(),
            output: "x".into(),
        });
        ops
    };

    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("local_swa".into(), build_layer(true));
    layer_templates.insert("global_nope".into(), build_layer(false));
    let layer_schedule = (0..num_layers)
        .map(|i| if i % 4 != 3 { "local_swa".into() } else { "global_nope".into() })
        .collect();

    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "muse-glimmer-graph".into(),
        arch_family: crate::glimmer::ARCH.into(),
        dims: ModelDims {
            vocab_size,
            hidden_size,
            num_layers,
            num_attention_heads: num_q_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            intermediate_size,
            rms_norm_eps: eps,
            max_position_embeddings,
            eos_token_ids: crate::glimmer::STOPS.to_vec(),
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: 500_000.0,
            partial_rotary_factor: 1.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd".into(),
            final_norm: "output_norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("output".into()),
            logit_scale: Some(0.19611613),
            logit_softcap: Some(20.0),
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule,
    }
}

/// Compact runnable hybrid GDN + full-attention spec (Qwen3.6 shape) for
/// validation and `GraphRunner` parity tests.
pub fn example_qwen36_hybrid_spec() -> ModelGraphSpec {
    let cfg = crate::qwen36::config::Config {
        arch: crate::qwen36::config::ARCH_DENSE,
        n_layer: 2,
        hidden: 64,
        vocab: 128,
        rms_eps: 1e-5,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 16,
        rope_dim: 16,
        rope_theta: 10_000.0,
        n_expert: 0,
        n_expert_used: 0,
        ff_expert: 0,
        ff_shared: 0,
        ff_dense: 128,
        gdn_k_heads: 2,
        gdn_v_heads: 4,
        gdn_dim: 16,
        gdn_conv: 4,
        recurrent: vec![true, false],
        context_length: 256,
        eos: 2,
        pad: 0,
    };
    qwen36_spec_inner(&cfg, false, false)
}

/// Compact runnable squared-ReLU tanh-clamped dense spec (Mistral 5 Nano FFN
/// sub-block) for `GraphRunner` parity tests.
pub fn example_squared_relu_spec() -> ModelGraphSpec {
    let h = 64;
    let ff = 128;
    let eps = 1e-5;
    let ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "layers.{layer}.ffn_norm.weight".into(),
            eps,
            zero_centered: false,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "ff".into(),
            weight: "layers.{layer}.ffn.ffn.w1".into(),
            bias: None,
            out_features: ff,
            in_features: h,
        },
        GraphOp::SquaredRelu {
            input: "ff".into(),
            output: "act".into(),
            tanh_clamp_scale: Some(16.0),
        },
        GraphOp::Linear {
            input: "act".into(),
            output: "ffn_out".into(),
            weight: "layers.{layer}.ffn.ffn.w2".into(),
            bias: None,
            out_features: h,
            in_features: ff,
        },
        GraphOp::Add { a: "x".into(), b: "ffn_out".into(), output: "x".into() },
    ];
    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("dense_sqrelu".into(), ops);
    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "example-squared-relu".into(),
        arch_family: "mistral5_nano".into(),
        dims: ModelDims {
            vocab_size: 128,
            hidden_size: h,
            num_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            intermediate_size: ff,
            rms_norm_eps: eps,
            max_position_embeddings: 256,
            eos_token_ids: vec![2],
            tie_word_embeddings: true,
        },
        rope: RopeSpec {
            theta: 10_000.0,
            partial_rotary_factor: 1.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "tok_embeddings".into(),
            final_norm: "norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: None,
            logit_scale: None,
            logit_softcap: None,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule: vec!["dense_sqrelu".into(); 2],
    }
}
