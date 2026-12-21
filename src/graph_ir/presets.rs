//! Built-in [`ModelGraphSpec`] presets for Lily's supported architectures.
//!
//! Each builder encodes exact checkpoint tensor names, layer schedules, rotary
//! settings, normalization bias, and activation functions so models can be
//! inspected, validated (safetensors or GGUF), and executed through
//! [`crate::graph_ir::GraphRunner`] without disturbing specialized M1/M4/M5
//! or ANE fast paths.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::graph_ir::spec::{
    EmbeddingsSpec, GraphOp, ModelDims, ModelGraphSpec, RopeSpec, SCHEMA_VERSION,
};
use crate::safetensors::Checkpoint;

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
            embed_scale: None,
            embed_norm_eps: None,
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

/// Non-trunk tensor prefixes ignored when validating or loading Qwen3.5/3.6
/// MLX / oMLX checkpoints (mirrors `src/qwen36/mlx.rs`).
const QWEN36_MLX_SKIP_PREFIXES: &[&str] = &[
    "language_model.mtp.",
    "model.language_model.mtp.",
    "mtp.",
    "vision_tower.",
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.visual.",
    "visual.",
    "multi_modal_projector.",
    "mm_projector.",
    "language_model.vision_tower.",
    "model.multi_modal_projector.",
];

/// Detects the trunk prefix (`"language_model.model."`,
/// `"model.language_model."`, or `"model."`) and optional `lm_head` base name
/// in a Qwen3.5/3.6 MLX / oMLX safetensors checkpoint.
fn detect_qwen36_mlx_prefixes(
    ckpt: &Checkpoint,
) -> Result<(&'static str, Option<&'static str>)> {
    let has = |base: &str| {
        ckpt.meta(&format!("{base}.weight")).is_some()
            || ckpt.meta(&format!("{base}.scales")).is_some()
    };
    let model_prefix = if has("language_model.model.embed_tokens") {
        "language_model.model."
    } else if has("model.language_model.embed_tokens") {
        "model.language_model."
    } else if has("model.embed_tokens") {
        "model."
    } else {
        bail!(
            "cannot detect Qwen3.5/3.6 tensor prefix: neither \
             language_model.model.embed_tokens, model.language_model.embed_tokens, \
             nor model.embed_tokens found"
        );
    };
    let lm_head = if has("language_model.lm_head") {
        Some("language_model.lm_head")
    } else if has("model.language_model.lm_head") {
        Some("model.language_model.lm_head")
    } else if has("lm_head") {
        Some("lm_head")
    } else {
        None
    };
    Ok((model_prefix, lm_head))
}

/// Detects whether RMSNorm weights are zero-centered (`1 + w`), matching
/// `mlx-lm`'s `qwen3_5/checkpoint.py` convention: raw HuggingFace checkpoints
/// store `conv1d.weight` as `[C, 1, K]` (`shape.last() != Some(1)`) with
/// zero-centered norms, whereas `mlx-lm`-converted checkpoints transpose it to
/// `[C, K, 1]` with `+1.0` already baked in.
fn detect_qwen36_mlx_zero_centered(
    ckpt: &Checkpoint,
    cfg: &crate::qwen36::config::Config,
    prefix: &str,
) -> bool {
    for il in 0..cfg.n_layer {
        if !cfg.recurrent[il] {
            continue;
        }
        let name = format!("{prefix}layers.{il}.linear_attn.conv1d.weight");
        if let Some(meta) = ckpt.meta(&name) {
            return meta.shape.last().copied() != Some(1);
        }
    }
    true
}

/// Collects deduplicated stop token ids from a Qwen3.5/3.6 MLX `config.json`.
fn parse_qwen36_mlx_eos_ids(
    root: &serde_json::Value,
    cfg: &crate::qwen36::config::Config,
) -> Vec<u32> {
    let raw = root
        .get("text_config")
        .and_then(|t| t.get("eos_token_id"))
        .or_else(|| root.get("eos_token_id"));
    let mut ids = Vec::new();
    match raw {
        Some(serde_json::Value::Number(n)) => {
            if let Some(id) = n.as_u64().and_then(|v| u32::try_from(v).ok()) {
                ids.push(id);
            }
        }
        Some(serde_json::Value::Array(arr)) => {
            for entry in arr {
                if let Some(id) = entry.as_u64().and_then(|v| u32::try_from(v).ok())
                    && !ids.contains(&id)
                {
                    ids.push(id);
                }
            }
        }
        _ => {}
    }
    if ids.is_empty() {
        ids.push(cfg.eos);
    }
    ids
}

/// Builds a [`ModelGraphSpec`] from a validated Qwen3.5/3.6 MLX / oMLX
/// [`crate::qwen36::config::Config`] and detected checkpoint layout details.
///
/// The emitted spec preserves HF/MLX tensor layout semantics
/// (`ssm_a_is_neg_exp: false`, `tiled_key_heads: false`) so `validate_spec`
/// reflects the checkpoint on disk. `LoadedGraph::load_mlx_with_options`
/// losslessly permutes GDN value heads into tiled order during loading when
/// executing on `qwen36::gdn`.
#[allow(clippy::too_many_arguments)]
pub fn qwen36_mlx_spec_from_config(
    cfg: &crate::qwen36::config::Config,
    model_prefix: &str,
    lm_head: Option<&str>,
    experts_dir: &str,
    zero_centered_norms: bool,
    has_shared_expert_gate: bool,
    tie_word_embeddings: bool,
    eos_token_ids: Vec<u32>,
) -> ModelGraphSpec {
    let h = cfg.hidden;
    let eps = cfg.rms_eps;
    let nq = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let partial = if hd > 0 { cfg.rope_dim as f32 / hd as f32 } else { 1.0 };
    let layer_prefix = format!("{model_prefix}layers.{{layer}}.");

    let append_ffn = |ops: &mut Vec<GraphOp>| {
        ops.push(GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: format!("{layer_prefix}post_attention_layernorm.weight"),
            eps,
            zero_centered: zero_centered_norms,
        });
        if cfg.is_moe() {
            let has_shared = cfg.ff_shared > 0;
            ops.push(GraphOp::MoeBlock {
                input: "h".into(),
                output: "ffn_out".into(),
                router_weight: format!("{layer_prefix}mlp.gate"),
                gate_weight: format!("{layer_prefix}mlp.{experts_dir}.gate_proj"),
                up_weight: format!("{layer_prefix}mlp.{experts_dir}.up_proj"),
                gate_up_weight: None,
                down_weight: format!("{layer_prefix}mlp.{experts_dir}.down_proj"),
                num_experts: cfg.n_expert,
                top_k: cfg.n_expert_used,
                intermediate_size: cfg.ff_expert,
                norm_topk_prob: true,
                gelu: false,
                router_scale_weight: None,
                expert_scale_weight: None,
                shared_gate_weight: has_shared
                    .then(|| format!("{layer_prefix}mlp.shared_expert.gate_proj")),
                shared_up_weight: has_shared
                    .then(|| format!("{layer_prefix}mlp.shared_expert.up_proj")),
                shared_down_weight: has_shared
                    .then(|| format!("{layer_prefix}mlp.shared_expert.down_proj")),
                shared_expert_gate: (has_shared && has_shared_expert_gate)
                    .then(|| format!("{layer_prefix}mlp.shared_expert_gate")),
            });
        } else {
            ops.push(GraphOp::Linear {
                input: "h".into(),
                output: "gate".into(),
                weight: format!("{layer_prefix}mlp.gate_proj"),
                bias: None,
                out_features: cfg.ff_dense,
                in_features: h,
            });
            ops.push(GraphOp::Linear {
                input: "h".into(),
                output: "up".into(),
                weight: format!("{layer_prefix}mlp.up_proj"),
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
                weight: format!("{layer_prefix}mlp.down_proj"),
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
            weight: format!("{layer_prefix}input_layernorm.weight"),
            eps,
            zero_centered: zero_centered_norms,
        },
        GraphOp::GdnBlock {
            input: "h".into(),
            output: "gdn_out".into(),
            qkv_weight: format!("{layer_prefix}linear_attn.in_proj_qkv"),
            gate_weight: format!("{layer_prefix}linear_attn.in_proj_z"),
            alpha_weight: format!("{layer_prefix}linear_attn.in_proj_a"),
            beta_weight: format!("{layer_prefix}linear_attn.in_proj_b"),
            out_weight: format!("{layer_prefix}linear_attn.out_proj"),
            conv_weight: format!("{layer_prefix}linear_attn.conv1d.weight"),
            ssm_a: format!("{layer_prefix}linear_attn.A_log"),
            dt_bias: format!("{layer_prefix}linear_attn.dt_bias"),
            // GDN's gated output RMSNorm is always plain, never zero-centered.
            norm_weight: format!("{layer_prefix}linear_attn.norm.weight"),
            k_heads: cfg.gdn_k_heads,
            v_heads: cfg.gdn_v_heads,
            head_dim: cfg.gdn_dim,
            conv_kernel: cfg.gdn_conv,
            eps,
            ssm_a_is_neg_exp: false,
            tiled_key_heads: false,
        },
        GraphOp::Add { a: "x".into(), b: "gdn_out".into(), output: "x".into() },
    ];
    append_ffn(&mut gdn_ops);

    let mut attn_ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: format!("{layer_prefix}input_layernorm.weight"),
            eps,
            zero_centered: zero_centered_norms,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "qg".into(),
            weight: format!("{layer_prefix}self_attn.q_proj"),
            bias: None,
            out_features: 2 * nq * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "k".into(),
            weight: format!("{layer_prefix}self_attn.k_proj"),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "v".into(),
            weight: format!("{layer_prefix}self_attn.v_proj"),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::SplitQGate {
            input: "qg".into(),
            q: "q".into(),
            gate: "q_gate".into(),
            num_q_heads: nq,
            head_dim: hd,
        },
        GraphOp::QkNorm {
            q: "q".into(),
            k: "k".into(),
            v: None,
            q_weight: format!("{layer_prefix}self_attn.q_norm.weight"),
            k_weight: format!("{layer_prefix}self_attn.k_norm.weight"),
            head_dim: hd,
            num_q_heads: nq,
            num_kv_heads: nkv,
            eps,
            zero_centered: zero_centered_norms,
        },
        GraphOp::Rope {
            q: "q".into(),
            k: "k".into(),
            head_dim: hd,
            num_q_heads: nq,
            num_kv_heads: nkv,
            partial_rotary_factor: partial,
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
            gate: Some("q_gate".into()),
            kv_source_layer: None,
        },
        GraphOp::Linear {
            input: "attn".into(),
            output: "o".into(),
            weight: format!("{layer_prefix}self_attn.o_proj"),
            bias: None,
            out_features: h,
            in_features: nq * hd,
        },
        GraphOp::Add { a: "x".into(), b: "o".into(), output: "x".into() },
    ];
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
        name: format!("{}-mlx-graph", cfg.arch),
        arch_family: cfg.arch.into(),
        dims: ModelDims {
            vocab_size: cfg.vocab,
            hidden_size: h,
            num_layers: cfg.n_layer,
            num_attention_heads: nq,
            num_key_value_heads: nkv,
            head_dim: hd,
            intermediate_size: if cfg.is_moe() { cfg.ff_expert } else { cfg.ff_dense },
            rms_norm_eps: eps,
            max_position_embeddings: cfg.context_length,
            eos_token_ids,
            tie_word_embeddings: lm_head.is_none() || tie_word_embeddings,
        },
        rope: RopeSpec {
            theta: cfg.rope_theta,
            partial_rotary_factor: partial,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: format!("{model_prefix}embed_tokens"),
            final_norm: format!("{model_prefix}norm.weight"),
            final_norm_zero_centered: zero_centered_norms,
            lm_head: lm_head.map(str::to_string),
            logit_scale: None,
            logit_softcap: None,
            embed_scale: None,
            embed_norm_eps: None,
        },
        skip_prefixes: QWEN36_MLX_SKIP_PREFIXES
            .iter()
            .map(|&p| p.to_string())
            .collect(),
        layer_templates,
        layer_schedule,
    }
}

/// Builds a complete [`ModelGraphSpec`] directly from a Qwen3.5/3.6 MLX / oMLX
/// safetensors checkpoint directory without requiring `lily-graph.json`.
///
/// Inspects `config.json` (including nested `text_config`) and the checkpoint
/// index/header to detect trunk prefixing (`model.`, `language_model.model.`,
/// or `model.language_model.`), tied vs untied `lm_head`, zero-centered norm
/// convention, `switch_mlp` vs `experts` naming, optional
/// `shared_expert_gate`, and stop token ids.
pub fn qwen36_mlx_spec_from_dir(dir: &Path) -> Result<ModelGraphSpec> {
    let cfg_path = dir.join("config.json");
    let cfg_bytes = std::fs::read(&cfg_path)
        .with_context(|| format!("reading {}", cfg_path.display()))?;
    let raw_cfg: serde_json::Value = serde_json::from_slice(&cfg_bytes)
        .with_context(|| format!("parsing {}", cfg_path.display()))?;
    let cfg = crate::qwen36::config::Config::from_mlx_json(&raw_cfg)?;
    let tied_cfg = crate::qwen36::config::Config::mlx_tie_word_embeddings(&raw_cfg);
    let ckpt = Checkpoint::open(dir)?;
    let (model_prefix, lm_head) = detect_qwen36_mlx_prefixes(&ckpt)?;
    ensure!(
        lm_head.is_some() || tied_cfg,
        "MLX checkpoint {} has no lm_head and tie_word_embeddings is false",
        dir.display()
    );
    let zero_centered_norms =
        detect_qwen36_mlx_zero_centered(&ckpt, &cfg, model_prefix);
    let has_base = |base: &str| {
        ckpt.meta(&format!("{base}.weight")).is_some()
            || ckpt.meta(&format!("{base}.scales")).is_some()
    };
    let experts_dir = if cfg.is_moe()
        && has_base(&format!("{model_prefix}layers.0.mlp.switch_mlp.gate_proj"))
    {
        "switch_mlp"
    } else {
        "experts"
    };
    let has_shared_expert_gate = cfg.is_moe()
        && cfg.ff_shared > 0
        && has_base(&format!("{model_prefix}layers.0.mlp.shared_expert_gate"));
    let eos_token_ids = parse_qwen36_mlx_eos_ids(&raw_cfg, &cfg);
    Ok(qwen36_mlx_spec_from_config(
        &cfg,
        model_prefix,
        lm_head,
        experts_dir,
        zero_centered_norms,
        has_shared_expert_gate,
        tied_cfg,
        eos_token_ids,
    ))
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
                gate_up_weight: None,
                down_weight: "blk.{layer}.ffn_down_exps".into(),
                num_experts: cfg.n_expert,
                top_k: cfg.n_expert_used,
                intermediate_size: cfg.ff_expert,
                norm_topk_prob: true,
                gelu: false,
                router_scale_weight: None,
                expert_scale_weight: None,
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
            v: None,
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
            embed_scale: None,
            embed_norm_eps: None,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule,
    }
}

/// Builds a [`ModelGraphSpec`] from a Gemma 4 GGUF [`crate::gemma4::config::Config`]
/// using exact llama.cpp GGUF tensor names, sliding-window / global attention
/// templates, raw RMSNorms, unit attention scale, per-layer RoPE bases,
/// weightless V-norm, GeGLU MLPs (plus parallel routed MoE when `cfg.is_moe()`),
/// shared KV cache indices, embedding scale `sqrt(hidden_size)`, and final
/// logit softcapping.
pub fn gemma4_spec_from_config(cfg: &crate::gemma4::config::Config) -> ModelGraphSpec {
    gemma4_spec_inner(cfg, None)
}

/// Builds a [`ModelGraphSpec`] from a Gemma 4 GGUF and its parsed
/// [`crate::gemma4::config::Config`], detecting global `rope_freqs.weight`,
/// `k_eq_v` layers without `attn_v.weight`, optional per-layer
/// `layer_output_scale.weight`, and tokenizer stop token ids.
pub fn gemma4_spec_from_gguf(
    g: &crate::gguf::Gguf,
    cfg: &crate::gemma4::config::Config,
) -> ModelGraphSpec {
    gemma4_spec_inner(cfg, Some(g))
}

fn gemma4_spec_inner(
    cfg: &crate::gemma4::config::Config,
    g: Option<&crate::gguf::Gguf>,
) -> ModelGraphSpec {
    let h = cfg.hidden;
    let eps = cfg.rms_eps;
    let nq = cfg.n_head;
    let is_moe = cfg.is_moe();
    let has_global_rope_freqs =
        g.is_some_and(|gg| gg.tensor("rope_freqs.weight").is_some());
    let mut layer_templates = BTreeMap::new();
    let mut layer_schedule = Vec::with_capacity(cfg.n_layer);

    for il in 0..cfg.n_layer {
        let is_swa = cfg.swa[il];
        let nkv = cfg.n_head_kv[il];
        let hd = if is_swa { cfg.head_dim_swa } else { cfg.head_dim };
        let ff = cfg.ff[il];
        let kv_src = cfg.kv_source.get(il).copied().filter(|&s| s != il);
        let k_eq_v = kv_src.is_none()
            && g.is_some_and(|gg| {
                gg.tensor(&format!("blk.{il}.attn_v.weight")).is_none()
            });
        let has_rope_freqs = !is_swa && has_global_rope_freqs;
        let has_out_scale = g.is_some_and(|gg| {
            gg.tensor(&format!("blk.{il}.layer_output_scale.weight")).is_some()
        });
        let mut tpl_name = match (is_swa, kv_src) {
            (true, None) => format!("swa_kv{nkv}_hd{hd}_ff{ff}"),
            (false, None) => format!("global_kv{nkv}_hd{hd}_ff{ff}"),
            (true, Some(s)) => format!("swa_share{s}_kv{nkv}_hd{hd}_ff{ff}"),
            (false, Some(s)) => format!("global_share{s}_kv{nkv}_hd{hd}_ff{ff}"),
        };
        if k_eq_v {
            tpl_name.push_str("_keqv");
        }
        if has_rope_freqs {
            tpl_name.push_str("_rf");
        }
        if has_out_scale {
            tpl_name.push_str("_os");
        }
        if is_moe {
            tpl_name.push_str("_moe");
        }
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
                zero_centered: false,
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
            if !k_eq_v {
                ops.push(GraphOp::Linear {
                    input: "h".into(),
                    output: "v".into(),
                    weight: "blk.{layer}.attn_v".into(),
                    bias: None,
                    out_features: nkv * hd,
                    in_features: h,
                });
            }
            let v_act = if k_eq_v { "k" } else { "v" };
            ops.push(GraphOp::QkNorm {
                q: "q".into(),
                k: "k".into(),
                v: Some(v_act.into()),
                q_weight: "blk.{layer}.attn_q_norm.weight".into(),
                k_weight: "blk.{layer}.attn_k_norm.weight".into(),
                head_dim: hd,
                num_q_heads: nq,
                num_kv_heads: nkv,
                eps,
                zero_centered: false,
            });
            ops.push(GraphOp::Rope {
                q: "q".into(),
                k: "k".into(),
                head_dim: hd,
                num_q_heads: nq,
                num_kv_heads: nkv,
                partial_rotary_factor: 1.0,
                theta: Some(cfg.rope_base_of(il)),
                freqs_weight: has_rope_freqs.then(|| "rope_freqs.weight".into()),
            });
        } else {
            ops.push(GraphOp::QkNorm {
                q: "q".into(),
                k: String::new(),
                v: None,
                q_weight: "blk.{layer}.attn_q_norm.weight".into(),
                k_weight: String::new(),
                head_dim: hd,
                num_q_heads: nq,
                num_kv_heads: nkv,
                eps,
                zero_centered: false,
            });
            ops.push(GraphOp::Rope {
                q: "q".into(),
                k: String::new(),
                head_dim: hd,
                num_q_heads: nq,
                num_kv_heads: nkv,
                partial_rotary_factor: 1.0,
                theta: Some(cfg.rope_base_of(il)),
                freqs_weight: has_rope_freqs.then(|| "rope_freqs.weight".into()),
            });
        }
        ops.push(GraphOp::GqaAttention {
            q: "q".into(),
            k: if kv_src.is_some() { String::new() } else { "k".into() },
            v: if kv_src.is_some() {
                String::new()
            } else if k_eq_v {
                "k".into()
            } else {
                "v".into()
            },
            output: "attn".into(),
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            scale: Some(1.0),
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
        if is_moe {
            ops.push(GraphOp::Linear {
                input: "act".into(),
                output: "m1".into(),
                weight: "blk.{layer}.ffn_down".into(),
                bias: None,
                out_features: h,
                in_features: ff,
            });
            ops.push(GraphOp::RmsNorm {
                input: "m1".into(),
                output: "m1".into(),
                weight: "blk.{layer}.post_ffw_norm_1.weight".into(),
                eps,
                zero_centered: false,
            });
            ops.push(GraphOp::RmsNorm {
                input: "x".into(),
                output: "n2".into(),
                weight: "blk.{layer}.pre_ffw_norm_2.weight".into(),
                eps,
                zero_centered: false,
            });
            ops.push(GraphOp::MoeBlock {
                input: "n2".into(),
                output: "m2".into(),
                router_weight: "blk.{layer}.ffn_gate_inp".into(),
                gate_weight: String::new(),
                up_weight: String::new(),
                gate_up_weight: Some("blk.{layer}.ffn_gate_up_exps".into()),
                down_weight: "blk.{layer}.ffn_down_exps".into(),
                num_experts: cfg.n_expert,
                top_k: cfg.n_expert_used,
                intermediate_size: cfg.ff_expert,
                norm_topk_prob: true,
                gelu: true,
                router_scale_weight: Some("blk.{layer}.ffn_gate_inp.scale".into()),
                expert_scale_weight: Some("blk.{layer}.ffn_down_exps.scale".into()),
                shared_gate_weight: None,
                shared_up_weight: None,
                shared_down_weight: None,
                shared_expert_gate: None,
            });
            ops.push(GraphOp::RmsNorm {
                input: "m2".into(),
                output: "m2".into(),
                weight: "blk.{layer}.post_ffw_norm_2.weight".into(),
                eps,
                zero_centered: false,
            });
            ops.push(GraphOp::Add {
                a: "m1".into(),
                b: "m2".into(),
                output: "ffn_out".into(),
            });
        } else {
            ops.push(GraphOp::Linear {
                input: "act".into(),
                output: "ffn_out".into(),
                weight: "blk.{layer}.ffn_down".into(),
                bias: None,
                out_features: h,
                in_features: ff,
            });
        }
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
        if has_out_scale {
            ops.push(GraphOp::Scale {
                input: "x".into(),
                output: "x".into(),
                factor: 1.0,
                weight: Some("blk.{layer}.layer_output_scale.weight".into()),
            });
        }
        layer_templates.insert(tpl_name, ops);
    }

    let first_ff = cfg.ff.first().copied().unwrap_or(0);
    let first_nkv = cfg.n_head_kv.first().copied().unwrap_or(1);
    let eos_token_ids = g
        .and_then(|gg| crate::gemma4::tokenizer::stop_ids(gg).ok())
        .unwrap_or_else(|| vec![cfg.eos]);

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
            eos_token_ids,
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
            final_norm_zero_centered: false,
            lm_head: None,
            logit_scale: None,
            logit_softcap: (cfg.softcap > 0.0).then_some(cfg.softcap),
            embed_scale: Some((h as f32).sqrt()),
            embed_norm_eps: None,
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
    let post_eps = 1e-8;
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
                v: None,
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
                theta: None,
                freqs_weight: None,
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
            eps: post_eps,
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
            eps: post_eps,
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
            traditional: true,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd".into(),
            final_norm: "output_norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("output".into()),
            logit_scale: Some(0.19611613),
            logit_softcap: Some(20.0),
            embed_scale: None,
            embed_norm_eps: Some(eps),
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule,
    }
}

/// Builds a [`ModelGraphSpec`] metadata descriptor from a GLM 5.3 Flash
/// [`crate::glm53::config::Config`] (GGUF `glm5-next` or oMLX `glm5_next`).
///
/// The trunk executes on `Glm53GraphExec`; `num_layers` covers the trunk
/// blocks (`cfg.n_trunk`) and `skip_prefixes` excludes the trailing MTP block
/// when present.
pub fn glm53_spec_from_config(cfg: &crate::glm53::config::Config) -> ModelGraphSpec {
    let mut eos_token_ids = Vec::with_capacity(3);
    for id in [cfg.eos, cfg.eot, cfg.eom] {
        if !eos_token_ids.contains(&id) {
            eos_token_ids.push(id);
        }
    }
    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("kda".into(), Vec::new());
    layer_templates.insert("dsa".into(), Vec::new());
    let layer_schedule: Vec<String> = cfg.kinds[..cfg.n_trunk]
        .iter()
        .map(|k| match k {
            crate::glm53::config::LayerKind::Kda => "kda".into(),
            crate::glm53::config::LayerKind::Dsa => "dsa".into(),
        })
        .collect();
    let mut skip_prefixes = Vec::new();
    for mtp in cfg.n_trunk..cfg.n_layer {
        skip_prefixes.push(format!("blk.{mtp}."));
    }
    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "glm53-graph".into(),
        arch_family: crate::glm53::config::ARCH.into(),
        dims: ModelDims {
            vocab_size: cfg.vocab,
            hidden_size: cfg.hidden,
            num_layers: cfg.n_trunk,
            num_attention_heads: cfg.n_head,
            num_key_value_heads: 1,
            head_dim: cfg.key_dim,
            intermediate_size: if cfg.n_expert > 0 {
                cfg.ff_expert
            } else {
                cfg.ff_dense
            },
            rms_norm_eps: cfg.rms_eps,
            max_position_embeddings: cfg.context_length,
            eos_token_ids,
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: 1_000_000.0,
            partial_rotary_factor: 1.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd".into(),
            final_norm: "output_norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("output".into()),
            logit_scale: None,
            logit_softcap: None,
            embed_scale: None,
            embed_norm_eps: None,
        },
        skip_prefixes,
        layer_templates,
        layer_schedule,
    }
}

/// Builds a [`ModelGraphSpec`] metadata descriptor from a DeepSeek V4 Flash
/// [`crate::deepseek4::config::Config`] (GGUF `deepseek4` or oMLX
/// `deepseek_v4`).
///
/// The template entries match the tensor names consumed by
/// `Ds4GraphExec::extract_layer_names`.
pub fn deepseek4_spec_from_config(
    cfg: &crate::deepseek4::config::Config,
) -> ModelGraphSpec {
    let h = cfg.hidden;
    let eps = cfg.rms_eps;
    let make_ops = || {
        vec![
            GraphOp::RmsNorm {
                input: "x".into(),
                output: "attn_norm".into(),
                weight: "blk.{layer}.attn_norm.weight".into(),
                eps,
                zero_centered: false,
            },
            GraphOp::Linear {
                input: "attn_norm".into(),
                output: "q_a".into(),
                weight: "blk.{layer}.attn_q_a.weight".into(),
                bias: None,
                out_features: cfg.q_lora,
                in_features: h,
            },
            GraphOp::Linear {
                input: "q_a".into(),
                output: "q_b".into(),
                weight: "blk.{layer}.attn_q_b.weight".into(),
                bias: None,
                out_features: cfg.n_head * cfg.head_dim,
                in_features: cfg.q_lora,
            },
            GraphOp::Linear {
                input: "attn_norm".into(),
                output: "kv".into(),
                weight: "blk.{layer}.attn_kv.weight".into(),
                bias: None,
                out_features: cfg.head_dim,
                in_features: h,
            },
            GraphOp::Linear {
                input: "attn".into(),
                output: "out_a".into(),
                weight: "blk.{layer}.attn_output_a.weight".into(),
                bias: None,
                out_features: cfg.o_groups * cfg.o_lora,
                in_features: cfg.n_head * cfg.head_dim,
            },
            GraphOp::Linear {
                input: "out_a".into(),
                output: "out_b".into(),
                weight: "blk.{layer}.attn_output_b.weight".into(),
                bias: None,
                out_features: h,
                in_features: cfg.o_groups * cfg.o_lora,
            },
            GraphOp::RmsNorm {
                input: "x".into(),
                output: "ffn_norm".into(),
                weight: "blk.{layer}.ffn_norm.weight".into(),
                eps,
                zero_centered: false,
            },
            GraphOp::MoeBlock {
                input: "ffn_norm".into(),
                output: "ffn_out".into(),
                router_weight: "blk.{layer}.ffn_gate_inp.weight".into(),
                gate_weight: "blk.{layer}.ffn_gate_exps.weight".into(),
                up_weight: "blk.{layer}.ffn_up_exps.weight".into(),
                gate_up_weight: None,
                down_weight: "blk.{layer}.ffn_down_exps.weight".into(),
                num_experts: cfg.n_expert,
                top_k: cfg.n_expert_used,
                intermediate_size: cfg.ff_expert,
                norm_topk_prob: true,
                gelu: false,
                router_scale_weight: None,
                expert_scale_weight: None,
                shared_gate_weight: Some("blk.{layer}.ffn_gate_shexp.weight".into()),
                shared_up_weight: Some("blk.{layer}.ffn_up_shexp.weight".into()),
                shared_down_weight: Some("blk.{layer}.ffn_down_shexp.weight".into()),
                shared_expert_gate: None,
            },
        ]
    };
    let mut layer_templates = BTreeMap::new();
    let mut layer_schedule = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
        let ratio = cfg.compress_ratios.get(il).copied().unwrap_or(0);
        let tpl = match ratio {
            0 => "window",
            r => {
                let name = format!("compress{r}");
                if !layer_templates.contains_key(&name) {
                    layer_templates.insert(name.clone(), make_ops());
                }
                layer_schedule.push(name);
                continue;
            }
        };
        if !layer_templates.contains_key(tpl) {
            layer_templates.insert(tpl.into(), make_ops());
        }
        layer_schedule.push(tpl.into());
    }
    let partial =
        if cfg.head_dim > 0 { cfg.n_rot as f32 / cfg.head_dim as f32 } else { 1.0 };
    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "deepseek4-graph".into(),
        arch_family: crate::deepseek4::config::ARCH.into(),
        dims: ModelDims {
            vocab_size: cfg.vocab,
            hidden_size: h,
            num_layers: cfg.n_layer,
            num_attention_heads: cfg.n_head,
            num_key_value_heads: 1,
            head_dim: cfg.head_dim,
            intermediate_size: cfg.ff_expert,
            rms_norm_eps: eps,
            max_position_embeddings: cfg.context_length,
            eos_token_ids: vec![cfg.eos],
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: cfg.rope_base,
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
            embed_scale: None,
            embed_norm_eps: None,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule,
    }
}

/// Builds a [`ModelGraphSpec`] metadata descriptor from a Qwen3.8-Flash-Next /
/// Qwen4-35B-A3B [`crate::qwen4exp::config::Qwen4ExpConfig`] (GGUF `qwen4exp`).
///
/// The template entries match the tensor names consumed by
/// `Qwen4ExpGraphExec::extract_layer_names`.
pub fn qwen4exp_spec_from_config(
    cfg: &crate::qwen4exp::config::Qwen4ExpConfig,
) -> ModelGraphSpec {
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let nq = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let moe_op = || GraphOp::MoeBlock {
        input: "h".into(),
        output: "ffn_out".into(),
        router_weight: "blk.{layer}.ffn_gate_inp.weight".into(),
        gate_weight: "blk.{layer}.ffn_gate_exps.weight".into(),
        up_weight: "blk.{layer}.ffn_up_exps.weight".into(),
        gate_up_weight: None,
        down_weight: "blk.{layer}.ffn_down_exps.weight".into(),
        num_experts: cfg.num_experts,
        top_k: cfg.num_experts_per_tok,
        intermediate_size: cfg.moe_intermediate_size,
        norm_topk_prob: cfg.norm_topk_prob,
        gelu: false,
        router_scale_weight: None,
        expert_scale_weight: None,
        shared_gate_weight: (cfg.shared_expert_intermediate_size > 0)
            .then(|| "blk.{layer}.ffn_gate_shexp.weight".into()),
        shared_up_weight: (cfg.shared_expert_intermediate_size > 0)
            .then(|| "blk.{layer}.ffn_up_shexp.weight".into()),
        shared_down_weight: (cfg.shared_expert_intermediate_size > 0)
            .then(|| "blk.{layer}.ffn_down_shexp.weight".into()),
        shared_expert_gate: None,
    };
    let gdn_ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.hc_attn_norm.weight".into(),
            eps,
            zero_centered: true,
        },
        GraphOp::GqaAttention {
            q: "q".into(),
            k: "k".into(),
            v: "v".into(),
            output: "attn".into(),
            num_q_heads: cfg.linear_num_value_heads,
            num_kv_heads: cfg.linear_num_key_heads,
            head_dim: cfg.linear_value_head_dim,
            scale: None,
            sliding_window: None,
            logit_softcap: None,
            gate: None,
            kv_source_layer: None,
        },
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.hc_ffn_norm.weight".into(),
            eps,
            zero_centered: true,
        },
        moe_op(),
    ];
    let attn_ops = vec![
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.hc_attn_norm.weight".into(),
            eps,
            zero_centered: true,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "q".into(),
            weight: "blk.{layer}.attn_q.weight".into(),
            bias: None,
            out_features: nq * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "k".into(),
            weight: "blk.{layer}.attn_k.weight".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::Linear {
            input: "h".into(),
            output: "v".into(),
            weight: "blk.{layer}.attn_v.weight".into(),
            bias: None,
            out_features: nkv * hd,
            in_features: h,
        },
        GraphOp::QkNorm {
            q: "q".into(),
            k: "k".into(),
            v: None,
            q_weight: "blk.{layer}.attn_q_norm.weight".into(),
            k_weight: "blk.{layer}.attn_k_norm.weight".into(),
            head_dim: hd,
            num_q_heads: nq,
            num_kv_heads: nkv,
            eps,
            zero_centered: true,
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
            weight: "blk.{layer}.attn_output.weight".into(),
            bias: None,
            out_features: h,
            in_features: nq * hd,
        },
        GraphOp::RmsNorm {
            input: "x".into(),
            output: "h".into(),
            weight: "blk.{layer}.hc_ffn_norm.weight".into(),
            eps,
            zero_centered: true,
        },
        moe_op(),
    ];
    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("gdn".into(), gdn_ops);
    layer_templates.insert("full_attn".into(), attn_ops);
    let layer_schedule = cfg
        .layer_types
        .iter()
        .map(|lt| match lt {
            crate::qwen4exp::config::LayerType::LinearAttention => "gdn".into(),
            crate::qwen4exp::config::LayerType::FullAttention => "full_attn".into(),
        })
        .collect();
    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: "qwen4exp-graph".into(),
        arch_family: crate::qwen4exp::gguf::ARCH.into(),
        dims: ModelDims {
            vocab_size: cfg.vocab_size,
            hidden_size: h,
            num_layers: cfg.num_hidden_layers,
            num_attention_heads: nq,
            num_key_value_heads: nkv,
            head_dim: hd,
            intermediate_size: cfg.moe_intermediate_size,
            rms_norm_eps: eps,
            max_position_embeddings: cfg.max_position_embeddings,
            eos_token_ids: cfg.eos_token_id.as_vec(),
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: cfg.rope_parameters.rope_theta,
            partial_rotary_factor: cfg.rope_parameters.partial_rotary_factor,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd.weight".into(),
            final_norm: "output_hc_norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("output.weight".into()),
            logit_scale: None,
            logit_softcap: None,
            embed_scale: None,
            embed_norm_eps: None,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule,
    }
}

/// Builds a [`ModelGraphSpec`] metadata descriptor from an Inkling 2 /
/// Inkling 2 Loop [`crate::inkling2::config::Config`] (GGUF `inkling2_loop`
/// or `inkling2`).
pub fn inkling2_spec_from_config(
    cfg: &crate::inkling2::config::Config,
) -> ModelGraphSpec {
    let mut eos_token_ids = vec![cfg.eos];
    if cfg.pad != cfg.eos {
        eos_token_ids.push(cfg.pad);
    }
    let mut layer_templates = BTreeMap::new();
    layer_templates.insert("swa".into(), Vec::new());
    layer_templates.insert("global".into(), Vec::new());
    let layer_schedule = cfg
        .swa
        .iter()
        .map(|&is_swa| if is_swa { "swa".into() } else { "global".into() })
        .collect();
    ModelGraphSpec {
        schema_version: SCHEMA_VERSION,
        name: format!("{}-graph", cfg.arch),
        arch_family: cfg.arch.clone(),
        dims: ModelDims {
            vocab_size: cfg.vocab_unpadded,
            hidden_size: cfg.hidden,
            num_layers: cfg.n_phys,
            num_attention_heads: cfg.n_head.first().copied().unwrap_or(1),
            num_key_value_heads: cfg.n_head_kv.first().copied().unwrap_or(1),
            head_dim: cfg.head_dim,
            intermediate_size: cfg.ff_expert,
            rms_norm_eps: cfg.rms_eps,
            max_position_embeddings: cfg.context_length,
            eos_token_ids,
            tie_word_embeddings: false,
        },
        rope: RopeSpec {
            theta: 10_000.0,
            partial_rotary_factor: 0.0,
            traditional: false,
        },
        embeddings: EmbeddingsSpec {
            embed_tokens: "token_embd".into(),
            final_norm: "output_norm.weight".into(),
            final_norm_zero_centered: false,
            lm_head: Some("output".into()),
            logit_scale: None,
            logit_softcap: (cfg.final_logit_softcapping > 0.0)
                .then_some(cfg.final_logit_softcapping),
            embed_scale: None,
            embed_norm_eps: Some(cfg.rms_eps),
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
            embed_scale: None,
            embed_norm_eps: None,
        },
        skip_prefixes: vec![],
        layer_templates,
        layer_schedule: vec!["dense_sqrelu".into(); 2],
    }
}
