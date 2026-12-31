//! Strict static verifier for [`ModelGraphSpec`] with machine-readable
//! repair diagnostics for the self-wiring loop ([`crate::graph_ir::wire`]).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::gguf::{GgmlType, Gguf};
use crate::graph_ir::inspect::{collapse_layer_name, format_layer_ranges};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, SCHEMA_VERSION, StreamTopology, expand_layer_template,
    strip_weight_suffix,
};
use crate::safetensors::{Checkpoint, SafetensorsDType};

/// Inferred physical storage layout of a linear or embedding weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightStorage {
    /// Raw unquantized BF16 tensor (`[out, in]`).
    Bf16,
    /// MLX affine packed U32 codes + BF16 scales/biases (`bits ∈ {2, 3, 4, 5, 6, 8}`).
    Affine { bits: usize, group_size: usize },
    /// OCP MXFP8 (`F8_E4M3`/`U8`/`U32` codes + `U8` E8M0 scales, `group_size = 32`).
    Mxfp8,
    /// Raw GGUF block-quantized or float tensor identified by its GGUF type id.
    Gguf { type_id: u32 },
}

impl WeightStorage {
    /// Effective bit width after loading (native `2/3/4/5/6/8`-bit on Linux).
    pub fn effective_bits(self) -> Option<usize> {
        match self {
            Self::Bf16 => None,
            Self::Mxfp8 => Some(8),
            Self::Affine { bits, .. } => Some(bits),
            Self::Gguf { type_id } => GgmlType::from_id(type_id).map(|ty| {
                (ty.block_bytes() * 8).checked_div(ty.block_values()).unwrap_or(0)
            }),
        }
    }

    /// Returns the underlying [`GgmlType`] when backed by a GGUF tensor.
    pub fn ggml_type(self) -> Option<GgmlType> {
        match self {
            Self::Gguf { type_id } => GgmlType::from_id(type_id),
            _ => None,
        }
    }
}

/// Output of a successful [`validate_spec`] or [`validate_spec_gguf`] pass.
#[derive(Clone, Debug)]
pub struct ValidatedGraph {
    pub spec: ModelGraphSpec,
    /// Total distinct checkpoint entries consumed by the spec.
    pub consumed_tensors: usize,
    /// Total distinct checkpoint entries ignored via `skip_prefixes`.
    pub skipped_tensors: usize,
    /// Number of unique attention KV cache layers inferred from `GqaAttention` ops.
    pub num_kv_layers: usize,
    /// Number of recurrent Gated DeltaNet layers inferred from `GdnBlock` ops.
    pub num_gdn_layers: usize,
    /// Resolved storage layout for every expanded weight base in the checkpoint.
    pub weight_storage: BTreeMap<String, WeightStorage>,
}

/// One actionable validation error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidationError {
    SchemaVersion {
        found: u32,
        expected: u32,
    },
    ScheduleLength {
        found: usize,
        expected: usize,
    },
    EmptySchedule,
    UnknownTemplate {
        layer: usize,
        template: String,
    },
    InvalidDims {
        message: String,
    },
    MissingTensor {
        context: String,
        name: String,
    },
    ShapeMismatch {
        context: String,
        name: String,
        found: Vec<usize>,
        expected: String,
    },
    DTypeMismatch {
        context: String,
        name: String,
        found: String,
        expected: String,
    },
    UndefinedActivation {
        template: String,
        op_index: usize,
        op: String,
        name: String,
    },
    ActivationWidthMismatch {
        template: String,
        op_index: usize,
        op: String,
        name: String,
        found: usize,
        expected: usize,
    },
    UnconsumedTensors {
        total: usize,
        patterns: Vec<String>,
    },
    InvalidOp {
        context: String,
        message: String,
    },
}

impl ValidationError {
    /// One-line human/LLM-readable diagnostic.
    pub fn message(&self) -> String {
        match self {
            Self::SchemaVersion { found, expected } => {
                format!("schema_version is {found}, expected {expected}")
            }
            Self::ScheduleLength { found, expected } => {
                format!(
                    "layer_schedule length is {found}, expected dims.num_layers ({expected})"
                )
            }
            Self::EmptySchedule => {
                "dims.num_layers and layer_schedule must be non-empty".into()
            }
            Self::UnknownTemplate { layer, template } => {
                format!("layer {layer} references unknown template {template:?}")
            }
            Self::InvalidDims { message } => format!("invalid dims: {message}"),
            Self::MissingTensor { context, name } => {
                format!("{context}: missing tensor {name:?}")
            }
            Self::ShapeMismatch { context, name, found, expected } => {
                format!(
                    "{context}: tensor {name:?} has shape {found:?}, expected {expected}"
                )
            }
            Self::DTypeMismatch { context, name, found, expected } => {
                format!(
                    "{context}: tensor {name:?} has dtype {found}, expected {expected}"
                )
            }
            Self::UndefinedActivation { template, op_index, op, name } => {
                format!(
                    "template {template:?} op[{op_index}] ({op}): input activation {name:?} is not defined yet"
                )
            }
            Self::ActivationWidthMismatch {
                template,
                op_index,
                op,
                name,
                found,
                expected,
            } => {
                format!(
                    "template {template:?} op[{op_index}] ({op}): activation {name:?} has width {found}, expected {expected}"
                )
            }
            Self::UnconsumedTensors { total, patterns } => {
                format!(
                    "{total} checkpoint tensor(s) not consumed or matched by skip_prefixes: {}",
                    patterns.join(", ")
                )
            }
            Self::InvalidOp { context, message } => format!("{context}: {message}"),
        }
    }
}

/// Collection of errors returned when [`validate_spec`] fails.
#[derive(Clone, Debug, Default)]
pub struct ValidationReport {
    pub errors: Vec<ValidationError>,
}

impl ValidationReport {
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }

    /// Formats all errors as a concise, actionable repair prompt for a local LLM.
    pub fn to_repair_prompt(&self) -> String {
        let mut out = String::from(
            "The ModelGraphSpec failed strict static validation. Fix EVERY error below and reply with a single valid JSON ModelGraphSpec:\n",
        );
        for (i, err) in self.errors.iter().enumerate() {
            let _ = writeln!(out, "{}. {}", i + 1, err.message());
        }
        out
    }
}

/// Strictly validates `spec` against `ckpt`:
/// - `schema_version == 1` and non-empty schedule matching `dims.num_layers`
/// - every weight template exists with compatible shape & dtype across all layers
/// - 100% tensor coverage (every non-skipped tensor is consumed)
/// - symbolic activation SSA liveness and matching column dimensions
pub fn validate_spec(
    spec: &ModelGraphSpec,
    ckpt: &Checkpoint,
) -> Result<ValidatedGraph, ValidationReport> {
    let mut errors = Vec::new();
    let mut consumed = BTreeSet::new();
    let mut weight_storage = BTreeMap::new();

    if spec.schema_version != SCHEMA_VERSION {
        errors.push(ValidationError::SchemaVersion {
            found: spec.schema_version,
            expected: SCHEMA_VERSION,
        });
    }

    validate_dims(spec, &mut errors);

    if spec.dims.num_layers == 0 || spec.layer_schedule.is_empty() {
        errors.push(ValidationError::EmptySchedule);
    }
    if spec.layer_schedule.len() != spec.dims.num_layers {
        errors.push(ValidationError::ScheduleLength {
            found: spec.layer_schedule.len(),
            expected: spec.dims.num_layers,
        });
    }

    // Validate embeddings, final norm, and output head.
    let h = spec.dims.hidden_size;
    let vocab = spec.dims.vocab_size;
    check_linear_or_bf16(
        ckpt,
        "embeddings.embed_tokens",
        &spec.embeddings.embed_tokens,
        vocab,
        h,
        false,
        &mut consumed,
        &mut weight_storage,
        &mut errors,
    );
    check_norm_weight(
        ckpt,
        "embeddings.final_norm",
        &spec.embeddings.final_norm,
        h,
        &mut consumed,
        &mut errors,
    );
    if let Some(ref lm_head) = spec.embeddings.lm_head {
        check_linear_or_bf16(
            ckpt,
            "embeddings.lm_head",
            lm_head,
            vocab,
            h,
            false,
            &mut consumed,
            &mut weight_storage,
            &mut errors,
        );
    } else if !spec.dims.tie_word_embeddings {
        errors.push(ValidationError::InvalidDims {
            message:
                "embeddings.lm_head is null while dims.tie_word_embeddings is false"
                    .into(),
        });
    }

    // Static SSA check per template (once per unique template).
    for (tpl_name, ops) in &spec.layer_templates {
        check_template_ssa(tpl_name, ops, h, &mut errors);
    }

    // Expand every layer and validate every referenced tensor.
    let mut num_kv_layers = 0usize;
    let mut num_gdn_layers = 0usize;
    for (layer, tpl_name) in spec.layer_schedule.iter().enumerate() {
        let Some(ops) = spec.layer_templates.get(tpl_name) else {
            errors.push(ValidationError::UnknownTemplate {
                layer,
                template: tpl_name.clone(),
            });
            continue;
        };
        for (op_idx, op) in ops.iter().enumerate() {
            let ctx = format!("layer {layer} ({tpl_name}) op[{op_idx}]");
            match op {
                GraphOp::RmsNorm { weight, .. } => {
                    let full = expand_layer_template(weight, layer);
                    // Derive expected norm width from SSA? Here validate 1D float matching last dim.
                    let expected = infer_op_input_width(ops, op_idx, h).unwrap_or(h);
                    check_norm_weight(
                        ckpt,
                        &ctx,
                        &full,
                        expected,
                        &mut consumed,
                        &mut errors,
                    );
                }
                GraphOp::Linear { weight, bias, out_features, in_features, .. } => {
                    let full = expand_layer_template(weight, layer);
                    check_linear_or_bf16(
                        ckpt,
                        &ctx,
                        &full,
                        *out_features,
                        *in_features,
                        false,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    if let Some(b) = bias {
                        let full_b = expand_layer_template(b, layer);
                        check_1d_float(
                            ckpt,
                            &ctx,
                            &full_b,
                            *out_features,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::FusedLinear { outputs, weights, in_features, .. } => {
                    if outputs.len() != weights.len() || outputs.is_empty() {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: "fused_linear must have equal non-empty outputs and weights".into(),
                        });
                        continue;
                    }
                    let mut first_storage: Option<WeightStorage> = None;
                    for ((_, out_f), w) in outputs.iter().zip(weights.iter()) {
                        let full = expand_layer_template(w, layer);
                        if let Some(st) = check_linear_or_bf16(
                            ckpt,
                            &ctx,
                            &full,
                            *out_f,
                            *in_features,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        ) {
                            match first_storage {
                                None => first_storage = Some(st),
                                Some(prev) if prev != st => {
                                    errors.push(ValidationError::InvalidOp {
                                        context: ctx.clone(),
                                        message: format!(
                                            "fused_linear mixes storage {prev:?} and {st:?} for {full:?}"
                                        ),
                                    });
                                }
                                Some(_) => {}
                            }
                        }
                    }
                }
                GraphOp::Rope { freqs_weight, head_dim, .. } => {
                    if let Some(fw) = freqs_weight {
                        let full = expand_layer_template(fw, layer);
                        check_flat_float_opt_suffix(
                            ckpt,
                            &format!("{ctx}.rope_freqs"),
                            &full,
                            head_dim / 2,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::Scale { weight, .. } => {
                    if let Some(w) = weight {
                        let full = expand_layer_template(w, layer);
                        check_flat_float_opt_suffix(
                            ckpt,
                            &format!("{ctx}.scale"),
                            &full,
                            1,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::SiluMul { .. }
                | GraphOp::GeluMul { .. }
                | GraphOp::SigmoidMul { .. }
                | GraphOp::SquaredRelu { .. }
                | GraphOp::Add { .. } => {}
                GraphOp::SplitQGate { num_q_heads, head_dim, .. } => {
                    if *num_q_heads == 0 || *head_dim == 0 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid split_q_gate geometry num_q_heads={num_q_heads}, head_dim={head_dim}"
                            ),
                        });
                    }
                }
                GraphOp::Mamba2Block { .. } => {
                    errors.push(ValidationError::InvalidOp {
                        context: ctx,
                        message: "mamba2_block is supported for GGUF checkpoints only"
                            .into(),
                    });
                }
                GraphOp::GdnBlock {
                    qkv_weight,
                    gate_weight,
                    alpha_weight,
                    beta_weight,
                    out_weight,
                    conv_weight,
                    ssm_a,
                    dt_bias,
                    norm_weight,
                    k_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    ..
                } => {
                    num_gdn_layers += 1;
                    if *k_heads == 0
                        || *v_heads == 0
                        || *head_dim == 0
                        || *conv_kernel < 2
                        || !v_heads.is_multiple_of(*k_heads)
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: format!(
                                "invalid GDN geometry k_heads={k_heads}, v_heads={v_heads}, head_dim={head_dim}, conv_kernel={conv_kernel}"
                            ),
                        });
                        continue;
                    }
                    let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                    let v_dim = v_heads * head_dim;
                    for (tag, tpl, out_f, in_f) in [
                        ("qkv", qkv_weight, qkv_dim, h),
                        ("gate", gate_weight, v_dim, h),
                        ("alpha", alpha_weight, *v_heads, h),
                        ("beta", beta_weight, *v_heads, h),
                        ("out", out_weight, h, v_dim),
                    ] {
                        let full = expand_layer_template(tpl, layer);
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &full,
                            out_f,
                            in_f,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("conv", conv_weight, qkv_dim * conv_kernel),
                        ("ssm_a", ssm_a, *v_heads),
                        ("dt_bias", dt_bias, *v_heads),
                        ("norm", norm_weight, *head_dim),
                    ] {
                        let full = expand_layer_template(tpl, layer);
                        check_1d_or_flat_float(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &full,
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::QkNorm { q_weight, k_weight, head_dim, .. } => {
                    let qw = expand_layer_template(q_weight, layer);
                    check_norm_weight(
                        ckpt,
                        &ctx,
                        &qw,
                        *head_dim,
                        &mut consumed,
                        &mut errors,
                    );
                    if !k_weight.is_empty() {
                        let kw = expand_layer_template(k_weight, layer);
                        check_norm_weight(
                            ckpt,
                            &ctx,
                            &kw,
                            *head_dim,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::GqaAttention {
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    sliding_window,
                    kv_source_layer,
                    ..
                } => {
                    if let Some(src) = kv_source_layer {
                        if *src >= layer {
                            errors.push(ValidationError::InvalidOp {
                                context: ctx.clone(),
                                message: format!(
                                    "kv_source_layer {src} must precede layer {layer}"
                                ),
                            });
                        }
                    } else {
                        num_kv_layers += 1;
                    }
                    if *sliding_window == Some(0) {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "sliding_window must be > 0".into(),
                        });
                    }
                    if *num_kv_heads == 0
                        || *head_dim == 0
                        || !num_q_heads.is_multiple_of(*num_kv_heads)
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid GQA head geometry q={num_q_heads}, kv={num_kv_heads}, head_dim={head_dim}"
                            ),
                        });
                    }
                }
                GraphOp::MoeBlock {
                    router_weight,
                    gate_weight,
                    up_weight,
                    gate_up_weight,
                    down_weight,
                    num_experts,
                    top_k,
                    intermediate_size,
                    router_scale_weight,
                    expert_scale_weight,
                    shared_gate_weight,
                    shared_up_weight,
                    shared_down_weight,
                    shared_expert_gate,
                    ..
                } => {
                    if *num_experts == 0 || *top_k == 0 || *top_k > *num_experts {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: format!("invalid MoE config num_experts={num_experts}, top_k={top_k}"),
                        });
                    }
                    let rw = expand_layer_template(router_weight, layer);
                    check_linear_or_bf16(
                        ckpt,
                        &format!("{ctx}.router"),
                        &rw,
                        *num_experts,
                        h,
                        false,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    if let Some(gu) = gate_up_weight {
                        if !gate_weight.is_empty() || !up_weight.is_empty() {
                            errors.push(ValidationError::InvalidOp {
                                context: ctx.clone(),
                                message: "gate_up_weight cannot be combined with non-empty gate_weight or up_weight".into(),
                            });
                        } else {
                            let guw = expand_layer_template(gu, layer);
                            check_linear_or_bf16(
                                ckpt,
                                &format!("{ctx}.expert_gate_up"),
                                &guw,
                                2 * num_experts * intermediate_size,
                                h,
                                true,
                                &mut consumed,
                                &mut weight_storage,
                                &mut errors,
                            );
                        }
                    } else {
                        let gw = expand_layer_template(gate_weight, layer);
                        let uw = expand_layer_template(up_weight, layer);
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.expert_gate"),
                            &gw,
                            num_experts * intermediate_size,
                            h,
                            true,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.expert_up"),
                            &uw,
                            num_experts * intermediate_size,
                            h,
                            true,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    let dw = expand_layer_template(down_weight, layer);
                    check_linear_or_bf16(
                        ckpt,
                        &format!("{ctx}.expert_down"),
                        &dw,
                        num_experts * h,
                        *intermediate_size,
                        true,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    if let Some(rs) = router_scale_weight {
                        let rs_full = expand_layer_template(rs, layer);
                        check_norm_weight(
                            ckpt,
                            &format!("{ctx}.router_scale"),
                            &rs_full,
                            h,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(es) = expert_scale_weight {
                        let es_full = expand_layer_template(es, layer);
                        check_norm_weight(
                            ckpt,
                            &format!("{ctx}.expert_scale"),
                            &es_full,
                            *num_experts,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let (Some(sg), Some(su), Some(sd)) =
                        (shared_gate_weight, shared_up_weight, shared_down_weight)
                    {
                        let sg_full = expand_layer_template(sg, layer);
                        let su_full = expand_layer_template(su, layer);
                        let sd_full = expand_layer_template(sd, layer);
                        let shared_inter = infer_shared_inter(ckpt, &sg_full, h)
                            .unwrap_or(*intermediate_size);
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.shared_gate"),
                            &sg_full,
                            shared_inter,
                            h,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.shared_up"),
                            &su_full,
                            shared_inter,
                            h,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.shared_down"),
                            &sd_full,
                            h,
                            shared_inter,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    } else if shared_gate_weight.is_some()
                        || shared_up_weight.is_some()
                        || shared_down_weight.is_some()
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "shared_gate_weight, shared_up_weight, and shared_down_weight must all be set together".into(),
                        });
                    }
                    if let Some(seg) = shared_expert_gate {
                        let seg_full = expand_layer_template(seg, layer);
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.shared_expert_gate"),
                            &seg_full,
                            1,
                            h,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                }
                GraphOp::HyperConnect {
                    streams,
                    weights,
                    norm_weight,
                    retention_weight,
                    ..
                } => {
                    if *streams == 0 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "hyper_connect.streams must be > 0".into(),
                        });
                    }
                    for (wi, w) in weights.iter().enumerate() {
                        let full = expand_layer_template(w, layer);
                        check_ckpt_tensor_consumed(
                            ckpt,
                            &format!("{ctx}.hc_weight[{wi}]"),
                            &full,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(nw) = norm_weight {
                        let full = expand_layer_template(nw, layer);
                        check_norm_weight(
                            ckpt,
                            &format!("{ctx}.hc_norm"),
                            &full,
                            h,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(rw) = retention_weight {
                        let full = expand_layer_template(rw, layer);
                        check_flat_float_opt_suffix(
                            ckpt,
                            &format!("{ctx}.hc_retention"),
                            &full,
                            *streams,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::MlaAttention {
                    q_a_weight,
                    q_a_norm_weight,
                    q_b_weight,
                    kv_weight,
                    kv_norm_weight,
                    k_b_weight,
                    v_b_weight,
                    out_weight,
                    out_a_weight,
                    sinks_weight,
                    indexer_weights,
                    compressor_weights,
                    num_q_heads,
                    key_dim,
                    value_dim,
                    q_lora_rank,
                    kv_lora_rank,
                    o_lora_rank,
                    o_groups,
                    ..
                } => {
                    num_kv_layers += 1;
                    if *num_q_heads == 0
                        || *key_dim == 0
                        || *value_dim == 0
                        || *q_lora_rank == 0
                        || *kv_lora_rank == 0
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: format!(
                                "invalid MLA geometry num_q_heads={num_q_heads}, key_dim={key_dim}, value_dim={value_dim}, q_lora_rank={q_lora_rank}, kv_lora_rank={kv_lora_rank}"
                            ),
                        });
                    }
                    check_linear_or_bf16(
                        ckpt,
                        &format!("{ctx}.q_a"),
                        &expand_layer_template(q_a_weight, layer),
                        *q_lora_rank,
                        h,
                        false,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    check_norm_weight(
                        ckpt,
                        &format!("{ctx}.q_a_norm"),
                        &expand_layer_template(q_a_norm_weight, layer),
                        *q_lora_rank,
                        &mut consumed,
                        &mut errors,
                    );
                    check_linear_or_bf16(
                        ckpt,
                        &format!("{ctx}.q_b"),
                        &expand_layer_template(q_b_weight, layer),
                        num_q_heads * key_dim,
                        *q_lora_rank,
                        false,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    check_linear_or_bf16(
                        ckpt,
                        &format!("{ctx}.kv"),
                        &expand_layer_template(kv_weight, layer),
                        *kv_lora_rank,
                        h,
                        false,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    check_norm_weight(
                        ckpt,
                        &format!("{ctx}.kv_norm"),
                        &expand_layer_template(kv_norm_weight, layer),
                        *kv_lora_rank,
                        &mut consumed,
                        &mut errors,
                    );
                    if let Some(kb) = k_b_weight {
                        check_ckpt_tensor_consumed(
                            ckpt,
                            &format!("{ctx}.k_b"),
                            &expand_layer_template(kb, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(vb) = v_b_weight {
                        check_ckpt_tensor_consumed(
                            ckpt,
                            &format!("{ctx}.v_b"),
                            &expand_layer_template(vb, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(oa) = out_a_weight {
                        let out_a_rows = match (o_groups, o_lora_rank) {
                            (Some(g), Some(r)) if *g > 0 && *r > 0 => g * r,
                            _ => 0,
                        };
                        if out_a_rows > 0 {
                            check_linear_or_bf16(
                                ckpt,
                                &format!("{ctx}.out_a"),
                                &expand_layer_template(oa, layer),
                                out_a_rows,
                                num_q_heads * value_dim,
                                false,
                                &mut consumed,
                                &mut weight_storage,
                                &mut errors,
                            );
                            check_linear_or_bf16(
                                ckpt,
                                &format!("{ctx}.out"),
                                &expand_layer_template(out_weight, layer),
                                h,
                                out_a_rows,
                                false,
                                &mut consumed,
                                &mut weight_storage,
                                &mut errors,
                            );
                        } else {
                            check_ckpt_tensor_consumed(
                                ckpt,
                                &format!("{ctx}.out_a"),
                                &expand_layer_template(oa, layer),
                                &mut consumed,
                                &mut errors,
                            );
                            check_ckpt_tensor_consumed(
                                ckpt,
                                &format!("{ctx}.out"),
                                &expand_layer_template(out_weight, layer),
                                &mut consumed,
                                &mut errors,
                            );
                        }
                    } else {
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.out"),
                            &expand_layer_template(out_weight, layer),
                            h,
                            num_q_heads * value_dim,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    if let Some(sinks) = sinks_weight {
                        check_flat_float_opt_suffix(
                            ckpt,
                            &format!("{ctx}.sinks"),
                            &expand_layer_template(sinks, layer),
                            *num_q_heads,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    for (role, tpl) in indexer_weights {
                        check_ckpt_tensor_consumed(
                            ckpt,
                            &format!("{ctx}.indexer.{role}"),
                            &expand_layer_template(tpl, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    for (role, tpl) in compressor_weights {
                        check_ckpt_tensor_consumed(
                            ckpt,
                            &format!("{ctx}.compressor.{role}"),
                            &expand_layer_template(tpl, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::KdaBlock {
                    q_weight,
                    k_weight,
                    v_weight,
                    f_a_weight,
                    f_b_weight,
                    beta_weight,
                    g_a_weight,
                    g_b_weight,
                    out_weight,
                    q_conv_weight,
                    k_conv_weight,
                    v_conv_weight,
                    a_log_weight,
                    dt_bias_weight,
                    norm_weight,
                    heads,
                    head_dim,
                    conv_kernel,
                    ..
                } => {
                    num_gdn_layers += 1;
                    if *heads == 0 || *head_dim == 0 || *conv_kernel < 2 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid KDA geometry heads={heads}, head_dim={head_dim}, conv_kernel={conv_kernel}"
                            ),
                        });
                        continue;
                    }
                    let proj = heads * head_dim;
                    for (tag, tpl, out_f, in_f) in [
                        ("q", q_weight, proj, h),
                        ("k", k_weight, proj, h),
                        ("v", v_weight, proj, h),
                        ("out", out_weight, h, proj),
                    ] {
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl) in [
                        ("f_a", f_a_weight),
                        ("f_b", f_b_weight),
                        ("beta", beta_weight),
                        ("g_a", g_a_weight),
                        ("g_b", g_b_weight),
                    ] {
                        check_ckpt_tensor_consumed(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("q_conv", q_conv_weight, proj * conv_kernel),
                        ("k_conv", k_conv_weight, proj * conv_kernel),
                        ("v_conv", v_conv_weight, proj * conv_kernel),
                        ("a_log", a_log_weight, *heads),
                        ("dt_bias", dt_bias_weight, *heads),
                        ("norm", norm_weight, *head_dim),
                    ] {
                        check_flat_float_opt_suffix(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::QsaAttention {
                    q_weight,
                    k_weight,
                    v_weight,
                    o_weight,
                    q_norm_weight,
                    k_norm_weight,
                    indexer_q_weight,
                    indexer_k_weight,
                    indexer_q_norm_weight,
                    indexer_k_norm_weight,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    gated_q,
                    indexer_heads,
                    indexer_head_dim,
                    indexer_compress_ratio,
                    ..
                } => {
                    num_kv_layers += 1;
                    if *num_q_heads == 0
                        || *num_kv_heads == 0
                        || *head_dim == 0
                        || !num_q_heads.is_multiple_of(*num_kv_heads)
                        || *indexer_heads == 0
                        || *indexer_head_dim == 0
                        || *indexer_compress_ratio == 0
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid QSA geometry q={num_q_heads}, kv={num_kv_heads}, hd={head_dim}, idx_h={indexer_heads}, idx_d={indexer_head_dim}, ratio={indexer_compress_ratio}"
                            ),
                        });
                        continue;
                    }
                    let q_rows =
                        (if *gated_q { 2 } else { 1 }) * num_q_heads * head_dim;
                    let kv_rows = num_kv_heads * head_dim;
                    for (tag, tpl, out_f, in_f) in [
                        ("q", q_weight, q_rows, h),
                        ("k", k_weight, kv_rows, h),
                        ("v", v_weight, kv_rows, h),
                        ("o", o_weight, h, num_q_heads * head_dim),
                        (
                            "indexer_q",
                            indexer_q_weight,
                            indexer_heads * indexer_head_dim,
                            h,
                        ),
                        ("indexer_k", indexer_k_weight, *indexer_head_dim, h),
                    ] {
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("q_norm", q_norm_weight, *head_dim),
                        ("k_norm", k_norm_weight, *head_dim),
                        ("indexer_q_norm", indexer_q_norm_weight, *indexer_head_dim),
                        ("indexer_k_norm", indexer_k_norm_weight, *indexer_head_dim),
                    ] {
                        check_norm_weight(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::GdpBlock {
                    q_weight,
                    k_weight,
                    v_weight,
                    o_weight,
                    q_conv_weight,
                    k_conv_weight,
                    v_conv_weight,
                    gate_weight,
                    beta_weight,
                    decay_weight,
                    a_log_weight,
                    dt_bias_weight,
                    norm_weight,
                    qk_heads,
                    v_heads,
                    qk_head_dim,
                    v_head_dim,
                    conv_kernel,
                    num_householder,
                    ..
                } => {
                    num_gdn_layers += 1;
                    if *qk_heads == 0
                        || *v_heads == 0
                        || *qk_head_dim == 0
                        || *v_head_dim == 0
                        || *conv_kernel < 2
                        || *num_householder == 0
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid GDP geometry qk_heads={qk_heads}, v_heads={v_heads}, qk_head_dim={qk_head_dim}, v_head_dim={v_head_dim}, conv_kernel={conv_kernel}, num_householder={num_householder}"
                            ),
                        });
                        continue;
                    }
                    let q_dim = qk_heads * qk_head_dim;
                    let k_dim = num_householder * q_dim;
                    let o_dim = v_heads * v_head_dim;
                    let v_dim = num_householder * o_dim;
                    for (tag, tpl, out_f, in_f) in [
                        ("q", q_weight, q_dim, h),
                        ("k", k_weight, k_dim, h),
                        ("v", v_weight, v_dim, h),
                        ("o", o_weight, h, o_dim),
                        ("gate", gate_weight, o_dim, h),
                        ("beta", beta_weight, num_householder * v_heads, h),
                        ("decay", decay_weight, *v_heads, h),
                    ] {
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("q_conv", q_conv_weight, q_dim * conv_kernel),
                        ("k_conv", k_conv_weight, k_dim * conv_kernel),
                        ("v_conv", v_conv_weight, v_dim * conv_kernel),
                        ("a_log", a_log_weight, *v_heads),
                        ("dt_bias", dt_bias_weight, *v_heads),
                        ("norm", norm_weight, o_dim),
                    ] {
                        check_flat_float_opt_suffix(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::DsaAttention {
                    q_weight,
                    k_weight,
                    v_weight,
                    o_weight,
                    indexer_q_weight,
                    indexer_k_weight,
                    indexer_weights_proj,
                    indexer_q_norm_weight,
                    indexer_q_norm_bias,
                    indexer_k_norm_weight,
                    indexer_k_norm_bias,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    indexer_heads,
                    indexer_dim,
                    top_k,
                    ..
                } => {
                    num_kv_layers += 1;
                    if *num_q_heads == 0
                        || *num_kv_heads == 0
                        || *head_dim == 0
                        || !num_q_heads.is_multiple_of(*num_kv_heads)
                        || *indexer_heads == 0
                        || *indexer_dim == 0
                        || *top_k == 0
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid DSA geometry q={num_q_heads}, kv={num_kv_heads}, hd={head_dim}, idx_h={indexer_heads}, idx_d={indexer_dim}, top_k={top_k}"
                            ),
                        });
                        continue;
                    }
                    for (tag, tpl, out_f, in_f) in [
                        ("q", q_weight, num_q_heads * head_dim, h),
                        ("k", k_weight, num_kv_heads * head_dim, h),
                        ("v", v_weight, num_kv_heads * head_dim, h),
                        ("o", o_weight, h, num_q_heads * head_dim),
                        ("indexer_q", indexer_q_weight, indexer_heads * indexer_dim, h),
                        ("indexer_k", indexer_k_weight, *indexer_dim, h),
                        ("indexer_weights", indexer_weights_proj, *indexer_heads, h),
                    ] {
                        check_linear_or_bf16(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            false,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("indexer_q_norm_w", indexer_q_norm_weight, h),
                        ("indexer_q_norm_b", indexer_q_norm_bias, h),
                        ("indexer_k_norm_w", indexer_k_norm_weight, *indexer_dim),
                        ("indexer_k_norm_b", indexer_k_norm_bias, *indexer_dim),
                    ] {
                        check_flat_float_opt_suffix(
                            ckpt,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::ShortConv {
                    weight,
                    proj_weight,
                    channels,
                    kernel_size,
                    ..
                } => {
                    if *channels == 0 || *kernel_size < 2 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid short_conv geometry channels={channels}, kernel_size={kernel_size}"
                            ),
                        });
                        continue;
                    }
                    check_flat_float_opt_suffix(
                        ckpt,
                        &format!("{ctx}.weight"),
                        &expand_layer_template(weight, layer),
                        channels * kernel_size,
                        &mut consumed,
                        &mut errors,
                    );
                    if let Some(pw) = proj_weight {
                        check_ckpt_tensor_consumed(
                            ckpt,
                            &format!("{ctx}.proj"),
                            &expand_layer_template(pw, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::AttnResMix {
                    query_weight, block_size, hidden_size, ..
                } => {
                    if *block_size == 0 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "attn_res_mix.block_size must be > 0".into(),
                        });
                    }
                    let q_len = if *hidden_size > 0 { *hidden_size } else { h };
                    check_flat_float_opt_suffix(
                        ckpt,
                        &format!("{ctx}.query"),
                        &expand_layer_template(query_weight, layer),
                        q_len,
                        &mut consumed,
                        &mut errors,
                    );
                }
                GraphOp::PerLayerEmbedding {
                    table_weight,
                    key_weight,
                    value_weight,
                    norm_key_weight,
                    norm_query_weight,
                    norm_conv_weight,
                    conv_weight,
                    embed_dim,
                    ..
                } => {
                    if *embed_dim == 0 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "per_layer_embedding.embed_dim must be > 0".into(),
                        });
                    }
                    for (tag, opt) in [
                        ("table", table_weight),
                        ("key", key_weight),
                        ("value", value_weight),
                        ("norm_key", norm_key_weight),
                        ("norm_query", norm_query_weight),
                        ("norm_conv", norm_conv_weight),
                        ("conv", conv_weight),
                    ] {
                        if let Some(tpl) = opt {
                            check_ckpt_tensor_consumed(
                                ckpt,
                                &format!("{ctx}.{tag}"),
                                &expand_layer_template(tpl, layer),
                                &mut consumed,
                                &mut errors,
                            );
                        }
                    }
                }
            }
        }
    }

    // Check 100% tensor coverage.
    let mut skipped_tensors = 0usize;
    let mut unconsumed_names = Vec::new();
    for name in ckpt.names() {
        if consumed.contains(name) {
            continue;
        }
        if spec.skip_prefixes.iter().any(|p| name.starts_with(p)) {
            skipped_tensors += 1;
            continue;
        }
        unconsumed_names.push(name.to_string());
    }
    if !unconsumed_names.is_empty() {
        unconsumed_names.sort_unstable();
        let total = unconsumed_names.len();
        let patterns = group_unconsumed_patterns(&unconsumed_names);
        errors.push(ValidationError::UnconsumedTensors { total, patterns });
    }

    if errors.is_empty() {
        Ok(ValidatedGraph {
            spec: spec.clone(),
            consumed_tensors: consumed.len(),
            skipped_tensors,
            num_kv_layers,
            num_gdn_layers,
            weight_storage,
        })
    } else {
        Err(ValidationReport { errors })
    }
}

/// The recurrent cache uses whole state-width tiles. Reject impossible shapes
/// before either validation or loading computes tensor sizes from a sidecar.
pub(crate) fn supports_mamba2_block(
    dims: crate::kernels::mamba2::ScanDims,
    taps: usize,
) -> bool {
    if !dims.supported()
        || !(2..=crate::kernels::mamba2::MAX_CONV_KERNEL).contains(&taps)
    {
        return false;
    }
    let Some(inner) = dims.heads.checked_mul(dims.head_dim) else {
        return false;
    };
    inner.is_multiple_of(dims.state)
        && dims
            .groups
            .checked_mul(2 * dims.state)
            .and_then(|bc| bc.checked_add(inner))
            .and_then(|conv| conv.checked_add(inner))
            .and_then(|xzbc| xzbc.checked_add(dims.heads))
            .is_some_and(|width| u32::try_from(width).is_ok())
}

/// Strictly validates `spec` against a GGUF checkpoint: schema version, dims,
/// schedule, SSA liveness, ggml-order tensor shapes, float/quant types, and
/// 100% tensor coverage.
pub fn validate_spec_gguf(
    spec: &ModelGraphSpec,
    gguf: &Gguf,
) -> Result<ValidatedGraph, ValidationReport> {
    let mut errors = Vec::new();
    let mut consumed = BTreeSet::new();
    let mut weight_storage = BTreeMap::new();

    if spec.schema_version != SCHEMA_VERSION {
        errors.push(ValidationError::SchemaVersion {
            found: spec.schema_version,
            expected: SCHEMA_VERSION,
        });
    }
    validate_dims(spec, &mut errors);
    if spec.dims.num_layers == 0 || spec.layer_schedule.is_empty() {
        errors.push(ValidationError::EmptySchedule);
    }
    if spec.layer_schedule.len() != spec.dims.num_layers {
        errors.push(ValidationError::ScheduleLength {
            found: spec.layer_schedule.len(),
            expected: spec.dims.num_layers,
        });
    }

    let h = spec.dims.hidden_size;
    let vocab = spec.dims.vocab_size;
    check_gguf_matrix(
        gguf,
        "embeddings.embed_tokens",
        &spec.embeddings.embed_tokens,
        vocab,
        h,
        &mut consumed,
        &mut weight_storage,
        &mut errors,
    );
    check_gguf_float(
        gguf,
        "embeddings.final_norm",
        &spec.embeddings.final_norm,
        h,
        &mut consumed,
        &mut errors,
    );
    if let Some(ref lm_head) = spec.embeddings.lm_head {
        check_gguf_matrix(
            gguf,
            "embeddings.lm_head",
            lm_head,
            vocab,
            h,
            &mut consumed,
            &mut weight_storage,
            &mut errors,
        );
    } else if !spec.dims.tie_word_embeddings {
        errors.push(ValidationError::InvalidDims {
            message:
                "embeddings.lm_head is null while dims.tie_word_embeddings is false"
                    .into(),
        });
    }

    for (tpl_name, ops) in &spec.layer_templates {
        check_template_ssa(tpl_name, ops, h, &mut errors);
    }

    let mut num_kv_layers = 0usize;
    let mut num_gdn_layers = 0usize;
    for (layer, tpl_name) in spec.layer_schedule.iter().enumerate() {
        let Some(ops) = spec.layer_templates.get(tpl_name) else {
            errors.push(ValidationError::UnknownTemplate {
                layer,
                template: tpl_name.clone(),
            });
            continue;
        };
        for (op_idx, op) in ops.iter().enumerate() {
            let ctx = format!("layer {layer} ({tpl_name}) op[{op_idx}]");
            match op {
                GraphOp::RmsNorm { weight, .. } => {
                    let full = expand_layer_template(weight, layer);
                    let expected = infer_op_input_width(ops, op_idx, h).unwrap_or(h);
                    check_gguf_float(
                        gguf,
                        &ctx,
                        &full,
                        expected,
                        &mut consumed,
                        &mut errors,
                    );
                }
                GraphOp::Linear { weight, bias, out_features, in_features, .. } => {
                    let full = expand_layer_template(weight, layer);
                    check_gguf_matrix(
                        gguf,
                        &ctx,
                        &full,
                        *out_features,
                        *in_features,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    if let Some(b) = bias {
                        let full_b = expand_layer_template(b, layer);
                        check_gguf_float(
                            gguf,
                            &ctx,
                            &full_b,
                            *out_features,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::FusedLinear { outputs, weights, in_features, .. } => {
                    for ((_, out_f), w) in outputs.iter().zip(weights.iter()) {
                        let full = expand_layer_template(w, layer);
                        check_gguf_matrix(
                            gguf,
                            &ctx,
                            &full,
                            *out_f,
                            *in_features,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                }
                GraphOp::Rope { freqs_weight, head_dim, .. } => {
                    if let Some(fw) = freqs_weight {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.rope_freqs"),
                            &expand_layer_template(fw, layer),
                            head_dim / 2,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::Scale { weight, .. } => {
                    if let Some(w) = weight {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.scale"),
                            &expand_layer_template(w, layer),
                            1,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::SiluMul { .. }
                | GraphOp::GeluMul { .. }
                | GraphOp::SigmoidMul { .. }
                | GraphOp::SquaredRelu { .. }
                | GraphOp::Add { .. } => {}
                GraphOp::SplitQGate { num_q_heads, head_dim, .. } => {
                    if *num_q_heads == 0 || *head_dim == 0 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid split_q_gate geometry num_q_heads={num_q_heads}, head_dim={head_dim}"
                            ),
                        });
                    }
                }
                GraphOp::QkNorm { q_weight, k_weight, head_dim, .. } => {
                    check_gguf_float(
                        gguf,
                        &ctx,
                        &expand_layer_template(q_weight, layer),
                        *head_dim,
                        &mut consumed,
                        &mut errors,
                    );
                    if !k_weight.is_empty() {
                        check_gguf_float(
                            gguf,
                            &ctx,
                            &expand_layer_template(k_weight, layer),
                            *head_dim,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::GqaAttention {
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    sliding_window,
                    kv_source_layer,
                    ..
                } => {
                    if let Some(src) = kv_source_layer {
                        if *src >= layer {
                            errors.push(ValidationError::InvalidOp {
                                context: ctx.clone(),
                                message: format!(
                                    "kv_source_layer {src} must precede layer {layer}"
                                ),
                            });
                        }
                    } else {
                        num_kv_layers += 1;
                    }
                    if *sliding_window == Some(0) {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "sliding_window must be > 0".into(),
                        });
                    }
                    if *num_kv_heads == 0
                        || *head_dim == 0
                        || !num_q_heads.is_multiple_of(*num_kv_heads)
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid GQA head geometry q={num_q_heads}, kv={num_kv_heads}, head_dim={head_dim}"
                            ),
                        });
                    }
                }
                GraphOp::Mamba2Block {
                    in_weight,
                    conv_weight,
                    conv_bias,
                    ssm_a,
                    ssm_d,
                    dt_bias,
                    norm_weight,
                    out_weight,
                    heads,
                    head_dim,
                    groups,
                    state_size,
                    conv_kernel,
                    ..
                } => {
                    num_gdn_layers += 1;
                    let dims = crate::kernels::mamba2::ScanDims {
                        heads: *heads,
                        head_dim: *head_dim,
                        groups: *groups,
                        state: *state_size,
                    };
                    if !supports_mamba2_block(dims, *conv_kernel) {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid Mamba-2 geometry heads={heads}, head_dim={head_dim}, groups={groups}, state={state_size}, conv_kernel={conv_kernel}"
                            ),
                        });
                        continue;
                    }
                    let inner = heads * head_dim;
                    let conv_dim = inner + 2 * groups * state_size;
                    for (tag, tpl, out_f, in_f) in [
                        ("in", in_weight, inner + conv_dim + heads, h),
                        ("out", out_weight, h, inner),
                    ] {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("conv", conv_weight, conv_dim * conv_kernel),
                        ("conv_bias", conv_bias, conv_dim),
                        ("ssm_a", ssm_a, *heads),
                        ("ssm_d", ssm_d, *heads),
                        ("dt_bias", dt_bias, *heads),
                        ("norm", norm_weight, inner),
                    ] {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::GdnBlock {
                    qkv_weight,
                    gate_weight,
                    alpha_weight,
                    beta_weight,
                    out_weight,
                    conv_weight,
                    ssm_a,
                    dt_bias,
                    norm_weight,
                    k_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    ..
                } => {
                    num_gdn_layers += 1;
                    if *k_heads == 0
                        || *v_heads == 0
                        || *head_dim == 0
                        || *conv_kernel < 2
                        || !v_heads.is_multiple_of(*k_heads)
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid GDN geometry k_heads={k_heads}, v_heads={v_heads}, head_dim={head_dim}, conv_kernel={conv_kernel}"
                            ),
                        });
                        continue;
                    }
                    let qkv_dim = (2 * k_heads + v_heads) * head_dim;
                    let v_dim = v_heads * head_dim;
                    for (tag, tpl, out_f, in_f) in [
                        ("qkv", qkv_weight, qkv_dim, h),
                        ("gate", gate_weight, v_dim, h),
                        ("alpha", alpha_weight, *v_heads, h),
                        ("beta", beta_weight, *v_heads, h),
                        ("out", out_weight, h, v_dim),
                    ] {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("conv", conv_weight, qkv_dim * conv_kernel),
                        ("ssm_a", ssm_a, *v_heads),
                        ("dt_bias", dt_bias, *v_heads),
                        ("norm", norm_weight, *head_dim),
                    ] {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::MoeBlock {
                    router_weight,
                    gate_weight,
                    up_weight,
                    gate_up_weight,
                    down_weight,
                    num_experts,
                    top_k,
                    intermediate_size,
                    router_scale_weight,
                    expert_scale_weight,
                    shared_gate_weight,
                    shared_up_weight,
                    shared_down_weight,
                    shared_expert_gate,
                    relu2,
                    router_bias,
                    ..
                } => {
                    if *num_experts == 0 || *top_k == 0 || *top_k > *num_experts {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: format!(
                                "invalid MoE config num_experts={num_experts}, top_k={top_k}"
                            ),
                        });
                    }
                    if let Some(rb) = router_bias {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.router_bias"),
                            &expand_layer_template(rb, layer),
                            *num_experts,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    check_gguf_matrix(
                        gguf,
                        &format!("{ctx}.router"),
                        &expand_layer_template(router_weight, layer),
                        *num_experts,
                        h,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    if let Some(gu) = gate_up_weight {
                        if !gate_weight.is_empty() || !up_weight.is_empty() {
                            errors.push(ValidationError::InvalidOp {
                                context: ctx.clone(),
                                message: "gate_up_weight cannot be combined with non-empty gate_weight or up_weight".into(),
                            });
                        } else {
                            check_gguf_matrix(
                                gguf,
                                &format!("{ctx}.expert_gate_up"),
                                &expand_layer_template(gu, layer),
                                2 * num_experts * intermediate_size,
                                h,
                                &mut consumed,
                                &mut weight_storage,
                                &mut errors,
                            );
                        }
                    } else if *relu2 {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.expert_up"),
                            &expand_layer_template(up_weight, layer),
                            num_experts * intermediate_size,
                            h,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    } else {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.expert_gate"),
                            &expand_layer_template(gate_weight, layer),
                            num_experts * intermediate_size,
                            h,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.expert_up"),
                            &expand_layer_template(up_weight, layer),
                            num_experts * intermediate_size,
                            h,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    check_gguf_matrix(
                        gguf,
                        &format!("{ctx}.expert_down"),
                        &expand_layer_template(down_weight, layer),
                        num_experts * h,
                        *intermediate_size,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    if let Some(rs) = router_scale_weight {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.router_scale"),
                            &expand_layer_template(rs, layer),
                            h,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(es) = expert_scale_weight {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.expert_scale"),
                            &expand_layer_template(es, layer),
                            *num_experts,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if *relu2
                        && shared_gate_weight.is_none()
                        && let (Some(su), Some(sd)) =
                            (shared_up_weight, shared_down_weight)
                    {
                        let su_name = resolve_gguf_tensor_name(
                            gguf,
                            &expand_layer_template(su, layer),
                        );
                        let s_inter = gguf
                            .tensor(&su_name)
                            .map_or(*intermediate_size, |t| t.rows());
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.shared_up"),
                            &expand_layer_template(su, layer),
                            s_inter,
                            h,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.shared_down"),
                            &expand_layer_template(sd, layer),
                            h,
                            s_inter,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    if let (Some(sg), Some(su), Some(sd)) =
                        (shared_gate_weight, shared_up_weight, shared_down_weight)
                    {
                        let sg_name = resolve_gguf_tensor_name(
                            gguf,
                            &expand_layer_template(sg, layer),
                        );
                        let s_inter = gguf
                            .tensor(&sg_name)
                            .map_or(*intermediate_size, |t| t.rows());
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.shared_gate"),
                            &expand_layer_template(sg, layer),
                            s_inter,
                            h,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.shared_up"),
                            &expand_layer_template(su, layer),
                            s_inter,
                            h,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.shared_down"),
                            &expand_layer_template(sd, layer),
                            h,
                            s_inter,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    if let Some(seg) = shared_expert_gate {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.shared_expert_gate"),
                            &expand_layer_template(seg, layer),
                            1,
                            h,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                }
                GraphOp::HyperConnect {
                    streams,
                    weights,
                    norm_weight,
                    retention_weight,
                    ..
                } => {
                    if *streams == 0 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "hyper_connect.streams must be > 0".into(),
                        });
                    }
                    for (wi, w) in weights.iter().enumerate() {
                        check_gguf_tensor_consumed(
                            gguf,
                            &format!("{ctx}.hc_weight[{wi}]"),
                            &expand_layer_template(w, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(nw) = norm_weight {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.hc_norm"),
                            &expand_layer_template(nw, layer),
                            h,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(rw) = retention_weight {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.hc_retention"),
                            &expand_layer_template(rw, layer),
                            *streams,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::MlaAttention {
                    q_a_weight,
                    q_a_norm_weight,
                    q_b_weight,
                    kv_weight,
                    kv_norm_weight,
                    k_b_weight,
                    v_b_weight,
                    out_weight,
                    out_a_weight,
                    sinks_weight,
                    indexer_weights,
                    compressor_weights,
                    num_q_heads,
                    key_dim,
                    value_dim,
                    q_lora_rank,
                    kv_lora_rank,
                    o_lora_rank,
                    o_groups,
                    ..
                } => {
                    num_kv_layers += 1;
                    if *num_q_heads == 0
                        || *key_dim == 0
                        || *value_dim == 0
                        || *q_lora_rank == 0
                        || *kv_lora_rank == 0
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: format!(
                                "invalid MLA geometry num_q_heads={num_q_heads}, key_dim={key_dim}, value_dim={value_dim}, q_lora_rank={q_lora_rank}, kv_lora_rank={kv_lora_rank}"
                            ),
                        });
                    }
                    check_gguf_matrix(
                        gguf,
                        &format!("{ctx}.q_a"),
                        &expand_layer_template(q_a_weight, layer),
                        *q_lora_rank,
                        h,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    check_gguf_float(
                        gguf,
                        &format!("{ctx}.q_a_norm"),
                        &expand_layer_template(q_a_norm_weight, layer),
                        *q_lora_rank,
                        &mut consumed,
                        &mut errors,
                    );
                    check_gguf_matrix(
                        gguf,
                        &format!("{ctx}.q_b"),
                        &expand_layer_template(q_b_weight, layer),
                        num_q_heads * key_dim,
                        *q_lora_rank,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    check_gguf_matrix(
                        gguf,
                        &format!("{ctx}.kv"),
                        &expand_layer_template(kv_weight, layer),
                        *kv_lora_rank,
                        h,
                        &mut consumed,
                        &mut weight_storage,
                        &mut errors,
                    );
                    check_gguf_float(
                        gguf,
                        &format!("{ctx}.kv_norm"),
                        &expand_layer_template(kv_norm_weight, layer),
                        *kv_lora_rank,
                        &mut consumed,
                        &mut errors,
                    );
                    if let Some(kb) = k_b_weight {
                        check_gguf_tensor_consumed(
                            gguf,
                            &format!("{ctx}.k_b"),
                            &expand_layer_template(kb, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(vb) = v_b_weight {
                        check_gguf_tensor_consumed(
                            gguf,
                            &format!("{ctx}.v_b"),
                            &expand_layer_template(vb, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    if let Some(oa) = out_a_weight {
                        let out_a_rows = match (o_groups, o_lora_rank) {
                            (Some(g), Some(r)) if *g > 0 && *r > 0 => g * r,
                            _ => 0,
                        };
                        if out_a_rows > 0 {
                            check_gguf_matrix(
                                gguf,
                                &format!("{ctx}.out_a"),
                                &expand_layer_template(oa, layer),
                                out_a_rows,
                                num_q_heads * value_dim,
                                &mut consumed,
                                &mut weight_storage,
                                &mut errors,
                            );
                            check_gguf_matrix(
                                gguf,
                                &format!("{ctx}.out"),
                                &expand_layer_template(out_weight, layer),
                                h,
                                out_a_rows,
                                &mut consumed,
                                &mut weight_storage,
                                &mut errors,
                            );
                        } else {
                            check_gguf_tensor_consumed(
                                gguf,
                                &format!("{ctx}.out_a"),
                                &expand_layer_template(oa, layer),
                                &mut consumed,
                                &mut errors,
                            );
                            check_gguf_tensor_consumed(
                                gguf,
                                &format!("{ctx}.out"),
                                &expand_layer_template(out_weight, layer),
                                &mut consumed,
                                &mut errors,
                            );
                        }
                    } else {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.out"),
                            &expand_layer_template(out_weight, layer),
                            h,
                            num_q_heads * value_dim,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    if let Some(sinks) = sinks_weight {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.sinks"),
                            &expand_layer_template(sinks, layer),
                            *num_q_heads,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    for (role, tpl) in indexer_weights {
                        check_gguf_tensor_consumed(
                            gguf,
                            &format!("{ctx}.indexer.{role}"),
                            &expand_layer_template(tpl, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    for (role, tpl) in compressor_weights {
                        check_gguf_tensor_consumed(
                            gguf,
                            &format!("{ctx}.compressor.{role}"),
                            &expand_layer_template(tpl, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::KdaBlock {
                    q_weight,
                    k_weight,
                    v_weight,
                    f_a_weight,
                    f_b_weight,
                    beta_weight,
                    g_a_weight,
                    g_b_weight,
                    out_weight,
                    q_conv_weight,
                    k_conv_weight,
                    v_conv_weight,
                    a_log_weight,
                    dt_bias_weight,
                    norm_weight,
                    heads,
                    head_dim,
                    conv_kernel,
                    ..
                } => {
                    num_gdn_layers += 1;
                    if *heads == 0 || *head_dim == 0 || *conv_kernel < 2 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid KDA geometry heads={heads}, head_dim={head_dim}, conv_kernel={conv_kernel}"
                            ),
                        });
                        continue;
                    }
                    let proj = heads * head_dim;
                    for (tag, tpl, out_f, in_f) in [
                        ("q", q_weight, proj, h),
                        ("k", k_weight, proj, h),
                        ("v", v_weight, proj, h),
                        ("out", out_weight, h, proj),
                    ] {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl) in [
                        ("f_a", f_a_weight),
                        ("f_b", f_b_weight),
                        ("beta", beta_weight),
                        ("g_a", g_a_weight),
                        ("g_b", g_b_weight),
                    ] {
                        check_gguf_tensor_consumed(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("q_conv", q_conv_weight, proj * conv_kernel),
                        ("k_conv", k_conv_weight, proj * conv_kernel),
                        ("v_conv", v_conv_weight, proj * conv_kernel),
                        ("a_log", a_log_weight, *heads),
                        ("dt_bias", dt_bias_weight, *heads),
                        ("norm", norm_weight, *head_dim),
                    ] {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::QsaAttention {
                    q_weight,
                    k_weight,
                    v_weight,
                    o_weight,
                    q_norm_weight,
                    k_norm_weight,
                    indexer_q_weight,
                    indexer_k_weight,
                    indexer_q_norm_weight,
                    indexer_k_norm_weight,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    gated_q,
                    indexer_heads,
                    indexer_head_dim,
                    indexer_compress_ratio,
                    ..
                } => {
                    num_kv_layers += 1;
                    if *num_q_heads == 0
                        || *num_kv_heads == 0
                        || *head_dim == 0
                        || !num_q_heads.is_multiple_of(*num_kv_heads)
                        || *indexer_heads == 0
                        || *indexer_head_dim == 0
                        || *indexer_compress_ratio == 0
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid QSA geometry q={num_q_heads}, kv={num_kv_heads}, hd={head_dim}, idx_h={indexer_heads}, idx_d={indexer_head_dim}, ratio={indexer_compress_ratio}"
                            ),
                        });
                        continue;
                    }
                    let q_rows =
                        (if *gated_q { 2 } else { 1 }) * num_q_heads * head_dim;
                    let kv_rows = num_kv_heads * head_dim;
                    for (tag, tpl, out_f, in_f) in [
                        ("q", q_weight, q_rows, h),
                        ("k", k_weight, kv_rows, h),
                        ("v", v_weight, kv_rows, h),
                        ("o", o_weight, h, num_q_heads * head_dim),
                        (
                            "indexer_q",
                            indexer_q_weight,
                            indexer_heads * indexer_head_dim,
                            h,
                        ),
                        ("indexer_k", indexer_k_weight, *indexer_head_dim, h),
                    ] {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("q_norm", q_norm_weight, *head_dim),
                        ("k_norm", k_norm_weight, *head_dim),
                        ("indexer_q_norm", indexer_q_norm_weight, *indexer_head_dim),
                        ("indexer_k_norm", indexer_k_norm_weight, *indexer_head_dim),
                    ] {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::GdpBlock {
                    q_weight,
                    k_weight,
                    v_weight,
                    o_weight,
                    q_conv_weight,
                    k_conv_weight,
                    v_conv_weight,
                    gate_weight,
                    beta_weight,
                    decay_weight,
                    a_log_weight,
                    dt_bias_weight,
                    norm_weight,
                    qk_heads,
                    v_heads,
                    qk_head_dim,
                    v_head_dim,
                    conv_kernel,
                    num_householder,
                    ..
                } => {
                    num_gdn_layers += 1;
                    if *qk_heads == 0
                        || *v_heads == 0
                        || *qk_head_dim == 0
                        || *v_head_dim == 0
                        || *conv_kernel < 2
                        || *num_householder == 0
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid GDP geometry qk_heads={qk_heads}, v_heads={v_heads}, qk_head_dim={qk_head_dim}, v_head_dim={v_head_dim}, conv_kernel={conv_kernel}, num_householder={num_householder}"
                            ),
                        });
                        continue;
                    }
                    let q_dim = qk_heads * qk_head_dim;
                    let k_dim = num_householder * q_dim;
                    let o_dim = v_heads * v_head_dim;
                    let v_dim = num_householder * o_dim;
                    for (tag, tpl, out_f, in_f) in [
                        ("q", q_weight, q_dim, h),
                        ("k", k_weight, k_dim, h),
                        ("v", v_weight, v_dim, h),
                        ("o", o_weight, h, o_dim),
                        ("gate", gate_weight, o_dim, h),
                        ("beta", beta_weight, num_householder * v_heads, h),
                        ("decay", decay_weight, *v_heads, h),
                    ] {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("q_conv", q_conv_weight, q_dim * conv_kernel),
                        ("k_conv", k_conv_weight, k_dim * conv_kernel),
                        ("v_conv", v_conv_weight, v_dim * conv_kernel),
                        ("a_log", a_log_weight, *v_heads),
                        ("dt_bias", dt_bias_weight, *v_heads),
                        ("norm", norm_weight, o_dim),
                    ] {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::DsaAttention {
                    q_weight,
                    k_weight,
                    v_weight,
                    o_weight,
                    indexer_q_weight,
                    indexer_k_weight,
                    indexer_weights_proj,
                    indexer_q_norm_weight,
                    indexer_q_norm_bias,
                    indexer_k_norm_weight,
                    indexer_k_norm_bias,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    indexer_heads,
                    indexer_dim,
                    top_k,
                    ..
                } => {
                    num_kv_layers += 1;
                    if *num_q_heads == 0
                        || *num_kv_heads == 0
                        || *head_dim == 0
                        || !num_q_heads.is_multiple_of(*num_kv_heads)
                        || *indexer_heads == 0
                        || *indexer_dim == 0
                        || *top_k == 0
                    {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid DSA geometry q={num_q_heads}, kv={num_kv_heads}, hd={head_dim}, idx_h={indexer_heads}, idx_d={indexer_dim}, top_k={top_k}"
                            ),
                        });
                        continue;
                    }
                    for (tag, tpl, out_f, in_f) in [
                        ("q", q_weight, num_q_heads * head_dim, h),
                        ("k", k_weight, num_kv_heads * head_dim, h),
                        ("v", v_weight, num_kv_heads * head_dim, h),
                        ("o", o_weight, h, num_q_heads * head_dim),
                        ("indexer_q", indexer_q_weight, indexer_heads * indexer_dim, h),
                        ("indexer_k", indexer_k_weight, *indexer_dim, h),
                        ("indexer_weights", indexer_weights_proj, *indexer_heads, h),
                    ] {
                        check_gguf_matrix(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            out_f,
                            in_f,
                            &mut consumed,
                            &mut weight_storage,
                            &mut errors,
                        );
                    }
                    for (tag, tpl, len) in [
                        ("indexer_q_norm_w", indexer_q_norm_weight, h),
                        ("indexer_q_norm_b", indexer_q_norm_bias, h),
                        ("indexer_k_norm_w", indexer_k_norm_weight, *indexer_dim),
                        ("indexer_k_norm_b", indexer_k_norm_bias, *indexer_dim),
                    ] {
                        check_gguf_float(
                            gguf,
                            &format!("{ctx}.{tag}"),
                            &expand_layer_template(tpl, layer),
                            len,
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::ShortConv {
                    weight,
                    proj_weight,
                    channels,
                    kernel_size,
                    ..
                } => {
                    if *channels == 0 || *kernel_size < 2 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx,
                            message: format!(
                                "invalid short_conv geometry channels={channels}, kernel_size={kernel_size}"
                            ),
                        });
                        continue;
                    }
                    check_gguf_float(
                        gguf,
                        &format!("{ctx}.weight"),
                        &expand_layer_template(weight, layer),
                        channels * kernel_size,
                        &mut consumed,
                        &mut errors,
                    );
                    if let Some(pw) = proj_weight {
                        check_gguf_tensor_consumed(
                            gguf,
                            &format!("{ctx}.proj"),
                            &expand_layer_template(pw, layer),
                            &mut consumed,
                            &mut errors,
                        );
                    }
                }
                GraphOp::AttnResMix {
                    query_weight, block_size, hidden_size, ..
                } => {
                    if *block_size == 0 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "attn_res_mix.block_size must be > 0".into(),
                        });
                    }
                    let q_len = if *hidden_size > 0 { *hidden_size } else { h };
                    check_gguf_float(
                        gguf,
                        &format!("{ctx}.query"),
                        &expand_layer_template(query_weight, layer),
                        q_len,
                        &mut consumed,
                        &mut errors,
                    );
                }
                GraphOp::PerLayerEmbedding {
                    table_weight,
                    key_weight,
                    value_weight,
                    norm_key_weight,
                    norm_query_weight,
                    norm_conv_weight,
                    conv_weight,
                    embed_dim,
                    ..
                } => {
                    if *embed_dim == 0 {
                        errors.push(ValidationError::InvalidOp {
                            context: ctx.clone(),
                            message: "per_layer_embedding.embed_dim must be > 0".into(),
                        });
                    }
                    for (tag, opt) in [
                        ("table", table_weight),
                        ("key", key_weight),
                        ("value", value_weight),
                        ("norm_key", norm_key_weight),
                        ("norm_query", norm_query_weight),
                        ("norm_conv", norm_conv_weight),
                        ("conv", conv_weight),
                    ] {
                        if let Some(tpl) = opt {
                            check_gguf_tensor_consumed(
                                gguf,
                                &format!("{ctx}.{tag}"),
                                &expand_layer_template(tpl, layer),
                                &mut consumed,
                                &mut errors,
                            );
                        }
                    }
                }
            }
        }
    }

    let mut skipped_tensors = 0usize;
    let mut unconsumed_names = Vec::new();
    for info in &gguf.tensors {
        if consumed.contains(&info.name) {
            continue;
        }
        if spec.skip_prefixes.iter().any(|p| info.name.starts_with(p)) {
            skipped_tensors += 1;
            continue;
        }
        unconsumed_names.push(info.name.clone());
    }
    if !unconsumed_names.is_empty() {
        unconsumed_names.sort_unstable();
        let total = unconsumed_names.len();
        let patterns = group_unconsumed_patterns(&unconsumed_names);
        errors.push(ValidationError::UnconsumedTensors { total, patterns });
    }

    if errors.is_empty() {
        Ok(ValidatedGraph {
            spec: spec.clone(),
            consumed_tensors: consumed.len(),
            skipped_tensors,
            num_kv_layers,
            num_gdn_layers,
            weight_storage,
        })
    } else {
        Err(ValidationReport { errors })
    }
}

fn resolve_gguf_tensor_name(gguf: &Gguf, name: &str) -> String {
    if gguf.tensor(name).is_some() {
        name.to_string()
    } else {
        let with_w = format!("{name}.weight");
        if gguf.tensor(&with_w).is_some() { with_w } else { name.to_string() }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_gguf_matrix(
    gguf: &Gguf,
    ctx: &str,
    name: &str,
    out_features: usize,
    in_features: usize,
    consumed: &mut BTreeSet<String>,
    weight_storage: &mut BTreeMap<String, WeightStorage>,
    errors: &mut Vec<ValidationError>,
) {
    let resolved = resolve_gguf_tensor_name(gguf, name);
    let Some(info) = gguf.tensor(&resolved) else {
        errors.push(ValidationError::MissingTensor {
            context: ctx.into(),
            name: resolved,
        });
        return;
    };
    consumed.insert(resolved.clone());
    if info.row_len() != in_features || info.rows() != out_features {
        errors.push(ValidationError::ShapeMismatch {
            context: ctx.into(),
            name: resolved,
            found: info.dims.iter().map(|&d| d as usize).collect(),
            expected: format!("ggml [{in_features}, {out_features}]"),
        });
        return;
    }
    let base = strip_weight_suffix(&resolved);
    weight_storage
        .insert(base.to_string(), WeightStorage::Gguf { type_id: info.ty as u32 });
}

fn check_gguf_float(
    gguf: &Gguf,
    ctx: &str,
    name: &str,
    expected_len: usize,
    consumed: &mut BTreeSet<String>,
    errors: &mut Vec<ValidationError>,
) {
    let resolved = resolve_gguf_tensor_name(gguf, name);
    let Some(info) = gguf.tensor(&resolved) else {
        errors.push(ValidationError::MissingTensor {
            context: ctx.into(),
            name: resolved,
        });
        return;
    };
    consumed.insert(resolved.clone());
    if !matches!(info.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) {
        errors.push(ValidationError::DTypeMismatch {
            context: ctx.into(),
            name: resolved.clone(),
            found: info.ty.name().into(),
            expected: "F32 | F16 | BF16".into(),
        });
        return;
    }
    let total: usize = info.dims.iter().map(|&d| d as usize).product();
    if total != expected_len {
        errors.push(ValidationError::ShapeMismatch {
            context: ctx.into(),
            name: resolved,
            found: info.dims.iter().map(|&d| d as usize).collect(),
            expected: format!("{expected_len} elements"),
        });
    }
}

fn check_1d_or_flat_float(
    ckpt: &Checkpoint,
    ctx: &str,
    name: &str,
    expected_len: usize,
    consumed: &mut BTreeSet<String>,
    errors: &mut Vec<ValidationError>,
) {
    let Some(meta) = ckpt.meta(name) else {
        errors.push(ValidationError::MissingTensor {
            context: ctx.into(),
            name: name.into(),
        });
        return;
    };
    consumed.insert(name.into());
    if !matches!(
        meta.dtype,
        SafetensorsDType::BF16 | SafetensorsDType::F16 | SafetensorsDType::F32
    ) {
        errors.push(ValidationError::DTypeMismatch {
            context: ctx.into(),
            name: name.into(),
            found: format!("{:?}", meta.dtype),
            expected: "BF16 | F16 | F32".into(),
        });
        return;
    }
    let total: usize = meta.shape.iter().product();
    if total != expected_len {
        errors.push(ValidationError::ShapeMismatch {
            context: ctx.into(),
            name: name.into(),
            found: meta.shape.clone(),
            expected: format!("{expected_len} elements"),
        });
    }
}

fn validate_dims(spec: &ModelGraphSpec, errors: &mut Vec<ValidationError>) {
    let d = &spec.dims;
    if d.vocab_size == 0
        || d.hidden_size == 0
        || d.head_dim == 0
        || d.max_position_embeddings == 0
    {
        errors.push(ValidationError::InvalidDims {
            message: "vocab_size, hidden_size, head_dim, and max_position_embeddings must be > 0".into(),
        });
    }
    if d.num_attention_heads == 0
        || d.num_key_value_heads == 0
        || !d.num_attention_heads.is_multiple_of(d.num_key_value_heads)
    {
        errors.push(ValidationError::InvalidDims {
            message: format!(
                "num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({})",
                d.num_attention_heads, d.num_key_value_heads
            ),
        });
    }
    if !(0.0 < spec.rope.partial_rotary_factor
        && spec.rope.partial_rotary_factor <= 1.0)
    {
        errors.push(ValidationError::InvalidDims {
            message: format!(
                "rope.partial_rotary_factor ({}) must be in (0.0, 1.0]",
                spec.rope.partial_rotary_factor
            ),
        });
    }
    match &spec.stream_topology {
        StreamTopology::SingleStream => {}
        StreamTopology::HyperConnect { streams } => {
            if *streams == 0 {
                errors.push(ValidationError::InvalidDims {
                    message: "stream_topology.hyper_connect.streams must be > 0".into(),
                });
            }
        }
        StreamTopology::WideResidual { streams, .. } => {
            if *streams == 0 {
                errors.push(ValidationError::InvalidDims {
                    message: "stream_topology.wide_residual.streams must be > 0".into(),
                });
            }
        }
        StreamTopology::LoopAttnRes { num_blocks, visit_schedule } => {
            if *num_blocks == 0 || visit_schedule.is_empty() {
                errors.push(ValidationError::InvalidDims {
                    message: "stream_topology.loop_attn_res requires num_blocks > 0 and non-empty visit_schedule".into(),
                });
            }
        }
    }
}

/// Checks SSA liveness and column dimensions for one layer template.
fn check_template_ssa(
    tpl_name: &str,
    ops: &[GraphOp],
    hidden_size: usize,
    errors: &mut Vec<ValidationError>,
) {
    let mut env: BTreeMap<String, usize> = BTreeMap::new();
    env.insert("x".into(), hidden_size);

    for (idx, op) in ops.iter().enumerate() {
        let op_name = op_tag(op);
        match op {
            GraphOp::RmsNorm { input, output, .. } => {
                if let Some(w) =
                    require_act(&env, tpl_name, idx, op_name, input, None, errors)
                {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::Linear { input, output, out_features, in_features, .. } => {
                require_act(
                    &env,
                    tpl_name,
                    idx,
                    op_name,
                    input,
                    Some(*in_features),
                    errors,
                );
                env.insert(output.clone(), *out_features);
            }
            GraphOp::FusedLinear { input, outputs, in_features, .. } => {
                require_act(
                    &env,
                    tpl_name,
                    idx,
                    op_name,
                    input,
                    Some(*in_features),
                    errors,
                );
                for (out_name, out_f) in outputs {
                    env.insert(out_name.clone(), *out_f);
                }
            }
            GraphOp::QkNorm {
                q, k, v, head_dim, num_q_heads, num_kv_heads, ..
            } => {
                require_act(
                    &env,
                    tpl_name,
                    idx,
                    op_name,
                    q,
                    Some(num_q_heads * head_dim),
                    errors,
                );
                if !k.is_empty() {
                    require_act(
                        &env,
                        tpl_name,
                        idx,
                        op_name,
                        k,
                        Some(num_kv_heads * head_dim),
                        errors,
                    );
                }
                if let Some(v_name) = v {
                    require_act(
                        &env,
                        tpl_name,
                        idx,
                        op_name,
                        v_name,
                        Some(num_kv_heads * head_dim),
                        errors,
                    );
                }
            }
            GraphOp::Rope { q, k, head_dim, num_q_heads, num_kv_heads, .. } => {
                require_act(
                    &env,
                    tpl_name,
                    idx,
                    op_name,
                    q,
                    Some(num_q_heads * head_dim),
                    errors,
                );
                if !k.is_empty() {
                    require_act(
                        &env,
                        tpl_name,
                        idx,
                        op_name,
                        k,
                        Some(num_kv_heads * head_dim),
                        errors,
                    );
                }
            }
            GraphOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                let qw = num_q_heads * head_dim;
                require_act(&env, tpl_name, idx, op_name, input, Some(2 * qw), errors);
                env.insert(q.clone(), qw);
                env.insert(gate.clone(), qw);
            }
            GraphOp::GqaAttention {
                q,
                k,
                v,
                output,
                num_q_heads,
                num_kv_heads,
                head_dim,
                gate,
                kv_source_layer,
                ..
            } => {
                let qw = num_q_heads * head_dim;
                let kvw = num_kv_heads * head_dim;
                require_act(&env, tpl_name, idx, op_name, q, Some(qw), errors);
                if kv_source_layer.is_none() {
                    require_act(&env, tpl_name, idx, op_name, k, Some(kvw), errors);
                    require_act(&env, tpl_name, idx, op_name, v, Some(kvw), errors);
                }
                if let Some(g) = gate {
                    require_act(&env, tpl_name, idx, op_name, g, Some(qw), errors);
                }
                env.insert(output.clone(), qw);
            }
            GraphOp::SiluMul { gate, up, output }
            | GraphOp::GeluMul { gate, up, output } => {
                let gw = require_act(&env, tpl_name, idx, op_name, gate, None, errors);
                let uw = require_act(&env, tpl_name, idx, op_name, up, gw, errors);
                if let Some(w) = gw.or(uw) {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::SigmoidMul { input, gate, output } => {
                let iw = require_act(&env, tpl_name, idx, op_name, input, None, errors);
                let gw = require_act(&env, tpl_name, idx, op_name, gate, iw, errors);
                if let Some(w) = iw.or(gw) {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::SquaredRelu { input, output, .. } => {
                if let Some(w) =
                    require_act(&env, tpl_name, idx, op_name, input, None, errors)
                {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::GdnBlock { input, output, .. }
            | GraphOp::Mamba2Block { input, output, .. } => {
                require_act(
                    &env,
                    tpl_name,
                    idx,
                    op_name,
                    input,
                    Some(hidden_size),
                    errors,
                );
                env.insert(output.clone(), hidden_size);
            }
            GraphOp::Add { a, b, output } => {
                let aw = require_act(&env, tpl_name, idx, op_name, a, None, errors);
                let bw = require_act(&env, tpl_name, idx, op_name, b, aw, errors);
                if let Some(w) = aw.or(bw) {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::Scale { input, output, .. } => {
                if let Some(w) =
                    require_act(&env, tpl_name, idx, op_name, input, None, errors)
                {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::MoeBlock { input, output, .. } => {
                require_act(
                    &env,
                    tpl_name,
                    idx,
                    op_name,
                    input,
                    Some(hidden_size),
                    errors,
                );
                env.insert(output.clone(), hidden_size);
            }
            GraphOp::HyperConnect { input, output, .. } => {
                if let Some(w) =
                    require_act(&env, tpl_name, idx, op_name, input, None, errors)
                {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::MlaAttention { input, output, .. }
            | GraphOp::KdaBlock { input, output, .. }
            | GraphOp::QsaAttention { input, output, .. }
            | GraphOp::GdpBlock { input, output, .. }
            | GraphOp::DsaAttention { input, output, .. }
            | GraphOp::AttnResMix { input, output, .. }
            | GraphOp::PerLayerEmbedding { input, output, .. } => {
                require_act(
                    &env,
                    tpl_name,
                    idx,
                    op_name,
                    input,
                    Some(hidden_size),
                    errors,
                );
                env.insert(output.clone(), hidden_size);
            }
            GraphOp::ShortConv { input, output, channels, .. } => {
                require_act(
                    &env,
                    tpl_name,
                    idx,
                    op_name,
                    input,
                    Some(*channels),
                    errors,
                );
                env.insert(output.clone(), *channels);
            }
        }
    }

    if let Some(&x_width) = env.get("x")
        && x_width != hidden_size
    {
        errors.push(ValidationError::ActivationWidthMismatch {
            template: tpl_name.into(),
            op_index: ops.len(),
            op: "layer_output".into(),
            name: "x".into(),
            found: x_width,
            expected: hidden_size,
        });
    }
}

fn require_act(
    env: &BTreeMap<String, usize>,
    template: &str,
    op_index: usize,
    op: &str,
    name: &str,
    expected: Option<usize>,
    errors: &mut Vec<ValidationError>,
) -> Option<usize> {
    let Some(&found) = env.get(name) else {
        errors.push(ValidationError::UndefinedActivation {
            template: template.into(),
            op_index,
            op: op.into(),
            name: name.into(),
        });
        return None;
    };
    if let Some(exp) = expected
        && found != exp
    {
        errors.push(ValidationError::ActivationWidthMismatch {
            template: template.into(),
            op_index,
            op: op.into(),
            name: name.into(),
            found,
            expected: exp,
        });
    }
    Some(found)
}

fn infer_op_input_width(
    ops: &[GraphOp],
    target_idx: usize,
    hidden_size: usize,
) -> Option<usize> {
    let mut env = BTreeMap::new();
    env.insert("x".to_string(), hidden_size);
    for (idx, op) in ops.iter().enumerate() {
        if idx == target_idx {
            return match op {
                GraphOp::RmsNorm { input, .. } => env.get(input).copied(),
                _ => None,
            };
        }
        match op {
            GraphOp::RmsNorm { input, output, .. }
            | GraphOp::Scale { input, output, .. } => {
                if let Some(&w) = env.get(input) {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::Linear { output, out_features, .. } => {
                env.insert(output.clone(), *out_features);
            }
            GraphOp::FusedLinear { outputs, .. } => {
                for (name, w) in outputs {
                    env.insert(name.clone(), *w);
                }
            }
            GraphOp::SplitQGate { q, gate, num_q_heads, head_dim, .. } => {
                let w = num_q_heads * head_dim;
                env.insert(q.clone(), w);
                env.insert(gate.clone(), w);
            }
            GraphOp::GqaAttention { output, num_q_heads, head_dim, .. } => {
                env.insert(output.clone(), num_q_heads * head_dim);
            }
            GraphOp::SiluMul { gate, output, .. }
            | GraphOp::GeluMul { gate, output, .. } => {
                if let Some(&w) = env.get(gate) {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::SigmoidMul { input, output, .. }
            | GraphOp::SquaredRelu { input, output, .. } => {
                if let Some(&w) = env.get(input) {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::GdnBlock { output, .. } | GraphOp::Mamba2Block { output, .. } => {
                env.insert(output.clone(), hidden_size);
            }
            GraphOp::Add { a, output, .. } => {
                if let Some(&w) = env.get(a) {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::MoeBlock { output, .. }
            | GraphOp::MlaAttention { output, .. }
            | GraphOp::KdaBlock { output, .. }
            | GraphOp::QsaAttention { output, .. }
            | GraphOp::GdpBlock { output, .. }
            | GraphOp::DsaAttention { output, .. }
            | GraphOp::AttnResMix { output, .. }
            | GraphOp::PerLayerEmbedding { output, .. } => {
                env.insert(output.clone(), hidden_size);
            }
            GraphOp::HyperConnect { input, output, .. } => {
                if let Some(&w) = env.get(input) {
                    env.insert(output.clone(), w);
                }
            }
            GraphOp::ShortConv { output, channels, .. } => {
                env.insert(output.clone(), *channels);
            }
            GraphOp::Rope { .. } | GraphOp::QkNorm { .. } => {}
        }
    }
    None
}

fn infer_shared_inter(
    ckpt: &Checkpoint,
    base_or_weight: &str,
    h: usize,
) -> Option<usize> {
    let base = strip_weight_suffix(base_or_weight);
    let w_name = format!("{base}.weight");
    let meta = ckpt.meta(&w_name)?;
    if meta.shape.len() == 2 && h > 0 { Some(meta.shape[0]) } else { None }
}

fn check_flat_float_opt_suffix(
    ckpt: &Checkpoint,
    ctx: &str,
    name: &str,
    expected_len: usize,
    consumed: &mut BTreeSet<String>,
    errors: &mut Vec<ValidationError>,
) {
    let resolved = if ckpt.meta(name).is_some() {
        name.to_string()
    } else {
        let with_suffix = format!("{name}.weight");
        if ckpt.meta(&with_suffix).is_some() {
            with_suffix
        } else {
            errors.push(ValidationError::MissingTensor {
                context: ctx.into(),
                name: name.into(),
            });
            return;
        }
    };
    check_1d_or_flat_float(ckpt, ctx, &resolved, expected_len, consumed, errors);
}

fn check_norm_weight(
    ckpt: &Checkpoint,
    ctx: &str,
    name: &str,
    expected_len: usize,
    consumed: &mut BTreeSet<String>,
    errors: &mut Vec<ValidationError>,
) {
    let resolved = if ckpt.meta(name).is_some() {
        name.to_string()
    } else {
        let with_suffix = format!("{name}.weight");
        if ckpt.meta(&with_suffix).is_some() {
            with_suffix
        } else {
            errors.push(ValidationError::MissingTensor {
                context: ctx.into(),
                name: name.into(),
            });
            return;
        }
    };
    check_1d_float(ckpt, ctx, &resolved, expected_len, consumed, errors);
}

fn check_1d_float(
    ckpt: &Checkpoint,
    ctx: &str,
    name: &str,
    expected_len: usize,
    consumed: &mut BTreeSet<String>,
    errors: &mut Vec<ValidationError>,
) {
    let Some(meta) = ckpt.meta(name) else {
        errors.push(ValidationError::MissingTensor {
            context: ctx.into(),
            name: name.into(),
        });
        return;
    };
    consumed.insert(name.to_string());
    if !matches!(
        meta.dtype,
        SafetensorsDType::BF16 | SafetensorsDType::F16 | SafetensorsDType::F32
    ) {
        errors.push(ValidationError::DTypeMismatch {
            context: ctx.into(),
            name: name.into(),
            found: format!("{:?}", meta.dtype),
            expected: "BF16, F16, or F32".into(),
        });
    }
    if meta.shape != [expected_len] {
        errors.push(ValidationError::ShapeMismatch {
            context: ctx.into(),
            name: name.into(),
            found: meta.shape.clone(),
            expected: format!("[{expected_len}]"),
        });
    }
}

/// Validates a linear or embedding weight in either MLX affine form
/// (`{base}.weight`, `{base}.scales`, `{base}.biases`) or raw BF16 (`{base}.weight`).
/// When `allow_3d` is true, leading dims are flattened (`[E, out_e, in]` -> `[E * out_e, in]`).
#[allow(clippy::too_many_arguments)]
fn check_linear_or_bf16(
    ckpt: &Checkpoint,
    ctx: &str,
    base_or_weight: &str,
    out_features: usize,
    in_features: usize,
    allow_3d: bool,
    consumed: &mut BTreeSet<String>,
    weight_storage: &mut BTreeMap<String, WeightStorage>,
    errors: &mut Vec<ValidationError>,
) -> Option<WeightStorage> {
    let base = strip_weight_suffix(base_or_weight);
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.scales");
    let b_name = format!("{base}.biases");

    let Some(wm) = ckpt.meta(&w_name) else {
        errors
            .push(ValidationError::MissingTensor { context: ctx.into(), name: w_name });
        return None;
    };

    let (sm_opt, bm_opt) = (ckpt.meta(&s_name), ckpt.meta(&b_name));
    if let Some(sm) = sm_opt
        && bm_opt.is_none()
        && sm.dtype == SafetensorsDType::U8
    {
        // OCP MXFP8: codes (`U8` / `F8E4M3` [.., K] or `U32` [.., K/4]) + `U8` E8M0 scales [.., K/32].
        consumed.insert(w_name.clone());
        consumed.insert(s_name.clone());
        let valid_rank =
            if allow_3d { wm.shape.len() >= 2 } else { wm.shape.len() == 2 };
        if !valid_rank {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: w_name,
                found: wm.shape.clone(),
                expected: format!("[{out_features}, {in_features}] (MXFP8)"),
            });
            return None;
        }
        let w_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
        let w_cols = *wm.shape.last().unwrap_or(&0);
        if w_rows != out_features {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: w_name.clone(),
                found: wm.shape.clone(),
                expected: format!("leading product {out_features} (got {w_rows})"),
            });
        }
        let cols_ok = match &wm.dtype {
            SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => w_cols == in_features,
            SafetensorsDType::U32 => {
                in_features.is_multiple_of(4) && w_cols == in_features / 4
            }
            other => {
                errors.push(ValidationError::DTypeMismatch {
                    context: ctx.into(),
                    name: w_name.clone(),
                    found: format!("{other:?}"),
                    expected: "U8, F8E4M3, or U32 (MXFP8)".into(),
                });
                return None;
            }
        };
        if !cols_ok {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: w_name,
                found: wm.shape.clone(),
                expected: format!(
                    "[{out_features}, {in_features}] (U8/F8E4M3) or [{out_features}, {}] (U32)",
                    in_features / 4
                ),
            });
            return None;
        }
        let s_rows: usize = sm.shape[..sm.shape.len() - 1].iter().product();
        let s_cols = *sm.shape.last().unwrap_or(&0);
        if !in_features.is_multiple_of(32)
            || s_rows != out_features
            || s_cols != in_features / 32
        {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: s_name,
                found: sm.shape.clone(),
                expected: format!(
                    "[{out_features}, {}] (MXFP8 gs=32)",
                    in_features / 32
                ),
            });
            return None;
        }
        let storage = WeightStorage::Mxfp8;
        weight_storage.insert(base.to_string(), storage);
        return Some(storage);
    }
    if sm_opt.is_some() || bm_opt.is_some() {
        consumed.insert(w_name.clone());
        let Some(sm) = sm_opt else {
            errors.push(ValidationError::MissingTensor {
                context: ctx.into(),
                name: s_name,
            });
            return None;
        };
        let Some(bm) = bm_opt else {
            errors.push(ValidationError::MissingTensor {
                context: ctx.into(),
                name: b_name,
            });
            return None;
        };
        consumed.insert(s_name.clone());
        consumed.insert(b_name.clone());

        if wm.dtype != SafetensorsDType::U32 {
            errors.push(ValidationError::DTypeMismatch {
                context: ctx.into(),
                name: w_name.clone(),
                found: format!("{:?}", wm.dtype),
                expected: "U32".into(),
            });
            return None;
        }
        if !matches!(sm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16) {
            errors.push(ValidationError::DTypeMismatch {
                context: ctx.into(),
                name: s_name.clone(),
                found: format!("{:?}", sm.dtype),
                expected: "BF16 | F16".into(),
            });
            return None;
        }
        if !matches!(bm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16) {
            errors.push(ValidationError::DTypeMismatch {
                context: ctx.into(),
                name: b_name.clone(),
                found: format!("{:?}", bm.dtype),
                expected: "BF16 | F16".into(),
            });
            return None;
        }
        let valid_rank =
            if allow_3d { wm.shape.len() >= 2 } else { wm.shape.len() == 2 };
        if !valid_rank {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: w_name,
                found: wm.shape.clone(),
                expected: format!("[{out_features}, in_packed]"),
            });
            return None;
        }
        let w_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
        let w_cols = *wm.shape.last().unwrap_or(&0);
        if w_rows != out_features {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: w_name.clone(),
                found: wm.shape.clone(),
                expected: format!("leading product {out_features} (got {w_rows})"),
            });
        }
        let bits = if in_features > 0
            && w_cols > 0
            && (32 * w_cols).is_multiple_of(in_features)
            && matches!((32 * w_cols) / in_features, 2 | 3 | 4 | 5 | 6 | 8)
        {
            (32 * w_cols) / in_features
        } else {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: w_name,
                found: wm.shape.clone(),
                expected: format!(
                    "[{out_features}, in_features*bits/32] for bits in {{2,3,4,5,6,8}} (in={in_features})"
                ),
            });
            return None;
        };
        if sm.shape != bm.shape || sm.shape.len() != wm.shape.len() {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: s_name,
                found: sm.shape.clone(),
                expected: format!("matching rank with {b_name} {:?}", bm.shape),
            });
            return None;
        }
        let s_rows: usize = sm.shape[..sm.shape.len() - 1].iter().product();
        let s_cols = *sm.shape.last().unwrap_or(&0);
        if s_rows != w_rows || s_cols == 0 || !in_features.is_multiple_of(s_cols) {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: s_name,
                found: sm.shape.clone(),
                expected: format!("[{out_features}, {in_features}/group_size]"),
            });
            return None;
        }
        let group_size = in_features / s_cols;
        if !group_size.is_power_of_two() || group_size < 8 {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: s_name,
                found: sm.shape.clone(),
                expected: format!("power-of-two group_size >= 8 (got {group_size})"),
            });
            return None;
        }
        let storage = WeightStorage::Affine { bits, group_size };
        weight_storage.insert(base.to_string(), storage);
        Some(storage)
    } else {
        consumed.insert(w_name.clone());
        if !matches!(
            wm.dtype,
            SafetensorsDType::BF16 | SafetensorsDType::F16 | SafetensorsDType::F32
        ) {
            errors.push(ValidationError::DTypeMismatch {
                context: ctx.into(),
                name: w_name.clone(),
                found: format!("{:?}", wm.dtype),
                expected: "BF16 | F16 | F32 (or U32 with .scales/.biases)".into(),
            });
            return None;
        }
        let valid_rank =
            if allow_3d { wm.shape.len() >= 2 } else { wm.shape.len() == 2 };
        if !valid_rank {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: w_name,
                found: wm.shape.clone(),
                expected: format!("[{out_features}, {in_features}]"),
            });
            return None;
        }
        let rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
        let cols = *wm.shape.last().unwrap_or(&0);
        if rows != out_features || cols != in_features {
            errors.push(ValidationError::ShapeMismatch {
                context: ctx.into(),
                name: w_name,
                found: wm.shape.clone(),
                expected: format!("[{out_features}, {in_features}]"),
            });
            return None;
        }
        let storage = WeightStorage::Bf16;
        weight_storage.insert(base.to_string(), storage);
        Some(storage)
    }
}

fn group_unconsumed_patterns(names: &[String]) -> Vec<String> {
    let mut layer_groups: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut plain = Vec::new();
    for name in names {
        if let Some((pattern, idx)) = collapse_layer_name(name) {
            layer_groups.entry(pattern).or_default().insert(idx);
        } else {
            plain.push(name.clone());
        }
    }
    let mut out = plain;
    for (pattern, set) in layer_groups {
        out.push(format!("{pattern} [layers={}]", format_layer_ranges(&set)));
    }
    if out.len() > 24 {
        let extra = out.len() - 24;
        out.truncate(24);
        out.push(format!("... (+{extra} more patterns)"));
    }
    out
}

fn check_ckpt_tensor_consumed(
    ckpt: &Checkpoint,
    ctx: &str,
    name: &str,
    consumed: &mut BTreeSet<String>,
    errors: &mut Vec<ValidationError>,
) {
    if ckpt.meta(name).is_some() {
        consumed.insert(name.to_string());
        return;
    }
    let base = strip_weight_suffix(name);
    let mut found = false;
    for suffix in [".weight", ".scales", ".biases"] {
        let cand = format!("{base}{suffix}");
        if ckpt.meta(&cand).is_some() {
            consumed.insert(cand);
            found = true;
        }
    }
    if !found {
        errors.push(ValidationError::MissingTensor {
            context: ctx.into(),
            name: name.into(),
        });
    }
}

fn check_gguf_tensor_consumed(
    gguf: &Gguf,
    ctx: &str,
    name: &str,
    consumed: &mut BTreeSet<String>,
    errors: &mut Vec<ValidationError>,
) {
    let resolved = resolve_gguf_tensor_name(gguf, name);
    if gguf.tensor(&resolved).is_some() {
        consumed.insert(resolved);
    } else {
        errors.push(ValidationError::MissingTensor {
            context: ctx.into(),
            name: resolved,
        });
    }
}

fn op_tag(op: &GraphOp) -> &'static str {
    match op {
        GraphOp::RmsNorm { .. } => "rms_norm",
        GraphOp::Linear { .. } => "linear",
        GraphOp::FusedLinear { .. } => "fused_linear",
        GraphOp::Rope { .. } => "rope",
        GraphOp::QkNorm { .. } => "qk_norm",
        GraphOp::SplitQGate { .. } => "split_q_gate",
        GraphOp::GqaAttention { .. } => "gqa_attention",
        GraphOp::SiluMul { .. } => "silu_mul",
        GraphOp::GeluMul { .. } => "gelu_mul",
        GraphOp::SigmoidMul { .. } => "sigmoid_mul",
        GraphOp::SquaredRelu { .. } => "squared_relu",
        GraphOp::GdnBlock { .. } => "gdn_block",
        GraphOp::Mamba2Block { .. } => "mamba2_block",
        GraphOp::Add { .. } => "add",
        GraphOp::Scale { .. } => "scale",
        GraphOp::MoeBlock { .. } => "moe_block",
        GraphOp::HyperConnect { .. } => "hyper_connect",
        GraphOp::MlaAttention { .. } => "mla_attention",
        GraphOp::KdaBlock { .. } => "kda_block",
        GraphOp::QsaAttention { .. } => "qsa_attention",
        GraphOp::GdpBlock { .. } => "gdp_block",
        GraphOp::DsaAttention { .. } => "dsa_attention",
        GraphOp::ShortConv { .. } => "short_conv",
        GraphOp::AttnResMix { .. } => "attn_res_mix",
        GraphOp::PerLayerEmbedding { .. } => "per_layer_embedding",
    }
}
