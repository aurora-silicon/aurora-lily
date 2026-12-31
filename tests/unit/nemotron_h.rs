use std::collections::BTreeMap;

use super::*;
use crate::graph_ir::spec::GraphOp;

/// Nemotron 3.5 Lightning's metadata (unsloth's GGUF), the MTP block last.
fn lightning_meta() -> BTreeMap<String, Value> {
    let k = |s: &str| format!("{ARCH}.{s}");
    let kinds = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
    let mut kv: Vec<Value> =
        kinds.chars().map(|c| Value::U32(if c == '*' { 2 } else { 0 })).collect();
    let mut ff: Vec<Value> =
        kinds.chars().map(|c| Value::U32(if c == 'E' { 1856 } else { 0 })).collect();
    kv.push(Value::U32(2));
    ff.push(Value::U32(1856));
    let mut m = BTreeMap::new();
    m.insert("general.architecture".into(), Value::Str(ARCH.into()));
    m.insert(
        "general.name".into(),
        Value::Str("Nvidia-Nemotron-3.5-Lightning-30B-A3B".into()),
    );
    m.insert(k("block_count"), Value::U32(53));
    m.insert(k("nextn_predict_layers"), Value::U32(1));
    m.insert(k("context_length"), Value::U32(1 << 20));
    m.insert(k("embedding_length"), Value::U32(2688));
    m.insert(k("feed_forward_length"), Value::Array(ff));
    m.insert(k("attention.head_count"), Value::U32(32));
    m.insert(k("attention.head_count_kv"), Value::Array(kv));
    m.insert(k("attention.key_length"), Value::U32(128));
    m.insert(k("attention.value_length"), Value::U32(128));
    m.insert(k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5));
    m.insert(k("rope.freq_base"), Value::F32(10_000.0));
    m.insert(k("expert_count"), Value::U32(128));
    m.insert(k("expert_used_count"), Value::U32(6));
    m.insert(k("expert_group_count"), Value::U32(1));
    m.insert(k("expert_group_used_count"), Value::U32(1));
    m.insert(k("expert_feed_forward_length"), Value::U32(1856));
    m.insert(k("expert_shared_feed_forward_length"), Value::U32(3712));
    m.insert(k("expert_weights_norm"), Value::Bool(true));
    m.insert(k("expert_weights_scale"), Value::F32(2.5));
    m.insert(k("ssm.conv_kernel"), Value::U32(4));
    m.insert(k("ssm.state_size"), Value::U32(128));
    m.insert(k("ssm.group_count"), Value::U32(8));
    m.insert(k("ssm.inner_size"), Value::U32(4096));
    m.insert(k("ssm.time_step_rank"), Value::U32(64));
    m.insert("tokenizer.ggml.eos_token_id".into(), Value::U32(11));
    m
}

#[test]
fn lightning_config_reads_layer_kinds_and_shapes() {
    let c = Config::from_metadata(&lightning_meta(), 131_072).unwrap();
    assert_eq!((c.n_layer, c.n_mtp), (52, 1));
    let count = |k| c.kinds.iter().filter(|&&x| x == k).count();
    assert_eq!(count(LayerKind::Mamba), 23);
    assert_eq!(count(LayerKind::Moe), 23);
    assert_eq!(count(LayerKind::Attention), 6);
    assert_eq!(c.kinds[5], LayerKind::Attention);
    assert_eq!(
        (c.ssm_heads, c.ssm_head_dim, c.ssm_groups, c.ssm_state),
        (64, 64, 8, 128)
    );
    assert_eq!(
        (c.n_expert, c.n_expert_used, c.ff_expert, c.ff_shared),
        (128, 6, 1856, 3712)
    );
    assert!(c.expert_norm && c.expert_scale == 2.5);
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim, c.eos), (32, 2, 128, 11));
}

#[test]
fn unsupported_metadata_is_refused() {
    let mut m = lightning_meta();
    m.insert(format!("{ARCH}.expert_gating_func"), Value::U32(1));
    assert!(Config::from_metadata(&m, 131_072).is_err());
    let mut m = lightning_meta();
    m.insert(format!("{ARCH}.moe_latent_size"), Value::U32(1024));
    assert!(Config::from_metadata(&m, 131_072).is_err());
    let mut m = lightning_meta();
    m.insert(format!("{ARCH}.ssm.state_size"), Value::U32(100));
    assert!(Config::from_metadata(&m, 131_072).is_err());
}

#[test]
fn graph_and_loader_reject_unsupported_mamba_geometry() {
    use crate::graph_ir::validate::supports_mamba2_block;
    use crate::kernels::mamba2::ScanDims;

    let d = ScanDims { heads: 64, head_dim: 64, groups: 8, state: 128 };
    assert!(supports_mamba2_block(d, 4));
    for taps in [0, 1, 9] {
        assert!(!supports_mamba2_block(d, taps));
    }
    for state in [0, 16, 96, 288] {
        assert!(!supports_mamba2_block(ScanDims { state, ..d }, 4));
    }
    for heads in [0, 63, usize::MAX - 7] {
        assert!(!supports_mamba2_block(ScanDims { heads, ..d }, 4));
    }
}

#[test]
fn lightning_spec_wires_three_templates_without_rope() {
    let c = Config::from_metadata(&lightning_meta(), 131_072).unwrap();
    let spec = crate::graph_ir::presets::nemotron_h_spec_from_config(&c);
    assert_eq!(spec.layer_schedule.len(), 52);
    assert_eq!(spec.layer_schedule[0], "mamba");
    assert_eq!(spec.layer_schedule[1], "moe");
    assert_eq!(spec.layer_schedule[5], "attn");
    assert_eq!(spec.skip_prefixes, vec!["blk.52.".to_string()]);
    let ops: Vec<&GraphOp> = spec.layer_templates.values().flatten().collect();
    assert!(!ops.iter().any(|op| matches!(op, GraphOp::Rope { .. })));
    assert!(ops.iter().any(|op| matches!(
        op,
        GraphOp::MoeBlock {
            relu2: true,
            sigmoid_router: true,
            routed_scaling_factor: Some(2.5),
            norm_topk_prob: true,
            ..
        }
    )));
    assert!(ops.iter().any(|op| matches!(
        op,
        GraphOp::Mamba2Block {
            heads: 64,
            head_dim: 64,
            groups: 8,
            state_size: 128,
            ..
        }
    )));
    // The spec survives its JSON form (lily-graph.json).
    let json = serde_json::to_string(&spec).unwrap();
    let back: crate::graph_ir::spec::ModelGraphSpec =
        serde_json::from_str(&json).unwrap();
    assert_eq!(back, spec);
}
