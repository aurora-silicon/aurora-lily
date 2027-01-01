//! `config.json` parsing, on the four-layer conversion's config with the
//! vision tower (`tests/goldens/qwen4exp_config_l4_vision.json`, the file the
//! converter's `--vision-only` wrote) and edits of it.

use serde_json::{Value, json};

use super::*;

const FIXTURE: &str = include_str!("../../goldens/qwen4exp_config_l4_vision.json");

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("fixture json")
}

fn parse(v: &Value) -> Result<Qwen4ExpConfig> {
    Qwen4ExpConfig::from_json(&serde_json::to_vec(v).unwrap())
}

fn error_of(v: &Value) -> String {
    let Err(err) = parse(v) else { panic!("expected the config to be rejected") };
    format!("{err:#}")
}

#[test]
fn the_tower_carrying_config_parses_to_a_vision_config() {
    let cfg = parse(&fixture()).expect("fixture parses");
    let v = cfg.vision.as_ref().expect("lily.vision is set");
    assert_eq!(
        *v,
        VisionConfig {
            depth: 27,
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            in_channels: 3,
            num_position_embeddings: 2304,
            out_hidden_size: 2560,
            hidden_act: "gelu_pytorch_tanh".to_string(),
            deepstack_visual_indexes: vec![],
            image_token_id: 248056,
            video_token_id: 248057,
            vision_start_token_id: 248053,
            vision_end_token_id: 248054,
            tensors: 333,
        }
    );
    assert_eq!(v.head_dim(), 72);
    assert_eq!(v.patch_dim(), 3 * 2 * 16 * 16);
    assert_eq!(v.merge_dim(), 4 * 1152);
    assert_eq!(v.expected_tensors(), 333);
    assert_eq!(cfg.rope_parameters.mrope_section.as_deref(), Some(MROPE_SECTION));
    assert_eq!(cfg.rope_parameters.mrope_interleaved, Some(true));
    // The text side is untouched by the tower.
    assert_eq!(cfg.num_hidden_layers, 4);
    assert!(cfg.mtp.is_some());
}

#[test]
fn a_config_without_the_lily_vision_block_has_no_tower() {
    // The pre-item-2 shape: vision_config still present, no lily.vision.
    let mut v = fixture();
    v["lily"]["vision"] = Value::Null;
    let cfg = parse(&v).expect("parses");
    assert!(cfg.vision.is_none());

    // The converter's --no-vision output: tower keys stripped, prefix dropped.
    let mut v = fixture();
    v["lily"]["vision"] = Value::Null;
    v["lily"]["dropped"] = json!(["model.visual."]);
    let obj = v.as_object_mut().unwrap();
    for key in [
        "vision_config",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ] {
        obj.remove(key);
    }
    let cfg = parse(&v).expect("parses");
    assert!(cfg.vision.is_none());
    // The mrope keys are still read for text-only configs.
    assert_eq!(cfg.rope_parameters.mrope_section.as_deref(), Some(MROPE_SECTION));
}

#[test]
fn the_top_level_quantization_block_is_ignored() {
    // The converter writes an MLX-style block for the Hugging Face Hub's
    // parameter count; only lily.quantization drives the loader.
    let mut v = fixture();
    v["quantization"] = json!({"group_size": 32, "bits": 8, "mode": "affine"});
    let cfg = parse(&v).expect("parses");
    assert_eq!((cfg.quantization.bits, cfg.quantization.group_size), (4, 64));
}

#[test]
fn a_config_without_the_q8_flags_keeps_the_q4_storage_policy() {
    // Every checkpoint converted before `--q8-dense` existed.
    let cfg = parse(&fixture()).expect("fixture parses");
    assert_eq!(cfg.storage, StoragePolicy::Q4);
}

#[test]
fn the_q8_flags_select_8_bit_dense_and_embedding_storage() {
    use Q8Group::*;
    let mut v = fixture();
    v["lily"]["quantization"]["q8_dense"] = json!(true);
    let cfg = parse(&v).expect("parses");
    assert_eq!(cfg.storage, StoragePolicy::q8(&[Attn, Gdn, Shared, Head]));
    assert_eq!(cfg.storage.bits(Embed), 4);
    v["lily"]["quantization"]["q8_embed"] = json!(true);
    let cfg = parse(&v).expect("parses");
    assert_eq!(cfg.storage, StoragePolicy::q8(&Q8Group::ALL));
    // The default width of the rest (the experts) is unchanged.
    assert_eq!((cfg.quantization.bits, cfg.quantization.group_size), (4, 64));

    let mut v = fixture();
    v["lily"]["quantization"]["q8_embed"] = json!(true);
    assert_eq!(parse(&v).expect("parses").storage, StoragePolicy::q8(&[Embed]));
}

#[test]
fn q8_groups_selects_any_subset() {
    use Q8Group::*;
    let mut v = fixture();
    v["lily"]["quantization"]["q8_groups"] = json!(["attn", "head", "embed"]);
    let s = parse(&v).expect("parses").storage;
    assert_eq!(s, StoragePolicy::q8(&[Attn, Head, Embed]));
    assert_eq!(s.q8_groups(), [Attn, Head, Embed]);
    assert_eq!(
        Q8Group::ALL.map(|g| s.bits(g)),
        [8, 4, 4, 8, 8],
        "attn gdn shared head embed"
    );
    // Order in the list does not matter; the set does.
    v["lily"]["quantization"]["q8_groups"] = json!(["embed", "attn", "head"]);
    assert_eq!(parse(&v).expect("parses").storage, s);
    v["lily"]["quantization"]["q8_groups"] = json!(["gdn"]);
    assert_eq!(parse(&v).expect("parses").storage, StoragePolicy::q8(&[Gdn]));
}

#[test]
fn q8_groups_rejects_unknown_repeated_or_doubly_specified_groups() {
    let mut v = fixture();
    v["lily"]["quantization"]["q8_groups"] = json!(["attn", "experts"]);
    assert!(error_of(&v).contains("unknown group \"experts\""), "{}", error_of(&v));
    v["lily"]["quantization"]["q8_groups"] = json!(["head", "head"]);
    assert!(error_of(&v).contains("twice"), "{}", error_of(&v));
    v["lily"]["quantization"]["q8_groups"] = json!(["head"]);
    v["lily"]["quantization"]["q8_embed"] = json!(true);
    assert!(
        error_of(&v).contains("both q8_groups and q8_dense/q8_embed"),
        "{}",
        error_of(&v)
    );
}

#[test]
fn draft_q4_keeps_the_trunk_groups_and_marks_the_draft_path() {
    use Q8Group::*;
    let mut v = fixture();
    v["lily"]["quantization"]["q8_groups"] = json!(["attn", "shared", "head", "embed"]);
    let q4_xl_trunk = parse(&v).expect("parses").storage;
    assert!(!q4_xl_trunk.draft_q4());
    v["lily"]["quantization"]["draft_q4"] = json!(true);
    let d4 = parse(&v).expect("parses").storage;
    assert_eq!(d4, q4_xl_trunk.with_draft_q4());
    assert_eq!(d4.q8_groups(), [Attn, Shared, Head, Embed]);
    assert!(d4.draft_head_copy());
    // The legacy flags combine with it too.
    let mut v = fixture();
    v["lily"]["quantization"]["q8_dense"] = json!(true);
    v["lily"]["quantization"]["draft_q4"] = json!(true);
    let s = parse(&v).expect("parses").storage;
    assert_eq!(s, StoragePolicy::q8(&Q8Group::DENSE).with_draft_q4());
    // `false` is the absent key.
    let mut v = fixture();
    v["lily"]["quantization"]["draft_q4"] = json!(false);
    assert_eq!(parse(&v).expect("parses").storage, StoragePolicy::Q4);
}

#[test]
fn draft_q4_needs_an_8_bit_group_on_the_draft_path() {
    for groups in
        [json!(null), json!(["gdn"]), json!(["embed"]), json!(["gdn", "embed"])]
    {
        let mut v = fixture();
        if !groups.is_null() {
            v["lily"]["quantization"]["q8_groups"] = groups.clone();
        }
        v["lily"]["quantization"]["draft_q4"] = json!(true);
        assert!(
            error_of(&v).contains("none of attn, shared or head is 8-bit"),
            "{groups}: {}",
            error_of(&v)
        );
    }
    for group in ["attn", "shared", "head"] {
        let mut v = fixture();
        v["lily"]["quantization"]["q8_groups"] = json!([group]);
        v["lily"]["quantization"]["draft_q4"] = json!(true);
        assert!(parse(&v).expect(group).storage.draft_q4(), "{group}");
    }
}

#[test]
fn a_config_that_declares_and_drops_the_tower_is_rejected() {
    let mut v = fixture();
    v["lily"]["dropped"] = json!(["model.visual."]);
    assert!(error_of(&v).contains("lily.dropped"));
}

#[test]
fn a_declared_tower_needs_vision_config_and_the_token_ids() {
    let mut v = fixture();
    v.as_object_mut().unwrap().remove("vision_config");
    assert!(error_of(&v).contains("vision_config"));

    let mut v = fixture();
    v.as_object_mut().unwrap().remove("vision_start_token_id");
    assert!(error_of(&v).contains("vision_start_token_id"));
}

#[test]
fn unsupported_tower_shapes_are_rejected_by_field_name() {
    let mut v = fixture();
    v["vision_config"]["deepstack_visual_indexes"] = json!([8, 16, 24]);
    assert!(error_of(&v).contains("deepstack_visual_indexes"));

    let mut v = fixture();
    v["vision_config"]["hidden_act"] = json!("gelu");
    assert!(error_of(&v).contains("hidden_act"));

    let mut v = fixture();
    v["vision_config"]["out_hidden_size"] = json!(4096);
    assert!(error_of(&v).contains("out_hidden_size"));

    let mut v = fixture();
    v["vision_config"]["spatial_merge_size"] = json!(1);
    assert!(error_of(&v).contains("spatial_merge_size"));

    let mut v = fixture();
    v["vision_config"]["temporal_patch_size"] = json!(1);
    assert!(error_of(&v).contains("temporal_patch_size"));

    let mut v = fixture();
    v["lily"]["vision"]["tensors"] = json!(300);
    assert!(error_of(&v).contains("lily.vision.tensors"));

    let mut v = fixture();
    v["lily"]["vision"]["dtype"] = json!("q4");
    assert!(error_of(&v).contains("dtype"));
}

#[test]
fn the_mrope_layout_is_checked_when_the_tower_is_present() {
    let mut v = fixture();
    v["text_config"]["rope_parameters"]["mrope_section"] = json!([10, 11, 11]);
    assert!(error_of(&v).contains("mrope_section"));

    let mut v = fixture();
    v["text_config"]["rope_parameters"]["mrope_interleaved"] = json!(false);
    assert!(error_of(&v).contains("mrope_interleaved"));

    let mut v = fixture();
    let rope = v["text_config"]["rope_parameters"].as_object_mut().unwrap();
    rope.remove("mrope_section");
    rope.remove("mrope_interleaved");
    assert!(error_of(&v).contains("mrope_section"));

    // Without a tower the keys may be absent (older text-only conversions).
    v["lily"]["vision"] = Value::Null;
    let cfg = parse(&v).expect("text-only config without mrope keys parses");
    assert!(cfg.vision.is_none());
    assert_eq!(cfg.rope_parameters.mrope_section, None);
}

/// The checkpoint identity tells conversions apart by their config and
/// tensor index (or, without an index, their shard names and sizes), and
/// is stable for one checkpoint.
#[test]
fn checkpoint_identity_tells_conversions_apart() {
    let root =
        std::env::temp_dir().join(format!("lily-checkpoint-id-{}", std::process::id()));
    let dir = |name: &str, files: &[(&str, &[u8])]| {
        let d = root.join(name);
        std::fs::create_dir_all(&d).expect("dir");
        for (f, bytes) in files {
            std::fs::write(d.join(f), bytes).expect("write");
        }
        d
    };
    let index = br#"{"weight_map":{"a":"model-00001.safetensors"}}"#;
    let q4 = dir(
        "q4",
        &[("config.json", b"{\"q8\":[]}"), ("model.safetensors.index.json", index)],
    );
    let xl = dir(
        "xl",
        &[
            ("config.json", b"{\"q8\":[\"attn\"]}"),
            ("model.safetensors.index.json", index),
        ],
    );
    let moved = dir(
        "moved",
        &[("config.json", b"{\"q8\":[]}"), ("model.safetensors.index.json", index)],
    );
    let bare = dir("bare", &[("config.json", b"{}"), ("model.safetensors", &[0u8; 8])]);
    let bare_bigger =
        dir("bare2", &[("config.json", b"{}"), ("model.safetensors", &[0u8; 9])]);
    let id = |d: &std::path::Path| checkpoint_identity(d).expect("identity");
    assert_eq!(id(&q4).len(), 12);
    assert_eq!(id(&q4), id(&q4), "stable");
    assert_eq!(id(&q4), id(&moved), "the content, not the path");
    assert_ne!(id(&q4), id(&xl), "another storage policy");
    assert_ne!(id(&bare), id(&bare_bigger), "another shard without an index");
    let empty = dir("empty", &[("config.json", b"{}")]);
    assert!(checkpoint_identity(&empty).is_err(), "no shard at all");
    let _ = std::fs::remove_dir_all(&root);
}

fn omlx_qwen4_config(bits: usize) -> Value {
    let layer_types: Vec<&str> = (0..40)
        .map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" })
        .collect();
    let text_config = json!({
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "layer_types": layer_types,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "rope_theta": 10000000.0,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": true,
        },
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "output_gate_type": "sigmoid",
        "hc_count": 4,
        "hc_lowrank": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2048,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "split_ngram_parts": 128,
        "mtp": {
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "rope_theta": 10000000.0,
        },
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1048576,
    });
    let vision_config = json!({
        "depth": 27,
        "hidden_size": 1152,
        "num_heads": 16,
        "intermediate_size": 4304,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "hidden_act": "gelu_pytorch_tanh",
    });
    json!({
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "tie_word_embeddings": false,
        "eos_token_id": [248046, 248044],
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "quantization": {
            "group_size": 64,
            "bits": bits,
            "mode": "affine",
            "language_model.lm_head": {"bits": if bits == 4 { 6 } else { 8 }, "group_size": if bits == 4 { 64 } else { 128 }, "mode": "affine"},
        },
        "text_config": text_config,
        "vision_config": vision_config,
    })
}

#[test]
fn omlx_qwen4_moe_configs_parse_for_oq8e_and_oq4e() {
    for bits in [8usize, 4usize] {
        let cfg = parse(&omlx_qwen4_config(bits)).expect("omlx config parses");
        assert_eq!(cfg.checkpoint_layout, CheckpointLayout::Omlx);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.gdn_gate, GateAct::Sigmoid);
        assert_eq!(cfg.quantization.bits, bits);
        assert_eq!(cfg.quantization.group_size, 64);
        assert_eq!(cfg.rotary_dim(), 64);
        assert_eq!(cfg.eos_token_id.as_vec(), vec![248046, 248044]);
        assert!(cfg.vision.is_none(), "omlx vision is skipped");
        let mtp = cfg.mtp.expect("mtp config");
        assert_eq!(mtp.layers, 1);
        assert_eq!(mtp.rope_theta, 10_000_000.0);
        let ple = cfg.ple.as_ref().expect("ple config");
        assert_eq!(ple.layer, 1);
        assert_eq!(ple.embed_dim, 2048);
        assert_eq!(ple.ngram_heads(), 16);
        assert_eq!(ple.head_dim(), 128);
        assert_eq!(ple.table_shards, 128);
        assert_eq!(ple.padded_vocab_size, 0, "filled from safetensors on load");
    }
    let mut bad = omlx_qwen4_config(8);
    bad["quantization"]["mode"] = json!("mxfp4");
    assert!(error_of(&bad).contains("affine"));
    let mut no_lily = fixture();
    no_lily.as_object_mut().unwrap().remove("lily");
    assert!(error_of(&no_lily).contains("missing quantization"));
}

#[test]
fn omlx_qwen4_exp_without_lily_selects_omlx_and_silu_default() {
    let mut v = fixture();
    let obj = v.as_object_mut().unwrap();
    obj.remove("lily");
    obj.insert(
        "quantization".to_string(),
        json!({"group_size": 64, "bits": 4, "mode": "affine"}),
    );
    let text = v["text_config"].as_object_mut().unwrap();
    text.remove("output_gate_type");
    text.remove("hidden_act");
    let cfg = parse(&v).expect("qwen4_exp without lily parses as oMLX");
    assert_eq!(cfg.checkpoint_layout, CheckpointLayout::Omlx);
    assert_eq!(cfg.gdn_gate, GateAct::Silu);
    assert_eq!((cfg.quantization.bits, cfg.quantization.group_size), (4, 64));

    v["text_config"]["output_gate_type"] = json!("sigmoid");
    let cfg_sig = parse(&v).expect("explicit sigmoid parses");
    assert_eq!(cfg_sig.checkpoint_layout, CheckpointLayout::Omlx);
    assert_eq!(cfg_sig.gdn_gate, GateAct::Sigmoid);

    for bits in [2usize, 3, 4, 5, 6, 8] {
        let mut q = omlx_qwen4_config(bits);
        q["quantization"]["bits"] = json!(bits);
        let cfg = parse(&q).expect("omlx bits parse");
        assert_eq!(cfg.checkpoint_layout, CheckpointLayout::Omlx);
        assert_eq!(cfg.quantization.bits, bits);
    }
}

/// REAP removes whole experts, so the count may be anything from the experts
/// one token uses up to the published 256, a multiple of nothing included.
#[test]
fn pruned_qwen4_35b_expert_counts_parse_within_the_kernel_bounds() {
    let with_experts = |experts: usize| {
        let mut v = omlx_qwen4_config(4);
        v["text_config"]["num_experts"] = json!(experts);
        v
    };
    for experts in [8usize, 128, 154, 192, 255, 256] {
        let cfg = parse(&with_experts(experts))
            .unwrap_or_else(|e| panic!("{experts} experts: {e:#}"));
        assert_eq!(cfg.num_experts, experts);
        assert_eq!(cfg.num_experts_per_tok, 8);
    }
    for experts in [0usize, 7, 257, 512] {
        assert!(
            error_of(&with_experts(experts)).contains("not a supported"),
            "{experts} experts must be refused"
        );
    }
    // Pruning is no licence for another top-k.
    let mut v = with_experts(128);
    v["text_config"]["num_experts_per_tok"] = json!(4);
    assert!(error_of(&v).contains("not a supported"));
}

/// Qwen3.8-Flash-Next has no pruned release; its count stays exact.
#[test]
fn qwen38_flash_next_keeps_exactly_512_experts() {
    assert_eq!(parse(&fixture()).expect("fixture parses").num_experts, 512);
    for experts in [128usize, 256, 384, 511] {
        let mut v = fixture();
        v["text_config"]["num_experts"] = json!(experts);
        assert!(
            error_of(&v).contains("not a supported"),
            "{experts} experts must be refused"
        );
    }
}

/// 48-layer hidden_size=2048 checkpoints (Agnes-3.1-Flash) parse cleanly,
/// while >48 trunk layers are still refused.
#[test]
fn agnes_31_flash_48_layer_2048_hidden_config_parses_and_rejects_49() {
    let with_layers = |layers: usize| {
        let mut v = omlx_qwen4_config(4);
        v["text_config"]["num_hidden_layers"] = json!(layers);
        v["text_config"]["layer_types"] = json!(
            (0..layers)
                .map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" })
                .collect::<Vec<_>>()
        );
        v
    };
    let cfg = parse(&with_layers(48)).expect("48-layer hidden_size=2048 parses");
    assert_eq!(cfg.num_hidden_layers, 48);
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(
        cfg.layer_types.iter().filter(|t| **t == LayerType::FullAttention).count(),
        12
    );
    assert_eq!(
        cfg.layer_types.iter().filter(|t| **t == LayerType::LinearAttention).count(),
        36
    );
    assert!(
        error_of(&with_layers(49)).contains("not a supported"),
        "49 trunk layers must be refused"
    );
}
