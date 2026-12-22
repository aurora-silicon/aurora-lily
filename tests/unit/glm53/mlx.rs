use super::super::config::LayerKind;
use super::*;
use serde_json::json;

fn full_glm53_config_json() -> serde_json::Value {
    let mut layer_types = Vec::with_capacity(45);
    for il in 0..45 {
        if il % 4 != 3 {
            layer_types.push("linear_attention");
        } else {
            layer_types.push("deepseek_sparse_attention");
        }
    }
    json!({
        "model_type": "glm5_next",
        "text_config": {
            "hidden_size": 4096,
            "vocab_size": 154880,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 288,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 3,
            "routed_scaling_factor": 2.5,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-5,
            "num_attention_heads": 64,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_kpool": 4,
            "index_kpool_always_select_tail": true,
            "index_kpool_compress": true,
            "indexer_rope_interleave": true,
            "linear_num_heads": 64,
            "linear_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 1,
            "layer_types": layer_types,
            "bos_token_id": 154822,
            "eos_token_id": [154820, 154827, 154829]
        },
        "quantization": {
            "group_size": 64,
            "bits": 2,
            "mode": "affine",
            "model.embed_tokens": { "group_size": 64, "bits": 8, "mode": "affine" },
            "lm_head": { "group_size": 64, "bits": 4, "mode": "affine" }
        }
    })
}

#[test]
fn parses_and_validates_full_glm53_config_json() {
    let val = full_glm53_config_json();
    let cfg = Config::from_config_json(&val).expect("valid glm5_next config");
    assert_eq!(cfg.n_layer, 46);
    assert_eq!(cfg.n_trunk, 45);
    assert_eq!(cfg.hidden, 4096);
    assert_eq!(cfg.vocab, 154880);
    assert_eq!(cfg.ff_dense, 12288);
    assert_eq!(cfg.ff_expert, 2048);
    assert_eq!(cfg.n_expert, 288);
    assert_eq!(cfg.n_expert_used, 8);
    assert_eq!(cfg.n_leading_dense, 3);
    assert_eq!(cfg.q_lora, 1536);
    assert_eq!(cfg.kv_lora, 512);
    assert_eq!(cfg.key_dim, 256);
    assert_eq!(cfg.value_dim, 256);
    assert_eq!(cfg.indexer_heads, 32);
    assert_eq!(cfg.indexer_dim, 128);
    assert_eq!(cfg.indexer_top_k, 2048);
    assert_eq!(cfg.indexer_pool, 4);
    assert_eq!(cfg.n_hc, 4);
    assert_eq!(cfg.sinkhorn_iters, 20);
    assert_eq!((cfg.eos, cfg.eot, cfg.eom), (154820, 154827, 154829));
    assert_eq!(cfg.kinds[0], LayerKind::Kda);
    assert_eq!(cfg.kinds[3], LayerKind::Dsa);
    assert_eq!(cfg.kinds[45], LayerKind::Dsa);

    assert_eq!(quant_spec(&val, "anything"), Some((64, 2, "affine")));
    assert_eq!(
        quant_spec(&val, "language_model.model.embed_tokens"),
        Some((64, 8, "affine"))
    );
    assert_eq!(quant_spec(&val, "lm_head"), Some((64, 4, "affine")));
}

#[test]
fn rejects_wrong_model_type() {
    let val = json!({ "model_type": "other", "num_hidden_layers": 1 });
    assert!(Config::from_config_json(&val).is_err());
}
