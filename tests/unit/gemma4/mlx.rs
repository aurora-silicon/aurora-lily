use serde_json::{Value, json};

use super::*;

fn real_26b_a4b_config_json() -> Value {
    let layer_types: Vec<&str> = (0..30)
        .map(|il| if il % 6 == 5 { "full_attention" } else { "sliding_attention" })
        .collect();
    json!({
        "model_type": "gemma4",
        "eos_token_id": [1, 106],
        "text_config": {
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "moe_intermediate_size": 704,
            "enable_moe_block": true,
            "num_experts": 128,
            "top_k_experts": 8,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": true,
            "layer_types": layer_types,
            "sliding_window": 1024,
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "vocab_size": 262144,
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional"
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default"
                }
            }
        },
        "quantization": {
            "group_size": 64,
            "bits": 6,
            "mode": "affine",
            "language_model.model.layers.0.mlp.gate_proj": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine"
            },
            "language_model.model.layers.0.self_attn.q_proj": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine"
            }
        }
    })
}

#[test]
fn parse_real_26b_a4b_config() {
    let hf = parse_hf_value(&real_26b_a4b_config_json()).expect("parse 26B-A4B config");
    let c = &hf.cfg;
    assert_eq!(c.n_layer, 30);
    assert_eq!(c.hidden, 2816);
    assert_eq!(c.vocab, 262144);
    assert_eq!(c.ff, vec![2112; 30]);
    assert_eq!(c.ff_expert, 704);
    assert_eq!(c.n_expert, 128);
    assert_eq!(c.n_expert_used, 8);
    assert_eq!(c.n_head, 16);
    assert_eq!(c.head_dim, 512);
    assert_eq!(c.head_dim_swa, 256);
    assert_eq!(c.window, 1024);
    assert_eq!(c.rope_base, 1_000_000.0);
    assert_eq!(c.rope_base_swa, 10_000.0);
    assert_eq!(c.rms_eps, 1e-6);
    assert_eq!(c.softcap, 30.0);
    assert_eq!(c.context_length, 262144);
    assert!(hf.attention_k_eq_v);
    assert!(hf.tie_word_embeddings);
    assert_eq!(hf.eos_ids, vec![1, 106]);
    assert_eq!(c.eos, 1);
    for il in 0..30 {
        if il % 6 == 5 {
            assert!(!c.swa[il]);
            assert_eq!(c.n_head_kv[il], 2);
            assert_eq!(c.k_rot[il], 64);
        } else {
            assert!(c.swa[il]);
            assert_eq!(c.n_head_kv[il], 8);
            assert_eq!(c.k_rot[il], 128);
        }
    }
    assert_eq!(hf.rope_freqs.len(), 256);
    assert!(hf.rope_freqs[..64].iter().all(|&v| v == 1.0));
    assert!(hf.rope_freqs[64..].iter().all(|&v| v == 1e30));
}

#[test]
fn parse_dense_untied_mxfp8_and_reject_invalid() {
    let dense = json!({
        "model_type": "gemma4",
        "eos_token_id": 106,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "enable_moe_block": false,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "global_head_dim": 512,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 512,
        "final_logit_softcapping": 30.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "vocab_size": 128,
        "max_position_embeddings": 8192,
        "quantization_config": {
            "mode": "mxfp8",
            "group_size": 32
        }
    });
    let hf = parse_hf_value(&dense).expect("parse dense MXFP8 config");
    assert!(!hf.cfg.is_moe());
    assert!(!hf.tie_word_embeddings);
    assert_eq!(hf.eos_ids, vec![106]);
    assert_eq!(hf.cfg.k_rot, vec![128, 256]);

    // Unsupported quantization mode must fail.
    let mut bad_mode = dense.clone();
    bad_mode["quantization_config"] = json!({"mode": "nvfp4", "group_size": 16});
    assert!(parse_hf_value(&bad_mode).is_err());

    // Unsupported affine bit width must fail.
    let mut bad_bits = dense.clone();
    bad_bits["quantization_config"] =
        json!({"mode": "affine", "bits": 7, "group_size": 64});
    assert!(parse_hf_value(&bad_bits).is_err());

    // Unsupported group size must fail.
    let mut bad_gs = dense.clone();
    bad_gs["quantization_config"] =
        json!({"mode": "affine", "bits": 4, "group_size": 16});
    assert!(parse_hf_value(&bad_gs).is_err());

    // Wrong model_type must fail.
    let mut bad_type = dense;
    bad_type["model_type"] = json!("llama");
    assert!(parse_hf_value(&bad_type).is_err());
}

#[test]
fn build_rope_freqs_validates_partial_rotary_factor() {
    assert_eq!(build_rope_freqs(512, 1.0).unwrap(), vec![1.0; 256]);
    let prop = build_rope_freqs(512, 0.25).unwrap();
    assert_eq!(prop.len(), 256);
    assert!(prop[..64].iter().all(|&v| v == 1.0));
    assert!(prop[64..].iter().all(|&v| v == 1e30));
    assert!(build_rope_freqs(512, 0.0).is_err());
    assert!(build_rope_freqs(512, 1.5).is_err());
}
