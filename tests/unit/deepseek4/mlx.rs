use super::*;
use crate::gguf::GgmlType;
use crate::glm53::mlx::quant_spec;
use serde_json::json;

fn e2m1_ref(code: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(code & 7) as usize];
    if code & 8 != 0 { -v } else { v }
}

fn ue8m0_ref(e: u8) -> f32 {
    assert!(e < 255, "255 is NaN in OCP MXFP4");
    if e == 0 {
        f32::from_bits(0x0040_0000) // 2^-127
    } else {
        f32::from_bits((u32::from(e)) << 23) // 2^(e - 127)
    }
}

#[test]
fn mxfp4_repack_matches_ggml_dequant_bit_for_bit() {
    // Cover every finite UE8M0 exponent (0..=254) and every E2M1 code (0..=15)
    // across all 32 positions in a block.
    let blocks = 255usize;
    let mut words = vec![0u32; blocks * 4];
    let mut scales = vec![0u8; blocks];
    let mut expected = vec![0f32; blocks * 32];

    for b in 0..blocks {
        let e = b as u8;
        scales[b] = e;
        let s = ue8m0_ref(e);
        for i in 0..32usize {
            let code = ((b * 7 + i * 3 + 1) & 0xf) as u8;
            words[b * 4 + i / 8] |= u32::from(code) << ((i % 8) * 4);
            expected[b * 32 + i] = e2m1_ref(code) * s;
        }
    }

    let mut ggml_bytes = vec![0u8; blocks * MXFP4_BLOCK_BYTES];
    repack_mlx_mxfp4_to_ggml(&words, &scales, &mut ggml_bytes).expect("repack");

    let mut decoded = vec![0f32; blocks * 32];
    crate::gguf::dequantize(GgmlType::Mxfp4, &ggml_bytes, &mut decoded)
        .expect("gguf dequantize");

    for (idx, (&got, &want)) in decoded.iter().zip(&expected).enumerate() {
        // GGML's `KVALUES_MXFP4` table stores integer `0i8` for both E2M1 `+0.0`
        // (code 0) and `-0.0` (code 8), so negative zero normalizes to `+0.0`.
        if want == 0.0 {
            assert_eq!(
                got,
                0.0,
                "expected zero at block {} elem {}, got {got}",
                idx / 32,
                idx % 32
            );
            continue;
        }
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "mismatch at block {} elem {}: got {got} ({:#x}), want {want} ({:#x})",
            idx / 32,
            idx % 32,
            got.to_bits(),
            want.to_bits()
        );
    }
}

fn full_ds4_config_json() -> serde_json::Value {
    let compress_ratios: Vec<usize> = (0..43)
        .map(|il| match il {
            0 | 1 => 0,
            _ if il % 2 == 0 => 4,
            _ => 128,
        })
        .collect();
    json!({
        "model_type": "deepseek_v4",
        "hidden_size": 4096,
        "num_hidden_layers": 43,
        "vocab_size": 129280,
        "head_dim": 512,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "q_lora_rank": 1024,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "index_n_heads": 64,
        "index_topk": 512,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_hash_layers": 3,
        "hc_mult": 4,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 128,
        "compress_rope_theta": 160000,
        "compress_ratios": compress_ratios,
        "rope_theta": 10000,
        "rope_scaling": {
            "type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32.0,
            "beta_slow": 1.0
        },
        "rms_norm_eps": 1e-6,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "model.layers.0.attn.wkv": { "group_size": 32, "bits": 8, "mode": "mxfp8" },
            "model.layers.0.ffn.switch_mlp.gate_proj": { "group_size": 32, "bits": 4, "mode": "mxfp4" }
        }
    })
}

#[test]
fn parses_and_validates_full_ds4_config_json() {
    let val = full_ds4_config_json();
    let cfg = Config::from_config_json(&val).expect("valid deepseek_v4 config");
    assert_eq!(cfg.n_layer, 43);
    assert_eq!(cfg.hidden, 4096);
    assert_eq!(cfg.vocab, 129280);
    assert_eq!(cfg.n_head, 64);
    assert_eq!(cfg.head_dim, 512);
    assert_eq!(cfg.n_rot, 64);
    assert_eq!(cfg.q_lora, 1024);
    assert_eq!(cfg.o_lora, 1024);
    assert_eq!(cfg.o_groups, 8);
    assert_eq!(cfg.n_expert, 256);
    assert_eq!(cfg.n_expert_used, 6);
    assert_eq!(cfg.ff_expert, 2048);
    assert_eq!(cfg.n_hash_layer, 3);
    assert_eq!(cfg.window, 128);
    assert_eq!(cfg.indexer_heads, 64);
    assert_eq!(cfg.indexer_dim, 128);
    assert_eq!(cfg.indexer_top_k, 512);
    assert_eq!(cfg.n_hc, 4);
    assert_eq!(cfg.eos, 1);
    assert_eq!(cfg.ratio(0), 0);
    assert_eq!(cfg.ratio(2), 4);
    assert_eq!(cfg.ratio(3), 128);
    assert_eq!(quant_spec(&val, "model.layers.0.attn.wkv"), Some((32, 8, "mxfp8")));
    assert_eq!(
        quant_spec(&val, "model.layers.0.ffn.switch_mlp.gate_proj"),
        Some((32, 4, "mxfp4"))
    );
}

#[test]
fn rejects_wrong_ds4_model_type() {
    let val = json!({ "model_type": "deepseek_v3", "num_hidden_layers": 1 });
    assert!(Config::from_config_json(&val).is_err());
}
