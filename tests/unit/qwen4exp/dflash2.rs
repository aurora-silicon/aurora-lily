use super::*;
use crate::qwen4exp::config::{
    EosTokenIds, GateAct, IndexerConfig, LayerType, QuantizationConfig, Qwen4ExpConfig,
    RopeParameters, StoragePolicy,
};

fn dummy_qwen4_config() -> Qwen4ExpConfig {
    Qwen4ExpConfig {
        hidden_size: 2048,
        num_hidden_layers: 40,
        layer_types: vec![LayerType::LinearAttention; 40],
        vocab_size: 248_320,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 262_144,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        rope_parameters: RopeParameters {
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            mrope_interleaved: Some(true),
            mrope_section: Some(vec![11, 11, 10]),
        },
        indexer: IndexerConfig {
            n_heads: 4,
            head_dim: 128,
            budget: 2048,
            compress_ratio: 4,
        },
        linear_num_key_heads: 16,
        linear_key_head_dim: 128,
        linear_num_value_heads: 32,
        linear_value_head_dim: 128,
        linear_conv_kernel_dim: 4,
        gdn_gate: GateAct::Silu,
        hc_count: 4,
        hc_lowrank: 64,
        num_experts: 256,
        num_experts_per_tok: 8,
        moe_intermediate_size: 512,
        shared_expert_intermediate_size: 512,
        norm_topk_prob: true,
        eos_token_id: EosTokenIds::One(248_044),
        ple: None,
        mtp: None,
        vision: None,
        quantization: QuantizationConfig { bits: 4, group_size: 64 },
        storage: StoragePolicy::Q4,
        gguf_down_cols: None,
    }
}

#[test]
fn parses_radixark_qwen4_dflash2_config() {
    let json = br#"{
        "architectures": ["DFlash2DraftModel"],
        "block_size": 8,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": null,
            "mask_token_id": 248077,
            "output_multiplier": 1.0,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [19, 23, 27, 31, 35]
        },
        "head_dim": 128,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "is_causal": true,
        "num_attention_heads": 16,
        "num_hidden_layers": 5,
        "num_key_value_heads": 2,
        "partial_rotary_factor": 1.0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "sliding_window": 2048,
        "use_gemma_norm": false,
        "vocab_size": 248320
    }"#;
    let target = dummy_qwen4_config();
    let cfg = DFlash2Config::from_json(json, &target).expect("parse valid config");
    assert_eq!(cfg.num_hidden_layers, 5);
    assert_eq!(cfg.max_drafts(), 7);
    assert_eq!(cfg.ring_slots, 4096);
    assert_eq!(cfg.conv_num_groups(), 128);
    assert_eq!(cfg.conv_proj_out(), 512);
    assert_eq!(cfg.mask_token_id, 248_077);
    // Tap l is captured as the mixed attention input entering trunk layer l + 1.
    assert_eq!(cfg.tap_index_for_trunk_layer(19), None);
    assert_eq!(cfg.tap_index_for_trunk_layer(20), Some(0));
    assert_eq!(cfg.tap_index_for_trunk_layer(24), Some(1));
    assert_eq!(cfg.tap_index_for_trunk_layer(28), Some(2));
    assert_eq!(cfg.tap_index_for_trunk_layer(32), Some(3));
    assert_eq!(cfg.tap_index_for_trunk_layer(36), Some(4));
    assert_eq!(cfg.tap_index_for_trunk_layer(37), None);
    assert_eq!(cfg.ring_bytes().unwrap(), 20 * 1024 * 1024);
    assert!(cfg.approx_fixed_bytes(true).unwrap() > 500 * 1024 * 1024);
}

#[test]
fn rejects_zero_layers_and_duplicate_taps() {
    let target = dummy_qwen4_config();
    let zero_layers = br#"{
        "architectures": ["DFlash2DraftModel"],
        "block_size": 8,
        "dflash_config": {
            "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [19]
        },
        "head_dim": 128, "hidden_size": 2048, "intermediate_size": 6144,
        "is_causal": true, "num_attention_heads": 16, "num_hidden_layers": 0,
        "num_key_value_heads": 2, "partial_rotary_factor": 1.0,
        "rms_norm_eps": 1e-6, "rope_theta": 10000000.0, "sliding_window": 2048,
        "use_gemma_norm": false, "vocab_size": 248320
    }"#;
    assert!(DFlash2Config::from_json(zero_layers, &target).is_err());

    let dup_taps = br#"{
        "architectures": ["DFlash2DraftModel"],
        "block_size": 8,
        "dflash_config": {
            "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [19, 23, 19]
        },
        "head_dim": 128, "hidden_size": 2048, "intermediate_size": 6144,
        "is_causal": true, "num_attention_heads": 16, "num_hidden_layers": 5,
        "num_key_value_heads": 2, "partial_rotary_factor": 1.0,
        "rms_norm_eps": 1e-6, "rope_theta": 10000000.0, "sliding_window": 2048,
        "use_gemma_norm": false, "vocab_size": 248320
    }"#;
    assert!(DFlash2Config::from_json(dup_taps, &target).is_err());

    let short_window = br#"{
        "architectures": ["DFlash2DraftModel"],
        "block_size": 8,
        "dflash_config": {
            "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [19]
        },
        "head_dim": 128, "hidden_size": 2048, "intermediate_size": 6144,
        "is_causal": true, "num_attention_heads": 16, "num_hidden_layers": 5,
        "num_key_value_heads": 2, "partial_rotary_factor": 1.0,
        "rms_norm_eps": 1e-6, "rope_theta": 10000000.0, "sliding_window": 4,
        "use_gemma_norm": false, "vocab_size": 248320
    }"#;
    assert!(DFlash2Config::from_json(short_window, &target).is_err());
}

#[test]
fn rng_counter_is_monotonic_across_calls() {
    let state = DFlash2State {
        k_rings: Vec::new(),
        v_rings: Vec::new(),
        ring_slots: 4096,
        window: 2048,
        rng_counter: std::cell::Cell::new(0),
    };
    let a = state.next_rng_step(3);
    let b = state.next_rng_step(5);
    let c = state.next_rng_step(1);
    assert_eq!((a, b, c), (0, 3, 8));
    assert_eq!(state.next_rng_step(2), 9);
    state.reset_rng();
    assert_eq!(state.next_rng_step(4), 0);
    state.reset();
    assert_eq!(state.next_rng_step(4), 0);
}

#[test]
fn q8_0_quantization_roundtrips_within_expected_error() {
    let rows = 4usize;
    let cols = 64usize;
    let mut src_f32 = Vec::with_capacity(rows * cols);
    let mut src_u16 = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let v = ((i as f32 * 0.137).sin()) * 0.5;
        let b = bf16::from_f32(v);
        src_f32.push(b.to_f32());
        src_u16.push(b.to_bits());
    }
    let packed = quantize_bf16_to_q8_0(bytemuck::cast_slice(&src_u16), rows, cols);
    assert_eq!(packed.len(), rows * (cols / 32) * 34);
    for r in 0..rows {
        for blk in 0..(cols / 32) {
            let off = (r * (cols / 32) + blk) * 34;
            let d = half::f16::from_le_bytes([packed[off], packed[off + 1]]).to_f32();
            for j in 0..32 {
                let q = packed[off + 2 + j] as i8 as f32;
                let got = q * d;
                let want = src_f32[r * cols + blk * 32 + j];
                assert!(
                    (got - want).abs() < 0.01,
                    "row {r} col {}: got {got} want {want}",
                    blk * 32 + j
                );
            }
        }
    }
}
