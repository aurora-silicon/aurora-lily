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

#[test]
fn hybrid_drafter_stays_on_dflash2_within_window_or_high_acc() {
    let mut h = HybridDrafter::new(2048);
    assert_eq!(h.active(), DrafterKind::DFlash2);
    // Inside the 2048-token window, even low acceptance never triggers MTP.
    for step in 0..20 {
        let got = h.observe(1024 + step * 2, DrafterKind::DFlash2, 5, 5, 0, 20.0, false);
        assert_eq!(got, DrafterKind::DFlash2);
    }
    // Past the window with a brief 2-step zero dip after a strong start
    // (like PY8K: 3, 0, 5, 0, 0, 3, 4, 5), stays on DFlash2 without thrashing.
    for (step, &acc) in [3usize, 0, 5, 0, 0, 3, 4, 5, 3, 4].iter().enumerate() {
        let got =
            h.observe(8192 + step * 4, DrafterKind::DFlash2, 5, 5, acc, 22.0, false);
        assert_eq!(got, DrafterKind::DFlash2);
    }
    // A 1-draft request at 100% acceptance never trips the depth-scaled trigger.
    let mut h1 = HybridDrafter::new(2048);
    for step in 0..20 {
        let got = h1.observe(4096 + step * 2, DrafterKind::DFlash2, 1, 1, 1, 16.0, false);
        assert_eq!(got, DrafterKind::DFlash2);
    }
}

#[test]
fn hybrid_drafter_switches_to_mtp_when_dflash2_dips_past_window_and_mtp_wins() {
    let mut h = HybridDrafter::new(2048);
    // 8 low-acceptance DFlash2 steps past W=2048 (~100 tok/s) trigger MTP probe.
    for step in 0..7 {
        assert_eq!(
            h.observe(4096 + step * 2, DrafterKind::DFlash2, 5, 5, 1, 20.0, false),
            DrafterKind::DFlash2
        );
    }
    assert_eq!(
        h.observe(4110, DrafterKind::DFlash2, 5, 5, 1, 20.0, false),
        DrafterKind::Mtp
    );
    // 1-step pipeline handoff verifying trailing DFlash2 proposals is ignored.
    assert_eq!(
        h.observe(4112, DrafterKind::DFlash2, 5, 5, 0, 25.0, false),
        DrafterKind::Mtp
    );
    // Copy steps are ignored during probe.
    assert_eq!(
        h.observe(4118, DrafterKind::Mtp, 5, 5, 5, 20.0, true),
        DrafterKind::Mtp
    );
    // 6 MTP probe steps at ~150 tok/s (3 tok in 20 ms) beat 100 tok/s -> lock MTP.
    for step in 0..6 {
        assert_eq!(
            h.observe(4120 + step * 3, DrafterKind::Mtp, 5, 5, 2, 20.0, false),
            DrafterKind::Mtp
        );
    }
    assert_eq!(h.active(), DrafterKind::Mtp);
    // Reset returns cleanly to DFlash2.
    h.reset();
    assert_eq!(h.active(), DrafterKind::DFlash2);
}

#[test]
fn hybrid_drafter_reverts_when_mtp_probe_loses_and_respects_cooldown() {
    let mut h = HybridDrafter::new(2048);
    // 8 low-acceptance DFlash2 steps (~100 tok/s: 2 tok / 20 ms) -> probe MTP.
    for step in 0..8 {
        h.observe(4096 + step * 2, DrafterKind::DFlash2, 5, 5, 1, 20.0, false);
    }
    assert_eq!(h.active(), DrafterKind::Mtp);
    // 6 MTP probe steps at ~91 tok/s (2 tok / 22 ms) lose -> revert to DFlash2.
    for step in 0..5 {
        assert_eq!(
            h.observe(4110 + step * 2, DrafterKind::Mtp, 5, 5, 1, 22.0, false),
            DrafterKind::Mtp
        );
    }
    assert_eq!(
        h.observe(4120, DrafterKind::Mtp, 5, 5, 1, 22.0, false),
        DrafterKind::DFlash2
    );
    // Cooldown prevents thrashing for 24 steps even if acceptance stays low.
    for step in 0..24 {
        assert_eq!(
            h.observe(4130 + step * 2, DrafterKind::DFlash2, 5, 5, 0, 20.0, false),
            DrafterKind::DFlash2
        );
    }
}

#[test]
fn hybrid_drafter_stays_on_dflash2_when_mtp_invalidated_by_plain_decode() {
    let mut h = HybridDrafter::new(2048);
    h.invalidate_mtp();
    assert!(!h.mtp_valid());
    for step in 0..10 {
        assert_eq!(
            h.observe(4096 + step * 2, DrafterKind::DFlash2, 5, 5, 0, 20.0, false),
            DrafterKind::DFlash2
        );
    }
    // `reset_for_generation` preserves stale MTP status on a resumed prefix.
    h.reset_for_generation();
    assert!(!h.mtp_valid());
    // Full `reset` re-enables hybrid fallback.
    h.reset();
    assert!(h.mtp_valid());
}

#[test]
fn dflash2_rng_namespace_is_disjoint_from_target_and_mtp() {
    let mut h = HybridDrafter::new(2048);
    assert_eq!(h.next_mtp_rng_step(3), 0);
    assert_eq!(h.next_mtp_rng_step(2), 3);
    assert_eq!(h.next_mtp_rng_step(5), 5);
    h.reset_for_generation();
    assert_eq!(h.next_mtp_rng_step(4), 0);
    for step in [0usize, 1, 7, 1024, 0x3FFF_FFFF] {
        let target = step as u32;
        let mtp = draft_step(step) as u32;
        let df2 = (draft_step(step) | 0x8000_0000) as u32;
        assert_ne!(df2, target);
        assert_ne!(df2, mtp);
        assert_ne!(mtp, target);
    }
}
