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
        checkpoint_layout: crate::qwen4exp::config::CheckpointLayout::Lily,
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
    assert_eq!(cfg.ring_slots, 2080);
    assert_eq!(cfg.conv_num_groups(), 128);
    assert_eq!(cfg.conv_proj_out(), 512);
    assert_eq!(cfg.mask_token_id, 248_077);
    // Tap l is captured as the mixed attention input entering trunk layer l + 1.
    assert!(!cfg.uses_hc_mean_capture());
    assert_eq!(cfg.attn_block_len(3), 4);
    assert_eq!(cfg.tap_index_at_layer_entry(19), None);
    assert_eq!(cfg.tap_index_at_layer_entry(20), Some(0));
    assert_eq!(cfg.tap_index_at_layer_entry(24), Some(1));
    assert_eq!(cfg.tap_index_at_layer_entry(28), Some(2));
    assert_eq!(cfg.tap_index_at_layer_entry(32), Some(3));
    assert_eq!(cfg.tap_index_at_layer_entry(36), Some(4));
    assert_eq!(cfg.tap_index_at_layer_entry(37), None);
    assert_eq!(cfg.tap_index_at_layer_exit(19), None);
    assert_eq!(cfg.ring_bytes().unwrap(), 5 * 2 * 2080 * 2 * 128 * 2);
    let q8_bytes = cfg.approx_fixed_bytes(DFlash2Pack::Q8_0).unwrap();
    let q4_bytes = cfg.approx_fixed_bytes(DFlash2Pack::Q4K).unwrap();
    assert!(q8_bytes > 500 * 1024 * 1024);
    assert!(
        q4_bytes < q8_bytes,
        "Q4_K ({q4_bytes}) should be smaller than Q8_0 ({q8_bytes})"
    );
}

#[test]
fn parses_incoai_qwen4_dflash2_config() {
    // Matches https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/raw/main/config.json
    let json = br#"{
        "architectures": ["DFlash2DraftModel"],
        "block_size": 8,
        "draft_vocab_size": 248320,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "num_target_layers": null,
            "mask_token_id": 248077,
            "mask_token": "<|MASK|>",
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": null
        },
        "head_dim": 128,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "is_causal": true,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention"
        ],
        "num_attention_heads": 16,
        "num_hidden_layers": 5,
        "num_key_value_heads": 2,
        "partial_rotary_factor": 1.0,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": false
        },
        "rope_theta": 10000000,
        "sliding_window": 2048,
        "use_gemma_norm": false,
        "vocab_size": 248320
    }"#;
    let target = dummy_qwen4_config();
    let cfg =
        DFlash2Config::from_json(json, &target).expect("parse incoai Qwen4 config");
    assert!(cfg.is_v2);
    assert!(cfg.is_causal);
    assert!(!cfg.uses_hc_mean_capture());
    assert_eq!(cfg.max_drafts(), 7);
    assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(cfg.mask_token_id, 248_077);
    assert_eq!(cfg.selector_rank, 256);
}

#[test]
fn parses_incoai_qwen38_and_glm53_bidirectional_dflash2_configs() {
    let qwen38_json = br#"{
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
            "target_layer_ids": [5, 15, 25, 35, 45]
        },
        "head_dim": 128,
        "hidden_size": 2560,
        "intermediate_size": 7680,
        "is_causal": false,
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 1.0 },
        "sliding_window": 2048,
        "use_gemma_norm": false,
        "vocab_size": 248320
    }"#;
    let q38_target = DFlash2TargetInfo {
        hidden_size: 2560,
        vocab_size: 248_320,
        valid_vocab_size: 248_320,
        num_hidden_layers: 48,
        allow_final_norm_tap: false,
    };
    let q38 = DFlash2Config::from_json(qwen38_json, q38_target).expect("parse qwen38");
    assert!(!q38.is_causal);
    assert!(q38.uses_hc_mean_capture());
    assert_eq!(q38.rope_theta, 10_000.0);
    assert_eq!(q38.attn_block_len(1), 8);
    assert_eq!(q38.attn_block_len(5), 8);
    assert_eq!(q38.tap_index_at_layer_entry(6), None);
    assert_eq!(q38.tap_index_at_layer_exit(5), Some(0));
    assert_eq!(q38.tap_index_at_layer_exit(45), Some(4));

    let glm_json = br#"{
        "architectures": ["DFlash2DraftModel"],
        "block_size": 8,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 154856,
            "output_multiplier": 1.0,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [5, 14, 24, 33, 42]
        },
        "head_dim": 128,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "is_causal": false,
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-5,
        "rope_parameters": { "rope_theta": 10000 },
        "sliding_window": 2048,
        "vocab_size": 154880
    }"#;
    let glm_target = crate::glm53::Config::glm53_flash();
    let glm = DFlash2Config::from_json(glm_json, &glm_target).expect("parse glm53");
    assert!(!glm.is_causal);
    assert!(glm.uses_hc_mean_capture());
    assert_eq!(glm.rope_theta, 10_000.0);
    assert!((glm.rms_norm_eps - 1e-5).abs() < 1e-9);
    assert_eq!(glm.tap_index_at_layer_exit(42), Some(4));
}

#[test]
fn parses_inkling2_dflash2_and_qwen35_dflash_v1_configs() {
    let inkling_json = br#"{
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": 30.0,
            "mask_token_id": 200056,
            "selector_rank": 256,
            "selector_softcap_mode": "after_correction",
            "selector_top_k": 16,
            "target_layer_ids": [5, 23, 41, 48]
        },
        "head_dim": 128,
        "hidden_size": 2304,
        "intermediate_size": 6912,
        "is_causal": false,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "rope_parameters": { "rope_theta": 10000.0 },
        "sliding_window": 2048,
        "vocab_size": 201024
    }"#;
    let ink_target = DFlash2TargetInfo {
        hidden_size: 2304,
        vocab_size: 201_024,
        valid_vocab_size: 200_064,
        num_hidden_layers: 48,
        allow_final_norm_tap: true,
    };
    let ink =
        DFlash2Config::from_json(inkling_json, ink_target).expect("parse inkling2");
    assert!(ink.is_v2);
    assert!(ink.has_conv());
    assert!(ink.has_selector());
    assert!(!ink.has_full_attention());
    assert_eq!(ink.valid_vocab_size, 200_064);
    assert_eq!(ink.final_logit_softcapping, 30.0);
    assert_eq!(ink.softcap_mode, SoftcapMode::AfterCorrection);
    assert_eq!(ink.target_layer_ids, vec![5, 23, 41, 48]);
    assert_eq!(ink.attn_block_len(3), 8);

    let q35_4b_json = br#"{
        "architectures": ["DFlashDraftModel"],
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 248077,
            "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29]
        },
        "head_dim": 128,
        "hidden_size": 2560,
        "intermediate_size": 9216,
        "layer_types": [
            "sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "sliding_attention", "full_attention"
        ],
        "num_attention_heads": 32,
        "num_hidden_layers": 6,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "rope_parameters": { "rope_theta": 10000000 },
        "sliding_window": 4096,
        "vocab_size": 248320
    }"#;
    let q35_target = DFlash2TargetInfo {
        hidden_size: 2560,
        vocab_size: 248_320,
        valid_vocab_size: 248_320,
        num_hidden_layers: 32,
        allow_final_norm_tap: false,
    };
    let q35 =
        DFlash2Config::from_json(q35_4b_json, q35_target).expect("parse qwen35-4b");
    assert!(!q35.is_v2);
    assert!(!q35.has_conv());
    assert!(!q35.has_selector());
    assert!(q35.has_full_attention());
    assert_eq!(q35.max_drafts(), 15);
    assert_eq!(q35.attn_block_len(7), 8);
    assert_eq!(q35.attn_block_len(15), 16);
    assert_eq!(q35.layer_is_causal, vec![true, true, true, true, true, false]);
    assert_eq!(
        q35.layer_sliding_window,
        vec![Some(4096), Some(4096), Some(4096), Some(4096), Some(4096), None]
    );
    assert_eq!(q35.ring_slots, 4128);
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
        layer_ring_slots: Vec::new(),
        layer_is_full: Vec::new(),
        num_key_value_heads: 8,
        head_dim: 128,
        ring_slots: 4096,
        window: 2048,
        identity: [0; 32],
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
        let got =
            h.observe(1024 + step * 2, DrafterKind::DFlash2, 5, 5, 0, 20.0, false);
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
        let got =
            h1.observe(4096 + step * 2, DrafterKind::DFlash2, 1, 1, 1, 16.0, false);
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

#[test]
fn gate_dflash2_proposals_with_cost_handles_allow_zero_and_steep_slope() {
    let toks = vec![10, 20, 30, 40, 50];
    // Steep m=1->2 jump (1.32x) with allow_zero drops low-confidence slot 0.
    let dropped = gate_dflash2_proposals_with_cost(
        toks.clone(),
        &[0.20, 0.90, 0.90],
        1.32,
        0.16,
        true,
    );
    assert!(dropped.is_empty());
    // High confidence keeps the full prefix even with steeper slope.
    let high = gate_dflash2_proposals_with_cost(
        toks.clone(),
        &[0.98, 0.96, 0.95, 0.94, 0.92],
        1.32,
        0.16,
        true,
    );
    assert_eq!(high.len(), 5);
    // Without allow_zero, always keeps at least 1 draft.
    let keep1 =
        gate_dflash2_proposals_with_cost(toks, &[0.20, 0.20, 0.20], 1.32, 0.24, false);
    assert_eq!(keep1.len(), 1);
}

#[test]
fn quantize_bf16_to_q4_k_round_trips_and_handles_edge_blocks() {
    let rows = 4usize;
    let cols = 512usize;
    let mut bf16_vals = Vec::with_capacity(rows * cols);
    let mut x = 0x1234_5678_9abc_def0u64;
    for r in 0..rows {
        for c in 0..cols {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let f = if r == 3 && c < 256 {
                // Entire all-zero super-block (d == 0, dmin == 0).
                0.0
            } else if r == 3 && c < 288 {
                // All-positive sub-block (dmin == 0 for this sub-block).
                0.05 + ((x as u32) as f32 / u32::MAX as f32) * 0.4
            } else if r == 3 && c < 320 {
                // All-negative sub-block.
                -(0.05 + ((x as u32) as f32 / u32::MAX as f32) * 0.4)
            } else {
                let u = ((x as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0;
                u * (0.2 + 0.5 * (r as f32))
            };
            bf16_vals.push(half::bf16::from_f32(f).to_bits());
        }
    }
    let q4 = quantize_bf16_to_q4_k(bytemuck::cast_slice(&bf16_vals), rows, cols);
    assert_eq!(q4.len(), rows * (cols / 256) * 144);
    let mut deq = vec![0.0f32; rows * cols];
    crate::gguf::dequantize(crate::gguf::GgmlType::Q4K, &q4, &mut deq).unwrap();

    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut max_err = 0.0f32;
    for (i, &bits) in bf16_vals.iter().enumerate() {
        let want = half::bf16::from_bits(bits).to_f32();
        let got = deq[i];
        let err = (got - want).abs();
        max_err = max_err.max(err);
        sq_err += f64::from(err) * f64::from(err);
        sq_ref += f64::from(want) * f64::from(want);
        if i >= 3 * cols && i < 3 * cols + 256 {
            assert_eq!(got, 0.0, "all-zero super-block must dequantize to 0.0");
        }
    }
    let rel_rmse = (sq_err / sq_ref).sqrt();
    assert!(
        rel_rmse < 0.08,
        "Q4_K relative RMSE too high: {rel_rmse:.4} (max_err={max_err:.4})"
    );
}

#[test]
fn resolve_dflash2_pack_precedence() {
    assert_eq!(resolve_dflash2_pack_from(None, None, false), DFlash2Pack::Q8_0);
    assert_eq!(resolve_dflash2_pack_from(None, None, true), DFlash2Pack::Q4K);
    assert_eq!(resolve_dflash2_pack_from(Some("q4"), None, false), DFlash2Pack::Q4K);
    assert_eq!(resolve_dflash2_pack_from(Some("q8"), None, true), DFlash2Pack::Q8_0);
    assert_eq!(resolve_dflash2_pack_from(Some("bf16"), None, true), DFlash2Pack::Bf16);
    assert_eq!(resolve_dflash2_pack_from(None, Some("0"), true), DFlash2Pack::Bf16);
    assert_eq!(resolve_dflash2_pack_from(None, Some("1"), true), DFlash2Pack::Q8_0);
}

impl DFlash2State {
    /// Compare the live suffix in chronological order across physical wrap
    /// without copying every session's complete ring to the host.
    pub(crate) fn recent_kv(&self, end: usize, rows: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        for (l, (k, v)) in self.k_rings.iter().zip(&self.v_rings).enumerate() {
            let slots = self.layer_ring_slots[l];
            let stride = k.byte_len() / slots;
            for pos in end - rows..end {
                let start = pos % slots * stride;
                for tensor in [k, v] {
                    bytes.extend_from_slice(&tensor.raw_bytes()[start..start + stride]);
                }
            }
        }
        bytes
    }
}

#[test]
fn full_attention_capacity_tracks_restore_and_regrowth() -> Result<()> {
    let ctx = MetalContext::new()?;
    let rings = || -> Result<Vec<Tensor>> {
        [8, 16, 16]
            .into_iter()
            .map(|n| Tensor::zeros(&ctx, &[n, 1, 128], DType::BF16))
            .collect()
    };
    let mut s = DFlash2State {
        k_rings: rings()?,
        v_rings: rings()?,
        layer_ring_slots: vec![8, 16, 16],
        layer_is_full: vec![false, true, true],
        num_key_value_heads: 1,
        head_dim: 128,
        ring_slots: 8,
        window: 4,
        identity: [0; 32],
        rng_counter: std::cell::Cell::new(0),
    };
    for (i, t) in s.k_rings.iter().chain(&s.v_rings).enumerate() {
        t.write_bytes(&vec![i as u8 + 1; t.byte_len()])?;
    }
    let prefix = s.recent_kv(8, 8);
    let snap = s.snapshot(&ctx)?;
    for _ in 0..2 {
        assert_eq!(s.full_capacity(), 16);
        s.ensure_full_capacity_for_pos(&ctx, 32, 8)?;
        assert!(s.full_capacity() >= 32);
        assert_eq!(s.layer_ring_slots[0], 8);
        assert!(s.recent_kv(8, 8) == prefix);
        s.restore(&ctx, &snap)?;
    }
    Ok(())
}

#[test]
fn ring_2080_wrap_and_rollback_never_alias_live_window() {
    let window = 2048usize;
    let slots = ring_slots_for_window(window).unwrap();
    assert_eq!(slots, 2080);

    // Simulate a ring buffer of slot -> written position across 3 full wraps,
    // including speculative rollback at exact wrap boundaries (e.g. pos=2076
    // writing 8 rows and rolling back to kept = 1..=8).
    let mut ring = vec![usize::MAX; slots];
    let mut pos = 0usize;
    // Prefill in 256-row chunks past 2 wraps.
    for _ in 0..20 {
        for r in 0..256 {
            let p = pos + r;
            ring[p % slots] = p;
        }
        pos += 256;
        let live_start = pos.saturating_sub(window);
        for t in live_start..pos {
            assert_eq!(ring[t % slots], t, "prefill aliased live pos {t} at pos={pos}");
        }
    }

    // Walk across multiple exact wrap boundaries (pos near k * 2080) with
    // speculative overwrites of up to MAX_BLOCK_SIZE (16) rows and rollback.
    for base in [2048usize, 2076, 2079, 2080, 4155, 4160, 6235] {
        ring.fill(usize::MAX);
        let fill_start = base.saturating_sub(window);
        for t in fill_start..base {
            ring[t % slots] = t;
        }
        for kept in 1..=MAX_BLOCK_SIZE {
            // Speculative writes up to 16 rows ahead at base..base+MAX_BLOCK_SIZE.
            for r in 0..MAX_BLOCK_SIZE {
                ring[(base + r) % slots] = base + r;
            }
            // Roll back to `base + kept`: every live key in any block query's
            // window [base + kept + 1 - window .. base + kept) must remain intact!
            let new_pos = base + kept;
            let live_start = (new_pos + 1).saturating_sub(window);
            for t in live_start..new_pos {
                assert_eq!(
                    ring[t % slots],
                    t,
                    "rollback aliased live pos {t} at base={base} kept={kept}"
                );
            }
            // Restore ring for next `kept` trial.
            for t in fill_start..base {
                ring[t % slots] = t;
            }
        }
    }
}

#[test]
fn q4k_pack_uses_q8_0_codebooks_and_saves_92_mib_on_inkling2() {
    let inkling_json = br#"{
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": 30.0,
            "mask_token_id": 200056,
            "selector_rank": 256,
            "selector_softcap_mode": "after_correction",
            "selector_top_k": 16,
            "target_layer_ids": [5, 23, 41, 48]
        },
        "head_dim": 128,
        "hidden_size": 2304,
        "intermediate_size": 6912,
        "is_causal": false,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "rope_parameters": { "rope_theta": 10000.0 },
        "sliding_window": 2048,
        "vocab_size": 201024
    }"#;
    let target = DFlash2TargetInfo {
        hidden_size: 2304,
        vocab_size: 201_024,
        valid_vocab_size: 200_064,
        num_hidden_layers: 48,
        allow_final_norm_tap: true,
    };
    let cfg = DFlash2Config::from_json(inkling_json, target).unwrap();
    assert_eq!(cfg.ring_slots, 2080);
    assert_eq!(cfg.ring_bytes().unwrap(), 5 * 2 * 2080 * 8 * 128 * 2);
    assert!(!cfg.uses_q8_codebooks(DFlash2Pack::Bf16, true));
    assert!(!cfg.uses_q8_codebooks(DFlash2Pack::Q8_0, true));
    assert!(!cfg.uses_q8_codebooks(DFlash2Pack::Q4K, false));
    assert!(cfg.uses_q8_codebooks(DFlash2Pack::Q4K, true));
    // Q8_0 codebooks save 2 * 201024 * (512 - 272) = 96,491,520 bytes (~92.0 MiB).
    let q4_bf16_cb = cfg.approx_weight_bytes(DFlash2Pack::Q4K);
    let q4_q8_cb = cfg.approx_weight_bytes_with_codebooks(DFlash2Pack::Q4K, true);
    let q8_w = cfg.approx_weight_bytes(DFlash2Pack::Q8_0);
    assert_eq!(q4_bf16_cb - q4_q8_cb, 2 * 201_024 * (512 - 272));
    assert!(
        q4_q8_cb < 330 * (1 << 20),
        "slim Q4K+Q8_0-cb weights {q4_q8_cb} should be < 330 MiB"
    );
    assert!(q8_w > q4_q8_cb + 150 * (1 << 20));
    // 256-row prefill cap saves > 30 MiB in aux_prefill vs 2048 rows (and keeps
    // total DFlash2 scratch compact at < 25 MiB).
    assert!(cfg.approx_scratch_bytes(256) < 25 * (1 << 20));
    assert!(
        cfg.approx_scratch_bytes(256) + (30 << 20) < cfg.approx_scratch_bytes(2048)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn materialize_runs_chunked_matches_unchunked_across_boundaries() -> Result<()> {
    use crate::kernels::glm53::QWeight;
    use crate::metal::MetalContext;
    use crate::weights::{GgufLinear, LinearWeights};

    let ctx = MetalContext::new()?;
    let (h, nq, nkv, hd, ff, window) = (128usize, 1, 1, 128, 256, 600);
    let ring_slots = ring_slots_for_window(window)?;
    let cfg = DFlash2Config {
        num_hidden_layers: 1,
        hidden_size: h,
        intermediate_size: ff,
        num_attention_heads: nq,
        num_key_value_heads: nkv,
        head_dim: hd,
        vocab_size: 256,
        valid_vocab_size: 256,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        sliding_window: window,
        ring_slots,
        is_causal: false,
        layer_is_causal: vec![false],
        layer_sliding_window: vec![Some(window)],
        is_v2: false,
        block_size: 8,
        target_layer_ids: vec![0],
        mask_token_id: 1,
        conv_kernel_size: 0,
        conv_group_size: 0,
        selector_rank: 0,
        selector_top_k: 16,
        output_multiplier: 1.0,
        final_logit_softcapping: 0.0,
        softcap_mode: SoftcapMode::BeforeCorrection,
        identity: [0; 32],
    };

    let rng = std::cell::Cell::new(0x9e37_79b9_7f4a_7c15u64);
    let next_bf16 = || -> u16 {
        let next = rng
            .get()
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng.set(next);
        let f = (((next >> 33) as u32) as f32 / (u32::MAX as f32)) * 0.4 - 0.2;
        bf16::from_f32(f).to_bits()
    };
    let make_bf16 = |shape: &[usize]| -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let data: Vec<u16> = (0..n).map(|_| next_bf16()).collect();
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&data), shape, DType::BF16)
    };
    let make_lin = |rows: usize, cols: usize| -> Result<LinearWeights> {
        let data: Vec<u16> = (0..rows * cols).map(|_| next_bf16()).collect();
        let qw = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&data),
            crate::gguf::GgmlType::Bf16,
            cols,
            rows,
        )?;
        Ok(LinearWeights::Gguf(GgufLinear { parts: vec![qw] }))
    };

    let weights = DFlash2Weights {
        verify_cost: None,
        config: cfg.clone(),
        hybrid_path: None,
        fc: make_lin(h, h)?,
        hidden_norm: make_bf16(&[h])?,
        layers: vec![DFlash2LayerWeights {
            input_layernorm: make_bf16(&[h])?,
            post_attention_layernorm: make_bf16(&[h])?,
            q_norm: make_bf16(&[hd])?,
            k_norm: make_bf16(&[hd])?,
            q_proj: make_lin(nq * hd, h)?,
            k_proj: make_lin(nkv * hd, h)?,
            v_proj: make_lin(nkv * hd, h)?,
            o_proj: make_lin(h, nq * hd)?,
            gate_proj: make_lin(ff, h)?,
            up_proj: make_lin(ff, h)?,
            down_proj: make_lin(h, ff)?,
            attention_conv: None,
            mlp_conv: None,
        }],
        norm: make_bf16(&[h])?,
        selector: None,
        buffers: Vec::new(),
        bytes: 0,
    };

    let sc_chunked =
        DFlash2Scratch::new_with_prefill_cap(&ctx, &cfg, 513, cfg.block_size, None)?;
    assert_eq!(sc_chunked.mat_cap, MAT_CHUNK_ROWS);
    let mut sc_wide =
        DFlash2Scratch::new_with_prefill_cap(&ctx, &cfg, 513, cfg.block_size, None)?;
    sc_wide.mat_cap = 513;
    sc_wide.ctx_hidden = Tensor::zeros(&ctx, &[513, h], DType::BF16)?;
    sc_wide.ctx_k = Tensor::zeros(&ctx, &[513, nkv * hd], DType::BF16)?;
    sc_wide.ctx_v = Tensor::zeros(&ctx, &[513, nkv * hd], DType::BF16)?;

    let dequant = Tensor::zeros(&ctx, &[513 * h], DType::BF16)?;

    for &rows in &[255usize, 256, 257, 513] {
        let aux = make_bf16(&[rows, h])?;
        let st_chunked = DFlash2State::new(&ctx, &cfg)?;
        let st_wide = DFlash2State::new(&ctx, &cfg)?;
        let pos0 = ring_slots - 10; // forces wrap inside the materialized run!

        let pass = ctx.begin()?;
        weights.materialize_ctx(
            &ctx,
            &pass,
            &st_chunked,
            &sc_chunked,
            &aux,
            rows,
            rows,
            pos0,
            -2,
            &dequant,
        )?;
        weights.materialize_ctx(
            &ctx, &pass, &st_wide, &sc_wide, &aux, rows, rows, pos0, -2, &dequant,
        )?;
        pass.commit_wait()?;

        assert_eq!(
            st_chunked.k_rings[0].raw_bytes(),
            st_wide.k_rings[0].raw_bytes(),
            "chunked vs unchunked K ring mismatch at rows={rows}"
        );
        assert_eq!(
            st_chunked.v_rings[0].raw_bytes(),
            st_wide.v_rings[0].raw_bytes(),
            "chunked vs unchunked V ring mismatch at rows={rows}"
        );
    }
    Ok(())
}

impl DFlash2Config {
    /// A small drafter with a sliding layer of window 8 and a full one.
    pub(crate) fn disk_test() -> Self {
        let window = 8;
        Self {
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 16,
            intermediate_size: 32,
            vocab_size: 256,
            valid_vocab_size: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            sliding_window: window,
            ring_slots: ring_slots_for_window(window).expect("small window"),
            is_causal: false,
            layer_is_causal: vec![false, false],
            layer_sliding_window: vec![Some(window), None],
            is_v2: false,
            block_size: 8,
            target_layer_ids: vec![0],
            mask_token_id: 1,
            conv_kernel_size: 0,
            conv_group_size: 0,
            selector_rank: 0,
            selector_top_k: 16,
            output_multiplier: 1.0,
            final_logit_softcapping: 0.0,
            softcap_mode: SoftcapMode::BeforeCorrection,
            identity: [7; 32],
        }
    }
}

impl DFlash2State {
    /// Rings of 256 full slots in which every row differs.
    pub(crate) fn disk_test(ctx: &MetalContext, cfg: &DFlash2Config) -> Result<Self> {
        let state = Self::new_with_full_slots(ctx, cfg, 256)?;
        for (t, ring) in state.k_rings.iter().chain(&state.v_rings).enumerate() {
            let stride = ring.byte_len() / ring.shape()[0];
            let rows: Vec<u8> = (0..ring.byte_len())
                .map(|i| (i / stride * 31 + i * 7 + t) as u8)
                .collect();
            ring.write_bytes(&rows)?;
        }
        Ok(state)
    }

    /// The rows a session at `pos` drafts from, by position: rings of another
    /// size keep the same row elsewhere.
    pub(crate) fn context_rows(&self, pos: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for (l, ring) in self.rings().into_iter().enumerate() {
            for t in [&self.k_rings[l], &self.v_rings[l]] {
                let stride = t.byte_len() / ring.slots;
                out.extend((pos - pos.min(ring.window)..pos).map(|at| {
                    t.raw_bytes()[at % ring.slots * stride..][..stride].to_vec()
                }));
            }
        }
        out
    }
}

pub(crate) fn layout_bytes(layout: &[Segment]) -> Vec<u8> {
    let mut out = Vec::new();
    // SAFETY: the tests keep the rings alive and idle over the call.
    unsafe { crate::engine::write_layout(layout, &mut out, None) }.expect("a Vec");
    out
}

/// A session read back from disk has to draft from the same context rows as
/// the one that was written, before and after the ring wraps.
#[test]
fn dflash2_context_rows_survive_the_disk() -> Result<()> {
    let ctx = MetalContext::new()?;
    let cfg = DFlash2Config::disk_test();
    let slots = cfg.ring_slots;
    for pos in [3, slots - 1, slots + 5] {
        let saved = DFlash2State::disk_test(&ctx, &cfg)?;
        let written = layout_bytes(&saved.layout(pos));
        assert_eq!(written, layout_bytes(&saved.snapshot(&ctx)?.layout(pos)));

        let mut file = &written[..];
        let snapshot = DFlash2Snapshot::read(&ctx, &cfg, slots, pos, &mut file)?;
        assert!(file.is_empty(), "{} bytes left at {pos}", file.len());
        // A file cut short, in the last ring or before the first.
        for len in [written.len() - 1, 0] {
            let mut cut = &written[..len];
            let cut = DFlash2Snapshot::read(&ctx, &cfg, slots, pos, &mut cut);
            assert!(cut.is_err(), "{len} of {} bytes read at {pos}", written.len());
        }
        let mut resumed = DFlash2State::new_with_full_slots(&ctx, &cfg, 256)?;
        resumed.restore(&ctx, &snapshot)?;
        assert_eq!(saved.context_rows(pos), resumed.context_rows(pos), "at {pos}");
    }
    Ok(())
}

/// Glimmer and Qwen4 give the drafter more slots than its config asks for, so
/// that a prefill chunk fits past the window. A session from disk keeps them,
/// also when a load with other slots wrote it.
#[test]
fn dflash2_section_restores_rows_into_rings_of_any_size() -> Result<()> {
    let ctx = MetalContext::new()?;
    let cfg = DFlash2Config::disk_test();
    let wide = cfg.ring_slots + 24;
    for pos in [0, 3, cfg.ring_slots - 1, cfg.ring_slots + 5] {
        for flag in [false, true] {
            let saved = DFlash2State::disk_test(&ctx, &cfg)?;
            let written = layout_bytes(&saved.section(pos, flag));
            let snapshot = saved.snapshot(&ctx)?;
            assert_eq!(written, layout_bytes(&snapshot.section(pos, flag)));

            let mut file = &written[..];
            let (snapshot, read_flag) =
                DFlash2Snapshot::read_section(&ctx, &cfg, wide, pos, &mut file)?
                    .expect("a good section");
            assert!(file.is_empty());
            assert_eq!(read_flag, flag);
            let mut resumed = DFlash2State::new_with_slots(&ctx, &cfg, wide, 256)?;
            resumed.restore(&ctx, &snapshot)?;
            assert_eq!(resumed.layer_ring_slots[0], wide);
            assert_eq!(saved.context_rows(pos), resumed.context_rows(pos), "at {pos}");
            // The same rows written from rings that wrap elsewhere.
            assert_eq!(written, layout_bytes(&resumed.section(pos, flag)));
        }
    }
    Ok(())
}

/// A drafter section at `pos` with every row different, made without a GPU.
fn section_of(cfg: &DFlash2Config, pos: usize, flag: bool) -> Vec<u8> {
    let rings = DFlash2Snapshot::rings_at(cfg, cfg.ring_slots, pos).expect("rings");
    let shape = [cfg.num_key_value_heads, cfg.head_dim];
    let stride = shape[0] * shape[1] * 2;
    let rows: usize = rings.iter().map(|ring| 2 * pos.min(ring.window)).sum();
    let rows: Vec<u8> =
        (0..rows * stride).map(|i| (i / stride * 31 + i * 7) as u8).collect();
    let header = section_header(&cfg.identity, shape, &rings, pos, flag);
    let mut out = section_head(header, rows.chunks_exact(stride));
    out.extend(rows);
    out
}

fn read_rows(
    cfg: &DFlash2Config,
    pos: usize,
    mut section: &[u8],
) -> Result<(Vec<u8>, bool)> {
    DFlash2Snapshot::section_rows(cfg, cfg.ring_slots, pos, &mut section)
}

#[test]
fn a_damaged_dflash2_section_is_refused() -> Result<()> {
    let cfg = DFlash2Config::disk_test();
    let pos = cfg.ring_slots + 5;
    let good = section_of(&cfg, pos, true);
    let (rows, flag) = read_rows(&cfg, pos, &good)?;
    assert!(flag && good.ends_with(&rows));
    // 8 rows of the sliding layer and all of the full one, keys and values.
    assert_eq!(rows.len(), 2 * (8 + pos) * 64);

    // None at all, cut in the magic, the header, the rows, before the last byte.
    for len in [0, 5, 60, good.len() / 2, good.len() - 1] {
        assert!(read_rows(&cfg, pos, &good[..len]).is_err(), "{len} bytes");
    }
    let mut long = good.clone();
    long.push(0);
    assert!(read_rows(&cfg, pos, &long).is_err(), "bytes past the end");
    for at in 0..good.len() {
        let mut bad = good.clone();
        bad[at] ^= 1;
        assert!(read_rows(&cfg, pos, &bad).is_err(), "a flipped bit in byte {at}");
    }
    let mut swapped = good.clone();
    let (head, last) = swapped.split_at_mut(good.len() - 64);
    let before = head.len() - 64;
    head[before..].swap_with_slice(last);
    assert_ne!(swapped, good);
    assert!(read_rows(&cfg, pos, &swapped).is_err(), "rows out of order");
    Ok(())
}

#[test]
fn a_dflash2_section_of_another_drafter_is_refused() {
    let cfg = DFlash2Config::disk_test();
    let pos = 20;
    let section = section_of(&cfg, pos, false);
    assert!(read_rows(&cfg, pos, &section).is_ok());
    let other = |change: &dyn Fn(&mut DFlash2Config)| {
        let mut cfg = cfg.clone();
        change(&mut cfg);
        cfg
    };
    for (what, cfg) in [
        ("weights", other(&|c| c.identity = [8; 32])),
        // As many bytes a row, and in all.
        ("heads", other(&|c| (c.num_key_value_heads, c.head_dim) = (4, 8))),
        ("head size", other(&|c| c.head_dim = 32)),
        ("window", other(&|c| c.sliding_window = 7)),
        ("layers", other(&|c| c.layer_sliding_window = vec![Some(8); 3])),
    ] {
        assert!(read_rows(&cfg, pos, &section).is_err(), "took other {what}");
    }
    assert!(read_rows(&cfg, pos + 1, &section).is_err(), "took another position");
}

/// A load without a drafter resumes a session that one with a drafter wrote,
/// but still notices a file that is not what it seems.
#[test]
fn a_load_without_a_drafter_passes_over_its_section() -> Result<()> {
    let section = section_of(&DFlash2Config::disk_test(), 3, true);
    skip_section(&mut &section[..], "test")?;
    skip_section(&mut &[][..], "test")?;
    for bytes in [&section[1..], &section[..4], &[0][..]] {
        assert!(skip_section(&mut &bytes[..], "test").is_err());
    }
    Ok(())
}

/// Streaming zero-copy BF16 -> Q8_0NaxTile16x32, Q8_0, and Q4_K quantization
/// must be bit-identical to full-tensor quantization + repacking across exact
/// and non-multiple-of-16 row counts while keeping the reusable staging buffer
/// bounded within `STREAM_STAGE_BYTES`.
#[test]
fn streaming_dflash2_quantization_is_bit_identical_and_bounds_stage_ram() -> Result<()>
{
    let dir = std::env::temp_dir()
        .join(format!("lily-dflash2-stream-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;

    for &(rows, cols) in
        &[(1usize, 32usize), (15, 64), (16, 256), (17, 256), (133, 256)]
    {
        let mut raw = vec![0u8; rows * cols * 2];
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let val = if idx % 29 == 0 {
                    0.0f32
                } else {
                    (((idx as f32) * 0.137).sin() * 2.5) - 0.15
                };
                let bits = bf16::from_f32(val).to_bits().to_le_bytes();
                raw[idx * 2] = bits[0];
                raw[idx * 2 + 1] = bits[1];
            }
        }

        let path = dir.join(format!("t_{rows}x{cols}.bin"));
        std::fs::write(&path, &raw)?;
        let file = std::fs::File::open(&path)?;

        // 1. Streaming Q8_0 vs full-tensor Q8_0.
        let ref_q8 = quantize_bf16_to_q8_0(&raw, rows, cols);
        let row_bytes_q8 = (cols / 32) * 34;
        let mut got_q8 = vec![0xAAu8; rows * row_bytes_q8];
        let mut stage = Vec::new();
        stream_bf16_chunks(
            &file,
            0,
            rows,
            cols,
            &mut stage,
            |r0, chunk_rows, chunk| {
                quantize_bf16_to_q8_0_into(
                    chunk,
                    chunk_rows,
                    cols,
                    &mut got_q8[r0 * row_bytes_q8..(r0 + chunk_rows) * row_bytes_q8],
                );
                Ok(())
            },
        )?;
        assert_eq!(got_q8, ref_q8, "streaming Q8_0 mismatch for {rows}x{cols}");
        assert!(
            stage.len() <= STREAM_STAGE_BYTES + 16 * cols * 2,
            "stage buffer exceeded cap: {}",
            stage.len()
        );

        // 2. Streaming Q8_0NaxTile16x32 (pre-filled with 0xCC to catch unzeroed padding!)
        //    vs full-tensor Q8_0 + repack_q8_0_nax_tile_par.
        #[cfg(target_os = "linux")]
        {
            let ref_rep = repack_q8_0_nax_tile_par(&ref_q8, cols, rows)?;
            let tile_strip_bytes = (cols / 32) * 544;
            let mut got_rep = vec![0xCCu8; rows.div_ceil(16) * tile_strip_bytes];
            stream_bf16_chunks(
                &file,
                0,
                rows,
                cols,
                &mut stage,
                |r0, chunk_rows, chunk| {
                    let nt0 = r0 / 16;
                    let n_tiles = chunk_rows.div_ceil(16);
                    quantize_bf16_to_q8_0_nax_tile_into(
                        chunk,
                        cols,
                        chunk_rows,
                        &mut got_rep[nt0 * tile_strip_bytes
                            ..(nt0 + n_tiles) * tile_strip_bytes],
                    );
                    Ok(())
                },
            )?;
            assert_eq!(
                got_rep, ref_rep,
                "streaming Q8_0NaxTile16x32 mismatch for {rows}x{cols}"
            );
        }

        // 3. Streaming Q4_K vs full-tensor Q4_K.
        if cols.is_multiple_of(256) {
            let ref_q4 = quantize_bf16_to_q4_k(&raw, rows, cols);
            let row_bytes_q4 = (cols / 256) * 144;
            let mut got_q4 = vec![0x55u8; rows * row_bytes_q4];
            stream_bf16_chunks(
                &file,
                0,
                rows,
                cols,
                &mut stage,
                |r0, chunk_rows, chunk| {
                    quantize_bf16_to_q4_k_into(
                        chunk,
                        chunk_rows,
                        cols,
                        &mut got_q4
                            [r0 * row_bytes_q4..(r0 + chunk_rows) * row_bytes_q4],
                    );
                    Ok(())
                },
            )?;
            assert_eq!(got_q4, ref_q4, "streaming Q4_K mismatch for {rows}x{cols}");
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn attn_lane_desc_layout_and_inactive_sentinel() {
    assert_eq!(std::mem::size_of::<kd::DFlash2AttnLaneDesc>(), 64);
    assert_eq!(kd::ATTN_LANE_DESC_U32S, 16);
    let empty = kd::DFlash2AttnLaneDesc::inactive();
    assert_eq!(empty.row_count, 0);
    assert_eq!(empty.chunks, 0);
    let sample = kd::DFlash2AttnLaneDesc {
        k_ring_lo: 0x1111_2222,
        k_ring_hi: 0x3333_4444,
        v_ring_lo: 0x5555_6666,
        v_ring_hi: 0x7777_8888,
        base_pos: 16_384,
        rope_delta: -7,
        ring_slots: 2080,
        window: 2048,
        row_offset: 24,
        row_count: 6,
        chunks: 16,
        partial_offset: 132 * 16,
        _pad: [0; 4],
    };
    let words: &[u32] = bytemuck::cast_slice(std::slice::from_ref(&sample));
    assert_eq!(words.len(), 16);
    assert_eq!(words[0], 0x1111_2222);
    assert_eq!(words[1], 0x3333_4444);
    assert_eq!(words[2], 0x5555_6666);
    assert_eq!(words[3], 0x7777_8888);
    assert_eq!(words[4], 16_384);
    assert_eq!(words[5] as i32, -7);
    assert_eq!(words[6], 2080);
    assert_eq!(words[7], 2048);
    assert_eq!(words[8], 24);
    assert_eq!(words[9], 6);
    assert_eq!(words[10], 16);
    assert_eq!(words[11], 132 * 16);
}

#[cfg(target_os = "linux")]
#[test]
fn batched_grouped_qk_norm_rope_and_ring_attn_bit_exact_vs_solo() -> Result<()> {
    let ctx = MetalContext::new()?;
    let nq = 16usize;
    let nkv = 2usize;
    let hd = 128usize;
    let eps = 1e-6f32;
    let theta = 10_000_000.0f32;

    let mut seed = 0xfeed_beef_cafe_babe_u64;
    let mut next_bf16 = |scale: f32| -> u16 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let f =
            (((seed >> 33) as u32) as f32 / (u32::MAX as f32)) * 2.0 * scale - scale;
        bf16::from_f32(f).to_bits()
    };
    let mut make_bf16 = |shape: &[usize], scale: f32| -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let data: Vec<u16> = (0..n).map(|_| next_bf16(scale)).collect();
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&data), shape, DType::BF16)
    };

    let q_norm = make_bf16(&[hd], 1.2)?;
    let k_norm = make_bf16(&[hd], 1.2)?;

    // Test heterogeneous lanes across B = 1, 2, 4, 8 including mixed context
    // positions (short < 256, medium 512, 1K, 4K, 16K), ring wraps, different
    // per-lane ring capacities/windows, variable row counts M_lane, negative
    // and positive rope deltas, and inactive (M_lane = 0) lanes.
    struct LaneCfg {
        pos: usize,
        rope_delta: i64,
        ring_slots: usize,
        window: usize,
        row_count: usize,
    }
    let all_lanes = [
        LaneCfg { pos: 7, rope_delta: 0, ring_slots: 2080, window: 2048, row_count: 3 },
        LaneCfg {
            pos: 512,
            rope_delta: -2,
            ring_slots: 2080,
            window: 2048,
            row_count: 8,
        },
        LaneCfg {
            pos: 1024,
            rope_delta: 3,
            ring_slots: 2080,
            window: 2048,
            row_count: 5,
        },
        LaneCfg { pos: 0, rope_delta: 0, ring_slots: 2080, window: 2048, row_count: 0 },
        LaneCfg {
            pos: 2079,
            rope_delta: -5,
            ring_slots: 2080,
            window: 2048,
            row_count: 7,
        },
        LaneCfg {
            pos: 4096,
            rope_delta: 1,
            ring_slots: 4096,
            window: 4088,
            row_count: 4,
        },
        LaneCfg { pos: 0, rope_delta: 0, ring_slots: 2080, window: 2048, row_count: 0 },
        LaneCfg {
            pos: 16_384,
            rope_delta: -1,
            ring_slots: 2080,
            window: 2048,
            row_count: 6,
        },
    ];

    let mut k_rings = Vec::with_capacity(all_lanes.len());
    let mut v_rings = Vec::with_capacity(all_lanes.len());
    for lc in &all_lanes {
        k_rings.push(make_bf16(&[lc.ring_slots, nkv, hd], 0.35)?);
        v_rings.push(make_bf16(&[lc.ring_slots, nkv, hd], 0.35)?);
    }

    for &is_causal in &[true, false] {
        for &batch in &[1usize, 2, 4, 8] {
            let lanes = &all_lanes[..batch];
            let block_stride = 8usize;
            let total_rows = batch * block_stride;
            let q_init = make_bf16(&[total_rows, nq, hd], 0.5)?;
            let k_init = make_bf16(&[total_rows, nkv, hd], 0.5)?;
            let v_init = make_bf16(&[total_rows, nkv, hd], 0.5)?;

            // Sentinel pattern in output buffers to verify inactive lanes and
            // unused tail rows are never overwritten.
            let sentinel = vec![0x7E55u16; total_rows * nq * hd];
            let q_solo = Tensor::from_bytes(
                &ctx,
                q_init.raw_bytes(),
                &[total_rows, nq, hd],
                DType::BF16,
            )?;
            let k_solo = Tensor::from_bytes(
                &ctx,
                k_init.raw_bytes(),
                &[total_rows, nkv, hd],
                DType::BF16,
            )?;
            let out_solo = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sentinel),
                &[total_rows, nq, hd],
                DType::BF16,
            )?;
            let partial_solo = Tensor::zeros(
                &ctx,
                &[block_stride, nq, kd::ATTN_SPLIT_CHUNKS, kd::ATTN_PARTIAL_STRIDE],
                DType::F32,
            )?;

            // 1. Per-session solo reference loop.
            let pass_solo = ctx.begin_concurrent()?;
            for (bi, lc) in lanes.iter().enumerate() {
                if lc.row_count == 0 {
                    continue;
                }
                let row_off = bi * block_stride;
                let qb = q_solo.view(row_off * nq * hd, &[lc.row_count, nq, hd])?;
                let kb = k_solo.view(row_off * nkv * hd, &[lc.row_count, nkv, hd])?;
                let vb = v_init.view(row_off * nkv * hd, &[lc.row_count, nkv, hd])?;
                let ob = out_solo.view(row_off * nq * hd, &[lc.row_count, nq, hd])?;
                kd::qk_norm_rope_bf16(
                    &ctx,
                    &pass_solo,
                    &qb,
                    &kb,
                    &q_norm,
                    &k_norm,
                    lc.row_count,
                    Pos::host(lc.pos),
                    lc.rope_delta,
                    nq,
                    nkv,
                    eps,
                    theta,
                )?;
                pass_solo.level_barrier(&[&q_solo, &k_solo])?;
                let chunks = attention_chunks(lc.pos);
                kd::attn_bf16(
                    &ctx,
                    &pass_solo,
                    &qb,
                    &k_rings[bi],
                    &v_rings[bi],
                    &kb,
                    &vb,
                    &partial_solo,
                    &ob,
                    lc.row_count,
                    Pos::host(lc.pos),
                    nq,
                    nkv,
                    lc.ring_slots,
                    lc.window,
                    chunks,
                    is_causal,
                )?;
                if bi + 1 < batch && chunks > 1 {
                    pass_solo.level_barrier(&[&partial_solo])?;
                }
            }
            pass_solo.end()?.commit()?.wait_polled()?;

            // 2. Grouped batched dispatches (1 QK-norm + 1 split + <=1 combine).
            let q_batch = Tensor::from_bytes(
                &ctx,
                q_init.raw_bytes(),
                &[total_rows, nq, hd],
                DType::BF16,
            )?;
            let k_batch = Tensor::from_bytes(
                &ctx,
                k_init.raw_bytes(),
                &[total_rows, nkv, hd],
                DType::BF16,
            )?;
            let out_batch = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sentinel),
                &[total_rows, nq, hd],
                DType::BF16,
            )?;
            let partial_batch = Tensor::zeros(
                &ctx,
                &[total_rows, nq, kd::ATTN_SPLIT_CHUNKS, kd::ATTN_PARTIAL_STRIDE],
                DType::F32,
            )?;
            let partial_per_row = nq * kd::ATTN_SPLIT_CHUNKS * kd::ATTN_PARTIAL_STRIDE;
            let mut descs = Vec::with_capacity(batch);
            let mut max_rows = 0usize;
            let mut max_chunks = 0usize;
            for (bi, lc) in lanes.iter().enumerate() {
                let row_off = bi * block_stride;
                let chunks =
                    if lc.row_count == 0 { 0 } else { attention_chunks(lc.pos) };
                descs.push(kd::DFlash2AttnLaneDesc::new(
                    &k_rings[bi],
                    &v_rings[bi],
                    lc.pos,
                    lc.rope_delta,
                    lc.ring_slots,
                    lc.window,
                    row_off,
                    lc.row_count,
                    chunks,
                    row_off * partial_per_row,
                    nkv,
                )?);
                max_rows = max_rows.max(lc.row_count);
                max_chunks = max_chunks.max(chunks);
            }
            let lane_descs = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&descs),
                &[batch * kd::ATTN_LANE_DESC_U32S],
                DType::U32,
            )?;

            let pass_batch = ctx.begin_concurrent()?;
            kd::qk_norm_rope_batched_bf16(
                &ctx,
                &pass_batch,
                &q_batch,
                &k_batch,
                &q_norm,
                &k_norm,
                &lane_descs,
                batch,
                max_rows,
                nq,
                nkv,
                eps,
                theta,
            )?;
            pass_batch.level_barrier(&[&q_batch, &k_batch])?;
            kd::attn_batched_bf16(
                &ctx,
                &pass_batch,
                &q_batch,
                &k_batch,
                &v_init,
                &partial_batch,
                &out_batch,
                &lane_descs,
                batch,
                max_rows,
                max_chunks,
                nq,
                nkv,
                is_causal,
            )?;
            pass_batch.end()?.commit()?.wait_polled()?;

            assert_eq!(
                q_batch.raw_bytes(),
                q_solo.raw_bytes(),
                "Q mismatch (is_causal={is_causal}, B={batch})"
            );
            assert_eq!(
                k_batch.raw_bytes(),
                k_solo.raw_bytes(),
                "K mismatch (is_causal={is_causal}, B={batch})"
            );
            assert_eq!(
                out_batch.raw_bytes(),
                out_solo.raw_bytes(),
                "attn_out mismatch (is_causal={is_causal}, B={batch})"
            );
        }
    }
    Ok(())
}
