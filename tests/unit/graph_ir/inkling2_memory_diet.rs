//! Memory-diet and resident-vs-streaming sizing tests for
//! [`Inkling2GraphExec`], composing PR #277's diet (`PagedEmbed`, compact
//! prefill scratch, omitted `rel_table`, slim `DFlash2`, and BF16 controller
//! repack credit) with PR #278's Q8 K/V cache accounting.

use super::*;
use crate::gguf::Value;
use crate::inkling2::config::tests::base_meta;

fn inkling2_test_cfg() -> Config {
    let mut m = base_meta(ARCH_LOOP, 24);
    m.insert(format!("{ARCH_LOOP}.loop.start"), Value::U32(6));
    m.insert(format!("{ARCH_LOOP}.loop.end"), Value::U32(18));
    m.insert(format!("{ARCH_LOOP}.loop.count"), Value::U32(3));
    m.insert(format!("{ARCH_LOOP}.loop.gate_rank"), Value::U32(64));
    m.insert(format!("{ARCH_LOOP}.loop.varying"), Value::Bool(false));
    Config::from_metadata(&m).expect("valid Inkling2 config")
}

fn inkling2_dflash2_test_cfg(cfg: &Config) -> crate::dflash2::DFlash2Config {
    let json = br#"{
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
    crate::dflash2::DFlash2Config::from_json(json, cfg)
        .expect("valid Inkling2 DFlash2 config")
}

#[test]
fn want_stream_exact_accounting_fits_iq2_xxs_resident_under_budget() {
    const MIB: u64 = 1 << 20;
    let limit_8_6_gib = (8.6 * (1u64 << 30) as f64) as u64;
    let limit_8_8_gib = (8.8 * (1u64 << 30) as f64) as u64;
    let cfg = inkling2_test_cfg();
    let df_cfg = inkling2_dflash2_test_cfg(&cfg);
    let df_weights = df_cfg
        .approx_weight_bytes_with_codebooks(crate::dflash2::DFlash2Pack::Q4K, true);
    let df_ring = df_cfg.ring_bytes().expect("valid DFlash2 ring bytes");

    // Real UD-IQ2_XXS GGUF (~7.96 GiB = 8151 MiB), 54 MiB BF16 controller repack,
    // 234.65 MiB paged IQ4_XS token_embd, slim DFlash2 (Q4_K + Q8_0 codebooks,
    // 2080-slot ring), and no rel_table on M4 matrix8_f16.
    let iq2_xxs_bytes = (7.96 * (1u64 << 30) as f64) as u64;
    let repack_savings = 54 * MIB;
    let paged_embed_savings = 201_024u64 * 1224;

    let scratch_256 =
        estimate_scratch_bytes(&cfg, 256, false, true, false, 7, Some(&df_cfg));
    let scratch_1024_with_rel =
        estimate_scratch_bytes(&cfg, 1024, true, false, false, 7, Some(&df_cfg));
    assert!(
        scratch_1024_with_rel.saturating_sub(scratch_256) > 400 * MIB,
        "256-row + no rel_table should save > 400 MiB vs 1024-row + rel_table"
    );
    let scratch_128 =
        estimate_scratch_bytes(&cfg, 128, false, true, false, 7, Some(&df_cfg));
    let scratch_64 =
        estimate_scratch_bytes(&cfg, 64, false, true, false, 7, Some(&df_cfg));

    // Verify both F16 and Q8 KV formats fit resident; Q8 must be strictly smaller.
    for kv in [KvFormat::Bf16, KvFormat::Q8] {
        let session_0 = session_peak_for_cfg(&cfg, capacity_cap(2048), 0, kv) + df_ring;
        let est_bench = ResidentEstimate {
            total_gguf_bytes: iq2_xxs_bytes,
            repack_savings,
            paged_embed_savings,
            vision_bytes: 0,
            drafter_weight_bytes: df_weights,
            draft_output_bytes: 0,
            scratch_bytes: scratch_128,
            session_bytes: session_0,
            safety_margin_bytes: RESIDENT_SAFETY_MARGIN,
        };
        assert!(
            !est_bench.should_stream(limit_8_6_gib),
            "UD-IQ2_XXS + slim DFlash2 ({kv:?}, {:.2} GiB) must fit resident under 8.6 GiB",
            est_bench.total_bytes() as f64 / (1u64 << 30) as f64
        );

        let session_1 =
            session_peak_for_cfg(&cfg, capacity_cap(2048), 1, kv) + df_ring * 2;
        let est_serve_1 = ResidentEstimate {
            scratch_bytes: scratch_64,
            session_bytes: session_1,
            ..est_bench
        };
        assert!(
            !est_serve_1.should_stream(limit_8_8_gib),
            "UD-IQ2_XXS + slim DFlash2 + 1 ckpt ({kv:?}, {:.2} GiB) must fit resident under 8.8 GiB",
            est_serve_1.total_bytes() as f64 / (1u64 << 30) as f64
        );

        // Larger checkpoint (`UD-Q2_K_XL` ~9.14 GB = 8.51 GiB) + DFlash2 must still stream.
        let q2_k_xl_bytes = (9.14 * 1e9) as u64;
        let est_large =
            ResidentEstimate { total_gguf_bytes: q2_k_xl_bytes, ..est_serve_1 };
        assert!(
            est_large.should_stream(limit_8_8_gib),
            "UD-Q2_K_XL + DFlash2 ({kv:?}, {:.2} GiB) should stream under 8.8 GiB",
            est_large.total_bytes() as f64 / (1u64 << 30) as f64
        );

        // Standalone DSpark (500 MiB) is accounted for: pushes F16 KV over 8.8 GiB
        // (streaming), while Q8 KV's smaller session peak stays resident at ~8.69 GiB
        // and streams under 8.6 GiB.
        let est_dspark =
            ResidentEstimate { drafter_weight_bytes: 500 * MIB, ..est_serve_1 };
        let dspark_limit = match kv {
            KvFormat::Bf16 => limit_8_8_gib,
            KvFormat::Q8 => limit_8_6_gib,
            KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => unreachable!(),
        };
        assert!(
            est_dspark.should_stream(dspark_limit),
            "UD-IQ2_XXS + 500 MiB DSpark ({kv:?}, {:.2} GiB) should stream under {:.1} GiB",
            est_dspark.total_bytes() as f64 / (1u64 << 30) as f64,
            dspark_limit as f64 / (1u64 << 30) as f64
        );
    }

    let peak_f16 = session_peak_for_cfg(&cfg, capacity_cap(2048), 1, KvFormat::Bf16);
    let peak_q8 = session_peak_for_cfg(&cfg, capacity_cap(2048), 1, KvFormat::Q8);
    assert!(peak_q8 < peak_f16, "Q8 KV peak ({peak_q8}) must be < F16 ({peak_f16})");
    // Snapshots only save `window` SWA rows (never `ATTN_ROWS` write-ahead).
    let live_f16 = recurrent_bytes_for_cfg(&cfg, KvFormat::Bf16) as u64;
    let snap_f16 = snapshot_bytes_for_cfg(&cfg, cfg.window, KvFormat::Bf16) as u64;
    let (tok_f16, wide_f16) = global_kv_bytes_for_cfg(&cfg, KvFormat::Bf16);
    assert_eq!(
        peak_f16,
        live_f16 + snap_f16 + capacity_cap(2048) as u64 * (tok_f16 + wide_f16)
    );
}

#[test]
fn want_stream_accounts_for_vision_tower_bytes() {
    const MIB: u64 = 1 << 20;
    let limit_8_2_gib = (8.2 * (1u64 << 30) as f64) as u64;
    let cfg = inkling2_test_cfg();
    let iq2_xxs_bytes = (7.96 * (1u64 << 30) as f64) as u64;
    let repack_savings = 54 * MIB;
    let paged_embed_savings = 201_024u64 * 1224;
    let scratch_64 = estimate_scratch_bytes(&cfg, 64, false, true, false, 0, None);
    let session_1 = session_peak_for_cfg(&cfg, capacity_cap(2048), 1, KvFormat::Q8);

    let est_no_vision = ResidentEstimate {
        total_gguf_bytes: iq2_xxs_bytes,
        repack_savings,
        paged_embed_savings,
        vision_bytes: 0,
        drafter_weight_bytes: 0,
        draft_output_bytes: 0,
        scratch_bytes: scratch_64,
        session_bytes: session_1,
        safety_margin_bytes: RESIDENT_SAFETY_MARGIN,
    };
    assert!(
        !est_no_vision.should_stream(limit_8_2_gib),
        "UD-IQ2_XXS without vision (Q8 KV, 1 ckpt, no drafter, {:.2} GiB) must fit resident under 8.2 GiB",
        est_no_vision.total_bytes() as f64 / (1u64 << 30) as f64
    );

    let est_with_vision = ResidentEstimate { vision_bytes: 600 * MIB, ..est_no_vision };
    assert!(
        est_with_vision.should_stream(limit_8_2_gib),
        "UD-IQ2_XXS + 600 MiB vision (Q8 KV, 1 ckpt, no drafter, {:.2} GiB) must stream under 8.2 GiB",
        est_with_vision.total_bytes() as f64 / (1u64 << 30) as f64
    );
}

#[test]
fn paged_embed_setting_respects_env_and_matrix_units() {
    let lim = Some(8u64 << 30);
    // Default (env unset): active only when limited on GPUs without matrix units.
    assert!(paged_embed_setting(None, false, lim));
    assert!(!paged_embed_setting(None, false, None));
    assert!(!paged_embed_setting(None, true, lim));
    assert!(!paged_embed_setting(None, true, None));
    // Explicit env override applies regardless of matrix units or memory limit.
    assert!(paged_embed_setting(Some("1"), true, lim));
    assert!(paged_embed_setting(Some("true"), true, None));
    assert!(!paged_embed_setting(Some("0"), false, lim));
    assert!(!paged_embed_setting(Some(" FALSE "), false, lim));
}
