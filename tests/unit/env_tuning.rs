use std::collections::HashMap;

use super::*;
use crate::ane::ffn::calibration::{SplitPolicy, parse_gpu_split_env};
use crate::kernels::elementwise::ARGMAX_GROUPS;
use crate::kernels::qsa::{
    QSA_SPLIT_MAX as KERNEL_QSA_SPLIT_MAX, QSA_SPLIT_MIN as KERNEL_QSA_SPLIT_MIN,
    QSA_SPLIT_SMALL as KERNEL_QSA_SPLIT_SMALL,
};

fn knobs_from(pairs: &[(&str, &str)]) -> RuntimeKnobs {
    let map: HashMap<&str, &str> = pairs.iter().copied().collect();
    RuntimeKnobs::from_lookup(|k| map.get(k).copied())
}

#[test]
fn glimmer_tile_kv_is_opt_out() {
    assert!(knobs_from(&[]).glimmer_tile_kv);
    let disabled = knobs_from(&[("LILY_GLIMMER_TILE_KV", "0")]);
    assert!(!disabled.glimmer_tile_kv);
    assert!(disabled.glimmer_pack_verify);
    assert_eq!(
        disabled.active_overrides(),
        vec![("LILY_GLIMMER_TILE_KV", "0".to_owned())]
    );
}

#[test]
fn glimmer_verify_pack_is_opt_out() {
    assert!(knobs_from(&[]).glimmer_pack_verify);
    let disabled = knobs_from(&[("LILY_GLIMMER_PACK_VERIFY", "off")]);
    assert!(!disabled.glimmer_pack_verify);
    assert_eq!(
        disabled.active_overrides(),
        vec![("LILY_GLIMMER_PACK_VERIFY", "0".to_owned())]
    );
}

#[test]
fn registry_constants_match_subsystem_defaults() {
    assert_eq!(QSA_SPLIT_DEFAULT, KERNEL_QSA_SPLIT_SMALL);
    assert_eq!(QSA_SPLIT_MIN, KERNEL_QSA_SPLIT_MIN);
    assert_eq!(QSA_SPLIT_MAX, KERNEL_QSA_SPLIT_MAX);
    assert_eq!(ARGMAX_GROUPS_MAX, ARGMAX_GROUPS);
    assert_eq!(
        BATCH_VERIFY_MAX_ROWS_DEFAULT,
        crate::graph_ir::qwen4exp_exec::batch_draft::BATCH_VERIFY_MAX_ROWS
    );
    #[cfg(target_os = "linux")]
    {
        assert_eq!(
            MOE_SORTED_NAX_DEFAULT_MIN_M,
            crate::kernels::moe::MOE_SORTED_NAX_DEFAULT_MIN_M
        );
        assert_eq!(
            MOE_SORTED_NAX_DEFAULT_MAX_M,
            crate::kernels::moe::MOE_SORTED_NAX_DEFAULT_MAX_M
        );
        assert_eq!(
            MOE_SORTED_SMALL_MAX_DEFAULT,
            crate::kernels::moe::MOE_SORTED_UVEC4_MAX_ROWS
        );
    }
}

#[test]
fn parse_nonempty_str_trims_and_rejects_blank() {
    assert_eq!(parse_nonempty_str(None), None);
    assert_eq!(parse_nonempty_str(Some("")), None);
    assert_eq!(parse_nonempty_str(Some("   \t\n ")), None);
    assert_eq!(parse_nonempty_str(Some("  shb4 \n")), Some("shb4"));
}

#[test]
fn parse_bool_and_opt_bool_handle_all_spellings_case_and_whitespace() {
    for truthy in
        ["1", " 1 ", "true", "TRUE", "True", "on", "ON", "yes", "YeS", "\t1\n"]
    {
        assert_eq!(parse_opt_bool(Some(truthy)), Some(true), "truthy={truthy:?}");
        assert!(parse_bool(Some(truthy), false), "truthy={truthy:?}");
        assert!(parse_bool(Some(truthy), true), "truthy={truthy:?}");
    }
    for falsy in
        ["0", " 0 ", "false", "FALSE", "False", "off", "OFF", "no", "No", "\t0\n"]
    {
        assert_eq!(parse_opt_bool(Some(falsy)), Some(false), "falsy={falsy:?}");
        assert!(!parse_bool(Some(falsy), true), "falsy={falsy:?}");
        assert!(!parse_bool(Some(falsy), false), "falsy={falsy:?}");
    }
    for unknown in ["", "   ", "2", "-1", "maybe", "enabled", "disabled"] {
        assert_eq!(parse_opt_bool(Some(unknown)), None, "unknown={unknown:?}");
        assert!(parse_bool(Some(unknown), true));
        assert!(!parse_bool(Some(unknown), false));
    }
    assert_eq!(parse_opt_bool(None), None);
    assert!(parse_bool(None, true));
    assert!(!parse_bool(None, false));
}

#[test]
fn parse_usize_helpers_handle_bounds_sets_and_invalid_inputs() {
    assert_eq!(parse_opt_usize(None), None);
    assert_eq!(parse_opt_usize(Some("")), None);
    assert_eq!(parse_opt_usize(Some("  42 ")), Some(42));
    assert_eq!(parse_opt_usize(Some("-5")), None);
    assert_eq!(parse_opt_usize(Some("1.5")), None);
    assert_eq!(parse_opt_usize(Some("9999999999999999999999999999")), None);

    // Clamping.
    assert_eq!(parse_usize_clamped(Some("0"), 2, 64), Some(2));
    assert_eq!(parse_usize_clamped(Some(" 32 "), 2, 64), Some(32));
    assert_eq!(parse_usize_clamped(Some("999"), 2, 64), Some(64));
    assert_eq!(parse_usize_clamped(Some("abc"), 2, 64), None);
    // Inverted bounds never panic.
    assert_eq!(parse_usize_clamped(Some("10"), 20, 10), None);

    // In-range filtering (does not clamp).
    assert_eq!(parse_usize_in_range(Some("0"), 1, 256), None);
    assert_eq!(parse_usize_in_range(Some("1"), 1, 256), Some(1));
    assert_eq!(parse_usize_in_range(Some("160"), 1, 256), Some(160));
    assert_eq!(parse_usize_in_range(Some("256"), 1, 256), Some(256));
    assert_eq!(parse_usize_in_range(Some("257"), 1, 256), None);

    // Allowed set filtering.
    assert_eq!(parse_usize_in_set(Some(" 4 "), &[1, 2, 4, 8]), Some(4));
    assert_eq!(parse_usize_in_set(Some("3"), &[1, 2, 4, 8]), None);
    assert_eq!(parse_usize_in_set(Some("16"), &[1, 2, 4, 8]), None);
    assert_eq!(parse_usize_in_set(None, &[1, 2, 4, 8]), None);
}

#[test]
fn parse_f32_helpers_reject_nan_inf_and_out_of_domain() {
    assert_eq!(parse_f32_nonneg(None), None);
    assert_eq!(parse_f32_nonneg(Some("")), None);
    assert_eq!(parse_f32_nonneg(Some("  ")), None);
    assert_eq!(parse_f32_nonneg(Some("0")), Some(0.0));
    assert_eq!(
        parse_f32_nonneg(Some("-0.0")).map(f32::to_bits),
        Some(0.0f32.to_bits())
    );
    assert_eq!(parse_f32_nonneg(Some(" 0.25 ")), Some(0.25));
    assert_eq!(parse_f32_nonneg(Some("-0.01")), None);
    assert_eq!(parse_f32_nonneg(Some("NaN")), None);
    assert_eq!(parse_f32_nonneg(Some("inf")), None);
    assert_eq!(parse_f32_nonneg(Some("-inf")), None);
    assert_eq!(parse_f32_nonneg(Some("infinity")), None);
    assert_eq!(parse_f32_nonneg(Some("bogus")), None);

    assert_eq!(parse_f32_prob_open(None), None);
    assert_eq!(parse_f32_prob_open(Some("0.0")), None);
    assert_eq!(parse_f32_prob_open(Some("1.0")), None);
    assert_eq!(parse_f32_prob_open(Some("-0.5")), None);
    assert_eq!(parse_f32_prob_open(Some("1.5")), None);
    assert_eq!(parse_f32_prob_open(Some("NaN")), None);
    assert_eq!(parse_f32_prob_open(Some("inf")), None);
    assert_eq!(parse_f32_prob_open(Some(" 0.05 ")), Some(0.05));
}

#[test]
fn enum_parsers_handle_case_whitespace_and_unknown_values() {
    assert_eq!(Bf16GemmOverride::parse(None), Bf16GemmOverride::Auto);
    assert_eq!(Bf16GemmOverride::parse(Some("  ")), Bf16GemmOverride::Auto);
    assert_eq!(Bf16GemmOverride::parse(Some(" shb4 ")), Bf16GemmOverride::Shb4);
    assert_eq!(Bf16GemmOverride::parse(Some("ShB")), Bf16GemmOverride::Shb);
    assert_eq!(Bf16GemmOverride::parse(Some("R16")), Bf16GemmOverride::R16);
    assert_eq!(Bf16GemmOverride::parse(Some("nAx")), Bf16GemmOverride::Nax);
    assert_eq!(Bf16GemmOverride::parse(Some("unknown")), Bf16GemmOverride::Auto);

    assert_eq!(QsaScoresMode::parse(None), QsaScoresMode::Nax64);
    assert!(QsaScoresMode::Nax64.allows_nax() && QsaScoresMode::Nax64.allows_nax64());
    assert_eq!(QsaScoresMode::parse(Some(" NAX16 ")), QsaScoresMode::Nax16);
    assert!(QsaScoresMode::Nax16.allows_nax() && !QsaScoresMode::Nax16.allows_nax64());
    assert_eq!(QsaScoresMode::parse(Some("Scalar")), QsaScoresMode::Scalar);
    assert!(
        !QsaScoresMode::Scalar.allows_nax() && !QsaScoresMode::Scalar.allows_nax64()
    );
    assert_eq!(QsaScoresMode::parse(Some("other")), QsaScoresMode::Nax64);

    assert_eq!(QsaRouteMode::parse(None), (QsaRouteMode::Query, true));
    assert_eq!(QsaRouteMode::parse(Some("  ")), (QsaRouteMode::Query, true));
    assert_eq!(QsaRouteMode::parse(Some("QUERY")), (QsaRouteMode::Query, true));
    assert_eq!(QsaRouteMode::parse(Some(" split ")), (QsaRouteMode::Split, true));
    assert_eq!(QsaRouteMode::parse(Some("bogus")), (QsaRouteMode::Query, false));

    assert_eq!(BatchedEncoderMode::parse(None), BatchedEncoderMode::Auto);
    assert_eq!(BatchedEncoderMode::parse(Some("  ")), BatchedEncoderMode::Auto);
    assert_eq!(BatchedEncoderMode::parse(Some("auto")), BatchedEncoderMode::Auto);
    assert_eq!(BatchedEncoderMode::parse(Some(" AUTO ")), BatchedEncoderMode::Auto);
    assert_eq!(BatchedEncoderMode::parse(Some(" SERIAL ")), BatchedEncoderMode::Serial);
    assert!(BatchedEncoderMode::Serial.is_serial());
    assert_eq!(
        BatchedEncoderMode::parse(Some("concurrent")),
        BatchedEncoderMode::Concurrent
    );
    assert!(!BatchedEncoderMode::Concurrent.is_serial());
    for mode in [
        BatchedEncoderMode::Auto,
        BatchedEncoderMode::Serial,
        BatchedEncoderMode::Concurrent,
    ] {
        assert_eq!(BatchedEncoderMode::parse(Some(mode.as_str())), mode);
    }
}

#[test]
fn empty_environment_matches_default_and_reports_no_overrides() {
    let k = RuntimeKnobs::from_lookup(|_| None::<&str>);
    assert_eq!(k, RuntimeKnobs::default());
    assert!(k.active_overrides().is_empty());
    assert_eq!(format_active_overrides(&k.active_overrides()), None);
    assert_eq!(k.moe_sorted_nax_bounds(), Some((17, 64)));
}

#[test]
fn setting_knobs_to_their_defaults_reports_no_non_default_overrides() {
    let k = knobs_from(&[
        ("LILY_BF16_GEMM", "auto"),
        ("LILY_GEMM_R16", "true"),
        ("LILY_GEMM_SK", "1"),
        ("LILY_QSA_SPLIT", "64"),
        ("LILY_QSA_HEAD_SPLIT", "on"),
        ("LILY_QSA_SCORES", "nax64"),
        ("LILY_QSA_BALLOT", "yes"),
        ("LILY_QSA_Q8Q", "0"),
        ("LILY_QSA_ROUTE", "query"),
        ("LILY_QSA_BLK_OVERLAP", "yes"),
        ("LILY_AFFINE_I8_G64", "true"),
        ("LILY_FUSED_PRODUCER_I8_PREP", "1"),
        ("LILY_FUSED_PRODUCER_I8_G64", "off"),
        ("LILY_FUSED_MIXER_HC_WIDE", "on"),
        ("LILY_FP4_MOE_SINGLE_PASS", "false"),
        ("LILY_ARGMAX_VEC4", "1"),
        ("LILY_QWEN4_MOE_M1_I8", "1"),
        ("LILY_INT8_MOE_GU_FUSE", "1"),
        ("LILY_MOE_SORTED_NAX", "1"),
        ("LILY_MOE_SORTED_NAX_MIN_M", "17"),
        ("LILY_MOE_SORTED_NAX_MAX_M", "64"),
        ("LILY_MOE_SORTED_SMALL_MAX", "4"),
        ("LILY_BATCH_VERIFY_MAX_ROWS", "64"),
        ("LILY_WIDE_VERIFY_CLIFF", "0.16"),
        ("LILY_BATCH_DFLASH2", "1"),
        ("LILY_BATCHED_ENCODER", "auto"),
        ("LILY_QWEN4_TREE", "true"),
        ("LILY_QWEN4_TREE_OVERHEAD", "0.14"),
    ]);
    assert_eq!(k, RuntimeKnobs::default());
    assert!(k.active_overrides().is_empty());
}

#[test]
fn every_managed_knob_parses_overrides_and_appears_in_active_overrides() {
    let k = knobs_from(&[
        ("LILY_ANE_GPU_SPLIT", " 0.6 "),
        ("LILY_ANE_FFN_SPLIT", "off"),
        ("LILY_QWEN_HC_UNFUSED", "1"),
        ("LILY_GDN_SCAN_KERNEL", " serial "),
        ("LILY_BF16_GEMM", "SHB4"),
        ("LILY_GEMM_SHB", "true"),
        ("LILY_GEMM_R16", "0"),
        ("LILY_GEMM_SK", "off"),
        ("LILY_QSA_SPLIT", "16"), // clamps to 32
        ("LILY_QSA_HEAD_SPLIT", "no"),
        ("LILY_QSA_SCORES", "nax16"),
        ("LILY_QSA_BALLOT", "false"),
        ("LILY_QSA_Q8Q", "yes"),
        ("LILY_QSA_STAGE_BF16", "0"),
        ("LILY_QSA_ROUTE", "split"),
        ("LILY_QSA_UNION_QTILE", "0"),
        ("LILY_QSA_BLK_OVERLAP", " Off "),
        ("LILY_AFFINE_I8_G64", " NO "),
        ("LILY_FUSED_PRODUCER_I8_PREP", " False "),
        ("LILY_FUSED_MIXER_HC_WIDE", " 0 "),
        ("LILY_FP4_MOE_SINGLE_PASS", "on"),
        ("LILY_ARGMAX_GROUPS", "128"),
        ("LILY_ARGMAX_VEC4", "0"),
        ("LILY_QWEN4_MOE_M1_I8", "false"),
        ("LILY_INT8_MOE_GU_FUSE", "0"),
        ("LILY_MOE_GU_SG", "8"),
        ("LILY_MOE_DOWN_ROWS", "4"),
        ("LILY_MOE_SORTED_NAX", "off"),
        ("LILY_MOE_SORTED_NAX_MIN_M", "0"), // floors at 1
        ("LILY_MOE_SORTED_NAX_MAX_M", "96"),
        ("LILY_MOE_SORTED_NAX_SG", "2"),
        ("LILY_MOE_SORTED_SMALL_MAX", "2"),
        ("LILY_BATCH_VERIFY_MAX_ROWS", "1"), // clamps to 2
        ("LILY_WIDE_VERIFY_CLIFF", "0.25"),
        ("LILY_BATCH_DFLASH2", "0"),
        ("LILY_BATCHED_ENCODER", "serial"),
        ("LILY_QWEN4_TREE", "0"),
        ("LILY_QWEN4_TREE_BUDGET", "12"),
        ("LILY_QWEN4_TREE_DEPTH", "6"),
        ("LILY_QWEN4_TREE_MIN_PROB", "0.1"),
        ("LILY_QWEN4_TREE_OVERHEAD", "0.08"),
        ("LILY_ABLATE", "moe, attn"),
    ]);

    assert_eq!(k.ane_gpu_split.as_deref(), Some("0.6"));
    assert_eq!(k.ane_ffn_split.as_deref(), Some("off"));
    assert_eq!(
        parse_gpu_split_env(k.ane_gpu_split.as_deref(), k.ane_ffn_split.as_deref())
            .unwrap(),
        SplitPolicy::Explicit(0.6)
    );
    assert!(k.qwen_hc_unfused);
    assert_eq!(k.gdn_scan_kernel.as_deref(), Some("serial"));
    assert_eq!(k.bf16_gemm, Bf16GemmOverride::Shb4);
    assert_eq!(k.gemm_shb, Some(true));
    assert!(!k.gemm_r16);
    assert!(!k.gemm_sk);
    assert_eq!(k.qsa_split, 32);
    assert!(!k.qsa_head_split);
    assert_eq!(k.qsa_scores, QsaScoresMode::Nax16);
    assert!(!k.qsa_ballot);
    assert!(k.qsa_q8q);
    assert_eq!(k.qsa_stage_bf16, Some(false));
    assert_eq!(k.qsa_route, QsaRouteMode::Split);
    assert_eq!(k.qsa_union_qtile, Some(0));
    assert!(!k.qsa_blk_overlap);
    assert!(!k.affine_i8_g64);
    assert!(!k.fused_producer_i8_prep);
    assert!(!k.fused_mixer_hc_wide);
    assert!(k.fp4_moe_single_pass);
    assert_eq!(k.argmax_groups, Some(128));
    assert!(!k.argmax_vec4);
    assert!(!k.qwen4_moe_m1_i8);
    assert!(!k.int8_moe_gu_fuse);
    assert_eq!(k.moe_gu_sg, Some(8));
    assert_eq!(k.moe_down_rows, Some(4));
    assert!(!k.moe_sorted_nax);
    assert_eq!(k.moe_sorted_nax_min_m, 1);
    assert_eq!(k.moe_sorted_nax_max_m, 96);
    assert_eq!(k.moe_sorted_nax_bounds(), None);
    assert_eq!(k.moe_sorted_nax_sg, Some(2));
    assert_eq!(k.moe_sorted_small_max, 2);
    assert_eq!(k.batch_verify_max_rows, 2);
    assert_eq!(k.wide_verify_cliff, 0.25);
    assert!(!k.batch_dflash2);
    assert_eq!(k.batched_encoder, BatchedEncoderMode::Serial);
    assert!(!k.qwen4_tree);
    assert_eq!(k.qwen4_tree_budget, Some(12));
    assert_eq!(k.qwen4_tree_depth, Some(6));
    assert_eq!(k.qwen4_tree_min_prob, Some(0.1));
    assert!((k.qwen4_tree_min_logp.unwrap() - 0.1f32.ln()).abs() < 1e-6);
    assert_eq!(k.qwen4_tree_overhead, 0.08);
    assert_eq!(
        k.ablate_mask,
        (1u32 << crate::ablate::Group::Attn as u32)
            | (1u32 << crate::ablate::Group::Moe as u32)
    );

    let overrides = k.active_overrides();
    // The GPU split shadows the legacy FFN split. Fused G64 requires both
    // affine G64 and producer fusion and is tested separately below.
    assert_eq!(overrides.len(), 41);
    assert!(overrides.iter().any(|(n, v)| *n == "LILY_ANE_GPU_SPLIT" && v == "0.6"));
    assert!(!overrides.iter().any(|(n, _)| *n == "LILY_ANE_FFN_SPLIT"));
    let formatted = format_active_overrides(&overrides).unwrap();
    assert!(formatted.starts_with("lily env overrides: "));
    assert!(formatted.contains("LILY_QWEN4_TREE=0"));
    assert!(formatted.contains("LILY_BF16_GEMM=shb4"));
    assert!(formatted.contains("LILY_QSA_BLK_OVERLAP=0"));
    assert!(formatted.contains("LILY_AFFINE_I8_G64=0"));
    assert!(formatted.contains("LILY_FUSED_PRODUCER_I8_PREP=0"));
    assert!(formatted.contains("LILY_FUSED_MIXER_HC_WIDE=0"));
    assert!(formatted.contains("LILY_ABLATE=attn,moe"));

    // Legacy `LILY_ANE_FFN_SPLIT` reports when `LILY_ANE_GPU_SPLIT` is unset.
    let ffn_only = knobs_from(&[("LILY_ANE_FFN_SPLIT", "off")]);
    assert_eq!(
        ffn_only.active_overrides(),
        vec![("LILY_ANE_FFN_SPLIT", "off".to_owned())]
    );
}

#[test]
fn fused_producer_g64_requires_both_gates_and_an_explicit_opt_in() {
    let opt_in = ("LILY_FUSED_PRODUCER_I8_G64", " YeS ");
    let enabled = knobs_from(&[opt_in]);
    assert!(enabled.fused_producer_i8_g64);
    assert_eq!(enabled.active_overrides(), vec![(opt_in.0, "1".to_owned())]);

    for gate in ["LILY_AFFINE_I8_G64", "LILY_FUSED_PRODUCER_I8_PREP"] {
        let blocked = knobs_from(&[opt_in, (gate, "0")]);
        assert!(!blocked.fused_producer_i8_g64);
        assert_eq!(blocked.active_overrides(), vec![(gate, "0".to_owned())]);
    }

    let invalid = knobs_from(&[
        ("LILY_QSA_BLK_OVERLAP", "unknown"),
        ("LILY_AFFINE_I8_G64", ""),
        ("LILY_FUSED_PRODUCER_I8_PREP", "2"),
        ("LILY_FUSED_PRODUCER_I8_G64", "maybe"),
        ("LILY_FUSED_MIXER_HC_WIDE", " "),
    ]);
    assert_eq!(invalid, RuntimeKnobs::default());
    assert!(!invalid.fused_producer_i8_g64);
}

#[test]
fn ane_split_validation_hides_default_auto_and_invalid_values() {
    // Explicit `auto` / `calibrate` match the default and stay quiet.
    for val in ["auto", " AUTO ", "calibrate"] {
        let k = knobs_from(&[("LILY_ANE_GPU_SPLIT", val)]);
        assert!(k.active_overrides().is_empty(), "gpu_split={val:?}");
        let k_ffn = knobs_from(&[("LILY_ANE_FFN_SPLIT", val)]);
        assert!(k_ffn.active_overrides().is_empty(), "ffn_split={val:?}");
    }
    // `LILY_ANE_GPU_SPLIT=auto` shadows legacy `LILY_ANE_FFN_SPLIT=0.8`.
    let shadowed =
        knobs_from(&[("LILY_ANE_GPU_SPLIT", "auto"), ("LILY_ANE_FFN_SPLIT", "0.8")]);
    assert!(shadowed.active_overrides().is_empty());

    // Invalid / rejected strings are not logged as active overrides, while still
    // preserved in `ane_gpu_split` so `parse_gpu_split_env` surfaces the error.
    for bogus in ["bogus", "-0.1", "1.5", "NaN", "inf"] {
        let k = knobs_from(&[("LILY_ANE_GPU_SPLIT", bogus)]);
        assert!(k.active_overrides().is_empty(), "bogus gpu_split={bogus:?}");
        assert!(
            parse_gpu_split_env(k.ane_gpu_split.as_deref(), k.ane_ffn_split.as_deref())
                .is_err()
        );
        let k_ffn = knobs_from(&[("LILY_ANE_FFN_SPLIT", bogus)]);
        assert!(k_ffn.active_overrides().is_empty(), "bogus ffn_split={bogus:?}");
    }

    // Valid non-default policies (`gpu`, `0`, `1.0`, `off`, explicit float) are logged.
    for valid in ["gpu", "0", "0.0", "off", "1", "1.0", "full", "ane", "0.75"] {
        let k = knobs_from(&[("LILY_ANE_GPU_SPLIT", valid)]);
        assert_eq!(
            k.active_overrides(),
            vec![("LILY_ANE_GPU_SPLIT", valid.to_owned())],
            "valid gpu_split={valid:?}"
        );
    }
}

#[test]
fn edge_cases_preserve_exact_legacy_semantics() {
    // `LILY_QWEN_HC_UNFUSED` uses presence semantics to stay consistent with load.rs.
    let hc = knobs_from(&[("LILY_QWEN_HC_UNFUSED", "")]);
    assert!(hc.qwen_hc_unfused);
    assert_eq!(hc.active_overrides(), vec![("LILY_QWEN_HC_UNFUSED", "1".to_owned())]);

    // Inverted sorted NAX bounds disable the route even when LILY_MOE_SORTED_NAX=1.
    let inv = knobs_from(&[
        ("LILY_MOE_SORTED_NAX_MIN_M", "48"),
        ("LILY_MOE_SORTED_NAX_MAX_M", "32"),
    ]);
    assert_eq!(inv.moe_sorted_nax_bounds(), None);

    // Valid sorted NAX override.
    let custom = knobs_from(&[
        ("LILY_MOE_SORTED_NAX_MIN_M", "12"),
        ("LILY_MOE_SORTED_NAX_MAX_M", "80"),
        ("LILY_MOE_SORTED_SMALL_MAX", "99"), // clamps to 4
    ]);
    assert_eq!(custom.moe_sorted_nax_bounds(), Some((12, 80)));
    assert_eq!(custom.moe_sorted_small_max, 4);

    // Invalid numeric / NaN / Inf / out-of-range values fall back cleanly without panicking.
    let bad = knobs_from(&[
        ("LILY_QSA_SPLIT", "not_a_number"),
        ("LILY_ARGMAX_GROUPS", "0"),
        ("LILY_MOE_GU_SG", "3"),
        ("LILY_MOE_DOWN_ROWS", "12"),
        ("LILY_MOE_SORTED_NAX_SG", "8"),
        ("LILY_WIDE_VERIFY_CLIFF", "NaN"),
        ("LILY_QWEN4_TREE_OVERHEAD", "inf"),
        ("LILY_QWEN4_TREE_MIN_PROB", "1.0"),
        ("LILY_BATCH_VERIFY_MAX_ROWS", "-4"),
        ("LILY_QSA_UNION_QTILE", ""),
    ]);
    assert_eq!(bad, RuntimeKnobs::default());
    assert!(bad.active_overrides().is_empty());

    // `LILY_ABLATE=all` sets all bits and formats as `"all"`.
    let ablate_all = knobs_from(&[("LILY_ABLATE", " all ")]);
    assert_eq!(ablate_all.ablate_mask, u32::MAX);
    assert_eq!(ablate_all.active_overrides(), vec![("LILY_ABLATE", "all".to_owned())]);
}
