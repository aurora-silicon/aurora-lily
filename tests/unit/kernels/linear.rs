//! Unit tests for the unified linear dispatch planner without needing a GPU.

use super::{
    ActDType, CmatKquantRawMode, GEMV_MAX_ROWS, GEMV_MAX_ROWS_VERIFY,
    GEMV_MAX_ROWS_WIDE, GpuCaps, LinearDispatchKey, ProjectionPlan, QWeightLayout,
    compatible_weight_key, fits_signed_i32, gemv_max_rows_gguf, kquant_raw_layout,
    layout_discriminant, parse_bool_not_false, parse_strict_bool, plan_projection_rows,
    repacked_q8_0_fits_i32, u16_weight_fits_i32, vec_rows_fit_i32,
};
use crate::gguf::GgmlType;

fn linux_nax_caps() -> GpuCaps {
    GpuCaps {
        matrix_units: true,
        matrix16_int8: true,
        matrix8_bf16: false,
        shader_int8: true,
        max_wg: 1024,
        is_linux: true,
    }
}

fn non_matrix_caps() -> GpuCaps {
    GpuCaps {
        matrix_units: false,
        matrix16_int8: false,
        matrix8_bf16: false,
        shader_int8: true,
        max_wg: 512,
        is_linux: true,
    }
}

#[test]
fn linear_dispatch_key_distinguishes_layout_discriminants() {
    let caps = linux_nax_caps();
    let row_major = LinearDispatchKey::new(
        GgmlType::Q8_0,
        QWeightLayout::RowMajor,
        ActDType::F32,
        8,
        caps,
    );
    let repacked = LinearDispatchKey::new(
        GgmlType::Q8_0,
        QWeightLayout::Q8_0NaxTile16x32,
        ActDType::F32,
        8,
        caps,
    );
    assert_ne!(row_major, repacked);
    assert!(row_major.is_row_major());
    assert!(!row_major.is_repacked_q8_0());
    assert!(repacked.is_repacked_q8_0());
    assert!(!repacked.is_row_major());
    assert_ne!(
        compatible_weight_key(GgmlType::Q8_0, QWeightLayout::RowMajor, 4096, 4352),
        compatible_weight_key(
            GgmlType::Q8_0,
            QWeightLayout::Q8_0NaxTile16x32,
            4096,
            4352
        )
    );
    assert_eq!(
        layout_discriminant(QWeightLayout::RowMajor),
        layout_discriminant(QWeightLayout::default())
    );
}

#[test]
fn env_bool_and_kquant_raw_parsers_match_existing_semantics() {
    for raw in ["0", " 0 ", "false", "FALSE", "off"] {
        assert!(!parse_bool_not_false(raw), "{raw}");
        assert_eq!(parse_strict_bool(raw), Some(false), "{raw}");
    }
    assert!(!parse_bool_not_false("No"));
    for raw in ["1", "true", "ON"] {
        assert!(parse_bool_not_false(raw), "{raw}");
        assert_eq!(parse_strict_bool(raw), Some(true), "{raw}");
    }
    assert!(parse_bool_not_false(" yes "));
    assert!(parse_bool_not_false("maybe"));
    assert_eq!(parse_strict_bool("maybe"), None);

    assert_eq!(
        CmatKquantRawMode::parse(None, "TEST", true, CmatKquantRawMode::M8),
        CmatKquantRawMode::M8
    );
    assert_eq!(
        CmatKquantRawMode::parse(Some("1"), "TEST", true, CmatKquantRawMode::M5),
        CmatKquantRawMode::M5
    );
    assert_eq!(
        CmatKquantRawMode::parse(Some("all"), "TEST", true, CmatKquantRawMode::M8)
            .min_m(),
        Some(1)
    );
    assert_eq!(
        CmatKquantRawMode::parse(Some("m1"), "TEST", true, CmatKquantRawMode::M8)
            .min_m(),
        Some(1)
    );
    assert_eq!(
        CmatKquantRawMode::parse(Some("m3"), "TEST", true, CmatKquantRawMode::M8)
            .min_m(),
        Some(3)
    );
    assert_eq!(
        CmatKquantRawMode::parse(Some("m9"), "TEST", true, CmatKquantRawMode::M8)
            .min_m(),
        Some(9)
    );
    assert_eq!(
        CmatKquantRawMode::parse(Some("off"), "TEST", true, CmatKquantRawMode::M8),
        CmatKquantRawMode::Off
    );
    assert_eq!(
        CmatKquantRawMode::parse(Some("all"), "TEST", false, CmatKquantRawMode::M8),
        CmatKquantRawMode::Off
    );
}

#[test]
fn projection_rows_plan_preserves_hot_path_boundaries() {
    let nax = linux_nax_caps();
    let scalar = non_matrix_caps();

    assert_eq!(plan_projection_rows(1, 8, nax, false), ProjectionPlan::Gemv);
    assert_eq!(plan_projection_rows(8, 8, nax, false), ProjectionPlan::Gemv);
    assert_eq!(plan_projection_rows(9, 8, nax, false), ProjectionPlan::CmatShortPrompt);
    assert_eq!(
        plan_projection_rows(GEMV_MAX_ROWS_VERIFY, 8, nax, false),
        ProjectionPlan::CmatShortPrompt
    );
    assert_eq!(
        plan_projection_rows(GEMV_MAX_ROWS_VERIFY + 1, 8, nax, false),
        ProjectionPlan::PrefillGemm
    );
    assert_eq!(plan_projection_rows(64, 8, nax, true), ProjectionPlan::I8Q8_0Prefill);
    assert_eq!(plan_projection_rows(9, 8, scalar, false), ProjectionPlan::PrefillGemm);
    assert_eq!(plan_projection_rows(4, 4, scalar, false), ProjectionPlan::Gemv);
}

#[test]
fn gguf_row_limits_and_bounds_helpers() {
    assert_eq!(gemv_max_rows_gguf(GgmlType::Q8_0), GEMV_MAX_ROWS_WIDE);
    assert_eq!(gemv_max_rows_gguf(GgmlType::Q4K), GEMV_MAX_ROWS_WIDE);
    assert_eq!(gemv_max_rows_gguf(GgmlType::Iq4Xs), GEMV_MAX_ROWS_WIDE);
    assert_eq!(gemv_max_rows_gguf(GgmlType::Iq2Xs), GEMV_MAX_ROWS);

    assert_eq!(kquant_raw_layout(GgmlType::Q4K), Some((256, 144, 4)));
    assert_eq!(kquant_raw_layout(GgmlType::Q5K), Some((256, 176, 4)));
    assert_eq!(kquant_raw_layout(GgmlType::Q6K), Some((256, 210, 2)));
    assert_eq!(kquant_raw_layout(GgmlType::Q8_0), None);

    assert!(fits_signed_i32(i32::MAX as usize));
    assert!(!fits_signed_i32(i32::MAX as usize + 1));
    assert!(u16_weight_fits_i32(4096, 4352));
    assert!(!u16_weight_fits_i32(usize::MAX, 4352));
    assert!(vec_rows_fit_i32(16, 4096, 4));
    assert!(!vec_rows_fit_i32(16, 4095, 4));
    assert!(repacked_q8_0_fits_i32(4096, 4096));
    assert!(!repacked_q8_0_fits_i32(usize::MAX, 4096));
}
