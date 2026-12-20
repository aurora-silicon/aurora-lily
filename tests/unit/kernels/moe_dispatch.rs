//! Unit tests for the unified MoE routing policy without needing a GPU.

use super::{
    R128_PAIRS_PER_EXPERT, VERIFY_GROUPED_MAX_ROWS, grouped_max_tiles, pair_row_shift,
    parse_int8_moe_for_bits, select_r128_tile, validate_grouped_expert_rows,
};

#[test]
fn pair_row_shift_handles_powers_of_two_and_general_counts() {
    assert_eq!(pair_row_shift(1).unwrap(), 0);
    assert_eq!(pair_row_shift(8).unwrap(), 3);
    assert_eq!(pair_row_shift(16).unwrap(), 4);
    assert_eq!(pair_row_shift(6).unwrap(), 0x8000_0000 | 6);
    assert!(pair_row_shift(0).is_err());
    assert!(pair_row_shift(1 << 31).is_err());
}

#[test]
fn tile_selection_and_max_tiles_match_existing_formulas() {
    assert!(!select_r128_tile(R128_PAIRS_PER_EXPERT * 8 - 1, 8, None));
    assert!(select_r128_tile(R128_PAIRS_PER_EXPERT * 8, 8, None));
    assert!(select_r128_tile(1, 8, Some(true)));
    assert!(!select_r128_tile(1000, 8, Some(false)));
    assert_eq!(grouped_max_tiles(100, 8, 64), 10);
    assert_eq!(grouped_max_tiles(128, 8, 128), 9);
    assert_eq!(VERIFY_GROUPED_MAX_ROWS, 8);
}

#[test]
fn grouped_expert_rows_validate_resident_and_slotted_slabs() {
    assert_eq!(
        validate_grouped_expert_rows(8 * 64, 8 * 64, 8 * 128, 64, 128, 8, false)
            .unwrap(),
        8
    );
    assert!(
        validate_grouped_expert_rows(7 * 64, 8 * 64, 8 * 128, 64, 128, 8, false)
            .is_err()
    );
    assert_eq!(
        validate_grouped_expert_rows(4 * 64, 4 * 64, 4 * 128, 64, 128, 8, true)
            .unwrap(),
        4
    );
    assert!(
        validate_grouped_expert_rows(4 * 64, 4 * 64, 3 * 128, 64, 128, 8, true)
            .is_err()
    );
    assert!(
        validate_grouped_expert_rows(4 * 64, 3 * 64, 4 * 128, 64, 128, 8, true)
            .is_err()
    );
}

#[test]
fn int8_moe_bits_policy_preserves_q4_default_on_q8_opt_in() {
    assert!(parse_int8_moe_for_bits(None, 4));
    assert!(!parse_int8_moe_for_bits(None, 8));
    assert!(!parse_int8_moe_for_bits(Some("0"), 4));
    assert!(parse_int8_moe_for_bits(Some("1"), 8));
    assert!(parse_int8_moe_for_bits(Some("other"), 4));
    assert!(!parse_int8_moe_for_bits(Some("other"), 8));
}
