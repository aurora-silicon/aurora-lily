//! Check dispatch choices without needing a GPU or model weights.

use super::Grouping;

#[test]
fn resident_and_slotted_grouping_keep_their_workgroup_sizes() {
    let ordered = Grouping::Adaptive { max_wg: 1024, parallel_scatter: false };
    let parallel = Grouping::Adaptive { max_wg: 1024, parallel_scatter: true };
    for (pairs, wg) in [(1, 32), (32, 32), (33, 64), (64, 64)] {
        assert_eq!(
            Grouping::Fixed.kernel(pairs, false, 512),
            ("glm53_moe_group", 1024)
        );
        for policy in [Grouping::Fixed, ordered, parallel] {
            assert_eq!(
                policy.kernel(pairs, true, 512),
                ("qg_moe_group_slots_small", wg)
            );
        }
        for policy in [ordered, parallel] {
            assert_eq!(policy.kernel(pairs, false, 512), ("qg_moe_group_small", wg));
        }
    }
    assert_eq!(Grouping::Fixed.kernel(65, false, 512), ("glm53_moe_group", 1024));
    assert_eq!(Grouping::Fixed.kernel(65, true, 512), ("qg_moe_group_slots", 512));
    assert_eq!(ordered.kernel(65, true, 2048), ("qg_moe_group_slots", 1024));
    assert_eq!(ordered.kernel(65, false, 512), ("qg_moe_group", 512));
    assert_eq!(parallel.kernel(65, false, 512), ("qg_moe_group_fast", 512));
    assert_eq!(parallel.kernel(65, true, 512), ("qg_moe_group_slots_fast", 512));
    let verify = Grouping::Adaptive { max_wg: 256, parallel_scatter: false };
    assert_eq!(verify.kernel(65, true, 512), ("qg_moe_group_slots", 256));
    assert_eq!(verify.kernel(65, false, 512), ("qg_moe_group", 256));
}
