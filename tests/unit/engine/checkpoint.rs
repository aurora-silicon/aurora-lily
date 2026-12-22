//! Exercise real allocations without requiring model weights.

use super::*;

#[test]
fn cache_identity_separates_weights_family_and_policy() {
    let base = tag("a", "id", (32, true));
    assert_ne!(base, tag("a", "id", (32, false)));
    assert_ne!(base, tag("a", "other", (32, true)));
    assert_ne!(base, tag("b", "id", (32, true)));
    assert!(read_position(&mut &u64::MAX.to_le_bytes()[..], 1024).is_err());
}
