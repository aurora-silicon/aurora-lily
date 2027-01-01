use super::*;

/// A distinct text of `len` bytes.
fn text(n: usize, len: usize) -> String {
    format!("{n:0len$}")
}

#[test]
fn a_hit_needs_the_whole_text() {
    let cache = SegmentCache::default();
    cache.insert("the quick brown fox", &[1, 2, 3]);
    assert_eq!(cache.get("the quick brown fox").as_deref(), Some(&[1, 2, 3][..]));
    assert!(cache.get("the quick brown fo").is_none());
    assert!(cache.get("the quick brown fox ").is_none());
}

#[test]
fn the_entry_unused_for_longest_goes_first() {
    let cache = SegmentCache::with_limits(3, 1 << 20);
    for n in 0..3 {
        cache.insert(&text(n, 32), &[n as u32]);
    }
    // 0 is used again, so 1 is now the oldest.
    assert!(cache.get(&text(0, 32)).is_some());
    cache.insert(&text(3, 32), &[3]);
    let held: Vec<bool> = (0..4).map(|n| cache.get(&text(n, 32)).is_some()).collect();
    assert_eq!(held, [true, false, true, true]);
}

#[test]
fn both_bounds_hold_after_every_insertion() {
    let (max_entries, max_bytes) = (50, 40_000);
    let cache = SegmentCache::with_limits(max_entries, max_bytes);
    let (mut by_entries, mut by_bytes) = (false, false);
    for n in 0..2000 {
        // Runs of short texts reach the entry bound, runs of long ones the
        // byte bound, and each run evicts what the one before it left.
        let len = if n / 100 % 2 == 0 { 20 } else { 1500 };
        cache.insert(&text(n, len), &vec![7; len / 4]);
        let (entries, bytes) = cache.usage();
        assert!(entries <= max_entries && bytes <= max_bytes, "{entries} {bytes}");
        by_entries |= entries == max_entries;
        by_bytes |= entries < max_entries && bytes + 3500 > max_bytes;
        assert!(cache.get(&text(n, len)).is_some());
    }
    assert!(by_entries && by_bytes);
}

#[test]
fn a_huge_or_tiny_text_leaves_the_others_alone() {
    let cache = SegmentCache::with_limits(8, 80_000);
    cache.insert(&text(1, 100), &[1]);
    let before = cache.usage();
    cache.insert(&text(2, 50_000), &[2]);
    // Short enough as text, too large with its ids.
    cache.insert(&text(3, 9000), &[3; 9000]);
    cache.insert("\n", &[4]);
    assert_eq!(cache.usage(), before);
    assert!(cache.get(&text(1, 100)).is_some());
}

#[test]
fn inserting_a_text_twice_counts_it_once() {
    let cache = SegmentCache::default();
    cache.insert(&text(1, 100), &[1, 2]);
    let once = cache.usage();
    cache.insert(&text(1, 100), &[1, 2]);
    assert_eq!(cache.usage(), once);
}
