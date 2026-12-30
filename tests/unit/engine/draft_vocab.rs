//! When drafts leave the narrow LM head and when they come back to it.

use super::*;
use crate::spec::control::narrow_head_from;

const LOW: u32 = 1_000;
/// A multilingual id between the two parts of the narrow head.
const HIGH: u32 = 150_000;

/// `len` tokens, every `every`-th of them outside the narrow head.
fn stream(len: usize, every: usize) -> Vec<u32> {
    (1..=len).map(|i| if i % every == 0 { HIGH } else { LOW }).collect()
}

fn fed(tokens: &[u32]) -> DraftVocab {
    let mut v = DraftVocab::default();
    v.note(0, tokens);
    v
}

#[test]
fn english_and_code_stay_narrow() {
    assert!(!DraftVocab::default().wide(0));
    // Turn and tool markers are in the narrow head.
    assert!(!fed(&[LOW, 248_044, 98_303, 248_319]).wide(3));
    // Rarer than one in 128 (English articles: 0.1 to 0.4%).
    let tokens = stream(2_000, 200);
    let mut v = DraftVocab::default();
    for (pos, &t) in tokens.iter().enumerate() {
        v.note(pos, &[t]);
        assert!(!v.wide(pos), "position {pos}");
    }
}

#[test]
fn text_with_many_high_ids_widens_at_the_second_one() {
    // Polish: about every fifth token.
    let tokens = stream(500, 5);
    let mut v = DraftVocab::default();
    for (pos, &t) in tokens.iter().enumerate() {
        v.note(pos, &[t]);
        assert_eq!(v.wide(pos), pos >= 9, "position {pos}");
    }
    // Also late in a long English session.
    let mut v = fed(&vec![LOW; 100_000]);
    v.note(100_000, &[HIGH, LOW, HIGH]);
    assert!(v.wide(100_002));
}

#[test]
fn code_after_a_polish_prompt_is_narrow_again_within_128_tokens() {
    // The last two high ids of the prompt are at 194 and 199.
    let mut v = fed(&stream(200, 5));
    for pos in 200..600 {
        v.note(pos, &[LOW]);
        assert_eq!(v.wide(pos), pos < 322, "position {pos}");
    }
    // One stray high id in that code changes nothing.
    v.note(600, &[HIGH]);
    assert!(!v.wide(600));
}

#[test]
fn narrow_again_once_the_window_has_only_one_high_id() {
    let mut v = fed(&[LOW; 10]);
    v.note(10, &[HIGH]);
    v.note(50, &[HIGH]);
    assert!(v.wide(137));
    assert!(!v.wide(138));
    assert!(!v.wide(1_000_000));
    // 128 tokens hold two of them exactly 127 apart, not 128 apart.
    let mut near = fed(&[HIGH]);
    near.note(127, &[HIGH]);
    assert!(near.wide(127));
    let mut far = fed(&[HIGH]);
    far.note(128, &[HIGH]);
    assert!(!far.wide(128));
}

#[test]
fn a_token_noted_twice_counts_once() {
    let mut v = fed(&[LOW, LOW, HIGH]);
    v.note(2, &[HIGH]);
    assert!(!v.wide(2));
    // An earlier position noted late still counts.
    v.note(0, &[HIGH]);
    assert!(v.wide(2));
}

#[test]
fn the_pieces_tokens_are_fed_in_do_not_matter() {
    let tokens: Vec<u32> = [stream(300, 7), vec![LOW; 90], stream(200, 61)].concat();
    let whole = fed(&tokens);
    for piece in [1, 3, 64, 128, 389] {
        let mut v = DraftVocab::default();
        for (i, chunk) in tokens.chunks(piece).enumerate() {
            v.note(i * piece, chunk);
        }
        assert_eq!(v, whole, "pieces of {piece}");
    }
}

#[test]
fn a_snapshot_forgets_what_came_after_it() {
    let mut v = fed(&[LOW, HIGH, LOW, HIGH, HIGH]);
    v.note(400, &[HIGH, HIGH]);
    assert!(v.wide(401));
    assert!(!v.at(401).wide(401));
    assert!(!v.at(0).wide(0));

    let v = fed(&[LOW, HIGH, LOW, HIGH, HIGH]);
    assert!(v.at(4).wide(4));
    assert!(!v.at(3).wide(3));
    assert_eq!(v.at(5), v);
    assert_eq!(v.at(9_999), v);
}

#[test]
fn a_new_session_is_narrow_and_a_disk_restore_starts_wide() {
    let polish = fed(&stream(300, 5));
    assert!(polish.wide(299));
    assert_eq!(polish.at(0), DraftVocab::default());
    assert!(!DraftVocab::default().wide(299));

    let restored = DraftVocab::after_disk_restore(5_000);
    assert!(restored.wide(5_000));
    assert!(restored.wide(5_096));
    assert!(!restored.wide(5_200));
}

#[test]
fn the_override_turns_the_narrow_head_off() {
    assert!(!narrow_head_from(Some("full")));
    for value in [None, Some(""), Some("narrow")] {
        assert!(narrow_head_from(value), "{value:?}");
    }
}
