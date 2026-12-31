// Decoding guards and the greedy pick against NeMo-Speech.cpp's vectors:
// tests/cpp/speechlm/test_salm_guards.cpp (loop and script guards) and the
// host side of tests/cpp/speechlm/test_argmax_bf16.cpp (rows where a plain
// argmax, or one not taking the lowest index, gives another column; the
// device op it compares against is the GPU argmax's to match). Ported from
// NeMo-Speech.cpp, SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0.

use super::*;

fn cycle(unit: &[i32], n: usize) -> Vec<i32> {
    (0..n).map(|i| unit[i % unit.len()]).collect()
}

fn period(t: &[i32]) -> usize {
    loop_period(t, t.len())
}

#[test]
fn loop_period_vectors() {
    assert_eq!(
        (period(&cycle(&[7], 15)), period(&cycle(&[7], 31)), period(&cycle(&[7], 32))),
        (0, 0, 1)
    );
    assert_eq!((period(&cycle(&[1, 2], 32)), period(&cycle(&[1, 2], 31))), (2, 0));
    assert_eq!(
        (period(&cycle(&[1, 2, 3], 32)), period(&cycle(&[1, 2, 3], 31))),
        (3, 0)
    );
    assert_eq!(
        (period(&cycle(&[1, 2, 3, 4], 16)), period(&cycle(&[1, 2, 3, 4], 15))),
        (4, 0)
    );
    let five = [1, 2, 3, 4, 5];
    assert_eq!((period(&cycle(&five, 20)), period(&cycle(&five, 19))), (5, 0));
    let six = [1, 2, 3, 4, 5, 6];
    assert_eq!((period(&cycle(&six, 24)), period(&cycle(&six, 23))), (6, 0));
    let u13: Vec<i32> = (0..13).map(|i| 100 + i).collect();
    assert_eq!((period(&cycle(&u13, 52)), period(&cycle(&u13, 51))), (13, 0));
    // a six-token phrase said three times is speech, four times a loop
    let quote = [501, 502, 503, 504, 505, 506];
    assert_eq!((period(&cycle(&quote, 18)), period(&cycle(&quote, 24))), (0, 6));
}

#[test]
fn loop_guard_replay_and_runs() {
    // replay: a 300-token stretch repeated verbatim fires at n = 546
    let stretch: Vec<i32> = (0..300).map(|i| 1000 + i).collect();
    let mut guard = LoopGuard::new();
    let fired_at = (0..600).find(|&j| guard.push(stretch[j % 300]));
    assert_eq!(fired_at, Some(546));
    assert!(guard.push(1), "the guard stays fired");
    guard.reset();
    assert!(!guard.push(1), "reset clears it");

    // a run of one token ends when the 32-token window repeats
    let mut run = LoopGuard::new();
    assert_eq!((0..100).find(|_| run.push(5)), Some(35));
}

#[test]
fn script_guard_vectors() {
    for tag in ["en", "en-US", "pt_BR", "FIL"] {
        assert!(latin_script_language(tag), "{tag}");
    }
    for tag in ["und", "hi", "en-US-x", ""] {
        assert!(!latin_script_language(tag), "{tag}");
    }
    assert!(
        script_guard("en", false)
            && script_guard("de", false)
            && !script_guard("ja", false)
    );
    assert!(
        !script_guard("en", true) && !script_guard("de", true),
        "a client instruction: no guard"
    );
    for text in [" Hello, world 42!", "Ça, é, ß, ő", "€ — “”", "<|im_end|>", ""]
    {
        assert!(is_latin_script(text.as_bytes()), "{text}");
    }
    for text in ["हिन्दी", "தமிழ்", "Привет", "中文"] {
        assert!(!is_latin_script(text.as_bytes()), "{text}");
    }
    assert!(!is_latin_script(b"\xE0\xA4"), "partial UTF-8 fails");
    assert!(
        !is_latin_script(b"\xEF\xBF\xBD") && !is_latin_script(b"a\xEF\xBF\xBD"),
        "U+FFFD"
    );
    // µ (U+00B5) is a letter outside the Latin ranges; × (U+00D7) a symbol.
    assert!(!is_latin_script("µ".as_bytes()) && is_latin_script("×".as_bytes()));
}

/// `rows` x `cols` logits in [100, 230) (BF16 steps of 0.5 and 1), then per
/// row a group of columns that round to the same largest value; the last row
/// is fully masked (test_argmax_bf16.cpp make_rows).
fn make_rows(cols: usize, rows: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; cols * rows];
    let mut state: u32 = 12345u32.wrapping_add(cols as u32);
    for v in &mut x {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = 100.0 + 130.0 * (state >> 8) as f32 / 16777216.0;
    }
    for r in 0..rows {
        let row = &mut x[r * cols..(r + 1) * cols];
        if r == rows - 1 {
            row.fill(f32::NEG_INFINITY); // equal values: column 0
            continue;
        }
        let (lo, mid, hi) = ((7 + 13 * r) % cols, cols / 2 + r, cols - 1 - r);
        match r % 4 {
            0 => {
                // the largest logit is the highest column; all three round to 250
                row[lo] = 249.6;
                row[mid] = 250.2;
                row[hi] = 250.4;
            }
            1 => {
                // ties to even: 250.5 rounds to 250 and loses to 251 further on
                row[lo] = 250.5;
                row[hi] = 250.6;
            }
            2 => {
                // masked columns, and equal values in neighbouring columns
                row[0] = f32::NEG_INFINITY;
                row[mid] = 240.3;
                row[mid + 1] = 240.4;
                row[hi] = f32::NEG_INFINITY;
            }
            _ => row[mid] = 245.0, // no tie at the top
        }
    }
    x
}

#[test]
fn greedy_pick_argmax_rows() {
    for cols in [131072usize, 4097, 1000, 70, 3] {
        let rows = if cols >= 70 { 10 } else { 3 };
        let x = make_rows(cols, rows);
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let (lo, mid, hi) = ((7 + 13 * r) % cols, cols / 2 + r, cols - 1 - r);
            let want = if r == rows - 1 {
                0
            } else {
                match r % 4 {
                    0 => lo.min(mid).min(hi),
                    1 => hi,
                    _ => mid,
                }
            };
            assert_eq!(greedy_pick(row), want, "{cols} columns, row {r}");
        }
        if cols >= 70 {
            // row 0 does tell the two rules apart: a plain argmax takes 250.4
            let row = &x[..cols];
            let plain = row
                .iter()
                .enumerate()
                .fold(0, |best, (i, &v)| if v > row[best] { i } else { best });
            assert_ne!(
                plain,
                greedy_pick(row),
                "{cols} columns: row 0 needs the rounding"
            );
        }
    }
}
