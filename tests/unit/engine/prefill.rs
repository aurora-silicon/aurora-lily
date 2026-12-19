//! Prompt traversal covers cancellation, partial tails and pipelined staging.

use super::*;
use std::cell::Cell;

#[test]
fn only_committed_rows_count() -> Result<()> {
    for n in 0..=13 {
        let tokens: Vec<_> = (0..n).collect();
        for limit in 0..=5 {
            let polls = Cell::new(0);
            let mut seen = Vec::new();
            let mut draws = 0;
            let fed = chunks(
                &tokens,
                3,
                &|| polls.replace(polls.get() + 1) == limit,
                |part, last| {
                    seen.extend_from_slice(part);
                    draws += usize::from(last);
                    Ok(())
                },
            )?;
            assert_eq!(fed, (3 * limit).min(tokens.len()));
            assert_eq!(seen, tokens[..fed]);
            assert_eq!(draws, usize::from(fed != 0 && fed == tokens.len()));
            assert_eq!(polls.get(), tokens.len().div_ceil(3).min(limit + 1));
        }
    }
    Ok(())
}

#[test]
fn lookahead_does_not_commit_the_next_chunk() {
    let mut visited = Vec::new();
    let result = with_lookahead(&[0, 1, 2, 3, 4], 2, &|| false, |i, part, next| {
        visited.push(i);
        assert_eq!(part[0], 2 * i as u32);
        if i == 1 {
            assert_eq!(next, Some([4].as_slice()));
            anyhow::bail!("submission failed");
        }
        assert_eq!(next, Some([2, 3].as_slice()));
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(visited, [0, 1]);
}
