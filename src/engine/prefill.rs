//! Interruptible prompt traversal. A model finishes its target and assistant
//! writes before returning from each callback, so every stop is resumable.

use anyhow::Result;

/// Only the final chunk of a complete prompt may produce the initial draw.
pub(crate) fn chunks(
    tokens: &[u32],
    rows: usize,
    stop: &dyn Fn() -> bool,
    mut feed: impl FnMut(&[u32], bool) -> Result<()>,
) -> Result<usize> {
    with_lookahead(tokens, rows, stop, |_, part, next| feed(part, next.is_none()))
}

/// Let pipelined models stage the next chunk during the current submission.
/// Peeking must never poll cancellation early or count staged rows as fed.
pub(crate) fn with_lookahead(
    tokens: &[u32],
    rows: usize,
    stop: &dyn Fn() -> bool,
    mut feed: impl FnMut(usize, &[u32], Option<&[u32]>) -> Result<()>,
) -> Result<usize> {
    let mut parts = tokens.chunks(rows).peekable();
    let mut fed = 0;
    let mut index = 0;
    while let Some(part) = parts.next() {
        if stop() {
            break;
        }
        feed(index, part, parts.peek().copied())?;
        fed += part.len();
        index += 1;
    }
    Ok(fed)
}

#[cfg(test)]
#[path = "../../tests/unit/engine/prefill.rs"]
mod tests;
