//! Exercise real allocations without requiring model weights.

use super::*;
use crate::engine::{DecodeStateApi, SnapshotApi};

pub(crate) fn pattern(t: &Tensor, seed: usize) -> Result<()> {
    t.write_bytes(
        &(0..t.byte_len()).map(|i| (seed * 71 + i + i / 257) as u8).collect::<Vec<_>>(),
    )
}

/// The spill writes from live state, while a checkpoint writes from a copy.
/// Read each back into a smaller session, including a partial compressed row.
pub(crate) fn round_trip<S: DecodeStateApi>(
    ctx: &MetalContext,
    state: &S,
    dst: &mut S,
    read: impl Fn(&mut dyn Read) -> Result<S::Snapshot>,
) -> Result<()> {
    let snap = state.snapshot(ctx)?;
    let mut saved = Vec::new();
    snap.write_to(&mut saved)?;
    let mut live = Vec::new();
    // SAFETY: All ranges are borrowed from the live state and the GPU is idle.
    unsafe {
        crate::engine::write_layout(&state.live_layout()?, &mut live, None)?;
    }
    assert!(live == saved);
    assert!(read(&mut &saved[..saved.len() - 1]).is_err());
    saved.push(42);
    assert!(read(&mut &saved[..]).is_err());
    saved.pop();
    let restored = read(&mut &saved[..])?;
    assert_eq!(restored.bytes(), snap.bytes());
    let mut prefix = Vec::new();
    state.write_prefix(state.pos(), &mut prefix)?;
    assert!(!prefix.is_empty());
    for keep in [1, state.pos() - 1, state.pos()] {
        dst.reset()?;
        dst.read_prefix(ctx, state.pos(), keep, &mut &prefix[..])?;
        dst.advance(keep);
        let (mut want, mut got) = (Vec::new(), Vec::new());
        state.write_prefix(keep, &mut want)?;
        dst.write_prefix(keep, &mut got)?;
        assert!(got == want);
    }
    dst.restore(ctx, &restored)?;
    let mut got = Vec::new();
    dst.snapshot(ctx)?.write_to(&mut got)?;
    assert!(got == saved);
    Ok(())
}

#[test]
fn cache_identity_separates_weights_family_and_policy() {
    let base = tag("a", "id", (32, true));
    assert_ne!(base, tag("a", "id", (32, false)));
    assert_ne!(base, tag("a", "other", (32, true)));
    assert_ne!(base, tag("b", "id", (32, true)));
    assert!(read_position(&mut &u64::MAX.to_le_bytes()[..], 1024).is_err());
}
