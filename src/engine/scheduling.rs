//! Decide how many sessions can make progress without overcommitting their caches.

use super::CountsSlot;
use anyhow::Result;

/// Transfer ownership of the whole sampler at rest. This avoids copying a
/// vocabulary-sized histogram twice per turn. A fresh request resets whichever
/// sampler is in the engine, and a resumed request gets its own sampler back.
pub(crate) fn swap_session_sampler<T>(
    engine: &mut T,
    slots: &mut [T],
    from: CountsSlot,
    to: CountsSlot,
) -> Result<()> {
    let i = match (from, to) {
        (CountsSlot::Engine, CountsSlot::Batch(i))
        | (CountsSlot::Batch(i), CountsSlot::Engine) => i,
        (CountsSlot::Batch(a), CountsSlot::Batch(b)) if a == b => return Ok(()),
        (CountsSlot::Batch(a), CountsSlot::Batch(b)) => {
            anyhow::ensure!(
                a.max(b) < slots.len(),
                "invalid sampler slots {a} and {b}"
            );
            slots.swap(a, b);
            return Ok(());
        }
        (CountsSlot::Engine, CountsSlot::Engine) => return Ok(()),
    };
    let slot = slots
        .get_mut(i)
        .ok_or_else(|| anyhow::anyhow!("no session sampler slot {i}"))?;
    std::mem::swap(engine, slot);
    Ok(())
}

/// A load either shares GPU passes or rotates sessions. A rotation reserves
/// the full lifetime cost of each active session, so later cache growth cannot
/// strand a request already streaming to a client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Schedule {
    pub(crate) max_active: usize,
    pub(crate) rr_reserve: Option<usize>,
}

impl Schedule {
    /// Only prepare sampler slots on an explicit opt-in for an unfitted
    /// model without GPU row batching. The budget may lower this cap.
    pub(crate) fn rr_slots(
        requested: usize,
        gpu_rows: usize,
        opt_in: Option<&str>,
        single_session_plan: bool,
    ) -> Option<usize> {
        (requested > 1 && gpu_rows == 0 && opt_in == Some("1") && !single_session_plan)
            .then_some(requested.min(DEFAULT_MAX_BATCH))
    }

    pub(crate) fn new(
        requested: usize,
        gpu_rows: usize,
        rr_reserve: Option<usize>,
        budget: usize,
    ) -> Self {
        if gpu_rows == 0
            && let Some(bytes) = rr_reserve.filter(|&b| b > 0)
        {
            let max_active = requested.min(DEFAULT_MAX_BATCH).min(budget / bytes);
            if max_active > 1 {
                return Self { max_active, rr_reserve: Some(bytes) };
            }
        }
        Self { max_active: requested.clamp(1, gpu_rows.max(1)), rr_reserve: None }
    }
}
/// Requests decoding together when `--max-batch` is not given (and the
/// configuration batches at all).
pub(crate) const DEFAULT_MAX_BATCH: usize = 4;

/// Allocation is a startup operation. Shrinking never allocates or recreates
/// a retained sampler.
pub(crate) fn resize_slots<T>(
    slots: &mut Vec<T>,
    count: usize,
    mut create: impl FnMut() -> Result<T>,
) -> Result<()> {
    slots.truncate(count);
    while slots.len() < count {
        slots.push(create()?);
    }
    Ok(())
}
