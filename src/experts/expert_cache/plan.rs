//! Memory planning for GGUF models that size their expert slab from scratch
//! probes, then fit the prompt width and context against actual residency.
//! Each model supplies its own scratch and session costs, including growth.

use std::path::Path;

use anyhow::{Context, Result};

use super::GgufExpertStore;
use crate::engine::LoadOptions;
use crate::engine::memory;
use crate::metal::MetalContext;

pub(crate) fn explicit_slots(options: &LoadOptions) -> Option<usize> {
    std::env::var("LILY_EXPERT_SLOTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .or(options.expert_slots)
}

/// Include a separately mapped projector in the file size estimate. Explicit
/// limits on Linux also have to fit the GPU heap's working set.
pub(crate) fn memory_limit(
    ctx: &MetalContext,
    path: &Path,
    requested: Option<u64>,
    projector: Option<&Path>,
) -> Option<u64> {
    memory_limit_with_extra(ctx, path, requested, projector, 0)
}

/// Like [`memory_limit`], adding `extra_bytes` of load-time weight expansion
/// (such as repacked `Q4_K` NAX tiles) to the automatic-limit file estimate.
pub(crate) fn memory_limit_with_extra(
    ctx: &MetalContext,
    path: &Path,
    requested: Option<u64>,
    projector: Option<&Path>,
    extra_bytes: u64,
) -> Option<u64> {
    let working_set = ctx.recommended_working_set() as u64;
    if let Some(limit) = requested {
        #[cfg(target_os = "linux")]
        let limit = memory::cap_limit_to_working_set(limit, working_set);
        return Some(limit);
    }
    let mut bytes = std::fs::metadata(path).ok()?.len().saturating_add(extra_bytes);
    if let Some(mp) = projector
        && let Ok(meta) = std::fs::metadata(mp)
    {
        bytes = bytes.saturating_add(meta.len());
    }
    memory::auto_gguf_memory_limit(
        bytes,
        memory::physical_memory(),
        memory::available_memory(),
        working_set,
        memory::aurora_gpu_budget(ctx),
        false,
    )
}

/// Maximum prompt prefill width under a memory limit so activation scratch
/// stays compact (~430+ MiB smaller than 1024-row scratch on Inkling 2 Mini)
/// while chunked prefill outputs stay bit-identical.
pub(crate) const MEMORY_LIMITED_PREFILL_ROWS: usize = 256;

/// Caps a model's default prompt prefill width when a memory limit is active.
pub(crate) fn prefill_rows_for_limit(default_rows: usize, limit: Option<u64>) -> usize {
    if limit.is_some() {
        default_rows.min(MEMORY_LIMITED_PREFILL_ROWS)
    } else {
        default_rows
    }
}

/// Drop each scratch before probing another width or allocating a slab.
/// Use the same baseline for all widths during the final context fit.
pub(crate) fn scratch_bytes<S>(
    ctx: &MetalContext,
    before: usize,
    scratch: impl FnOnce() -> Result<S>,
) -> Result<u64> {
    let probe = scratch()?;
    let bytes = ctx.current_allocated().saturating_sub(before);
    drop(probe);
    Ok(bytes as u64)
}

/// Explicit slot counts bypass all probes. Otherwise leave room for a session
/// at the requested context, shrinking prompt width before context length.
pub(crate) struct SlabPlan {
    pub explicit_slots: Option<usize>,
    pub limit: Option<u64>,
    pub resident: u64,
    pub full_rows: usize,
    pub max_seq: Option<usize>,
}

impl SlabPlan {
    pub(crate) fn slots<M>(
        &self,
        store: &GgufExpertStore,
        model: &mut M,
        probe: impl FnMut(&mut M, usize) -> Result<u64>,
        session: impl Fn(&M, usize) -> u64,
    ) -> Result<Vec<usize>> {
        if let Some(n) = self.explicit_slots {
            return store.split_slots_for_total(n);
        }
        let bytes = self.budget(store.min_slab_bytes(), model, probe, session)?;
        store.split_slots_for_budget(bytes)
    }

    pub(super) fn budget<M>(
        &self,
        minimum: u64,
        model: &mut M,
        mut probe: impl FnMut(&mut M, usize) -> Result<u64>,
        session: impl Fn(&M, usize) -> u64,
    ) -> Result<u64> {
        let limit = self
            .limit
            .context("streaming without --expert-slots requires a memory limit")?;
        let half_rows = (self.full_rows / 2).max(256);
        let full = probe(model, self.full_rows)?;
        let half =
            if half_rows < self.full_rows { probe(model, half_rows)? } else { full };
        let target = self.max_seq.unwrap_or(8192).clamp(4096, 16384);
        let reserve = session(model, target);
        let available = limit.saturating_sub(self.resident);
        for scratch in [full, half] {
            let budget = available.saturating_sub(scratch.saturating_add(reserve));
            if budget >= minimum {
                return Ok(budget);
            }
        }
        Ok(available.saturating_sub(half.saturating_add(session(model, 4096))))
    }
}

/// The two policies differ when even the narrowest run fits less than the
/// target. Gemma keeps that context with the widest possible run. Inkling
/// keeps the last successful run, skipping failed scratch allocations.
pub(crate) enum PrefillPolicy {
    KeepContext(usize),
    FirstFit(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillFit {
    pub rows: usize,
    pub allocated: u64,
    pub context: usize,
}

impl PrefillPolicy {
    /// Probe from widest to narrowest. The caller computes the context for
    /// each peak and decides which allocation errors are recoverable.
    pub(crate) fn select(
        self,
        candidates: impl IntoIterator<Item = usize>,
        mut probe: impl FnMut(usize) -> Result<Option<(u64, usize)>>,
    ) -> Result<Option<PrefillFit>> {
        let mut fits = Vec::new();
        let mut last = None;
        for rows in candidates {
            last = probe(rows)?.map(|(allocated, context)| PrefillFit {
                rows,
                allocated,
                context,
            });
            if let Some(fit) = last {
                if let Self::FirstFit(target) = self
                    && fit.context >= target
                {
                    return Ok(Some(fit));
                }
                fits.push(fit);
            }
        }
        Ok(match self {
            Self::FirstFit(_) => fits.pop(),
            Self::KeepContext(target) => last.and_then(|shortest| {
                let floor = target.min(shortest.context);
                fits.into_iter().find(|f| f.context >= floor)
            }),
        })
    }
}

/// Converts between idle KV/vision memory bytes and dynamic borrowed expert
/// cache slot counts for memory-constrained machines (16–36 GB Macs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorrowPlan {
    /// Permanent base slots guaranteed even under worst-case KV + vision load.
    pub base_slots: usize,
    /// Upper cap on total slots (`base_slots + borrowed <= max_total_slots`),
    /// never exceeding the model's total routed experts.
    pub max_total_slots: usize,
    /// GPU byte cost of one expert slot in the slab.
    pub bytes_per_slot: u64,
}

impl BorrowPlan {
    pub fn new(
        base_slots: usize,
        total_experts: usize,
        bytes_per_slot: u64,
    ) -> Result<Self> {
        anyhow::ensure!(bytes_per_slot > 0, "bytes_per_slot must be positive");
        Ok(Self {
            base_slots: base_slots.min(total_experts),
            max_total_slots: total_experts,
            bytes_per_slot,
        })
    }

    /// Maximum additional borrowed slots permitted above `current_total_slots`.
    pub fn remaining_slot_headroom(&self, current_total_slots: usize) -> usize {
        self.max_total_slots.saturating_sub(current_total_slots)
    }

    /// Whole borrowed slots that fit inside `available_bytes`, capped by the
    /// model's remaining uncached expert count.
    pub fn slots_for_bytes(
        &self,
        current_total_slots: usize,
        available_bytes: u64,
    ) -> usize {
        let by_bytes = (available_bytes / self.bytes_per_slot) as usize;
        by_bytes.min(self.remaining_slot_headroom(current_total_slots))
    }

    /// Exact number of borrowed slots to evict so at least `reclaim_bytes` are
    /// returned to the pool (ceiling division, clamped to `current_borrowed`).
    pub fn slots_to_reclaim(
        &self,
        current_borrowed: usize,
        reclaim_bytes: u64,
    ) -> usize {
        if reclaim_bytes == 0 || current_borrowed == 0 {
            return 0;
        }
        let need = reclaim_bytes.div_ceil(self.bytes_per_slot) as usize;
        need.min(current_borrowed)
    }

    /// Exact byte cost of `slots` expert slots.
    pub fn bytes_for_slots(&self, slots: usize) -> u64 {
        (slots as u64).saturating_mul(self.bytes_per_slot)
    }
}
