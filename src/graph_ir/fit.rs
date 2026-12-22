//! Shared memory-fit and auto-ANE fallback helpers for Graph IR executors.
//!
//! Several executors (`inkling2_exec`, `glimmer_exec`, `gemma4_exec`,
//! `qwen4exp_exec`) probe scratch and context budgets under `--memory-limit-gb`
//! and drop auto-enabled ANE programs when the first fit fails so loading can
//! retry cleanly on the GPU.

use anyhow::{Result, bail};

use crate::experts::expert_cache::plan::PrefillPolicy;

/// Returns whether `err` or any of its causes reports a GPU or host allocation
/// failure.
pub(crate) fn is_out_of_device_memory(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        let msg = cause.to_string();
        msg.contains("ERROR_OUT_OF_DEVICE_MEMORY")
            || msg.contains("ERROR_OUT_OF_HOST_MEMORY")
            || msg.contains("failed to allocate")
    })
}

/// Picks the widest prefill chunk width in `[1024, 512, 256, 128, 64, 32]`
/// (capped at `start_rows`) whose probed allocation fits `fit_context` under
/// `limit`.
///
/// Out-of-memory errors while probing a candidate width step down to narrower
/// widths; non-OOM probe errors propagate immediately. Returns
/// `(rows, allocated, context)` for the chosen width.
pub(crate) fn select_prefill_rows_for_limit<FProbe, FFit>(
    start_rows: usize,
    limit: u64,
    mut probe_allocated: FProbe,
    mut fit_context: FFit,
) -> Result<(usize, u64, usize)>
where
    FProbe: FnMut(usize) -> Result<u64>,
    FFit: FnMut(u64) -> Result<usize>,
{
    let mut last_oom = None;
    let widths = [1024, 512, 256, 128, 64, 32].into_iter().filter(|&r| r <= start_rows);
    let chosen = PrefillPolicy::FirstFit(8192).select(widths, |rows| {
        let allocated = match probe_allocated(rows) {
            Ok(bytes) => bytes,
            Err(err) if is_out_of_device_memory(&err) => {
                last_oom = Some(err);
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        Ok(fit_context(allocated).ok().map(|context| (allocated, context)))
    })?;
    if let Some(fit) = chosen {
        return Ok((fit.rows, fit.allocated, fit.context));
    }
    if let Some(err) = last_oom {
        return Err(err.context(format!(
            "weights and scratch exceed --memory-limit-gb {:.1}",
            limit as f64 / (1u64 << 30) as f64
        )));
    }
    bail!(
        "weights and scratch exceed --memory-limit-gb {:.1}",
        limit as f64 / (1u64 << 30) as f64
    )
}

/// Runs `try_fit(model)` and, on failure, invokes `drop_auto_ane(model, &err)`.
///
/// When `drop_auto_ane` returns `true` (meaning at least one auto-enabled ANE
/// component was released), logs the fallback and retries `try_fit(model)`
/// once. Otherwise returns the original error unchanged.
pub(crate) fn fit_with_ane_fallback<T, M>(
    model: &mut M,
    label: &str,
    mut try_fit: impl FnMut(&mut M) -> Result<T>,
    mut drop_auto_ane: impl FnMut(&mut M, &anyhow::Error) -> bool,
) -> Result<T> {
    match try_fit(model) {
        Ok(fit) => Ok(fit),
        Err(err) if drop_auto_ane(model, &err) => {
            eprintln!(
                "{label}: dropping auto-enabled ANE programs ({err:#}) and retrying fit on GPU"
            );
            try_fit(model)
        }
        Err(err) => Err(err),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/graph_ir/fit.rs"]
mod tests;
