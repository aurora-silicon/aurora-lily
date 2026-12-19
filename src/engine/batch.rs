//! Submission, parking and completion for GPU batches. The model encodes
//! its graph and stages its own inputs. No allocation of GPU scratch occurs
//! between a parked submission and its release.

use super::{BatchRow, DecodeStateApi, RowKey, RowsInFlight, RowsStepTiming};
use crate::metal::{
    ComputePass, MetalContext, PassTiming, PendingPass, SharedEvent, host_secs,
};
use anyhow::{Result, ensure};
use std::cell::Cell;

/// Host/GPU handshake for parked passes: a pass committed before its
/// per-token host inputs exist waits for `event >= value`; the host stages
/// the inputs and releases it. Values only grow, one parked pass at a time.
pub(crate) struct StepSync {
    pub(crate) event: SharedEvent,
    /// Diagnostics (`LILY_PROBE_ARRIVAL`): the GPU raises this to the parked
    /// value right before it waits, so a host poller can time the arrival.
    pub arrival: Option<SharedEvent>,
    /// Diagnostics: raised right after the wait, when the GPU resumed.
    pub resumed: Option<SharedEvent>,
    /// Value the outstanding parked pass waits for; 0 when none.
    armed: Cell<u64>,
    last: Cell<u64>,
    /// Raised by the GPU at the end of every decode, verify and draft pass
    /// (`done_last` is the last value handed out), for polled waits.
    done: SharedEvent,
    done_last: Cell<u64>,
}

impl StepSync {
    pub(crate) fn new(ctx: &MetalContext) -> Result<Self> {
        let probe = std::env::var_os("LILY_PROBE_ARRIVAL").is_some();
        let arrival = if probe { Some(ctx.new_shared_event()?) } else { None };
        let resumed = if probe { Some(ctx.new_shared_event()?) } else { None };
        Ok(Self {
            event: ctx.new_shared_event()?,
            arrival,
            resumed,
            armed: Cell::new(0),
            last: Cell::new(0),
            done: ctx.new_shared_event()?,
            done_last: Cell::new(0),
        })
    }

    /// Encodes the pass's done signal as its last command.
    pub(crate) fn signal_done(&self, pass: &ComputePass<'_>) -> Result<()> {
        let value = self.done_last.get() + 1;
        self.done_last.set(value);
        pass.signal_done(&self.done, value)
    }

    /// Encodes the parked wait (and the arrival probe when enabled).
    pub(crate) fn encode_wait(&self, pass: &ComputePass<'_>, value: u64) -> Result<()> {
        if let Some(arrival) = &self.arrival {
            pass.signal_event(arrival, value)?;
        }
        pass.wait_event(&self.event, value)?;
        if let Some(resumed) = &self.resumed {
            pass.signal_event(resumed, value)?;
        }
        Ok(())
    }

    /// Claims the value the next parked pass waits for.
    pub(crate) fn arm(&self) -> Result<u64> {
        ensure!(self.armed.get() == 0, "a decode step is already parked");
        let value = self.last.get() + 1;
        self.last.set(value);
        self.armed.set(value);
        Ok(value)
    }

    /// The value the outstanding parked pass waits for; 0 when none.
    pub(crate) fn armed(&self) -> u64 {
        self.armed.get()
    }

    /// Releases the parked pass, if any.
    pub(crate) fn release(&self) -> Result<()> {
        let value = self.armed.take();
        if value != 0 {
            self.event.signal(value);
        }
        Ok(())
    }
}

pub(crate) fn validate<S: DecodeStateApi>(
    rows: &[BatchRow<'_, S>],
    slots: usize,
    mut check: impl FnMut(usize, &S) -> Result<()>,
) -> Result<()> {
    let m = rows.len();
    ensure!(
        (1..=slots).contains(&m),
        "a batched decode step takes 1 to {slots} rows, got {m}"
    );
    for (r, row) in rows.iter().enumerate() {
        let state = &*row.state;
        ensure!(
            state.pos() >= 1 && state.pos() < state.capacity(),
            "row {r}: position {} outside 1..{}",
            state.pos(),
            state.capacity()
        );
        ensure!(row.slot < slots, "row {r}: batch slot {} of {slots}", row.slot);
        ensure!(
            rows[..r].iter().all(|o| o.slot != row.slot),
            "row {r}: batch slot {} taken twice",
            row.slot
        );
        check(r, state)?;
    }
    Ok(())
}

/// Both successors need a host release before their draws are collected.
/// Only a graph with late host inputs needs to stop the GPU.
pub(crate) enum Park {
    Device,
    Host(SharedEvent, u64),
}

/// Queue a successor without touching host token IDs. Its input is the
/// previous draw buffer. A failed submission must return the sync value
/// immediately because no in-flight handle will release it.
pub(crate) fn park<'a, S: DecodeStateApi, P>(
    rows: &mut [BatchRow<'_, S>],
    after: &RowsInFlight<'a>,
    sync: Option<&StepSync>,
    timed: bool,
    prepare: impl FnOnce(&[BatchRow<'_, S>], usize, usize) -> Result<P>,
    encode: impl FnOnce(P, &[BatchRow<'_, S>], Option<u64>) -> Result<ComputePass<'a>>,
) -> Result<RowsInFlight<'a>> {
    let mark = || if timed { host_secs() } else { 0.0 };
    let began = mark();
    ensure!(!after.is_parked(), "release the preceding step before parking another");
    after.check_rows(rows)?;
    let out = 1 - after.out;
    let prepared = prepare(rows, after.out, out)?;
    let value = sync.map(StepSync::arm).transpose()?;
    let pass = encode(prepared, rows, value).and_then(|pass| pass.end());
    let encoded = mark();
    let pending = match pass.and_then(|pass| pass.commit()) {
        Ok(pending) => pending,
        Err(e) => {
            if let Some(sync) = sync {
                sync.release()?;
            }
            return Err(e);
        }
    };
    let committed = mark();
    Ok(RowsInFlight::submitted(
        pending,
        rows,
        out,
        Some(match sync.zip(value) {
            Some((sync, value)) => Park::Host(sync.event.clone(), value),
            None => Park::Device,
        }),
        timed.then_some(Submission { began, staged: 0.0, encoded, committed }),
    ))
}

pub(crate) struct Submission {
    pub began: f64,
    pub staged: f64,
    pub encoded: f64,
    pub committed: f64,
}

impl<'a> RowsInFlight<'a> {
    /// Only advance after submission succeeded. Keys describe the next step.
    pub(crate) fn submitted<S: DecodeStateApi>(
        pending: PendingPass<'a>,
        rows: &mut [BatchRow<'_, S>],
        out: usize,
        park: Option<Park>,
        timing: Option<Submission>,
    ) -> Self {
        for row in rows.iter_mut() {
            row.state.advance_batch();
        }
        let marks = timing.map(|t| RowsStepTiming {
            began: t.began,
            staged: t.staged,
            encoded: t.encoded,
            committed: t.committed,
            gpu: PassTiming { gpu_start_secs: 0., gpu_end_secs: 0. },
            woke: 0.,
            ended: 0.,
            parked_staging: park.as_ref().map(|_| 0.),
        });
        Self {
            pass: Some(pending),
            rows: rows.iter().map(RowKey::of).collect(),
            out,
            park,
            marks,
        }
    }
    /// Always signal a claimed event, even when staging fails.
    pub(crate) fn release<S: DecodeStateApi>(
        &mut self,
        sync: Option<&StepSync>,
        rows: &mut [BatchRow<'_, S>],
        stage: impl FnOnce(&mut [BatchRow<'_, S>]) -> Result<()>,
    ) -> Result<()> {
        let step = self;
        let timed = step.marks.is_some();
        let mark = || if timed { host_secs() } else { 0.0 };
        let staging = mark();
        match (&step.park, sync) {
            (Some(Park::Device), None) => {}
            (Some(Park::Host(_, value)), Some(sync)) => ensure!(
                sync.armed() == *value,
                "the parked batched step waits for {value}, the step sync holds {}",
                sync.armed()
            ),
            (None, _) => anyhow::bail!("releasing a batched step that is not parked"),
            _ => anyhow::bail!("batched step has a different release protocol"),
        }
        let staged = step.check_rows(rows).and_then(|()| stage(rows));
        step.park = None;
        if let Some(sync) = sync {
            sync.release()?;
        }
        staged?;
        if let Some(marks) = &mut step.marks {
            marks.parked_staging = Some(staging);
            marks.staged = mark();
        }
        Ok(())
    }
    pub(crate) fn finish(
        self,
        read: impl FnOnce(usize, usize) -> Result<Vec<u32>>,
    ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
        let mut step = self;
        ensure!(
            !step.is_parked(),
            "a parked batched step waited for before its release"
        );
        let pass = step
            .pass
            .take()
            .ok_or_else(|| anyhow::anyhow!("a batched step finished twice"))?;
        let timed = step.marks.is_some();
        let mark = || if timed { host_secs() } else { 0.0 };
        let completed = if timed {
            Some(pass.wait_retain()?)
        } else {
            pass.wait()?;
            None
        };
        let woke = mark();
        let draws = read(step.out, step.rows())?;
        let ended = mark();
        // Read after the step's marks: waiting for the commit feedback is
        // not part of the step.
        let timing = match (step.marks.take(), completed) {
            (Some(marks), Some(c)) => {
                Some(RowsStepTiming { gpu: c.timing()?, woke, ended, ..marks })
            }
            _ => None,
        };
        Ok((draws, timing))
    }
}
