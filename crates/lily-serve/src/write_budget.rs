//! The disk tier's daily write budget (`--disk-cache-daily-writes`): how many
//! bytes the tier may write in any 24 hours. The internal SSD of a Mac is
//! soldered, and an agent session whose state is a few gigabytes is written
//! again after every turn that outlived its stay in GPU memory, which adds up
//! to a wear that the size limit of the tier says nothing about.
//!
//! Writes are counted per hour of the clock in one small JSON file at the
//! root of `--disk-cache-dir`, shared by the directories of all formats and
//! kept across restarts. An hour counts until its last second is 24 hours
//! old, so a write counts for 24 to 25 hours. An entry's files are asked for
//! before they are written ([`WriteBudget::admit`]) and belong to the hour
//! they were asked for in. The meta files are only counted
//! ([`WriteBudget::charge`]): next to the entries they are small, and one
//! that is missing would make its entry worthless.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};

use super::disk::write_private;

/// The ledger's name in the root of the tier.
const LEDGER: &str = "write-ledger.json";
const HOUR: u64 = 3600;
/// Hours before the current one that still count.
const WINDOW_HOURS: u64 = 24;
/// Seconds between two log lines about writes that were skipped.
const WARN_EVERY: u64 = HOUR;

/// Seconds since the epoch; tests put their own.
pub type Clock = Box<dyn Fn() -> u64 + Send>;

#[derive(Serialize, Deserialize, Default)]
struct Ledger {
    /// Bytes written by hour since the epoch.
    hours: BTreeMap<u64, u64>,
}

impl Ledger {
    /// The ledger at `path`; empty when there is none yet.
    fn load(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(json) => serde_json::from_slice(&json).context("parsing the ledger"),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error.into()),
        }
    }

    /// Replaces the file at `path` in one step, so a crash leaves the old
    /// ledger or the new one.
    fn save(&self, path: &Path) -> Result<()> {
        let new = path.with_extension("json.tmp");
        write_private(&new, &serde_json::to_vec(self)?)?;
        fs::rename(&new, path)?;
        Ok(())
    }
}

/// Bytes counted for a write that was admitted, to give back what of them
/// was not written ([`WriteBudget::refund`]). Dropped, it stays counted.
#[derive(Debug)]
pub struct Charge {
    hour: u64,
    bytes: u64,
}

pub struct WriteBudget {
    path: PathBuf,
    limit: u64,
    ledger: Ledger,
    clock: Clock,
    /// Whether the last write asked for was refused.
    refusing: bool,
    warned_at: Option<u64>,
    save_failed: bool,
}

impl WriteBudget {
    /// A budget of `limit` bytes with its ledger in `root`. A ledger that
    /// cannot be read starts anew: it guards against wear, and no request
    /// may fail for it.
    pub fn open(root: &Path, limit: u64, clock: Clock) -> Self {
        let path = root.join(LEDGER);
        let ledger = Ledger::load(&path).unwrap_or_else(|error| {
            eprintln!(
                "session cache: counting daily writes from zero, {} is unreadable: {error:#}",
                path.display()
            );
            Ledger::default()
        });
        Self {
            path,
            limit,
            ledger,
            clock,
            refusing: false,
            warned_at: None,
            save_failed: false,
        }
    }

    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Bytes written in the window that ends now.
    pub fn used(&mut self) -> u64 {
        self.roll();
        self.ledger.hours.values().fold(0, |sum, bytes| sum.saturating_add(*bytes))
    }

    /// Whether the last write asked for was refused.
    pub fn refusing(&self) -> bool {
        self.refusing
    }

    /// Counts `bytes` about to be written, or refuses them (`None`) when they
    /// do not fit the window. They are counted first, so a crash halfway
    /// through a write does not forget it.
    pub fn admit(&mut self, bytes: u64) -> Option<Charge> {
        let used = self.used();
        self.refusing = used.saturating_add(bytes) > self.limit;
        if self.refusing {
            if let Some(line) = self.warning(bytes, used) {
                eprintln!("{line}");
            }
            return None;
        }
        Some(self.charge(bytes))
    }

    /// Counts `bytes` whether they fit or not.
    pub fn charge(&mut self, bytes: u64) -> Charge {
        let hour = self.roll();
        let written = self.ledger.hours.entry(hour).or_default();
        *written = written.saturating_add(bytes);
        self.save();
        Charge { hour, bytes }
    }

    /// Gives back what of `charge` was not among the `written` bytes.
    pub fn refund(&mut self, charge: Charge, written: u64) {
        let unwritten = charge.bytes.saturating_sub(written);
        if unwritten > 0
            && let Some(bytes) = self.ledger.hours.get_mut(&charge.hour)
        {
            *bytes = bytes.saturating_sub(unwritten);
            self.save();
        }
    }

    /// Forgets the hours that left the window and returns the current one.
    /// Hours still to come (the clock was set back) count as the current
    /// one: they neither vanish nor hold the budget for longer than a day.
    fn roll(&mut self) -> u64 {
        let hour = (self.clock)() / HOUR;
        let hours = &mut self.ledger.hours;
        hours.retain(|h, _| h.saturating_add(WINDOW_HOURS) >= hour);
        let ahead = hours.split_off(&(hour + 1));
        if !ahead.is_empty() {
            let bytes = hours.entry(hour).or_default();
            *bytes = ahead.values().fold(*bytes, |sum, b| sum.saturating_add(*b));
            self.save();
        }
        hour
    }

    /// The log line for a refused write of `bytes`, at most one in
    /// [`WARN_EVERY`].
    fn warning(&mut self, bytes: u64, used: u64) -> Option<String> {
        let now = (self.clock)();
        if self.warned_at.is_some_and(|at| (at..at + WARN_EVERY).contains(&now)) {
            return None;
        }
        self.warned_at = Some(now);
        Some(format!(
            "session cache: not writing {:.1} GB to disk, {:.1} of {:.1} GB of daily writes \
             are used (--disk-cache-daily-writes); evicted sessions that do not fit are \
             dropped (logged at most once an hour)",
            bytes as f64 / 1e9,
            used as f64 / 1e9,
            self.limit as f64 / 1e9,
        ))
    }

    /// Saves the ledger. A failure costs only the count's life across a
    /// restart and is logged once.
    fn save(&mut self) {
        if let Err(error) = self.ledger.save(&self.path)
            && !std::mem::replace(&mut self.save_failed, true)
        {
            eprintln!(
                "session cache: could not save {}, daily writes are counted in memory: {error:#}",
                self.path.display()
            );
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/serve/write_budget.rs"]
mod tests;
