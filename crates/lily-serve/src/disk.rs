//! The on-disk session tier: evicted sessions are written to files and read
//! back when a later prompt shares their prefix, so a long conversation that
//! fell out of GPU memory resumes in the time it takes to read a few
//! gigabytes instead of the minute it takes to recompute them.
//!
//! One directory per session under `<root>/<format>/`: `meta.json` (tokens,
//! checkpoint positions, sizes, last use), `prefix.bin` (the per-token caches
//! for every token, as the model's `write_prefix` lays them out) and one
//! `ckpt-<pos>.bin` per resumable position (the model's snapshot layout, the
//! live end included). Entries are evicted least-recently-used under a byte
//! budget and expire after a maximum age since their last use (so a quiet
//! machine does not keep 100 GB of stale sessions); the index is rebuilt from
//! the meta files at startup, so the tier survives restarts. Entries whose
//! format tag differs are left alone (they belong to another model or layout)
//! but never read.
//!
//! A **durable** entry is a materialised prefix boundary rather than an
//! evicted session (see the session module). It is written the same way,
//! with the boundary as its live end, and differs only in lifecycle: a hit
//! never consumes it, and at most [`DURABLE_MAX_ENTRIES`] exist at a time,
//! the least recently used going first, because every shared prefix an agent
//! client ever sent is a candidate and only the ones still being hit matter.
//! Otherwise it ages and trims like any entry, which is what retires a
//! preamble once the client's prompt has changed.
//!
//! Every entry's meta file carries the session's lineage id
//! ([`Lineage`], docs/dashboard.md § 4.2), so a session written out and read
//! back is the same lineage to the dashboard. Meta files written before the
//! id existed load without one.
//!
//! The tier may be given a budget of bytes to write in 24 hours
//! ([`WriteBudget`]). An entry that does not fit it is not written at all.
//!
//! The entries are the conversations' tokens and state, so the tier is this
//! account's alone: its directories are created `0700` and its files
//! `0600` whatever the umask, and at open what an earlier lily left under
//! the root with a looser mode (the directory of every format, its entries
//! and their files) is made `0700` and `0600` ([`tighten_tier`]).

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::fd::AsRawFd as _;
use std::os::unix::fs::{
    DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};

use super::session::{CachedImage, Lineage};
use super::write_budget::{Charge, Clock, WriteBudget};

/// Fine-grained prefix checkpoint block size in tokens (oMLX #6913): 64-token
/// alignment bounds wasted re-prefill after re-tokenization drift without
/// bloating RAM or breaking compatibility with existing disk entries.
pub const PREFIX_BLOCK_TOKENS: usize = 64;

/// Free space to leave on the volume after a write.
pub(crate) const FREE_SPACE_MARGIN: u64 = 8 << 30;
const META: &str = "meta.json";
/// What [`DiskStore::write_meta`] writes before it takes [`META`]'s place.
const META_NEW: &str = "meta.json.new";
const PREFIX: &str = "prefix.bin";
/// Most durable prefix entries kept at a time; the least recently used goes
/// when one more is stored. Sixteen covers a handful of agent clients and
/// projects each with a preamble or two, while keeping what a run of
/// nondeterministic prompts could pile up bounded.
pub const DURABLE_MAX_ENTRIES: usize = 16;

#[derive(Serialize, Deserialize, Clone)]
struct Meta {
    format: String,
    tokens: Vec<u32>,
    /// Ascending positions with a checkpoint file; always includes `tokens.len()`.
    checkpoints: Vec<usize>,
    bytes: u64,
    /// Seconds since the epoch of the last store or hit.
    last_used: u64,
    cache_key: Option<String>,
    /// A materialised prefix boundary rather than an evicted session. Meta
    /// files written before the field existed load as `false`; the format
    /// tag stays, since the cache bytes are laid out the same.
    #[serde(default)]
    durable: bool,
    /// The images among `tokens` (position, length, grid, pixel digest),
    /// which a lookup matches alongside the tokens. Meta files written
    /// before the field existed load as text-only lineages, which is what
    /// they are; the cache bytes are the same, so the format tag stays.
    #[serde(default)]
    images: Vec<CachedImage>,
    /// The session's lineage. Meta files written before the field existed
    /// load without one: the dashboard shows such an entry with no id and
    /// no history.
    #[serde(default)]
    lineage: Option<Lineage>,
    /// Optional prefix block granularity recorded with this entry (for example
    /// [`PREFIX_BLOCK_TOKENS`]). Older meta files deserialize as `None`.
    #[serde(default)]
    block_tokens: Option<usize>,
    /// Optional assistant-turn boundary positions within `tokens` (ascending).
    /// Older meta files deserialize as empty.
    #[serde(default)]
    turn_boundaries: Vec<usize>,
}

/// One persisted session (its token list stays in memory for prefix matching).
pub struct DiskEntry {
    pub id: String,
    pub tokens: Vec<u32>,
    pub checkpoints: Vec<usize>,
    pub bytes: u64,
    pub last_used: u64,
    pub cache_key: Option<String>,
    /// Whether this is a durable prefix entry (never consumed by a hit).
    pub durable: bool,
    /// The images among `tokens`, matched alongside them on lookup.
    pub images: Vec<CachedImage>,
    /// The session's lineage; `None` for an entry written before lineage ids.
    pub lineage: Option<Lineage>,
    /// Prefix block granularity used when checkpointing this entry, if any.
    pub block_tokens: Option<usize>,
    /// Recorded assistant-turn boundaries within `tokens`, if available.
    pub turn_boundaries: Vec<usize>,
}

/// What a store describes about the entry it writes.
#[derive(Clone, Copy)]
pub struct NewEntry<'a> {
    pub tokens: &'a [u32],
    pub images: &'a [CachedImage],
    pub cache_key: Option<&'a str>,
    /// Positions with a checkpoint file; must include `tokens.len()`.
    pub checkpoints: &'a [usize],
    pub durable: bool,
    pub lineage: Option<Lineage>,
}

impl NewEntry<'_> {
    fn check(&self) -> Result<()> {
        ensure!(!self.tokens.is_empty(), "empty session");
        ensure!(
            self.checkpoints.contains(&self.tokens.len()),
            "the live end must be a checkpoint"
        );
        ensure!(
            self.images.iter().all(|i| i.end() <= self.tokens.len()),
            "an image span extends past the session's tokens"
        );
        Ok(())
    }
}

/// An entry's directory, picked by [`DiskStore::reserve`] and not yet indexed.
pub struct Reserved {
    id: String,
    path: PathBuf,
    /// What the daily write budget counted for it (`None`: no budget).
    charge: Option<Charge>,
}

impl Reserved {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Creates `path` and its missing parents `0700`.
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    fs::DirBuilder::new().recursive(true).mode(0o700).create(path)
}

/// What [`tighten`] is asked to make private.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A directory, to be `0700`.
    Dir,
    /// A regular file, to be `0600`.
    File,
}

/// Makes the existing `path` private (`0700` for a directory, `0600` for a
/// regular file) when it is this account's and its group or others have
/// any access (a tier written before it was private). The path itself is
/// opened, no link followed, and judged and changed through that
/// descriptor. Anything else (a link, something of another account, a
/// refused change) is left as it is, with a line in the log unless
/// `quiet`: the tier still opens. Returns whether `path` is now this
/// account's own and private, so the caller knows what it may descend into.
fn tighten(path: &Path, kind: Kind, quiet: bool) -> bool {
    let (flags, private) = match kind {
        Kind::Dir => (libc::O_DIRECTORY, 0o700),
        // Without waiting, should the name be a FIFO by the time it opens.
        Kind::File => (libc::O_NONBLOCK, 0o600),
    };
    let opened = OpenOptions::new()
        .read(true)
        .custom_flags(flags | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .and_then(|handle| handle.metadata().map(|meta| (handle, meta)));
    let (handle, meta) = match opened {
        Ok(opened) => opened,
        Err(error) => {
            if !quiet {
                eprintln!(
                    "session cache: {} could not be opened as a {} of its own (a \
                     link?), its mode is left as it is: {error}",
                    path.display(),
                    if kind == Kind::Dir { "directory" } else { "file" },
                );
            }
            return false;
        }
    };
    let is_kind = match kind {
        Kind::Dir => meta.is_dir(),
        Kind::File => meta.is_file(),
    };
    // SAFETY: getuid cannot fail.
    let uid = unsafe { libc::getuid() };
    if !is_kind || meta.uid() != uid {
        if !quiet && meta.mode() & 0o077 != 0 {
            eprintln!(
                "session cache: {} belongs to uid {} and its mode {:o} is left as it is",
                path.display(),
                meta.uid(),
                meta.mode() & 0o7777
            );
        }
        return false;
    }
    if meta.mode() & 0o077 == 0 {
        return true;
    }
    match handle.set_permissions(fs::Permissions::from_mode(private)) {
        Ok(()) => true,
        Err(error) => {
            eprintln!(
                "session cache: could not make {} private: {error}",
                path.display()
            );
            false
        }
    }
}

/// The names in the directory `dir` whose own type (a link is a link) is
/// `kind`; empty when it cannot be listed.
fn children(dir: &Path, kind: Kind) -> Vec<PathBuf> {
    let Ok(listing) = fs::read_dir(dir) else { return Vec::new() };
    listing
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let file_type = entry.file_type().ok()?;
            let wanted = match kind {
                Kind::Dir => file_type.is_dir(),
                Kind::File => file_type.is_file(),
            };
            wanted.then(|| entry.path())
        })
        .collect()
}

/// Whether the directory `dir` is an entry of the tier: it holds a meta
/// file and a prefix file of its own.
fn is_entry(dir: &Path) -> bool {
    [META, PREFIX].iter().all(|name| {
        fs::symlink_metadata(dir.join(name)).is_ok_and(|meta| meta.is_file())
    })
}

/// Makes the tier under `root` private at open: `current`, the directory
/// of the format being opened, and every other format's directory that an
/// earlier lily (or this one, for another checkpoint) filled, each with
/// its entries and their files ([`tighten`]). The other formats' entries
/// are never read here, but they hold conversations all the same and
/// outlive the upgrade until their own format is opened again.
///
/// `root` is whatever `--disk-cache-dir` names and may hold other things,
/// so only what is recognisably the tier's is touched: a directory counts
/// as another format's when it holds at least one entry ([`is_entry`]),
/// and beside `current` nothing but such directories, their entries and
/// the regular files directly in an entry is changed. No link is followed
/// and nothing of another account is entered.
fn tighten_tier(root: &Path, current: &Path) {
    let entries_of = |format_dir: &Path| {
        children(format_dir, Kind::Dir).into_iter().filter(|dir| is_entry(dir))
    };
    // Called for a format's directory that is private by now, so only this
    // account can change what the names in it refer to.
    let tighten_entries = |format_dir: &Path| {
        for entry in entries_of(format_dir) {
            if !tighten(&entry, Kind::Dir, false) {
                continue;
            }
            for file in children(&entry, Kind::File) {
                tighten(&file, Kind::File, false);
            }
        }
    };
    if tighten(current, Kind::Dir, false) {
        tighten_entries(current);
    }
    for format_dir in children(root, Kind::Dir) {
        // A directory without entries is not the tier's (or holds nothing
        // to protect); one that cannot be listed says nothing either way.
        if format_dir != current
            && entries_of(&format_dir).next().is_some()
            && tighten(&format_dir, Kind::Dir, true)
        {
            tighten_entries(&format_dir);
        }
    }
}

/// Creates (or truncates) the file at `path`, `0600` when it is new.
fn create_private_file(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)
}

/// [`fs::write`] through [`create_private_file`].
pub(crate) fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    create_private_file(path)?.write_all(bytes)
}

/// Writes an entry's files into `path` (created): `prefix.bin` from `prefix`
/// and one `ckpt-<pos>.bin` per position of `checkpoints` from `checkpoint`.
/// Returns the bytes written. Touches no index, so it may run on any thread;
/// [`DiskStore::commit`] indexes the result.
pub fn write_files(
    path: &Path,
    checkpoints: &[usize],
    prefix: &mut dyn FnMut(&mut dyn Write) -> Result<()>,
    checkpoint: &mut dyn FnMut(usize, &mut dyn Write) -> Result<()>,
) -> Result<u64> {
    create_private_dir(path)?;
    let mut bytes = 0u64;
    {
        let mut w =
            BufWriter::with_capacity(8 << 20, create_private_file(&path.join(PREFIX))?);
        prefix(&mut w)?;
        w.flush()?;
        bytes += w.get_ref().metadata()?.len();
    }
    let mut positions: Vec<usize> = checkpoints.to_vec();
    positions.sort_unstable();
    positions.dedup();
    for &pos in &positions {
        let mut w = BufWriter::with_capacity(
            8 << 20,
            create_private_file(&path.join(format!("ckpt-{pos}.bin")))?,
        );
        checkpoint(pos, &mut w)?;
        w.flush()?;
        bytes += w.get_ref().metadata()?.len();
    }
    Ok(bytes)
}

/// Counts the bytes written to it and drops them.
struct Count(u64);

impl Write for Count {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 += bytes.len() as u64;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Bytes of the files directly in `dir`.
fn dir_bytes(dir: &Path) -> u64 {
    children(dir, Kind::File)
        .iter()
        .filter_map(|file| fs::metadata(file).ok())
        .map(|meta| meta.len())
        .sum()
}

pub struct DiskStore {
    dir: PathBuf,
    format: String,
    budget: u64,
    /// Seconds an entry may go unused before it is deleted (0: never); read
    /// at each expiry pass, so a runtime change applies at the next one.
    max_age: Arc<AtomicU64>,
    /// No expiry pass runs until it opens (`None`: always open).
    gate: Option<ExpiryGate>,
    entries: Vec<DiskEntry>,
    next_id: u64,
    /// Free bytes of the volume ([`available_bytes`]; tests put their own).
    available: fn(&Path) -> Option<u64>,
    /// Deleting entries gave the volume little back the last time it was
    /// short of space (a snapshot holds their files): no more go for it
    /// until the volume has the room again.
    deletes_in_vain: bool,
    /// The bytes that may be written in 24 hours (`None`: any number).
    daily_writes: Option<WriteBudget>,
}

/// When the disk tier may start expiring entries: once the runtime
/// settings are settled (the recorder's first open attempt applied the
/// database's `disk_cache_ttl`, or there is none), or at `deadline` at the
/// latest, so the flag's TTL never deletes what the stored one keeps.
#[derive(Debug, Clone)]
pub struct ExpiryGate {
    settled: Arc<AtomicBool>,
    deadline: Instant,
}

impl ExpiryGate {
    pub fn new(settled: Arc<AtomicBool>, deadline: Instant) -> Self {
        Self { settled, deadline }
    }

    pub fn is_open(&self) -> bool {
        self.settled.load(Ordering::Acquire) || Instant::now() >= self.deadline
    }
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Sanitizes a format tag into a directory name.
fn dir_name(format: &str) -> String {
    format
        .chars()
        .map(
            |c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' },
        )
        .collect()
}

impl DiskStore {
    /// Opens (creating) the tier for `format` under `root` with `budget`
    /// bytes and a `max_age` in seconds (0 for none), indexing the entries
    /// already there, expiring the stale ones and trimming to budget.
    pub fn open(root: &Path, format: &str, budget: u64, max_age: u64) -> Result<Self> {
        let mut store =
            Self::index(root, format, budget, Arc::new(AtomicU64::new(max_age)))?;
        store.expire();
        store.trim(0);
        Ok(store)
    }

    /// [`Self::open`] reading the maximum age from `max_age` (the runtime
    /// settings' handle) and expiring nothing, at the open or later, until
    /// `gate` opens.
    pub fn open_gated(
        root: &Path,
        format: &str,
        budget: u64,
        max_age: Arc<AtomicU64>,
        gate: ExpiryGate,
    ) -> Result<Self> {
        let mut store = Self::index(root, format, budget, max_age)?;
        store.gate = Some(gate);
        store.expire();
        store.trim(0);
        Ok(store)
    }

    /// The entries already under `root` for `format`.
    fn index(
        root: &Path,
        format: &str,
        budget: u64,
        max_age: Arc<AtomicU64>,
    ) -> Result<Self> {
        let dir = root.join(dir_name(format));
        create_private_dir(&dir)
            .with_context(|| format!("creating {}", dir.display()))?;
        tighten_tier(root, &dir);
        let mut entries = Vec::new();
        let mut next_id = 1u64;
        for entry in
            fs::read_dir(&dir).with_context(|| format!("listing {}", dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let id = entry.file_name().to_string_lossy().into_owned();
            match Self::load_meta(&path, format) {
                Ok(meta) => {
                    if let Some(n) =
                        id.strip_prefix("s").and_then(|n| n.parse::<u64>().ok())
                    {
                        next_id = next_id.max(n + 1);
                    }
                    entries.push(DiskEntry {
                        id,
                        tokens: meta.tokens,
                        checkpoints: meta.checkpoints,
                        bytes: meta.bytes,
                        last_used: meta.last_used,
                        cache_key: meta.cache_key,
                        durable: meta.durable,
                        images: meta.images,
                        lineage: meta.lineage,
                        block_tokens: meta.block_tokens,
                        turn_boundaries: meta.turn_boundaries,
                    });
                }
                Err(error) => {
                    eprintln!("session cache: dropping {}: {error:#}", path.display());
                    let _ = fs::remove_dir_all(&path);
                }
            }
        }
        Ok(Self {
            dir,
            format: format.to_owned(),
            budget,
            max_age,
            gate: None,
            entries,
            next_id,
            available: available_bytes,
            deletes_in_vain: false,
            daily_writes: None,
        })
    }

    /// Writes at most `bytes` in any 24 hours, over all formats under the
    /// tier's root (0: no limit, and no ledger is kept).
    pub fn with_daily_writes(self, bytes: u64) -> Self {
        self.with_daily_writes_at(bytes, Box::new(now_secs))
    }

    /// [`Self::with_daily_writes`] on `clock`.
    pub(crate) fn with_daily_writes_at(mut self, bytes: u64, clock: Clock) -> Self {
        let root = self.dir.parent().unwrap_or(&self.dir);
        self.daily_writes = (bytes > 0).then(|| WriteBudget::open(root, bytes, clock));
        self
    }

    /// The daily write budget and what of it is used, when there is one.
    pub fn daily_writes(&mut self) -> Option<(u64, u64)> {
        self.daily_writes.as_mut().map(|budget| (budget.limit(), budget.used()))
    }

    /// Whether the daily write budget refused the last entry (and logged it
    /// as often as it should be).
    pub fn over_daily_writes(&self) -> bool {
        self.daily_writes.as_ref().is_some_and(WriteBudget::refusing)
    }

    /// Deletes entries unused for longer than the maximum age. Called on
    /// open, on every store and before every lookup, so the tier shrinks on
    /// its own even when nothing new is written.
    pub fn expire(&mut self) {
        let max_age = self.max_age_secs();
        if max_age == 0 || self.gate.as_ref().is_some_and(|g| !g.is_open()) {
            return;
        }
        let now = now_secs();
        let stale: Vec<String> = self
            .entries
            .iter()
            .filter(|e| now.saturating_sub(e.last_used) > max_age)
            .map(|e| e.id.clone())
            .collect();
        let why = format!("unused for more than {:.1} days", max_age as f64 / 86_400.0);
        for id in stale {
            if let Some(entry) = self.entries.iter().find(|e| e.id == id) {
                eprintln!("{}", eviction_line(entry, &why));
            }
            self.remove(&id);
        }
    }

    pub fn max_age_secs(&self) -> u64 {
        self.max_age.load(Ordering::Acquire)
    }

    /// Reads the maximum age from `max_age` from now on (the runtime
    /// settings' handle) instead of the value it was opened with. Tests only:
    /// the server opens the tier with the handle ([`Self::open_gated`]).
    #[cfg(test)]
    pub fn with_max_age(mut self, max_age: Arc<AtomicU64>) -> Self {
        self.max_age = max_age;
        self
    }

    /// Replaces the volume free-space probe; tests only.
    #[cfg(test)]
    pub(crate) fn with_available(
        mut self,
        available: fn(&Path) -> Option<u64>,
    ) -> Self {
        self.available = available;
        self
    }

    /// Whether an expiry pass would run now (see [`ExpiryGate`]); tests only.
    #[cfg(test)]
    pub fn expiring(&self) -> bool {
        self.gate.as_ref().is_none_or(ExpiryGate::is_open)
    }

    fn load_meta(path: &Path, format: &str) -> Result<Meta> {
        let meta: Meta = serde_json::from_slice(&fs::read(path.join(META))?)
            .context("parsing meta.json")?;
        ensure!(meta.format == format, "format {:?} != {format:?}", meta.format);
        ensure!(path.join(PREFIX).is_file(), "prefix.bin missing");
        ensure!(
            !meta.tokens.is_empty() && meta.checkpoints.contains(&meta.tokens.len()),
            "no live-end checkpoint"
        );
        for &pos in &meta.checkpoints {
            ensure!(
                path.join(format!("ckpt-{pos}.bin")).is_file(),
                "ckpt-{pos}.bin missing"
            );
        }
        Ok(meta)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget
    }

    pub fn used_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[DiskEntry] {
        &self.entries
    }

    /// The largest lineage id of any entry, for a counter that must never
    /// hand out one of them again.
    pub fn max_lineage(&self) -> Option<u64> {
        self.entries.iter().filter_map(|e| e.lineage.map(|l| l.id)).max()
    }

    /// Durable prefix entries currently held (at most [`DURABLE_MAX_ENTRIES`]).
    pub fn durable_len(&self) -> usize {
        self.entries.iter().filter(|e| e.durable).count()
    }

    /// Writes a session: `prefix` streams the per-token caches for all of
    /// `tokens`, `checkpoint(pos, w)` streams the snapshot at each position in
    /// `checkpoints` (which must include `tokens.len()`), `images` are the
    /// spans among `tokens`, `lineage` the session's. Returns the new id, or
    /// `None` when the entry does not fit the budget, the volume or the daily
    /// writes.
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &mut self,
        tokens: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
        lineage: Option<Lineage>,
        checkpoints: &[usize],
        prefix: &mut dyn FnMut(&mut dyn Write) -> Result<()>,
        checkpoint: &mut dyn FnMut(usize, &mut dyn Write) -> Result<()>,
    ) -> Result<Option<String>> {
        let new = NewEntry {
            tokens,
            images,
            cache_key,
            checkpoints,
            durable: false,
            lineage,
        };
        self.store_with(&new, prefix, checkpoint)
    }

    /// [`Self::store`] for a durable prefix entry: `tokens` is the shared
    /// prefix and its length the one checkpoint. Storing the entry that takes
    /// the count past [`DURABLE_MAX_ENTRIES`] deletes the least recently used
    /// durable entry; evicted sessions are never touched for it. A durable
    /// entry is a lineage of its own (`lineage`), whatever it was cut from.
    #[allow(clippy::too_many_arguments)]
    pub fn store_durable(
        &mut self,
        tokens: &[u32],
        images: &[CachedImage],
        cache_key: Option<&str>,
        lineage: Option<Lineage>,
        checkpoints: &[usize],
        prefix: &mut dyn FnMut(&mut dyn Write) -> Result<()>,
        checkpoint: &mut dyn FnMut(usize, &mut dyn Write) -> Result<()>,
    ) -> Result<Option<String>> {
        let new =
            NewEntry { tokens, images, cache_key, checkpoints, durable: true, lineage };
        self.store_with(&new, prefix, checkpoint)
    }

    fn store_with(
        &mut self,
        new: &NewEntry<'_>,
        prefix: &mut dyn FnMut(&mut dyn Write) -> Result<()>,
        checkpoint: &mut dyn FnMut(usize, &mut dyn Write) -> Result<()>,
    ) -> Result<Option<String>> {
        new.check()?;
        let mut bytes = Count(0);
        if self.daily_writes.is_some() {
            // A dry run: the layouts are ranges of memory, nothing is copied.
            prefix(&mut bytes)?;
            for &pos in new.checkpoints {
                checkpoint(pos, &mut bytes)?;
            }
        }
        let Some(reserved) = self.reserve(bytes.0) else { return Ok(None) };
        match write_files(&reserved.path, new.checkpoints, prefix, checkpoint) {
            Ok(bytes) => self.commit(reserved, new, bytes),
            Err(error) => {
                self.abandon(reserved);
                Err(error)
            }
        }
    }

    /// Picks the directory of the next entry (after expiring stale ones), for
    /// a caller that writes `bytes` into it with [`write_files`], possibly on
    /// another thread, and then hands it to [`Self::commit`] or
    /// [`Self::abandon`]. `None` when the daily write budget has no room for
    /// them: nothing may be written then.
    /// Until the commit the entry is not in the index, so nothing can read a
    /// partly written one; a directory left behind by a crash has no meta
    /// file and is dropped at the next open.
    pub fn reserve(&mut self, bytes: u64) -> Option<Reserved> {
        self.expire();
        let charge = match &mut self.daily_writes {
            Some(budget) => Some(budget.admit(bytes)?),
            None => None,
        };
        let id = format!("s{}", self.next_id);
        self.next_id += 1;
        Some(Reserved { path: self.dir.join(&id), id, charge })
    }

    /// Deletes what was written for `reserved`. Only that much stays counted
    /// as written today.
    pub fn abandon(&mut self, reserved: Reserved) {
        if let (Some(budget), Some(charge)) = (&mut self.daily_writes, reserved.charge)
        {
            budget.refund(charge, dir_bytes(&reserved.path));
        }
        let _ = fs::remove_dir_all(&reserved.path);
    }

    /// Indexes the files [`write_files`] wrote for `reserved` (`bytes` of
    /// them) as the entry `new` describes: refused (`None`, files deleted)
    /// when it exceeds the whole budget or the volume stays short of space
    /// ([`Self::make_room`]), otherwise room is made by least-recently-used
    /// eviction (the durable cap first for a durable entry) and the meta file
    /// written last.
    pub fn commit(
        &mut self,
        reserved: Reserved,
        new: &NewEntry<'_>,
        bytes: u64,
    ) -> Result<Option<String>> {
        self.commit_with(reserved, new, bytes, true)
    }

    /// Like [`Self::commit`], for a speculative write ahead: when the volume
    /// is short of [`FREE_SPACE_MARGIN`], refuses the entry (`None`, files
    /// deleted) without evicting existing entries or flushing btrfs.
    pub fn commit_if_space(
        &mut self,
        reserved: Reserved,
        new: &NewEntry<'_>,
        bytes: u64,
    ) -> Result<Option<String>> {
        self.commit_with(reserved, new, bytes, false)
    }

    fn commit_with(
        &mut self,
        reserved: Reserved,
        new: &NewEntry<'_>,
        bytes: u64,
        evict_for_space: bool,
    ) -> Result<Option<String>> {
        match self.index_entry(&reserved, new, bytes, evict_for_space) {
            Ok(Some(entry)) => {
                self.entries.push(entry);
                // The cap first, so the new entry (the most recent) is what
                // stays when the budget trim below has to choose.
                if new.durable {
                    self.trim_durable();
                }
                self.trim(0);
                Ok(Some(reserved.id))
            }
            Ok(None) => {
                self.abandon(reserved);
                Ok(None)
            }
            Err(error) => {
                self.abandon(reserved);
                Err(error)
            }
        }
    }

    fn index_entry(
        &mut self,
        reserved: &Reserved,
        new: &NewEntry<'_>,
        bytes: u64,
        evict_for_space: bool,
    ) -> Result<Option<DiskEntry>> {
        new.check()?;
        let NewEntry { tokens, images, cache_key, checkpoints, durable, lineage } =
            *new;
        if bytes > self.budget {
            return Ok(None);
        }
        // In the budget and on the volume.
        if !self.make_room(bytes, evict_for_space) {
            return Ok(None);
        }
        let mut positions: Vec<usize> = checkpoints.to_vec();
        positions.sort_unstable();
        positions.dedup();
        let meta = Meta {
            format: self.format.clone(),
            tokens: tokens.to_vec(),
            checkpoints: positions.clone(),
            bytes,
            last_used: now_secs(),
            cache_key: cache_key.map(str::to_owned),
            durable,
            images: images.to_vec(),
            lineage,
            block_tokens: Some(PREFIX_BLOCK_TOKENS),
            turn_boundaries: Vec::new(),
        };
        self.write_meta(&reserved.path, &serde_json::to_vec(&meta)?)?;
        Ok(Some(DiskEntry {
            id: reserved.id.clone(),
            tokens: meta.tokens,
            checkpoints: positions,
            bytes,
            last_used: meta.last_used,
            cache_key: meta.cache_key,
            durable,
            images: meta.images,
            lineage,
            block_tokens: meta.block_tokens,
            turn_boundaries: meta.turn_boundaries,
        }))
    }

    /// Writes the meta file of the entry in `path`. It is put in place by a
    /// rename, never rewritten: a crash or a full volume half way through
    /// would leave a meta file that does not parse, and the next start drops
    /// such an entry with its whole session.
    fn write_meta(&mut self, path: &Path, json: &[u8]) -> std::io::Result<()> {
        if let Some(budget) = &mut self.daily_writes {
            budget.charge(json.len() as u64);
        }
        let new = path.join(META_NEW);
        let written =
            write_private(&new, json).and_then(|()| fs::rename(&new, path.join(META)));
        if written.is_err() {
            let _ = fs::remove_file(&new);
        }
        written
    }

    /// Whether `id` is (still) indexed: the budget and the age limit delete
    /// entries on their own.
    pub fn contains(&self, id: &str) -> bool {
        self.entries.iter().any(|e| e.id == id)
    }

    /// Opens the per-token cache file of `id` for reading.
    pub fn open_prefix(&self, id: &str) -> Result<Box<dyn Read>> {
        let path = self.dir.join(id).join(PREFIX);
        Ok(Box::new(BufReader::with_capacity(
            8 << 20,
            File::open(&path).with_context(|| format!("opening {}", path.display()))?,
        )))
    }

    /// Opens the checkpoint at `pos` of `id` for reading.
    pub fn open_checkpoint(&self, id: &str, pos: usize) -> Result<Box<dyn Read>> {
        let path = self.dir.join(id).join(format!("ckpt-{pos}.bin"));
        Ok(Box::new(BufReader::with_capacity(
            8 << 20,
            File::open(&path).with_context(|| format!("opening {}", path.display()))?,
        )))
    }

    /// Opens what a restore of `id` at `pos` reads: the per-token cache file
    /// and the checkpoint. The entry counts as just used from here (in
    /// memory only), but nothing pins it: the files stay readable while they
    /// are open, also when the tier deletes the entry meanwhile.
    pub(super) fn open_restore(
        &mut self,
        id: &str,
        pos: usize,
    ) -> Result<(File, File)> {
        let dir = self.dir.join(id);
        let open = |name: &str| {
            let path = dir.join(name);
            File::open(&path).with_context(|| format!("opening {}", path.display()))
        };
        let files = (open(PREFIX)?, open(&format!("ckpt-{pos}.bin"))?);
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            entry.last_used = now_secs();
        }
        Ok(files)
    }

    /// Marks `id` as just used (in memory and in its meta file).
    pub fn touch(&mut self, id: &str) {
        let now = now_secs();
        let dir = self.dir.clone();
        let format = self.format.clone();
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            entry.last_used = now;
            let meta = Meta {
                format,
                tokens: entry.tokens.clone(),
                checkpoints: entry.checkpoints.clone(),
                bytes: entry.bytes,
                last_used: now,
                cache_key: entry.cache_key.clone(),
                durable: entry.durable,
                images: entry.images.clone(),
                lineage: entry.lineage,
                block_tokens: entry.block_tokens,
                turn_boundaries: entry.turn_boundaries.clone(),
            };
            if let Ok(json) = serde_json::to_vec(&meta) {
                let _ = self.write_meta(&dir.join(id), &json);
            }
        }
    }

    /// Deletes least-recently-used durable entries until at most
    /// [`DURABLE_MAX_ENTRIES`] remain. Evicted sessions are not candidates.
    fn trim_durable(&mut self) {
        while self.durable_len() > DURABLE_MAX_ENTRIES {
            let Some(victim) = self
                .entries
                .iter()
                .filter(|e| e.durable)
                .min_by_key(|e| e.last_used)
                .map(|e| e.id.clone())
            else {
                break;
            };
            if let Some(entry) = self.entries.iter().find(|e| e.id == victim) {
                eprintln!("{}", eviction_line(entry, "over the durable entry limit"));
            }
            self.remove(&victim);
        }
    }

    /// Deletes `id`.
    pub fn remove(&mut self, id: &str) {
        if let Some(i) = self.entries.iter().position(|e| e.id == id) {
            self.entries.swap_remove(i);
            let _ = fs::remove_dir_all(self.dir.join(id));
        }
    }

    /// Deletes least-recently-used entries until `extra` more bytes fit the
    /// budget and the volume has [`FREE_SPACE_MARGIN`] free. When
    /// `evict_for_space` is false (a speculative write ahead), a short volume
    /// refuses the entry without deleting existing copies or flushing btrfs.
    /// Otherwise false when the volume stays short: the whole tier holds less
    /// than is missing (nothing is deleted then), or what was deleted did not
    /// free enough.
    fn make_room(&mut self, extra: u64, evict_for_space: bool) -> bool {
        let missing = self.missing_space();
        if missing == 0 {
            self.deletes_in_vain = false;
            self.trim(extra);
            return true;
        }
        let used = self.used_bytes();
        if evict_for_space && missing <= used && !self.deletes_in_vain {
            let target = self.budget.saturating_sub(extra).min(used - missing);
            self.evict_to(target, "to leave free space on the volume");
            sync_btrfs(&self.dir);
            let left = self.missing_space();
            if left == 0 {
                return true;
            }
            self.deletes_in_vain = left > missing / 2;
        }
        eprintln!(
            "session cache: the volume is short of free space, not keeping the {}",
            if evict_for_space { "evicted session" } else { "write ahead" }
        );
        false
    }

    /// Bytes the volume is short of [`FREE_SPACE_MARGIN`].
    fn missing_space(&self) -> u64 {
        (self.available)(&self.dir)
            .map_or(0, |avail| FREE_SPACE_MARGIN.saturating_sub(avail))
    }

    /// Deletes least-recently-used entries until `extra` more bytes fit.
    fn trim(&mut self, extra: u64) {
        self.evict_to(self.budget.saturating_sub(extra), "to make room");
    }

    /// Deletes least-recently-used entries until at most `target` bytes are
    /// left, logging `why`.
    fn evict_to(&mut self, target: u64, why: &str) {
        while !self.entries.is_empty() && self.used_bytes() > target {
            let Some(victim) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
            else {
                break;
            };
            let entry = self.entries.swap_remove(victim);
            eprintln!("{}", eviction_line(&entry, why));
            let _ = fs::remove_dir_all(self.dir.join(&entry.id));
        }
    }
}

/// The log line for an entry the disk tier deletes on its own (the maximum
/// age, the budget or the durable limit), so a later miss on that prefix can
/// be traced to it.
fn eviction_line(entry: &DiskEntry, why: &str) -> String {
    format!(
        "session cache: evicted {} ({} tokens{}, {:.1} GB) from disk {why}",
        entry.id,
        entry.tokens.len(),
        if entry.durable { ", durable" } else { "" },
        entry.bytes as f64 / 1e9,
    )
}

/// Commits the btrfs volume holding `dir`, which counts deleted files as
/// used until then, so that [`available_bytes`] is right. Other file systems
/// are left alone: the call flushes all of a volume.
fn sync_btrfs(dir: &Path) {
    let Ok(dir) = File::open(dir) else { return };
    let mut st = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: an open descriptor and an out-struct of the type the function
    // writes; it is read only after a successful call filled it.
    unsafe {
        if libc::fstatfs(dir.as_raw_fd(), st.as_mut_ptr()) == 0
            && st.assume_init().f_type == libc::BTRFS_SUPER_MAGIC
        {
            libc::syncfs(dir.as_raw_fd());
        }
    }
}

/// Bytes available to this user on the volume holding `path`.
fn available_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut st = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: a valid NUL-terminated path and an out-struct of the type the
    // function writes; it is read only after a successful call filled it.
    let rc = unsafe { libc::statvfs(c.as_ptr(), st.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: the call succeeded, so the struct is initialised.
    let st = unsafe { st.assume_init() };
    st.f_bavail.checked_mul(st.f_frsize)
}

#[cfg(test)]
#[path = "../tests/unit/serve/disk.rs"]
mod tests;
