//! The host side of the expert cache (`docs/low-ram-experts.md`): serves one
//! routed expert's nine weight regions (gate, up and down projections, each a
//! `{weight, scales, biases}` triple) straight from the checkpoint shards
//! with positioned reads, and decides which expert lives in which of a fixed
//! number of GPU slots. Nothing here touches Metal; the model wires the
//! slots, the slot tables and the round trip per MoE layer.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::gguf::{GgmlType, Gguf};
use crate::safetensors::{Checkpoint, SafetensorsDType};

/// Weight regions per safetensors expert: three projections times weight,
/// scales, biases.
pub const REGIONS: usize = 9;

/// Weight regions per GGUF expert: gate, up, and down block stacks.
pub const GGUF_REGIONS: usize = 3;

/// Tensor name suffixes of the three GGUF expert regions under `blk.{L}.`.
pub const GGUF_REGION_NAMES: [&str; GGUF_REGIONS] =
    ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

/// Tensor name suffixes of the nine regions under
/// `model.language_model.layers.{L}.mlp.experts.`, in region order.
pub const REGION_NAMES: [&str; REGIONS] = [
    "gate_proj.weight",
    "gate_proj.scales",
    "gate_proj.biases",
    "up_proj.weight",
    "up_proj.scales",
    "up_proj.biases",
    "down_proj.weight",
    "down_proj.scales",
    "down_proj.biases",
];

/// Tensor name prefix of the language model's decoder layers.
const LAYER_PREFIX: &str = "model.language_model.layers.";

/// One contiguous byte range of an expert inside a checkpoint shard.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Region {
    /// Index into [`ExpertStore::shard_path`].
    pub shard: usize,
    /// Absolute byte offset in the shard file.
    pub offset: u64,
    /// Bytes.
    pub len: usize,
}

/// Where one expert's nine regions live, in [`REGION_NAMES`] order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertSlice {
    pub regions: [Region; REGIONS],
}

/// One expert tensor's location: its shard, the start of the tensor data,
/// and the byte count of one expert's rows (expert `e` starts at
/// `start + e * per_expert`).
#[derive(Clone, Copy, Debug)]
struct TensorLoc {
    shard: usize,
    start: u64,
    per_expert: usize,
}

/// Serves individual expert slices of the routed experts from the checkpoint
/// on demand. Every shard holding expert tensors is opened once at
/// construction; reads are plain `pread`s into caller memory (typically a
/// shared-storage Metal buffer), never a mapping.
pub struct ExpertStore {
    shards: Vec<(PathBuf, File)>,
    /// `[layer][region]`.
    tensors: Vec<[TensorLoc; REGIONS]>,
    experts: usize,
    region_lens: [usize; REGIONS],
    /// Linux's stand-in for `F_NOCACHE` ([`ExpertStore::set_nocache`]):
    /// every read drops the pages it brought in.
    #[cfg(target_os = "linux")]
    nocache: std::sync::atomic::AtomicBool,
}

impl ExpertStore {
    /// Locates the expert tensors of every language-model layer (the MTP
    /// head's experts are not served) and checks their shapes against the
    /// config: `[E, I, h/8]` U32 codes and `[E, I, h/group]` BF16 scales and
    /// biases for gate and up, `[E, h, I/8]` and `[E, h, I/group]` for down.
    pub fn open_quantized(
        ckpt: &Checkpoint,
        layers: usize,
        e: usize,
        i: usize,
        h: usize,
        group: usize,
    ) -> Result<Self> {
        ensure!(group > 0, "expert quantization group must be nonzero");
        // Expected `[shape[1], shape[2]]` and dtype per region.
        let expected: [(usize, usize, SafetensorsDType); REGIONS] = [
            (i, h / 8, SafetensorsDType::U32),
            (i, h / group, SafetensorsDType::BF16),
            (i, h / group, SafetensorsDType::BF16),
            (i, h / 8, SafetensorsDType::U32),
            (i, h / group, SafetensorsDType::BF16),
            (i, h / group, SafetensorsDType::BF16),
            (h, i / 8, SafetensorsDType::U32),
            (h, i / group, SafetensorsDType::BF16),
            (h, i / group, SafetensorsDType::BF16),
        ];

        let mut shards: Vec<(PathBuf, File)> = Vec::new();
        let mut shard_index: HashMap<PathBuf, usize> = HashMap::new();
        let mut region_lens = [0usize; REGIONS];
        let mut tensors = Vec::with_capacity(layers);
        for layer in 0..layers {
            let mut locs = [TensorLoc { shard: 0, start: 0, per_expert: 0 }; REGIONS];
            for (r, suffix) in REGION_NAMES.iter().enumerate() {
                let name = format!("{LAYER_PREFIX}{layer}.mlp.experts.{suffix}");
                let meta = ckpt
                    .meta(&name)
                    .with_context(|| format!("tensor {name} not in checkpoint"))?;
                let (rows, cols, ref dtype) = expected[r];
                ensure!(
                    meta.shape.as_slice() == [e, rows, cols] && meta.dtype == *dtype,
                    "{name}: expected {:?} [{e}, {rows}, {cols}], got {:?} {:?}",
                    dtype,
                    meta.dtype,
                    meta.shape
                );
                let elem = meta
                    .dtype
                    .size()
                    .with_context(|| format!("{name}: unsupported dtype"))?;
                let per_expert = rows * cols * elem;
                ensure!(
                    meta.byte_len() == e * per_expert,
                    "{name}: {} bytes for {e} experts of {per_expert}",
                    meta.byte_len()
                );
                if layer == 0 {
                    region_lens[r] = per_expert;
                }
                ensure!(
                    region_lens[r] == per_expert,
                    "{name}: {per_expert} bytes per expert, layer 0 has {}",
                    region_lens[r]
                );
                let shard = match shard_index.get(meta.shard()) {
                    Some(&idx) => idx,
                    None => {
                        let file = File::open(meta.shard()).with_context(|| {
                            format!("opening {}", meta.shard().display())
                        })?;
                        shards.push((meta.shard().to_path_buf(), file));
                        let idx = shards.len() - 1;
                        shard_index.insert(meta.shard().to_path_buf(), idx);
                        idx
                    }
                };
                locs[r] = TensorLoc { shard, start: meta.start(), per_expert };
            }
            tensors.push(locs);
        }
        Ok(Self {
            shards,
            tensors,
            experts: e,
            region_lens,
            #[cfg(target_os = "linux")]
            nocache: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Language-model layers served.
    pub fn layers(&self) -> usize {
        self.tensors.len()
    }

    /// Routed experts per layer.
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Bytes of each of one expert's nine regions, the same for every layer
    /// and expert.
    pub fn region_lens(&self) -> [usize; REGIONS] {
        self.region_lens
    }

    /// Bytes of one whole expert slice.
    pub fn slice_bytes(&self) -> usize {
        self.region_lens.iter().sum()
    }

    /// Shard files opened by the store, addressed by [`Region::shard`].
    pub fn shard_path(&self, shard: usize) -> &Path {
        &self.shards[shard].0
    }

    /// Turns page-cache bypassing on (`on`) or off for every shard the store
    /// opened: `on` turns the kernel's read-ahead off (`POSIX_FADV_RANDOM`, so
    /// a read brings in only its own pages) and makes every read drop the pages
    /// of its range from the page cache right after it (`POSIX_FADV_DONTNEED`),
    /// so reads leave no pages behind and the next read of the same expert goes
    /// to the drive. Pages resident before are still served from memory; pages
    /// another process maps are not dropped. `off` restores normal read-ahead
    /// and stops the dropping. Set by `lily-ssd-probe` and by the diagnostic
    /// `LILY_EXPERT_NOCACHE=1`.
    pub fn set_nocache(&self, on: bool) -> Result<()> {
        use std::os::fd::AsRawFd as _;
        let advice = if on { libc::POSIX_FADV_RANDOM } else { libc::POSIX_FADV_NORMAL };
        for (path, file) in &self.shards {
            // SAFETY: advice on a descriptor the store owns; it returns the
            // error number instead of setting `errno`.
            let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, advice) };
            ensure!(
                rc == 0,
                "posix_fadvise on {}: {}",
                path.display(),
                std::io::Error::from_raw_os_error(rc)
            );
        }
        self.nocache.store(on, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Where the nine regions of `expert` in `layer` live.
    pub fn slice(&self, layer: usize, expert: usize) -> ExpertSlice {
        debug_assert!(layer < self.layers() && expert < self.experts);
        let locs = &self.tensors[layer];
        let regions = std::array::from_fn(|r| Region {
            shard: locs[r].shard,
            offset: locs[r].start + (expert * locs[r].per_expert) as u64,
            len: locs[r].per_expert,
        });
        ExpertSlice { regions }
    }

    /// Reads the nine regions of `expert` in `layer` into `dst`, one
    /// destination per region in [`REGION_NAMES`] order; each destination
    /// must be exactly its region's length. Positioned reads, no
    /// intermediate buffer.
    pub fn read_into(
        &self,
        layer: usize,
        expert: usize,
        dst: [&mut [u8]; REGIONS],
    ) -> Result<()> {
        ensure!(
            layer < self.layers() && expert < self.experts,
            "expert ({layer}, {expert}) outside {} x {}",
            self.layers(),
            self.experts
        );
        for (r, buf) in dst.into_iter().enumerate() {
            self.read_region(layer, expert, r, buf)?;
        }
        Ok(())
    }

    /// Reads region `r` (see [`REGION_NAMES`]) of expert (`layer`,
    /// `expert`) into `dst`, whose length must equal the region's.
    pub fn read_region(
        &self,
        layer: usize,
        expert: usize,
        r: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        ensure!(
            layer < self.layers() && expert < self.experts && r < REGIONS,
            "expert ({layer}, {expert}) region {r} outside {} x {} x {REGIONS}",
            self.layers(),
            self.experts
        );
        let region = self.slice(layer, expert).regions[r];
        ensure!(
            dst.len() == region.len,
            "destination for layer {layer} expert {expert} {} is {} bytes, region is {}",
            REGION_NAMES[r],
            dst.len(),
            region.len
        );
        let (path, file) = &self.shards[region.shard];
        file.read_exact_at(dst, region.offset).with_context(|| {
            format!(
                "reading layer {layer} expert {expert} {} from {}",
                REGION_NAMES[r],
                path.display()
            )
        })?;
        #[cfg(target_os = "linux")]
        if self.nocache.load(std::sync::atomic::Ordering::Relaxed) {
            use std::os::fd::AsRawFd as _;
            // SAFETY: advice on a descriptor the store owns. Best effort: a
            // page left behind only makes a later read faster.
            unsafe {
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    region.offset as libc::off_t,
                    region.len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        Ok(())
    }
}

/// Routing counts per (layer, expert), as `lily-experts` writes them (and
/// as the cache persists its live usage), from which the slot placement is
/// derived.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct UsageRanking {
    pub layers: usize,
    pub experts: usize,
    /// `counts[layer][expert]`.
    pub counts: Vec<Vec<u64>>,
}

impl UsageRanking {
    /// Reads a `lily-experts` JSON file and checks its dimensions.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let ranking: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        ranking.validate()?;
        Ok(ranking)
    }

    /// A ranking with no information: every count zero, so [`Self::ranked`]
    /// is layer-major, expert-minor order.
    pub fn uniform(layers: usize, experts: usize) -> Self {
        Self { layers, experts, counts: vec![vec![0; experts]; layers] }
    }

    /// Whether every slice carries the same count (no usage information, as
    /// produced by [`Self::uniform`]). Pinning arbitrary slots from a uniform
    /// ranking wastes slab capacity on unranked expert IDs; callers with a
    /// uniform prior should keep unpinned LRU slots instead.
    pub fn is_uniform(&self) -> bool {
        let mut iter = self.counts.iter().flatten().copied();
        let Some(first) = iter.next() else {
            return true;
        };
        iter.all(|c| c == first)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.counts.len() == self.layers
                && self.counts.iter().all(|row| row.len() == self.experts),
            "usage counts are not {} x {}",
            self.layers,
            self.experts
        );
        Ok(())
    }

    /// Writes the ranking as `lily-experts` JSON (`layers`, `experts`,
    /// `counts[layer][expert]`, plus a `source` note), atomically.
    pub fn save(&self, path: impl AsRef<Path>, source: &str) -> Result<()> {
        let path = path.as_ref();
        #[derive(Serialize)]
        struct Record<'a> {
            layers: usize,
            experts: usize,
            source: &'a str,
            counts: &'a [Vec<u64>],
        }
        let record = Record {
            layers: self.layers,
            experts: self.experts,
            source,
            counts: &self.counts,
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating {}", dir.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&record)?)
            .with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| {
            format!("renaming {} to {}", tmp.display(), path.display())
        })
    }

    /// Every (layer, expert) by count descending, ties by (layer, expert)
    /// ascending.
    pub fn ranked(&self) -> Vec<(usize, usize)> {
        let mut all: Vec<(u64, usize, usize)> = self
            .counts
            .iter()
            .enumerate()
            .flat_map(|(layer, row)| {
                row.iter().enumerate().map(move |(expert, &n)| (n, layer, expert))
            })
            .collect();
        all.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        all.into_iter().map(|(_, layer, expert)| (layer, expert)).collect()
    }
}

/// `(slot, evicted_expert)` pair returned when shrinking borrowed expert slots.
pub type EvictedSlot = (u32, Option<(usize, usize)>);

/// What [`SlotPolicy::lookup`] found for an expert.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lookup {
    /// The expert is resident in this slot.
    Hit(u32),
    /// The expert was assigned `slot`; the caller must read it in. `evicted`
    /// is the (layer, expert) the slot held before, if any.
    Miss { slot: u32, evicted: Option<(usize, usize)> },
    /// Every LRU slot was already used at this tick (or there are none), so
    /// no slot can be reassigned without breaking another expert routed in
    /// the same step. The caller must fail the step or grow the LRU region;
    /// the mirrors are unchanged.
    Full,
}

/// Placement of expert slices into `n_slots` GPU slots: the top of a usage
/// ranking is pinned into slots `0..pinned`, the rest form an LRU region
/// for cold experts, which prefill's sweep over every expert then cannot
/// evict from the pinned set. Host mirrors of the GPU slot tables live
/// here; the model uploads [`Self::slot_table`] after each change. Cloned
/// only by the host-side replay (`expert_replay`), which forks one state
/// into several policies.
#[derive(Clone)]
pub struct SlotPolicy {
    experts: usize,
    /// Permanent base capacity (`0..base_slots`); dynamic shrink never drops
    /// below this floor.
    base_slots: usize,
    /// Pinned slots; how many, and which (a role that
    /// [`Self::swap_roles`] can move between slots without moving data).
    pinned: usize,
    is_pinned: Vec<bool>,
    /// `[layer * experts + expert]` -> slot or [`Self::NONE`].
    slot_of: Vec<u32>,
    /// `[slot]` -> resident (layer, expert).
    slice_in: Vec<Option<(usize, usize)>>,
    /// `[slot]` -> tick of the last lookup that touched it; `None` since the
    /// initial fill.
    last_used: Vec<Option<u64>>,
    /// `[slot]` -> whether the slot was filled by a prefill miss and has not
    /// been hit by a decode step since. Prefill scans evict these MRU before
    /// touching decode-hot slots, and decode misses reclaim them before
    /// evicting decode-hot slots.
    from_prefill: Vec<bool>,
    /// Every unpinned slot's [`Self::victim_key`], so a miss finds its
    /// victim in the order the eviction rule ranks them without scanning
    /// the slots.
    victims: BTreeSet<(u8, u64, u32)>,
}

impl SlotPolicy {
    /// Slot table entry of an expert that is not resident.
    pub const NONE: u32 = u32::MAX;

    /// The LRU share the loader gives a cache of `n_slots` for `experts`
    /// per layer when `requested` is asked for (0.1 by default): at least a
    /// layer's routing plus a decode step's (prefill routes nearly every
    /// expert of a layer per chunk), at most half.
    pub fn lru_share_for(requested: f64, experts: usize, n_slots: usize) -> f64 {
        requested.max((experts + 64) as f64 / n_slots as f64).min(0.5)
    }

    /// Pins the top `n_slots * (1 - lru_share)` (rounded) ranked slices into
    /// slots `0..pinned` and prefills the LRU slots with the next ranked
    /// ones, in ranking order.
    pub fn new(
        n_slots: usize,
        layers: usize,
        experts: usize,
        ranking: &UsageRanking,
        lru_share: f64,
    ) -> Result<Self> {
        ensure!(
            ranking.layers == layers && ranking.experts == experts,
            "usage ranking is {} x {}, model has {layers} x {experts}",
            ranking.layers,
            ranking.experts
        );
        ranking.validate()?;
        ensure!(
            (0.0..=1.0).contains(&lru_share),
            "lru_share {lru_share} outside [0, 1]"
        );
        ensure!(
            n_slots < Self::NONE as usize,
            "{n_slots} slots do not fit a u32 slot table"
        );
        let ranked = ranking.ranked();
        let pinned = ((n_slots as f64) * (1.0 - lru_share)).round() as usize;
        let pinned = pinned.min(n_slots).min(ranked.len());
        let mut is_pinned = vec![false; n_slots];
        is_pinned[..pinned].fill(true);
        let mut policy = Self {
            experts,
            base_slots: n_slots,
            pinned,
            is_pinned,
            slot_of: vec![Self::NONE; layers * experts],
            slice_in: vec![None; n_slots],
            last_used: vec![None; n_slots],
            // Start as `true` so initial-fill slots touched only by prefill
            // land in class 2 (MRU-recycled) while decode hits promote them
            // to class 3 (decode-hot).
            from_prefill: vec![true; n_slots],
            victims: BTreeSet::new(),
        };
        for (slot, &(layer, expert)) in ranked.iter().take(n_slots).enumerate() {
            policy.assign(slot, layer, expert);
        }
        policy.victims =
            (pinned..n_slots).map(|slot| policy.victim_key(slot)).collect();
        Ok(policy)
    }

    /// GPU slots.
    pub fn n_slots(&self) -> usize {
        self.slice_in.len()
    }

    /// Permanent base slots (`0..base_slots`), never reclaimed by dynamic shrink.
    pub fn base_slots(&self) -> usize {
        self.base_slots
    }

    /// Extra slots currently borrowed above [`Self::base_slots`].
    pub fn borrowed_slots(&self) -> usize {
        self.n_slots().saturating_sub(self.base_slots)
    }

    /// Expands the policy by `extra_slots` empty borrowed slots (`old_n..new_n`)
    /// backed by idle KV/vision headroom. Newly added slots join the LRU victim
    /// set (class 0 empty) unless `pin_new` is set, and are immediately usable
    /// for hot experts. Returns the number of slots added.
    pub fn grow_borrowed(
        &mut self,
        extra_slots: usize,
        pin_new: bool,
    ) -> Result<usize> {
        if extra_slots == 0 {
            return Ok(0);
        }
        let old_n = self.n_slots();
        let new_n = old_n
            .checked_add(extra_slots)
            .ok_or_else(|| anyhow::anyhow!("borrowed slot count overflow"))?;
        ensure!(
            new_n < Self::NONE as usize,
            "{new_n} slots do not fit a u32 slot table"
        );
        self.is_pinned.resize(new_n, pin_new);
        self.slice_in.resize(new_n, None);
        self.last_used.resize(new_n, None);
        self.from_prefill.resize(new_n, true);
        if pin_new {
            self.pinned += extra_slots;
        } else {
            for slot in old_n..new_n {
                self.victims.insert(self.victim_key(slot));
            }
        }
        Ok(extra_slots)
    }

    /// Places a cold `(layer, expert)` directly into an empty borrowed slot
    /// (`slot >= base_slots`), optionally pinning it so prefill scans do not
    /// evict it while the memory remains borrowed.
    pub fn assign_borrowed(
        &mut self,
        slot: u32,
        layer: usize,
        expert: usize,
        pin: bool,
    ) -> Result<()> {
        let s = slot as usize;
        ensure!(
            s >= self.base_slots && s < self.n_slots(),
            "slot {slot} is not a borrowed slot ({}..{})",
            self.base_slots,
            self.n_slots()
        );
        ensure!(self.slice_in[s].is_none(), "borrowed slot {slot} is already occupied");
        ensure!(
            self.slot_of(layer, expert).is_none(),
            "expert ({layer}, {expert}) is already resident"
        );
        if !self.is_pinned[s] {
            self.victims.remove(&self.victim_key(s));
        }
        self.assign(s, layer, expert);
        self.last_used[s] = None;
        self.from_prefill[s] = false;
        if pin && !self.is_pinned[s] {
            self.is_pinned[s] = true;
            self.pinned += 1;
        } else if !pin && self.is_pinned[s] {
            self.is_pinned[s] = false;
            self.pinned -= 1;
        }
        if !self.is_pinned[s] {
            self.victims.insert(self.victim_key(s));
        }
        Ok(())
    }

    /// Deterministically shrinks the trailing `remove_slots` borrowed slots
    /// (clamped to [`Self::borrowed_slots`], never below [`Self::base_slots`])
    /// before KV growth or vision execution reclaims their memory.
    ///
    /// Fails without mutating state if any slot in the reclaimed tail was used
    /// at or after `busy_from` (meaning an in-flight GPU pass may still read it).
    /// Returns `(slot, evicted_expert)` for every reclaimed slot so the caller
    /// can clear the corresponding GPU slot-table entries before freeing memory.
    pub fn shrink_borrowed(
        &mut self,
        remove_slots: usize,
        busy_from: Option<u64>,
    ) -> Result<Vec<EvictedSlot>> {
        let actual = remove_slots.min(self.borrowed_slots());
        if actual == 0 {
            return Ok(Vec::new());
        }
        let old_n = self.n_slots();
        let new_n = old_n - actual;
        if let Some(busy) = busy_from {
            for s in new_n..old_n {
                if self.last_used[s].is_some_and(|t| t >= busy) {
                    anyhow::bail!(
                        "borrowed slot {s} is still busy at tick {:?} >= {busy}",
                        self.last_used[s]
                    );
                }
            }
        }
        let mut evicted = Vec::with_capacity(actual);
        for s in new_n..old_n {
            if self.is_pinned[s] {
                self.pinned -= 1;
            } else {
                self.victims.remove(&self.victim_key(s));
            }
            let held = self.slice_in[s];
            if let Some((l, e)) = held {
                self.slot_of[l * self.experts + e] = Self::NONE;
            }
            evicted.push((s as u32, held));
        }
        self.is_pinned.truncate(new_n);
        self.slice_in.truncate(new_n);
        self.last_used.truncate(new_n);
        self.from_prefill.truncate(new_n);
        Ok(evicted)
    }

    /// How many slots are pinned: their experts are never evicted by a
    /// miss. Initially slots `0..pinned`; [`Self::swap_roles`] moves the
    /// role between slots.
    pub fn pinned(&self) -> usize {
        self.pinned
    }

    /// Whether `slot` is pinned.
    pub fn is_pinned(&self, slot: u32) -> bool {
        self.is_pinned[slot as usize]
    }

    /// Pins `promote` (an LRU-region slot) and releases `demote` (a pinned
    /// slot) into the LRU region. No data moves and no table changes: both
    /// experts stay resident where they are, only which one a future miss
    /// may evict changes.
    pub fn swap_roles(&mut self, promote: u32, demote: u32) {
        let (p, d) = (promote as usize, demote as usize);
        debug_assert!(!self.is_pinned[p] && self.is_pinned[d]);
        self.victims.remove(&self.victim_key(p));
        self.is_pinned[p] = true;
        self.is_pinned[d] = false;
        self.victims.insert(self.victim_key(d));
    }

    /// Unmaps `expert` of `layer`, whose data never arrived (a cancelled
    /// prefetch in the replay): its slot joins the LRU region empty, so the
    /// next miss takes it first. Returns the slot, `None` if not resident.
    pub fn forget(&mut self, layer: usize, expert: usize) -> Option<u32> {
        let slot = self.slot_of(layer, expert)?;
        let s = slot as usize;
        self.slot_of[layer * self.experts + expert] = Self::NONE;
        self.update(s, |p| {
            p.slice_in[s] = None;
            p.from_prefill[s] = true;
            if p.is_pinned[s] {
                p.is_pinned[s] = false;
                p.pinned -= 1;
            }
        });
        Some(slot)
    }

    /// Clears `last_used` on any empty unpinned slot stamped `tick` so a
    /// cancelled prefetch reservation can be immediately reclaimed if a larger
    /// pass arrives on `tick`.
    pub fn clear_empty_stamps(&mut self, tick: u64) -> bool {
        let empty: Vec<usize> = self
            .victims
            .iter()
            .take_while(|&&(class, _, _)| class == 0)
            .map(|&key| self.slot_of_key(key))
            .filter(|&s| self.last_used[s] == Some(tick))
            .collect();
        for &s in &empty {
            self.update(s, |p| {
                p.last_used[s] = None;
            });
        }
        !empty.is_empty()
    }

    /// Returns `(layer, expert)` of an unpinned occupied slot stamped `tick`
    /// that does not satisfy `keep`, so a lookahead reservation can be
    /// reclaimed if a larger pass arrives on `tick` and exhausts free slots.
    pub fn stamped_victim(
        &self,
        tick: u64,
        keep: impl Fn(usize, usize) -> bool,
    ) -> Option<(usize, usize)> {
        for &key in &self.victims {
            let s = self.slot_of_key(key);
            if self.last_used[s] == Some(tick)
                && let Some((l, e)) = self.slice_in[s]
                && !keep(l, e)
            {
                return Some((l, e));
            }
        }
        None
    }

    /// Like [`Self::forget`], and also clears the slot's `last_used` stamp so
    /// the current `tick` can immediately reuse it.
    pub fn release_for_reuse(&mut self, layer: usize, expert: usize) -> Option<u32> {
        let slot = self.forget(layer, expert)?;
        let s = slot as usize;
        self.update(s, |p| {
            p.last_used[s] = None;
        });
        Some(slot)
    }

    /// The slot holding `expert` of `layer`, if resident.
    pub fn slot_of(&self, layer: usize, expert: usize) -> Option<u32> {
        match self.slot_of[layer * self.experts + expert] {
            Self::NONE => None,
            slot => Some(slot),
        }
    }

    /// One layer's slot table (`[experts]`, [`Self::NONE`] for cold
    /// experts), the host mirror of what the GPU remap reads.
    pub fn slot_table(&self, layer: usize) -> &[u32] {
        &self.slot_of[layer * self.experts..(layer + 1) * self.experts]
    }

    /// The (layer, expert) resident in `slot`.
    pub fn slice_in(&self, slot: u32) -> Option<(usize, usize)> {
        self.slice_in[slot as usize]
    }

    /// Every occupied slot after construction: what to read in before the
    /// first step, as `(slot, layer, expert)`.
    pub fn initial_fill(&self) -> impl Iterator<Item = (u32, usize, usize)> + '_ {
        self.slice_in
            .iter()
            .enumerate()
            .filter_map(|(slot, held)| held.map(|(l, e)| (slot as u32, l, e)))
    }

    /// Resolves `expert` of `layer` for a decode step `tick`. A hit stamps the
    /// slot and promotes it to decode-hot (class 3); a miss takes an LRU slot
    /// not used at `tick`, preferring empty (class 0), untouched since initial
    /// fill (class 1, worst-ranked first), oldest prefill-only (class 2), then
    /// oldest decode-hot (class 3, lowest slot on ties). `tick` must not
    /// decrease between calls.
    pub fn lookup(&mut self, layer: usize, expert: usize, tick: u64) -> Lookup {
        self.lookup_for(layer, expert, tick, true)
    }

    /// Stamps `expert` of `layer` if resident and returns whether it hit.
    /// A decode hit promotes a prefill-filled slot out of the prefill scan
    /// pool; a prefill hit leaves decode-hot slots protected.
    pub fn touch_hit(
        &mut self,
        layer: usize,
        expert: usize,
        tick: u64,
        decode: bool,
    ) -> bool {
        let Some(slot) = self.slot_of(layer, expert) else {
            return false;
        };
        let s = slot as usize;
        self.update(s, |p| {
            p.last_used[s] = Some(tick);
            if decode {
                p.from_prefill[s] = false;
            }
        });
        true
    }

    /// Like [`Self::lookup`], distinguishing decode (`decode = true`, LRU
    /// eviction) from prefill scans (`decode = false`, scan-resistant MRU
    /// eviction so sequential layer sweeps and looped transformers reuse a
    /// rolling prefill window instead of evicting earlier layers and
    /// decode-hot working sets).
    pub fn lookup_for(
        &mut self,
        layer: usize,
        expert: usize,
        tick: u64,
        decode: bool,
    ) -> Lookup {
        if let Some(slot) = self.slot_of(layer, expert) {
            let s = slot as usize;
            self.update(s, |p| {
                p.last_used[s] = Some(tick);
                if decode {
                    p.from_prefill[s] = false;
                }
            });
            return Lookup::Hit(slot);
        }
        self.take_slot(layer, expert, tick, None, decode)
    }

    /// A prefetch's [`Self::lookup`] of `expert` of `layer`, which must not
    /// be resident: like a miss, but the victim is never a slot used at
    /// `busy_from` or later (a pass on the GPU may still be reading those),
    /// nor at `tick`, which stamps the slot taken. The expert's data is the
    /// caller's to read in.
    pub fn reserve(
        &mut self,
        layer: usize,
        expert: usize,
        tick: u64,
        busy_from: u64,
    ) -> Lookup {
        debug_assert!(self.slot_of(layer, expert).is_none());
        self.take_slot(layer, expert, tick, Some(busy_from), true)
    }

    /// Assigns a victim slot to `expert` of `layer`, stamped `tick`: one not
    /// used at `tick`, nor at `busy_from` or later when given.
    fn take_slot(
        &mut self,
        layer: usize,
        expert: usize,
        tick: u64,
        busy_from: Option<u64>,
        decode: bool,
    ) -> Lookup {
        let free = |used: Option<u64>| {
            used != Some(tick) && busy_from.is_none_or(|b| used.is_none_or(|t| t < b))
        };
        let victim = if decode {
            // Decode (LRU): empty (0), untouched (1), oldest prefill-only (2),
            // then oldest decode-hot (3).
            self.victims
                .iter()
                .map(|&key| self.slot_of_key(key))
                .find(|&s| free(self.last_used[s]))
        } else {
            // Prefill scan: empty (0) or untouched (1) first; then O(log n)
            // MRU among prefill-only slots (class 2) with stamp < tick so
            // consecutive prefill layers recycle a rolling window; falling
            // back to O(log n) LRU among decode-hot slots (class 3) so the
            // coldest decode experts are evicted before the hottest ones.
            debug_assert!(busy_from.is_none());
            self.victims
                .iter()
                .take_while(|&&(class, _, _)| class < 2)
                .map(|&key| self.slot_of_key(key))
                .next()
                .or_else(|| {
                    self.victims
                        .range((2u8, 0u64, 0u32)..(2u8, tick, 0u32))
                        .next_back()
                        .map(|&key| self.slot_of_key(key))
                })
                .or_else(|| {
                    self.victims
                        .range((3u8, 0u64, 0u32)..(3u8, tick, 0u32))
                        .next()
                        .map(|&key| self.slot_of_key(key))
                })
        };
        match victim {
            Some(slot) => self.fill(slot, layer, expert, tick, decode),
            None => Lookup::Full,
        }
    }

    /// Brings back `expert` of `layer`, which must not be resident, while no
    /// pass runs. It takes the first slot in eviction order that is empty or was
    /// last used before `tick`, the last request served. When that request used
    /// them all, an expert to `pin` takes the first one anyway, because no pass
    /// reads it any more, and one not to pin gets [`Lookup::Full`]. The slot is
    /// stamped `tick`, so the next request may evict what is not pinned.
    pub(crate) fn restore(
        &mut self,
        layer: usize,
        expert: usize,
        tick: u64,
        pin: bool,
    ) -> Lookup {
        debug_assert!(self.slot_of(layer, expert).is_none());
        let cold = |s: usize| {
            self.slice_in[s].is_none() || self.last_used[s].is_none_or(|t| t < tick)
        };
        let victim = |any: bool| {
            self.victims
                .iter()
                .map(|&key| self.slot_of_key(key))
                .find(|&s| any || cold(s))
        };
        let Some(slot) = victim(false).or_else(|| victim(pin)) else {
            return Lookup::Full;
        };
        let miss = self.fill(slot, layer, expert, tick, true);
        if pin {
            self.victims.remove(&self.victim_key(slot));
            self.is_pinned[slot] = true;
            self.pinned += 1;
        }
        miss
    }

    /// Gives `slot`, evicting what it holds, to `expert` of `layer`.
    fn fill(
        &mut self,
        slot: usize,
        layer: usize,
        expert: usize,
        tick: u64,
        decode: bool,
    ) -> Lookup {
        let evicted = self.slice_in[slot];
        if let Some((l, e)) = evicted {
            self.slot_of[l * self.experts + e] = Self::NONE;
        }
        self.update(slot, |p| {
            p.assign(slot, layer, expert);
            p.last_used[slot] = Some(tick);
            p.from_prefill[slot] = !decode;
        });
        Lookup::Miss { slot: slot as u32, evicted }
    }

    /// Where `slot` ranks as a victim, lowest first: an empty slot (class 0,
    /// lowest slot first), then one untouched since the initial fill (class 1,
    /// highest slot — worst ranked — first), then prefill-only slots (class 2,
    /// by tick), then decode-hot slots (class 3, by tick). Keys are distinct
    /// per slot and invariant to dynamic `n_slots` growth or shrink.
    fn victim_key(&self, slot: usize) -> (u8, u64, u32) {
        match (self.slice_in[slot], self.last_used[slot]) {
            (None, _) => (0, 0, slot as u32),
            (Some(_), None) => (1, 0, u32::MAX - slot as u32),
            (Some(_), Some(t)) => {
                (if self.from_prefill[slot] { 2 } else { 3 }, t, slot as u32)
            }
        }
    }

    fn slot_of_key(&self, (class, _, x): (u8, u64, u32)) -> usize {
        if class == 1 { (u32::MAX - x) as usize } else { x as usize }
    }

    /// Applies `change` to `slot`'s state, keeping [`Self::victims`] in step.
    fn update(&mut self, slot: usize, change: impl FnOnce(&mut Self)) {
        if !self.is_pinned[slot] {
            self.victims.remove(&self.victim_key(slot));
        }
        change(self);
        if !self.is_pinned[slot] {
            self.victims.insert(self.victim_key(slot));
        }
    }

    fn assign(&mut self, slot: usize, layer: usize, expert: usize) {
        self.slot_of[layer * self.experts + expert] = slot as u32;
        self.slice_in[slot] = Some((layer, expert));
    }
}

/// What the cache learns while it serves: how often each (layer, expert)
/// was routed to at decode and at prefill, on top of the loaded ranking as
/// a prior, and the promotion of cold experts that out-earn pinned ones.
///
/// A slice's score is `prior + DECODE_WEIGHT * decode + prefill`. Decode
/// lookups weigh [`Self::DECODE_WEIGHT`] prefill lookups because prefill
/// routes nearly every expert of a layer once per chunk whatever the text,
/// so its counts carry little ranking information, while a decode lookup
/// is one token's routing and a decode miss stalls that token. The prior is
/// the loaded ranking scaled to the score [`Self::PRIOR_TOKENS`] decoded
/// tokens would accumulate, so it decides the placement until about that
/// much live decoding has been seen and the live counts dominate after.
///
/// With a half-life ([`Self::with_half_life`]) every part of the score,
/// the prior included, is halved each time that many decoded tokens' worth
/// of decode lookups (`top_k` per cached layer) have been counted, so the
/// placement follows recent traffic rather than everything since the load.
#[derive(Clone)]
pub struct LiveUsage {
    layers: usize,
    experts: usize,
    top_k: usize,
    prior: Vec<u64>,
    decode: Vec<u32>,
    prefill: Vec<u32>,
    /// `[slot]` -> the tick a slot was last pinned by a promotion.
    pinned_at: Vec<u64>,
    promotions: u64,
    /// Decode lookups between halvings; `None`: no decay.
    halve_every: Option<u64>,
    /// Decode lookups counted since the last halving.
    since_halving: u64,
}

impl LiveUsage {
    /// Score of one decode-time lookup, in prefill-lookup units.
    pub const DECODE_WEIGHT: u64 = 100;
    /// The prior's weight, in decoded tokens' worth of lookups.
    pub const PRIOR_TOKENS: u64 = 1000;
    /// A cold expert is promoted over the least-used pinned one when its
    /// score exceeds that one's by half again and by this many decode
    /// lookups.
    pub const MARGIN_LOOKUPS: u64 = 2;
    /// Ticks (cached-layer resolutions) a freshly promoted slot is
    /// protected from demotion: about 200 decoded tokens at 48 layers.
    pub const PROTECT_TICKS: u64 = 9_600;
    /// Candidates compared per promotion pass.
    const PAIRS: usize = 16;
    /// The cache's default half-life, in decoded tokens: replayed on
    /// recorded agent sessions on 2026-10-09, decode misses fell by 22%
    /// against no decay (13 to 31% per session), flat from 250 to 1 000
    /// (`docs/low-ram-experts.md`, "Usage that decays").
    pub const HALF_LIFE_TOKENS: u64 = 500;

    pub fn new(ranking: &UsageRanking, n_slots: usize, top_k: usize) -> Self {
        let (layers, experts) = (ranking.layers, ranking.experts);
        let total: u64 = ranking.counts.iter().flatten().sum();
        let target =
            Self::PRIOR_TOKENS * (layers as u64) * (top_k as u64) * Self::DECODE_WEIGHT;
        let scale = if total == 0 { 0.0 } else { target as f64 / total as f64 };
        let prior = ranking
            .counts
            .iter()
            .flatten()
            .map(|&n| (n as f64 * scale).round() as u64)
            .collect();
        Self {
            layers,
            experts,
            top_k,
            prior,
            decode: vec![0; layers * experts],
            prefill: vec![0; layers * experts],
            pinned_at: vec![0; n_slots],
            promotions: 0,
            halve_every: None,
            since_halving: 0,
        }
    }

    /// Halves every score each `tokens` decoded tokens (see the type's
    /// documentation); `None` or 0 keeps every count.
    pub fn with_half_life(mut self, tokens: Option<u64>) -> Self {
        self.halve_every = tokens
            .filter(|&t| t > 0)
            .map(|t| t * (self.layers as u64) * (self.top_k as u64));
        self
    }

    /// Counts one lookup of `expert` in `layer`, at decode or at prefill.
    pub fn record(&mut self, layer: usize, expert: usize, decode: bool) {
        let i = layer * self.experts + expert;
        let counts = if decode { &mut self.decode } else { &mut self.prefill };
        counts[i] = counts[i].saturating_add(1);
        if decode && let Some(every) = self.halve_every {
            self.since_halving += 1;
            if self.since_halving >= every {
                self.since_halving = 0;
                self.prior.iter_mut().for_each(|c| *c /= 2);
                self.decode.iter_mut().for_each(|c| *c /= 2);
                self.prefill.iter_mut().for_each(|c| *c /= 2);
            }
        }
    }

    /// The slice's score (see the type's documentation).
    pub fn score(&self, layer: usize, expert: usize) -> u64 {
        let i = layer * self.experts + expert;
        self.prior[i]
            + Self::DECODE_WEIGHT * u64::from(self.decode[i])
            + u64::from(self.prefill[i])
    }

    /// Promotions made so far.
    pub fn promotions(&self) -> u64 {
        self.promotions
    }

    /// One promotion pass at `tick`: the [`Self::PAIRS`] lowest-scored
    /// pinned slots not protected since their own promotion against the
    /// highest-scored resident slots of the LRU region, best against worst;
    /// each pair whose cold score clears the hysteresis swaps roles in
    /// `policy`. Returns the swaps made.
    pub fn promote(&mut self, policy: &mut SlotPolicy, tick: u64) -> usize {
        self.promote_except(policy, tick, |_, _| false)
    }

    /// [`Self::promote`], leaving out the LRU slots whose (layer, expert)
    /// `pending` names: a prefetch's reservation whose data has not landed,
    /// which a cancellation may yet empty ([`SlotPolicy::forget`]), and a
    /// pinned slot emptied would shrink the pinned set for good.
    pub fn promote_except(
        &mut self,
        policy: &mut SlotPolicy,
        tick: u64,
        pending: impl Fn(usize, usize) -> bool,
    ) -> usize {
        // Restrict promotion swaps to permanent base slots (`0..base_slots`) so
        // base pinned roles never migrate into reclaimable borrowed slots and
        // get permanently eroded when `shrink_borrowed` evicts them.
        let base_slots = policy.base_slots();
        let mut pinned: Vec<(u64, u32)> = Vec::new();
        let mut cold: Vec<(u64, u32)> = Vec::new();
        for slot in 0..base_slots as u32 {
            let Some((l, e)) = policy.slice_in(slot) else { continue };
            let score = self.score(l, e);
            if policy.is_pinned(slot) {
                let since = self.pinned_at[slot as usize];
                if since == 0 || tick.saturating_sub(since) >= Self::PROTECT_TICKS {
                    pinned.push((score, slot));
                }
            } else if !pending(l, e) {
                cold.push((score, slot));
            }
        }
        let k = Self::PAIRS.min(pinned.len()).min(cold.len());
        if k == 0 {
            return 0;
        }
        pinned.select_nth_unstable_by_key(k - 1, |&(s, slot)| (s, slot));
        pinned.truncate(k);
        pinned.sort_unstable();
        cold.select_nth_unstable_by_key(k - 1, |&(s, slot)| (u64::MAX - s, slot));
        cold.truncate(k);
        cold.sort_unstable_by(|a, b| b.cmp(a));
        let mut swaps = 0;
        for (&(low, demote), &(high, promote)) in pinned.iter().zip(&cold) {
            let bar = low + low / 2 + Self::MARGIN_LOOKUPS * Self::DECODE_WEIGHT;
            if high <= bar {
                break;
            }
            policy.swap_roles(promote, demote);
            self.pinned_at[promote as usize] = tick.max(1);
            swaps += 1;
        }
        self.promotions += swaps as u64;
        swaps
    }

    /// The live usage merged with the prior as a ranking to persist: each
    /// slice's score, so a later load ranks by what this machine ran.
    pub fn merged(&self) -> UsageRanking {
        let counts = (0..self.layers)
            .map(|l| (0..self.experts).map(|e| self.score(l, e)).collect())
            .collect();
        UsageRanking { layers: self.layers, experts: self.experts, counts }
    }

    /// Experts per token the prior was scaled for.
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Resizes per-slot promotion protection timestamps in lockstep with
    /// [`SlotPolicy::grow_borrowed`] and [`SlotPolicy::shrink_borrowed`].
    pub fn resize_slots(&mut self, new_n_slots: usize) {
        self.pinned_at.resize(new_n_slots, 0);
    }
}

/// One quant-type bucket of a [`GgufExpertStore`]: every trunk MoE layer in
/// `layers` shares the same `(gate_ty, up_ty, down_ty, gate_cols, down_cols)`
/// layout, so one contiguous GPU slab holds slots for all of them with zero
/// padding waste. Uniform GGUFs have one bucket; tiered Unsloth GGUFs (such
/// as `UD-IQ1_M`) have a handful.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufBucketSpec {
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
    pub gate_cols: usize,
    pub down_cols: usize,
    /// Bytes per expert for `[gate, up, down]`.
    pub region_lens: [usize; GGUF_REGIONS],
    /// Global trunk layer indices belonging to this bucket, ascending.
    pub layers: Vec<usize>,
}

impl GgufBucketSpec {
    /// Bytes of one whole expert slice in this bucket.
    pub fn slice_bytes(&self) -> usize {
        self.region_lens.iter().sum()
    }
}

#[derive(Clone, Copy, Debug)]
struct GgufTensorLoc {
    shard: usize,
    start: u64,
    per_expert: usize,
}

/// Serves individual expert slices of a GGUF checkpoint's trunk MoE layers on
/// demand using positioned reads (`pread`) straight into GPU slab memory.
pub struct GgufExpertStore {
    paths: Vec<PathBuf>,
    files: Vec<File>,
    /// `[layer][region]` in [`GGUF_REGION_NAMES`] order.
    tensors: Vec<[GgufTensorLoc; GGUF_REGIONS]>,
    buckets: Vec<GgufBucketSpec>,
    /// `layer_bucket[global_layer] = (bucket_idx, local_layer_idx)`.
    layer_bucket: Vec<(usize, usize)>,
    experts: usize,
    inter: usize,
    hidden: usize,
    #[cfg(target_os = "linux")]
    nocache: std::sync::atomic::AtomicBool,
}

impl GgufExpertStore {
    fn open_shard_files(g: &Gguf) -> Result<(Vec<PathBuf>, Vec<File>)> {
        let mut files = Vec::with_capacity(g.shard_paths.len());
        for p in &g.shard_paths {
            files.push(File::open(p).with_context(|| format!("opening {}", p.display()))?);
        }
        Ok((g.shard_paths.clone(), files))
    }

    /// Opens `g`'s file(s) for positioned reads of every trunk layer's routed
    /// expert tensors (MTP's `blk.{num_hidden_layers}.*` stays resident).
    pub fn open_split_gate_up(
        g: &Gguf,
        layers: usize,
        e: usize,
        inter: usize,
        h: usize,
    ) -> Result<Self> {
        ensure!(layers > 0 && e > 0, "GGUF expert store needs layers and experts");
        let (paths, files) = Self::open_shard_files(g)?;
        let mut tensors = Vec::with_capacity(layers);
        let mut buckets: Vec<GgufBucketSpec> = Vec::new();
        let mut layer_bucket = Vec::with_capacity(layers);

        for layer in 0..layers {
            let names = GGUF_REGION_NAMES.map(|s| format!("blk.{layer}.{s}"));
            let gate = g.require(&names[0])?;
            let up = g.require(&names[1])?;
            let down = g.require(&names[2])?;
            ensure!(
                gate.ty == up.ty
                    && gate.row_len() == h
                    && up.row_len() == h
                    && gate.rows() == e * inter
                    && up.rows() == e * inter,
                "layer {layer}: unexpected gate/up expert shape or type"
            );
            ensure!(
                down.row_len() >= inter && down.rows() == e * h,
                "layer {layer}: unexpected down expert shape [{}, {}]",
                down.rows(),
                down.row_len()
            );
            let gate_pe = inter * gate.row_bytes();
            let up_pe = inter * up.row_bytes();
            let down_pe = h * down.row_bytes();
            ensure!(
                gate.bytes == (e * gate_pe) as u64
                    && up.bytes == (e * up_pe) as u64
                    && down.bytes == (e * down_pe) as u64,
                "layer {layer}: expert tensor byte size mismatch"
            );
            tensors.push([
                GgufTensorLoc { shard: gate.shard, start: gate.offset, per_expert: gate_pe },
                GgufTensorLoc { shard: up.shard, start: up.offset, per_expert: up_pe },
                GgufTensorLoc { shard: down.shard, start: down.offset, per_expert: down_pe },
            ]);
            let b = match buckets.iter().position(|spec| {
                spec.gate_ty == gate.ty
                    && spec.up_ty == up.ty
                    && spec.down_ty == down.ty
                    && spec.gate_cols == gate.row_len()
                    && spec.down_cols == down.row_len()
            }) {
                Some(idx) => idx,
                None => {
                    let idx = buckets.len();
                    buckets.push(GgufBucketSpec {
                        gate_ty: gate.ty,
                        up_ty: up.ty,
                        down_ty: down.ty,
                        gate_cols: gate.row_len(),
                        down_cols: down.row_len(),
                        region_lens: [gate_pe, up_pe, down_pe],
                        layers: Vec::new(),
                    });
                    idx
                }
            };
            let local_layer = buckets[b].layers.len();
            buckets[b].layers.push(layer);
            layer_bucket.push((b, local_layer));
        }

        Ok(Self {
            paths,
            files,
            tensors,
            buckets,
            layer_bucket,
            experts: e,
            inter,
            hidden: h,
            #[cfg(target_os = "linux")]
            nocache: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Opens `g`'s file(s) for positioned reads of every MoE layer's fused
    /// `blk.{L}.ffn_gate_up_exps.weight` (region 0) and
    /// `blk.{L}.ffn_down_exps.weight` (region 2), leaving region 1 empty
    /// (`region_lens[1] == 0`). Used by 2-tensor GGUF MoEs such as Gemma 4
    /// 26B-A4B and Inkling 2 Mini.
    pub fn open_fused_gate_up(
        g: &Gguf,
        layers: usize,
        experts: usize,
        inter: usize,
        hidden: usize,
    ) -> Result<Self> {
        ensure!(
            layers > 0 && experts > 0,
            "GGUF expert store needs layers and experts"
        );
        let (paths, files) = Self::open_shard_files(g)?;
        let mut tensors = Vec::with_capacity(layers);
        let mut buckets: Vec<GgufBucketSpec> = Vec::new();
        let mut layer_bucket = Vec::with_capacity(layers);

        for layer in 0..layers {
            let gu_name = format!("blk.{layer}.ffn_gate_up_exps.weight");
            let dn_name = format!("blk.{layer}.ffn_down_exps.weight");
            let gate_up = g.require(&gu_name)?;
            let down = g.require(&dn_name)?;
            ensure!(
                gate_up.row_len() == hidden && gate_up.rows() == experts * 2 * inter,
                "layer {layer}: unexpected gate_up expert shape [{}, {}] (expected [{}, {hidden}])",
                gate_up.rows(),
                gate_up.row_len(),
                experts * 2 * inter,
            );
            ensure!(
                down.row_len() == inter && down.rows() == experts * hidden,
                "layer {layer}: unexpected down expert shape [{}, {}] (expected [{}, {inter}])",
                down.rows(),
                down.row_len(),
                experts * hidden,
            );
            let gate_up_pe = 2 * inter * gate_up.row_bytes();
            let down_pe = hidden * down.row_bytes();
            ensure!(
                gate_up.bytes == (experts * gate_up_pe) as u64
                    && down.bytes == (experts * down_pe) as u64,
                "layer {layer}: fused expert tensor byte size mismatch"
            );
            tensors.push([
                GgufTensorLoc { shard: gate_up.shard, start: gate_up.offset, per_expert: gate_up_pe },
                GgufTensorLoc { shard: 0, start: 0, per_expert: 0 },
                GgufTensorLoc { shard: down.shard, start: down.offset, per_expert: down_pe },
            ]);
            let b = match buckets.iter().position(|spec| {
                spec.gate_ty == gate_up.ty
                    && spec.down_ty == down.ty
                    && spec.gate_cols == gate_up.row_len()
                    && spec.down_cols == down.row_len()
                    && spec.region_lens[1] == 0
            }) {
                Some(idx) => idx,
                None => {
                    let idx = buckets.len();
                    buckets.push(GgufBucketSpec {
                        gate_ty: gate_up.ty,
                        up_ty: gate_up.ty,
                        down_ty: down.ty,
                        gate_cols: gate_up.row_len(),
                        down_cols: down.row_len(),
                        region_lens: [gate_up_pe, 0, down_pe],
                        layers: Vec::new(),
                    });
                    idx
                }
            };
            let local_layer = buckets[b].layers.len();
            buckets[b].layers.push(layer);
            layer_bucket.push((b, local_layer));
        }

        Ok(Self {
            paths,
            files,
            tensors,
            buckets,
            layer_bucket,
            experts,
            inter,
            hidden,
            #[cfg(target_os = "linux")]
            nocache: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub fn layers(&self) -> usize {
        self.tensors.len()
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    pub fn inter(&self) -> usize {
        self.inter
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn buckets(&self) -> &[GgufBucketSpec] {
        &self.buckets
    }

    pub fn layer_bucket(&self) -> &[(usize, usize)] {
        &self.layer_bucket
    }

    /// Mixed quantizations have different slot sizes, so the byte budget
    /// must follow the actual split across buckets.
    pub(crate) fn slab_bytes(&self, slots: &[usize]) -> u64 {
        debug_assert_eq!(slots.len(), self.buckets.len());
        slots
            .iter()
            .zip(&self.buckets)
            .map(|(&n, b)| n as u64 * b.slice_bytes() as u64)
            .sum()
    }

    /// Total bytes of all trunk routed experts across all buckets.
    pub fn total_expert_bytes(&self) -> u64 {
        self.buckets
            .iter()
            .map(|b| (b.layers.len() * self.experts) as u64 * b.slice_bytes() as u64)
            .sum()
    }

    /// Whether page-cache bypassing (`nocache`) is currently enabled.
    pub fn is_nocache(&self) -> bool {
        self.nocache.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Pure policy helper for [`Self::resolve_nocache`].
    ///
    /// Explicit `LILY_EXPERT_NOCACHE` (`"1"`/`"0"`) always wins. Otherwise, on
    /// Linux with a memory limit, enable `nocache` (`POSIX_FADV_RANDOM` +
    /// `POSIX_FADV_DONTNEED`) only when host physical RAM leaves less than
    /// 16 GiB above `memory_limit` (tight-RAM laptops such as 16-24 GB M4 Air
    /// where a multi-GiB page cache copy competes directly with the GPU slab).
    /// Larger machines (64-128 GB) running simulated `--memory-limit-gb`
    /// benchmarks keep the kernel page cache warm.
    pub fn resolve_nocache_for(
        env_override: Option<&str>,
        is_linux: bool,
        memory_limit: Option<u64>,
        physical_ram: Option<u64>,
    ) -> bool {
        const TIGHT_HOST_HEADROOM: u64 = 16 << 30;
        match env_override {
            Some("1") => true,
            Some("0") => false,
            _ => {
                is_linux
                    && memory_limit.is_some_and(|limit| {
                        physical_ram.is_none_or(|ram| {
                            ram.saturating_sub(limit) < TIGHT_HOST_HEADROOM
                        })
                    })
            }
        }
    }

    /// Resolves whether GGUF expert streaming should bypass the OS page cache.
    pub fn resolve_nocache(memory_limit: Option<u64>) -> bool {
        let env = std::env::var("LILY_EXPERT_NOCACHE").ok();
        Self::resolve_nocache_for(
            env.as_deref(),
            cfg!(target_os = "linux"),
            memory_limit,
            crate::engine::memory::physical_memory(),
        )
    }

    #[cfg(target_os = "linux")]
    pub fn set_nocache(&self, on: bool) -> Result<()> {
        use std::os::fd::AsRawFd as _;
        let advice = if on { libc::POSIX_FADV_RANDOM } else { libc::POSIX_FADV_NORMAL };
        for (file, path) in self.files.iter().zip(&self.paths) {
            // SAFETY: advice on a descriptor the store owns.
            let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, advice) };
            ensure!(
                rc == 0,
                "posix_fadvise on {}: {}",
                path.display(),
                std::io::Error::from_raw_os_error(rc)
            );
        }
        self.nocache.store(on, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Reads region `r` (`0` = gate, `1` = up, `2` = down) of `(layer, expert)`
    /// into `dst`.
    pub fn read_region(
        &self,
        layer: usize,
        expert: usize,
        r: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        ensure!(
            layer < self.layers() && expert < self.experts && r < GGUF_REGIONS,
            "GGUF expert ({layer}, {expert}) region {r} outside {} x {} x {GGUF_REGIONS}",
            self.layers(),
            self.experts
        );
        let loc = self.tensors[layer][r];
        if loc.per_expert == 0 {
            ensure!(dst.is_empty(), "non-empty destination for empty region {r}");
            return Ok(());
        }
        ensure!(
            dst.len() == loc.per_expert,
            "destination for layer {layer} expert {expert} {} is {} bytes, region is {}",
            GGUF_REGION_NAMES[r],
            dst.len(),
            loc.per_expert
        );
        let offset = loc.start + (expert * loc.per_expert) as u64;
        let file = &self.files[loc.shard];
        let path = &self.paths[loc.shard];
        file.read_exact_at(dst, offset).with_context(|| {
            format!(
                "reading layer {layer} expert {expert} {} from {}",
                GGUF_REGION_NAMES[r],
                path.display()
            )
        })?;
        #[cfg(target_os = "linux")]
        if self.nocache.load(std::sync::atomic::Ordering::Relaxed) {
            use std::os::fd::AsRawFd as _;
            // SAFETY: advice on a descriptor the store owns.
            unsafe {
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    offset as libc::off_t,
                    loc.per_expert as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        Ok(())
    }

    /// Splits a requested `total_slots` across quant-type buckets
    /// proportionally to each bucket's layer count. Every bucket receives at
    /// least `self.experts` slots (enough to hold a whole prefill layer's
    /// routing without ever returning `Lookup::Full`) and at most
    /// `bucket.layers.len() * self.experts` slots.
    pub fn split_slots_for_total(&self, total_slots: usize) -> Result<Vec<usize>> {
        let e = self.experts;
        let max_total = self.layers() * e;
        let min_total: usize =
            self.buckets.iter().map(|b| e.min(b.layers.len() * e)).sum();
        ensure!(
            total_slots >= min_total,
            "GGUF expert cache needs at least {min_total} slots ({} bucket(s) x {e} experts), got {total_slots}",
            self.buckets.len()
        );
        let target = total_slots.min(max_total);
        let mut slots: Vec<usize> = self
            .buckets
            .iter()
            .map(|b| {
                let max_b = b.layers.len() * e;
                let min_b = e.min(max_b);
                let prop = (target as u128 * b.layers.len() as u128
                    / self.layers() as u128) as usize;
                prop.clamp(min_b, max_b)
            })
            .collect();
        // Order bucket indices largest-first for remainder distribution.
        let mut order: Vec<usize> = (0..self.buckets.len()).collect();
        order.sort_by(|&a, &b| {
            self.buckets[b].layers.len().cmp(&self.buckets[a].layers.len())
        });
        let mut sum: usize = slots.iter().sum();
        while sum < target {
            let mut progressed = false;
            for &b in &order {
                if sum == target {
                    break;
                }
                let max_b = self.buckets[b].layers.len() * e;
                if slots[b] < max_b {
                    slots[b] += 1;
                    sum += 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        while sum > target {
            let mut progressed = false;
            for &b in &order {
                if sum == target {
                    break;
                }
                let min_b = e.min(self.buckets[b].layers.len() * e);
                if slots[b] > min_b {
                    slots[b] -= 1;
                    sum -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        Ok(slots)
    }

    /// Minimum bytes required to hold one full layer of experts in every quant
    /// bucket (the smallest valid slab).
    pub fn min_slab_bytes(&self) -> u64 {
        let e = self.experts;
        self.buckets
            .iter()
            .map(|b| e.min(b.layers.len() * e) as u64 * b.slice_bytes() as u64)
            .sum()
    }

    /// Computes per-bucket slot counts that fit inside `budget_bytes` while
    /// keeping every bucket at least `self.experts` slots (one full layer)
    /// and proportional to its layer count. Fails if `budget_bytes` cannot
    /// hold the per-bucket minimum slab.
    pub fn split_slots_for_budget(&self, budget_bytes: u64) -> Result<Vec<usize>> {
        let e = self.experts;
        let min_bytes = self.min_slab_bytes();
        ensure!(
            budget_bytes >= min_bytes,
            "GGUF expert slab budget {:.2} GiB is below the minimum {:.2} GiB needed \
             for one layer per quant bucket",
            budget_bytes as f64 / (1u64 << 30) as f64,
            min_bytes as f64 / (1u64 << 30) as f64,
        );
        let total_slices = (self.layers() * e) as u64;
        let total_bytes = self.total_expert_bytes();
        let avg_slice = (total_bytes / total_slices.max(1)).max(1);
        let min_total: usize =
            self.buckets.iter().map(|b| e.min(b.layers.len() * e)).sum();
        let approx_total = ((budget_bytes / avg_slice) as usize)
            .max(min_total)
            .min(total_slices as usize);
        let mut slots = self.split_slots_for_total(approx_total)?;
        let slab_bytes = |s: &[usize]| -> u64 {
            s.iter()
                .zip(&self.buckets)
                .map(|(&n, b)| n as u64 * b.slice_bytes() as u64)
                .sum()
        };
        // Trim slots round-robin from largest buckets if weighted sum slightly
        // exceeds `budget_bytes` (respecting the per-bucket floor `E`).
        let mut order: Vec<usize> = (0..self.buckets.len()).collect();
        order.sort_by(|&a, &b| {
            self.buckets[b].layers.len().cmp(&self.buckets[a].layers.len())
        });
        while slab_bytes(&slots) > budget_bytes {
            let mut trimmed = false;
            for &b in &order {
                if slab_bytes(&slots) <= budget_bytes {
                    break;
                }
                let min_b = e.min(self.buckets[b].layers.len() * e);
                if slots[b] > min_b {
                    slots[b] -= 1;
                    trimmed = true;
                }
            }
            if !trimmed {
                break;
            }
        }
        ensure!(
            slab_bytes(&slots) <= budget_bytes,
            "GGUF expert slab {:.2} GiB exceeds budget {:.2} GiB",
            slab_bytes(&slots) as f64 / (1u64 << 30) as f64,
            budget_bytes as f64 / (1u64 << 30) as f64,
        );
        Ok(slots)
    }
}

impl ExpertStore {
    /// Translate a Qwen4Exp native checkpoint's quantization into the shared layout.
    pub fn open(
        ckpt: &Checkpoint,
        config: &crate::qwen4exp::config::Qwen4ExpConfig,
    ) -> Result<Self> {
        ensure!(
            config.quantization.bits == 4,
            "expert store expects 4-bit codes, checkpoint has {} bits",
            config.quantization.bits
        );
        Self::open_quantized(
            ckpt,
            config.num_hidden_layers,
            config.num_experts,
            config.moe_intermediate_size,
            config.hidden_size,
            config.quantization.group_size,
        )
    }
}

impl GgufExpertStore {
    /// Qwen4Exp GGUF stores gate and up as separate projections.
    pub fn open(
        g: &crate::gguf::Gguf,
        config: &crate::qwen4exp::config::Qwen4ExpConfig,
    ) -> Result<Self> {
        Self::open_split_gate_up(
            g,
            config.num_hidden_layers,
            config.num_experts,
            config.moe_intermediate_size,
            config.hidden_size,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/experts/expert_store.rs"]
mod tests;
