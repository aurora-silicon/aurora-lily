//! KV memory a session does not use yet, lent to a GGUF expert cache.
//!
//! A load plans memory for its whole context, while a session allocates its
//! KV caches as it grows. [`ExpertLender`] puts blocks in the difference. A
//! block is a buffer of its own with a slot for every expert of one layer.
//! While a layer has one, its passes read their experts there and not in the
//! cache's slab: the kernels take each layer's stacks by address and its slots
//! from a table already, so they do not change. The slab slots the layer held
//! go to the layers that stay.
//!
//! Blocks go back last lent first, before anything else is allocated in their
//! memory: the GPU comes to rest, the service thread takes the layer's most
//! used experts back into the slab, the layer's passes read the slab again, and
//! only then is the buffer freed. The layer gets as many pinned slots as it
//! gave up, whatever the last pass used, so loans never cost the slab any.

use std::rc::Rc;

use super::*;
use crate::weights::{LinearWeights, MoeWeights};

/// A layer that has a block, as the service thread sees it. Expert `e` has
/// slot `e`, so a miss never evicts.
pub(super) struct LentLayer {
    pub(super) block: GgufSlabPointers,
    resident: Vec<bool>,
    /// Slab slots the layer gave up, to be taken back with the block, and how
    /// many of them were pinned.
    held: usize,
    pinned: usize,
}

impl LentLayer {
    /// [`look_up`] in the block: what is not resident is a miss, into the
    /// slot of its own number.
    pub(super) fn look_up(
        &mut self,
        usage: &mut LiveUsage,
        (layer, decode): (usize, bool),
        ids: &[u32],
        out: &mut Resolution,
    ) -> usize {
        let Resolution { misses, evicted, awaited } = out;
        misses.clear();
        evicted.clear();
        awaited.clear();
        for &e in ids {
            let expert = e as usize;
            usage.record(layer, expert, decode);
            if !std::mem::replace(&mut self.resident[expert], true) {
                misses.push((e, layer, expert));
            }
        }
        misses.len()
    }
}

impl GgufBucketRuntime {
    /// Moves layer `l` (the bucket's own index) to `block` with the experts it
    /// has resident, and frees their slab slots. `set` writes a slot table
    /// entry (layer, expert, slot).
    ///
    /// # Safety
    ///
    /// The GPU is at rest, no read into the slab is in flight, and `block` has
    /// a slot for every expert and lives until [`Self::reclaim`].
    pub(super) unsafe fn lend(
        &mut self,
        pool: &rayon::ThreadPool,
        l: usize,
        block: GgufSlabPointers,
        experts: usize,
        set: &mut impl FnMut(usize, usize, u32),
    ) -> Result<()> {
        ensure!(self.lent[l].is_none(), "layer {} already has a block", self.layers[l]);
        let moves: Vec<(u32, u32)> = (0..experts)
            .filter_map(|e| self.policy.slot_of(l, e).map(|slot| (slot, e as u32)))
            .collect();
        // SAFETY: as documented; every expert has a slot of its own on both sides.
        unsafe { copy_slots(pool, &self.slab, &block, &moves)? };
        let mut lent =
            LentLayer { block, resident: vec![false; experts], held: 0, pinned: 0 };
        for &(slot, e) in &moves {
            lent.held += 1;
            lent.pinned += usize::from(self.policy.is_pinned(slot));
            lent.resident[e as usize] = true;
            self.policy.forget(l, e as usize);
            set(l, e as usize, e);
        }
        self.lent[l] = Some(lent);
        Ok(())
    }

    /// Moves layer `l` back to the slab: its most used experts, as many as it
    /// gave up slots, and the first of them into as many pinned ones. Each takes
    /// a slot by [`SlotPolicy::restore`] at `tick` (the last request served), so
    /// the experts that request used stay unless a pinned one needs the slot.
    /// The layer's other table entries and those of the experts evicted for it
    /// read [`NONE`] afterwards, so nothing names the block any more. A block of
    /// another layout is refused before anything changes.
    ///
    /// # Safety
    ///
    /// The GPU is at rest and no read into the slab is in flight.
    pub(super) unsafe fn reclaim(
        &mut self,
        pool: &rayon::ThreadPool,
        l: usize,
        tick: u64,
        set: &mut impl FnMut(usize, usize, u32),
    ) -> Result<()> {
        if let Some(lent) = &self.lent[l] {
            ensure!(lent.block.lens == self.slab.lens, "slabs of different layouts");
        }
        let Some(lent) = self.lent[l].take() else { return Ok(()) };
        let mut back: Vec<usize> = (0..lent.resident.len()).collect();
        for &e in &back {
            set(l, e, NONE);
        }
        back.retain(|&e| lent.resident[e]);
        back.sort_by_key(|&e| (std::cmp::Reverse(self.usage.score(l, e)), e));
        back.truncate(lent.held);
        let mut moves = Vec::with_capacity(back.len());
        for e in back {
            let pin = moves.len() < lent.pinned;
            let Lookup::Miss { slot, evicted } = self.policy.restore(l, e, tick, pin)
            else {
                break;
            };
            if let Some((layer, expert)) = evicted {
                set(layer, expert, NONE);
            }
            moves.push((e as u32, slot));
        }
        // Every loan unpins the slots it frees, so there is one for each.
        debug_assert!(moves.len() >= lent.pinned);
        // SAFETY: as documented. The slots are distinct: a pinned one is not
        // handed out again, and the others only while they are older than `tick`.
        unsafe { copy_slots(pool, &lent.block, &self.slab, &moves)? };
        for &(e, slot) in &moves {
            set(l, e as usize, slot);
        }
        Ok(())
    }
}

/// Copies whole experts, `(from, to)` slots of slabs with the same layout.
///
/// # Safety
///
/// Nothing writes the `from` slots or touches the `to` slots, which are
/// distinct, and the slabs do not overlap.
unsafe fn copy_slots(
    pool: &rayon::ThreadPool,
    from: &GgufSlabPointers,
    to: &GgufSlabPointers,
    moves: &[(u32, u32)],
) -> Result<()> {
    ensure!(from.lens == to.lens, "slabs of different layouts");
    if moves.is_empty() {
        return Ok(());
    }
    run_claimed(pool, moves.len() * GGUF_REGIONS, |k| {
        let ((src, dst), r) = (moves[k / GGUF_REGIONS], k % GGUF_REGIONS);
        let len = from.lens[r];
        if len > 0 {
            // SAFETY: as documented; one task per (slot, region).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (from.regions[r] as *const u8).add(src as usize * len),
                    (to.regions[r] as *mut u8).add(dst as usize * len),
                    len,
                );
            }
        }
        Ok(())
    })
}

/// The layers worth a block, best first: by the use of the experts the slab
/// leaves on disk (`(bucket, layer, use)`). A bucket gives layers only while its
/// slab, `(slots, layers)`, still cannot hold all experts of those that stay.
pub(super) fn lend_order(
    mut cold: Vec<(usize, usize, u64)>,
    buckets: &[(usize, usize)],
    experts: usize,
) -> Vec<usize> {
    cold.sort_by_key(|&(_, layer, uses)| (std::cmp::Reverse(uses), layer));
    let mut stay: Vec<usize> = buckets.iter().map(|&(_, layers)| layers).collect();
    cold.retain(|&(b, _, _)| {
        let short = buckets[b].0 < stay[b] * experts;
        stay[b] -= usize::from(short);
        short
    });
    cold.into_iter().map(|(_, layer, _)| layer).collect()
}

/// One layer's FFN weights as its passes read them: the layer's own, or while
/// it has a block the same with the expert stacks in the block.
#[derive(Clone)]
pub(crate) struct LendableMoe {
    home: Rc<MoeWeights>,
    lent: Rc<RefCell<Option<Rc<MoeWeights>>>>,
}

impl LendableMoe {
    pub(crate) fn new(home: Box<MoeWeights>) -> Self {
        Self { home: Rc::from(home), lent: Rc::default() }
    }

    /// What a pass reads now. Not to be kept past the pass.
    pub(crate) fn get(&self) -> Rc<MoeWeights> {
        self.lent.borrow().as_ref().unwrap_or(&self.home).clone()
    }

    /// The layer's own weights: their types and shapes, not where its experts
    /// are.
    pub(crate) fn home(&self) -> &MoeWeights {
        &self.home
    }

    /// Only while the model loads, before [`ExpertCache::enable_lending`].
    pub(crate) fn home_mut(&mut self) -> &mut MoeWeights {
        Rc::get_mut(&mut self.home).expect("weights change only while the model loads")
    }

    /// What passes read from now on, `None` for the layer's own weights. Cannot
    /// fail: it follows a move the service thread has already made.
    fn set(&self, bound: Option<Rc<MoeWeights>>) {
        *self.lent.borrow_mut() = bound;
    }

    fn unbind(&self) {
        self.set(None);
    }
}

/// One lent buffer per region.
struct Block([Tensor; GGUF_REGIONS]);

impl Block {
    fn new(ctx: &MetalContext, lens: [usize; GGUF_REGIONS], n: usize) -> Result<Self> {
        let region = |r: usize| Tensor::uninit(ctx, &[n * lens[r]], DType::I8);
        Ok(Self([region(0)?, region(1)?, region(2)?]))
    }

    fn bytes(&self) -> usize {
        self.0.iter().map(Tensor::byte_len).sum()
    }

    fn pointers(&self, lens: [usize; GGUF_REGIONS]) -> GgufSlabPointers {
        GgufSlabPointers {
            regions: [0, 1, 2].map(|r| self.0[r].contents_ptr() as usize),
            lens,
        }
    }

    fn weights(&self, home: &MoeWeights) -> Result<MoeWeights> {
        let mut w = home.clone();
        let stacks = [&mut w.expert_gate, &mut w.expert_up, &mut w.expert_down];
        for (stack, t) in stacks.into_iter().zip(&self.0) {
            let LinearWeights::Gguf(g) = stack else {
                anyhow::bail!("only GGUF experts move to a block");
            };
            let [q] = g.parts.as_mut_slice() else {
                anyhow::bail!("an expert stack of {} parts", g.parts.len());
            };
            q.rows = t.byte_len() / q.row_bytes;
            q.t = t.clone();
        }
        Ok(w)
    }
}

/// `LILY_EXPERT_LEND=0` turns lending off.
pub(crate) fn lending_enabled() -> bool {
    std::env::var_os("LILY_EXPERT_LEND").is_none_or(|v| v != "0")
}

/// Bytes that the buffers of one [`ExpertLender::make_room_beside`] may take
/// over their lengths: 64 of them, each rounded up to a 16 KiB page.
const ROUNDING: u64 = 1 << 20;

struct Lendable {
    layer: usize,
    lens: [usize; GGUF_REGIONS],
    moe: LendableMoe,
}

/// Lends KV memory that is not allocated yet to the expert cache, and takes it
/// back before it is needed. The context's allocation count is the only
/// account, so whoever allocates GPU memory after the load asks for room first:
/// [`Self::make_room`] for KV caches, [`Self::make_room_beside`] for the rest.
pub(crate) struct ExpertLender {
    link: Rc<ExpertCacheLink>,
    experts: usize,
    slab_slots: usize,
    /// In lending order; the first `lent.len()` have a block.
    layers: Vec<Lendable>,
    lent: RefCell<Vec<Block>>,
    /// GPU bytes the load planned with a session at its longest context.
    ceiling: Cell<u64>,
    /// Bytes kept free beside the KV caches: a session's checkpoints.
    margin: u64,
}

impl ExpertLender {
    fn fits(&self, ctx: &MetalContext, bytes: u64) -> bool {
        let used = ctx.current_allocated() as u64;
        used.saturating_add(bytes) <= self.ceiling.get()
    }

    /// Brings to rest all that reads the experts, so that they can move. Passes
    /// encoded ahead are given up: they name the buffers as they are now, and
    /// the service thread would wait for the first of their requests before it
    /// takes a loan.
    fn rest(&self, ctx: &MetalContext) -> Result<()> {
        ctx.wait_idle()?;
        self.link.cancel_unserved();
        ctx.outdate_detached();
        Ok(())
    }

    pub(crate) fn lent_bytes(&self) -> usize {
        self.lent.borrow().iter().map(Block::bytes).sum()
    }

    /// Lends blocks as long as one fits with `growth` bytes left free, which
    /// the caller expects its KV caches to take soon.
    pub(crate) fn lend(&self, ctx: &MetalContext, growth: u64) -> Result<()> {
        let started = std::time::Instant::now();
        let before = self.lent.borrow().len();
        let free = growth.saturating_add(self.margin);
        for next in &self.layers[before..] {
            let bytes = self.experts * next.lens.iter().sum::<usize>();
            if !self.fits(ctx, free.saturating_add(bytes as u64)) {
                break;
            }
            self.rest(ctx)?;
            let Ok(block) = Block::new(ctx, next.lens, self.experts) else {
                // The device gives less than the load planned, so that is what
                // there is, for the KV caches too.
                self.ceiling.set(ctx.current_allocated() as u64);
                break;
            };
            // The service thread writes to the block from the moment it takes the
            // address until it gives the layer back. Whatever can fail comes
            // first, so that no error drops the block under it.
            let bound = Rc::new(block.weights(&next.moe.home)?);
            let op = BorrowControl::Lend(next.layer, block.pointers(next.lens));
            let BorrowReply::Moved = self.link.service.send_control(op)? else {
                break;
            };
            next.moe.set(Some(bound));
            self.lent.borrow_mut().push(block);
        }
        self.report(before, started);
        Ok(())
    }

    /// Takes back as many blocks as it needs for the KV caches to take `bytes`
    /// more, with the margin still free. The caller allocates them next.
    pub(crate) fn make_room(&self, ctx: &MetalContext, bytes: u64) -> Result<()> {
        self.take_back(ctx, bytes.saturating_add(self.margin))
    }

    /// [`Self::make_room`] for `bytes` that are no KV cache: a checkpoint, or
    /// scratch that grows. They may use the margin, so the checkpoints it was
    /// planned for take no block; those of a second session do. `u64::MAX`
    /// takes back every block.
    pub(crate) fn make_room_beside(
        &self,
        ctx: &MetalContext,
        bytes: u64,
    ) -> Result<()> {
        self.take_back(ctx, bytes.saturating_add(ROUNDING))
    }

    fn take_back(&self, ctx: &MetalContext, bytes: u64) -> Result<()> {
        let started = std::time::Instant::now();
        let before = self.lent.borrow().len();
        for last in self.layers[..before].iter().rev() {
            if self.fits(ctx, bytes) {
                break;
            }
            // A pass in flight may read the block, and is served by the thread
            // that empties it.
            self.rest(ctx)?;
            self.link.service.send_control(BorrowControl::Reclaim(last.layer))?;
            last.moe.unbind();
            self.lent.borrow_mut().pop();
        }
        self.report(before, started);
        Ok(())
    }

    fn report(&self, before: usize, started: std::time::Instant) {
        let now = self.lent.borrow().len();
        if now != before {
            eprintln!(
                "expert cache: {now} layers lent idle KV memory ({:.2} GiB, were {before}): {} expert slots, moved in {} ms",
                self.lent_bytes() as f64 / (1u64 << 30) as f64,
                // A lent layer has all its experts' slots.
                self.slab_slots + now * self.experts,
                started.elapsed().as_millis(),
            );
        }
    }
}

impl ExpertCache {
    /// Lets the KV caches lend their unused memory to a served GGUF cache:
    /// `ceiling` GPU bytes are planned in all, `margin` of them for neither.
    /// `moe` gives a layer's weights as its passes read them. Not beside an
    /// [`ExpertBorrowManager`], which drops slots of the slab as the KV caches
    /// grow: a cache has one or the other. Fails while a layer has a block, which
    /// only the present lender can take back.
    pub(crate) fn enable_lending<'a>(
        &mut self,
        ceiling: u64,
        margin: u64,
        moe: impl Fn(usize) -> &'a LendableMoe,
    ) -> Result<()> {
        let CacheSlab::Gguf { buckets, layer_bucket } = &self.slab else {
            return Ok(());
        };
        if self.borrow_active {
            return Ok(());
        }
        let lent = self.lender.as_ref().map_or(0, |l| l.lent.borrow().len());
        ensure!(lent == 0, "{lent} layers still have a block");
        let layers = self.lend_order.iter().map(|&layer| Lendable {
            layer,
            lens: buckets[layer_bucket[layer].0].region_lens,
            moe: moe(layer).clone(),
        });
        self.lender = Some(Rc::new(ExpertLender {
            link: self.link.clone(),
            experts: self.experts,
            slab_slots: self.n_slots,
            layers: layers.collect(),
            lent: RefCell::default(),
            ceiling: Cell::new(ceiling),
            margin,
        }));
        Ok(())
    }

    pub(crate) fn lender(&self) -> Option<&Rc<ExpertLender>> {
        self.lender.as_ref()
    }
}

/// Runs a loan operation on the service thread.
///
/// # Safety
///
/// The GPU is at rest; `tables` are live `U32 [experts]` buffers by layer; a
/// block lent lives until it is reclaimed.
pub(super) unsafe fn execute_loan(
    op: BorrowControl,
    runtimes: &mut [GgufBucketRuntime],
    layer_bucket: &[(usize, usize)],
    pool: &rayon::ThreadPool,
    tables: &[usize],
    experts: usize,
    tick: u64,
) -> Result<BorrowReply> {
    let (layer, slab) = match op {
        BorrowControl::Lend(layer, slab) => (layer, Some(slab)),
        BorrowControl::Reclaim(layer) => (layer, None),
        _ => anyhow::bail!("not a loan"),
    };
    let (b, l) = layer_bucket[layer];
    let bucket = &mut runtimes[b];
    let layers = bucket.layers.clone();
    // SAFETY: as documented.
    let mut set = |l: usize, expert: usize, slot: u32| unsafe {
        set_entry(tables, experts, layers[l], expert, slot)
    };
    if let Some(pf) = bucket.prefetcher.as_mut() {
        drain_prefetcher_for_borrow(
            pf,
            layers.len(),
            experts,
            &mut bucket.policy,
            &mut set,
        );
    }
    // SAFETY: as documented, and the prefetches were just drained.
    unsafe {
        match slab {
            Some(slab) => bucket.lend(pool, l, slab, experts, &mut set)?,
            None => bucket.reclaim(pool, l, tick, &mut set)?,
        }
    }
    Ok(BorrowReply::Moved)
}
