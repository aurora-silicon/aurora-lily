use super::{
    CachedImage, agreement, boundary_position, common_prefix_len,
    decode_checkpoints_within, images_within, last_user_turn, next_write,
    resume_position, shared_prefix,
};

/// No images: the lineages are text.
const TEXT: &[CachedImage] = &[];

/// An image of `len` placeholders at `start` (a `(2, 2 * len)` grid) whose
/// pixel digest is `seed` repeated.
fn image(start: usize, len: usize, seed: u8) -> CachedImage {
    CachedImage { start, len, grid_h: 2, grid_w: 2 * len, digest: [seed; 32] }
}

/// A prompt of `before` text tokens, `len` placeholders (id 99) and `after`
/// text tokens, distinct from `text_prompt`'s tokens only where asked.
fn image_prompt(before: usize, len: usize, after: &[u32]) -> Vec<u32> {
    (1..=before as u32)
        .chain(std::iter::repeat_n(99, len))
        .chain(after.iter().copied())
        .collect()
}

#[test]
fn a_write_ahead_counts_the_sessions_in_flight_as_taken() {
    let sessions = [(3, true), (3, true)];
    // Budget 20, 6 of it resident: room for a new session of 3.
    assert_eq!(next_write(20, 6, 3, sessions), None);
    // Running requests hold 12 more: the first eviction would write.
    assert_eq!(next_write(20, 6 + 12, 3, sessions), Some(0));
    // Already on disk, its eviction is a drop that makes the room ...
    assert_eq!(next_write(20, 6 + 12, 3, [(3, false), (3, true)]), None);
    // ... unless the new session is larger than that.
    assert_eq!(next_write(20, 6 + 12, 6, [(3, false), (3, true)]), Some(1));
    // Over budget, as rows grow past their estimate.
    assert_eq!(next_write(20, 25, 3, sessions), Some(0));
    // The first drop only pays part of what is over: 22 of 20 are taken.
    assert_eq!(next_write(20, 25, 3, [(3, false), (3, true)]), Some(1));
    // A drop that pays it all and makes the room is enough.
    assert_eq!(next_write(20, 25, 3, [(8, false), (3, true)]), None);
}

#[test]
fn agreement_is_the_longest_prefix_over_all_lineages_capped_below_the_prompt_end() {
    let prompt = [1, 2, 3, 4, 5];
    let gpu: &[u32] = &[1, 2, 9, 9];
    let disk: &[u32] = &[1, 2, 3, 7, 7, 7];
    // The disk lineage agrees further, and its tail is what it continued with.
    assert_eq!(
        agreement(&prompt, TEXT, [(gpu, TEXT), (disk, TEXT)]),
        (3, vec![7, 7, 7])
    );
    // Order does not matter.
    assert_eq!(
        agreement(&prompt, TEXT, [(disk, TEXT), (gpu, TEXT)]),
        (3, vec![7, 7, 7])
    );
    // A lineage that contains the whole prompt: capped at prompt_len - 1 like
    // every resume position, tail starts at the cap.
    assert_eq!(
        agreement(&prompt, TEXT, [(&[1, 2, 3, 4, 5, 6][..], TEXT)]),
        (4, vec![5, 6])
    );
    // Nothing shared, or no lineages at all.
    assert_eq!(agreement(&prompt, TEXT, [(&[8, 8][..], TEXT)]), (0, vec![]));
    assert_eq!(
        agreement(&prompt, TEXT, std::iter::empty::<(&[u32], &[CachedImage])>()),
        (0, vec![])
    );
    // The tail is bounded.
    let long: Vec<u32> = std::iter::once(1).chain(std::iter::repeat_n(4, 40)).collect();
    let (pos, tail) = agreement(&prompt, TEXT, [(long.as_slice(), TEXT)]);
    assert_eq!((pos, tail.len()), (1, 16));
}

#[test]
fn agreement_with_images_stops_at_a_different_image_and_the_boundary_follows() {
    // Two agent runs share a 4-token preamble and a 6-placeholder image,
    // then ask different questions.
    let a = image_prompt(4, 6, &[20, 21, 22, 23]);
    let b = image_prompt(4, 6, &[30, 31, 32, 33]);
    let same = [image(4, 6, 1)];
    let other = [image(4, 6, 2)];
    // Same image: they agree through the image, up to the question.
    assert_eq!(agreement(&b, &same, [(a.as_slice(), &same[..])]).0, 10);
    // A different screenshot in the same place: the agreement ends where
    // the image starts, whatever the identical tokens say.
    assert_eq!(agreement(&b, &other, [(a.as_slice(), &same[..])]).0, 4);
    // The durable boundary is the agreement, so a shared preamble plus a
    // shared image is materialised after the image and a different image
    // before it.
    assert_eq!(boundary_position(10, 0, b.len(), 4, false, None), Some(10));
    assert_eq!(boundary_position(4, 0, b.len(), 4, false, None), Some(4));
    assert_eq!(boundary_position(4, 0, b.len(), 5, false, None), None);
}

#[test]
fn boundary_rule_materialises_only_a_long_unresumed_agreement() {
    // Two runs shared 2 000 tokens, nothing was resumable: materialise there.
    assert_eq!(boundary_position(2000, 0, 3000, 1024, false, None), Some(2000));
    // Below the threshold: not worth a disk entry.
    assert_eq!(boundary_position(900, 0, 3000, 1024, false, None), None);
    // Threshold 0 disables the feature entirely.
    assert_eq!(boundary_position(2000, 0, 3000, 0, false, None), None);
    // A pure extension (one growing conversation): agreement == reused.
    assert_eq!(boundary_position(2000, 2000, 3000, 1024, false, None), None);
    // Resumed past the agreement never happens, but must not materialise.
    assert_eq!(boundary_position(2000, 2500, 3000, 1024, false, None), None);
    // The agreement may sit at the last feedable position ...
    assert_eq!(boundary_position(2999, 0, 3000, 1024, false, None), Some(2999));
    // ... but never at or past the prompt end (a token must remain to feed).
    assert_eq!(boundary_position(3000, 0, 3000, 1024, false, None), None);
    assert_eq!(boundary_position(1, 0, 0, 1, false, None), None);
    // Exactly the threshold counts.
    assert_eq!(boundary_position(1024, 0, 3000, 1024, false, None), Some(1024));
    // The threshold is measured from the resume position: a turn that
    // resumed at 74 000 and diverged 240 tokens later is an ordinary fork
    // inside one conversation, not a shared preamble.
    assert_eq!(boundary_position(74_240, 74_000, 90_000, 1024, false, None), None);
    assert_eq!(boundary_position(75_023, 74_000, 90_000, 1024, false, None), None);
    assert_eq!(
        boundary_position(75_024, 74_000, 90_000, 1024, false, None),
        Some(75_024)
    );
    // A resume that cut its session back in place never materialises: the
    // agreement lies inside the re-sent turn, however far past the resume
    // (a divergence 7 500 tokens into an answer, resumed at a checkpoint
    // 3 000 tokens before it).
    assert_eq!(boundary_position(75_024, 74_000, 90_000, 1024, true, None), None);
    assert_eq!(boundary_position(83_000, 80_000, 90_000, 1024, true, None), None);
}

/// `<|im_start|>user\n` as Qwen3.8-Flash-Next tokenizes it (the golden
/// prompts' ids).
const USER: [u32; 3] = [248_045, 846, 198];

#[test]
fn the_last_user_turn_is_found_after_its_complete_opener() {
    // system turn, user turn "a b", assistant, user turn "c".
    let tokens: Vec<u32> = [
        &[248_045, 8678, 198, 1, 2, 248_046, 198][..],
        &USER[..],
        &[10, 11, 248_046, 198, 248_045, 74_455, 198, 12, 248_046, 198][..],
        &USER[..],
        &[20][..],
    ]
    .concat();
    assert_eq!(last_user_turn(&tokens, &USER), Some(tokens.len() - 1));
    // Cut inside the second opener: the first user turn's content start.
    assert_eq!(last_user_turn(&tokens[..tokens.len() - 2], &USER), Some(10));
    assert_eq!(last_user_turn(&tokens[..10], &USER), Some(10));
    assert_eq!(last_user_turn(&tokens[..9], &USER), None);
    assert_eq!(last_user_turn(&tokens, &[]), None);
}

#[test]
fn the_durable_boundary_snaps_back_to_where_the_user_message_begins() {
    // The case from the server log: a 15 649-token preamble ending in
    // `<|im_start|>user\n`, two tasks sharing their first 40 words.
    assert_eq!(
        boundary_position(15_689, 0, 30_000, 1024, false, Some(15_649)),
        Some(15_649)
    );
    // No user turn opened before the agreement: the agreement, as before.
    assert_eq!(boundary_position(15_689, 0, 30_000, 1024, false, None), Some(15_689));
    // The snap lands exactly on the agreement when that is where the
    // message begins.
    assert_eq!(
        boundary_position(15_649, 0, 30_000, 1024, false, Some(15_649)),
        Some(15_649)
    );
    // A user turn too close to the resume position to be worth an entry is
    // not snapped to; the agreement, far enough out, still is the boundary.
    assert_eq!(
        boundary_position(16_000, 14_500, 30_000, 1024, false, Some(15_000)),
        Some(16_000)
    );
    // Exactly the threshold counts, as for the agreement.
    assert_eq!(
        boundary_position(16_000, 14_000, 30_000, 1024, false, Some(15_024)),
        Some(15_024)
    );
    // A position past the agreement is never used.
    assert_eq!(
        boundary_position(15_689, 0, 30_000, 1024, false, Some(15_700)),
        Some(15_689)
    );
    // The rules that refuse an entry still win: a cut back, a short
    // agreement, the feature off.
    assert_eq!(boundary_position(15_689, 0, 30_000, 1024, true, Some(15_649)), None);
    assert_eq!(boundary_position(900, 0, 30_000, 1024, false, Some(600)), None);
    assert_eq!(boundary_position(15_689, 0, 30_000, 0, false, Some(15_649)), None);
}

#[test]
fn common_prefix_length() {
    assert_eq!(common_prefix_len(&[1, 2, 3], &[1, 2, 4]), 2);
    assert_eq!(common_prefix_len(&[1, 2], &[1, 2, 3]), 2);
    assert_eq!(common_prefix_len(&[], &[1]), 0);
    assert_eq!(common_prefix_len(&[5], &[1]), 0);
}

#[test]
fn text_only_lineages_share_exactly_their_token_prefix() {
    // `shared_prefix` without spans is `common_prefix_len`.
    assert_eq!(shared_prefix(&[1, 2, 3], TEXT, &[1, 2, 4], TEXT), 2);
    assert_eq!(shared_prefix(&[1, 2], TEXT, &[1, 2, 3], TEXT), 2);
    assert_eq!(shared_prefix(&[], TEXT, &[1], TEXT), 0);
    assert_eq!(shared_prefix(&[5], TEXT, &[1], TEXT), 0);
}

#[test]
fn shared_prefix_cuts_at_the_first_image_the_other_lineage_does_not_match() {
    let a = image_prompt(3, 4, &[10, 11, 12]);
    let b = image_prompt(3, 4, &[10, 11, 13]);
    let one = [image(3, 4, 1)];
    let two = [image(3, 4, 2)];
    // Identical tokens, different digests: cut at the span start.
    assert_eq!(shared_prefix(&a, &one, &a, &two), 3);
    // Equal digests share fully (the tokens decide).
    assert_eq!(shared_prefix(&a, &one, &a, &one), a.len());
    assert_eq!(shared_prefix(&a, &one, &b, &one), 9);
    // The same pixels at another position, or another grid or length for
    // the same pixels, is a different span too.
    assert_eq!(shared_prefix(&a, &one, &a, &[image(2, 4, 1)]), 2);
    let mut wider = image(3, 4, 1);
    wider.grid_h = 4;
    wider.grid_w = 4;
    assert_eq!(shared_prefix(&a, &one, &a, &[wider]), 3);
    // A lineage without a span where the other has one: the placeholders
    // are identical tokens, but only one side has an image there.
    assert_eq!(shared_prefix(&a, &one, &a, TEXT), 3);
    assert_eq!(shared_prefix(&a, TEXT, &a, &one), 3);
    // A span straddling the token divergence point: the tokens diverge
    // inside the placeholders (one image is longer), so neither span
    // matches the other and the cut lands at the span start.
    let longer = image_prompt(3, 6, &[10]);
    assert_eq!(common_prefix_len(&a, &longer), 7);
    assert_eq!(shared_prefix(&a, &one, &longer, &[image(3, 6, 1)]), 3);
    // Spans past the token divergence never matter.
    let c = image_prompt(2, 4, &[10]);
    assert_eq!(shared_prefix(&a, &one, &c, &[image(2, 4, 1)]), 2);
    // Several images: the earliest mismatch decides, in either lineage.
    let d = image_prompt(2, 2, &[5, 99, 99, 99, 99, 6]);
    let d_images = [image(2, 2, 1), image(5, 4, 2)];
    assert_eq!(shared_prefix(&d, &d_images, &d, &d_images), d.len());
    assert_eq!(shared_prefix(&d, &d_images, &d, &[image(2, 2, 1), image(5, 4, 3)]), 5);
    assert_eq!(shared_prefix(&d, &d_images, &d, &[image(2, 2, 7), image(5, 4, 2)]), 2);
    assert_eq!(shared_prefix(&d, &d_images, &d, &[image(2, 2, 1)]), 5);
    assert_eq!(shared_prefix(&d, &[image(2, 2, 1)], &d, &d_images), 5);
}

#[test]
fn images_within_keeps_the_spans_that_end_inside_the_prefix() {
    let images = [image(2, 2, 1), image(5, 4, 2)];
    assert_eq!(images_within(&images, 10), images.to_vec());
    assert_eq!(images_within(&images, 9), images.to_vec());
    assert_eq!(images_within(&images, 8), vec![image(2, 2, 1)]);
    assert_eq!(images_within(&images, 4), vec![image(2, 2, 1)]);
    assert_eq!(images_within(&images, 3), vec![]);
    assert_eq!(images_within(TEXT, 3), vec![]);
}

#[test]
fn resume_rule_prefers_live_end_then_checkpoints() {
    let resume =
        |tokens: &[u32], checkpoints: &[usize], live_end: bool, prompt: &[u32]| {
            resume_position(tokens, TEXT, checkpoints, live_end, prompt, TEXT)
        };
    // Strict prefix: the live end, when resumable.
    assert_eq!(resume(&[1, 2, 3], &[2, 3], true, &[1, 2, 3, 4]), Some(3));
    // Live end not resumable (a disk entry without one): latest checkpoint.
    assert_eq!(resume(&[1, 2, 3], &[2], false, &[1, 2, 3, 4]), Some(2));
    // Divergence after 2: the checkpoint at 2 (not 3).
    assert_eq!(resume(&[1, 2, 3, 4], &[2, 3], true, &[1, 2, 9, 9]), Some(2));
    // Identical prompt: never the last token.
    assert_eq!(resume(&[1, 2, 3], &[2, 3], true, &[1, 2, 3]), Some(2));
    // Nothing shared, or nothing usable.
    assert_eq!(resume(&[5, 6], &[2], true, &[1, 2, 3]), None);
    assert_eq!(resume(&[1, 2, 3], &[3], true, &[1, 2, 9]), None);
}

#[test]
fn resume_rule_with_images_never_reuses_another_images_placeholders() {
    // A served prompt: 3 text tokens, a 4-placeholder image, a question;
    // its checkpoint sits at prompt_len - 1, and there is one at 2 too.
    let served = image_prompt(3, 4, &[10, 11, 12]);
    let ckpts = [2, served.len() - 1];
    let mine = [image(3, 4, 1)];
    // The same image and a longer question: a strict prefix, the live end.
    let extended = image_prompt(3, 4, &[10, 11, 12, 13, 14]);
    assert_eq!(
        resume_position(&served, &mine, &ckpts, true, &extended, &mine),
        Some(served.len())
    );
    // The same image, another question: the checkpoint before the question.
    let other_q = image_prompt(3, 4, &[10, 11, 20, 21]);
    assert_eq!(
        resume_position(&served, &mine, &ckpts, true, &other_q, &mine),
        Some(served.len() - 1)
    );
    // Another screenshot, identical tokens: only the checkpoint before the
    // image is usable, never one inside or after it.
    let theirs = [image(3, 4, 2)];
    assert_eq!(
        resume_position(&served, &mine, &ckpts, true, &served, &theirs),
        Some(2)
    );
    assert_eq!(
        resume_position(&served, &mine, &ckpts, true, &extended, &theirs),
        Some(2)
    );
    // Without a checkpoint before the image there is nothing to resume from.
    let late = [served.len() - 1];
    assert_eq!(resume_position(&served, &mine, &late, true, &extended, &theirs), None);
    // A text prompt whose tokens happen to spell the placeholders (which
    // the API refuses anyway) is not the image either.
    assert_eq!(resume_position(&served, &mine, &ckpts, true, &served, TEXT), Some(2));
    // A durable entry ending exactly at the image start is resumable there
    // for both screenshots: it holds no image.
    let durable = &served[..3];
    assert_eq!(resume_position(durable, TEXT, &[3], true, &served, &mine), Some(3));
    assert_eq!(resume_position(durable, TEXT, &[3], true, &served, &theirs), Some(3));
    // And one ending after the image is resumable only for the same one.
    let durable = &served[..8];
    assert_eq!(resume_position(durable, &mine, &[8], true, &served, &mine), Some(8));
    assert_eq!(resume_position(durable, &mine, &[8], true, &served, &theirs), None);
}

/// What admission budgets a newcomer's decode for: one checkpoint per whole
/// interval of its growth, at most `max` held, none with them off.
#[test]
fn a_generation_holds_one_decode_checkpoint_per_interval_up_to_the_maximum() {
    // Off: no interval, or nothing may be held.
    assert_eq!(decode_checkpoints_within(0, 4, 8192), 0);
    assert_eq!(decode_checkpoints_within(2048, 0, 8192), 0);
    // Less than one interval: none is due yet.
    assert_eq!(decode_checkpoints_within(2048, 4, 0), 0);
    assert_eq!(decode_checkpoints_within(2048, 4, 2047), 0);
    // Exactly at a multiple: the one at the window's end counts.
    assert_eq!(decode_checkpoints_within(2048, 4, 2048), 1);
    assert_eq!(decode_checkpoints_within(2048, 4, 4095), 1);
    assert_eq!(decode_checkpoints_within(2048, 4, 4096), 2);
    // The defaults over the admission's 8 192-token growth: all four.
    assert_eq!(decode_checkpoints_within(2048, 4, 8192), 4);
    // More intervals than may be held: thinning keeps it at the maximum.
    assert_eq!(decode_checkpoints_within(2048, 4, 8193), 4);
    assert_eq!(decode_checkpoints_within(100, 4, 100_000), 4);
    assert_eq!(decode_checkpoints_within(1, 3, usize::MAX), 3);
}

// --- the store, with a model whose state lives in host memory -----------------

mod store {
    use std::cell::Cell;
    use std::io::Read;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Duration;

    use anyhow::{Result, bail};

    use super::super::{
        Acquired, DecodeCheckpoints, DiskCopy, Evictions, Lineage, Lineages,
        SessionStore,
    };
    use crate::disk::DiskStore;
    use lily::engine::{
        DecodeStateApi, Draw, FileRegion, LanguageModel, LoadOptions, ScratchApi,
        Segment, SnapshotApi,
    };
    use lily::generate::DecodeCheckpointer;
    use lily::metal::{EncodedPass, MetalContext};
    use lily::tensor::Tensor;

    /// Budget bytes per token of capacity: a 300-token session is 300 000.
    const BYTES_PER_TOKEN: usize = 1000;

    /// A decode state that keeps one byte per fed token (the token id, cut
    /// to a byte) and a rolling hash of them as its "recurrent" part, so a
    /// restored session can be checked for exactly what it held.
    struct State {
        data: Vec<u8>,
        recurrent: u64,
        capacity: usize,
    }

    /// Where the fake model can meet a GPU fault.
    #[derive(Clone, Copy, PartialEq)]
    enum FaultAt {
        NewState,
        Restore,
    }

    thread_local! {
        /// The GPU fails there the next time this thread gets to it.
        static FAULT_AT: Cell<Option<FaultAt>> = const { Cell::new(None) };
        /// How often this thread read a session's per-token caches.
        static PREFIX_READS: Cell<usize> = const { Cell::new(0) };
    }

    /// GPU work at `at`: fails on a context with a fault.
    fn gpu_work(ctx: &MetalContext, at: FaultAt) -> Result<()> {
        if FAULT_AT.get() == Some(at) {
            FAULT_AT.set(None);
            ctx.inject_fault("injected");
        }
        ctx.wake()
    }

    struct Snap {
        pos: usize,
        recurrent: u64,
        /// What it reports as its GPU bytes: 0 from the state and the disk
        /// (the store's budget tests count the per-token caches only).
        size: usize,
    }

    fn snap_bytes(pos: usize, recurrent: u64) -> Vec<u8> {
        let mut bytes = (pos as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&recurrent.to_le_bytes());
        bytes
    }

    impl SnapshotApi for Snap {
        fn pos(&self) -> usize {
            self.pos
        }
        fn bytes(&self) -> usize {
            self.size
        }
        fn layout(&self) -> Result<Vec<Segment>> {
            Ok(vec![Segment::Bytes(snap_bytes(self.pos, self.recurrent))])
        }
    }

    impl State {
        fn feed(&mut self, tokens: &[u32]) {
            for &t in tokens {
                self.data.push(t as u8);
                self.recurrent = self.recurrent.wrapping_mul(31).wrapping_add(t.into());
            }
            self.capacity = self.capacity.max(self.data.len());
        }
    }

    impl DecodeStateApi for State {
        type Snapshot = Snap;
        fn pos(&self) -> usize {
            self.data.len()
        }
        fn advance(&mut self, _: usize) {}
        fn reset(&mut self) -> Result<()> {
            self.data.clear();
            Ok(())
        }
        fn capacity(&self) -> usize {
            self.capacity
        }
        fn ensure_capacity(&mut self, _: &MetalContext, tokens: usize) -> Result<()> {
            self.capacity = self.capacity.max(tokens);
            Ok(())
        }
        fn bytes(&self) -> usize {
            self.capacity * BYTES_PER_TOKEN
        }
        fn snapshot(&self, _: &MetalContext) -> Result<Snap> {
            Ok(Snap { pos: self.data.len(), recurrent: self.recurrent, size: 0 })
        }
        fn restore(&mut self, ctx: &MetalContext, snapshot: &Snap) -> Result<()> {
            gpu_work(ctx, FaultAt::Restore)?;
            self.data.truncate(snapshot.pos);
            self.recurrent = snapshot.recurrent;
            Ok(())
        }
        fn copy_prefix_from(
            &mut self,
            _: &MetalContext,
            from: &Self,
            tokens: usize,
        ) -> Result<()> {
            self.data = from.data[..tokens].to_vec();
            Ok(())
        }
        fn prefix_layout(&self, tokens: usize) -> Result<Vec<Segment>> {
            Ok(vec![Segment::host(&self.data[..tokens])])
        }
        fn live_layout(&self) -> Result<Vec<Segment>> {
            Ok(vec![Segment::Bytes(snap_bytes(self.data.len(), self.recurrent))])
        }
        fn read_prefix(
            &mut self,
            _: &MetalContext,
            written: usize,
            tokens: usize,
            r: &mut dyn Read,
        ) -> Result<()> {
            PREFIX_READS.set(PREFIX_READS.get() + 1);
            let mut all = vec![0u8; written];
            r.read_exact(&mut all)?;
            self.data = all[..tokens].to_vec();
            self.capacity = self.capacity.max(tokens);
            Ok(())
        }
        fn prefix_fill(
            &mut self,
            _: &MetalContext,
            written: usize,
            tokens: usize,
        ) -> Result<Vec<FileRegion>> {
            self.data = vec![0; tokens];
            self.capacity = self.capacity.max(tokens);
            Ok(vec![FileRegion::new(&mut self.data, (written - tokens) as u64)])
        }
    }

    struct Scratch;

    impl ScratchApi for Scratch {
        fn next_token(&self) -> &Tensor {
            unreachable!("no decoding in these tests")
        }
        fn logits(&self) -> &Tensor {
            unreachable!("no decoding in these tests")
        }
        fn begin_request(&self) {}
    }

    struct Model;

    impl lily::engine::ModelState for Model {
        type State = State;
        type Scratch = Scratch;
    }

    impl lily::engine::MemoryPolicy for Model {
        fn bytes_per_token(&self) -> usize {
            BYTES_PER_TOKEN
        }
    }

    impl lily::engine::Persistence for Model {
        fn read_snapshot(&self, _: &MetalContext, r: &mut dyn Read) -> Result<Snap> {
            let mut b = [0u8; 16];
            r.read_exact(&mut b)?;
            Ok(Snap {
                pos: u64::from_le_bytes(b[..8].try_into()?) as usize,
                recurrent: u64::from_le_bytes(b[8..].try_into()?),
                size: 0,
            })
        }
    }

    impl lily::engine::Prefill for Model {
        fn prefill(
            &self,
            _: &MetalContext,
            _: &mut State,
            _: &mut Scratch,
            _: &[u32],
            _: Option<Draw<'_>>,
        ) -> Result<()> {
            bail!("not in these tests")
        }
    }

    impl lily::engine::Scheduling for Model {}

    impl lily::engine::Speculation for Model {}

    impl LanguageModel for Model {
        const MODEL_ID: &'static str = "fake";
        fn load(_: &MetalContext, _: &Path, _: &LoadOptions) -> Result<Self> {
            Ok(Self)
        }
        fn max_position_embeddings(&self) -> usize {
            0
        }
        fn eos_token_ids(&self) -> Vec<u32> {
            Vec::new()
        }
        fn vocab_size(&self) -> usize {
            256
        }
        fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<State> {
            // Without GPU work, as here, it succeeds even after a fault.
            if FAULT_AT.get() == Some(FaultAt::NewState) {
                gpu_work(ctx, FaultAt::NewState)?;
            }
            Ok(State { data: Vec::new(), recurrent: 0, capacity })
        }
        fn new_scratch_with_capacity(
            &self,
            _: &MetalContext,
            _: usize,
        ) -> Result<Scratch> {
            Ok(Scratch)
        }
        fn prepare_step_inputs(
            &self,
            _: &mut State,
            _: &Scratch,
            _: u32,
        ) -> Result<()> {
            bail!("not in these tests")
        }
        fn encode_decode_step<'a>(
            &self,
            _: &'a MetalContext,
            _: &State,
            _: &Scratch,
            _: usize,
            _: usize,
            _: Draw<'_>,
        ) -> Result<EncodedPass<'a>> {
            bail!("not in these tests")
        }
    }

    struct Fixture {
        ctx: MetalContext,
        store: SessionStore<Model>,
        root: PathBuf,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            self.store.drop_all();
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// A store of `budget` bytes over a fresh disk tier; the write ahead on
    /// with `floor` bytes when given.
    fn fixture(tag: &str, budget: usize, floor: Option<usize>) -> Fixture {
        let root = std::env::temp_dir()
            .join(format!("lily-session-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let disk = DiskStore::open(&root, "fake", 1 << 30, 0).expect("disk");
        let mut store = SessionStore::new(budget, 16, 3).with_disk(disk);
        if let Some(floor) = floor {
            store = store.with_write_ahead(floor);
        }
        Fixture { ctx: MetalContext::new().expect("metal"), store, root }
    }

    /// A prompt of `len` tokens whose ids start at `seed` (distinct seeds,
    /// distinct lineages).
    fn prompt(seed: u32, len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| seed * 1000 + i).collect()
    }

    /// What the engine does with a request: acquire, feed the rest of the
    /// prompt with a checkpoint at `n - 1`, release. Returns the acquire
    /// and what the release evicted.
    fn serve(f: &mut Fixture, prompt: &[u32]) -> (Acquired<Model>, Evictions) {
        serve_then(f, prompt, |_| {})
    }

    /// [`serve`] with `check` run on the store right after the acquire.
    fn serve_then(
        f: &mut Fixture,
        prompt: &[u32],
        check: impl FnOnce(&SessionStore<Model>),
    ) -> (Acquired<Model>, Evictions) {
        serve_keyed(f, prompt, None, check)
    }

    /// [`serve_then`] for a request with a `cache_key`.
    fn serve_keyed(
        f: &mut Fixture,
        prompt: &[u32],
        cache_key: Option<&str>,
        check: impl FnOnce(&SessionStore<Model>),
    ) -> (Acquired<Model>, Evictions) {
        let n = prompt.len();
        let mut acquired =
            f.store.acquire(&f.ctx, &Model, prompt, &[], cache_key).expect("acquire");
        check(&f.store);
        let reused = acquired.reused;
        let mut session = std::mem::replace(
            &mut acquired.session,
            super::super::Session::new(
                State { data: vec![], recurrent: 0, capacity: 0 },
                Lineage { id: 0, created_ms: 0 },
            ),
        );
        assert_eq!(session.state.pos(), reused);
        session.state.feed(&prompt[reused..n - 1]);
        let snapshot = session.state.snapshot(&f.ctx).expect("snapshot");
        session.add_checkpoint(snapshot);
        session.state.feed(&prompt[n - 1..]);
        session.tokens.truncate(reused);
        session.tokens.extend_from_slice(&prompt[reused..]);
        let released = f.store.release(&f.ctx, session, &[], cache_key);
        (acquired, released)
    }

    /// Runs the write ahead until nothing is in flight; returns how many
    /// writes finished.
    fn settle(f: &mut Fixture) -> usize {
        let before = f.store.disk().map_or(0, DiskStore::len);
        while f.store.write_ahead(&f.ctx) {
            std::thread::sleep(Duration::from_millis(1));
        }
        f.store.disk().map_or(0, DiskStore::len) - before
    }

    fn copy_of(f: &Fixture, seed: u32) -> Option<DiskCopy> {
        f.store
            .entries
            .iter()
            .find(|s| s.tokens.first() == Some(&(seed * 1000)))
            .map(|s| s.disk.clone())
    }

    fn entry_dirs(f: &Fixture) -> usize {
        std::fs::read_dir(f.root.join("fake")).map_or(0, |d| d.count())
    }

    /// The state a resumed session holds must be exactly the one served.
    fn assert_holds(state: &State, tokens: &[u32]) {
        let mut expected = State { data: vec![], recurrent: 0, capacity: 0 };
        expected.feed(tokens);
        assert_eq!(state.data, expected.data);
        assert_eq!(state.recurrent, expected.recurrent);
    }

    /// A chat template that opens the reply with text its history never
    /// writes (Gemma 4 without thinking): the follow-up leaves the prompt at
    /// the generation header. With the prompt's checkpoint there and the
    /// answer starting there, the follow-up resumes at the header and cuts
    /// the session back in place; with the checkpoint at the prompt end it
    /// resumes nothing.
    #[test]
    fn a_follow_up_that_leaves_the_prompt_at_its_header_resumes_and_cuts_back_there() {
        for at_header in [true, false] {
            let ctx = MetalContext::new().expect("metal");
            let mut store = SessionStore::<Model>::new(1 << 40, 16, 3);
            let history = prompt(1, 120);
            // `<|turn>` then `model\n<|channel>thought\n<channel|>`.
            let opener = prompt(50, 1);
            let header = prompt(51, 5);
            let first = [&history[..], &opener, &header].concat();
            let n = first.len();
            let r = n - header.len();
            let mut acquired =
                store.acquire(&ctx, &Model, &first, &[], None).expect("acquire");
            let mut session = std::mem::replace(
                &mut acquired.session,
                super::super::Session::new(
                    State { data: vec![], recurrent: 0, capacity: 0 },
                    Lineage { id: 0, created_ms: 0 },
                ),
            );
            // What the engine's `snapshot_at` gives: the state at the header.
            session.state.feed(&first[..r]);
            let back = session.state.snapshot(&ctx).expect("snapshot");
            session.state.feed(&first[r..n - 1]);
            let at = if at_header { r } else { n - 1 };
            assert!(session.prepare_prompt_checkpoint(store.max_checkpoints(), at));
            if at_header {
                session.add_checkpoint(back);
                session.set_answer_start(r);
            } else {
                let snapshot = session.state.snapshot(&ctx).expect("snapshot");
                session.add_checkpoint(snapshot);
            }
            session.state.feed(&first[n - 1..]);
            let answer = prompt(60, 40);
            session.state.feed(&answer[..answer.len() - 1]);
            session.tokens.extend_from_slice(&first);
            session.tokens.extend_from_slice(&answer[..answer.len() - 1]);
            store.release(&ctx, session, &[], None);

            // The follow-up: history, `<|turn>`, `model\n` and the answer
            // without the empty channel, then the next user turn.
            let follow_up =
                [&history[..], &opener, &header[..1], &answer, &prompt(70, 30)]
                    .concat();
            let acquired =
                store.acquire(&ctx, &Model, &follow_up, &[], None).expect("acquire");
            if at_header {
                assert_eq!(acquired.reused, r);
                assert!(!acquired.forked);
                assert_eq!(acquired.cut_back, Some(n + answer.len() - 1 - r));
                assert_holds(&acquired.session.state, &first[..r]);
                assert_eq!(store.len(), 0, "rewound in place, nothing else resident");
            } else {
                assert_eq!(acquired.reused, 0);
            }
            assert_eq!(acquired.agreement, r + 1);
            // The seam is the template's, not worth the divergence log.
            assert_eq!(acquired.in_reply_header, at_header);
            drop(acquired);
            store.drop_all();
        }
    }

    /// A conversation extended over several requests, each generating past
    /// several decode intervals: the snapshots its session holds at any
    /// allocation never exceed the prompt-end checkpoints the store keeps
    /// plus the decode checkpoints one generation holds, which is what a
    /// memory-limit fit counts (`LoadOptions::session_checkpoints`). The
    /// request drops what its release would drop before it snapshots.
    #[test]
    fn a_conversation_never_holds_more_snapshots_than_the_store_keeps() {
        let ctx = MetalContext::new().expect("metal");
        for (max, decode) in [(1, false), (1, true), (3, false), (3, true)] {
            let mut store = SessionStore::<Model>::new(1 << 40, 16, max)
                .with_decode_checkpoints(if decode { 50 } else { 0 }, 4);
            let mut convo = prompt(1, 120);
            let mut peak = 0;
            for turn in 0..6u32 {
                let n = convo.len();
                let mut acquired =
                    store.acquire(&ctx, &Model, &convo, &[], None).expect("acquire");
                let reused = acquired.reused;
                assert_eq!(reused, if turn == 0 { 0 } else { n - 30 }, "turn {turn}");
                let mut session = std::mem::replace(
                    &mut acquired.session,
                    super::super::Session::new(
                        State { data: vec![], recurrent: 0, capacity: 0 },
                        Lineage { id: 0, created_ms: 0 },
                    ),
                );
                session.state.feed(&convo[reused..n - 1]);
                if session.prepare_prompt_checkpoint(store.max_checkpoints(), n - 1) {
                    peak = peak.max(session.checkpoints.len() + 1);
                    let snapshot = session.state.snapshot(&ctx).expect("snapshot");
                    session.add_checkpoint(snapshot);
                }
                session.state.feed(&convo[n - 1..]);
                let mut held = store.decode_checkpoints(n - 1);
                let answer = prompt(10 + turn, 300);
                for &t in &answer {
                    let pos = session.state.pos();
                    if held.due(pos) {
                        peak = peak.max(
                            session.checkpoints.len() + held.positions().len() + 1,
                        );
                        held.take(&ctx, &session.state).expect("decode checkpoint");
                    }
                    session.state.feed(&[t]);
                }
                session.tokens.truncate(reused);
                session.tokens.extend_from_slice(&convo[reused..]);
                session.tokens.extend_from_slice(&answer);
                session
                    .add_decode_checkpoints(held.into_snapshots(), &[])
                    .expect("add");
                store.release(&ctx, session, &[], None);
                // The client sends the answer back with its next message.
                convo.extend_from_slice(&answer);
                convo.extend(prompt(30 + turn, 30));
            }
            let fit = max + if decode { 4 } else { 0 };
            assert_eq!(peak, fit, "{max} prompt checkpoints, decode {decode}");
            store.drop_all();
        }
    }

    #[test]
    fn a_session_written_ahead_is_evicted_without_a_write_and_resumes_exactly() {
        // Two 300-token sessions fit a 700 000-byte budget, a third does not.
        let mut f = fixture("ahead", 700_000, Some(300_000));
        let a = prompt(1, 300);
        serve(&mut f, &a);
        serve(&mut f, &prompt(2, 300));
        // 100 000 free, a new session needs 300 000: A (least recently used)
        // is written ahead, B (the one that just ran) is not.
        assert_eq!(settle(&mut f), 1);
        assert!(matches!(copy_of(&f, 1), Some(DiskCopy::Written(_))));
        assert_eq!(copy_of(&f, 2), Some(DiskCopy::None));
        // Both still resident: the write released nothing.
        assert_eq!((f.store.len(), f.store.used_bytes()), (2, 600_000));
        // The room now holds a new session: nothing more to write.
        assert!(!f.store.write_ahead(&f.ctx));
        assert_eq!(settle(&mut f), 0);

        let (acquired, _) = serve(&mut f, &prompt(3, 300));
        let e = acquired.evictions;
        assert_eq!((e.evicted, e.written_ahead, e.spilled, e.cancelled), (1, 1, 0, 0));
        assert!(f.store.used_bytes() <= 700_000);

        // A comes back from its copy with exactly what it held.
        let mut longer = a.clone();
        longer.extend(prompt(9, 20));
        let acquired = f.store.acquire(&f.ctx, &Model, &longer, &[], None).expect("a");
        assert_eq!(acquired.reused, 300);
        assert!(acquired.from_disk.is_some());
        assert_holds(&acquired.session.state, &a);
    }

    #[test]
    fn a_prompt_that_resumes_the_session_being_written_cancels_the_write() {
        let mut f = fixture("reclaim", 700_000, Some(300_000));
        let gate = Arc::new(AtomicBool::new(true));
        f.store.write_gate = Some(gate.clone());
        let a = prompt(1, 300);
        serve(&mut f, &a);
        serve(&mut f, &prompt(2, 300));
        assert!(f.store.write_ahead(&f.ctx), "the write of A is held in flight");
        // Parked: counted in the budget, invisible to lookups, nothing indexed.
        assert_eq!((f.store.len(), f.store.used_bytes()), (2, 600_000));
        assert_eq!(f.store.disk().expect("disk").len(), 0);

        let mut longer = a.clone();
        longer.extend(prompt(9, 20));
        let (acquired, _) = serve(&mut f, &longer);
        // The request got A itself, resident, at its live end ...
        assert_eq!((acquired.reused, acquired.forked), (300, false));
        assert!(acquired.from_disk.is_none());
        assert_eq!(acquired.evictions.cancelled, 1);
        // ... and the partly written entry is gone, never indexed.
        assert!(!f.store.writing());
        assert_eq!(f.store.disk().expect("disk").len(), 0);
        assert_eq!(entry_dirs(&f), 0);
        gate.store(false, Ordering::Release);
    }

    #[test]
    fn an_eviction_that_reaches_the_write_in_flight_waits_for_it() {
        let mut f = fixture("wait", 700_000, Some(300_000));
        let gate = Arc::new(AtomicBool::new(true));
        f.store.write_gate = Some(gate.clone());
        let a = prompt(1, 300);
        serve(&mut f, &a);
        serve(&mut f, &prompt(2, 300));
        assert!(f.store.write_ahead(&f.ctx));
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                gate.store(false, Ordering::Release);
            })
        };
        // A new session needs A's room: the eviction waits for A's write and
        // then drops it, no second write.
        let acquired = f
            .store
            .acquire(&f.ctx, &Model, &prompt(3, 300), &[], None)
            .expect("acquire");
        opener.join().expect("opener");
        let e = acquired.evictions;
        assert_eq!((e.evicted, e.written_ahead, e.spilled), (1, 1, 0));
        assert!(e.waited_secs >= 0.02, "{e:?}");
        // The bound: what stays resident plus the new session fits.
        assert_eq!(f.store.used_bytes() + acquired.session.bytes(), 600_000);
        let disk = f.store.disk().expect("disk");
        assert_eq!(disk.len(), 1);
        assert_eq!(disk.entries()[0].tokens, a);
    }

    #[test]
    fn without_a_copy_on_disk_the_eviction_writes_the_session_on_the_spot() {
        // The fallback: the write ahead is off, or had no time.
        let mut f = fixture("fallback", 700_000, None);
        let a = prompt(1, 300);
        serve(&mut f, &a);
        serve(&mut f, &prompt(2, 300));
        assert!(!f.store.write_ahead(&f.ctx), "off");
        let (acquired, _) = serve(&mut f, &prompt(3, 300));
        let e = acquired.evictions;
        assert_eq!((e.evicted, e.written_ahead, e.spilled), (1, 0, 1));
        assert!(e.spill_secs > 0.0);
        let mut longer = a.clone();
        longer.push(5);
        let acquired = f.store.acquire(&f.ctx, &Model, &longer, &[], None).expect("a");
        assert_eq!(acquired.reused, 300);
        assert_holds(&acquired.session.state, &a);
    }

    #[test]
    fn write_ahead_stops_when_the_disk_cannot_hold_the_eviction_prefix() {
        let mut f = fixture("ahead-pressure", 1_000_000, Some(600_000));
        // Two copies would cover the next admission. Only one fits on disk.
        f.store.disk = Some(DiskStore::open(&f.root, "fake", 400, 0).unwrap());
        for seed in 1..=3 {
            serve(&mut f, &prompt(seed, 300));
        }
        // Join explicitly so a retry loop fails in a bounded number of calls.
        for _ in 0..2 {
            assert!(f.store.write_ahead(&f.ctx));
            let written = f.store.finish_write(false, false).expect("write in flight");
            f.store.entries.push(written);
            assert_eq!(f.store.disk().unwrap().len(), 1);
        }
        for _ in 0..3 {
            assert!(!f.store.write_ahead(&f.ctx), "idle writes must converge");
        }
        // The first copy was displaced. A real eviction must still spill it.
        let (next, _) = serve(&mut f, &prompt(4, 300));
        assert_eq!((next.evictions.spilled, next.evictions.written_ahead), (1, 0));
        let mut turn = prompt(1, 300);
        turn.push(42);
        let (retry, _) = serve(&mut f, &turn);
        assert!(retry.from_disk.is_some());
        assert_eq!(retry.reused, 300);
        assert!(f.store.write_ahead(&f.ctx), "a new request allows another pass");
    }

    #[test]
    fn trimming_disk_only_sessions_keeps_write_ahead_moving() {
        let mut f = fixture("ahead-progress", 1_000_000, Some(600_000));
        f.store.disk = Some(DiskStore::open(&f.root, "fake", 800, 0).unwrap());
        // One large spill forces a trim on the first write and leaves
        // room for the second, even when all disk timestamps tie.
        serve(&mut f, &prompt(1, 600));
        for seed in 2..=4 {
            serve(&mut f, &prompt(seed, 300));
        }
        assert_eq!(f.store.disk().unwrap().len(), 1);
        for seed in [2, 3] {
            assert!(f.store.write_ahead(&f.ctx));
            let written = f.store.finish_write(false, false).expect("write in flight");
            f.store.entries.push(written);
            let Some(DiskCopy::Written(id)) = copy_of(&f, seed) else {
                panic!("expected a resident copy for session {seed}")
            };
            assert!(f.store.disk().unwrap().contains(&id));
        }
        assert!(!f.store.write_ahead(&f.ctx));
        let (next, _) = serve(&mut f, &prompt(5, 300));
        assert_eq!((next.evictions.spilled, next.evictions.written_ahead), (0, 1));
    }

    #[test]
    fn a_copy_the_tier_deleted_is_written_again_or_spilled() {
        let mut f = fixture("vanished", 700_000, Some(300_000));
        serve(&mut f, &prompt(1, 300));
        serve(&mut f, &prompt(2, 300));
        assert_eq!(settle(&mut f), 1);
        let Some(DiskCopy::Written(id)) = copy_of(&f, 1) else { panic!("written") };
        // The budget or the age limit deletes the entry behind the store's back.
        f.store.disk.as_mut().expect("disk").remove(&id);
        // An eviction now does not trust the copy: it spills.
        let (acquired, _) = serve(&mut f, &prompt(3, 300));
        let e = acquired.evictions;
        assert_eq!((e.evicted, e.written_ahead, e.spilled), (1, 0, 1));
        // And between requests the write ahead notices a deleted copy too.
        assert_eq!(settle(&mut f), 1);
        let Some(DiskCopy::Written(id)) = copy_of(&f, 2) else {
            panic!("B written ahead")
        };
        f.store.disk.as_mut().expect("disk").remove(&id);
        assert_eq!(settle(&mut f), 1, "written again");
    }

    #[test]
    fn resuming_a_session_that_was_written_ahead_deletes_the_stale_copy() {
        let mut f = fixture("stale", 700_000, Some(300_000));
        let a = prompt(1, 300);
        serve(&mut f, &a);
        serve(&mut f, &prompt(2, 300));
        assert_eq!(settle(&mut f), 1);
        let mut longer = a.clone();
        longer.extend(prompt(9, 20));
        let (acquired, _) = serve(&mut f, &longer);
        // Resumed resident (ties go to the GPU), not from the copy.
        assert_eq!(acquired.reused, 300);
        assert!(acquired.from_disk.is_none());
        // The copy held A as it was; after the request it is stale and gone.
        assert_eq!(f.store.disk().expect("disk").len(), 0);
        assert_eq!(copy_of(&f, 1), Some(DiskCopy::None));
    }

    #[test]
    fn nothing_is_written_ahead_while_the_room_suffices_nor_the_latest_session() {
        let mut f = fixture("quiet", 2_000_000, Some(300_000));
        serve(&mut f, &prompt(1, 300));
        serve(&mut f, &prompt(2, 300));
        // 1 400 000 free: room enough.
        assert_eq!(settle(&mut f), 0);
        // A lone session filling the budget: it is the one that just ran.
        let mut g = fixture("lone", 300_000, Some(300_000));
        serve(&mut g, &prompt(1, 300));
        assert_eq!(settle(&mut g), 0);
        // Sessions too short for the disk tier are dropped anyway and never
        // written.
        let mut h = fixture("short", 250_000, Some(300_000));
        serve(&mut h, &prompt(1, 100));
        serve(&mut h, &prompt(2, 100));
        assert_eq!(settle(&mut h), 0);
    }

    #[test]
    fn sessions_in_flight_take_from_the_room_of_a_write_ahead() {
        let mut f = fixture("inflight", 2_000_000, Some(300_000));
        serve(&mut f, &prompt(1, 300));
        serve(&mut f, &prompt(2, 300));
        assert_eq!(settle(&mut f), 0, "1 400 000 free");
        // Running requests hold all but 200 000 of it: the next new session
        // evicts A, which is written while they run.
        f.store.set_in_flight_bytes(1_200_000);
        assert_eq!(settle(&mut f), 1);
        assert!(matches!(copy_of(&f, 1), Some(DiskCopy::Written(_))));
        let acquired = f
            .store
            .acquire(&f.ctx, &Model, &prompt(3, 300), &[], None)
            .expect("acquire");
        assert_eq!(
            (acquired.evictions.spilled, acquired.evictions.written_ahead),
            (0, 1)
        );
    }

    #[test]
    fn the_headroom_follows_the_largest_recent_new_session() {
        // A 600-token session was created: the next new one is expected to
        // be as large, so two sessions are written ahead, not one.
        let mut f = fixture("headroom", 1_300_000, Some(100_000));
        serve(&mut f, &prompt(1, 300));
        serve(&mut f, &prompt(2, 300));
        serve(&mut f, &prompt(3, 600));
        // 100 000 free; 600 000 wanted: A and B, in eviction order.
        assert_eq!(settle(&mut f), 2);
        assert!(matches!(copy_of(&f, 1), Some(DiskCopy::Written(_))));
        assert!(matches!(copy_of(&f, 2), Some(DiskCopy::Written(_))));
        assert_eq!(copy_of(&f, 3), Some(DiskCopy::None));
    }

    #[test]
    fn a_fault_drops_the_write_in_flight_and_an_unload_finishes_it() {
        let mut f = fixture("drop", 700_000, Some(300_000));
        let gate = Arc::new(AtomicBool::new(true));
        f.store.write_gate = Some(gate.clone());
        serve(&mut f, &prompt(1, 300));
        serve(&mut f, &prompt(2, 300));
        assert!(f.store.write_ahead(&f.ctx));
        assert_eq!(f.store.drop_all(), 2);
        assert!(!f.store.writing());
        assert_eq!(f.store.disk().expect("disk").len(), 0);
        assert_eq!(entry_dirs(&f), 0);

        // The unload: the write in flight completes, the other session spills.
        serve(&mut f, &prompt(3, 300));
        serve(&mut f, &prompt(4, 300));
        assert!(f.store.write_ahead(&f.ctx));
        gate.store(false, Ordering::Release);
        assert_eq!(f.store.spill_all(&f.ctx), (2, 0));
        assert!(f.store.is_empty());
        assert_eq!(f.store.disk().expect("disk").len(), 2);
    }

    #[test]
    fn a_write_ahead_writes_what_a_synchronous_spill_writes() {
        let read = |root: &Path, id: &str| -> Vec<Vec<u8>> {
            let dir = root.join("fake").join(id);
            let mut files: Vec<_> = std::fs::read_dir(&dir)
                .expect("dir")
                .map(|e| e.expect("entry").path())
                .filter(|p| !p.ends_with("meta.json"))
                .collect();
            files.sort();
            files.iter().map(|p| std::fs::read(p).expect("read")).collect()
        };
        let mut ahead = fixture("same-ahead", 700_000, Some(300_000));
        let mut sync = fixture("same-sync", 700_000, None);
        for f in [&mut ahead, &mut sync] {
            serve(f, &prompt(1, 300));
            serve(f, &prompt(2, 300));
            settle(f);
            serve(f, &prompt(3, 300));
        }
        let id = |f: &Fixture| f.store.disk().expect("disk").entries()[0].id.clone();
        assert_eq!(read(&ahead.root, &id(&ahead)), read(&sync.root, &id(&sync)));
        let mut out = Vec::new();
        std::fs::File::open(
            ahead.root.join("fake").join(id(&ahead)).join("prefix.bin"),
        )
        .expect("prefix")
        .read_to_end(&mut out)
        .expect("read");
        assert_eq!(out, prompt(1, 300).iter().map(|&t| t as u8).collect::<Vec<_>>());
    }

    /// Volume free-space probe leaving room for one 316-byte copy (a 300-token
    /// session's prefix plus its 16-byte live checkpoint) above the 8 GiB
    /// margin. Counts every non-meta file inside entry subdirectories of `dir`,
    /// including files written to a reserved directory before commit.
    fn room_for_one_copy(dir: &Path) -> Option<u64> {
        let mut held = 0u64;
        for entry in std::fs::read_dir(dir).ok()? {
            let path = entry.ok()?.path();
            if !path.is_dir() {
                continue;
            }
            for file in std::fs::read_dir(&path).ok()? {
                let file = file.ok()?.path();
                if file.is_file()
                    && file.file_name().is_some_and(|name| name != "meta.json")
                {
                    held += std::fs::metadata(&file).ok()?.len();
                }
            }
        }
        Some((crate::disk::FREE_SPACE_MARGIN + 316).saturating_sub(held))
    }

    fn resident_session(
        tokens: Vec<u32>,
        lineage: u64,
        last_used: u64,
    ) -> super::super::Session<Model> {
        let mut state = State { data: Vec::new(), recurrent: 0, capacity: 0 };
        state.feed(&tokens);
        let mut session =
            super::super::Session::new(state, Lineage { id: lineage, created_ms: 0 });
        session.tokens = tokens;
        session.last_used = last_used;
        session.born = false;
        session
    }

    /// An idle server whose write-ahead headroom target needs two copies, on a
    /// volume with room for only one copy above the margin, must settle rather
    /// than alternating writes between the two sessions; real spills still
    /// replace the oldest disk entry by LRU.
    #[test]
    fn write_ahead_settles_on_a_short_volume_with_room_for_one_copy() {
        let root = std::env::temp_dir()
            .join(format!("lily-session-test-short-vol-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let disk = DiskStore::open(&root, "fake", 1 << 30, 0)
            .expect("disk")
            .with_available(room_for_one_copy);
        let mut store = SessionStore::<Model>::new(1_000_000, 16, 3)
            .with_disk(disk)
            .with_write_ahead(600_000);
        let a = prompt(1, 300);
        let b = prompt(2, 300);
        let c = prompt(3, 300);
        store.entries.push(resident_session(a.clone(), 1, 1));
        store.entries.push(resident_session(b.clone(), 2, 2));
        store.entries.push(resident_session(c, 3, 3));

        let mut writes = 0usize;
        let mut settled = false;
        for _ in 0..10 {
            if !store.write_ahead_when(true) {
                settled = true;
                break;
            }
            writes += 1;
            store.join_write_ahead();
        }
        assert!(settled, "write-ahead did not settle after {writes} writes");
        assert_eq!(writes, 2, "A fits, B is refused once, then write-ahead stops");
        let disk = store.disk().expect("disk");
        assert_eq!(disk.len(), 1);
        assert_eq!(disk.entries()[0].tokens, a, "A's disk copy stays");
        let copy_of_seed = |store: &SessionStore<Model>, seed: u32| {
            store
                .entries
                .iter()
                .find(|s| s.tokens.first() == Some(&(seed * 1000)))
                .map(|s| s.disk.clone())
        };
        assert!(matches!(copy_of_seed(&store, 1), Some(DiskCopy::Written(_))));
        assert_eq!(copy_of_seed(&store, 2), Some(DiskCopy::Deferred));
        assert_eq!(copy_of_seed(&store, 3), Some(DiskCopy::None));

        // Real evictions still work: A drops onto its existing copy, and B
        // (deferred during write-ahead) spills for real and replaces A.
        assert!(store.evict_lru_when(true));
        assert_eq!((store.evictions.written_ahead, store.evictions.spilled), (1, 0));
        assert_eq!(store.disk().expect("disk").entries()[0].tokens, a);

        assert!(store.evict_lru_when(true));
        assert_eq!((store.evictions.written_ahead, store.evictions.spilled), (1, 1));
        let disk = store.disk().expect("disk");
        assert_eq!(disk.len(), 1);
        assert_eq!(disk.entries()[0].tokens, b, "real spill replaces A with B");

        store.drop_all();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// With the daily writes used up the write ahead settles, an eviction
    /// drops the session without writing it, and both work again a day later.
    #[test]
    fn used_up_daily_writes_cost_only_the_copies() {
        let root = std::env::temp_dir()
            .join(format!("lily-session-test-daily-writes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let time = Arc::new(AtomicU64::new(1_800_000_000));
        let clock = time.clone();
        // Room for the 316 bytes of one session, not for two.
        let disk = DiskStore::open(&root, "fake", 1 << 30, 0)
            .expect("disk")
            .with_daily_writes_at(600, Box::new(move || clock.load(Ordering::Relaxed)));
        let mut store = SessionStore::<Model>::new(2_000_000, 16, 3)
            .with_disk(disk)
            .with_write_ahead(2_000_000);
        for seed in 1..=4 {
            store.entries.push(resident_session(
                prompt(seed, 300),
                seed.into(),
                seed.into(),
            ));
        }

        assert!(store.write_ahead_when(true), "A fits");
        store.join_write_ahead();
        // B and C are refused once each, then nothing is left to try.
        for _ in 0..3 {
            assert!(!store.write_ahead_when(true));
        }
        assert_eq!(store.len(), 4, "every session stays in memory");
        let deferred = |store: &SessionStore<Model>| {
            store.entries.iter().filter(|s| s.disk == DiskCopy::Deferred).count()
        };
        assert_eq!(deferred(&store), 2);

        // A is on disk, B is dropped unwritten.
        assert!(store.evict_lru_when(true));
        assert!(store.evict_lru_when(true));
        let evictions = store.evictions;
        assert_eq!(
            (evictions.evicted, evictions.written_ahead, evictions.spilled),
            (2, 1, 0)
        );
        let on_disk = |store: &SessionStore<Model>| -> Vec<Vec<u32>> {
            let disk = store.disk().expect("disk");
            disk.entries().iter().map(|e| e.tokens.clone()).collect()
        };
        assert_eq!(on_disk(&store), vec![prompt(1, 300)]);

        // A day later C, once deferred, spills.
        time.fetch_add(25 * 3600, Ordering::Relaxed);
        assert!(store.evict_lru_when(true));
        assert_eq!(store.evictions.spilled, 1);
        assert_eq!(on_disk(&store), vec![prompt(1, 300), prompt(3, 300)]);

        store.drop_all();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A session evicted while its write-ahead is still parked commits as a
    /// real spill, evicting older disk entries without rewriting the session.
    #[test]
    fn evicting_a_parked_write_ahead_on_a_short_volume_commits_as_a_real_spill() {
        let root = std::env::temp_dir()
            .join(format!("lily-session-test-parked-spill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut disk = DiskStore::open(&root, "fake", 1 << 30, 0)
            .expect("disk")
            .with_available(room_for_one_copy);
        let old = prompt(9, 300);
        disk.store(
            &old,
            &[],
            None,
            None,
            &[300],
            &mut |w| Ok(w.write_all(&vec![9u8; 300])?),
            &mut |pos, w| Ok(w.write_all(&snap_bytes(pos, 0))?),
        )
        .expect("store old")
        .expect("old fits");
        assert_eq!(disk.len(), 1);

        let mut store = SessionStore::<Model>::new(700_000, 16, 3)
            .with_disk(disk)
            .with_write_ahead(300_000);
        let a = prompt(1, 300);
        let b = prompt(2, 300);
        store.entries.push(resident_session(a.clone(), 1, 1));
        store.entries.push(resident_session(b, 2, 2));

        assert!(store.write_ahead_when(true), "A is parked for write-ahead");
        // Evicting A while parked commits its write as a real spill, replacing
        // the older disk entry without writing A a second time.
        assert!(store.evict_lru_when(true));
        assert_eq!((store.evictions.written_ahead, store.evictions.spilled), (1, 0));
        let disk = store.disk().expect("disk");
        assert_eq!(disk.len(), 1);
        assert_eq!(disk.entries()[0].tokens, a);

        store.drop_all();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Speculative write-ahead on a short volume does not displace an existing
    /// durable prefix entry, while a real spill still follows LRU order.
    #[test]
    fn write_ahead_on_a_short_volume_keeps_durable_entries_until_a_real_spill() {
        let root = std::env::temp_dir()
            .join(format!("lily-session-test-short-durable-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut disk = DiskStore::open(&root, "fake", 1 << 30, 0)
            .expect("disk")
            .with_available(room_for_one_copy);
        let preamble = prompt(8, 300);
        disk.store_durable(
            &preamble,
            &[],
            None,
            None,
            &[300],
            &mut |w| Ok(w.write_all(&vec![8u8; 300])?),
            &mut |pos, w| Ok(w.write_all(&snap_bytes(pos, 0))?),
        )
        .expect("store durable")
        .expect("durable fits");

        let mut store = SessionStore::<Model>::new(700_000, 16, 3)
            .with_disk(disk)
            .with_write_ahead(300_000);
        let a = prompt(1, 300);
        let b = prompt(2, 300);
        store.entries.push(resident_session(a.clone(), 1, 1));
        store.entries.push(resident_session(b, 2, 2));

        let mut writes = 0usize;
        let mut settled = false;
        for _ in 0..10 {
            if !store.write_ahead_when(true) {
                settled = true;
                break;
            }
            writes += 1;
            store.join_write_ahead();
        }
        assert!(settled, "write-ahead did not settle after {writes} writes");
        assert_eq!(writes, 1);
        let disk = store.disk().expect("disk");
        assert_eq!((disk.len(), disk.durable_len()), (1, 1));
        assert_eq!(disk.entries()[0].tokens, preamble);

        // When A is actually evicted, the real spill replaces the older durable
        // entry as on the byte-budget path.
        assert!(store.evict_lru_when(true));
        let disk = store.disk().expect("disk");
        assert_eq!((disk.len(), disk.durable_len()), (1, 0));
        assert_eq!(disk.entries()[0].tokens, a);

        store.drop_all();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// What the engine does with a request whose prefill a cancellation
    /// stopped at `at`: acquire, feed up to there, keep that prefix, release.
    fn serve_stopped(f: &mut Fixture, prompt: &[u32], at: usize) -> Acquired<Model> {
        let mut acquired =
            f.store.acquire(&f.ctx, &Model, prompt, &[], None).expect("acquire");
        let reused = acquired.reused;
        let mut session = std::mem::replace(
            &mut acquired.session,
            super::super::Session::new(
                State { data: vec![], recurrent: 0, capacity: 0 },
                Lineage { id: 0, created_ms: 0 },
            ),
        );
        session.state.feed(&prompt[reused..at]);
        // The position must be the state's: anything else is refused.
        assert!(session.stop_at(prompt, reused, at + 1).is_err());
        session.stop_at(prompt, reused, at).expect("stop");
        f.store.release(&f.ctx, session, &[], None);
        acquired
    }

    #[test]
    fn a_prefill_stopped_at_a_chunk_boundary_is_kept_and_its_retry_resumes_there() {
        // 1 000 bytes a token; the write ahead keeps room for a new
        // 300-token session free of writes.
        let mut f = fixture("stopped", 900_000, Some(300_000));
        let a = prompt(1, 300);
        serve(&mut f, &a);
        // The next turn extends A in place, and its client leaves after the
        // prefill reached 400 of 700 tokens.
        let mut turn = a.clone();
        turn.extend(prompt(2, 400));
        let acquired = serve_stopped(&mut f, &turn, 400);
        assert_eq!((acquired.reused, acquired.forked), (300, false));
        assert_eq!(f.store.len(), 1);
        // Kept like any request's session: it just ran, so it is not
        // written ahead (nothing else is resident to write either).
        assert_eq!(settle(&mut f), 0);

        // A different conversation fills the budget; the stopped session is
        // now the least recently used and is written ahead like any other.
        serve(&mut f, &prompt(3, 300));
        assert!(f.store.used_bytes() <= 900_000);
        assert_eq!(settle(&mut f), 1);
        let kept = f.store.entries.iter().find(|s| s.tokens.first() == Some(&1000));
        let kept = kept.expect("the stopped session is still resident");
        assert_eq!(kept.tokens, turn[..400]);
        assert!(matches!(kept.disk, DiskCopy::Written(_)));

        // The retry resumes in place at the boundary with exactly the state
        // the stopped prefill left, and carries on to the end as usual.
        let (retry, _) = serve(&mut f, &turn);
        assert_eq!((retry.reused, retry.forked, retry.from_disk), (400, false, None));
        let resumed = f.store.entries.iter().find(|s| s.tokens.first() == Some(&1000));
        assert_holds(&resumed.expect("resumed").state, &turn);

        // The checkpoint of the first turn still serves a rollback below the
        // stopped position: a regenerated first answer forks from 299.
        let mut regenerate = a.clone();
        regenerate.push(4242);
        let (fork, _) = serve(&mut f, &regenerate);
        assert_eq!((fork.reused, fork.forked), (299, true));
    }

    #[test]
    fn a_prefill_stopped_before_its_first_chunk_keeps_what_it_was_acquired_with() {
        let mut f = fixture("stopped-early", 1_000_000, None);
        let a = prompt(1, 300);
        serve(&mut f, &a);
        let mut turn = a.clone();
        turn.extend(prompt(2, 100));
        let acquired = serve_stopped(&mut f, &turn, 300);
        assert_eq!(acquired.reused, 300);
        assert_eq!(f.store.len(), 1);
        let (retry, _) = serve(&mut f, &turn);
        assert_eq!((retry.reused, retry.forked), (300, false));
    }

    // --- decode checkpoints ---------------------------------------------------

    /// Feeds `tokens` one at a time, asking `checkpoints` at every point of
    /// rest as the decode loop does.
    fn decode(
        ctx: &MetalContext,
        state: &mut State,
        checkpoints: &mut DecodeCheckpoints<State>,
        tokens: &[u32],
    ) {
        for &t in tokens {
            state.feed(&[t]);
            let pos = state.pos();
            if checkpoints.due(pos) {
                assert!(checkpoints.due(pos), "asked twice, the same answer");
                checkpoints.take(ctx, state).expect("take");
            }
        }
    }

    #[test]
    fn decode_checkpoints_follow_the_interval_and_thin_evenly_once_full() {
        let ctx = MetalContext::new().expect("metal");
        let mut state = State { data: vec![], recurrent: 0, capacity: 0 };
        state.feed(&prompt(1, 10));
        // Counted from the prefill's checkpoint at 9, every 100 tokens.
        let mut c = DecodeCheckpoints::<State>::new(100, 4, 9);
        decode(&ctx, &mut state, &mut c, &prompt(2, 400));
        assert_eq!(c.positions(), [109, 209, 309, 409]);
        assert_eq!(c.until_checkpoint(505), 4);
        assert_eq!(c.until_checkpoint(509), 0);
        assert_eq!(c.positions(), [109, 209, 309, 409]);
        // A fifth is due at 509 with four held: every other one goes and the
        // interval doubles, which moves the next one to 609.
        decode(&ctx, &mut state, &mut c, &prompt(3, 100));
        assert_eq!(c.positions(), [209, 409]);
        decode(&ctx, &mut state, &mut c, &prompt(4, 400));
        assert_eq!(c.positions(), [209, 409, 609, 809]);
        assert_eq!(c.taken(), 6);
        assert!(c.secs() >= 0.0);
        // Each holds exactly the state at its position.
        let all: Vec<u32> =
            [prompt(1, 10), prompt(2, 400), prompt(3, 100), prompt(4, 400)].concat();
        for snapshot in c.into_snapshots() {
            let mut expected = State { data: vec![], recurrent: 0, capacity: 0 };
            expected.feed(&all[..snapshot.pos]);
            assert_eq!(snapshot.recurrent, expected.recurrent);
        }
        // Off: no interval, or nothing may be held.
        for (interval, max) in [(0, 4), (100, 0)] {
            let mut off = DecodeCheckpoints::<State>::new(interval, max, 0);
            assert_eq!(off.until_checkpoint(1_000_000), usize::MAX);
            assert!(!off.due(1_000_000));
        }
    }

    /// A running request's decode checkpoints report the bytes of the
    /// snapshots they hold, which the batch scheduler adds to the request's
    /// session for admission and the store's in-flight bytes (they join the
    /// session only at the answer): none at first, every held one, and
    /// only the survivors once thinning dropped every other one. No GPU:
    /// the snapshots are put in place as `take` would leave them.
    #[test]
    fn decode_checkpoints_count_the_bytes_of_the_snapshots_they_hold() {
        let snap = |pos, size| Snap { pos, recurrent: 0, size };
        let mut c = DecodeCheckpoints::<State>::new(100, 4, 9);
        assert_eq!(c.bytes(), 0, "nothing taken yet");
        c.snapshots.extend([snap(109, 7), snap(209, 11), snap(309, 13), snap(409, 17)]);
        assert_eq!(c.bytes(), 7 + 11 + 13 + 17);
        // A fifth due with four held: every other one goes (the oldest
        // first), which moves the next one out past 509.
        assert!(!c.due(509));
        assert_eq!(c.positions(), [209, 409]);
        assert_eq!(c.bytes(), 11 + 17);
        let held: usize = c.into_snapshots().iter().map(SnapshotApi::bytes).sum();
        assert_eq!(held, 11 + 17, "what the session gets at the answer");
    }

    /// The count admission budgets ([`super::decode_checkpoints_within`]) is
    /// the most a generation actually holds at once: the decode loop asks at
    /// every point of rest (`start + j` after draw `j`, the last included)
    /// and each due one is put in place as `take` would. Intervals that
    /// divide the window and ones that do not, fewer and more intervals than
    /// may be held.
    #[test]
    fn the_admission_count_is_the_peak_a_generation_holds() {
        let start = 9;
        for (interval, max) in [(100, 4), (7, 4), (2048, 4), (3, 1), (5, 6)] {
            for tokens in [0, 1, 99, 100, 101, 400, 401, 799, 800, 801, 1000, 8192] {
                let mut c = DecodeCheckpoints::<State>::new(interval, max, start);
                let mut peak = 0;
                for pos in start + 1..=start + tokens {
                    if c.due(pos) {
                        c.snapshots.push(Snap { pos, recurrent: 0, size: 0 });
                    }
                    peak = peak.max(c.positions().len());
                }
                assert_eq!(
                    super::super::decode_checkpoints_within(interval, max, tokens),
                    peak,
                    "every {interval}, at most {max}, over {tokens} draws"
                );
            }
        }
    }

    /// [`serve`] for a request that also generates: after the prefill's
    /// checkpoint at `n - 1` the state is fed the prompt's last token and all
    /// of `generated` but the last (drawn, never fed), with decode checkpoints
    /// as the store configures them. Returns the acquire.
    fn serve_generating(
        f: &mut Fixture,
        prompt: &[u32],
        generated: &[u32],
    ) -> Acquired<Model> {
        let n = prompt.len();
        let mut acquired =
            f.store.acquire(&f.ctx, &Model, prompt, &[], None).expect("acquire");
        let reused = acquired.reused;
        let mut session = std::mem::replace(
            &mut acquired.session,
            super::super::Session::new(
                State { data: vec![], recurrent: 0, capacity: 0 },
                Lineage { id: 0, created_ms: 0 },
            ),
        );
        session.state.feed(&prompt[reused..n - 1]);
        let snapshot = session.state.snapshot(&f.ctx).expect("snapshot");
        session.add_checkpoint(snapshot);
        let mut checkpoints = f.store.decode_checkpoints(n - 1);
        session.state.feed(&prompt[n - 1..]);
        let fed = &generated[..generated.len() - 1];
        decode(&f.ctx, &mut session.state, &mut checkpoints, fed);
        session.tokens.truncate(reused);
        session.tokens.extend_from_slice(&prompt[reused..]);
        session.tokens.extend_from_slice(fed);
        session.add_decode_checkpoints(checkpoints.into_snapshots(), &[]).expect("add");
        f.store.release(&f.ctx, session, &[], None);
        acquired
    }

    /// The checkpoint positions of the resident session that starts with
    /// `seed`'s prompt.
    fn positions_of(f: &Fixture, seed: u32) -> Vec<usize> {
        f.store
            .entries
            .iter()
            .find(|s| s.tokens.first() == Some(&(seed * 1000)))
            .map(|s| s.checkpoints.iter().map(|c| c.pos()).collect())
            .unwrap_or_default()
    }

    /// A 300-token prompt and a 600-token answer with decode checkpoints
    /// every 100 tokens, four held: 399 to 699, thinned at 799 to 499 and
    /// 699, then 899, which the release drops: it is the live end. Returns the
    /// lineage the session holds.
    fn answered(f: &mut Fixture) -> Vec<u32> {
        f.store.decode_interval = 100;
        f.store.max_decode_checkpoints = 4;
        let a = prompt(1, 300);
        let answer = prompt(5, 600);
        serve_generating(f, &a, &answer);
        assert_eq!(positions_of(f, 1), [299, 499, 699]);
        [a, answer[..599].to_vec()].concat()
    }

    /// The next prompt: the lineage up to `at`, then a different token (the
    /// answer re-tokenized there) and a new message.
    fn diverging(lineage: &[u32], at: usize) -> Vec<u32> {
        [&lineage[..at], &[7777u32][..], &prompt(6, 50)[..]].concat()
    }

    #[test]
    fn a_prompt_diverging_inside_the_last_answer_resumes_at_its_decode_checkpoint() {
        let mut f = fixture("decode-resume", 10_000_000, None);
        let lineage = answered(&mut f);
        // Diverging 450 tokens into the answer: the decode checkpoint at 699
        // instead of the prompt's end at 299.
        let next = diverging(&lineage, 750);
        let (acquired, _) = serve(&mut f, &next);
        assert_eq!((acquired.reused, acquired.from_disk), (699, None));
        assert_eq!(acquired.agreement, 750);
        let resumed = f.store.entries.iter().find(|s| s.tokens == next);
        assert_holds(&resumed.expect("served").state, &next);
    }

    #[test]
    fn a_session_keeps_only_the_decode_checkpoints_of_its_latest_request() {
        let mut f = fixture("decode-latest", 10_000_000, None);
        let lineage = answered(&mut f);
        // The next turn extends the live end and generates too little for a
        // decode checkpoint: the first answer's go, its own prompt end stays.
        let turn = [lineage.clone(), prompt(7, 100)].concat();
        let n = turn.len();
        f.store.decode_interval = 1000;
        serve_generating(&mut f, &turn, &prompt(8, 10));
        assert_eq!(positions_of(&f, 1), [299, n - 1]);
    }

    #[test]
    fn decode_checkpoints_survive_the_disk_tier() {
        // Room for the answered session, not for it and another one.
        let mut f = fixture("decode-disk", 1_000_000, None);
        let lineage = answered(&mut f);
        let (other, _) = serve(&mut f, &prompt(2, 300));
        assert_eq!((other.evictions.evicted, other.evictions.spilled), (1, 1));
        let disk = f.store.disk().expect("disk");
        let entry = disk.entries().iter().find(|e| e.tokens == lineage);
        assert_eq!(entry.expect("spilled").checkpoints, [299, 499, 699, 899]);
        // The diverging prompt resumes from the file at the decode checkpoint
        // with exactly the state the answer had there.
        let next = diverging(&lineage, 750);
        let acquired = f.store.acquire(&f.ctx, &Model, &next, &[], None).expect("next");
        assert_eq!(acquired.reused, 699);
        assert!(acquired.from_disk.is_some());
        assert_holds(&acquired.session.state, &lineage[..699]);
        // A disk hit is never cut back: it forks from the file, which stays.
        assert_eq!((acquired.forked, acquired.cut_back), (true, None));
        let disk = f.store.disk().expect("disk");
        assert!(disk.entries().iter().any(|e| e.tokens == lineage));
    }

    #[test]
    fn a_cancelled_disk_fork_resumes_without_overwriting_its_parent() {
        let mut f = fixture("cancelled-fork", 1_000_000, None);
        let lineage = answered(&mut f);
        serve(&mut f, &prompt(2, 300));
        let next = diverging(&lineage, 750);
        let stopped = serve_stopped(&mut f, &next, 760);
        assert!(stopped.from_disk.is_some());
        assert_eq!((stopped.reused, stopped.forked), (699, true));
        let (retry, _) = serve(&mut f, &next);
        assert_eq!((retry.reused, retry.from_disk), (760, None));
        let child = f.store.entries.iter().find(|s| s.tokens == next).unwrap();
        assert_holds(&child.state, &next);

        // The divergent suffix must never reach the parent's recurrent state.
        let mut original = lineage.clone();
        original.push(123);
        let parent = f.store.acquire(&f.ctx, &Model, &original, &[], None).unwrap();
        assert!(parent.from_disk.is_some());
        assert_eq!(parent.reused, lineage.len());
        assert_holds(&parent.session.state, &lineage);
    }

    // --- restoring beside running requests --------------------------------------

    /// Starts the restore for `prompt` with a client that leaves when
    /// `left` rises.
    fn start_restore(
        f: &mut Fixture,
        prompt: &[u32],
        left: &Arc<AtomicBool>,
    ) -> Option<Arc<AtomicBool>> {
        let left = left.clone();
        let stop = Arc::new(move || left.load(Ordering::Relaxed));
        f.store.start_restore(&f.ctx, &Model, prompt, &[], None, stop)
    }

    /// Holds the next restore's thread before it reads, until the returned
    /// sender is dropped.
    fn hold_restore(f: &mut Fixture) -> std::sync::mpsc::Sender<()> {
        let (open, gate) = std::sync::mpsc::channel::<()>();
        f.store.restore_gate = Some(Box::new(move |_| {
            let _ = gate.recv();
        }));
        open
    }

    /// Waits for the thread as the scheduler does, then ends the restore.
    fn finish_restore(f: &mut Fixture, ready: &AtomicBool) {
        while !ready.load(Ordering::Acquire) {
            std::thread::park();
        }
        f.store.finish_restore(&f.ctx, &Model);
        assert_eq!(f.store.restoring_bytes(), None);
    }

    /// A store of one resident session beside a spilled one of 899 tokens
    /// with checkpoints at 299, 499 and 699 ([`answered`]), its lineage.
    fn answered_and_spilled(tag: &str) -> (Fixture, Vec<u32>) {
        let mut f = fixture(tag, 1_000_000, None);
        let lineage = answered(&mut f);
        serve(&mut f, &prompt(2, 300));
        assert!(entry_of(&f, &lineage).is_some(), "spilled");
        (f, lineage)
    }

    fn entry_of(f: &Fixture, tokens: &[u32]) -> Option<String> {
        let entries = f.store.disk().expect("disk").entries();
        entries.iter().find(|e| e.tokens == tokens).map(|e| e.id.clone())
    }

    #[test]
    fn a_session_restored_ahead_is_what_the_acquire_would_have_restored() {
        let (mut f, lineage) = answered_and_spilled("restore-live");
        let id = f.store.disk().unwrap().entries()[0].lineage.expect("lineage").id;
        let next = [lineage.clone(), prompt(7, 20)].concat();
        let never = Arc::new(AtomicBool::new(false));
        let ready = start_restore(&mut f, &next, &never).expect("only on disk");
        finish_restore(&mut f, &ready);
        assert!(entry_of(&f, &lineage).is_some(), "kept until the request is done");
        let (acquired, _) = serve_then(&mut f, &next, |_| {});
        assert_eq!((acquired.reused, acquired.forked), (lineage.len(), false));
        assert!(acquired.from_disk.is_some());
        assert_eq!(acquired.evictions.evicted, 1, "what making room for it cost");
        let resident = f.store.entries.iter().find(|s| s.tokens == next).unwrap();
        assert_holds(&resident.state, &next);
        assert_eq!(resident.lineage.id, id, "the lineage came back with it");
        assert_eq!(entry_of(&f, &lineage), None, "the stale copy went");

        // Resident now: nothing to restore for the next turn.
        let more = [next, prompt(8, 20)].concat();
        assert!(start_restore(&mut f, &more, &never).is_none());
    }

    #[test]
    fn a_restore_from_an_earlier_checkpoint_or_a_durable_entry_is_a_fork() {
        let (mut f, lineage) = answered_and_spilled("restore-fork");
        let id = f.store.disk().unwrap().entries()[0].lineage.expect("lineage").id;
        let next = diverging(&lineage, 750);
        let never = Arc::new(AtomicBool::new(false));
        let ready = start_restore(&mut f, &next, &never).expect("only on disk");
        finish_restore(&mut f, &ready);
        let acquired = f.store.acquire(&f.ctx, &Model, &next, &[], None).expect("next");
        assert_eq!((acquired.reused, acquired.forked), (699, true));
        assert!(acquired.from_disk.is_some());
        assert_holds(&acquired.session.state, &lineage[..699]);
        assert_ne!(acquired.session.lineage.id, id);
        assert!(entry_of(&f, &lineage).is_some(), "a fork leaves the entry");

        let preamble = prompt(5, 400);
        let mut state = State { data: vec![], recurrent: 0, capacity: 0 };
        state.feed(&preamble);
        let snapshot = state.snapshot(&f.ctx).expect("snapshot");
        f.store
            .store_durable(&preamble, &[], None, &state, &snapshot)
            .expect("store")
            .expect("kept");
        let task = [preamble.clone(), prompt(6, 20)].concat();
        let ready = start_restore(&mut f, &task, &never).expect("only on disk");
        finish_restore(&mut f, &ready);
        let (acquired, _) = serve(&mut f, &task);
        assert_eq!((acquired.reused, acquired.forked), (400, true));
        assert!(entry_of(&f, &preamble).is_some(), "made to be hit again");
    }

    #[test]
    fn a_session_being_restored_is_out_of_sight_and_counts_in_the_budget() {
        let (mut f, lineage) = answered_and_spilled("restore-budget");
        let next = [lineage.clone(), prompt(7, 20)].concat();
        let never = Arc::new(AtomicBool::new(false));
        let open = hold_restore(&mut f);
        let ready = start_restore(&mut f, &next, &never).expect("started");
        let bytes = f.store.restoring_bytes().expect("reading");
        assert!(bytes >= next.len() * BYTES_PER_TOKEN);
        assert_eq!((f.store.len(), f.store.used_bytes()), (0, 0), "room was made");
        assert!(start_restore(&mut f, &next, &never).is_none(), "one at a time");

        // Of the 1 MB budget less than one 300-token session is left, where
        // two would fit without the restore: the second evicts the first.
        serve(&mut f, &prompt(3, 300));
        let (acquired, released) = serve(&mut f, &prompt(4, 300));
        assert_eq!(acquired.evictions.evicted + released.evicted, 1);
        assert_eq!(f.store.len(), 1);

        drop(open);
        finish_restore(&mut f, &ready);
        assert_eq!(f.store.len(), 2);
        let (acquired, _) = serve(&mut f, &next);
        assert_eq!(acquired.reused, lineage.len());
    }

    #[test]
    fn a_session_being_restored_takes_from_the_room_of_a_write_ahead() {
        let mut f = fixture("restore-write-ahead", 1_800_000, Some(300_000));
        let lineage = answered(&mut f);
        assert!(f.store.evict_lru(&f.ctx));
        assert!(entry_of(&f, &lineage).is_some(), "spilled");
        serve(&mut f, &prompt(2, 300));
        serve(&mut f, &prompt(3, 300));
        let next = [lineage, prompt(7, 20)].concat();
        let never = Arc::new(AtomicBool::new(false));
        let open = hold_restore(&mut f);
        let ready = start_restore(&mut f, &next, &never).expect("started");
        assert_eq!(f.store.len(), 2, "room for all three");
        let reading = f.store.restoring_bytes().expect("reading");
        let room = f.store.budget_bytes() - f.store.used_bytes();
        let target = f.store.headroom_target(300_000);
        assert!(room >= target && room - reading < target);
        // Only the restore makes the room short: the older session is written.
        assert_eq!(settle(&mut f), 1);
        assert!(matches!(copy_of(&f, 2), Some(DiskCopy::Written(_))));
        drop(open);
        finish_restore(&mut f, &ready);
    }

    #[test]
    fn a_client_that_leaves_during_the_read_costs_only_the_read() {
        let (mut f, lineage) = answered_and_spilled("restore-left");
        let next = [lineage.clone(), prompt(7, 20)].concat();
        let left = Arc::new(AtomicBool::new(false));
        let open = hold_restore(&mut f);
        let ready = start_restore(&mut f, &next, &left).expect("started");
        left.store(true, Ordering::Relaxed);
        drop(open);
        finish_restore(&mut f, &ready);
        assert!(f.store.is_empty());

        // It may also leave between the end of the read and the handover.
        let left = Arc::new(AtomicBool::new(false));
        let ready = start_restore(&mut f, &next, &left).expect("again");
        while !ready.load(Ordering::Acquire) {
            std::thread::park();
        }
        left.store(true, Ordering::Relaxed);
        finish_restore(&mut f, &ready);
        assert!(f.store.is_empty());

        assert!(entry_of(&f, &lineage).is_some(), "stopped is not damaged");
        let (retry, _) = serve(&mut f, &next);
        assert_eq!(retry.reused, lineage.len());
    }

    #[test]
    fn a_damaged_entry_is_dropped_and_the_request_starts_fresh() {
        for file in ["prefix.bin", "ckpt-899.bin"] {
            let (mut f, lineage) = answered_and_spilled("restore-damaged");
            assert_eq!(lineage.len(), 899);
            let id = entry_of(&f, &lineage).expect("entry");
            let path = f.root.join("fake").join(&id).join(file);
            let bytes = std::fs::read(&path).expect("file");
            std::fs::write(&path, &bytes[..bytes.len() - 1]).expect("truncate");
            let next = [lineage.clone(), prompt(7, 20)].concat();
            let never = Arc::new(AtomicBool::new(false));
            let ready = start_restore(&mut f, &next, &never).expect("started");
            finish_restore(&mut f, &ready);
            assert_eq!(entry_of(&f, &lineage), None, "{file}");
            let (acquired, _) = serve(&mut f, &next);
            assert_eq!((acquired.reused, acquired.from_disk), (0, None), "{file}");
        }
    }

    #[test]
    fn a_gpu_fault_while_restoring_keeps_the_entry_and_reads_nothing_again() {
        for at in [FaultAt::NewState, FaultAt::Restore] {
            let (mut f, lineage) = answered_and_spilled("restore-fault");
            let next = [lineage.clone(), prompt(7, 20)].concat();
            let never = Arc::new(AtomicBool::new(false));
            FAULT_AT.set(Some(at));
            let ready = start_restore(&mut f, &next, &never);
            assert_eq!(ready.is_some(), at == FaultAt::Restore);
            if let Some(ready) = ready {
                assert_eq!(f.ctx.fault(), None);
                finish_restore(&mut f, &ready);
            }
            assert!(f.ctx.fault().is_some());
            assert!(f.store.entries.iter().all(|s| s.restored.is_none()));
            assert!(entry_of(&f, &lineage).is_some(), "the entry is not to blame");

            let reads = PREFIX_READS.get();
            assert!(f.store.acquire(&f.ctx, &Model, &next, &[], None).is_err());
            assert_eq!(PREFIX_READS.get(), reads, "read for a GPU that is gone");
            assert!(entry_of(&f, &lineage).is_some(), "the entry is not to blame");
        }
    }

    #[test]
    fn a_gpu_fault_in_a_restore_in_place_keeps_the_entry() {
        let (mut f, lineage) = answered_and_spilled("restore-fault-in-place");
        let next = [lineage.clone(), prompt(7, 20)].concat();
        FAULT_AT.set(Some(FaultAt::Restore));
        assert!(f.store.acquire(&f.ctx, &Model, &next, &[], None).is_err());
        assert!(f.ctx.fault().is_some());
        assert!(entry_of(&f, &lineage).is_some());
    }

    #[test]
    fn a_restored_session_keeps_the_cache_key_that_breaks_ties() {
        let mut f = fixture("restore-key", 1_000_000, None);
        let turn = prompt(1, 300);
        let key = Some("conversation");
        serve_keyed(&mut f, &turn, key, |_| {});
        assert!(f.store.evict_lru(&f.ctx));
        assert!(entry_of(&f, &turn).is_some(), "spilled");

        let next = [turn.clone(), prompt(7, 20)].concat();
        let open = hold_restore(&mut f);
        let ready = f
            .store
            .start_restore(&f.ctx, &Model, &next, &[], key, Arc::new(|| false))
            .expect("only on disk");
        // The same turn sent again meanwhile leaves a session that ties with
        // the restored one in everything but its age.
        serve_keyed(&mut f, &turn, key, |_| {});
        drop(open);
        finish_restore(&mut f, &ready);
        assert_eq!(f.store.len(), 2);

        let acquired = f.store.acquire(&f.ctx, &Model, &next, &[], key).expect("next");
        assert_eq!(acquired.reused, turn.len());
        assert!(acquired.from_disk.is_some(), "the request takes what it waited for");
        assert!(f.store.entries.iter().all(|s| s.restored.is_none()), "none orphaned");
    }

    #[test]
    fn a_restore_outlives_the_deletion_of_its_entry() {
        let (mut f, lineage) = answered_and_spilled("restore-deleted");
        let next = [lineage.clone(), prompt(7, 20)].concat();
        let never = Arc::new(AtomicBool::new(false));
        let open = hold_restore(&mut f);
        let ready = start_restore(&mut f, &next, &never).expect("started");
        let id = entry_of(&f, &lineage).expect("entry");
        f.store.disk.as_mut().expect("disk").remove(&id);
        drop(open);
        finish_restore(&mut f, &ready);
        let acquired = f.store.acquire(&f.ctx, &Model, &next, &[], None).expect("next");
        assert_eq!(acquired.reused, lineage.len());
        assert_holds(&acquired.session.state, &lineage);
    }

    #[test]
    fn dropping_the_sessions_stops_the_read_and_joins_its_thread() {
        let (mut f, lineage) = answered_and_spilled("restore-dropped");
        let next = [lineage.clone(), prompt(7, 20)].concat();
        let never = Arc::new(AtomicBool::new(false));
        let stopped = Arc::new(AtomicBool::new(false));
        let seen = stopped.clone();
        // Reads nothing until it is told to stop: only the drop can do that.
        f.store.restore_gate = Some(Box::new(move |stop| {
            while !stop() {
                std::thread::yield_now();
            }
            seen.store(true, Ordering::Release);
        }));
        start_restore(&mut f, &next, &never).expect("started");
        f.store.drop_all();
        assert!(stopped.load(Ordering::Acquire), "joined");
        assert_eq!(f.store.restoring_bytes(), None);
        assert!(f.store.is_empty() && entry_of(&f, &lineage).is_some());
    }

    #[test]
    fn a_restored_session_nobody_took_is_evicted_without_a_write() {
        for at in [899, 750] {
            let (mut f, lineage) = answered_and_spilled("restore-unused");
            let next = [lineage[..at].to_vec(), prompt(7, 20)].concat();
            let never = Arc::new(AtomicBool::new(false));
            let ready = start_restore(&mut f, &next, &never).expect("started");
            finish_restore(&mut f, &ready);
            assert_eq!(f.store.len(), 1);
            f.store.evictions = Evictions::default();
            assert!(f.store.evict_lru(&f.ctx));
            let evictions = f.store.evictions;
            assert_eq!((evictions.evicted, evictions.spilled), (1, 0), "at {at}");
            assert!(entry_of(&f, &lineage).is_some(), "at {at}");
        }
    }

    #[test]
    fn a_lineage_checked_out_during_the_read_is_not_handed_out_twice() {
        let mut f = fixture("restore-lineage", 700_000, Some(300_000));
        let a = prompt(1, 300);
        serve(&mut f, &a);
        serve(&mut f, &prompt(2, 300));
        settle(&mut f);
        let id = resident_lineage(&f, 1).expect("a");
        // A is evicted (a drop, its copy is on disk) and comes back twice.
        assert!(f.store.evict_lru(&f.ctx));
        let next = [a.clone(), prompt(8, 20)].concat();
        let never = Arc::new(AtomicBool::new(false));
        let open = hold_restore(&mut f);
        let ready = start_restore(&mut f, &next, &never).expect("started");
        let first = f.store.acquire(&f.ctx, &Model, &next, &[], None).expect("first");
        assert_eq!(first.session.lineage.id, id);
        drop(open);
        finish_restore(&mut f, &ready);
        let second = f.store.acquire(&f.ctx, &Model, &next, &[], None).expect("second");
        assert_eq!((first.reused, second.reused), (300, 300));
        assert_ne!(second.session.lineage.id, id);
    }

    // --- the acquire reserve ---------------------------------------------------

    /// The fixture's store with `reserve` bytes kept free for each request.
    fn reserving(tag: &str, budget: usize, reserve: usize) -> Fixture {
        let mut f = fixture(tag, budget, None);
        let store = std::mem::replace(&mut f.store, SessionStore::new(budget, 16, 3));
        f.store = store.with_acquire_reserve(reserve);
        f
    }

    /// What a fitted --memory-limit-gb load relies on: an acquire leaves the
    /// reserve free of resident sessions before it allocates (a fork's
    /// source among them), and so does one that takes a session as is.
    #[test]
    fn an_acquire_leaves_the_reserve_free_before_it_allocates() {
        // Three 300-token sessions fit; the reserve is one of 500 tokens.
        let (budget, reserve) = (1_000_000, 500 * BYTES_PER_TOKEN);
        let mut f = reserving("reserve", budget, reserve);
        let fits = |store: &SessionStore<Model>| {
            assert!(
                store.used_bytes() + reserve <= budget,
                "{} resident",
                store.used_bytes()
            );
        };
        serve_then(&mut f, &prompt(1, 300), fits);
        serve_then(&mut f, &prompt(2, 300), fits);
        // A third would fit the budget, not next to the reserve.
        let (third, _) = serve_then(&mut f, &prompt(3, 300), fits);
        assert_eq!(third.evictions.evicted, 1);
        assert_eq!(f.store.len(), 2);
        // Taken as is: what stays leaves the reserve, nothing goes.
        let turn = [prompt(3, 300), prompt(9, 100)].concat();
        let (acquired, _) = serve_then(&mut f, &turn, fits);
        assert_eq!((acquired.reused, acquired.evictions.evicted), (300, 0));
        // A fork of the 400-token session: the other one goes first, the
        // source stays.
        let regenerate = [&turn[..300], &[4242u32][..]].concat();
        let (acquired, _) = serve_then(&mut f, &regenerate, |store| {
            fits(store);
            assert!(store.entries.iter().any(|s| s.tokens == turn));
        });
        assert_eq!((acquired.reused, acquired.forked), (299, true));
        assert_eq!(acquired.evictions.evicted, 1);
        assert_eq!(f.store.len(), 2);
    }

    /// A fork whose source alone leaves less than the reserve rewinds the
    /// source in place instead of copying it.
    #[test]
    fn a_fork_that_does_not_fit_next_to_its_source_cuts_back() {
        let (budget, reserve) = (1_000_000, 700 * BYTES_PER_TOKEN);
        let mut f = reserving("reserve-cut", budget, reserve);
        serve(&mut f, &prompt(1, 300));
        let turn = [prompt(1, 300), prompt(9, 100)].concat();
        serve(&mut f, &turn);
        let regenerate = [&turn[..300], &[4242u32][..]].concat();
        let (acquired, _) = serve(&mut f, &regenerate);
        assert_eq!(
            (acquired.reused, acquired.forked, acquired.cut_back),
            (299, false, Some(101))
        );
        assert_eq!(f.store.len(), 1);
        assert_holds(&f.store.entries[0].state, &regenerate);
    }

    // --- cutting back in place ------------------------------------------------

    #[test]
    fn a_divergence_inside_the_latest_request_cuts_the_session_back_in_place() {
        let mut f = fixture("cut-back", 10_000_000, None);
        let lineage = answered(&mut f);
        let before = f.store.used_bytes();
        let next = diverging(&lineage, 750);
        let (acquired, _) = serve(&mut f, &next);
        // The answer's tail from 699 on is gone, not copied: one session,
        // the same state, no more bytes than it held.
        assert_eq!((acquired.reused, acquired.forked), (699, false));
        assert_eq!(acquired.cut_back, Some(lineage.len() - 699));
        assert_eq!(f.store.len(), 1);
        assert!(f.store.used_bytes() <= before);
        assert_holds(&f.store.entries[0].state, &next);
        assert_eq!(f.store.entries[0].tokens, next);
        // Its checkpoints: the prompt end, the decode checkpoint below the
        // seam (dropped at the release, it lies where this request began)
        // and this request's own prompt end.
        assert_eq!(positions_of(&f, 1), [299, next.len() - 1]);
        // The prompt end of the first request still serves a regeneration.
        let regenerate = [&lineage[..300], &[4242u32][..]].concat();
        let (again, _) = serve(&mut f, &regenerate);
        assert_eq!((again.reused, again.forked, again.cut_back), (299, true, None));
        assert_eq!(f.store.len(), 2);
    }

    #[test]
    fn a_divergence_before_the_latest_request_forks_as_before() {
        let mut f = fixture("cut-back-fork", 10_000_000, None);
        let lineage = answered(&mut f);
        // The next turn extends the live end: it began at 899.
        let turn = [lineage.clone(), prompt(7, 100)].concat();
        serve(&mut f, &turn);
        // A prompt that diverges inside the first answer discards more than
        // the latest request appended: the long lineage must survive.
        let other = diverging(&lineage, 600);
        let (acquired, _) = serve(&mut f, &other);
        assert_eq!(
            (acquired.reused, acquired.forked, acquired.cut_back),
            (299, true, None)
        );
        assert_eq!(f.store.len(), 2);
        let kept = f.store.entries.iter().find(|s| s.tokens == turn);
        assert_holds(&kept.expect("the original survives").state, &turn);
    }

    #[test]
    fn a_second_conversation_sharing_only_the_resumed_prefix_forks() {
        let mut f = fixture("cut-back-second", 10_000_000, None);
        let lineage = answered(&mut f);
        // Conversation A resumes at the prompt end (299) and appends a long
        // question of its own, so its latest request began at 299.
        let a = [&lineage[..300], &prompt(8, 400)[..]].concat();
        serve(&mut f, &a);
        // Conversation B shares only those 300 tokens. It resumes at 299 too,
        // at or after A's request start but before A's answer: cutting A back
        // would discard A's whole question.
        let b = [&lineage[..300], &prompt(9, 400)[..]].concat();
        let (acquired, _) = serve(&mut f, &b);
        assert_eq!(
            (acquired.reused, acquired.forked, acquired.cut_back),
            (299, true, None)
        );
        let kept = f.store.entries.iter().find(|s| s.tokens == a);
        assert_holds(&kept.expect("conversation A survives").state, &a);
    }

    #[test]
    fn cutting_back_a_session_written_ahead_deletes_its_stale_copy() {
        let mut f = fixture("cut-back-ahead", 1_500_000, Some(300_000));
        let lineage = answered(&mut f);
        serve(&mut f, &prompt(2, 300));
        // 301 000 free, a new session as large as the answered one wanted:
        // the answered session (least recently used) is written ahead.
        assert_eq!(settle(&mut f), 1);
        assert!(matches!(copy_of(&f, 1), Some(DiskCopy::Written(_))));
        let next = diverging(&lineage, 750);
        let (acquired, _) = serve(&mut f, &next);
        assert_eq!(
            (acquired.reused, acquired.cut_back),
            (699, Some(lineage.len() - 699))
        );
        assert!(acquired.from_disk.is_none());
        // The copy held the longer lineage: gone, and the session has none.
        assert_eq!(copy_of(&f, 1), Some(DiskCopy::None));
        let disk = f.store.disk().expect("disk");
        assert!(!disk.entries().iter().any(|e| e.tokens == lineage));
        assert_eq!(disk.len(), 0);
    }

    #[test]
    fn a_prompt_that_cuts_back_the_session_being_written_cancels_the_write() {
        let mut f = fixture("cut-back-parked", 1_500_000, Some(300_000));
        let gate = Arc::new(AtomicBool::new(true));
        f.store.write_gate = Some(gate.clone());
        let lineage = answered(&mut f);
        serve(&mut f, &prompt(2, 300));
        assert!(f.store.write_ahead(&f.ctx), "the write of the answer is held");
        let next = diverging(&lineage, 750);
        let (acquired, _) = serve(&mut f, &next);
        // Taken back from the write as any resume of it is, then cut back.
        assert_eq!(acquired.evictions.cancelled, 1);
        assert_eq!(
            (acquired.reused, acquired.cut_back),
            (699, Some(lineage.len() - 699))
        );
        assert!(!f.store.writing());
        assert_eq!(f.store.disk().expect("disk").len(), 0);
        assert_eq!(entry_dirs(&f), 0);
        let cut = f.store.entries.iter().find(|s| s.tokens == next);
        assert_holds(&cut.expect("cut back").state, &next);
        gate.store(false, Ordering::Release);
    }

    /// The lineage id of the resident session whose prompt starts at `seed`.
    fn resident_lineage(f: &Fixture, seed: u32) -> Option<u64> {
        f.store
            .entries
            .iter()
            .find(|s| s.tokens.first() == Some(&(seed * 1000)))
            .map(|s| s.lineage.id)
    }

    #[test]
    fn a_lineage_is_kept_by_an_extension_and_new_for_a_new_session_or_a_fork() {
        let mut f = fixture("lineage-resident", 2_000_000, None);
        let a = prompt(1, 300);
        serve(&mut f, &a);
        let id_a = resident_lineage(&f, 1).expect("a");
        serve(&mut f, &prompt(2, 300));
        let id_b = resident_lineage(&f, 2).expect("b");
        assert!(id_b > id_a, "a new session takes the next id");

        // Extending the live end keeps the lineage.
        let mut longer = a.clone();
        longer.extend(prompt(9, 20));
        let (acquired, _) = serve(&mut f, &longer);
        assert_eq!((acquired.reused, acquired.forked), (300, false));
        assert_eq!(resident_lineage(&f, 1), Some(id_a));

        // A prompt that leaves the lineage at its first checkpoint (299,
        // before the latest request's answer) forks: a lineage of its own,
        // and the original keeps its id.
        let mut fork = a[..299].to_vec();
        fork.extend(prompt(7, 30));
        let (acquired, _) = serve(&mut f, &fork);
        assert_eq!((acquired.reused, acquired.forked), (299, true));
        let ids: Vec<u64> = f.store.entries.iter().map(|s| s.lineage.id).collect();
        assert_eq!(ids.len(), 3);
        assert!(ids.contains(&id_a) && ids.contains(&id_b));
        assert!(ids.iter().all(|&id| id == id_a || id == id_b || id > id_b));
        // The view lists each once, with its tier.
        let view = f.store.entries_view();
        assert_eq!(view.len(), 3);
        assert!(view.iter().all(|e| !e.on_disk && e.lineage.is_some()));
    }

    #[test]
    fn a_lineage_survives_the_disk_tier_and_the_counter_starts_above_it() {
        // One 300-token session fits: the second evicts the first to disk.
        let mut f = fixture("lineage-disk", 400_000, None);
        let a = prompt(1, 300);
        serve(&mut f, &a);
        let id_a = resident_lineage(&f, 1).expect("a");
        serve(&mut f, &prompt(2, 300));
        let disk = f.store.disk().expect("disk");
        assert_eq!(disk.len(), 1);
        assert_eq!(disk.entries()[0].lineage.map(|l| l.id), Some(id_a));
        assert_eq!(disk.max_lineage(), Some(id_a));
        let view = f.store.entries_view();
        assert!(
            view.iter().any(|e| e.on_disk && e.lineage.map(|l| l.id) == Some(id_a))
        );

        // A store opened over the same tier (a restart) hands out ids above
        // every id on disk, through its own counter or the process's.
        let reopened = DiskStore::open(&f.root, "fake", 1 << 30, 0).expect("reopen");
        assert_eq!(reopened.max_lineage(), Some(id_a));
        let counter = Arc::new(Lineages::default());
        let restarted = SessionStore::<Model>::new(1 << 30, 16, 3)
            .with_disk(reopened)
            .with_lineages(counter.clone());
        assert!(counter.next().id > id_a);
        drop(restarted);

        // Resumed at its live end, the entry is consumed and the session is
        // the same lineage again.
        let mut longer = a.clone();
        longer.extend(prompt(9, 20));
        let acquired = f.store.acquire(&f.ctx, &Model, &longer, &[], None).expect("a");
        assert!(acquired.from_disk.is_some());
        assert!(!acquired.forked);
        assert_eq!(acquired.session.lineage.id, id_a);
    }

    #[test]
    fn a_copy_written_ahead_of_a_checked_out_session_restores_as_a_new_lineage() {
        // Batching: a request holds A checked out while its copy written
        // ahead is still on disk, and a second request resumes that copy at
        // its live end. Two living sessions must not share A's id.
        let mut f = fixture("lineage-shared", 700_000, Some(300_000));
        let a = prompt(1, 300);
        serve(&mut f, &a);
        serve(&mut f, &prompt(2, 300));
        assert_eq!(settle(&mut f), 1, "A is written ahead");
        let id_a = resident_lineage(&f, 1).expect("a");

        let mut first = a.clone();
        first.extend(prompt(8, 20));
        let held = f.store.acquire(&f.ctx, &Model, &first, &[], None).expect("first");
        assert_eq!((held.reused, held.from_disk.is_some()), (300, false), "A itself");
        assert_eq!(held.session.lineage.id, id_a);
        assert!(f.store.lineage_held(id_a), "checked out");

        let mut second = a.clone();
        second.extend(prompt(9, 20));
        let copy = f.store.acquire(&f.ctx, &Model, &second, &[], None).expect("second");
        assert!(copy.from_disk.is_some() && !copy.forked, "the copy, at its live end");
        assert_ne!(copy.session.lineage.id, id_a, "a lineage of its own");

        // A request that fails drops its session: no longer held.
        drop(held);
        assert!(!f.store.lineage_held(id_a));
        drop(copy);
    }

    #[test]
    fn the_lineage_counter_starts_from_the_clock_and_above_the_disk() {
        let counter = Lineages::starting_at(1_760_000_000_000);
        assert_eq!(counter.next().id, 1_760_000_000_000_000);
        assert_eq!(counter.next().id, 1_760_000_000_000_001);
        // Below the seed, the disk does not move it; above it, it does.
        counter.raise_above(5);
        assert_eq!(counter.next().id, 1_760_000_000_000_002);
        counter.raise_above(1_760_000_000_000_900);
        assert_eq!(counter.next().id, 1_760_000_000_000_901);
        // A later start begins above everything an earlier one could have
        // handed out at under 1000 ids per millisecond; JSON keeps it exact.
        let later = Lineages::starting_at(1_760_000_000_001);
        assert!(later.next().id > 1_760_000_000_000_901);
        let now = Lineages::default().next().id;
        assert!((1_760_000_000_000_000..1 << 53).contains(&now));
    }

    #[test]
    fn prefix_block_decode_checkpoints_give_64_token_resume_under_retok_drift() {
        let mut f = fixture("retok-block64", 10_000_000, None);
        f.store = std::mem::replace(&mut f.store, SessionStore::new(10_000_000, 16, 3))
            .with_prefix_block_checkpoints(4);
        // Turn 1: 300-token prompt + 240-token assistant reply. With 64-token
        // prefix block checkpoints (vs 2048-token default), checkpoints land at
        // 363, 427, 491, keeping wasted re-prefill <= 64 tokens when tool-call
        // JSON near the end of the reply re-tokenizes differently.
        let p1 = prompt(1, 300);
        let reply1 = prompt(5, 240);
        serve_generating(&mut f, &p1, &reply1);
        let lineage = [p1, reply1[..239].to_vec()].concat();
        assert_eq!(positions_of(&f, 1), [299, 363, 427, 491]);

        // Turn 2: re-tokenization drift 20 tokens before the end of reply1 (at 519).
        let next = diverging(&lineage, 519);
        let (acquired, _) = serve(&mut f, &next);
        // Resumes at 491 (only 28 tokens before divergence) instead of rewinding
        // all the way to 299 (220 tokens wasted).
        assert_eq!(acquired.reused, 491);
        assert_eq!(acquired.cut_back, Some(lineage.len() - 491));
        assert!(!acquired.forked);
        assert_eq!(acquired.agreement, 519);
        let served = f.store.entries.iter().find(|s| s.tokens == next).expect("served");
        assert_holds(&served.state, &next);
    }

    #[test]
    fn multi_turn_retokenization_resume_enforces_exact_prefix_invariant() {
        use crate::transcript::{DivergenceKind, TurnMarkers};

        let markers =
            TurnMarkers { im_start: 901, im_end: 902, assistant: vec![903, 904] };
        let mut f = fixture("retok-multiturn", 10_000_000, None);
        f.store = std::mem::replace(&mut f.store, SessionStore::new(10_000_000, 16, 3))
            .with_prefix_block_checkpoints(4)
            .with_turn_markers(markers.clone());

        // Turn 1: system + user1 (200 tokens) + assistant header + 160-token reply.
        let mut p1 = prompt(1, 197);
        p1.extend_from_slice(&[901, 903, 904]); // <|im_start|>assistant\n
        let reply1 = prompt(2, 160);
        serve_generating(&mut f, &p1, &reply1);
        let lineage = [p1.clone(), reply1[..159].to_vec()].concat();

        // Turn 2a: drift inside assistant reply (token 340) -> cuts back in place
        // to the 64-token checkpoint at 327 (199 + 128), NEVER past exact_lcp (340).
        let mut t2_drift = lineage[..340].to_vec();
        t2_drift.extend_from_slice(&[8888, 8889, 902, 904, 700, 701]);
        let acq = f
            .store
            .acquire_with_retokenization(
                &f.ctx,
                &Model,
                &t2_drift,
                &[],
                None,
                Some(&markers),
                None,
            )
            .expect("acquire drift");
        assert_eq!(acq.reused, 327);
        assert!(acq.cut_back.is_some());
        let div = acq.divergence.expect("divergence");
        assert_eq!(div.kind, DivergenceKind::AssistantBoundaryDrift);
        assert_eq!(div.exact_lcp, 340);
        assert!(acq.reused <= div.safe_resume_limit);
        // Complete turn 2a and release back into store.
        let mut s = acq.session;
        s.state.feed(&t2_drift[acq.reused..t2_drift.len() - 1]);
        let snap = s.state.snapshot(&f.ctx).expect("snap");
        s.add_checkpoint(snap);
        s.state.feed(&t2_drift[t2_drift.len() - 1..]);
        s.tokens.truncate(acq.reused);
        s.tokens.extend_from_slice(&t2_drift[acq.reused..]);
        f.store.release(&f.ctx, s, &[], None);

        // Negative test: edit inside the user message (token 50, before any
        // checkpoint) MUST NOT resume across divergent prior context.
        let mut edited = t2_drift.clone();
        edited[50] = 99_999;
        let acq_neg = f
            .store
            .acquire_with_retokenization(
                &f.ctx,
                &Model,
                &edited,
                &[],
                None,
                Some(&markers),
                None,
            )
            .expect("acquire neg");
        assert_eq!(acq_neg.reused, 0);
        let div_neg = acq_neg.divergence.expect("divergence neg");
        assert_eq!(div_neg.kind, DivergenceKind::SemanticMismatch);
        assert_eq!(div_neg.exact_lcp, 50);
        assert!(acq_neg.reused <= div_neg.safe_resume_limit);
    }

    #[test]
    fn opener_retokenization_within_boundary_slack_cuts_back_in_place() {
        let mut f = fixture("retok-opener-slack", 10_000_000, None);
        // First request creates a 300-token session (ckpt at 299).
        let p1 = prompt(1, 300);
        serve(&mut f, &p1);
        // Second request extends by 100 tokens (request_start=300, answer_start=399),
        // also recording a checkpoint at 390 (9 tokens before answer_start, right
        // before the assistant opener) and generating 50 tokens.
        let mut p2 = p1.clone();
        p2.extend(prompt(2, 100));
        let acq = f.store.acquire(&f.ctx, &Model, &p2, &[], None).expect("acq p2");
        let mut session = acq.session;
        session.state.feed(&p2[300..390]);
        session.add_checkpoint(session.state.snapshot(&f.ctx).expect("hdr ckpt"));
        session.state.feed(&p2[390..399]);
        session.add_checkpoint(session.state.snapshot(&f.ctx).expect("end ckpt"));
        session.state.feed(&p2[399..]);
        let generated = prompt(3, 50);
        session.state.feed(&generated);
        session.tokens.extend_from_slice(&p2[300..]);
        session.tokens.extend_from_slice(&generated);
        f.store.release(&f.ctx, session, &[], None);

        // Next turn's tokenizer merged tokens at 396 (3 tokens before answer_start=399).
        // Checkpoint 390 is > request_start (300) and within RETOKENIZATION_BOUNDARY_SLACK (64)
        // of answer_start (399), so it cuts back in place instead of forking!
        let mut p3 = p2[..396].to_vec();
        p3.extend(prompt(4, 20));
        let (acq3, _) = serve(&mut f, &p3);
        assert_eq!(acq3.reused, 390);
        assert!(!acq3.forked);
        assert_eq!(acq3.cut_back, Some(450 - 390));
        assert_eq!(f.store.len(), 1);
    }

    #[test]
    fn acquire_with_retokenization_resets_divergence_kind_on_image_mismatch() {
        use super::super::CachedImage;
        use crate::transcript::{DivergenceKind, TurnMarkers};

        let markers =
            TurnMarkers { im_start: 901, im_end: 902, assistant: vec![903, 904] };
        let mut f = fixture("retok-img-mismatch", 10_000_000, None);
        f.store = std::mem::replace(&mut f.store, SessionStore::new(10_000_000, 16, 3))
            .with_turn_markers(markers.clone());

        // Cached turn: 20 text tokens + 10 image placeholders (digest [1; 32]) + assistant turn.
        let mut tokens = prompt(1, 20);
        tokens.extend(std::iter::repeat_n(99u32, 10));
        tokens.extend_from_slice(&[901, 903, 904, 501, 502, 503]);
        let img_a = [CachedImage {
            start: 20,
            len: 10,
            grid_h: 2,
            grid_w: 20,
            digest: [1u8; 32],
        }];
        let acq1 =
            f.store.acquire(&f.ctx, &Model, &tokens, &img_a, None).expect("acq1");
        let mut s = acq1.session;
        s.state.feed(&tokens[..tokens.len() - 1]);
        s.add_checkpoint(s.state.snapshot(&f.ctx).expect("snap"));
        s.state.feed(&tokens[tokens.len() - 1..]);
        s.tokens = tokens.clone();
        f.store.release(&f.ctx, s, &img_a, None);

        // Next turn has identical tokens extending the assistant reply, but a DIFFERENT image
        // digest at position 20: agreement is capped at 20 (< cap), so divergence must be
        // downgraded from ExactPrefix to SemanticMismatch with enclosing_turn = None!
        let mut next = tokens.clone();
        next.extend_from_slice(&[902, 904, 601, 602]);
        let img_b = [CachedImage {
            start: 20,
            len: 10,
            grid_h: 2,
            grid_w: 20,
            digest: [2u8; 32],
        }];
        let acq2 = f
            .store
            .acquire_with_retokenization(
                &f.ctx,
                &Model,
                &next,
                &img_b,
                None,
                Some(&markers),
                None,
            )
            .expect("acq2");
        assert_eq!(acq2.agreement, 20);
        assert_eq!(acq2.reused, 0);
        let div = acq2.divergence.expect("divergence");
        assert_eq!(div.exact_lcp, 20);
        assert_eq!(div.safe_resume_limit, 20);
        assert_eq!(div.kind, DivergenceKind::SemanticMismatch);
        assert_eq!(div.enclosing_turn, None);
    }

    #[test]
    fn acquire_with_decoder_skips_decode_on_exact_hits_and_classifies_canonical_drift()
    {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::transcript::{DivergenceKind, TurnMarkers};

        let markers =
            TurnMarkers { im_start: 901, im_end: 902, assistant: vec![903, 904] };
        let mut f = fixture("retok-decoder-e2e", 10_000_000, None);
        f.store = std::mem::replace(&mut f.store, SessionStore::new(10_000_000, 16, 3))
            .with_prefix_block_checkpoints(4)
            .with_turn_markers(markers);
        assert_eq!(f.store.decode_interval(), 64);

        // Synthetic vocabulary mapping token IDs to assistant/tool-call pieces:
        // - 500..660: shared assistant prose ("x ")
        // - 700: `<tool_call>{"b": 2, "a": 1}</tool_call>` (original generated)
        // - 701, 702: `<tool_call>{"a":1,` + `"b":2}</tool_call>` (reformatted JSON)
        // - 703, 704: `<tool_call>{"b": 2, ` + `"a": 1}</tool_call>` (pure BPE retok)
        // - 705: `<tool_call>{"a":99,"b":2}</tool_call>` (semantic edit)
        let decode_calls = AtomicUsize::new(0);
        let decode = |ids: &[u32]| -> anyhow::Result<String> {
            decode_calls.fetch_add(1, Ordering::Relaxed);
            let mut out = String::new();
            for &id in ids {
                match id {
                    700 => out.push_str(r#"<tool_call>{"b": 2, "a": 1}</tool_call>"#),
                    701 => out.push_str(r#"<tool_call>{"a":1,"#),
                    702 => out.push_str(r#""b":2}</tool_call>"#),
                    703 => out.push_str(r#"<tool_call>{"b": 2, "#),
                    704 => out.push_str(r#""a": 1}</tool_call>"#),
                    705 => out.push_str(r#"<tool_call>{"a":99,"b":2}</tool_call>"#),
                    _ => out.push_str("x "),
                }
            }
            Ok(out)
        };

        // Turn 1: 140-token prompt ending in `<|im_start|>assistant\n` + 140-token
        // reply ending with tool call token 700 and `<|im_end|>`.
        let mut p1 = prompt(1, 137);
        p1.extend_from_slice(&[901, 903, 904]);
        let mut reply1: Vec<u32> = (500..638).collect();
        reply1.push(700);
        reply1.push(902);
        serve_generating(&mut f, &p1, &reply1);
        // Stored lineage has `p1` (140) + `reply1[..139]` (139) = 279 tokens;
        // 64-token decode checkpoints sit at 139 + 64 = 203 and 139 + 128 = 267.
        let lineage = [p1.clone(), reply1[..139].to_vec()].concat();
        assert_eq!(positions_of(&f, 1), [139, 203, 267]);

        // 1. Exact prefix hit: decoder MUST NOT be called (0 ns overhead).
        let mut exact_next = lineage.clone();
        exact_next.extend_from_slice(&[902, 901, 10, 11, 902, 901, 903, 904]);
        let acq_exact = f
            .store
            .acquire_with_decoder(&f.ctx, &Model, &exact_next, &[], None, &decode)
            .expect("exact acquire");
        assert_eq!(acq_exact.reused, lineage.len());
        assert_eq!(
            acq_exact.divergence.map(|d| d.kind),
            Some(DivergenceKind::ExactPrefix)
        );
        assert_eq!(
            decode_calls.load(Ordering::Relaxed),
            0,
            "decoder must never run on exact prefix hits"
        );
        drop(acq_exact.session);

        // Rebuild turn 1 so its 64-token decode checkpoints [203, 267] are live.
        serve_generating(&mut f, &p1, &reply1);

        // 2. Canonical tool-call JSON drift at token 278 (`700` -> `[701, 702]`):
        //    resumes at 64-token checkpoint 267, cuts back in place, and
        //    classifies as ToolCallReformat.
        let mut tool_drift = lineage[..278].to_vec();
        tool_drift.extend_from_slice(&[701, 702, 902, 901, 10, 11, 902, 901, 903, 904]);
        let acq_tool = f
            .store
            .acquire_with_decoder(&f.ctx, &Model, &tool_drift, &[], None, &decode)
            .expect("tool drift acquire");
        assert_eq!(acq_tool.reused, 267);
        assert!(acq_tool.cut_back.is_some());
        let div_tool = acq_tool.divergence.expect("tool divergence");
        assert_eq!(div_tool.kind, DivergenceKind::ToolCallReformat);
        assert_eq!(div_tool.exact_lcp, 278);
        assert!(acq_tool.reused <= div_tool.safe_resume_limit);
        assert!(decode_calls.load(Ordering::Relaxed) >= 2);
        drop(acq_tool.session);

        // Rebuild turn 1 lineage for pure BPE re-tokenization & semantic-edit tests.
        serve_generating(&mut f, &p1, &reply1);

        // 3. Pure BPE re-tokenization drift (`700` -> `[703, 704]`):
        //    byte-identical decoded text -> RetokenizationDrift.
        let mut bpe_drift = lineage[..278].to_vec();
        bpe_drift.extend_from_slice(&[703, 704, 902, 901, 10, 11, 902, 901, 903, 904]);
        let acq_bpe = f
            .store
            .acquire_with_decoder(&f.ctx, &Model, &bpe_drift, &[], None, &decode)
            .expect("bpe drift acquire");
        assert_eq!(acq_bpe.reused, 267);
        assert!(acq_bpe.cut_back.is_some());
        assert_eq!(
            acq_bpe.divergence.map(|d| d.kind),
            Some(DivergenceKind::RetokenizationDrift)
        );
        drop(acq_bpe.session);

        // 4. Semantic edit (`700` -> `705`): classified as SemanticMismatch while
        //    still strictly enforcing reused <= exact_lcp.
        serve_generating(&mut f, &p1, &reply1);
        let mut sem_edit = lineage[..278].to_vec();
        sem_edit.extend_from_slice(&[705, 902, 901, 10, 11, 902, 901, 903, 904]);
        let acq_sem = f
            .store
            .acquire_with_decoder(&f.ctx, &Model, &sem_edit, &[], None, &decode)
            .expect("semantic edit acquire");
        let div_sem = acq_sem.divergence.expect("semantic divergence");
        assert_eq!(div_sem.kind, DivergenceKind::SemanticMismatch);
        assert!(acq_sem.reused <= div_sem.safe_resume_limit);
        drop(acq_sem.session);

        // 5. Equal-LCP tie-breaking: when a shorter exact-prefix session and a
        //    longer divergent session share the same LCP, the exact-prefix
        //    session wins and skips calling `decode` altogether.
        let mut f_tie = fixture("retok-tie", 8_000_000, None);
        f_tie.store =
            std::mem::replace(&mut f_tie.store, SessionStore::new(8_000_000, 16, 3))
                .with_prefix_block_checkpoints(4)
                .with_turn_markers(TurnMarkers {
                    im_start: 901,
                    im_end: 902,
                    assistant: vec![903, 904],
                });
        let base = prompt(5, 100);
        let mut longer_div = base.clone();
        longer_div.extend(prompt(6, 40));
        serve(&mut f_tie, &longer_div);
        serve(&mut f_tie, &base);
        let calls_before = decode_calls.load(Ordering::Relaxed);
        let mut exact_ext = base.clone();
        exact_ext.extend(prompt(7, 20));
        let acq_tie = f_tie
            .store
            .acquire_with_decoder(&f_tie.ctx, &Model, &exact_ext, &[], None, &decode)
            .expect("tie acquire");
        assert_eq!(acq_tie.reused, base.len());
        assert_eq!(
            acq_tie.divergence.map(|d| d.kind),
            Some(DivergenceKind::ExactPrefix)
        );
        assert_eq!(
            decode_calls.load(Ordering::Relaxed),
            calls_before,
            "exact-prefix tie winner must not invoke decoder"
        );
        drop(acq_tie.session);

        // 6. Unrelated prompt (`lcp == 0`): skips `classify_prefix_divergence`
        //    entirely (no decoder call and `divergence == None`).
        let calls_before = decode_calls.load(Ordering::Relaxed);
        let unrelated = prompt(99, 60);
        let acq_miss = f_tie
            .store
            .acquire_with_decoder(&f_tie.ctx, &Model, &unrelated, &[], None, &decode)
            .expect("unrelated acquire");
        assert_eq!(acq_miss.reused, 0);
        assert!(acq_miss.divergence.is_none());
        assert_eq!(
            decode_calls.load(Ordering::Relaxed),
            calls_before,
            "lcp == 0 cold miss must never invoke decoder"
        );
    }
}
