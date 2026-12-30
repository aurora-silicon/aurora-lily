//! The raw-key ring of a Qwen4 session: its rows, the tail that a checkpoint
//! keeps, and block keys equal to those of a store that keeps every row.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

const RATIO: usize = 4;
/// Values per raw key in the bookkeeping model.
const DIM: usize = 4;

type Row = [bf16; DIM];

/// One layer's raw keys and block keys, in a ring and in a store of every row.
struct Keys {
    ring: Vec<Row>,
    all: Vec<Row>,
    ring_blocks: Vec<Row>,
    all_blocks: Vec<Row>,
}

/// The kernel's pooling: the mean in f32, rounded to bf16.
fn pool(rows: [Row; RATIO]) -> Row {
    std::array::from_fn(|d| {
        bf16::from_f32(rows.iter().map(|r| r[d].to_f32()).sum::<f32>() / RATIO as f32)
    })
}

impl Keys {
    fn new(ring: usize, tokens: usize) -> Self {
        let zero = [bf16::ZERO; DIM];
        Self {
            ring: vec![zero; ring],
            all: vec![zero; tokens],
            ring_blocks: vec![zero; tokens / RATIO],
            all_blocks: vec![zero; tokens / RATIO],
        }
    }

    /// Writes `m` new rows at `first` and builds the blocks they complete, as
    /// one forward pass does.
    fn feed(&mut self, rng: &mut StdRng, first: usize, m: usize) {
        let rows: Vec<Row> = (0..m)
            .map(|_| std::array::from_fn(|_| bf16::from_f32(rng.gen_range(-2.0..2.0))))
            .collect();
        self.all[first..first + m].copy_from_slice(&rows);
        for (row, offset, n) in qsa::raw_key_spans(first, m, self.ring.len()) {
            self.ring[row..row + n].copy_from_slice(&rows[offset..offset + n]);
        }
        for b in first / RATIO..(first + m) / RATIO {
            let token = |i: usize| b * RATIO + i;
            self.all_blocks[b] = pool(std::array::from_fn(|i| self.all[token(i)]));
            let ring = self.ring.len();
            self.ring_blocks[b] =
                pool(std::array::from_fn(|i| self.ring[token(i) % ring]));
        }
    }

    fn tail(&self, pos: usize) -> [Row; RATIO] {
        let mut tail = [[bf16::ZERO; DIM]; RATIO];
        for (row, at, n) in raw_tail_spans(pos, RATIO, self.ring.len()) {
            tail[at..at + n].copy_from_slice(&self.ring[row..row + n]);
        }
        tail
    }

    fn restore(&mut self, pos: usize, tail: &[Row; RATIO]) {
        for (row, at, n) in raw_tail_spans(pos, RATIO, self.ring.len()) {
            self.ring[row..row + n].copy_from_slice(&tail[at..at + n]);
        }
    }

    fn assert_blocks(&self, tokens: usize, what: &str) {
        let blocks = tokens / RATIO;
        assert!(self.ring_blocks[..blocks] == self.all_blocks[..blocks], "{what}");
    }
}

/// Prefill chunks, verify passes with a rollback, checkpoints and cuts back to
/// one, in random order, for the trunk and for the draft head, which runs one
/// token behind.
#[test]
fn ring_block_keys_equal_a_full_store_across_wraps_rollbacks_and_restores() {
    for chunk in [256usize, 512, 4096, 8192] {
        let ring = qsa::raw_key_ring_rows(chunk);
        let tokens = 6 * ring;
        for seed in 0..8 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut trunk = Keys::new(ring, tokens);
            let mut head = Keys::new(ring, tokens);
            let mut checkpoints: Vec<(usize, [[Row; RATIO]; 2])> = Vec::new();
            let (mut pos, mut furthest, mut cuts) = (0usize, 0usize, 0usize);
            for _ in 0..400 {
                let what = format!("chunk {chunk} seed {seed} at {pos}");
                let kind = rng.gen_range(0..10);
                if kind == 0 {
                    checkpoints.push((pos, [trunk.tail(pos), head.tail(pos)]));
                    continue;
                }
                let m = match kind {
                    1..=3 => rng.gen_range(1..=chunk),
                    4..=6 => rng.gen_range(1..=256),
                    _ => 1,
                };
                if kind == 9 || pos + m + 16 > tokens {
                    if checkpoints.is_empty() {
                        continue;
                    }
                    checkpoints.truncate(rng.gen_range(1..=checkpoints.len()));
                    let (at, tails) = checkpoints.last().expect("one is left");
                    pos = *at;
                    trunk.restore(pos, &tails[0]);
                    head.restore(pos, &tails[1]);
                    cuts += 1;
                    continue;
                }
                trunk.feed(&mut rng, pos, m);
                match pos {
                    0 => head.feed(&mut rng, 0, m - 1),
                    _ => head.feed(&mut rng, pos - 1, m),
                }
                trunk.assert_blocks(pos + m, &what);
                head.assert_blocks(pos + m - 1, &what);
                if (4..=6).contains(&kind) {
                    // The drafts past the pass, then a cut to what was accepted.
                    head.feed(&mut rng, pos + m - 1, 15);
                    pos += rng.gen_range(1..=m);
                } else {
                    pos += m;
                }
                furthest = furthest.max(pos);
            }
            assert!(furthest > 2 * ring && cuts > 0, "chunk {chunk} seed {seed}");
        }
    }
}

#[test]
fn raw_tail_covers_the_last_block_and_wraps() {
    let spans = |pos| raw_tail_spans(pos, 4, 1024).collect::<Vec<_>>();
    assert_eq!(spans(0), []);
    // Two tokens so far: the last two rows of the tail.
    assert_eq!(spans(2), [(0, 2, 2)]);
    assert_eq!(spans(8), [(4, 0, 4)]);
    assert_eq!(spans(1024), [(1020, 0, 4)]);
    assert_eq!(spans(1026), [(1022, 0, 2), (0, 2, 2)]);
}

/// A state of one attention layer and the draft head's, at position 0.
fn attention_state(ctx: &MetalContext, idx_rows: usize) -> Qwen4ExpGraphState {
    let (kv_heads, head_dim, capacity) = (2, 256, CAPACITY_STEP);
    let key_rope = (head_dim, 10_000.0);
    let layer = || {
        alloc_attn_caches(
            ctx,
            KvFormat::Q8,
            kv_heads,
            head_dim,
            key_rope,
            RATIO,
            capacity,
            idx_rows,
        )
        .expect("layer")
    };
    Qwen4ExpGraphState {
        id: u64::MAX,
        pos: 0,
        capacity,
        max_capacity: 2 * CAPACITY_STEP,
        rope_delta: 0,
        layers: vec![layer()],
        conv_slot: 0,
        ple: None,
        mtp: Some(MtpState {
            layer: layer(),
            hidden: Tensor::zeros(ctx, &[8], DType::BF16).expect("hidden"),
        }),
        dflash2: None,
        dflash2_full_layers: Vec::new(),
        hybrid: None,
        last_draft_dflash2: false,
        last_verified_dflash2: false,
        spec: None,
        #[cfg(target_os = "linux")]
        deferred_gdn: None,
        #[cfg(target_os = "linux")]
        tree: None,
        #[cfg(target_os = "linux")]
        ahead: Default::default(),
        draft_vocab: Default::default(),
        kv_format: KvFormat::Q8,
        cached_states: CachedStates::Exact,
        kv_heads,
        head_dim,
        key_rope,
        ratio: RATIO,
        idx_rows,
        lender: None,
        snapshot_bytes: 0,
    }
}

fn fill_rings(state: &Qwen4ExpGraphState, rng: &mut StdRng) {
    for ring in raw_key_rings(&state.layers, state.mtp.as_ref()) {
        let bytes: Vec<u8> = (0..ring.byte_len()).map(|_| rng.r#gen()).collect();
        ring.write_bytes(&bytes).expect("ring");
    }
}

/// The raw keys of the last four tokens before `pos`, per ring.
fn last_rows(state: &Qwen4ExpGraphState, pos: usize) -> Vec<Vec<u8>> {
    let row = 2 * INDEXER_D;
    raw_key_rings(&state.layers, state.mtp.as_ref())
        .flat_map(|ring| {
            (pos.saturating_sub(4)..pos).map(|p| {
                let at = p % ring.shape()[0] * row;
                ring.raw_bytes()[at..at + row].to_vec()
            })
        })
        .collect()
}

/// A checkpoint brings its raw keys back into the ring of the session it was
/// taken from, into a grown one and into a fork, and the live end goes to disk
/// as the same bytes.
#[test]
fn checkpoint_restores_raw_keys_after_the_ring_moved_on() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(77);
    // Short prompts, each place in a block, and the ring's end inside a block.
    for pos in [0usize, 1, 3, 4, 1022, 1023, 1024, 1025, 1026, 1027, 5000] {
        let mut state = attention_state(&ctx, 1024);
        fill_rings(&state, &mut rng);
        state.pos = pos;
        let want = last_rows(&state, pos);
        let snapshot = state.snapshot(&ctx).expect("snapshot");
        // SAFETY: both are borrowed here and the GPU is idle.
        assert!(
            unsafe {
                crate::engine::layouts_equal(
                    &state.live_layout().expect("live"),
                    &snapshot.layout().expect("layout"),
                )
            },
            "layouts at {pos}"
        );

        state.ensure_capacity(&ctx, CAPACITY_STEP + 1).expect("grow");
        assert_eq!(last_rows(&state, pos), want, "grown at {pos}");

        fill_rings(&state, &mut rng);
        state.pos = pos + 3000;
        state.restore(&ctx, &snapshot).expect("restore");
        assert_eq!(state.pos, pos);
        assert_eq!(last_rows(&state, pos), want, "cut back to {pos}");

        let mut fork = attention_state(&ctx, 1024);
        fill_rings(&fork, &mut rng);
        fork.copy_prefix_from(&ctx, &state, pos).expect("prefix");
        fork.restore(&ctx, &snapshot).expect("restore");
        assert_eq!(last_rows(&fork, pos), want, "forked at {pos}");
    }
}
