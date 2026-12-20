//! Qwen3.6's session state against the attention kernel's bounds, and the
//! speculative cycle's paths at rest (finish without proposing, snapshots,
//! prefix forks, the context's last rows) against plain greedy decoding.

use super::*;
use crate::engine::{DecodeStateApi, Draw, LanguageModel, LoadOptions, SnapshotApi};
use crate::engine::{Persistence, Scheduling, Speculation};
use crate::kernels::attention::MAX_SEQ;
use crate::kernels::attention::{KvCache, KvFormat};
use crate::kernels::projection::row_chunks;
use crate::kernels::sample::SamplingParams;
use crate::metal::MetalContext;
use crate::qwen36::Config;
use crate::qwen36::model::{
    LayerState, Logits, MAX_ROWS, MTP_MAX_DRAFTS, Qwen36Model, Qwen36State, Scratch,
    WIDE_MAX_DRAFTS, WIDE_MIN_WORKING_SET, capacity_cap, plan_draft_limits,
    use_narrow_gemv, verify_scratch_rows,
};

#[test]
fn memory_limit_never_raises_ane_prefill_rows() {
    // Plain GPU prefill (2048 rows) steps down to PREFILL_ROWS_LIMITED (1024).
    assert_eq!(limited_prefill_rows(2048), PREFILL_ROWS_LIMITED);
    // H16 ANE prefill (chunk_m = 256) must keep its smaller chunk size so
    // prompts > 256 tokens stay on the ANE and scratch stays small.
    assert_eq!(limited_prefill_rows(256), 256);
    assert_eq!(limited_prefill_rows(PREFILL_ROWS_LIMITED), PREFILL_ROWS_LIMITED);
}

#[test]
fn scratch_max_rows_covers_verify_rows_when_prefill_rows_is_smaller() {
    let ctx = MetalContext::new().unwrap();
    let cfg = small();
    // Simulate a small LILY_ANE_PREFILL_M=4 override paired with wide verify
    // (8 rows = pending + 7 drafts): Scratch allocates rows.max(verify_rows)
    // and exposes max_rows = 8 so verify steps are admitted.
    let sc = Scratch::new(&ctx, &cfg, 4, false, 8, true).unwrap();
    assert_eq!(sc.verify_rows, 8);
    assert_eq!(sc.max_rows, 8);
    assert!(sc.stage_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).is_ok());
}

#[test]
fn packed_width_uses_spare_activations_without_changing_solo_prefill() -> Result<()> {
    let ctx = MetalContext::new()?;
    let cfg = small();
    for (prefill, solo, expected) in [(4, 4, 4), (8, 4, 8), (16, 16, 16)] {
        let mut sc = Scratch::new(&ctx, &cfg, prefill, false, solo, true)?;
        sc.reserve_batch_verify(&ctx, &cfg, 2)?;
        assert_eq!(sc.draws.numel(), solo);
        sc.reserve_batch_verify(&ctx, &cfg, 4)?;
        assert_eq!(sc.gemv_limit(), solo);
        assert_eq!(sc.logits.numel(), expected * cfg.vocab);
        assert_eq!(sc.logits_last.numel(), cfg.vocab);
        assert_eq!(sc.hidden_norm.numel(), expected * cfg.hidden);
        assert_eq!(sc.spec_tokens.numel(), solo);
        sc.packed_verify = true;
        assert_eq!(sc.gemv_limit(), expected);
    }
    Ok(())
}

#[test]
fn growth_doubles_up_to_the_cap() {
    // Past half the kernel's limit the next growth is the limit, not twice.
    assert_eq!(grown_capacity(150_004, 150_005, MAX_SEQ), MAX_SEQ);
    assert_eq!(grown_capacity(1000, 1001, MAX_SEQ), 2000);
    // A non-power-of-two capacity, and a request past the doubling.
    assert_eq!(grown_capacity(6, 9, 1000), 12);
    assert_eq!(grown_capacity(6, 21, 1000), 24);
    assert_eq!(grown_capacity(600, 601, 1000), 1000);
    assert_eq!(capacity_cap(MAX_SEQ), MAX_SEQ);
    assert_eq!(capacity_cap(32768), 32772);
    assert_eq!(capacity_cap(32766), 32768);
}

#[test]
fn drafts_stop_short_of_the_last_rows() {
    let max = 1000;
    assert!(draft_fits(996, max));
    assert!(draft_fits(997, max));
    assert!(!draft_fits(998, max));
    assert!(!draft_fits(999, max));
    // A verify pass from 997 with a kept draft: the draft pair (head row
    // 999) still fits; from 998 (no draft, one row) the head writes 999.
    assert_eq!(mtp_pairs(997, 1, true, 1000), (2, true));
    assert_eq!(mtp_pairs(998, 0, true, 1000), (1, true));
    assert_eq!(mtp_pairs(999, 0, true, 1000), (0, false));
    assert_eq!(mtp_pairs(998, 1, true, 1000), (1, false));
    assert_eq!(mtp_pairs(10, 1, false, 1000), (1, false));
    assert_eq!(mtp_pairs(10, 0, false, 1000), (0, false));
}

#[test]
fn wide_verify_memory_gating() {
    const GIB: u64 = 1u64 << 30;
    // Without an MTP head or with 0 requested drafts, speculation stays off
    // and scratch stays at MAX_ROWS (4).
    assert_eq!(plan_draft_limits(false, 7, None, 128 * GIB), (0, 0));
    assert_eq!(plan_draft_limits(true, 0, None, 128 * GIB), (0, 0));
    assert_eq!(verify_scratch_rows(false, WIDE_MAX_DRAFTS), MAX_ROWS);

    // 16–32 GB Macs (< 48 GiB) keep default mtp_drafts = 3 at 4 verify rows
    // (zero extra scratch RAM).
    for ws in [16 * GIB, 24 * GIB, 32 * GIB, WIDE_MIN_WORKING_SET - 1] {
        assert_eq!(plan_draft_limits(true, 3, None, ws), (3, 3));
        assert_eq!(verify_scratch_rows(true, 3), MAX_ROWS);
        assert_eq!(plan_draft_limits(true, 1, None, ws), (1, 1));
        assert_eq!(verify_scratch_rows(true, 1), MAX_ROWS);
    }

    // Full-resident >= 48 GiB devices widen verify_max_drafts to 15 (16 rows)
    // while capping neural MTP chaining at MTP_MAX_DRAFTS (7).
    for ws in [WIDE_MIN_WORKING_SET, 64 * GIB, 128 * GIB] {
        assert_eq!(plan_draft_limits(true, 3, None, ws), (3, WIDE_MAX_DRAFTS));
        assert_eq!(
            plan_draft_limits(true, 7, None, ws),
            (MTP_MAX_DRAFTS, WIDE_MAX_DRAFTS)
        );
        assert_eq!(
            plan_draft_limits(true, 15, None, ws),
            (MTP_MAX_DRAFTS, WIDE_MAX_DRAFTS)
        );
        assert_eq!(plan_draft_limits(true, 1, None, ws), (1, WIDE_MAX_DRAFTS));
        assert_eq!(verify_scratch_rows(true, WIDE_MAX_DRAFTS), WIDE_MAX_DRAFTS + 1);
    }

    // An explicit --memory-limit-gb disables automatic widening even on
    // >= 48 GiB machines.
    assert_eq!(plan_draft_limits(true, 3, Some(24 * GIB), 128 * GIB), (3, 3));
    assert_eq!(plan_draft_limits(true, 7, Some(24 * GIB), 128 * GIB), (7, 7));
}

#[test]
fn gemv_row_chunks_cover_wide_verify_windows() {
    for max_chunk in [MAX_ROWS, crate::kernels::glm53::GEMV_MAX_ROWS_WIDE] {
        for m in 1..=(WIDE_MAX_DRAFTS + 1) {
            let chunks: Vec<(usize, usize)> = row_chunks(m, max_chunk).collect();
            assert!(!chunks.is_empty());
            if m <= max_chunk {
                assert_eq!(chunks, vec![(0, m)]);
            }
            let mut cursor = 0;
            for (off, count) in chunks {
                assert_eq!(off, cursor);
                assert!((1..=max_chunk).contains(&count));
                cursor += count;
            }
            assert_eq!(cursor, m);
        }
    }
    assert_eq!(row_chunks(16, 8).collect::<Vec<_>>(), vec![(0, 8), (8, 8)]);
    assert_eq!(row_chunks(15, 8).collect::<Vec<_>>(), vec![(0, 8), (8, 7)]);
    assert_eq!(
        row_chunks(16, 4).collect::<Vec<_>>(),
        vec![(0, 4), (4, 4), (8, 4), (12, 4)]
    );
}

#[test]
fn wide_gemv_routing_uses_eight_row_kernels_above_four_rows() {
    use crate::gguf::GgmlType;
    use crate::kernels::glm53::{GEMV_MAX_ROWS, GEMV_MAX_ROWS_WIDE, gemv_max_rows};
    for ty in [
        GgmlType::Q8_0,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::F32,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q2K,
        GgmlType::Iq2Xxs,
    ] {
        assert_eq!(gemv_max_rows(ty), GEMV_MAX_ROWS_WIDE, "{ty:?}");
        for m in 1..=MAX_ROWS {
            assert!(use_narrow_gemv(m, ty), "{ty:?} m={m}");
        }
        for m in (MAX_ROWS + 1)..=(WIDE_MAX_DRAFTS + 1) {
            assert!(!use_narrow_gemv(m, ty), "{ty:?} m={m}");
        }
    }
    for ty in [GgmlType::Q4_0, GgmlType::Iq4Nl, GgmlType::Iq2S] {
        assert_eq!(gemv_max_rows(ty), GEMV_MAX_ROWS, "{ty:?}");
        for m in 1..=(WIDE_MAX_DRAFTS + 1) {
            assert!(use_narrow_gemv(m, ty), "{ty:?} m={m}");
        }
    }
}

#[test]
fn sampled_spec_uses_mtp_or_staged_copy_drafts_only() {
    let mtp = [10, 20, 30];
    let copy: Vec<u32> = (100..115).collect();
    // Greedy never uses speculative sampling.
    assert!(!use_spec_sampling(false, &mtp, &mtp, &[]));
    assert!(!use_spec_sampling(false, &copy, &[], &copy));
    // Empty drafts never use speculative sampling.
    assert!(!use_spec_sampling(true, &[], &mtp, &copy));
    // Exact or prefix match against MTP drafts.
    assert!(use_spec_sampling(true, &mtp, &mtp, &[]));
    assert!(use_spec_sampling(true, &mtp[..2], &mtp, &[]));
    // Exact or clamped prefix match against staged ContextCopy drafts (wider
    // than or disjoint from MTP drafts).
    assert!(use_spec_sampling(true, &copy, &mtp, &copy));
    assert!(use_spec_sampling(true, &copy[..5], &[], &copy));
    // Unstaged synthetic drafts (not matching MTP or copy) fall back to plain
    // sampling so forced-reject tests stay bit-identical to plain sampling.
    assert!(!use_spec_sampling(true, &[11], &mtp, &[]));
    assert!(!use_spec_sampling(true, &[10, 20, 30, 40], &mtp, &[]));
}

/// A small Qwen3.6 shape (one attention layer, small GDN) for state tests.
fn small() -> Config {
    let mut c = Config::qwen36_35b_a3b();
    c.n_layer = 4;
    c.recurrent = vec![true, true, true, false];
    c.gdn_k_heads = 2;
    c.gdn_v_heads = 2;
    c
}

#[test]
fn disk_identity_is_stable_until_the_gguf_is_replaced() -> Result<()> {
    use crate::gguf::Gguf;
    let dir = std::env::temp_dir().join(format!("qwen36-id-{}", rand::random::<u64>()));
    std::fs::create_dir(&dir)?;
    let path = dir.join("model.gguf");
    let other = dir.join("replacement.gguf");
    // Two valid empty GGUFs with identical content. A concurrent replacement
    // must be detected even when all the sampled bytes still agree.
    let mut bytes = [0; 32];
    bytes[..4].copy_from_slice(b"GGUF");
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    std::fs::write(&path, bytes)?;
    std::fs::write(&other, bytes)?;
    let generation = file_generation(&path)?;
    let g = Gguf::open(&path)?;
    let id = checkpoint_identity(&g, &generation)?;
    assert_eq!(id, checkpoint_identity(&g, &file_generation(&path)?)?);
    std::fs::rename(other, &path)?;
    assert!(checkpoint_identity(&g, &generation).is_err());
    assert_ne!(id, checkpoint_identity(&Gguf::open(&path)?, &file_generation(&path)?)?);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn disk_keys_separate_checkpoints_heads_backends_and_layouts() {
    let cfg = small();
    let key = disk_format;
    let bf = KvFormat::Bf16;
    let base = key(&cfg, bf, "model-gpu", Some("head"), 256);
    assert_eq!(base, key(&cfg, bf, "model-gpu", Some("head"), 256));
    let mut reordered = cfg.clone();
    reordered.recurrent.swap(0, 3);
    for different in [
        key(&cfg, bf, "other-gpu", Some("head"), 256),
        key(&cfg, bf, "model-ane", Some("head"), 256),
        key(&cfg, bf, "model-gpu", Some("other"), 256),
        key(&cfg, bf, "model-gpu", None, 256),
        key(&cfg, KvFormat::Q8, "model-gpu", Some("head"), 256),
        key(&cfg, KvFormat::Nvfp4, "model-gpu", Some("head"), 256),
        key(&cfg, bf, "model-gpu", Some("head"), 1024),
        key(&reordered, bf, "model-gpu", Some("head"), 256),
    ] {
        assert_ne!(base, different);
    }
    let int8 = disk_format_for(
        &cfg,
        bf,
        crate::kernels::state_codec::CachedStates::Int8,
        "model-gpu",
        Some("head"),
        256,
    );
    assert_ne!(base, int8);
    assert!(int8.contains("-int8-"));
    assert!(!base.contains("-int8-"));
}

#[test]
fn disk_checkpoint_validates_positions_before_reading_tensors() {
    let read = |words: [u64; 3], mtp| {
        let bytes = words.map(u64::to_le_bytes).concat();
        Checkpoint::read(&mut bytes.as_slice(), 16, mtp)
    };
    let saved = read([16, 13, 1], true).unwrap();
    assert_eq!(saved.mtp_pos, Some(12));
    assert!(saved.draft_vocab.wide(16));
    assert!(!saved.draft_vocab.wide(200));
    assert!(read([0, 1, 0], true).is_ok());
    assert!(read([0, 0, 0], false).is_ok());
    assert!(read([17, 0, 0], false).is_err());
    assert!(read([16, 0, 0], true).is_err());
    assert!(read([16, 1, 0], false).is_err());
    assert!(read([16, 18, 0], true).is_err());
    assert!(read([16, 17, 17], true).is_err());
    assert!(read([u64::MAX, 1, 0], true).is_err());
}

#[test]
fn disk_prefix_restores_each_head_and_scale_at_the_readers_stride() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut cfg = small();
    cfg.recurrent[0] = false;
    let written = 19;
    for format in [KvFormat::Bf16, KvFormat::Q8] {
        for mtp in [false, true] {
            let mut src = Qwen36State::new(&ctx, &cfg, format, 24, 32, mtp)?;
            src.pos = written;
            if let Some(head) = &mut src.mtp {
                head.pos = written;
            }
            let mut expected = Vec::new();
            for (i, cache) in caches(&src).into_iter().enumerate() {
                for (part, t) in cache.tensors().enumerate() {
                    let row = t.shape()[2] * t.dtype().size();
                    let mut data = vec![0; t.byte_len()];
                    for (j, chunk) in data.chunks_exact_mut(row).enumerate() {
                        chunk.fill((i * 31 + part * 17 + j) as u8);
                        if j % src.capacity < written {
                            expected.extend_from_slice(chunk);
                        }
                    }
                    t.write_bytes(&data)?;
                }
            }
            let mut bytes = Vec::new();
            src.write_prefix(written, &mut bytes)?;
            assert_eq!(bytes, expected);
            assert!(src.prefix_layout(written + 1).is_err());
            for tokens in [0, 1, 5, written] {
                let mut dst = Qwen36State::new(&ctx, &cfg, format, 4, 32, mtp)?;
                dst.read_prefix(&ctx, written, tokens, &mut bytes.as_slice())?;
                if tokens < written {
                    assert!(dst.capacity < written);
                }
                for (s, d) in caches(&src).into_iter().zip(caches(&dst)) {
                    for (s, d) in s.tensors().zip(d.tensors()) {
                        let row = s.shape()[2] * s.dtype().size();
                        for h in 0..cfg.n_head_kv {
                            let from = h * src.capacity * row;
                            let to = h * dst.capacity * row;
                            assert_eq!(
                                &s.contents()[from..from + tokens * row],
                                &d.contents()[to..to + tokens * row]
                            );
                        }
                    }
                }
            }
            let mut dst = Qwen36State::new(&ctx, &cfg, format, 4, 8, mtp)?;
            let mut read =
                |n, mut data: &[u8]| dst.read_prefix(&ctx, written, n, &mut data);
            assert!(read(5, &bytes[..1]).is_err());
            assert!(read(5, &bytes[..bytes.len() - 1]).is_err());
            assert!(read(written + 1, &bytes).is_err());
            bytes.push(0);
            assert!(read(5, &bytes).is_err());
        }
    }
    Ok(())
}

#[test]
fn disk_snapshot_matches_live_bytes_and_restores_recurrent_state() -> Result<()> {
    let ctx = MetalContext::new()?;
    let cfg = small();
    for mtp in [false, true] {
        let state = || {
            let mut st = Qwen36State::new(&ctx, &cfg, KvFormat::Bf16, 12, 16, mtp)?;
            st.cached_states = crate::kernels::state_codec::CachedStates::Exact;
            Ok::<_, anyhow::Error>(st)
        };
        let mut src = state()?;
        src.pos = 10;
        if let Some(head) = &mut src.mtp {
            head.pos = 8;
        }
        src.draft_vocab.note(3, &[200_000]);
        for (i, t) in recurrent(&src).into_iter().enumerate() {
            t.write_bytes(&vec![(i + 1) as u8; t.byte_len()])?;
        }
        let snap = src.snapshot(&ctx)?;
        let mut bytes = Vec::new();
        snap.write_to(&mut bytes)?;
        assert_eq!(bytes.len(), 24 + snap.bytes());
        let live = src.live_layout()?;
        let taken = snap.layout()?;
        // SAFETY: both owners stay alive and no GPU work is pending.
        assert!(unsafe { crate::engine::layouts_equal(&live, &taken) });
        let read = |mut data: &[u8]| {
            Qwen36Snapshot::read(
                &ctx,
                &cfg,
                crate::kernels::state_codec::CachedStates::Exact,
                16,
                mtp,
                &mut data,
            )
        };
        let saved = read(&bytes)?;
        let mut dst = state()?;
        dst.restore(&ctx, &saved)?;
        assert_eq!(dst.pos, src.pos);
        assert_eq!(dst.draft_vocab, src.draft_vocab);
        assert_eq!(dst.mtp.as_ref().map(|m| m.pos), mtp.then_some(8));
        for (a, b) in recurrent(&src).into_iter().zip(recurrent(&dst)) {
            assert_eq!(a.contents(), b.contents());
        }
        assert!(read(&bytes[..bytes.len() - 1]).is_err());
        bytes.push(0);
        assert!(read(&bytes).is_err());
        let mut wrong = Qwen36State::new(&ctx, &cfg, KvFormat::Bf16, 12, 16, !mtp)?;
        assert!(wrong.restore(&ctx, &saved).is_err());
    }
    Ok(())
}

#[test]
fn disk_tier_refuses_dflash_rings_but_resident_snapshots_keep_them() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut st = Qwen36State::new(&ctx, &small(), KvFormat::Bf16, 8, 8, false)?;
    st.dflash2 = Some(crate::engine::tests::draft_ring(&ctx, 1));
    let snap = st.snapshot(&ctx)?;
    assert!(snap.layout().is_err());
    assert!(st.live_layout().is_err());
    assert!(st.prefix_layout(0).is_err());
    assert!(st.read_prefix(&ctx, 0, 0, &mut std::io::empty()).is_err());
    st.restore(&ctx, &snap)?;
    Ok(())
}

/// Row `row` of head 0 of a cache, as bytes.
fn cache_row(c: &KvCache, row: usize) -> Vec<u8> {
    let (_, _, d) = c.kv().shape();
    let at = row * d;
    c.values.view(at, &[d]).unwrap().contents().to_vec()
}

fn mark_row(c: &KvCache, row: usize, v: u8) {
    let (_, _, d) = c.kv().shape();
    c.values.view(row * d, &[d]).unwrap().write_bytes(&vec![v; 2 * d]).unwrap();
}

#[test]
fn caches_grow_to_the_kernel_limit_and_keep_their_prefix() {
    let ctx = MetalContext::new().unwrap();
    let cfg = small();
    // A capacity past half the limit and not a power of two.
    let mut st =
        Qwen36State::new(&ctx, &cfg, KvFormat::Bf16, 150_001, MAX_SEQ, true).unwrap();
    assert_eq!(st.capacity, 150_004);
    st.pos = 150_000;
    st.mtp.as_mut().unwrap().pos = 150_001;
    let LayerState::Attn { k, .. } = &st.layers[3] else { panic!("layer 3") };
    mark_row(k, 149_999, 7);
    mark_row(&st.mtp.as_ref().unwrap().k, 150_000, 9);
    st.ensure_capacity(&ctx, 150_005).unwrap();
    assert_eq!(st.capacity, MAX_SEQ);
    let LayerState::Attn { k, .. } = &st.layers[3] else { panic!("layer 3") };
    assert!(cache_row(k, 149_999).iter().all(|&b| b == 7));
    // The head's row ahead of the trunk survives too.
    assert!(cache_row(&st.mtp.as_ref().unwrap().k, 150_000).iter().all(|&b| b == 9));
    // Nothing past the limit, and no state bigger than its cap.
    assert!(st.ensure_capacity(&ctx, MAX_SEQ + 1).is_err());
    assert_eq!(st.capacity, MAX_SEQ);
    assert!(Qwen36State::new(&ctx, &cfg, KvFormat::Bf16, 101, 100, true).is_err());
    assert!(
        Qwen36State::new(&ctx, &cfg, KvFormat::Bf16, 10, MAX_SEQ + 4, true).is_err()
    );
}

#[test]
fn a_capped_state_grows_to_its_cap_only() {
    let ctx = MetalContext::new().unwrap();
    let cfg = small();
    let mut st = Qwen36State::new(&ctx, &cfg, KvFormat::Bf16, 7, 40, false).unwrap();
    assert_eq!(st.capacity, 8);
    st.ensure_capacity(&ctx, 9).unwrap();
    assert_eq!(st.capacity, 16);
    st.ensure_capacity(&ctx, 33).unwrap();
    assert_eq!(st.capacity, 36);
    // Doubling would be 72: the cap.
    st.ensure_capacity(&ctx, 37).unwrap();
    assert_eq!(st.capacity, 40);
    assert!(st.ensure_capacity(&ctx, 41).is_err());
}

// ---------------------------------------------------------------------------
// The published file: `LILY_QWEN36_GGUF=<Q4_K_M or Q8_0 path>` (the MTP file
// beside it) `cargo test --release --lib qwen36::engine -- --ignored
// --test-threads=1`.
// ---------------------------------------------------------------------------

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold(0, |b, (i, &x)| if x > v[b] { i } else { b }) as u32
}

struct Run {
    tokens: Vec<u32>,
    /// The proposal each verify pass took, by the position of its row 0.
    proposals: Vec<(usize, Vec<u32>)>,
}

/// Greedy speculation from a state at rest whose last draw `first` is not
/// fed, until at least `n` tokens (counting `first`; the last is never
/// fed) or the state's cap; with
/// `rest_every`, every so many steps it finishes without proposing (as at
/// a checkpoint) and restarts with `draft_initial`.
fn speculate(
    model: &Qwen36Model,
    ctx: &MetalContext,
    st: &mut Qwen36State,
    sc: &mut Scratch,
    first: u32,
    n: usize,
    rest_every: Option<usize>,
) -> Run {
    let depth = model.max_drafts();
    let greedy = SamplingParams::greedy();
    let mut out = vec![first];
    let mut log = Vec::new();
    let mut proposals =
        model.draft_initial(ctx, st, sc, first, depth, &greedy, 1).unwrap();
    let mut step = 0;
    while out.len() < n && st.pos < st.max_capacity {
        let pending = *out.last().unwrap();
        log.push((st.pos, proposals.clone()));
        let (draws, pass) = model
            .verify(ctx, st, sc, pending, &proposals, &greedy, out.len(), depth)
            .unwrap();
        let mut kept = 0;
        for (j, &t) in draws.iter().enumerate() {
            out.push(t);
            kept = j;
            if j >= proposals.len() || proposals[j] != t {
                break;
            }
        }
        step += 1;
        let rest = rest_every.is_some_and(|e| step % e == 0);
        proposals = model.finish_speculation(ctx, st, sc, kept, !rest, pass).unwrap();
        if rest {
            let last = *out.last().unwrap();
            proposals = model
                .draft_initial(ctx, st, sc, last, depth, &greedy, out.len())
                .unwrap();
        }
    }
    Run { tokens: out, proposals: log }
}

#[test]
#[ignore = "requires LILY_QWEN36_GGUF"]
fn speculation_at_rest_restores_and_forks_like_plain_decoding() {
    let path = std::env::var("LILY_QWEN36_GGUF").expect("LILY_QWEN36_GGUF");
    let ctx = MetalContext::new().unwrap();
    let options = LoadOptions { mtp_drafts: 3, ..Default::default() };
    let model = <Qwen36Model as LanguageModel>::load(
        &ctx,
        std::path::Path::new(&path),
        &options,
    )
    .unwrap();
    assert!(model.mtp.is_some(), "no MTP file beside {path}");
    let greedy = SamplingParams::greedy();
    let prompt: Vec<u32> = (0..300u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let n = 48;
    let mut sc = LanguageModel::new_scratch_with_capacity(&model, &ctx, 0).unwrap();
    let prefill = |st: &mut Qwen36State, sc: &mut Scratch| -> u32 {
        st.reset();
        let d = Draw { params: &greedy, step: 0 };
        crate::engine::Prefill::prefill(&model, &ctx, st, sc, &prompt, Some(d))
            .unwrap();
        sc.next_token.to_u32().unwrap()[0]
    };

    // Plain greedy decoding.
    let mut st = LanguageModel::new_state(&model, &ctx, 512).unwrap();
    let first = prefill(&mut st, &mut sc);
    let mut plain = vec![first];
    while plain.len() < n {
        model
            .forward(&ctx, &mut st, &mut sc, &[*plain.last().unwrap()], Logits::Last)
            .unwrap();
        plain.push(argmax(&sc.logits_last.to_f32().unwrap()));
    }

    // Speculation, and speculation that comes to rest every third step.
    let mut st = LanguageModel::new_state(&model, &ctx, 512).unwrap();
    let first = prefill(&mut st, &mut sc);
    let a = speculate(&model, &ctx, &mut st, &mut sc, first, n, None);
    let agree = |t: &[u32], what: &str| {
        let k = t.len().min(plain.len());
        assert_eq!(&t[..k], &plain[..k], "{what}");
    };
    agree(&a.tokens, "speculation");
    let first = prefill(&mut st, &mut sc);
    let b = speculate(&model, &ctx, &mut st, &mut sc, first, n, Some(3));
    agree(&b.tokens, "speculation with rests");

    // At rest after 20 tokens: snapshot, go on, restore, go on again; and a
    // fork (prefix copy + snapshot) into a fresh state. The proposals after
    // the restore and in the fork are the first run's (the head's cache
    // and pending row came back with the state).
    let first = prefill(&mut st, &mut sc);
    let head = speculate(&model, &ctx, &mut st, &mut sc, first, 20, Some(1));
    let at_rest = st.pos;
    let last = *head.tokens.last().unwrap();
    let snap = st.snapshot(&ctx).unwrap();
    assert_eq!(snap.pos(), at_rest);
    let rest = |r: Run| [&head.tokens[..head.tokens.len() - 1], &r.tokens].concat();
    let go = |st: &mut Qwen36State, sc: &mut Scratch| {
        speculate(&model, &ctx, st, sc, last, n - head.tokens.len() + 1, None)
    };
    let c1 = go(&mut st, &mut sc);
    st.restore(&ctx, &snap).unwrap();
    let c2 = go(&mut st, &mut sc);
    assert_eq!(c1.proposals, c2.proposals, "proposals after the restore");
    let mut fork = LanguageModel::new_state(&model, &ctx, 64).unwrap();
    fork.copy_prefix_from(&ctx, &st, at_rest).unwrap();
    fork.restore(&ctx, &snap).unwrap();
    let c3 = go(&mut fork, &mut sc);
    assert_eq!(c1.proposals, c3.proposals, "proposals in the fork");
    // A disk fork takes the old checkpoint from the longer live prefix.
    if model.dflash2.is_none() {
        assert!(model.persistence_format().is_some());
        let mut prefix = Vec::new();
        let mut checkpoint = Vec::new();
        st.write_prefix(st.pos, &mut prefix).unwrap();
        snap.write_to(&mut checkpoint).unwrap();
        let saved = model.read_snapshot(&ctx, &mut checkpoint.as_slice()).unwrap();
        let mut disk = LanguageModel::new_state(&model, &ctx, 64).unwrap();
        disk.read_prefix(&ctx, st.pos, at_rest, &mut prefix.as_slice()).unwrap();
        disk.restore(&ctx, &saved).unwrap();
        let resumed = go(&mut disk, &mut sc);
        assert_eq!(c1.proposals, resumed.proposals, "disk fork proposals");
        assert_eq!(c1.tokens, resumed.tokens, "disk fork tokens");
    } else {
        assert!(model.persistence_format().is_none());
    }
    agree(&rest(c1), "after the snapshot");
    agree(&rest(c2), "after the restore");
    agree(&rest(c3), "in the fork");

    // The context's last rows: a state capped 30 rows past the prompt
    // speculates to its end, drafts stopping short of it, and agrees.
    let cap = (prompt.len() + 30).next_multiple_of(4);
    let mut st =
        Qwen36State::new(&ctx, &model.cfg, model.kv_format, prompt.len(), cap, true)
            .unwrap();
    let first = prefill(&mut st, &mut sc);
    let e = speculate(&model, &ctx, &mut st, &mut sc, first, n, None);
    assert_eq!(st.pos, cap, "fed to the cap");
    agree(&e.tokens, "to the end of the context");
    assert!(e.proposals.iter().all(|(p, d)| d.is_empty() || draft_fits(*p, cap)));
}

/// What a forced speculative step does with the head's draft.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Force {
    /// Verify the head's proposal as it is.
    Keep,
    /// Verify a wrong draft in its place (the next token id): rejected.
    Reject,
    /// Verify no draft (as the gate does).
    Suppress,
}

#[derive(Default, Debug)]
struct Forced {
    tokens: Vec<u32>,
    proposals: Vec<(usize, Vec<u32>)>,
    accepted: usize,
    rejected: usize,
    suppressed: usize,
    /// The last step's outcome.
    last: Option<Force>,
}

/// The head's state after a finished step: one row past the trunk while it
/// drafts, at the trunk at rest with the kept row's hidden state pending.
fn check_head(st: &Qwen36State, sc: &Scratch, kept: usize, rest: bool, hidden: usize) {
    let m = st.mtp.as_ref().expect("MTP state");
    if rest {
        assert_eq!(m.pos, st.pos, "the head at rest stands at the trunk");
        let row = sc.hidden_norm.view(kept * hidden, &[hidden]).unwrap();
        assert_eq!(
            m.pending_h.to_f32().unwrap(),
            row.to_f32().unwrap(),
            "the pending row at rest is the kept row's hidden state"
        );
    } else {
        assert_eq!(m.pos, st.pos + 1, "the drafting head is a row past the trunk");
    }
}

/// [`speculate`] with each step's draft forced by `plan(step)` and sampling
/// `params`; it comes to rest after the steps in `rests` and restarts with
/// `draft_initial` (or, with `stop_after_rest`, returns at the first rest).
/// Checks the head's state after every step.
#[allow(clippy::too_many_arguments)]
fn speculate_forced(
    model: &Qwen36Model,
    ctx: &MetalContext,
    st: &mut Qwen36State,
    sc: &mut Scratch,
    first: u32,
    n: usize,
    params: &SamplingParams,
    plan: &dyn Fn(usize) -> Force,
    rests: &[usize],
    stop_after_rest: bool,
) -> Forced {
    let vocab = model.cfg.vocab as u32;
    let mut r = Forced { tokens: vec![first], ..Default::default() };
    let mut proposals = model.draft_initial(ctx, st, sc, first, 1, params, 1).unwrap();
    let mut step = 0;
    while r.tokens.len() < n && st.pos < st.max_capacity {
        let pending = *r.tokens.last().unwrap();
        let force = plan(step);
        let drafts: Vec<u32> = match force {
            Force::Keep => proposals.clone(),
            Force::Reject => proposals.iter().map(|&d| (d + 1) % vocab).collect(),
            Force::Suppress => Vec::new(),
        };
        r.proposals.push((st.pos, proposals.clone()));
        let (draws, pass) = model
            .verify(ctx, st, sc, pending, &drafts, params, r.tokens.len(), 1)
            .unwrap();
        let mut kept = 0;
        for (j, &t) in draws.iter().enumerate() {
            r.tokens.push(t);
            kept = j;
            if j >= drafts.len() || drafts[j] != t {
                break;
            }
        }
        match (drafts.is_empty(), kept) {
            (true, _) => r.suppressed += 1,
            (false, 1) => r.accepted += 1,
            (false, _) => r.rejected += 1,
        }
        let rest = rests.contains(&step);
        proposals = model.finish_speculation(ctx, st, sc, kept, !rest, pass).unwrap();
        check_head(st, sc, kept, rest, model.cfg.hidden);
        r.last = Some(match (drafts.is_empty(), kept) {
            (true, _) => Force::Suppress,
            (false, 1) => Force::Keep,
            (false, _) => Force::Reject,
        });
        if rest {
            assert!(proposals.is_empty(), "no proposal at rest");
            if stop_after_rest {
                break;
            }
            let last = *r.tokens.last().unwrap();
            proposals = model
                .draft_initial(ctx, st, sc, last, 1, params, r.tokens.len())
                .unwrap();
        }
        step += 1;
    }
    r
}

/// Plain decoding through the engine's decode step (the in-graph sampler,
/// its emission counts and penalties), `n` tokens after the prefill's.
fn plain_sampled(
    model: &Qwen36Model,
    ctx: &MetalContext,
    st: &mut Qwen36State,
    sc: &mut Scratch,
    first: u32,
    n: usize,
    params: &SamplingParams,
) -> Vec<u32> {
    use crate::engine::ScratchApi;
    let mut out = vec![first];
    let mut slot = 0;
    while out.len() < n {
        let pass = LanguageModel::encode_decode_step(
            model,
            ctx,
            st,
            sc,
            slot,
            1 - slot,
            Draw { params, step: out.len() },
        )
        .unwrap();
        pass.commit().unwrap().wait().unwrap();
        st.advance(1);
        slot = 1 - slot;
        out.push(sc.next_token().to_u32().unwrap()[slot]);
    }
    out
}

#[test]
#[ignore = "requires LILY_QWEN36_GGUF"]
fn forced_draft_outcomes_follow_plain_decoding() {
    use crate::engine::ScratchApi;
    let path = std::env::var("LILY_QWEN36_GGUF").expect("LILY_QWEN36_GGUF");
    let ctx = MetalContext::new().unwrap();
    let options = LoadOptions { mtp_drafts: 1, ..Default::default() };
    let mut model = <Qwen36Model as LanguageModel>::load(
        &ctx,
        std::path::Path::new(&path),
        &options,
    )
    .unwrap();
    assert!(model.mtp.is_some(), "no MTP file beside {path}");
    // Every draft proposed; the plans force the outcomes.
    model.draft_min_prob = 0.0;
    let greedy = SamplingParams::greedy();
    let prompt: Vec<u32> = (0..300u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let n = 40;
    let mut sc = LanguageModel::new_scratch_with_capacity(&model, &ctx, 0).unwrap();
    let prefill = |model: &Qwen36Model,
                   st: &mut Qwen36State,
                   sc: &mut Scratch,
                   p: &SamplingParams|
     -> u32 {
        st.reset();
        sc.begin_request();
        let d = Draw { params: p, step: 0 };
        crate::engine::Prefill::prefill(model, &ctx, st, sc, &prompt, Some(d)).unwrap();
        sc.next_token.to_u32().unwrap()[0]
    };
    // Keep, reject, suppress, keep, ...; a rejection at step 5, then rest.
    let plan =
        |s: usize| [Force::Keep, Force::Reject, Force::Suppress, Force::Keep][s % 4];

    // Greedy: plain, then the forced cycle with rests after a rejection
    // (step 5) and after a suppression (step 10).
    let mut st = LanguageModel::new_state(&model, &ctx, 512).unwrap();
    let first = prefill(&model, &mut st, &mut sc, &greedy);
    let plain = plain_sampled(&model, &ctx, &mut st, &mut sc, first, n, &greedy);
    let first = prefill(&model, &mut st, &mut sc, &greedy);
    let f = speculate_forced(
        &model,
        &ctx,
        &mut st,
        &mut sc,
        first,
        n,
        &greedy,
        &plan,
        &[5, 10],
        false,
    );
    let k = f.tokens.len().min(plain.len());
    assert_eq!(&f.tokens[..k], &plain[..k], "forced greedy speculation");
    assert!(
        f.accepted >= 2 && f.rejected >= 2 && f.suppressed >= 2,
        "every outcome forced: {} accepted, {} rejected, {} suppressed",
        f.accepted,
        f.rejected,
        f.suppressed
    );

    // A rejection, then rest: snapshot, go on, restore, go on; a fork. The
    // proposals after the restore and in the fork are the first run's.
    let first = prefill(&model, &mut st, &mut sc, &greedy);
    let head = speculate_forced(
        &model,
        &ctx,
        &mut st,
        &mut sc,
        first,
        n,
        &greedy,
        &|s| if s == 2 { Force::Reject } else { Force::Keep },
        &[2],
        true,
    );
    assert_eq!(head.last, Some(Force::Reject), "{head:?}");
    let snap = st.snapshot(&ctx).unwrap();
    let at_rest = st.pos;
    let last = *head.tokens.last().unwrap();
    let go = |st: &mut Qwen36State, sc: &mut Scratch| {
        let keep = |_: usize| Force::Keep;
        speculate_forced(&model, &ctx, st, sc, last, 16, &greedy, &keep, &[], false)
    };
    let c1 = go(&mut st, &mut sc);
    st.restore(&ctx, &snap).unwrap();
    let c2 = go(&mut st, &mut sc);
    assert_eq!(c1.proposals, c2.proposals, "proposals after the restore");
    assert_eq!(c1.tokens, c2.tokens, "tokens after the restore");
    let mut fork = LanguageModel::new_state(&model, &ctx, 128).unwrap();
    fork.copy_prefix_from(&ctx, &st, at_rest).unwrap();
    fork.restore(&ctx, &snap).unwrap();
    let c3 = go(&mut fork, &mut sc);
    assert_eq!(c1.proposals, c3.proposals, "proposals in the fork");
    assert_eq!(c1.tokens, c3.tokens, "tokens in the fork");

    // The gate at its threshold: the head's probability p of a draft
    // proposes it at a threshold of p and below, not just above.
    let first = prefill(&model, &mut st, &mut sc, &greedy);
    let snap = st.snapshot(&ctx).unwrap();
    let d0 = model.draft_initial(&ctx, &mut st, &mut sc, first, 1, &greedy, 1).unwrap();
    assert_eq!(d0.len(), 1);
    let p = sc.mtp_prob.to_f32().unwrap()[0];
    for (threshold, proposed) in
        [(p * 0.5, true), (p, true), (f32::from_bits(p.to_bits() + 1), false)]
    {
        st.restore(&ctx, &snap).unwrap();
        model.draft_min_prob = threshold;
        let d =
            model.draft_initial(&ctx, &mut st, &mut sc, first, 1, &greedy, 1).unwrap();
        assert_eq!(d.is_empty(), !proposed, "threshold {threshold} against p {p}");
        if proposed {
            assert_eq!(d, d0, "the same draft at threshold {threshold}");
        }
    }
    model.draft_min_prob = 0.0;

    // Sampled with penalties:
    // 1. With synthetic forced-reject/suppress drafts (`use_spec == false`),
    //    draws match plain sampling bit-for-bit (discarded draws leave no
    //    penalty counts behind).
    // 2. With genuine MTP drafts (`use_spec == true`), Leviathan-Chen
    //    speculative sampling is deterministic for a fixed seed and exercises
    //    accepted, rejected, and suppressed outcomes.
    let sampled = SamplingParams {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.3,
        frequency_penalty: 0.2,
        repetition_penalty: 1.1,
        seed: 7,
    };
    let first = prefill(&model, &mut st, &mut sc, &sampled);
    let plain = plain_sampled(&model, &ctx, &mut st, &mut sc, first, n, &sampled);
    let first2 = prefill(&model, &mut st, &mut sc, &sampled);
    assert_eq!(first, first2, "the prefill's sampled draw repeats");
    let synth_plan = |s: usize| [Force::Reject, Force::Suppress][s % 2];
    let f_synth = speculate_forced(
        &model,
        &ctx,
        &mut st,
        &mut sc,
        first,
        n,
        &sampled,
        &synth_plan,
        &[6],
        false,
    );
    let k = f_synth.tokens.len().min(plain.len());
    assert_eq!(
        &f_synth.tokens[..k],
        &plain[..k],
        "synthetic forced sampled speculation leaves no penalty counts behind"
    );
    assert!(f_synth.rejected >= 1 && f_synth.suppressed >= 1);

    let first_lc1 = prefill(&model, &mut st, &mut sc, &sampled);
    let f_lc1 = speculate_forced(
        &model,
        &ctx,
        &mut st,
        &mut sc,
        first_lc1,
        n,
        &sampled,
        &plan,
        &[6],
        false,
    );
    let first_lc2 = prefill(&model, &mut st, &mut sc, &sampled);
    let f_lc2 = speculate_forced(
        &model,
        &ctx,
        &mut st,
        &mut sc,
        first_lc2,
        n,
        &sampled,
        &plan,
        &[6],
        false,
    );
    assert_eq!(
        f_lc1.tokens, f_lc2.tokens,
        "Leviathan-Chen sampled speculation is deterministic for a fixed seed"
    );
    assert!(f_lc1.rejected >= 1 && f_lc1.suppressed >= 1);
}

/// Stop after every possible prefix of a four-row verify, including the two
/// partial accepts which must replay only the accepted GDN projections.
#[test]
#[ignore = "requires LILY_AGNES_GGUF with its MTP head"]
fn dense_wide_verify_restores_each_accepted_prefix() {
    let path = std::env::var("LILY_AGNES_GGUF").expect("LILY_AGNES_GGUF");
    let ctx = MetalContext::new().unwrap();
    let options = LoadOptions { mtp_drafts: 3, ..Default::default() };
    let model =
        <Qwen36Model as LanguageModel>::load(&ctx, path.as_ref(), &options).unwrap();
    assert_eq!(model.max_drafts(), 3);
    let mut scratch = model.new_scratch(&ctx).unwrap();
    let mut state = model.new_state(&ctx, 32).unwrap();
    let prompt = [100, 111, 120, 103, 113, 110, 101, 112];
    let greedy = SamplingParams::greedy();
    let prefill = |state: &mut Qwen36State, sc: &mut Scratch| {
        state.reset();
        let draw = Draw { params: &greedy, step: 0 };
        crate::engine::Prefill::prefill(&model, &ctx, state, sc, &prompt, Some(draw))
            .unwrap();
        sc.next_token.to_u32().unwrap()[0]
    };
    let mut plain = vec![prefill(&mut state, &mut scratch)];
    for _ in 0..9 {
        model
            .forward(
                &ctx,
                &mut state,
                &mut scratch,
                &[*plain.last().unwrap()],
                Logits::Last,
            )
            .unwrap();
        plain.push(argmax(&scratch.logits_last.to_f32().unwrap()));
    }
    for accepted in 0..=3 {
        let pending = prefill(&mut state, &mut scratch);
        model
            .draft_initial(&ctx, &mut state, &mut scratch, pending, 3, &greedy, 1)
            .unwrap();
        let mut drafts = plain[1..4].to_vec();
        if accepted < 3 {
            drafts[accepted] = (drafts[accepted] + 1) % model.cfg.vocab as u32;
        }
        let (draws, pass) = model
            .verify(&ctx, &mut state, &mut scratch, pending, &drafts, &greedy, 1, 3)
            .unwrap();
        assert_eq!(&draws[..=accepted], &plain[1..=accepted + 1]);
        model
            .finish_speculation(&ctx, &mut state, &mut scratch, accepted, false, pass)
            .unwrap();
        assert_eq!(state.pos, prompt.len() + accepted + 1);
        for pair in plain[accepted + 1..].windows(2) {
            model
                .forward(&ctx, &mut state, &mut scratch, &pair[..1], Logits::Last)
                .unwrap();
            assert_eq!(
                argmax(&scratch.logits_last.to_f32().unwrap()),
                pair[1],
                "after keeping {accepted} drafts"
            );
        }
    }
}

/// A turn can end after any verify pass. Poison the engine's shared buffers
/// between passes as another request would, then compare every sampled token
/// and both speculation counters with uninterrupted generation.
#[test]
#[ignore = "requires LILY_QWEN36_GGUF with its MTP head"]
fn sampled_turns_resume_the_original_proposals() -> Result<()> {
    use crate::engine::CountsSlot::{Batch, Engine};
    use crate::generate::{FinishReason, GenerateOptions, Generator, SpeculationTurn};

    let path = std::env::var("LILY_QWEN36_GGUF")?;
    let ctx = MetalContext::new()?;
    // One draft keeps depth fixed under the default time-based controller.
    let load = LoadOptions { mtp_drafts: 1, ..Default::default() };
    let mut model = <Qwen36Model as LanguageModel>::load(&ctx, path.as_ref(), &load)?;
    assert!(model.mtp.is_some(), "missing MTP head for {path}");
    model.draft_min_prob = 0.0;
    let generator = Generator::from_model_dir(path.as_ref())?;
    let prompt =
        generator.tokenizer().encode("List summer fruits with their colors.")?;
    let params = SamplingParams {
        temperature: 0.65,
        top_k: 40,
        top_p: 0.95,
        presence_penalty: 0.25,
        frequency_penalty: 0.2,
        seed: 129,
        ..SamplingParams::greedy()
    };
    let options = GenerateOptions {
        sampling: &params,
        drafts: 1,
        max_tokens: 40,
        ignore_eos: true,
        stop_tokens: &[],
        thinking: None,
    };
    let mut sc = model.new_scratch_with_capacity(&ctx, 128)?;
    assert!(model.rotation_reserve(128, 0).is_some());
    model.resize_session_slots(&ctx, &mut sc, 2)?;
    let mut state = model.new_state(&ctx, 128)?;
    let reference = generator.generate(
        &ctx,
        &model,
        &mut state,
        &mut sc,
        &prompt,
        &options,
        &mut |_| Ok(true),
    )?;
    assert!(reference.drafted > 1);
    state.reset();
    let first = generator.begin(&ctx, &model, &mut state, &mut sc, &prompt, &params)?;
    let mut tokens = vec![first];
    let turn = SpeculationTurn::default();
    let (mut drafted, mut accepted) = (0, 0);
    while tokens.len() < options.max_tokens {
        let before = tokens.len();
        let step = generator.resume_turn(
            &ctx,
            &model,
            &mut state,
            &mut sc,
            &mut tokens,
            Some(&prompt),
            &options,
            None,
            Some(&turn),
            &mut |_| {
                turn.yield_after_step();
                Ok(true)
            },
        )?;
        drafted += step.drafted;
        accepted += step.accepted;
        assert_eq!(tokens.len() - before, 1 + step.accepted);
        assert_eq!(state.pos(), prompt.len() + tokens.len() - 1);
        if tokens.len() == options.max_tokens {
            assert_eq!(step.finish, FinishReason::Length);
            break;
        }
        assert_eq!(step.finish, FinishReason::Callback);
        model.move_sampler_counts(&ctx, &mut sc, Engine, Batch(1))?;
        sc.begin_request();
        sc.sampling.draft_dists.write_point_mass(&[0])?;
        model.move_sampler_counts(&ctx, &mut sc, Batch(1), Engine)?;
    }
    assert_eq!(tokens, reference.tokens);
    assert_eq!((drafted, accepted), (reference.drafted, reference.accepted));
    Ok(())
}

/// Different cache strides, lengths on both sides of the split boundary,
/// and stable sampler slots even as the scheduler compacts the batch.
#[test]
#[ignore = "LILY_QWEN36_GGUF"]
fn continuous_batch_matches_serial_logits_and_draws() -> Result<()> {
    let path = std::env::var("LILY_QWEN36_GGUF")?;
    let ctx = MetalContext::new()?;
    let options = LoadOptions { mtp_drafts: 0, ..Default::default() };
    let model = <Qwen36Model as LanguageModel>::load(&ctx, path.as_ref(), &options)?;
    crate::engine::rows::tests::compare(&ctx, &model, [0; 4], Scratch::sampler)?;
    crate::engine::rows::tests::compare_blocks(&ctx, &model, Scratch::sampler)?;
    if model.prefill_rows >= 8 {
        crate::engine::rows::tests::compare_four_blocks(
            &ctx,
            &model,
            Scratch::sampler,
        )?;
    }
    Ok(())
}

/// Compare every live MTP head, including per-row scales, independently
/// of the allocation stride. Draft lookahead past the trunk is scratch.
fn assistant_state(st: &Qwen36State) -> Vec<u8> {
    let mut bytes = Vec::new();
    if let Some(df) = &st.dflash2 {
        bytes.extend(df.recent_kv(st.pos, 8));
    }
    if let Some(m) = &st.mtp {
        assert_eq!(m.pos, st.pos);
        assert!(st.hybrid.as_ref().is_none_or(|h| h.mtp_valid()));
        bytes.extend_from_slice(m.pending_h.contents());
        for t in m.k.tensors().chain(m.v.tensors()) {
            let heads = t.shape()[0];
            let stride = t.byte_len() / heads;
            let live = stride / t.shape()[1] * st.pos;
            for head in t.contents().chunks_exact(stride) {
                bytes.extend_from_slice(&head[..live]);
            }
        }
    }
    bytes
}

/// A speculative turn can yield with the pending token's pair already
/// written. The first plain step must keep it and replace the hidden
/// for the following step, even if the next proposal was discarded.
fn check_mtp_handoff(ctx: &MetalContext, model: &Qwen36Model) -> Result<()> {
    let params = SamplingParams::greedy();
    let mut sc = model.new_scratch(ctx)?;
    let mut st = model.new_state(ctx, 32)?;
    crate::engine::Prefill::prefill(model, ctx, &mut st, &mut sc, &[2, 4, 8], None)?;
    let (draws, pending) =
        model.verify(ctx, &mut st, &mut sc, 16, &[], &params, 1, 1)?;
    model.finish_speculation(ctx, &mut st, &mut sc, 0, true, pending)?;
    let m = st.mtp.as_ref().unwrap();
    assert_eq!(m.pos, st.pos + 1);
    let pos = st.pos;
    let pair = |m: &crate::qwen36::model::MtpState| {
        (cache_row(&m.k, pos), cache_row(&m.v, pos))
    };
    let saved = pair(m);
    m.pending_h.zero_fill();
    let draw = Draw { params: &params, step: 2 };
    let mut rows = [BatchRow { state: &mut st, slot: 0, token: draws[0], draw }];
    let batch_draws = model.decode_rows(ctx, &mut sc, &mut rows)?;
    assert_eq!(pair(st.mtp.as_ref().unwrap()), saved);
    assert!(st.last_mtp_drafts.is_empty());
    check_head(&st, &sc, 0, true, model.cfg.hidden);
    if let Some(h) = &mut st.hybrid {
        use crate::dflash2::DrafterKind;
        // Force the post-window switch without prefilling a long sequence.
        for i in 0..8 {
            h.observe(1_000_000 + i, DrafterKind::DFlash2, 5, 5, 0, 20., false);
        }
        assert_eq!(h.active(), DrafterKind::Mtp);
        let next = h.next_mtp_rng_step(0);
        let anchor = batch_draws[0];
        let proposals =
            model.draft_initial(ctx, &mut st, &mut sc, anchor, 1, &params, 3)?;
        assert_eq!(st.hybrid.as_ref().unwrap().next_mtp_rng_step(0), next + 1);
        let (_, done) =
            model.verify(ctx, &mut st, &mut sc, anchor, &proposals, &params, 3, 1)?;
        model.finish_speculation(ctx, &mut st, &mut sc, 0, true, done)?;
        assert_eq!(st.hybrid.as_ref().unwrap().next_mtp_rng_step(0), next + 2);
    }
    Ok(())
}

/// Force a partial acceptance away from packed offset zero. The rejected
/// suffix must disappear from the recurrent state and both draft heads.
fn check_packed_handoff(ctx: &MetalContext, model: &Qwen36Model) -> Result<()> {
    let mut sc = model.new_scratch(ctx)?;
    let params = SamplingParams::greedy();
    let draw = Draw { params: &params, step: 1 };
    let start = |sc: &mut Scratch| -> Result<_> {
        let mut st = model.new_state(ctx, 32)?;
        crate::engine::Prefill::prefill(
            model,
            ctx,
            &mut st,
            sc,
            &[2, 4, 8, 16, 32, 64, 128, 256],
            None,
        )?;
        Ok(st)
    };
    let token = 512;
    let mut solo = start(&mut sc)?;
    let mut step = |token, i| -> Result<u32> {
        let (draws, pending) =
            model.verify(ctx, &mut solo, &mut sc, token, &[], &params, i, 0)?;
        model.finish_speculation(ctx, &mut solo, &mut sc, 0, false, pending)?;
        Ok(draws[0])
    };
    let hit = step(token, 1)?;
    let bonus = step(hit, 2)?;
    let drafts = [hit, (bonus + 1) % model.cfg.vocab as u32];
    let depth = model.max_verify_block_drafts().min(2);

    // Put the accepted draft beyond the old four-row replay allocation
    // when this load can prepare six rows.
    model.resize_session_slots(ctx, &mut sc, 4)?;
    let lead = if model.max_verify_batch_rows(&sc) >= 6 { depth } else { 0 };
    let offset = 1 + lead;
    let mut other = start(&mut sc)?;
    let mut packed = start(&mut sc)?;
    model.draft_initial(ctx, &mut packed, &mut sc, token, 1, &params, 1)?;
    if let Some(m) = &packed.mtp
        && m.pos > packed.pos
    {
        // Only the pair written by draft_initial can supply this key.
        m.pending_h.zero_fill();
    }
    let mut blocks = [
        VerifyBlock {
            row: BatchRow { state: &mut other, slot: 1, token: 33, draw },
            drafts: &drafts[..lead],
        },
        VerifyBlock {
            row: BatchRow { state: &mut packed, slot: 0, token, draw },
            drafts: &drafts[..depth],
        },
    ];
    let draws = model.verify_batch(ctx, &mut sc, &mut blocks)?;
    assert_eq!(draws[offset..offset + 2], [hit, bonus]);
    model.finish_verify_block(ctx, &mut sc, &mut blocks[0], 0, &draws[..offset], 1)?;
    model.finish_verify_block(
        ctx,
        &mut sc,
        &mut blocks[1],
        offset,
        &draws[offset..],
        2,
    )?;
    assert_eq!(packed.pos, solo.pos);
    assert!(assistant_state(&packed) == assistant_state(&solo));
    for (packed, solo) in recurrent(&packed).into_iter().zip(recurrent(&solo)) {
        assert!(packed.raw_bytes() == solo.raw_bytes());
    }
    Ok(())
}

fn compare_assisted_batch(mtp: bool, dflash2: bool) -> Result<()> {
    let path = std::env::var("LILY_QWEN36_GGUF")?;
    let ctx = MetalContext::new()?;
    let options = LoadOptions { mtp_drafts: 2, ..Default::default() };
    let mut model =
        <Qwen36Model as LanguageModel>::load(&ctx, path.as_ref(), &options)?;
    assert_eq!(model.mtp.is_some(), mtp);
    assert_eq!(model.dflash2.is_some(), dflash2);
    assert!(model.supports_speculation_turns());
    // Keep a proposal even for the synthetic prompt's greedy slot.
    model.draft_min_prob = 0.0;
    if mtp {
        check_mtp_handoff(&ctx, &model)?;
    }
    check_packed_handoff(&ctx, &model)?;
    crate::engine::rows::tests::compare_blocks(&ctx, &model, Scratch::sampler)?;
    if model.prefill_rows.max(model.verify_max_rows()) >= 8 {
        crate::engine::rows::tests::compare_four_blocks(
            &ctx,
            &model,
            Scratch::sampler,
        )?;
    }
    crate::engine::rows::tests::compare_assisted(
        &ctx,
        &model,
        [0; 4],
        [63, 131, 95, 254],
        Scratch::sampler,
        assistant_state,
    )?;
    model.memory_limit = Some(1);
    assert_eq!(model.max_batch_rows(), 0);
    assert!(!model.supports_rows_parking());
    Ok(())
}

#[test]
#[ignore = "requires LILY_QWEN36_GGUF with MTP, LILY_DFLASH2 unset"]
fn continuous_batch_with_mtp() -> Result<()> {
    compare_assisted_batch(true, false)
}

#[test]
#[ignore = "requires LILY_QWEN36_GGUF, LILY_DFLASH2 and LILY_DFLASH2_HYBRID=0"]
fn continuous_batch_with_dflash2() -> Result<()> {
    compare_assisted_batch(false, true)
}

#[test]
#[ignore = "requires LILY_QWEN36_GGUF with MTP, LILY_DFLASH2 and LILY_DFLASH2_HYBRID=1"]
fn continuous_batch_with_hybrid() -> Result<()> {
    compare_assisted_batch(true, true)
}
