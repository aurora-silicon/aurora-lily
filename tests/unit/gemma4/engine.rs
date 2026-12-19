//! Gemma 4's session state against its bounds: capped cache growth, the
//! drafts a verify pass may carry at the context's end, token ids checked
//! against the vocabulary.

use super::*;
use crate::engine::DecodeStateApi;
use crate::engine::Speculation;
use crate::gemma4::Config;
use crate::metal::MetalContext;

#[test]
fn the_cap_leaves_room_for_a_verify_pass() {
    assert_eq!(capacity_cap(8192), 8192 + LOOKAHEAD);
    assert_eq!(capacity_cap(MAX_SEQ), MAX_SEQ);
    assert_eq!(capacity_cap(MAX_SEQ - 2), MAX_SEQ);
    assert_eq!(capacity_cap_for(8192, WIDE_VERIFY_ROWS), 8192 + WIDE_VERIFY_ROWS);
    assert_eq!(capacity_cap_for(MAX_SEQ - 4, WIDE_VERIFY_ROWS), MAX_SEQ);
}

#[test]
fn wide_verify_gates_on_ram_and_memory_limit() {
    use crate::gemma4::draft::{MAX_DRAFTS, MTP_MAX_DRAFTS, WIDE_MAX_DRAFTS};
    use crate::gemma4::model::WIDE_VERIFY_MIN_RAM;
    const GIB: u64 = 1u64 << 30;
    assert_eq!(WIDE_VERIFY_MIN_RAM, 48 * GIB);
    assert_eq!(MTP_MAX_DRAFTS, 7);
    assert_eq!(WIDE_MAX_DRAFTS, 15);

    assert!(!wide_verify_ok(None, 16 * GIB));
    assert!(!wide_verify_ok(None, 32 * GIB));
    assert!(!wide_verify_ok(None, 48 * GIB - 1));
    assert!(wide_verify_ok(None, 48 * GIB));
    assert!(wide_verify_ok(None, 128 * GIB));
    // Any explicit memory limit keeps narrow 4-row scratch.
    assert!(!wide_verify_ok(Some(16 * GIB), 128 * GIB));
    assert!(!wide_verify_ok(Some(64 * GIB), 128 * GIB));

    assert_eq!(draft_caps(false), (MAX_DRAFTS, MAX_ROWS));
    assert_eq!(draft_caps(true), (MTP_MAX_DRAFTS, WIDE_VERIFY_ROWS));
}

#[test]
fn row_chunks_partition_wide_verify_rows_exact() {
    let row_chunks =
        |m, limit| crate::kernels::projection::row_chunks(m, limit).collect::<Vec<_>>();
    assert_eq!(row_chunks(16, 4), vec![(0, 4), (4, 4), (8, 4), (12, 4)]);
    assert_eq!(row_chunks(16, 8), vec![(0, 8), (8, 8)]);
    assert_eq!(row_chunks(13, 4), vec![(0, 4), (4, 4), (8, 4), (12, 1)]);
    assert_eq!(row_chunks(7, 4), vec![(0, 4), (4, 3)]);
    assert_eq!(row_chunks(7, 8), vec![(0, 7)]);
    for total in 1..=WIDE_VERIFY_ROWS {
        for max_chunk in [4, 8] {
            let chunks = row_chunks(total, max_chunk);
            assert!(!chunks.is_empty());
            let mut cursor = 0usize;
            for (i, &(off, len)) in chunks.iter().enumerate() {
                assert_eq!(off, cursor, "total={total} max_chunk={max_chunk}");
                assert!((1..=max_chunk).contains(&len));
                if i + 1 < chunks.len() {
                    assert_eq!(len, max_chunk);
                }
                cursor += len;
            }
            assert_eq!(cursor, total);
        }
    }
}

#[test]
fn drafts_stop_short_of_the_last_rows() {
    // A verify pass from `pos` feeds rows pos ..= pos + drafts.
    assert_eq!(drafts_fit(10, 1000, 3), 3);
    assert_eq!(drafts_fit(996, 1000, 3), 3);
    assert_eq!(drafts_fit(997, 1000, 3), 2);
    assert_eq!(drafts_fit(998, 1000, 3), 1);
    assert_eq!(drafts_fit(999, 1000, 3), 0);
    assert_eq!(drafts_fit(1000, 1000, 3), 0);
}

#[test]
fn token_ids_past_the_vocabulary_are_refused() {
    assert!(check_tokens(&[0, 5, 99], 100).is_ok());
    let e = check_tokens(&[0, 100], 100).unwrap_err().to_string();
    assert!(e.contains("token id 100"), "{e}");
    assert!(check_tokens(&[u32::MAX], 262144).is_err());
}

/// Served ids: the PLE models by layer count (E2B 35, E4B 42), MedGemma by
/// name, the rest 26B-A4B's.
#[test]
fn served_ids_tell_e2b_from_e4b() {
    assert_eq!(served_id_of("Gemma-4-E2B-It", 256, 35), "gemma-4-e2b");
    assert_eq!(served_id_of("Gemma-4-E4B-It", 256, 42), "gemma-4-e4b");
    assert_eq!(served_id_of("", 256, 0), "gemma-4-e4b");
    assert_eq!(served_id_of("MedGemma-2-E4B-It", 256, 42), "medgemma-2-e4b-it");
    assert_eq!(served_id_of("MedGemma-2-26B-A4B-It", 0, 30), "medgemma-2-26b-a4b-it");
    assert_eq!(served_id_of("Gemma-4-26B-A4B-It", 0, 30), "gemma-4-26b-a4b");
}

/// A small Gemma shape (two layers, one global) for state tests.
fn small() -> Config {
    let mut c = Config::gemma4_26b_a4b();
    c.n_layer = 2;
    c.swa = vec![true, false];
    c.n_head_kv = vec![8, 2];
    c.k_rot = vec![128, 64];
    c.kv_source = vec![0, 1];
    c.ff = vec![2112; 2];
    c.window = 64;
    c
}

/// The int8 activation scratch holds a row of every input a step's int8
/// projections may take, whatever the shape: the published one, hidden
/// wider than every query width, and a dense MLP wider than both.
#[test]
fn int8_scratch_holds_every_eligible_input() {
    use crate::gemma4::model::Scratch;
    let ctx = MetalContext::new().unwrap();
    let mut narrow_q = small();
    narrow_q.n_head = 2;
    assert!(narrow_q.hidden > narrow_q.max_q_width());
    // Widths that differ by layer (as E2B's): the rows must hold the
    // widest, not layer 0's.
    let mut wide_ff = small();
    wide_ff.ff = vec![wide_ff.hidden, 3 * wide_ff.hidden];
    small().validate().unwrap();
    wide_ff.validate().unwrap();
    for cfg in [small(), narrow_q, wide_ff] {
        let sc = Scratch::new(&ctx, &cfg, 16, MAX_ROWS).unwrap();
        let (w, codes, ds) = sc.q8_buffers();
        let widths = (0..cfg.n_layer).map(|il| cfg.q_width(il));
        for need in widths.chain([cfg.hidden]).chain(cfg.ff.iter().copied()) {
            assert!(w >= need, "int8 rows of {w} for an input of {need}");
        }
        assert!(codes >= MAX_ROWS * w && ds >= MAX_ROWS * w.div_ceil(32) * 2);
    }
}

#[test]
fn caches_grow_by_doubling_up_to_the_cap_and_no_further() {
    let ctx = MetalContext::new().unwrap();
    let cfg = small();
    let mut st = Gemma4State::new(&ctx, &cfg, 16, 100).unwrap();
    st.ensure_capacity(&ctx, 17).unwrap();
    assert_eq!(st.capacity, 32);
    st.ensure_capacity(&ctx, 80).unwrap();
    // Twice 32 is short of 80; the request itself, then the cap.
    assert_eq!(st.capacity, 80);
    st.ensure_capacity(&ctx, 81).unwrap();
    assert_eq!(st.capacity, 100);
    assert_eq!(st.layers[1].slots, 100);
    let e = st.ensure_capacity(&ctx, 101).unwrap_err().to_string();
    assert!(e.contains("exceeds the 100 rows"), "{e}");
    // A state may not start past its cap.
    assert!(Gemma4State::new(&ctx, &cfg, 101, 100).is_err());
}

/// The shape-based session size is what a state and its snapshots
/// allocate, and the growth peak bounds what growing to the cap holds.
#[test]
fn session_bytes_are_what_a_session_allocates() {
    use crate::gemma4::model::{session_bytes, session_peak};
    let ctx = MetalContext::new().unwrap();
    let cfg = small();
    let (cap, checkpoints) = (1000, 3);
    let before = ctx.current_allocated();
    let mut st = Gemma4State::new(&ctx, &cfg, 16, cap).unwrap();
    for tokens in [17, 600, cap] {
        st.ensure_capacity(&ctx, tokens).unwrap();
    }
    let snaps: Vec<_> = (0..checkpoints).map(|_| st.snapshot(&ctx).unwrap()).collect();
    let used = (ctx.current_allocated() - before) as u64;
    assert_eq!(used, session_bytes(&cfg, cap, checkpoints));
    assert_eq!(st.bytes() as u64, session_bytes(&cfg, cap, 0));
    let widest = 2 * (cfg.k_cache_width(1) + cfg.kv_width(1)) * cap;
    assert_eq!(session_peak(&cfg, cap, checkpoints), used + widest as u64);
    drop(snaps);
}

#[test]
fn staged_tokens_are_checked_against_the_vocabulary() {
    let ctx = MetalContext::new().unwrap();
    let mut cfg = small();
    cfg.vocab = 1000;
    cfg.n_expert = 8;
    let sc = Scratch::new(&ctx, &cfg, 64, 256).unwrap();
    assert!(sc.stage_tokens(&[1, 2, 999]).is_ok());
    assert!(sc.stage_tokens(&[1, 1000]).is_err());
    assert!(sc.stage_tokens(&vec![1; PREFILL_ROWS + 1]).is_err());
}

/// Four rows of long-context attention can hold eight short rows, then
/// shrink back to the solo width as the longest session fills the cache.
#[test]
fn packed_gemma_width_tracks_the_longest_history() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut cfg = small();
    cfg.vocab = 1024;
    cfg.n_expert = 8;
    let mut sc = Scratch::new(&ctx, &cfg, 2048, 256)?;
    assert_eq!(sc.packed_rows_at(&cfg, 1), 4);
    sc.reserve_packed_rows(&ctx)?;
    assert_eq!(sc.verify_rows(), 4);
    assert_eq!(sc.logits.numel(), 8 * cfg.vocab);
    assert_eq!(sc.logits_last.numel(), cfg.vocab);
    assert_eq!(sc.logits_last.raw_bytes().as_ptr(), sc.logits.raw_bytes().as_ptr());
    let (w, codes, ds) = sc.q8_buffers();
    assert_eq!((codes, ds), (8 * w, 8 * w.div_ceil(32) * 2));
    for (end, width) in [(1, 8), (1024, 8), (1025, 6), (1281, 5), (2048, 4), (2049, 0)]
    {
        assert_eq!(sc.packed_rows_at(&cfg, end), width);
    }
    let draws = sc.draws.raw_bytes().as_ptr();
    sc.reserve_packed_rows(&ctx)?;
    assert_eq!(sc.draws.raw_bytes().as_ptr(), draws);
    let mut short = Scratch::new(&ctx, &cfg, 128, 8)?;
    short.reserve_packed_rows(&ctx)?;
    assert_eq!(short.packed_rows_at(&cfg, 128), 8);
    let mut tiny = Scratch::new(&ctx, &cfg, 128, 4)?;
    tiny.reserve_packed_rows(&ctx)?;
    assert_eq!(tiny.packed_rows_at(&cfg, 128), 4);
    Ok(())
}

#[test]
fn wide_verify_scratch_sizes_match_row_ceiling() {
    let ctx = MetalContext::new().unwrap();
    let mut cfg = small();
    cfg.vocab = 1024;
    cfg.n_expert = 8;
    let narrow = Scratch::new_with_verify(&ctx, &cfg, 64, 256, MAX_ROWS).unwrap();
    let wide = Scratch::new_with_verify(&ctx, &cfg, 64, 256, WIDE_VERIFY_ROWS).unwrap();
    assert_eq!(narrow.verify_rows(), MAX_ROWS);
    assert_eq!(wide.verify_rows(), WIDE_VERIFY_ROWS);
    assert_eq!(narrow.logits.numel(), MAX_ROWS * cfg.vocab);
    assert_eq!(wide.logits.numel(), WIDE_VERIFY_ROWS * cfg.vocab);
    assert_eq!(narrow.draws.numel(), MAX_ROWS);
    assert_eq!(wide.draws.numel(), WIDE_VERIFY_ROWS);
    let (w, n_codes, n_ds) = narrow.q8_buffers();
    let (_, w_codes, w_ds) = wide.q8_buffers();
    assert_eq!(n_codes, MAX_ROWS * w);
    assert_eq!(w_codes, WIDE_VERIFY_ROWS * w);
    assert_eq!(n_ds, MAX_ROWS * w.div_ceil(32) * 2);
    assert_eq!(w_ds, WIDE_VERIFY_ROWS * w.div_ceil(32) * 2);
    assert!(Scratch::new_with_verify(&ctx, &cfg, 64, 256, MAX_ROWS - 1).is_err());
    assert!(
        Scratch::new_with_verify(&ctx, &cfg, 64, 256, WIDE_VERIFY_ROWS + 1).is_err()
    );
}

#[test]
fn packed_rejection_keeps_the_assistants_input_and_ring_write_extent() -> Result<()> {
    use crate::engine::checkpoint::tests::pattern;
    let ctx = MetalContext::new()?;
    let mut cfg = small();
    cfg.vocab = 1024;
    cfg.n_expert = 8;
    let mut sc = Scratch::new(&ctx, &cfg, 160, MAX_ROWS)?;
    let mut st = Gemma4State::new_with_ring(&ctx, &cfg, 160, 160, 80)?;
    for i in 0..MAX_ROWS {
        pattern(&sc.h_row(i, cfg.hidden)?, i)?;
    }
    for kept in 1..=3 {
        // A one-row neighbour precedes this three-row run in scratch.
        st.pos = 92;
        st.verified_end = 92;
        st.last_drafts = vec![4, 5];
        pattern(&st.h_last, 3)?;
        st.keep_verified(&mut sc, st.pos, 1, 3, kept)?;
        st.advance(kept);
        assert!(st.h_last.raw_bytes() == sc.h_row(kept, cfg.hidden)?.raw_bytes());
        assert!(st.last_drafts.is_empty());
        assert_eq!(st.verified_end, 95);
        assert!(st.snapshot_at(&ctx, 78, 0)?.is_none());
        assert!(st.snapshot_at(&ctx, 79, 0)?.is_some());
    }
    Ok(())
}

#[test]
fn non_causal_vision_ring_slots_match_state_allocation() {
    use crate::gemma4::model::{
        MAX_RUN_ROWS, ring_slots_for, session_bytes_with_ring, session_peak_with_ring,
    };
    let ctx = MetalContext::new().unwrap();
    let cfg = small();
    assert!(cfg.vision_non_causal());
    let ring = ring_slots_for(&cfg, true);
    assert_eq!(ring, cfg.window + MAX_RUN_ROWS);
    let st = Gemma4State::new_with_ring(&ctx, &cfg, 32, 128, ring).unwrap();
    assert_eq!(st.bytes() as u64, session_bytes_with_ring(&cfg, 32, 0, ring));
    assert!(session_peak_with_ring(&cfg, 32, 1, ring) > st.bytes() as u64);

    let e4b = Config::gemma4_e4b();
    assert!(!e4b.vision_non_causal());
    assert_eq!(ring_slots_for(&e4b, true), e4b.window + PREFILL_ROWS);
}

// ---------------------------------------------------------------------------
// The published file: `LILY_GEMMA4_GGUF=<UD-Q5_K_M or UD-IQ2_M path>` (the
// draft model beside it) `cargo test --release --lib gemma4::engine --
// --ignored --test-threads=1`.
// ---------------------------------------------------------------------------

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold(0, |b, (i, &x)| if x > v[b] { i } else { b }) as u32
}

/// Greedy speculation from a state at rest whose last draw `first` is not
/// fed, until at least `n` tokens (counting `first`) or the state's cap;
/// with `rest_every`, every so many steps it finishes without proposing (as
/// at a checkpoint) and restarts with `draft_initial`. Returns the tokens
/// and the proposals by the position of their verify pass.
fn speculate(
    model: &Gemma4Model,
    ctx: &MetalContext,
    st: &mut Gemma4State,
    sc: &mut Scratch,
    first: u32,
    n: usize,
    rest_every: Option<usize>,
) -> (Vec<u32>, Vec<(usize, Vec<u32>)>) {
    use crate::kernels::sample::SamplingParams;
    let greedy = SamplingParams::greedy();
    let drafts = model.drafts;
    let mut out = vec![first];
    let mut log = Vec::new();
    let mut proposals =
        model.draft_initial(ctx, st, sc, first, drafts, &greedy, 1).unwrap();
    let mut step = 0;
    while out.len() < n && st.pos < st.max_capacity {
        let pending = *out.last().unwrap();
        log.push((st.pos, proposals.clone()));
        let (draws, pass) = model
            .verify(ctx, st, sc, pending, &proposals, &greedy, out.len(), drafts)
            .unwrap();
        let kept = proposals.iter().zip(&draws).take_while(|(p, d)| p == d).count();
        out.extend_from_slice(&draws[..=kept]);
        step += 1;
        let rest = rest_every.is_some_and(|e| step % e == 0);
        proposals = model.finish_speculation(ctx, st, sc, kept, !rest, pass).unwrap();
        if rest {
            let last = *out.last().unwrap();
            proposals = model
                .draft_initial(ctx, st, sc, last, drafts, &greedy, out.len())
                .unwrap();
        }
    }
    (out, log)
}

#[test]
#[ignore = "requires LILY_GEMMA4_GGUF"]
fn speculation_at_rest_restores_and_forks_like_plain_decoding() {
    use crate::engine::{Draw, LanguageModel, LoadOptions, SnapshotApi};
    use crate::kernels::sample::SamplingParams;
    let path = std::env::var("LILY_GEMMA4_GGUF").expect("LILY_GEMMA4_GGUF");
    let ctx = MetalContext::new().unwrap();
    let options = LoadOptions { mtp_drafts: 3, ..Default::default() };
    let mut model = <Gemma4Model as LanguageModel>::load(
        &ctx,
        std::path::Path::new(&path),
        &options,
    )
    .unwrap();
    assert!(model.draft.is_some(), "no draft model beside {path}");
    // Every step proposes: the prompt is arbitrary tokens, whose drafts
    // rarely reach the served gate's probability, and the checks below
    // compare proposals.
    model.draft_min_prob = 0.0;
    if model.memory_limit.is_none() && model.expert_cache.is_none() {
        rows::tests::compare_blocks(&ctx, &model, Scratch::sampler).unwrap();
        rows::tests::compare_four_blocks(&ctx, &model, Scratch::sampler).unwrap();
    }
    let model = model;
    let greedy = SamplingParams::greedy();
    // A prompt past the sliding window, so the rings wrap.
    let prompt: Vec<u32> = (0..1500u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let n = 64;
    let mut sc = LanguageModel::new_scratch_with_capacity(&model, &ctx, 2048).unwrap();
    let prefill = |st: &mut Gemma4State, sc: &mut Scratch| -> u32 {
        st.reset().unwrap();
        let d = Draw { params: &greedy, step: 0 };
        crate::engine::Prefill::prefill(&model, &ctx, st, sc, &prompt, Some(d))
            .unwrap();
        sc.next_token.to_u32().unwrap()[0]
    };

    // Plain greedy decoding.
    let mut st = LanguageModel::new_state(&model, &ctx, 2048).unwrap();
    let first = prefill(&mut st, &mut sc);
    let mut plain = vec![first];
    while plain.len() < n {
        let last = *plain.last().unwrap();
        model.forward(&ctx, &mut st, &sc, &[last], Logits::Last).unwrap();
        plain.push(argmax(&sc.logits_last.to_f32().unwrap()));
    }
    let agree = |t: &[u32], what: &str| {
        let k = t.len().min(plain.len());
        assert_eq!(&t[..k], &plain[..k], "{what}");
    };

    // Speculation, and speculation that comes to rest every third step.
    let first = prefill(&mut st, &mut sc);
    let (a, _) = speculate(&model, &ctx, &mut st, &mut sc, first, n, None);
    agree(&a, "speculation");
    let first = prefill(&mut st, &mut sc);
    let (b, _) = speculate(&model, &ctx, &mut st, &mut sc, first, n, Some(3));
    agree(&b, "speculation with rests");

    // At rest after 20 tokens: snapshot, go on, restore, go on again; and a
    // fork (prefix copy + snapshot) into a fresh state with a scratch of
    // its own. The draft model's input comes back with the snapshot, so
    // the proposals after the restore and in the fork are the first run's
    // (a stale input would change them, not the verified tokens).
    let first = prefill(&mut st, &mut sc);
    let (head, _) = speculate(&model, &ctx, &mut st, &mut sc, first, 20, Some(1));
    let at_rest = st.pos;
    let last = *head.last().unwrap();
    let snap = st.snapshot(&ctx).unwrap();
    assert_eq!(snap.pos(), at_rest);
    let rest = |r: Vec<u32>| [&head[..head.len() - 1], &r].concat();
    let go = |st: &mut Gemma4State, sc: &mut Scratch| {
        speculate(&model, &ctx, st, sc, last, n - head.len() + 1, None)
    };
    let (c1, p1) = go(&mut st, &mut sc);
    st.restore(&ctx, &snap).unwrap();
    let (c2, p2) = go(&mut st, &mut sc);
    let mut fork = LanguageModel::new_state(&model, &ctx, 64).unwrap();
    fork.copy_prefix_from(&ctx, &st, at_rest).unwrap();
    fork.restore(&ctx, &snap).unwrap();
    let mut sc2 = LanguageModel::new_scratch_with_capacity(&model, &ctx, 2048).unwrap();
    let (c3, p3) = go(&mut fork, &mut sc2);
    assert!(p1.iter().any(|(_, d)| !d.is_empty()), "no proposals: {p1:?}");
    assert_eq!(p1, p2, "proposals after the restore");
    assert_eq!(p1, p3, "proposals in the fork");
    agree(&rest(c1), "after the snapshot");
    agree(&rest(c2), "after the restore");
    agree(&rest(c3), "in the fork");

    // The context's last rows: a state capped 30 rows past the prompt
    // speculates to its end, drafts stopping short of it, and agrees.
    let cap = prompt.len() + 30;
    let mut st = Gemma4State::new(&ctx, &model.cfg, prompt.len(), cap).unwrap();
    let first = prefill(&mut st, &mut sc);
    let (e, log) = speculate(&model, &ctx, &mut st, &mut sc, first, n, None);
    assert_eq!(st.pos, cap, "fed to the cap");
    agree(&e, "to the end of the context");
    assert!(log.iter().all(|(p, d)| p + 1 + d.len() <= cap), "{log:?}");
    assert!(st.ensure_capacity(&ctx, cap + 1).is_err());
}

/// The prompt run a memory limit takes from the runs' fitted contexts.
#[test]
fn the_prompt_run_keeps_16k_tokens_or_the_shortest_runs_context() {
    let pick = |fits: &[(usize, Option<usize>)]| {
        let mut contexts = fits.iter().map(|f| f.1);
        PROMPT_RUN_POLICY
            .select(fits.iter().map(|f| f.0), |_| {
                Ok(contexts.next().flatten().map(|context| (0, context)))
            })
            .unwrap()
            .map(|fit| fit.rows)
    };
    // 1024 rows still fit 16K.
    assert_eq!(pick(&[(1024, Some(40000)), (512, Some(45000)), (256, Some(48000))]), Some(1024));
    assert_eq!(pick(&[(1024, Some(16384)), (512, Some(20000)), (256, Some(24000))]), Some(1024));
    // Only 512 rows do (the 16 GB tier).
    assert_eq!(pick(&[(1024, Some(14336)), (512, Some(21760)), (256, Some(25344))]), Some(512));
    // Only 256 rows do (a longer run below 16K, or not fitting at all).
    assert_eq!(pick(&[(1024, None), (512, Some(16000)), (256, Some(18000))]), Some(256));
    // 256-row runs fit less than 16K: their context is kept.
    assert_eq!(pick(&[(1024, Some(6000)), (512, Some(9000)), (256, Some(10496))]), Some(256));
    assert_eq!(pick(&[(1024, Some(10496)), (512, Some(10496)), (256, Some(10496))]), Some(1024));
    // Nothing fits 4096 tokens.
    assert_eq!(pick(&[(1024, None), (512, None), (256, None)]), None);
}

/// A fitted context's session at its peak (caches at capacity_cap with
/// the checkpoints, growth) and its attention partials fit the room, and
/// 256 tokens more would not.
#[test]
fn a_fitted_context_covers_the_session_peak_and_partials() {
    use crate::gemma4::model::{capacity_cap, session_peak};
    let mut cfg = Config::gemma4_26b_a4b();
    cfg.k_rot = (0..cfg.n_layer).map(|il| if cfg.swa[il] { 128 } else { 64 }).collect();
    cfg.context_length = 262144;
    for (room, checkpoints) in [(840_000_000u64, 1), (1_710_000_000, 3), (3_000_000_000, 7)] {
        let c = fit_tokens(&cfg, room, checkpoints);
        assert!(c > 0 && c.is_multiple_of(256), "{room}: {c}");
        let need = |c: usize| {
            let rows = capacity_cap(c);
            session_peak(&cfg, rows, checkpoints) + partial_bytes_per_token(&cfg) * rows as u64
        };
        assert!(need(c) <= room, "{room}: {c} needs {}", need(c));
        assert!(need(c + 256) > room, "{room}: {} would fit too", c + 256);
    }
}

/// Prompt runs of 256, 512 and 1024 rows (the scratch's shared buffers at
/// each size) at lengths around every run boundary: the same last-row
/// logits and greedy continuation, bit for bit, where the runs end in the
/// same tail of at most MAX_ROWS rows (such a tail takes the GEMV path,
/// longer runs the GEMMs, whose rows do not depend on their run; a GEMV
/// tail's logits differ from a GEMM's by up to ~2.5 on these arbitrary
/// tokens); speculation from each (every step proposing,
/// so verify passes keep rows below their last and the draft model's
/// input comes from `h`) equals that configuration's plain greedy.
#[test]
#[ignore = "requires LILY_GEMMA4_GGUF"]
fn prompt_runs_agree_at_every_boundary() {
    use crate::engine::{Draw, LanguageModel, LoadOptions};
    use crate::kernels::sample::SamplingParams;
    let path = std::env::var("LILY_GEMMA4_GGUF").expect("LILY_GEMMA4_GGUF");
    let ctx = MetalContext::new().unwrap();
    let options = LoadOptions { mtp_drafts: 3, ..Default::default() };
    let mut model =
        <Gemma4Model as LanguageModel>::load(&ctx, std::path::Path::new(&path), &options)
            .unwrap();
    assert!(model.draft.is_some(), "no draft model beside {path}");
    model.draft_min_prob = 0.0;
    let greedy = SamplingParams::greedy();
    let n = 12;
    let mut partial_steps = 0;
    for len in [1, 2, 3, 4, 5, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025] {
        let prompt: Vec<u32> = (0..len as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        let cap = len + 64;
        // Per tail length (0: no run of MAX_ROWS rows or fewer after a
        // longer one), the first configuration's tokens and logits.
        let mut reference: std::collections::HashMap<usize, (Vec<u32>, Vec<f32>)> =
            Default::default();
        for rows in [256, 512, 1024] {
            model.prefill_rows = rows;
            let mut sc = LanguageModel::new_scratch_with_capacity(&model, &ctx, cap).unwrap();
            let mut st = LanguageModel::new_state(&model, &ctx, cap).unwrap();
            let d = Draw { params: &greedy, step: 0 };
            crate::engine::Prefill::prefill(
                &model,
                &ctx,
                &mut st,
                &mut sc,
                &prompt,
                Some(d),
            )
            .unwrap();
            let logits = sc.logits_last.to_f32().unwrap();
            let mut plain = vec![sc.next_token.to_u32().unwrap()[0]];
            while plain.len() < n {
                let last = *plain.last().unwrap();
                model.forward(&ctx, &mut st, &sc, &[last], Logits::Last).unwrap();
                plain.push(argmax(&sc.logits_last.to_f32().unwrap()));
            }
            let tail = if len > rows && len % rows <= model.verify_max_rows() {
                len % rows
            } else {
                0
            };
            match reference.get(&tail) {
                None => {
                    reference.insert(tail, (plain.clone(), logits));
                }
                Some((tokens, first)) => {
                    assert!(
                        first.iter().zip(&logits).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{len} tokens: logits with {rows}-row runs"
                    );
                    assert_eq!(tokens, &plain, "{len} tokens, {rows}-row runs");
                }
            }
            // Speculation from the same prompt.
            let first = {
                st.reset().unwrap();
                let d = Draw { params: &greedy, step: 0 };
                crate::engine::Prefill::prefill(
                    &model,
                    &ctx,
                    &mut st,
                    &mut sc,
                    &prompt,
                    Some(d),
                )
                .unwrap();
                sc.next_token.to_u32().unwrap()[0]
            };
            let (spec, log) = speculate(&model, &ctx, &mut st, &mut sc, first, n, None);
            assert_eq!(&spec[..n], &plain[..], "{len} tokens, {rows}-row runs: speculation");
            // Steps that kept some drafts but not all: rows below the last.
            partial_steps += log
                .windows(2)
                .filter(|w| {
                    let kept = w[1].0 - w[0].0 - 1;
                    kept > 0 && kept < w[0].1.len()
                })
                .count();
        }
    }
    assert!(partial_steps > 0, "no verify pass kept rows below its last");
}

/// A snapshot taken back from the rings is the one [`DecodeStateApi::snapshot`]
/// took when the state was there, as long as the rings still hold that
/// window and this state wrote it; otherwise there is none.
#[test]
fn a_snapshot_taken_back_from_the_rings_is_the_one_taken_there() {
    use super::{Ring, rings};
    let ctx = MetalContext::new().unwrap();
    let cfg = small();
    let mut st = Gemma4State::new(&ctx, &cfg, 16, 4096).unwrap();
    let (window, slots) = (st.window, rings(&st).next().unwrap().1);
    assert!(slots > window, "rings of {slots} for a window of {window}");
    let ring_bytes = |t: &Tensor| -> Vec<u8> {
        // SAFETY: host-visible buffers, the GPU idle on them.
        unsafe { std::slice::from_raw_parts(t.contents_ptr(), t.byte_len()).to_vec() }
    };
    // "Feeds" position `q`: a pattern of its own into slot `q % slots` of
    // every ring, as a pass writes its rows' K and V.
    let feed = |st: &mut Gemma4State, q: usize| {
        for (r, (ring, slots, per_slot)) in rings(st).enumerate() {
            let at = (q % slots) * per_slot;
            for b in 0..per_slot {
                // SAFETY: inside the ring (slot < slots); GPU idle.
                unsafe {
                    *ring.contents_ptr().add(at + b) = (q * 31 + r * 7 + b) as u8;
                }
            }
        }
        st.pos = q + 1;
    };
    let same = |a: &Gemma4Snapshot, b: &Gemma4Snapshot| {
        assert_eq!(a.pos(), b.pos());
        for (x, y) in a.tensors.iter().zip(&b.tensors) {
            assert_eq!(ring_bytes(x), ring_bytes(y), "at {}", a.pos());
        }
    };
    // The window of the position furthest back wraps around the rings' end.
    let total = 4 * slots - window / 2;
    let back = slots - window;
    let at_end = total - back;
    assert!((at_end - window) % slots + window > slots);
    let taken = [at_end, total - back / 2, total - 1, total];
    let mut want = Vec::new();
    for q in 0..total {
        feed(&mut st, q);
        if taken.contains(&st.pos) {
            want.push(st.snapshot(&ctx).unwrap());
        }
    }
    for w in &want {
        let got = st.snapshot_at(&ctx, w.pos(), 0).unwrap().expect("within the rings");
        same(&got, w);
    }
    // One further back the window has been overwritten; a state restored
    // past the position never wrote it.
    assert!(st.snapshot_at(&ctx, at_end - 1, 0).unwrap().is_none());
    assert!(st.snapshot_at(&ctx, at_end, at_end + 1).unwrap().is_none());
    assert!(st.snapshot_at(&ctx, total + 1, 0).unwrap().is_none());
    // At the current position, fed from there, it is the ordinary snapshot.
    let now = st.snapshot_at(&ctx, total, total).unwrap().expect("at rest");
    same(&now, &st.snapshot(&ctx).unwrap());

    // Early positions, a window shorter than the rings' before it.
    let mut st = Gemma4State::new(&ctx, &cfg, 16, 4096).unwrap();
    let mut want = Vec::new();
    for q in 0..slots + 3 {
        feed(&mut st, q);
        if [window / 2, window + 3].contains(&st.pos) {
            want.push(st.snapshot(&ctx).unwrap());
        }
    }
    assert!(st.snapshot_at(&ctx, window / 2, 0).unwrap().is_none());
    let got = st.snapshot_at(&ctx, window + 3, 0).unwrap().expect("within the rings");
    same(&got, &want[1]);
    let mut young = Gemma4State::new(&ctx, &cfg, 16, 4096).unwrap();
    for q in 0..window {
        feed(&mut young, q);
    }
    let got =
        young.snapshot_at(&ctx, window / 2, 0).unwrap().expect("within the rings");
    same(&got, &want[0]);

    let ring = Ring { window, slots };
    assert!(ring.holds(1000, 0, 1000 - back, 0));
    assert!(!ring.holds(1000, 0, 999 - back, 0));
    assert!(ring.holds(40, 0, 10, 0));
    assert!(!ring.holds(40, 11, 10, 0));
    assert!(!ring.holds(40, 0, 41, 0));
}

#[test]
fn disk_snapshot_packs_wrapped_and_short_windows() -> Result<()> {
    use crate::engine::checkpoint::tests::{pattern, round_trip};
    let ctx = MetalContext::new()?;
    let mut cfg = small();
    cfg.k_rot[0] = 64;
    let mut st = Gemma4State::new_with_ring(&ctx, &cfg, 160, 4096, 80)?;
    let mut dst = Gemma4State::new_with_ring(&ctx, &cfg, 4, 4096, 80)?;
    for (i, l) in st.layers.iter().enumerate() {
        pattern(&l.k, 2 * i)?;
        pattern(&l.v, 2 * i + 1)?;
    }
    pattern(&st.h_last, 10)?;
    for pos in [7, 92] {
        st.pos = pos;
        round_trip(&ctx, &st, &mut dst, |r| read_rings(&cfg, &ctx, r))?;
    }
    assert!(st.snapshot_at(&ctx, 76, 0)?.is_some());
    st.verified_end = 95;
    assert!(st.snapshot_at(&ctx, 76, 0)?.is_none());
    assert!(st.snapshot_at(&ctx, 79, 0)?.is_some());
    Ok(())
}

#[test]
#[ignore = "requires LILY_GEMMA4_GGUF"]
fn gemma4_batch_matches_serial() -> Result<()> {
    let path = std::env::var("LILY_GEMMA4_GGUF")?;
    let ctx = MetalContext::new()?;
    let model = <Gemma4Model as LanguageModel>::load(
        &ctx,
        path.as_ref(),
        &LoadOptions::default(),
    )?;
    let slots = model.swa_ring_slots;
    rows::tests::compare(&ctx, &model, [slots - 65, 0, 0, 0], Scratch::sampler)?;
    rows::tests::compare_blocks(&ctx, &model, Scratch::sampler)?;
    rows::tests::compare_four_blocks(&ctx, &model, Scratch::sampler)
}
