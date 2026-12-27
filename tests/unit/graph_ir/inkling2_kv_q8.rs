//! Q8 K/V cache allocation, growth, prefix copy, snapshot round-trip, and
//! memory-fit tests for [`Inkling2GraphExec`] and [`Inkling2GraphState`].

use super::*;
use crate::engine::{DecodeStateApi, SnapshotApi};
use crate::gguf::Value;
use crate::graph_ir::{GraphSnapshot, GraphState};
use crate::inkling2::config::tests::base_meta;

fn pattern(t: &Tensor, seed: usize) -> Result<()> {
    t.write_bytes(
        &(0..t.byte_len()).map(|i| (seed * 71 + i + i / 257) as u8).collect::<Vec<_>>(),
    )
}

/// The spill writes from live state, while a checkpoint writes from a copy.
/// Read each back into a smaller session, including partial prefix slices.
fn round_trip<S: DecodeStateApi>(
    ctx: &MetalContext,
    state: &S,
    dst: &mut S,
    read: impl Fn(&mut dyn Read) -> Result<S::Snapshot>,
) -> Result<()> {
    let snap = state.snapshot(ctx)?;
    let mut saved = Vec::new();
    snap.write_to(&mut saved)?;
    let mut live = Vec::new();
    // SAFETY: All ranges are borrowed from the live state and the GPU is idle.
    unsafe {
        crate::engine::write_layout(&state.live_layout()?, &mut live, None)?;
    }
    assert!(live == saved);
    assert!(read(&mut &saved[..saved.len() - 1]).is_err());
    saved.push(42);
    assert!(read(&mut &saved[..]).is_err());
    saved.pop();
    let restored = read(&mut &saved[..])?;
    assert_eq!(restored.bytes(), snap.bytes());
    let mut prefix = Vec::new();
    state.write_prefix(state.pos(), &mut prefix)?;
    assert!(!prefix.is_empty());
    for keep in [1, state.pos() - 1, state.pos()] {
        dst.reset()?;
        dst.read_prefix(ctx, state.pos(), keep, &mut &prefix[..])?;
        dst.advance(keep);
        let (mut want, mut got) = (Vec::new(), Vec::new());
        state.write_prefix(keep, &mut want)?;
        dst.write_prefix(keep, &mut got)?;
        assert!(got == want);
    }
    dst.restore(ctx, &restored)?;
    let mut got = Vec::new();
    dst.snapshot(ctx)?.write_to(&mut got)?;
    assert!(got == saved);
    Ok(())
}

fn inkling2_loop_test_cfg() -> Config {
    let mut m = base_meta(ARCH_LOOP, 24);
    for (name, v) in [("start", 6), ("end", 18), ("count", 3), ("gate_rank", 64)] {
        m.insert(format!("{ARCH_LOOP}.loop.{name}"), Value::U32(v));
    }
    m.insert(format!("{ARCH_LOOP}.loop.varying"), Value::Bool(false));
    Config::from_metadata(&m).expect("valid Inkling2 config")
}

#[test]
fn disk_snapshot_keeps_each_visit_and_short_convolution() -> Result<()> {
    check_disk_snapshot(KvFormat::Bf16, 8)
}

/// q8 rings are one contiguous run of value and scale bytes per token, so
/// snapshots, disk entries and restores move them as they move f16 rows.
#[test]
fn disk_snapshot_keeps_q8_rings() -> Result<()> {
    check_disk_snapshot(KvFormat::Q8, 32)
}

fn check_disk_snapshot(kv: KvFormat, head_dim: usize) -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut cfg = inkling2_loop_test_cfg();
    cfg.window = 16;
    cfg.head_dim = head_dim;
    let mut st = GraphState::from_inkling2(Inkling2GraphState::base(
        &ctx,
        &cfg,
        300,
        1024,
        cfg.window + ATTN_ROWS,
        kv,
    )?);
    let mut dst = GraphState::from_inkling2(Inkling2GraphState::base(
        &ctx, &cfg, 64, 1024, ATTN_ROWS, kv,
    )?);
    let kw = cfg.kv_width(0);
    {
        let inner = st.as_inkling2().expect("inkling2 state");
        for s in &inner.slots {
            assert_eq!(s.k.byte_len(), s.slots * ik::kv_row_bytes(kv, kw));
        }
        for (i, s) in inner.slots.iter().enumerate() {
            for (j, t) in [&s.k, &s.v, &s.k_hist, &s.v_hist, &s.attn_hist, &s.ffn_hist]
                .into_iter()
                .enumerate()
            {
                pattern(t, i * 6 + j)?;
            }
        }
    }
    // Reconstruct the disk format one row at a time, independently of the
    // packed copy iterator. Include both sides of each wrap.
    let slots = cfg.window + ATTN_ROWS;
    for pos in [0, 7, 16, 17, slots - 1, slots, slots + 1, 280] {
        st.as_inkling2_mut().expect("inkling2 state").pos = pos;
        let mut expected = (pos as u64).to_le_bytes().to_vec();
        {
            let inner = st.as_inkling2().expect("inkling2 state");
            for s in inner.slots.iter().filter(|s| s.swa) {
                for t in [&s.k, &s.v] {
                    let stride = t.byte_len() / slots;
                    for i in pos.saturating_sub(cfg.window)..pos {
                        let start = (i % slots) * stride;
                        expected
                            .extend_from_slice(&t.contents()[start..start + stride]);
                    }
                }
            }
            for s in &inner.slots {
                for t in [&s.k_hist, &s.v_hist, &s.attn_hist, &s.ffn_hist] {
                    expected.extend_from_slice(t.contents());
                }
            }
        }
        let snap = st.snapshot(&ctx)?;
        assert_eq!(snap.bytes(), expected.len() - 8);
        assert_eq!(snap.bytes(), snapshot_bytes_for_cfg(&cfg, pos, kv));
        let mut actual = Vec::new();
        snap.write_to(&mut actual)?;
        assert!(actual == expected, "snapshot mismatch at {pos}");
        if pos > 0 {
            round_trip(&ctx, &st, &mut dst, |r| {
                Ok(GraphSnapshot::from_inkling2(read_recurrent(
                    &cfg, kv, None, &ctx, r,
                )?))
            })?;
        }
        // A rejected verify block may have filled every spare row across
        // the physical wrap. Rolling the cursor back must still expose the
        // entire previous window, including the scale bytes of Q8 rows.
        if pos == slots - 1 {
            let end = pos + ATTN_ROWS;
            st.ensure_capacity(&ctx, end)?;
            let inner = st.as_inkling2_mut().expect("inkling2 state");
            for s in inner.slots.iter().filter(|s| s.swa) {
                for t in [&s.k, &s.v] {
                    let stride = t.numel() / slots;
                    for row in pos..end {
                        pattern(&t.view(row % slots * stride, &[stride])?, row + 900)?;
                    }
                }
            }
            inner.pos = end;
            st.rollback(pos)?;
            actual.clear();
            st.snapshot(&ctx)?.write_to(&mut actual)?;
            assert!(actual == expected, "rollback through the ring wrap");
        }
        // A restore must neither rely on zero padding nor touch the first
        // unwritten row. It may still contain a previous session's data.
        let (start, untouched) = {
            let k = &dst
                .as_inkling2()
                .expect("inkling2 state")
                .slots
                .iter()
                .find(|s| s.swa)
                .expect("local layer")
                .k;
            pattern(k, 991)?;
            let dst_slots = k.shape()[0];
            let start = pos % dst_slots * (k.byte_len() / dst_slots);
            (start, k.contents()[start])
        };
        dst.restore(&ctx, &snap)?;
        let k = &dst
            .as_inkling2()
            .expect("inkling2 state")
            .slots
            .iter()
            .find(|s| s.swa)
            .expect("local layer")
            .k;
        assert_eq!(k.contents()[start], untouched);
        actual.clear();
        dst.snapshot(&ctx)?.write_to(&mut actual)?;
        assert!(actual == expected, "restore mismatch at {pos}");
    }
    Ok(())
}

/// Short sessions must be able to grow into full rings and restore
/// checkpoints taken on either side without moving a row to a new slot.
#[test]
fn short_local_rings_grow_before_wrap() -> Result<()> {
    check_short_rings_grow(KvFormat::Bf16, 8)
}

#[test]
fn short_q8_rings_grow_before_wrap() -> Result<()> {
    check_short_rings_grow(KvFormat::Q8, 32)
}

fn check_short_rings_grow(kv: KvFormat, head_dim: usize) -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut cfg = inkling2_loop_test_cfg();
    cfg.head_dim = head_dim;
    let mut st = GraphState::from_inkling2(Inkling2GraphState::base(
        &ctx, &cfg, 173, 2048, ATTN_ROWS, kv,
    )?);
    st.as_inkling2_mut().expect("inkling2 state").pos = 173;
    st.ensure_capacity(&ctx, 200)?;
    assert_eq!(st.capacity(), ATTN_ROWS);
    for (i, s) in st.as_inkling2().expect("inkling2 state").slots.iter().enumerate() {
        assert_eq!(s.slots, ATTN_ROWS);
        pattern(&s.k, i)?;
        pattern(&s.v, i + 100)?;
    }
    st.as_inkling2_mut().expect("inkling2 state").pos = ATTN_ROWS;
    let short = st.snapshot(&ctx)?;
    let mut before = Vec::new();
    short.write_to(&mut before)?;
    let mut prefix = Vec::new();
    st.write_prefix(st.pos(), &mut prefix)?;
    st.ensure_capacity(&ctx, ATTN_ROWS + 1)?;
    let mut after = Vec::new();
    st.snapshot(&ctx)?.write_to(&mut after)?;
    assert!(before == after);
    let mut after_prefix = Vec::new();
    st.write_prefix(st.pos(), &mut after_prefix)?;
    assert!(prefix == after_prefix);
    for s in &st.as_inkling2().expect("inkling2 state").slots {
        assert_eq!(s.slots, if s.swa { cfg.window + ATTN_ROWS } else { st.capacity() });
    }
    st.ensure_capacity(&ctx, 1600)?;
    {
        let inner = st.as_inkling2_mut().expect("inkling2 state");
        inner.pos = cfg.window + ATTN_ROWS + 7;
        for (i, s) in inner.slots.iter().enumerate().filter(|(_, s)| s.swa) {
            pattern(&s.k, i + 200)?;
            pattern(&s.v, i + 300)?;
        }
    }
    let wrapped = st.snapshot(&ctx)?;
    let mut dst = GraphState::from_inkling2(Inkling2GraphState::base(
        &ctx, &cfg, 64, 2048, ATTN_ROWS, kv,
    )?);
    dst.restore(&ctx, &wrapped)?;
    assert!(dst.capacity() >= wrapped.pos());
    let mut want = Vec::new();
    wrapped.write_to(&mut want)?;
    after.clear();
    dst.snapshot(&ctx)?.write_to(&mut after)?;
    assert!(after == want);
    dst.restore(&ctx, &short)?;
    after.clear();
    dst.snapshot(&ctx)?.write_to(&mut after)?;
    assert!(after == before);
    Ok(())
}

/// A fork copies the exact global q8 prefix rows (values and scales) and
/// grows its caches in the source's format; mixing formats is refused.
#[test]
fn q8_prefix_copy_and_growth_keep_every_row_byte() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut cfg = inkling2_loop_test_cfg();
    cfg.head_dim = 32;
    let row = ik::kv_row_bytes(KvFormat::Q8, cfg.kv_width(0));
    let mut src = Inkling2GraphState::base(
        &ctx,
        &cfg,
        300,
        4096,
        cfg.window + ATTN_ROWS,
        KvFormat::Q8,
    )?;
    for (i, s) in src.slots.iter().enumerate() {
        pattern(&s.k, 2 * i)?;
        pattern(&s.v, 2 * i + 1)?;
    }
    src.pos = 300;
    let globals = |st: &Inkling2GraphState| -> Vec<Vec<u8>> {
        st.slots
            .iter()
            .filter(|s| !s.swa)
            .flat_map(|s| [&s.k, &s.v])
            .map(|t| t.contents()[..250 * row].to_vec())
            .collect()
    };
    let mut dst = Inkling2GraphState::base(
        &ctx,
        &cfg,
        64,
        4096,
        cfg.window + ATTN_ROWS,
        KvFormat::Q8,
    )?;
    dst.copy_prefix_from(&ctx, &src, 250)?;
    assert_eq!(dst.pos, 250);
    assert!(dst.capacity >= 250);
    assert!(globals(&dst) == globals(&src));
    // Growing past the copied prefix keeps its bytes and the q8 layout.
    dst.ensure_capacity(&ctx, 1000)?;
    assert!(globals(&dst) == globals(&src));
    for s in dst.slots.iter().filter(|s| !s.swa) {
        assert_eq!((s.k.dtype(), s.k.shape()[1]), (DType::I8, row));
        assert!(s.slots >= 1000);
    }
    let mut f16 = Inkling2GraphState::base(
        &ctx,
        &cfg,
        64,
        4096,
        cfg.window + ATTN_ROWS,
        KvFormat::Bf16,
    )?;
    assert!(f16.copy_prefix_from(&ctx, &src, 10).is_err());
    Ok(())
}

/// q8 rows take 17/32 of f16's byte width (1.0625 vs 2 bytes/value) in
/// global K/V, local rings, and snapshots alike, while F32 short-conv
/// histories stay unchanged.
#[test]
fn q8_kv_session_accounting_is_17_32_of_f16() {
    let cfg = inkling2_loop_test_cfg();
    let (tok16, wide16) = global_kv_bytes_for_cfg(&cfg, KvFormat::Bf16);
    let (tok8, wide8) = global_kv_bytes_for_cfg(&cfg, KvFormat::Q8);
    assert_eq!((tok16, wide16), (8 * 2 * 1024 * 2, 2 * 1024 * 2));
    assert_eq!((tok8 * 32, wide8 * 32), (tok16 * 17, wide16 * 17));
    let rings =
        |kv| recurrent_bytes_for_cfg(&cfg, kv) - snapshot_bytes_for_cfg(&cfg, 0, kv);
    let snaps = |kv| {
        snapshot_bytes_for_cfg(&cfg, cfg.window, kv)
            - snapshot_bytes_for_cfg(&cfg, 0, kv)
    };
    assert_eq!(rings(KvFormat::Q8) * 32, rings(KvFormat::Bf16) * 17);
    assert_eq!(snaps(KvFormat::Q8) * 32, snaps(KvFormat::Bf16) * 17);
    assert_eq!(
        snapshot_bytes_for_cfg(&cfg, 0, KvFormat::Q8),
        snapshot_bytes_for_cfg(&cfg, 0, KvFormat::Bf16)
    );
}

/// Under a fixed remaining budget, q8 caches leave room for more than twice
/// the fitted context of f16 caches while staying within the budget.
#[test]
fn q8_kv_fits_longer_context_than_f16_under_same_budget() {
    const MIB: u64 = 1 << 20;
    let cfg = inkling2_loop_test_cfg();
    let budget = 800 * MIB;
    let checkpoints = 1usize;
    let fit = |kv: KvFormat| {
        let (per_tok, widest) = global_kv_bytes_for_cfg(&cfg, kv);
        let fixed = recurrent_bytes_for_cfg(&cfg, kv) as u64 * (1 + checkpoints as u64);
        let room = budget.saturating_sub(fixed);
        let tokens = fit_context_tokens(room, per_tok + widest, MAX_SEQ);
        let peak = session_peak_for_cfg(&cfg, capacity_cap(tokens), checkpoints, kv);
        (tokens, peak)
    };
    let (tokens_f16, _) = fit(KvFormat::Bf16);
    let (tokens_q8, peak_q8) = fit(KvFormat::Q8);
    assert!(
        tokens_q8 > tokens_f16 * 2,
        "q8 ({tokens_q8} tokens) should more than double f16 ({tokens_f16} tokens)"
    );
    assert!(peak_q8 <= budget, "fitted q8 peak {peak_q8} exceeds budget {budget}");
}

#[test]
fn resolve_kv_format_rejects_nvfp4_and_respects_matrix_units() -> Result<()> {
    let ctx = MetalContext::new()?;
    assert_eq!(resolve_kv_format(&ctx, KvFormat::Bf16)?, KvFormat::Bf16);
    let want_q8 = if ctx.matrix_units() { KvFormat::Bf16 } else { KvFormat::Q8 };
    assert_eq!(resolve_kv_format(&ctx, KvFormat::Q8)?, want_q8);
    assert!(resolve_kv_format(&ctx, KvFormat::Nvfp4).is_err());
    Ok(())
}
