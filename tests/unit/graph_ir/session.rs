//! Targeted dispatch tests for [`GraphState`] position, capacity,
//! truncation, and rollback helpers.

use super::*;
use crate::graph_ir::glimmer_exec::GlimmerGraphState;
use crate::graph_ir::glm53_exec::Glm53GraphState;
use crate::graph_ir::state::{
    LayerStatePlan, LayerStateSlot, UnifiedState, next_kv_capacity,
};
use crate::kernels::attention::{self, KvCache, KvFormat};

#[test]
fn graph_state_glimmer_cursor_and_rollback_preserve_verified_end() -> Result<()> {
    let ctx = MetalContext::new()?;
    let plans =
        [LayerStatePlan::LinearKv { kv_heads: 1, head_dim: 4, format: KvFormat::Bf16 }];
    let core = UnifiedState::new(&ctx, &plans, 8, 16, false)?;
    let mut state = GraphState {
        inner: GraphStateInner::Glimmer(Box::new(GlimmerGraphState::from_core(core))),
    };

    assert_eq!(state.pos(), 0);
    assert_eq!(state.capacity(), 8);

    state.advance(6);
    assert_eq!(state.pos(), 6);

    state.truncate(10);
    assert_eq!(state.pos(), 6);
    state.truncate(5);
    assert_eq!(state.pos(), 5);
    let end_after_truncate = match &state.inner {
        GraphStateInner::Glimmer(s) => s.core.verified_end(),
        _ => unreachable!(),
    };
    assert!(end_after_truncate > 5);

    let err = state.rollback(6).expect_err("rollback past pos must fail");
    assert_eq!(err.to_string(), "cannot rollback from 5 to 6");
    assert_eq!(state.pos(), 5);

    state.rollback(5)?;
    assert_eq!(state.pos(), 5);

    state.rollback(2)?;
    assert_eq!(state.pos(), 2);
    let end_after_rollback = match &state.inner {
        GraphStateInner::Glimmer(s) => s.core.verified_end(),
        _ => unreachable!(),
    };
    assert_eq!(end_after_rollback - 2, end_after_truncate - 5);
    Ok(())
}

#[test]
fn graph_state_glm53_cursor_and_rollback() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut state = GraphState {
        inner: GraphStateInner::Glm53(Box::new(Glm53GraphState::empty_for_test(
            &ctx, 12,
        )?)),
    };

    assert_eq!(state.pos(), 0);
    assert_eq!(state.capacity(), 12);

    state.advance(7);
    assert_eq!(state.pos(), 7);

    state.truncate(9);
    assert_eq!(state.pos(), 7);
    state.truncate(5);
    assert_eq!(state.pos(), 5);

    let err = state.rollback(6).expect_err("rollback past pos must fail");
    assert_eq!(err.to_string(), "cannot rollback from 5 to 6");
    assert_eq!(state.pos(), 5);

    state.rollback(5)?;
    assert_eq!(state.pos(), 5);
    state.rollback(3)?;
    assert_eq!(state.pos(), 3);
    Ok(())
}

#[test]
fn unified_state_ensure_capacity_caps_step_and_preserves_prefix() -> Result<()> {
    let ctx = MetalContext::new()?;
    let plans = [
        LayerStatePlan::RowMajorKv { k_dim: 16, v_dim: 16, dtype: DType::F16 },
        LayerStatePlan::RowMajorKv { k_dim: 288, v_dim: 288, dtype: DType::I8 },
    ];
    let mut state = UnifiedState::new(&ctx, &plans, 16, 65_536, false)?;
    let prefix = 12usize;
    let mut expected = Vec::new();
    for (idx, plan) in plans.iter().enumerate() {
        let (k, v) = state.row_major_kv(idx)?;
        let row_bytes = match *plan {
            LayerStatePlan::RowMajorKv { k_dim, dtype, .. } => k_dim * dtype.size(),
            _ => unreachable!(),
        };
        let k_bytes: Vec<u8> = (0..prefix * row_bytes)
            .map(|i| ((i * 37 + idx * 11 + 3) & 0xff) as u8)
            .collect();
        let v_bytes: Vec<u8> = (0..prefix * row_bytes)
            .map(|i| ((i * 53 + idx * 17 + 9) & 0xff) as u8)
            .collect();
        k.view(0, &[prefix, k.shape()[1]])?.write_bytes(&k_bytes)?;
        v.view(0, &[prefix, v.shape()[1]])?.write_bytes(&v_bytes)?;
        expected.push((k_bytes, v_bytes));
    }
    state.advance(prefix);

    // Jump to 16,384, then cross 16K (+16,384 -> 32,768), then cross 32K (+16,384 -> 49,152,
    // verifying MAX_KV_GROW_STEP prevents doubling to 65,536).
    state.ensure_capacity(&ctx, 16_384)?;
    assert_eq!(state.capacity(), 16_384);
    state.ensure_capacity(&ctx, 16_385)?;
    assert_eq!(state.capacity(), 32_768);
    state.ensure_capacity(&ctx, 32_769)?;
    assert_eq!(state.capacity(), 49_152);

    for (idx, (want_k, want_v)) in expected.iter().enumerate() {
        let (k, v) = state.row_major_kv(idx)?;
        assert_eq!(k.shape()[0], 49_152);
        assert_eq!(v.shape()[0], 49_152);
        assert_eq!(&k.raw_bytes()[..want_k.len()], want_k.as_slice());
        assert_eq!(&v.raw_bytes()[..want_v.len()], want_v.as_slice());
    }

    // Verify LinearKv (head-major) also caps growth past 16K and preserves every head's prefix.
    let lin_plans =
        [LayerStatePlan::LinearKv { kv_heads: 2, head_dim: 8, format: KvFormat::Bf16 }];
    let mut lin = UnifiedState::new(&ctx, &lin_plans, 16, 65_536, false)?;
    let row_bytes = 8 * DType::BF16.size();
    let mut want_lin_k = vec![vec![0u8; prefix * row_bytes]; 2];
    let mut want_lin_v = vec![vec![0u8; prefix * row_bytes]; 2];
    {
        let crate::graph_ir::state::LayerStateSlot::LinearKv { k, v, .. } =
            lin.resolve_slot(0)
        else {
            unreachable!();
        };
        let kt = k.tensors().next().unwrap();
        let vt = v.tensors().next().unwrap();
        let cap = kt.shape()[1];
        for h in 0..2 {
            for i in 0..prefix * row_bytes {
                want_lin_k[h][i] = ((i * 29 + h * 41 + 5) & 0xff) as u8;
                want_lin_v[h][i] = ((i * 61 + h * 19 + 7) & 0xff) as u8;
            }
            kt.view(h * cap * 8, &[prefix, 8])?.write_bytes(&want_lin_k[h])?;
            vt.view(h * cap * 8, &[prefix, 8])?.write_bytes(&want_lin_v[h])?;
        }
    }
    lin.advance(prefix);
    lin.ensure_capacity(&ctx, 16_384)?;
    assert_eq!(lin.capacity(), 16_384);
    lin.ensure_capacity(&ctx, 16_385)?;
    assert_eq!(lin.capacity(), 32_768);
    lin.ensure_capacity(&ctx, 32_769)?;
    assert_eq!(lin.capacity(), 49_152);
    let crate::graph_ir::state::LayerStateSlot::LinearKv { k, v, .. } =
        lin.resolve_slot(0)
    else {
        unreachable!();
    };
    let kt = k.tensors().next().unwrap();
    let vt = v.tensors().next().unwrap();
    assert_eq!(kt.shape(), &[2, 49_152, 8]);
    let stride = 49_152 * row_bytes;
    for h in 0..2 {
        assert_eq!(
            &kt.raw_bytes()[h * stride..h * stride + prefix * row_bytes],
            want_lin_k[h].as_slice()
        );
        assert_eq!(
            &vt.raw_bytes()[h * stride..h * stride + prefix * row_bytes],
            want_lin_v[h].as_slice()
        );
    }
    Ok(())
}

#[test]
fn next_kv_capacity_doubles_then_steps_then_scales() {
    for (cur, tokens, max_seq, want) in [
        // Fits already.
        (512, 512, 1_024, 512),
        // Asks for more than the next step.
        (4, 4_096, 131_072, 4_096),
        // Doubles below 16K, up to `max_seq`.
        (512, 600, 1_024, 1_024),
        (700, 900, 1_024, 1_024),
        // Adds 16K up to 64K, then a quarter.
        (32_768, 32_769, 262_144, 49_152),
        (131_072, 131_073, 262_144, 163_840),
    ] {
        assert_eq!(next_kv_capacity(cur, tokens, max_seq), want, "{cur} to {tokens}");
    }
}

#[test]
fn planned_bytes_for_capacity_match_growth_for_every_kv_format() -> Result<()> {
    let ctx = MetalContext::new()?;
    let linear =
        |format| LayerStatePlan::LinearKv { kv_heads: 2, head_dim: 64, format };
    let plans = [
        linear(KvFormat::Bf16),
        linear(KvFormat::Q8),
        linear(KvFormat::Q4),
        linear(KvFormat::Nvfp4),
        LayerStatePlan::RowMajorKv { k_dim: 8, v_dim: 16, dtype: DType::F16 },
        LayerStatePlan::RowMajorRingKv {
            kv_dim: 16,
            dtype: DType::F16,
            window: 4,
            ring_slots: 8,
        },
        LayerStatePlan::SharedKv { source_layer: 4 },
        LayerStatePlan::AuxTensor { elems: 8, dtype: DType::F32, snapshot: true },
    ];
    let mut state = UnifiedState::new(&ctx, &plans, 4, 64, false)?;
    let planned = state.planned_bytes_for_capacity(8);
    // 32 rows (8 positions, 2 heads, K and V) of 128, 68, 40 and 36 bytes,
    // 8 of 48, then the ring and the auxiliary tensor as they are.
    assert_eq!(planned, 32 * (128 + 68 + 40 + 36) + 8 * 48 + 512 + 32);
    state.ensure_capacity(&ctx, 8)?;
    assert_eq!(state.capacity(), 8);
    assert_eq!(state.bytes(), planned);
    Ok(())
}

/// A head-major cache starts head `h` at row `h * rows`, so a layer that grew
/// before a later one failed to allocate has a longer stride than `capacity()`.
/// A session that goes on from there must read and write the same rows as one
/// whose growth never failed.
#[test]
fn linear_kv_session_continues_after_growth_failed_partway() -> Result<()> {
    const HEADS: usize = 2;
    const DIM: usize = 32;

    fn linear_kv(state: &UnifiedState) -> (&KvCache, &KvCache) {
        match state.resolve_slot(0) {
            LayerStateSlot::LinearKv { k, v, .. } => (k, v),
            _ => unreachable!("slot 0 is LinearKv"),
        }
    }

    /// Writes the K and V rows of the next `rows` positions, as a pass does.
    fn feed(ctx: &MetalContext, state: &mut UnifiedState, rows: usize) -> Result<()> {
        let pos = state.pos();
        let values = |salt: usize| -> Vec<f32> {
            (pos * HEADS * DIM..(pos + rows) * HEADS * DIM)
                .map(|i| ((i * 37 + salt) % 101) as f32 / 50.0 - 1.0)
                .collect()
        };
        let shape = [rows, HEADS, DIM];
        let k_rows = Tensor::from_f32_as_bf16(ctx, &values(3), &shape)?;
        let v_rows = Tensor::from_f32_as_bf16(ctx, &values(58), &shape)?;
        let (k, v) = linear_kv(state);
        let pass = ctx.begin()?;
        attention::scatter_kv(ctx, &pass, k, &k_rows, pos)?;
        attention::scatter_kv(ctx, &pass, v, &v_rows, pos)?;
        pass.commit_wait()?;
        state.advance(rows);
        Ok(())
    }

    /// The persisted prefix, and attention over it.
    fn observe(ctx: &MetalContext, state: &UnifiedState) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut prefix = Vec::new();
        state.write_prefix(state.pos(), &mut prefix)?;
        let nq = 2 * HEADS;
        let q: Vec<f32> =
            (0..nq * DIM).map(|i| ((i * 29 + 7) % 97) as f32 / 48.0 - 1.0).collect();
        let q = Tensor::from_f32_as_bf16(ctx, &q, &[nq, DIM])?;
        let out = Tensor::zeros(ctx, &[nq, DIM], DType::BF16)?;
        let (k, v) = linear_kv(state);
        let pass = ctx.begin()?;
        attention::sdpa_decode(ctx, &pass, &q, k, v, &out, state.pos(), 0.2, None)?;
        pass.commit_wait()?;
        Ok((prefix, out.raw_bytes().to_vec()))
    }

    let ctx = MetalContext::new()?;
    let plans = [
        LayerStatePlan::LinearKv {
            kv_heads: HEADS,
            head_dim: DIM,
            format: KvFormat::Bf16,
        },
        // 4 MiB a K row: 262,144 rows are 1 TiB, more than any device's heap,
        // so the driver refuses the buffer without touching memory.
        LayerStatePlan::RowMajorKv { k_dim: 1 << 22, v_dim: 4, dtype: DType::I8 },
    ];
    let mut clean = UnifiedState::new(&ctx, &plans, 4, 262_144, false)?;
    let mut failed = UnifiedState::new(&ctx, &plans, 4, 262_144, false)?;
    for state in [&mut clean, &mut failed] {
        feed(&ctx, state, 3)?;
    }

    failed
        .ensure_capacity(&ctx, 262_144)
        .expect_err("a 1 TiB buffer cannot be allocated");
    assert_eq!(failed.capacity(), 4);
    let (k, v) = linear_kv(&failed);
    assert_eq!(k.values.shape(), &[HEADS, 262_144, DIM]);
    assert_eq!(v.values.shape(), &[HEADS, 262_144, DIM]);
    assert!(observe(&ctx, &failed)? == observe(&ctx, &clean)?, "after the failure");

    // One more position fits the old capacity.
    for state in [&mut clean, &mut failed] {
        feed(&ctx, state, 1)?;
    }
    assert!(observe(&ctx, &failed)? == observe(&ctx, &clean)?, "at the old capacity");

    // A smaller growth succeeds and leaves the layers at different capacities.
    for state in [&mut clean, &mut failed] {
        state.ensure_capacity(&ctx, 6)?;
        assert_eq!(state.capacity(), 8);
        feed(&ctx, state, 2)?;
    }
    assert_eq!(linear_kv(&clean).0.values.shape(), &[HEADS, 8, DIM]);
    assert_eq!(linear_kv(&failed).0.values.shape(), &[HEADS, 262_144, DIM]);
    let want = observe(&ctx, &clean)?;
    assert!(observe(&ctx, &failed)? == want, "after the retry");

    // A fork copies between the two strides.
    let mut fork = UnifiedState::new(&ctx, &plans, 4, 262_144, false)?;
    fork.copy_prefix_from(&ctx, &failed, 6)?;
    fork.advance(6);
    assert!(observe(&ctx, &fork)? == want, "after a fork");
    Ok(())
}

/// Whatever happened to the drafter section of a Glimmer session on disk, the
/// target's own state comes back, and the drafter starts without context.
#[test]
fn glimmer_resumes_from_disk_with_or_without_its_drafter() -> Result<()> {
    use crate::dflash2::{DFlash2Config, DFlash2State};
    use crate::graph_ir::glimmer_exec::GlimmerGraphSnapshot;

    let ctx = MetalContext::new()?;
    let cfg = DFlash2Config::disk_test();
    let slots = cfg.ring_slots + 24;
    let plans = [LayerStatePlan::RowMajorRingKv {
        kv_dim: 8,
        dtype: DType::F16,
        window: 4,
        ring_slots: 8,
    }];
    let core = || UnifiedState::new(&ctx, &plans, 16, 64, false);
    let pos = 11;
    let written = |layout: Result<Vec<Segment>>| -> Result<Vec<u8>> {
        let mut out = Vec::new();
        // SAFETY: the states outlive the call and the GPU is idle on them.
        unsafe { crate::engine::write_layout(&layout?, &mut out, None) }?;
        Ok(out)
    };

    let saved_core = core()?;
    let LayerStateSlot::RowMajorRingKv { k, v, .. } = &saved_core.slots()[0] else {
        unreachable!()
    };
    for (t, seed) in [(k, 1), (v, 2)] {
        let rows: Vec<u8> = (0..t.byte_len()).map(|i| (i * 5 + seed) as u8).collect();
        t.write_bytes(&rows)?;
    }
    let draft = DFlash2State::disk_test(&ctx, &cfg)?;
    let mut saved = GlimmerGraphState::from_parts(saved_core, Some(draft));
    saved.advance(pos);
    let file = written(saved.live_layout())?;
    assert_eq!(file, written(saved.snapshot(&ctx)?.layout())?);
    let target = written(saved.core.live_layout())?;
    assert!(file.starts_with(&target) && file.len() > target.len());
    let context = saved.draft().expect("drafter").context_rows(pos);

    let mut damaged = file.clone();
    *damaged.last_mut().expect("rows") ^= 1;
    let truncated = &file[..file.len() - 1];
    for (what, bytes, drafts) in [
        ("whole", &file[..], true),
        ("damaged", &damaged, false),
        ("truncated", truncated, false),
        ("written without a drafter", &target, false),
    ] {
        let mut r = bytes;
        let snapshot =
            GlimmerGraphSnapshot::read(&ctx, &plans, 64, Some((&cfg, slots)), &mut r)?;
        assert_eq!(snapshot.pos(), pos, "{what}");
        // A recycled state, with the context of another session.
        let draft = DFlash2State::disk_test(&ctx, &cfg)?;
        let mut state = GlimmerGraphState::from_parts(core()?, Some(draft));
        state.restore(&ctx, &snapshot)?;
        assert_eq!(written(state.core.live_layout())?, target, "{what}");
        let rows = state.draft().expect("drafter").context_rows(pos);
        if drafts {
            assert_eq!(rows, context, "{what}");
        } else {
            assert!(rows.iter().flatten().all(|&b| b == 0), "{what}: stale context");
        }
    }

    // The same file in a load without a drafter.
    let snapshot = GlimmerGraphSnapshot::read(&ctx, &plans, 64, None, &mut &file[..])?;
    let mut state = GlimmerGraphState::from_core(core()?);
    state.restore(&ctx, &snapshot)?;
    assert_eq!(written(state.live_layout())?, target);
    // Damage to the target's own state stays an error.
    let cut = &file[..target.len() - 1];
    for draft in [None, Some((&cfg, slots))] {
        assert!(
            GlimmerGraphSnapshot::read(&ctx, &plans, 64, draft, &mut &cut[..]).is_err()
        );
    }
    Ok(())
}
