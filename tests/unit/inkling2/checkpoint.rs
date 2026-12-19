//! A small loop reuses physical weights but has distinct cache slots per visit.
use super::*;
use crate::engine::checkpoint::tests::{pattern, round_trip};
use crate::gguf::Value;
use crate::inkling2::config::{ARCH_LOOP, Config, tests::base_meta};

/// Exercise the same lock as standalone loads without touching the real
/// instance file or needing a checkpoint on disk.
#[test]
fn instance_lock_precedes_native_and_gguf_weight_loading() -> Result<()> {
    use crate::instance::{EXIT_ALREADY_RUNNING, InstanceLock, exit_status};
    let ctx = MetalContext::new()?;
    let dir =
        std::env::temp_dir().join(format!("lily-inkling-lock-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let file = dir.join("instance.lock");
    let gguf = dir.join("missing.gguf");
    let held = InstanceLock::acquire_at(&file)?;
    for (path, stream) in [(&dir, false), (&gguf, false), (&gguf, true)] {
        let err = Inkling2Model::load_locked(&ctx, path, stream, || {
            InstanceLock::acquire_at(&file).map(drop)
        })
        .err()
        .expect("concurrent loads must fail");
        assert_eq!(exit_status(&err), EXIT_ALREADY_RUNNING, "{err:#}");
    }
    drop(held);
    std::fs::remove_file(file)?;
    std::fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn disk_snapshot_keeps_each_visit_and_short_convolution() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut m = base_meta(ARCH_LOOP, 24);
    for (name, v) in [("start", 6), ("end", 18), ("count", 3), ("gate_rank", 64)] {
        m.insert(format!("{ARCH_LOOP}.loop.{name}"), Value::U32(v));
    }
    m.insert(format!("{ARCH_LOOP}.loop.varying"), Value::Bool(false));
    let mut cfg = Config::from_metadata(&m)?;
    cfg.window = 16;
    cfg.head_dim = 8;
    let mut st = Inkling2State::base(&ctx, &cfg, 300, 1024)?;
    let mut dst = Inkling2State::base(&ctx, &cfg, 64, 1024)?;
    for (i, s) in st.slots.iter().enumerate() {
        for (j, t) in [&s.k, &s.v, &s.k_hist, &s.v_hist, &s.attn_hist, &s.ffn_hist]
            .into_iter()
            .enumerate()
        {
            pattern(t, i * 6 + j)?;
        }
    }
    // Reconstruct the previous disk format one row at a time, independently
    // of the packed copy iterator. Include both sides of each wrap.
    let slots = cfg.window + crate::inkling2::model::ATTN_ROWS;
    for pos in [0, 7, 16, 17, slots - 1, slots, slots + 1, 280] {
        st.pos = pos;
        let mut expected = (pos as u64).to_le_bytes().to_vec();
        for s in st.slots.iter().filter(|s| s.swa) {
            for t in [&s.k, &s.v] {
                let stride = t.byte_len() / slots;
                for i in pos.saturating_sub(cfg.window)..pos {
                    let start = (i % slots) * stride;
                    expected.extend_from_slice(&t.contents()[start..start + stride]);
                }
            }
        }
        for s in &st.slots {
            for t in [&s.k_hist, &s.v_hist, &s.attn_hist, &s.ffn_hist] {
                expected.extend_from_slice(t.contents());
            }
        }
        let snap = st.snapshot(&ctx)?;
        assert_eq!(snap.bytes(), expected.len() - 8);
        assert_eq!(
            snap.bytes(),
            crate::inkling2::model::snapshot_bytes_for_cfg(&cfg, pos)
        );
        let mut actual = Vec::new();
        snap.write_to(&mut actual)?;
        assert!(actual == expected, "snapshot mismatch at {pos}");
        if pos > 0 {
            round_trip(&ctx, &st, &mut dst, |r| read_recurrent(&cfg, &ctx, r))?;
        }
        // A restore must neither rely on zero padding nor touch the first
        // unwritten row. It may still contain a previous session's data.
        let k = &dst.slots.iter().find(|s| s.swa).expect("local layer").k;
        pattern(k, 991)?;
        let start = pos % slots * (k.byte_len() / slots);
        let untouched = k.contents()[start];
        dst.restore(&ctx, &snap)?;
        let k = &dst.slots.iter().find(|s| s.swa).expect("local layer").k;
        assert_eq!(k.contents()[start], untouched);
        actual.clear();
        dst.snapshot(&ctx)?.write_to(&mut actual)?;
        assert!(actual == expected, "restore mismatch at {pos}");
    }
    Ok(())
}

#[test]
#[ignore = "requires LILY_INKLING2_GGUF"]
fn inkling2_batch_matches_serial() -> Result<()> {
    check_batch(false)
}

/// Fill every KV row before crossing the local window and the physical
/// ring boundary. A stale but nonzero key can change a logit even when
/// the same test with a zero-filled prefix chooses the correct token.
#[test]
#[ignore = "requires LILY_INKLING2_GGUF and several long prefills"]
fn inkling2_batch_wraps_with_prefilled_history() -> Result<()> {
    check_batch(true)
}

fn check_batch(full_history: bool) -> Result<()> {
    let path = std::env::var("LILY_INKLING2_GGUF")?;
    crate::instance::acquire()?;
    let ctx = MetalContext::new()?;
    let model = <Inkling2Model as LanguageModel>::load(
        &ctx,
        path.as_ref(),
        &LoadOptions::default(),
    )?;
    let slots = model.cfg.window + crate::inkling2::model::ATTN_ROWS;
    if full_history {
        rows::tests::compare_prompts(
            &ctx,
            &model,
            [0; 4],
            [slots - 2, model.cfg.window - 1, 95, slots + 257],
            |sc| &sc.sampler,
        )
    } else {
        rows::tests::compare(&ctx, &model, [slots - 65, 0, 0, 0], |sc| &sc.sampler)
    }
}
