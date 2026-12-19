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
    for pos in [7, 280] {
        st.pos = pos;
        round_trip(&ctx, &st, &mut dst, |r| read_recurrent(&cfg, &ctx, r))?;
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
