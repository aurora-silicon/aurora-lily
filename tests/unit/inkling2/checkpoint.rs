//! A small loop reuses physical weights but has distinct cache slots per visit.
use super::*;
use crate::engine::checkpoint::tests::{pattern, round_trip};
use crate::gguf::Value;
use crate::inkling2::config::{ARCH_LOOP, Config, tests::base_meta};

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
    let path = std::env::var("LILY_INKLING2_GGUF")?;
    crate::instance::acquire()?;
    let ctx = MetalContext::new()?;
    let model = <Inkling2Model as LanguageModel>::load(
        &ctx,
        path.as_ref(),
        &LoadOptions::default(),
    )?;
    let slots = model.cfg.window + crate::inkling2::model::ATTN_ROWS;
    rows::tests::compare(&ctx, &model, [slots - 65, 0, 0, 0], |sc| &sc.sampler)
}
