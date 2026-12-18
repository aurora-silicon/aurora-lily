//! Check the GPU continuation decision, including stale slots after a stop.
use crate::engine::{Prefill, Speculation};
use super::*;

#[test]
fn nano_draft_gate_stops_at_first_miss() {
    assert_eq!(executed(&[]), 1);
    assert_eq!(executed(&[0.49, 1.0]), 1);
    assert_eq!(executed(&[f32::NAN, 1.0]), 1);
    assert_eq!(executed(&[0.5, 0.79]), 2);
    assert_eq!(executed(&[0.5, 0.8]), 3);
}

#[test]
#[ignore = "requires resident LILY_MISTRAL5_DIR"]
fn nano_conditional_drafts_match_full_chain() -> Result<()> {
    let ctx = MetalContext::new()?;
    let dir = std::env::var("LILY_MISTRAL5_DIR")?;
    let mut model = Nano::load(
        &ctx,
        Path::new(&dir),
        &LoadOptions { mtp_drafts: 3, ..Default::default() },
    )?;
    assert_eq!(model.max_drafts(), 3);
    let mut state = model.new_state(&ctx, 2060)?;
    let mut s = model.new_scratch_with_capacity(&ctx, 2060)?;
    let prompt: Vec<u32> = (0..2060).map(|i| (i * 137 + 1) % 32000).collect();
    let greedy = SamplingParams::greedy();
    let sampled = SamplingParams { temperature: 0.8, top_k: 32, seed: 42, ..greedy };
    for pos in [16, 2048, 2051] {
        let from = state.pos;
        model.prefill(&ctx, &mut state, &mut s, &prompt[from..pos], None)?;
        for params in [&greedy, &sampled] {
            for first in [1032, 42, 1048, 36] {
                // Exercise reused scratch and both sides of the indexer
                // boundary. Only the valid prefix of speculative KV survives.
                model.draft_gate = false;
                let full = model.propose(&ctx, &mut state, &s, first, 3, params, 1)?;
                assert_eq!(full.len(), 3);
                let reference = state.kv[24..]
                    .iter()
                    .zip(KV_WIDTHS)
                    .map(|(kv, w)| {
                        Ok(kv.view((pos - 1) * w, &[3 * w])?.contents().to_vec())
                    })
                    .collect::<Result<Vec<_>>>()?;
                model.draft_gate = true;
                model.adaptive_gate = true;
                for cap in [3, 2, 1] {
                    let spec = s.spec.as_ref().unwrap();
                    spec.proposals
                        .write_bytes(bytemuck::cast_slice(&[u32::MAX; MAX_DRAFTS]))?;
                    let ids =
                        model.propose(&ctx, &mut state, &s, first, cap, params, 1)?;
                    assert!((1..=cap).contains(&ids.len()));
                    let confidence = spec.confidence.view(1, &[cap])?.to_f32()?;
                    let ran = executed(&confidence[..cap - 1]);
                    let written = spec.proposals.to_u32()?;
                    assert_eq!(written[..ran], full[..ran]);
                    assert!(written[ran..].iter().all(|&id| id == u32::MAX));
                    assert_eq!(ids, full[..gated_len(&confidence[1..ran])]);
                    for ((kv, w), saved) in
                        state.kv[24..].iter().zip(KV_WIDTHS).zip(&reference)
                    {
                        let valid = kv.view((pos - 1) * w, &[ids.len() * w])?;
                        assert!(valid.contents() == &saved[..valid.byte_len()]);
                    }
                }
            }
        }
    }
    Ok(())
}
