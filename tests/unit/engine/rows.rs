//! Compare independent sessions with the same graph running one request at a time.

use super::*;
use crate::engine::{
    CountsSlot::{Batch, Engine},
    DecodeStateApi, Draw, ScratchApi,
};
use crate::kernels::sample::SamplingParams;

#[test]
fn only_consecutive_tokens_share_a_run() {
    let params = SamplingParams::greedy();
    let mut owners = [9, 2, 5];
    let sequence = Layout::Sequence { state: &owners[0], len: 3 };
    let describe = |layout: &Layout<'_, i32>| {
        layout.runs().map(|r| (r.offset, r.len, *r.state)).collect::<Vec<_>>()
    };
    assert_eq!(describe(&sequence), [(0, 3, 9)]);
    let chunks = |layout: &Layout<'_, i32>| {
        layout
            .chunks(2)
            .map(|(r, within)| (r.offset, r.len, within))
            .collect::<Vec<_>>()
    };
    assert_eq!(chunks(&sequence), [(0, 2, 0), (2, 1, 2)]);
    let rows: Vec<_> = owners
        .iter_mut()
        .zip([3, 0, 1])
        .map(|(state, slot)| BatchRow {
            state,
            token: 0,
            slot,
            draw: Draw { params: &params, step: 1 },
        })
        .collect();
    let sessions = Layout::Sessions(&rows);
    assert_eq!(sessions.len(), 3);
    assert_eq!(chunks(&sessions), [(0, 1, 0), (1, 1, 0), (2, 1, 0)]);
    assert_eq!(describe(&sessions), [(0, 1, 9), (1, 1, 2), (2, 1, 5)]);
}

/// Compare every logit, sampler histogram and draw across admission,
/// compaction and a return to solo decode. Nonzero offsets represent
/// zero-filled history for testing ring wrap without a long prefill.
pub(crate) fn compare<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    offsets: [usize; 4],
    sampler: impl Fn(&M::Scratch) -> &SamplerScratch,
) -> Result<()>
where
    M::Scratch: BatchScratch,
{
    compare_prompts(ctx, model, offsets, [63, 131, 95, 254], sampler)
}

/// Prefill the complete history on models that allocate uninitialized KV
/// caches. Vary the lengths to exercise position-dependent kernel choices.
pub(crate) fn compare_prompts<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    offsets: [usize; 4],
    lengths: [usize; 4],
    sampler: impl Fn(&M::Scratch) -> &SamplerScratch,
) -> Result<()>
where
    M::Scratch: BatchScratch,
{
    assert_eq!(model.max_batch_rows(), 4);
    let capacity: [usize; 4] = std::array::from_fn(|i| offsets[i] + lengths[i] + 12);
    let mut sc =
        model.new_scratch_with_capacity(ctx, *capacity.iter().max().unwrap())?;
    let params = lengths.map(|len| SamplingParams {
        seed: len as u64,
        temperature: if len == 95 { 0.0 } else { 0.8 },
        top_k: 16,
        frequency_penalty: 0.5,
        presence_penalty: 0.25,
        ..SamplingParams::greedy()
    });
    let start = |id: usize, sc: &mut M::Scratch| -> Result<_> {
        let n = lengths[id];
        let mut state = model.new_state(ctx, capacity[id])?;
        state.advance(offsets[id]);
        sc.begin_request();
        let prompt: Vec<u32> = (0..n).map(|j| 1000 + ((j + id) % 23) as u32).collect();
        crate::engine::Prefill::prefill(
            model,
            ctx,
            &mut state,
            sc,
            &prompt,
            Some(Draw { params: &params[id], step: 0 }),
        )?;
        Ok((id, state, sc.next_token().to_u32()?[0], 1usize))
    };
    let solo = |sc: &M::Scratch,
                state: &mut M::State,
                token: u32,
                draw: Draw<'_>|
     -> Result<_> {
        sc.next_token().view(0, &[1])?.write_bytes(&token.to_ne_bytes())?;
        crate::engine::submit_decode(model, ctx, state, sc, 0, token, draw)?.wait()?;
        Ok(sc.next_token().to_u32()?[1])
    };
    let mut serial = Vec::new();
    for (id, params) in params.iter().enumerate() {
        let (_, mut state, mut token, _) = start(id, &mut sc)?;
        let mut expected = Vec::new();
        for step in 1..=8 {
            token = solo(&sc, &mut state, token, Draw { params, step })?;
            if step == 1 {
                let logits = sc.logits().to_f32()?;
                assert!(logits.iter().all(|x| x.is_finite()));
                assert!(logits.iter().any(|x| *x != logits[0]), "flat test logits");
            }
            expected.push((
                token,
                sc.logits().raw_bytes().to_vec(),
                sampler(&sc).counts()?,
            ));
        }
        serial.push(expected);
    }

    let mut active = Vec::new();
    for width in [1, 2, 4, 4, 3, 2, 1] {
        while active.len() < width {
            let id = [0, 3, 1, 2][active.len()];
            active.push(start(id, &mut sc)?);
            model.move_sampler_counts(ctx, &mut sc, Engine, Batch(id))?;
        }
        active.truncate(width);
        active.reverse();
        let mut rows: Vec<_> = active
            .iter_mut()
            .map(|(id, state, token, step)| BatchRow {
                state,
                token: *token,
                slot: *id,
                draw: Draw { params: &params[*id], step: *step },
            })
            .collect();
        if width == 2 {
            let slot = rows[1].slot;
            rows[1].slot = rows[0].slot;
            assert!(model.decode_rows(ctx, &mut sc, &mut rows).is_err());
            rows[1].slot = slot;
            let token = rows[1].token;
            rows[1].token = model.vocab_size() as u32;
            assert!(model.decode_rows(ctx, &mut sc, &mut rows).is_err());
            rows[1].token = token;
        }
        let draws = model.decode_rows(ctx, &mut sc, &mut rows)?;
        assert_eq!(draws.len(), width);
        for (r, (id, state, token, step)) in active.iter_mut().enumerate() {
            assert_eq!(state.pos(), offsets[*id] + lengths[*id] + *step);
            let (expected, bits, counts) = &serial[*id][*step - 1];
            assert!(
                sc.sampler_at(*id).unwrap().counts()? == *counts,
                "penalty counts at slot {id}, step {step}"
            );
            let vocab = model.vocab_size();
            let logits = sc.buffers().logits.view(r * vocab, &[vocab])?;
            assert!(
                logits.raw_bytes() == bits,
                "logits changed at width {width}, row {r}, step {step}"
            );
            assert_eq!(draws[r], *expected, "draw at slot {id}, step {step}");
            *token = draws[r];
            *step += 1;
        }
    }
    let (id, mut state, token, step) = active.pop().unwrap();
    model.move_sampler_counts(ctx, &mut sc, Batch(id), Engine)?;
    let next = solo(&sc, &mut state, token, Draw { params: &params[id], step })?;
    assert_eq!(next, serial[id][step - 1].0);
    assert!(sc.logits().raw_bytes() == serial[id][step - 1].1);

    // Keep the host ids deliberately invalid until the previous pass has
    // completed. Only the GPU knows the inputs to each successor. Crossing
    // the sparse or ring boundary in this chain also checks the positions
    // used when a graph is encoded ahead.
    drop(state);
    assert!(model.supports_rows_parking());
    let mut streams = Vec::new();
    for id in [3, 0, 2, 1] {
        streams.push(start(id, &mut sc)?);
        model.move_sampler_counts(ctx, &mut sc, Engine, Batch(id))?;
    }
    let mut rows: Vec<_> = streams
        .iter_mut()
        .map(|(id, state, token, _)| BatchRow {
            state,
            slot: *id,
            token: *token,
            draw: Draw { params: &params[*id], step: 1 },
        })
        .collect();
    let mut current = model.commit_rows(ctx, &mut sc, &mut rows, true)?;
    rows.swap(0, 1);
    assert!(model.park_rows(ctx, &sc, &mut rows, &current, true).is_err());
    rows.swap(0, 1);
    for step in 1..=4 {
        for row in &mut rows {
            row.token = u32::MAX;
            row.draw.step = step + 1;
        }
        let next = if step < 4 {
            Some(model.park_rows(ctx, &sc, &mut rows, &current, true)?)
        } else {
            None
        };
        let (draws, timing) = model.finish_rows(&sc, current)?;
        assert_eq!(timing.unwrap().parked_staging.is_some(), step > 1);
        assert_eq!(draws.len(), rows.len());
        for (r, row) in rows.iter_mut().enumerate() {
            assert_eq!(draws[r], serial[row.slot][step - 1].0, "queued step {step}");
            row.token = draws[r];
        }
        let Some(mut next) = next else { break };
        assert!(next.is_parked());
        assert!(model.park_rows(ctx, &sc, &mut rows, &next, false).is_err());
        model.release_rows(&sc, &mut next, &mut rows)?;
        assert!(!next.is_parked());
        assert!(model.release_rows(&sc, &mut next, &mut rows).is_err());
        current = next;
    }
    // Only the final logits and counts are readable once the queue drains.
    for (r, row) in rows.iter().enumerate() {
        let id = row.slot;
        assert_eq!(row.state.pos(), offsets[id] + lengths[id] + 4);
        let (_, bits, counts) = &serial[id][3];
        let vocab = model.vocab_size();
        let logits = sc.buffers().logits.view(r * vocab, &[vocab])?;
        assert!(logits.raw_bytes() == bits, "queued logits at slot {id}");
        assert!(
            sc.sampler_at(id).unwrap().counts()? == *counts,
            "queued penalties at slot {id}"
        );
    }
    Ok(())
}
