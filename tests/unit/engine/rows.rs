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
    compare_streams(ctx, model, offsets, lengths, sampler, None)
}

/// Collect the assistant's live cache bytes only after all queued work
/// completes. Proposal IDs alone can mask a stale cache on easy prompts.
pub(crate) fn compare_assisted<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    offsets: [usize; 4],
    lengths: [usize; 4],
    sampler: impl Fn(&M::Scratch) -> &SamplerScratch,
    auxiliary: impl Fn(&M::State) -> Vec<u8>,
) -> Result<()>
where
    M::Scratch: BatchScratch,
{
    assert!(model.supports_speculation_turns() && model.max_drafts() > 0);
    compare_streams(ctx, model, offsets, lengths, sampler, Some(&auxiliary))
}

type Auxiliary<'a, S> = &'a dyn Fn(&S) -> Vec<u8>;

fn compare_streams<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    offsets: [usize; 4],
    lengths: [usize; 4],
    sampler: impl Fn(&M::Scratch) -> &SamplerScratch,
    auxiliary: Option<Auxiliary<'_, M::State>>,
) -> Result<()>
where
    M::Scratch: BatchScratch,
{
    assert_eq!(model.max_batch_rows(), 4);
    let capacity: [usize; 4] = std::array::from_fn(|i| offsets[i] + lengths[i] + 16);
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
    let solo = |sc: &mut M::Scratch,
                state: &mut M::State,
                token: u32,
                draw: Draw<'_>|
     -> Result<_> {
        if auxiliary.is_some() {
            // A one-row verifier catches up both heads on hybrid loads.
            // Ordinary non-speculative decode can invalidate the MTP head.
            let (draws, pending) =
                model.verify(ctx, state, sc, token, &[], draw.params, draw.step, 0)?;
            model.finish_speculation(ctx, state, sc, 0, false, pending)?;
            return Ok(draws[0]);
        }
        sc.next_token().view(0, &[1])?.write_bytes(&token.to_ne_bytes())?;
        crate::engine::submit_decode(model, ctx, state, sc, 0, token, draw)?.wait()?;
        Ok(sc.next_token().to_u32()?[1])
    };
    let bits = |sc: &M::Scratch| -> Result<Vec<u8>> {
        if auxiliary.is_some() {
            return Ok(sc
                .buffers()
                .logits
                .view(0, &[model.vocab_size()])?
                .raw_bytes()
                .to_vec());
        }
        Ok(sc.logits().raw_bytes().to_vec())
    };
    let depth = model.max_drafts().min(3);
    let mut resumed = Vec::new();
    let mut serial = Vec::new();
    for (id, params) in params.iter().enumerate() {
        let (_, mut state, mut token, _) = start(id, &mut sc)?;
        let mut expected = Vec::new();
        for step in 1..=8 {
            token = solo(&mut sc, &mut state, token, Draw { params, step })?;
            if step == 1 {
                let logits = bytemuck::pod_collect_to_vec::<u8, f32>(&bits(&sc)?);
                assert!(logits.iter().all(|x| x.is_finite()));
                assert!(logits.iter().any(|x| *x != logits[0]), "flat test logits");
            }
            expected.push((token, bits(&sc)?, sampler(&sc).counts()?));
        }
        if let Some(cache) = auxiliary {
            let live = cache(&state);
            assert!(!live.is_empty());
            let proposals = model
                .draft_initial(ctx, &mut state, &mut sc, token, depth, params, 9)?;
            assert!(!proposals.is_empty());
            let (draws, pending) = model
                .verify(ctx, &mut state, &mut sc, token, &proposals, params, 9, 0)?;
            model.finish_speculation(ctx, &mut state, &mut sc, 0, false, pending)?;
            resumed.push((live, proposals, draws, sampler(&sc).counts()?));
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
    let next = solo(&mut sc, &mut state, token, Draw { params: &params[id], step })?;
    assert_eq!(next, serial[id][step - 1].0);
    assert!(bits(&sc)? == serial[id][step - 1].1);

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
    let steps = if auxiliary.is_some() { 8 } else { 4 };
    for step in 1..=steps {
        for row in &mut rows {
            row.token = u32::MAX;
            row.draw.step = step + 1;
        }
        let next = if step < steps {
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
        assert_eq!(row.state.pos(), offsets[id] + lengths[id] + steps);
        let (_, bits, counts) = &serial[id][steps - 1];
        let vocab = model.vocab_size();
        let logits = sc.buffers().logits.view(r * vocab, &[vocab])?;
        assert!(logits.raw_bytes() == bits, "queued logits at slot {id}");
        assert!(
            sc.sampler_at(id).unwrap().counts()? == *counts,
            "queued penalties at slot {id}"
        );
    }
    if let Some(cache) = auxiliary {
        // Propose for every slot before verifying any of them, forcing
        // proposal distributions to survive other requests using scratch.
        for row in &mut rows {
            let id = row.slot;
            assert!(cache(row.state) == resumed[id].0, "assistant cache at slot {id}");
            model.move_sampler_counts(ctx, &mut sc, Batch(id), Engine)?;
            let proposals = model.draft_initial(
                ctx,
                row.state,
                &mut sc,
                row.token,
                depth,
                &params[id],
                9,
            )?;
            assert_eq!(proposals, resumed[id].1, "resumed proposals at slot {id}");
            model.move_sampler_counts(ctx, &mut sc, Engine, Batch(id))?;
        }
        for row in rows.iter_mut().rev() {
            let id = row.slot;
            model.move_sampler_counts(ctx, &mut sc, Batch(id), Engine)?;
            let (draws, pending) = model.verify(
                ctx,
                row.state,
                &mut sc,
                row.token,
                &resumed[id].1,
                &params[id],
                9,
                0,
            )?;
            model.finish_speculation(ctx, row.state, &mut sc, 0, false, pending)?;
            assert_eq!(draws, resumed[id].2, "resumed draws at slot {id}");
            assert!(
                sampler(&sc).counts()? == resumed[id].3,
                "resumed penalties at slot {id}"
            );
            model.move_sampler_counts(ctx, &mut sc, Engine, Batch(id))?;
        }
    }
    Ok(())
}

/// Replay independent requests through a single target pass. Force a miss
/// in one slot, a full hit in the other and an early stop mid-block. The
/// next ordinary decode checks state that the speculative pass left behind.
pub(crate) fn compare_blocks<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    sampler: impl Fn(&M::Scratch) -> &SamplerScratch,
) -> Result<()>
where
    M::Scratch: BatchScratch,
{
    let mut sc = model.new_scratch_with_capacity(ctx, 384)?;
    let width = model.max_verify_batch_rows(&sc);
    assert!(width >= 4);
    let depth = (width / 2 - 1).min(model.max_verify_block_drafts()).min(3);
    assert!(depth > 0);
    check_runs(
        ctx,
        model,
        sampler,
        &mut sc,
        &[
            ([depth, depth], [1, depth + 1]),
            ([0, depth], [1, depth]),
            ([depth, 1], [depth + 1, 1]),
        ],
    )
}

/// Fill all eight activation rows after the same slot reservation the
/// server uses. Also test offsets that shift when a request has no guess.
pub(crate) fn compare_four_blocks<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    sampler: impl Fn(&M::Scratch) -> &SamplerScratch,
) -> Result<()>
where
    M::Scratch: BatchScratch,
{
    let mut sc = model.new_scratch_with_capacity(ctx, 384)?;
    model.resize_session_slots(ctx, &mut sc, 4)?;
    assert!(model.max_verify_batch_rows(&sc) >= 8);
    check_runs(
        ctx,
        model,
        sampler,
        &mut sc,
        &[([1, 1, 1, 1], [1, 2, 2, 1]), ([1, 0, 1, 1], [2, 1, 1, 2])],
    )
}

fn check_runs<M: LanguageModel, const N: usize>(
    ctx: &MetalContext,
    model: &M,
    sampler: impl Fn(&M::Scratch) -> &SamplerScratch,
    sc: &mut M::Scratch,
    cases: &[([usize; N], [usize; N])],
) -> Result<()>
where
    M::Scratch: BatchScratch,
{
    let depth = *cases.iter().flat_map(|(lens, _)| lens).max().unwrap();
    let params: [_; N] = std::array::from_fn(|i| SamplingParams {
        temperature: if i % 2 == 0 { 0.0 } else { 0.7 },
        seed: 42,
        top_k: 12,
        presence_penalty: 0.25,
        frequency_penalty: 0.5,
        ..SamplingParams::greedy()
    });
    let start = |sc: &mut M::Scratch, i: usize| -> Result<_> {
        sc.begin_request();
        let mut state = model.new_state(ctx, 384)?;
        let prompt: Vec<_> = (0..23 + 19 * i).map(|j| 1000 + (j % 13) as u32).collect();
        let draw = Draw { params: &params[i], step: 0 };
        crate::engine::Prefill::prefill(
            model,
            ctx,
            &mut state,
            sc,
            &prompt,
            Some(draw),
        )?;
        let pending = sc.next_token().to_u32()?[0];
        model.move_sampler_counts(ctx, sc, Engine, Batch(N - 1 - i))?;
        Ok((state, pending))
    };
    let mut expected = Vec::new();
    for (i, param) in params.iter().enumerate() {
        let (mut state, mut token) = start(sc, i)?;
        let mut steps = Vec::new();
        for step in 1..=depth + 2 {
            token = model.decode_rows(
                ctx,
                sc,
                &mut [BatchRow {
                    state: &mut state,
                    token,
                    slot: N - 1 - i,
                    draw: Draw { params: param, step },
                }],
            )?[0];
            let vocab = model.vocab_size();
            steps.push((
                token,
                sc.buffers().logits.view(0, &[vocab])?.raw_bytes().to_vec(),
                sc.sampler_at(N - 1 - i).unwrap().counts()?,
            ));
        }
        expected.push(steps);
    }
    for &(lens, keep) in cases {
        let mut states = (0..N).map(|i| start(sc, i)).collect::<Result<Vec<_>>>()?;
        let drafts: [Vec<u32>; N] = std::array::from_fn(|i| {
            let mut d: Vec<_> = expected[i][..lens[i]].iter().map(|e| e.0).collect();
            if keep[i] <= lens[i] && lens[0] > 0 {
                let id = &mut d[keep[i] - 1];
                *id = (*id + 1) % model.vocab_size() as u32;
            }
            d
        });
        let mut blocks: Vec<_> = states
            .iter_mut()
            .enumerate()
            .map(|(i, (state, token))| VerifyBlock {
                row: BatchRow {
                    state,
                    token: *token,
                    slot: N - 1 - i,
                    draw: Draw { params: &params[i], step: 1 },
                },
                drafts: &drafts[i],
            })
            .collect();
        blocks[1].row.slot = N - 1;
        assert!(model.verify_batch(ctx, sc, &mut blocks).is_err());
        blocks[1].row.slot = N - 2;
        let draws = model.verify_batch(ctx, sc, &mut blocks)?;
        assert_eq!(draws.len(), N + lens.iter().sum::<usize>());
        let mut offset = 0;
        for (i, b) in blocks.iter_mut().enumerate() {
            let end = offset + 1 + lens[i];
            let pos = b.row.state.pos();
            let group = &draws[offset..end];
            for (r, &token) in group[..keep[i]].iter().enumerate() {
                assert_eq!(token, expected[i][r].0, "block {i} draw {r}");
            }
            model.finish_verify_block(ctx, sc, b, offset, group, keep[i])?;
            assert_eq!(b.row.state.pos(), pos + keep[i]);
            assert!(
                sc.sampler_at(N - 1 - i).unwrap().counts()?
                    == expected[i][keep[i] - 1].2
            );
            b.row.token = group[keep[i] - 1];
            b.row.draw.step += keep[i];
            offset = end;
        }
        let mut rows: Vec<_> = blocks.into_iter().map(|b| b.row).collect();
        let next = model.decode_rows(ctx, sc, &mut rows)?;
        for (i, row) in rows.iter().enumerate() {
            let (token, bits, counts) = &expected[i][keep[i]];
            assert_eq!(next[i], *token, "resumed block {i}");
            let vocab = model.vocab_size();
            assert!(
                sc.buffers().logits.view(i * vocab, &[vocab])?.raw_bytes() == bits,
                "block {i} state after retaining {} of {} rows",
                keep[i],
                lens[i] + 1
            );
            model.move_sampler_counts(ctx, sc, Batch(row.slot), Engine)?;
            assert!(sampler(sc).counts()? == *counts);
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn packed_greedy_rows_fall_back_for_mixed_requests() -> Result<()> {
    let ctx = MetalContext::new()?;
    let vocab = 1025;
    let slots = [SamplerScratch::new(&ctx, vocab)?, SamplerScratch::new(&ctx, vocab)?];
    let greedy = SamplingParams::greedy();
    let penalized = SamplingParams { presence_penalty: 2.0, ..greedy };
    let sampled = SamplingParams { temperature: 1.0, top_k: 16, ..greedy };
    let at = |slot| slots.get(slot);
    let select = |other| greedy_scratch([(1, &greedy), (0, other)].into_iter(), at);
    assert!(select(&greedy).is_some());
    assert!(select(&penalized).is_none());
    assert!(select(&sampled).is_none());
    let tiny = SamplerScratch::new(&ctx, 7)?;
    assert!(
        greedy_scratch([(1, &greedy), (0, &greedy)].into_iter(), |slot| if slot == 0 {
            Some(&tiny)
        } else {
            at(slot)
        })
        .is_none()
    );

    let mut values = vec![0.0; 2 * vocab];
    values[4] = 3.0;
    values[vocab + 8] = 4.0;
    values[vocab + 9] = 3.0;
    let logits = Tensor::from_f32(&ctx, &values, &[2, vocab])?;
    let draws = Tensor::zeros(&ctx, &[2], crate::tensor::DType::U32)?;
    let mut a = ();
    let mut b = ();
    // Only the penalized draws advance counts. An intervening greedy batch
    // must not erase them, even with the slot order reversed.
    for (params, expected) in [(&penalized, 8), (&greedy, 8), (&penalized, 9)] {
        let rows = [
            BatchRow {
                state: &mut a,
                token: 0,
                draw: Draw { params: &greedy, step: 0 },
                slot: 1,
            },
            BatchRow {
                state: &mut b,
                token: 0,
                draw: Draw { params, step: 0 },
                slot: 0,
            },
        ];
        let pass = ctx.begin()?;
        assert!(!tiny.try_argmax_rows(&ctx, &pass, &logits, &draws, 2)?);
        sample(&ctx, &pass, &rows, &logits, &draws, at)?;
        pass.commit_wait()?;
        assert_eq!(draws.to_u32()?, [4, expected]);
    }
    assert_eq!(&slots[0].counts()?[8..10], &[1, 1]);
    assert!(slots[1].counts()?.iter().all(|&n| n == 0));
    Ok(())
}
