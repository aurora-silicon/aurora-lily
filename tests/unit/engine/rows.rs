//! Compare independent sessions with the same graph running one request at a time.

use super::*;
use crate::engine::Draw;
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
