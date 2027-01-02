use super::*;

#[test]
fn draft_budget_reserves_the_pending_draw_and_rechecks_after_acceptance() {
    let budget = DraftBudget { max_tokens: 12, greedy: true, can_trim: true };
    // Each case starts after the prefill or a resume. A full miss still
    // emits one draw before the queued proposals can be used.
    for (generated, current, queued) in
        [(1, 7, 7), (4, 7, 6), (8, 3, 2), (9, 2, 1), (10, 1, 0), (11, 0, 0), (12, 0, 0)]
    {
        assert_eq!(7.min(budget.allowance(generated)), current);
        assert_eq!(7.min(budget.queued_allowance(generated)), queued);
    }
    // Two accepted proposals plus the fresh draw leave one last draw.
    // The two proposals already in flight are now both unnecessary.
    let queued = budget.queued_allowance(8);
    assert_eq!(queued.min(budget.allowance(8 + 2 + 1)), 0);
}

#[test]
fn draft_budget_preserves_seeded_chains_and_fixed_verification_widths() {
    let fixed = DraftBudget { max_tokens: 5, greedy: true, can_trim: false };
    assert_eq!(3.min(fixed.allowance(4)), 3);
    assert_eq!(3.min(fixed.queued_allowance(3)), 3);
    assert_eq!(3.min(fixed.queued_allowance(4)), 0);
    for can_trim in [true, false] {
        let sampled = DraftBudget { max_tokens: 5, greedy: false, can_trim };
        for generated in 1..5 {
            assert_eq!(3.min(sampled.allowance(generated)), 3);
            assert_eq!(3.min(sampled.queued_allowance(generated)), 3);
        }
    }
}

#[test]
fn stop_token_at_the_generation_limit_still_counts_as_stopped() {
    assert!(ends_with_stop_token(&[10, 99], &[99, 100]));
    assert!(!ends_with_stop_token(&[10, 98], &[99, 100]));
    assert!(!ends_with_stop_token(&[], &[99, 100]));
}

/// What `on_token` saw, and a callback that asks to stop at `stop_at`.
fn recorder(
    stop_at: Option<u32>,
) -> (std::rc::Rc<RefCell<Vec<u32>>>, impl FnMut(u32) -> Result<bool>) {
    let seen = std::rc::Rc::new(RefCell::new(Vec::new()));
    let log = seen.clone();
    (seen, move |t| {
        log.borrow_mut().push(t);
        Ok(Some(t) != stop_at)
    })
}

#[test]
fn an_inserted_group_is_emitted_whole_even_when_the_callback_stops() {
    // A close in front of a draw: the close, then the draw.
    let (seen, mut cb) = recorder(None);
    let mut tokens = vec![1, 2];
    let end =
        emit_acted(Action::Before(vec![7, 8]), 9, &mut tokens, 100, &mut cb).unwrap();
    assert_eq!(end, None);
    assert_eq!(tokens, [1, 2, 7, 8, 9]);
    assert_eq!(*seen.borrow(), [7, 8, 9]);

    // A close after a draw, the callback stopping at the draw (a stop
    // string, a departed client, a preemption): the close still follows,
    // and the generation ends after it.
    let (seen, mut cb) = recorder(Some(9));
    let mut tokens = vec![1];
    let end =
        emit_acted(Action::After(vec![7, 8]), 9, &mut tokens, 100, &mut cb).unwrap();
    assert_eq!(end, Some(FinishReason::Callback));
    assert_eq!(tokens, [1, 9, 7, 8]);
    assert_eq!(*seen.borrow(), [9, 7, 8]);

    // Stopped inside the group: still whole.
    let (_, mut cb) = recorder(Some(7));
    let mut tokens = vec![];
    let end = push_group(&mut tokens, &[7, 8, 9], 100, &mut cb).unwrap();
    assert_eq!(
        (end, tokens.as_slice()),
        (Some(FinishReason::Callback), &[7, 8, 9][..])
    );

    assert!(emit_acted(Action::Keep, 9, &mut vec![], 100, &mut cb).is_err());
}

#[test]
fn only_the_length_cuts_an_inserted_group_short() {
    let (seen, mut cb) = recorder(None);
    let mut tokens = vec![1, 2];
    let end =
        emit_acted(Action::After(vec![7, 8, 9]), 5, &mut tokens, 4, &mut cb).unwrap();
    assert_eq!(end, Some(FinishReason::Length));
    assert_eq!(tokens, [1, 2, 5, 7]);
    assert_eq!(*seen.borrow(), [5, 7]);
    // Exactly at the length: the group fits and the generation ends.
    let (_, mut cb) = recorder(None);
    let mut tokens = vec![1];
    let end = push_group(&mut tokens, &[7, 8], 3, &mut cb).unwrap();
    assert_eq!((end, tokens.as_slice()), (Some(FinishReason::Length), &[1, 7, 8][..]));
    // A close in front of a draw that does not fit leaves the draw out.
    let (_, mut cb) = recorder(None);
    let mut tokens = vec![1];
    let end =
        emit_acted(Action::Before(vec![7, 8]), 9, &mut tokens, 3, &mut cb).unwrap();
    assert_eq!((end, tokens.as_slice()), (Some(FinishReason::Length), &[1, 7, 8][..]));
}

/// A stop token the control replaces: dropped, the close alone emitted and
/// the generation goes on; at the length it is cut like any group, and a
/// callback stop inside it waits for its end.
#[test]
fn a_replaced_stop_token_is_dropped_and_the_close_emitted_in_its_place() {
    let (seen, mut cb) = recorder(None);
    let mut tokens = vec![1, 2];
    let end =
        emit_acted(Action::Replace(vec![7, 8]), 99, &mut tokens, 100, &mut cb).unwrap();
    assert_eq!(end, None, "the generation goes on");
    assert_eq!(tokens, [1, 2, 7, 8]);
    assert_eq!(*seen.borrow(), [7, 8], "the stop token is never delivered");

    let (seen, mut cb) = recorder(None);
    let mut tokens = vec![1, 2];
    let end = emit_acted(Action::Replace(vec![7, 8, 9]), 99, &mut tokens, 4, &mut cb)
        .unwrap();
    assert_eq!(
        (end, tokens.as_slice()),
        (Some(FinishReason::Length), &[1, 2, 7, 8][..])
    );
    assert_eq!(*seen.borrow(), [7, 8]);

    let (seen, mut cb) = recorder(Some(7));
    let mut tokens = vec![1];
    let end =
        emit_acted(Action::Replace(vec![7, 8]), 99, &mut tokens, 100, &mut cb).unwrap();
    assert_eq!(
        (end, tokens.as_slice()),
        (Some(FinishReason::Callback), &[1, 7, 8][..])
    );
    assert_eq!(*seen.borrow(), [7, 8]);
}

/// The `max_tokens` boundary for every kind of insertion: one short of the
/// limit, at it, and already at it.
#[test]
fn every_insertion_stops_exactly_at_max_tokens() {
    let groups = [
        (Action::Before(vec![7, 8]), vec![7, 8, 9]),
        (Action::After(vec![7, 8]), vec![9, 7, 8]),
        (Action::Replace(vec![7, 8]), vec![7, 8]),
    ];
    for (action, whole) in groups {
        for room in 0..=whole.len() + 1 {
            let (seen, mut cb) = recorder(None);
            let mut tokens = vec![1];
            let max = 1 + room;
            let end = emit_acted(action.clone(), 9, &mut tokens, max, &mut cb).unwrap();
            let fits = room.min(whole.len());
            // `After` emits its draw whatever the room (its loop checked
            // the length before the draw was made).
            let fits =
                if matches!(action, Action::After(_)) { fits.max(1) } else { fits };
            assert_eq!(&tokens[1..], &whole[..fits], "{action:?} with room {room}");
            assert_eq!(*seen.borrow(), whole[..fits], "{action:?} with room {room}");
            let expected = (tokens.len() >= max).then_some(FinishReason::Length);
            assert_eq!(end, expected, "{action:?} with room {room}");
        }
    }
}

#[test]
fn ignore_eos_skips_model_stop_tokens_but_keeps_explicit_stops() {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {"a": 0, "<eos>": 99, "<custom>": 100},
            "unk_token": "a"
        }
    })
    .to_string();
    let inner = tokenizers::Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let tokenizer =
        Tokenizer::new(inner, &serde_json::Value::Null, String::new()).unwrap();
    let generator = Generator { tokenizer, stop_tokens: vec![99] };
    let greedy = SamplingParams::greedy();

    let normal = GenerateOptions {
        max_tokens: 16,
        sampling: &greedy,
        stop_tokens: &[100],
        ignore_eos: false,
        drafts: 0,
        thinking: None,
        constraint: None,
    };
    assert!(generator.is_stop(99, &normal));
    assert!(generator.is_stop(100, &normal));
    assert!(!generator.is_stop(0, &normal));

    let ignored = GenerateOptions { ignore_eos: true, ..normal };
    assert!(!generator.is_stop(99, &ignored));
    assert!(generator.is_stop(100, &ignored));
    assert!(!generator.is_stop(0, &ignored));
}
