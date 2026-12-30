use serde_json::json;

use super::*;

fn call(arguments: &str) -> ParsedToolCall {
    ParsedToolCall { name: "f".to_owned(), arguments: arguments.to_owned() }
}

/// One answered round trip, as the chat template takes it.
fn round(id: &str, x: u32, result: &str) -> [Value; 2] {
    [
        json!({"role": "assistant", "content": "", "tool_calls": [{
            "id": id, "type": "function",
            "function": {"name": "f", "arguments": {"x": x}},
        }]}),
        json!({"role": "tool", "content": result, "tool_call_id": id}),
    ]
}

fn user() -> Value {
    json!({"role": "user", "content": "go"})
}

/// Whether the call `{"x": 1}` trips a limit of 3 after `history`.
fn trips_after(history: &[Value]) -> bool {
    ToolLoopGuard::new(3, history).expect("on").trips(&call(r#"{"x": 1}"#))
}

#[test]
fn the_third_identical_call_trips_across_requests() {
    let history = [&[user()][..], &round("a", 1, "same"), &round("b", 1, "same")];
    assert!(!trips_after(&history[..2].concat()), "the second call");
    assert!(trips_after(&history.concat()), "the third call");
}

#[test]
fn progress_or_a_new_user_message_starts_the_count_again() {
    let same = round("b", 1, "same");
    let cases = [
        ("another result", [&[user()][..], &round("a", 1, "pending"), &same].concat()),
        (
            "other arguments between",
            [&[user()][..], &same, &round("c", 2, "same"), &same].concat(),
        ),
        ("a user message", [&[user()][..], &same, &same, &[user()]].concat()),
    ];
    for (why, history) in cases {
        assert!(!trips_after(&history), "{why}");
    }
}

#[test]
fn calls_of_one_answer_count_too_and_the_guard_names_the_loop() {
    let mut guard = ToolLoopGuard::new(2, &[user()]).expect("on");
    assert!(!guard.trips(&call(r#"{"x":1}"#)));
    assert!(!guard.trips(&call(r#"{"x":2}"#)));
    assert_eq!(guard.tripped(), None);
    assert!(guard.trips(&call(r#"{"x":2}"#)));
    assert_eq!(guard.tripped(), Some(("f", 2)));
}

#[test]
fn zero_turns_the_guard_off() {
    assert_eq!(ToolLoopGuard::new(0, &[user()]), None);
}
