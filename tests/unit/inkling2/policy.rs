//! Who sets the DFlash2 verify depth, the verify cost override, and the
//! automatic ANE prefill budget under a memory limit.
use super::*;

#[test]
fn self_gate_setting_reads_on_off_and_ignores_the_rest() {
    for on in ["1", "on", "TRUE", " yes "] {
        assert_eq!(self_gate_setting(Some(on)), Some(true), "{on}");
    }
    for off in ["0", "off", "False", "no"] {
        assert_eq!(self_gate_setting(Some(off)), Some(false), "{off}");
    }
    for unset in [None, Some(""), Some("2"), Some("maybe")] {
        assert_eq!(self_gate_setting(unset), None, "{unset:?}");
    }
}

#[test]
fn memory_bound_loads_hand_dflash2_depth_to_adaptive_depth() {
    // Resident loads keep the confidence gate alone, as before.
    assert!(dflash2_self_gates(true, true, false, None));
    // Streaming or limited loads time their steps instead.
    assert!(!dflash2_self_gates(true, true, true, None));
    // The override wins either way.
    assert!(dflash2_self_gates(true, true, true, Some(true)));
    assert!(!dflash2_self_gates(true, true, false, Some(false)));
    // Without DFlash2 or with the draft gate off nothing gates itself.
    for bound in [false, true] {
        for over in [None, Some(true), Some(false)] {
            assert!(!dflash2_self_gates(false, true, bound, over));
            assert!(!dflash2_self_gates(true, false, bound, over));
        }
    }
}

fn pair(c: Option<VerifyCost>) -> Option<(f32, f32)> {
    c.map(|c| (c.first, c.marginal))
}

#[test]
fn verify_cost_parses_two_finite_positive_numbers() {
    assert_eq!(pair(parse_verify_cost("1.07,0.07")), Some((1.07, 0.07)));
    assert_eq!(pair(parse_verify_cost(" 1.5 , 0.25 ")), Some((1.5, 0.25)));
    assert_eq!(pair(parse_verify_cost("2,1e-3")), Some((2.0, 1e-3)));
    for bad in [
        "",
        "1.07",
        "1.07;0.07",
        "a,b",
        "1,2,3",
        "0,0.1",
        "1,0",
        "-1,0.1",
        "1,-0.1",
        "NaN,0.1",
        "1,inf",
        "inf,1",
    ] {
        assert!(parse_verify_cost(bad).is_none(), "{bad:?}");
    }
}

#[test]
fn an_explicit_verify_cost_wins_over_a_tuned_one_and_the_default() {
    let set = VerifyCost { first: 1.5, marginal: 0.4 };
    let tuned = VerifyCost { first: 1.2, marginal: 0.1 };
    let inkling = (VerifyCost::INKLING.first, VerifyCost::INKLING.marginal);
    assert_eq!(pair(proposal_gate(true, None, None)), Some(inkling));
    assert_eq!(pair(proposal_gate(true, None, Some(tuned))), Some((1.2, 0.1)));
    assert_eq!(pair(proposal_gate(true, Some(set), Some(tuned))), Some((1.5, 0.4)));
    assert_eq!(pair(proposal_gate(true, Some(set), None)), Some((1.5, 0.4)));
    assert!(proposal_gate(false, Some(set), Some(tuned)).is_none());
}

#[cfg(target_os = "linux")]
mod ane {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    /// A 16 GB laptop's load streaming 8 GiB of routed experts. The session
    /// figures are small and round so the room is easy to follow.
    fn load(limit: u64) -> LoadMemory {
        LoadMemory {
            limit,
            used: 2 * GIB,
            recurrent: 16 * MIB,
            checkpoints: 3,
            bytes_per_token: 64 << 10,
            streaming: Some((8 * GIB, 256 * MIB)),
        }
    }

    /// The room for resident experts that the 75% check looks at.
    fn room(m: &LoadMemory) -> u64 {
        m.limit
            - m.used
            - m.recurrent * (1 + m.checkpoints)
            - 4096 * m.bytes_per_token
            - 512 * MIB
    }

    /// The load whose room for resident experts is `room` bytes.
    fn with_room(room_bytes: u64) -> LoadMemory {
        let overhead = 8 * GIB - room(&load(8 * GIB));
        load(overhead + room_bytes)
    }

    #[test]
    fn loads_without_streaming_or_without_auto_keep_their_budget() {
        let mut m = load(12 * GIB);
        m.streaming = None;
        let spare =
            m.limit - m.used - m.recurrent * 4 - 512 * m.bytes_per_token - 512 * MIB;
        assert_eq!(m.ane_budget(true), AneBudget::Load(Some((spare / 2).min(2 * GIB))));
        // An explicit LILY_ANE_PREFILL keeps the streaming budget unchecked.
        let m = load(8 * GIB);
        assert!(room(&m) * 4 < 8 * GIB * 3);
        let spare = m.limit
            - m.used
            - m.recurrent * 4
            - 512 * m.bytes_per_token
            - 512 * MIB
            - 256 * MIB;
        assert_eq!(
            m.ane_budget(false),
            AneBudget::Load(Some((spare / 3).min(1536 * MIB)))
        );
    }

    #[test]
    fn streaming_loads_below_75_percent_skip_ane() {
        let m = load(8 * GIB);
        assert!(room(&m) * 4 < 8 * GIB * 3);
        assert_eq!(m.ane_budget(true), AneBudget::Skip);
        // Exactly at the mark there is nothing left for ANE either.
        let m = with_room(6 * GIB);
        assert_eq!(room(&m), 6 * GIB);
        assert_eq!(m.ane_budget(true), AneBudget::Skip);
    }

    /// The old check compared the room before ANE took its share. 200 MiB
    /// above the mark passed it, and ANE's full budget (a third of the spare
    /// memory, here 1.5 GiB) then left about 1.3 GiB too little for 75%.
    #[test]
    fn ane_takes_only_what_lies_above_the_75_percent_mark() {
        let m = with_room(6 * GIB + 200 * MIB);
        assert_eq!(room(&m), 6 * GIB + 200 * MIB);
        assert_eq!(m.ane_budget(true), AneBudget::Load(Some(200 * MIB)));
        // Plenty of room: the usual budget, which still leaves 75%.
        let m = load(14 * GIB);
        let AneBudget::Load(Some(b)) = m.ane_budget(true) else {
            panic!("a roomy load loads ANE");
        };
        assert_eq!(b, 1536 * MIB);
        assert!((room(&m) - b) * 4 >= 8 * GIB * 3);
    }

    #[test]
    fn no_budget_pushes_residency_below_75_percent() {
        for limit_mib in (6 * 1024..16 * 1024).step_by(37) {
            let m = load(limit_mib * MIB);
            match m.ane_budget(true) {
                AneBudget::Load(Some(b)) => {
                    assert!((room(&m) - b) * 4 >= 8 * GIB * 3, "limit {limit_mib} MiB");
                }
                AneBudget::Skip => assert!(room(&m) * 4 <= 8 * GIB * 3 + 3),
                AneBudget::Load(None) => panic!("a limited load has a budget"),
            }
        }
    }
}
