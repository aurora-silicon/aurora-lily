use super::{ActRows, ActSlots, MAX_BATCH_ROWS, add_mtp_slots};

#[test]
fn mtp_slots_distinguish_prompt_and_verification_rows() {
    let mut slots = ActSlots::new();
    slots.insert(("mtp_q".to_owned(), 128), ActRows::Prefill);
    add_mtp_slots(
        &mut slots,
        vec![
            ("mtp_x".to_owned(), 128),
            ("mtp_xn".to_owned(), 128),
            ("mtp_k".to_owned(), 64),
            ("mtp_v".to_owned(), 64),
            ("mtp_q".to_owned(), 128),
            ("mtp_q".to_owned(), 256),
            ("mtp_fg".to_owned(), 512),
            ("mtp_fo".to_owned(), 128),
        ],
    );
    for m in [1, MAX_BATCH_ROWS, MAX_BATCH_ROWS + 1, 512, 2048] {
        let rows = |name: &str, width| slots[&(name.to_owned(), width)].capacity(m);
        assert_eq!(rows("mtp_x", 128), m);
        assert_eq!(rows("mtp_xn", 128), m);
        assert_eq!(rows("mtp_k", 64), m);
        assert_eq!(rows("mtp_v", 64), m);
        assert_eq!(rows("mtp_q", 128), m); // Also used by the trunk.
        assert_eq!(rows("mtp_q", 256), m.min(MAX_BATCH_ROWS));
        assert_eq!(rows("mtp_fg", 512), m.min(MAX_BATCH_ROWS));
        assert_eq!(rows("mtp_fo", 128), m.min(MAX_BATCH_ROWS));
    }
}
