use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// Ten minutes to an hour, so that the hour's edge is near.
const START: u64 = 500_000 * HOUR - 600;

/// A clock the test sets.
#[derive(Clone)]
struct FakeClock(Arc<AtomicU64>);

impl FakeClock {
    fn new() -> Self {
        Self(Arc::new(AtomicU64::new(START)))
    }

    fn set(&self, secs: u64) {
        self.0.store(secs, Ordering::Relaxed);
    }

    fn clock(&self) -> Clock {
        let time = self.0.clone();
        Box::new(move || time.load(Ordering::Relaxed))
    }
}

fn temp_root(tag: &str) -> PathBuf {
    let root = std::env::temp_dir()
        .join(format!("lily-write-budget-test-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("root");
    root
}

#[test]
fn writes_fit_up_to_the_budget_and_a_refused_one_is_not_counted() {
    let root = temp_root("limit");
    let mut budget = WriteBudget::open(&root, 100, FakeClock::new().clock());
    assert!(budget.admit(60).is_some());
    assert!(budget.admit(41).is_none(), "one byte too many");
    assert!(budget.refusing());
    assert_eq!(budget.used(), 60);
    assert!(budget.admit(40).is_some(), "exactly the rest");
    assert!(!budget.refusing());
    assert!(budget.admit(1).is_none());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_write_counts_for_at_least_a_day_and_at_most_an_hour_more() {
    let root = temp_root("window");
    let time = FakeClock::new();
    let mut budget = WriteBudget::open(&root, 100, time.clock());
    assert!(budget.admit(60).is_some());
    // The next hour begins ten minutes later.
    time.set(START + 600);
    assert!(budget.admit(40).is_some());

    // The first write is a day old: its hour still counts.
    time.set(START + 24 * HOUR);
    assert_eq!(budget.used(), 100);
    // Its hour has left the window, the second write's has not.
    time.set(START + 24 * HOUR + 600);
    assert_eq!(budget.used(), 40);
    assert!(budget.admit(61).is_none());
    time.set(START + 25 * HOUR + 600);
    assert_eq!(budget.used(), 0);
    assert!(budget.admit(100).is_some());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn the_count_survives_a_restart() {
    let root = temp_root("restart");
    let time = FakeClock::new();
    let mut budget = WriteBudget::open(&root, 100, time.clock());
    assert!(budget.admit(70).is_some());
    drop(budget);

    let mut budget = WriteBudget::open(&root, 100, time.clock());
    assert_eq!(budget.used(), 70);
    assert!(budget.admit(31).is_none());
    drop(budget);

    // The day passed while the server was down.
    time.set(START + 25 * HOUR);
    let mut budget = WriteBudget::open(&root, 100, time.clock());
    assert_eq!(budget.used(), 0);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn what_was_not_written_is_given_back() {
    let root = temp_root("refund");
    let time = FakeClock::new();
    let mut budget = WriteBudget::open(&root, 100, time.clock());
    let charge = budget.admit(90).expect("fits");
    // The write is cancelled in the next hour.
    time.set(START + 600);
    budget.refund(charge, 20);
    assert_eq!(budget.used(), 20);
    let mut reopened = WriteBudget::open(&root, 100, time.clock());
    assert_eq!(reopened.used(), 20);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_clock_set_back_neither_forgets_writes_nor_holds_them_for_longer_than_a_day() {
    let root = temp_root("clock-back");
    let time = FakeClock::new();
    let mut budget = WriteBudget::open(&root, 100, time.clock());
    assert!(budget.admit(80).is_some());
    // A month back.
    let back = START - 720 * HOUR;
    time.set(back);
    assert_eq!(budget.used(), 80);
    drop(budget);
    time.set(back + 25 * HOUR);
    let mut budget = WriteBudget::open(&root, 100, time.clock());
    assert_eq!(budget.used(), 0);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_broken_ledger_starts_anew() {
    let root = temp_root("broken");
    fs::write(root.join(LEDGER), b"{\"hours\":").expect("write");
    let time = FakeClock::new();
    let mut budget = WriteBudget::open(&root, 100, time.clock());
    assert_eq!(budget.used(), 0);
    assert!(budget.admit(10).is_some());
    let mut reopened = WriteBudget::open(&root, 100, time.clock());
    assert_eq!(reopened.used(), 10);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn refusals_are_logged_at_most_once_an_hour() {
    let root = temp_root("warning");
    let time = FakeClock::new();
    let mut budget = WriteBudget::open(&root, 50_000_000_000, time.clock());
    let line = budget.warning(3_200_000_000, 48_000_000_000).expect("the first");
    assert!(
        line.contains("not writing 3.2 GB to disk, 48.0 of 50.0 GB of daily writes"),
        "{line}"
    );
    time.set(START + HOUR - 1);
    assert_eq!(budget.warning(1, 1), None);
    time.set(START + HOUR);
    assert!(budget.warning(1, 1).is_some());
    let _ = fs::remove_dir_all(&root);
}
