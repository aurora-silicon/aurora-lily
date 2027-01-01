use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::*;

fn written(segments: &[Segment], cancel: Option<&AtomicBool>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    // SAFETY: every host range below points into locals that outlive the call.
    unsafe { write_layout(segments, &mut out, cancel) }?;
    Ok(out)
}

#[test]
fn a_layout_writes_its_segments_in_order_and_compares_by_bytes_alone() {
    let rows = vec![5u8; 10 << 20];
    let a = [Segment::Bytes(vec![1, 2]), Segment::host(&rows), Segment::host(&[])];
    let bytes = written(&a, None).expect("write");
    assert_eq!(bytes.len(), 2 + rows.len());
    assert_eq!(layout_len(&a), bytes.len());
    assert_eq!(&bytes[..3], &[1, 2, 5]);
    // The same bytes split differently are the same layout; one byte off or
    // one byte short is not.
    let b = [
        Segment::Bytes(vec![1]),
        Segment::Bytes(vec![2, 5]),
        Segment::host(&rows[1..]),
    ];
    let mut other = rows.clone();
    *other.last_mut().unwrap() = 6;
    let c = [Segment::Bytes(vec![1, 2]), Segment::host(&other)];
    let d = [Segment::Bytes(vec![1, 2]), Segment::host(&rows[1..])];
    // SAFETY: as above.
    unsafe {
        assert!(layouts_equal(&a, &b));
        assert!(!layouts_equal(&a, &c));
        assert!(!layouts_equal(&a, &d));
        assert!(layouts_equal(&[], &[Segment::host(&[])]));
    }
}

#[test]
fn a_cancelled_layout_stops_between_pieces() {
    let rows = vec![0u8; 20 << 20];
    let cancel = AtomicBool::new(true);
    let error = written(&[Segment::host(&rows)], Some(&cancel)).expect_err("cancelled");
    assert_eq!(error.to_string(), "cancelled");
}

/// An open file holding `bytes`, which has no name any more.
fn file_of(bytes: &[u8]) -> File {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("lily-fill-test-{}-{n}", std::process::id()));
    std::fs::write(&path, bytes).expect("write");
    let file = File::open(&path).expect("open");
    std::fs::remove_file(&path).expect("unlink");
    file
}

#[test]
fn a_state_fill_zeroes_then_puts_each_region_in_place_and_skips_its_tail() {
    // One buffer with stale contents: region A at 1..4, region B at 6..8.
    let mut buffer = vec![0xEEu8; 10];
    let fill = {
        let whole = &mut buffer[..];
        let zero = HostRangeMut { ptr: whole.as_mut_ptr(), len: whole.len() };
        let at = |start: usize, len: usize, skip| FileRegion {
            // SAFETY: inside the buffer.
            dst: HostRangeMut { ptr: unsafe { zero.ptr.add(start) }, len },
            skip,
        };
        StateFill { zero: vec![zero], regions: vec![at(1, 3, 2), at(6, 2, 1)] }
    };
    let bytes = [1, 2, 3, 90, 91, 4, 5, 92];
    // SAFETY: `buffer` outlives the fill and is not used until it returned.
    let read = |bytes: &[u8]| unsafe { fill.read(file_of(bytes), &|| false) };
    assert!(read(&bytes).expect("read"));
    assert_eq!(buffer, [0, 1, 2, 3, 0, 0, 4, 5, 0, 0]);
    // The last skip must be in the file too, and nothing may follow it.
    assert!(read(&bytes[..7]).is_err(), "one byte short");
    assert!(read(&[&bytes[..], &[0]].concat()).is_err(), "one byte long");
}

#[test]
fn a_state_fill_stops_between_pieces() {
    let mut rows = vec![0u8; 3 * PIECE];
    let fill = StateFill::of(vec![FileRegion::new(&mut rows, 0)]);
    let file = file_of(&vec![7u8; 3 * PIECE]);
    // Not wanted any more when asked the second time.
    let asked = Cell::new(0);
    let stop = || asked.replace(asked.get() + 1) == 1;
    // SAFETY: `rows` outlives the fill and is not used until it returned.
    assert!(!unsafe { fill.read(file, &stop) }.expect("stopped"));
    assert!(rows[..PIECE].iter().all(|&b| b == 7));
    assert!(rows[PIECE..].iter().all(|&b| b == 0));
}

/// A batched step's phases are consecutive intervals between its marks, so
/// they add up to its wall time; the GPU's marks sit between `committed`
/// and `woke`.
#[test]
fn a_batched_steps_phases_cover_its_wall_time() {
    let t = RowsStepTiming {
        began: 10.0,
        staged: 10.0002,
        encoded: 10.0012,
        committed: 10.0013,
        gpu: PassTiming { gpu_start_secs: 10.0016, gpu_end_secs: 10.0206 },
        woke: 10.0207,
        ended: 10.0208,
        parked_staging: None,
    };
    let p = t.phases();
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
    assert!(
        close(p.stage_ms, 0.2) && close(p.encode_ms, 1.0) && close(p.commit_ms, 0.1)
    );
    assert!(close(p.submit_ms, 0.3) && close(p.gpu_ms, 19.0) && close(p.wake_ms, 0.1));
    assert!(close(p.finish_ms, 0.1));
    let sum = p.stage_ms
        + p.encode_ms
        + p.commit_ms
        + p.submit_ms
        + p.gpu_ms
        + p.wake_ms
        + p.finish_ms;
    assert!(close(sum, t.wall_ms()), "{sum} vs {}", t.wall_ms());
}

/// A parked step is encoded and committed while the step before it runs and
/// staged only after that step's draws were read: its staging phase is the
/// release (`parked_staging` to `staged`), its encoding counts from `began`,
/// and its submission gap from the release, negative when the GPU started
/// the pass (running it up to its wait) before the host released it.
#[test]
fn a_parked_steps_phases_measure_its_release() {
    let t = RowsStepTiming {
        began: 10.0,
        encoded: 10.0010,
        committed: 10.0011,
        parked_staging: Some(10.0153),
        staged: 10.0155,
        gpu: PassTiming { gpu_start_secs: 10.0150, gpu_end_secs: 10.0300 },
        woke: 10.0301,
        ended: 10.0302,
    };
    let p = t.phases();
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
    assert!(close(p.encode_ms, 1.0) && close(p.commit_ms, 0.1), "{p:?}");
    assert!(close(p.stage_ms, 0.2) && close(p.submit_ms, -0.5), "{p:?}");
    assert!(close(p.gpu_ms, 15.0) && close(p.wake_ms, 0.1), "{p:?}");
    assert!(close(p.finish_ms, 0.1), "{p:?}");
}

#[test]
fn the_memory_limit_is_gib_and_the_retired_flag_says_what_replaced_it() {
    assert_eq!(memory_limit_bytes(None, None).unwrap(), None);
    assert_eq!(memory_limit_bytes(Some(44.0), None).unwrap(), Some(44 << 30));
    let err = memory_limit_bytes(None, Some(64.0)).unwrap_err().to_string();
    assert!(
        err.contains("--memory-limit-gb 64") && err.contains("LILY_MEMORY_GB=64"),
        "{err}"
    );
    // Even with the new flag beside it: the old one meant something else.
    assert!(memory_limit_bytes(Some(44.0), Some(64.0)).is_err());
    for bad in [0.0, -4.0, f64::NAN, f64::INFINITY] {
        assert!(memory_limit_bytes(Some(bad), None).is_err(), "{bad}");
    }
}

#[test]
fn resolve_vision_mode_handles_no_vision_and_conflicts() {
    assert_eq!(resolve_vision_mode(None, false).unwrap(), VisionMode::Auto);
    assert_eq!(
        resolve_vision_mode(Some(VisionMode::Auto), false).unwrap(),
        VisionMode::Auto
    );
    assert_eq!(
        resolve_vision_mode(Some(VisionMode::Off), false).unwrap(),
        VisionMode::Off
    );
    assert_eq!(resolve_vision_mode(None, true).unwrap(), VisionMode::Off);
    assert_eq!(
        resolve_vision_mode(Some(VisionMode::Off), true).unwrap(),
        VisionMode::Off
    );
    let err =
        resolve_vision_mode(Some(VisionMode::Auto), true).unwrap_err().to_string();
    assert!(err.contains("--no-vision") && err.contains("--vision auto"), "{err}");
}
