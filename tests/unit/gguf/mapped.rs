use super::*;

#[cfg(target_os = "linux")]
#[test]
fn mapping_budget_counts_selected_bytes_once() {
    let ranges = [(32, 48), (32, 48), (64, 32), (1000, 64)];
    check_mapping_size(ranges.into_iter(), 128).expect("exact fit");
    let error = check_mapping_size(ranges.into_iter(), 127).unwrap_err();
    assert!(error.to_string().contains("Vulkan heap"));
    assert!(check_mapping_size([(u64::MAX, 2)].into_iter(), 128).is_err());
}
