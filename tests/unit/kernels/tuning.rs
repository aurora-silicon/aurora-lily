use super::*;

#[test]
fn matching_device_shape_and_repeatable_advantage_required() {
    let mut p = Profile {
        fingerprint: "test".into(),
        samples: vec![Sample {
            dtype: "Q5_K".into(),
            rows: 4096,
            cols: 2048,
            single_ns: [110; 8],
            paired_ns: [100; 8],
        }],
    };
    let bytes = serde_json::to_vec(&p).unwrap();
    assert!(Profile::parse(&bytes, "other").is_err());
    let parsed = Profile::parse(&bytes, "test").unwrap();
    assert_eq!(parsed.choices().choice(GgmlType::Q5K, 4096, 2048), Some(2));
    assert_eq!(parsed.choices().choice(GgmlType::Q4K, 4096, 2048), None);
    assert_eq!(parsed.choices().choice(GgmlType::Q5K, 4096, 4096), None);
    p.samples[0].dtype = "Q4_K".into();
    assert!(Profile::parse(&serde_json::to_vec(&p).unwrap(), "test").is_err());
    p.samples[0].dtype = "Q5_K".into();
    let s = &mut p.samples[0];
    s.paired_ns = [111; 8];
    assert_eq!(s.winner(), None);
    s.paired_ns = [100, 100, 100, 100, 100, 120, 120, 120];
    assert_eq!(s.winner(), None);
    s.paired_ns = [150; 8];
    assert_eq!(s.winner(), Some(1));
    s.single_ns[0] = 0;
    assert!(Profile::parse(&serde_json::to_vec(&p).unwrap(), "test").is_err());
}
