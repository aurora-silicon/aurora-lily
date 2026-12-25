//! Unit tests for `gemma4::ane_prefill`, `GeluTanh` ANE LUT accuracy, and
//! `GgufExpertStore::resolve_nocache_for` policy.

use crate::ane_ffn::calibration::SplitPolicy;
use crate::ane_ffn::projection::{
    attention_ane_rows as o_ane_rows_for, attention_ane_rows_with_policy,
};
use crate::experts::expert_store::GgufExpertStore;

#[test]
fn o_ane_rows_splits_75_25_for_dmabuf_chunks() {
    assert_eq!(o_ane_rows_for(false, 384, 512), 512);
    assert_eq!(o_ane_rows_for(true, 384, 64), 64);
    assert_eq!(o_ane_rows_for(true, 384, 256), 192);
    assert_eq!(o_ane_rows_for(true, 384, 512), 384);
    assert_eq!(o_ane_rows_for(true, 384, 1024), 768);
    assert_eq!(
        attention_ane_rows_with_policy(true, SplitPolicy::GpuOnly, 0.75, 384, 512),
        0
    );
    assert_eq!(
        attention_ane_rows_with_policy(true, SplitPolicy::FullAne, 0.75, 384, 512),
        512
    );
    assert_eq!(
        attention_ane_rows_with_policy(
            true,
            SplitPolicy::Explicit(0.5),
            0.75,
            384,
            512
        ),
        256
    );
}

#[test]
fn resolve_nocache_policy_respects_overrides_and_host_headroom() {
    const GIB: u64 = 1 << 30;
    // Explicit overrides always win on every OS / RAM size.
    assert!(GgufExpertStore::resolve_nocache_for(
        Some("1"),
        false,
        None,
        Some(128 * GIB)
    ));
    assert!(!GgufExpertStore::resolve_nocache_for(
        Some("0"),
        true,
        Some(6 * GIB),
        Some(16 * GIB)
    ));
    // Linux tight-RAM laptop (16 GB with 6-8 GiB limit): nocache defaults on.
    assert!(GgufExpertStore::resolve_nocache_for(
        None,
        true,
        Some(8 * GIB),
        Some(16 * GIB)
    ));
    // Linux 24 GB laptop with 12 GiB limit (12 GiB headroom < 16 GiB): nocache on.
    assert!(GgufExpertStore::resolve_nocache_for(
        None,
        true,
        Some(12 * GIB),
        Some(24 * GIB)
    ));
    // Large-RAM Linux machine (128 GB M5 Max) running simulated --memory-limit-gb 20:
    // keep kernel page cache warm.
    assert!(!GgufExpertStore::resolve_nocache_for(
        None,
        true,
        Some(20 * GIB),
        Some(128 * GIB)
    ));
    // No memory limit or non-Linux: default off.
    assert!(!GgufExpertStore::resolve_nocache_for(None, true, None, Some(16 * GIB)));
    assert!(!GgufExpertStore::resolve_nocache_for(
        None,
        false,
        Some(8 * GIB),
        Some(16 * GIB)
    ));
}
