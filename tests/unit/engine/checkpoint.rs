//! Exercise real allocations without requiring model weights.

use super::*;

#[test]
fn cache_identity_separates_weights_family_and_policy() {
    let base = tag("a", "id", (32, true));
    assert_ne!(base, tag("a", "id", (32, false)));
    assert_ne!(base, tag("a", "other", (32, true)));
    assert_ne!(base, tag("b", "id", (32, true)));
    assert!(read_position(&mut &u64::MAX.to_le_bytes()[..], 1024).is_err());
}

/// A drafter is its weights and its config: a new rope or window reads the
/// same bytes differently.
#[test]
fn a_model_directory_changes_identity_with_any_file_that_defines_it() {
    let dir = std::env::temp_dir()
        .join(format!("lily-dir-generation-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    // Replaced by a rename, so the old and the new file have two inodes.
    let put = |name: &str, bytes: &str| {
        std::fs::write(dir.join("new"), bytes).expect("write");
        std::fs::rename(dir.join("new"), dir.join(name)).expect("rename");
        dir_generation(&dir).expect("generation")
    };
    put("config.json", "{}");
    let single = put("model.safetensors", "weights");
    assert_eq!(dir_generation(&dir).expect("generation"), single);
    // Not a file the drafter is loaded from.
    assert_eq!(put("README.md", "text"), single);
    let config = put("config.json", r#"{"rope_theta": 5}"#);
    assert_ne!(config, single);
    // One shard of several.
    let sharded = put("model-00002-of-00002.safetensors", "more");
    assert_ne!(sharded, config);
    assert_ne!(put("model-00002-of-00002.safetensors", "other"), sharded);
    let _ = std::fs::remove_dir_all(&dir);
}
