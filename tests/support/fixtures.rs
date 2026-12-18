//! A cross-built test binary travels with a sibling lily-test-data directory.
//! Cargo runs in the source tree continue to use the checkout's live fixtures.

use std::path::PathBuf;

pub(crate) fn root() -> PathBuf {
    let exe = std::env::current_exe().expect("locate test executable");
    let bundled = exe.with_file_name("lily-test-data");
    if bundled.is_dir() { bundled } else { PathBuf::from(env!("CARGO_MANIFEST_DIR")) }
}
