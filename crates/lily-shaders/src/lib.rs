//! Pre-compiled Vulkan SPIR-V kernels for `lily`.
//!
//! Kept in a separate crate so Rust edits in `lily` do not re-embed the
//! compiled SPIR-V table and shader edits do not re-run dashboard asset
//! embedding.

include!(concat!(env!("OUT_DIR"), "/vulkan_kernels.rs"));
