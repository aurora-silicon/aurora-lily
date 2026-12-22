//! Apple Neural Engine (`accel/ane`) runtime, HWX compiler, and FFN prefill stack.

/// ANE-accelerated dense prefill and vision projections on non-matrix-unit GPUs.
pub mod ffn;
/// Pure-Rust H16/H17 dense linear (`conv1x1`) HWX compiler.
pub mod hwx;
mod runtime;

pub use runtime::*;
