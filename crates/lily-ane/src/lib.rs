//! Apple Neural Engine (`accel/ane`) runtime and H16/H17 HWX compiler.

/// Pure-Rust H16/H17 dense linear (`conv1x1`) HWX compiler.
pub mod hwx;
pub mod runtime;

pub use runtime::*;
