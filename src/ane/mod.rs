//! Apple Neural Engine (`accel/ane`) runtime, HWX compiler, and FFN prefill stack.

/// ANE-accelerated dense prefill and vision projections on non-matrix-unit GPUs.
pub mod ffn;
pub use lily_ane::{hwx, runtime};
pub use lily_ane::runtime::*;
