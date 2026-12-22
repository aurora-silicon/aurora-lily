//! Inkling 2 Mini (`inkling2_loop` / `inkling2`): configuration, schema
//! validation, tokenizer helpers, repack/quant helpers, DSpark drafter, and
//! vision tower shared by `graph_ir::inkling2_exec` and `serve`.
//!
//! 24 physical layers (prelude 0..6, looped core 6..18 run 3 passes, coda
//! 18..24 = 48 logical layer visits), 128 routed experts top-8 with SITU
//! activation, relative-position attention with zero sink (no RoPE), causal
//! short convolutions (with dynamic per-head taps on global layers), block
//! attention residuals, and rank-64 cross-pass loop controllers.

#[cfg(target_os = "linux")]
pub mod ane_prefill;
pub mod config;
pub mod dspark;
pub mod native;
pub mod reference;
pub mod schema;
pub mod tokenizer;
pub mod vision;

pub use config::Config;
