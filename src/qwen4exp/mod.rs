//! Qwen3.8-Flash-Next (`qwen4_exp`): configuration, GGUF schema/metadata
//! helpers, vision tower, image preprocessing, tokenizer helpers, and M-RoPE
//! position builders shared by `graph_ir::qwen4exp_exec` and `serve`.

#[cfg(target_os = "linux")]
pub mod ane_prefill;
pub mod config;
pub(crate) mod embed;
pub mod gguf;
pub mod image;
pub(crate) mod loop_sidecar;
pub mod positions;
pub mod tokenizer;
pub mod vision;
pub mod vision_weights;

pub use crate::engine::media::{ImageEmbeds, VisionInput};
pub use positions::{ImageSpan, Positions, positions_for_prompt};
