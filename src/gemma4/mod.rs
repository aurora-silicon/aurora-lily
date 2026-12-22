//! Gemma 4 (`gemma4` GGUF and native oMLX / MLX safetensors): shared
//! configuration, schema, draft metadata, tokenizer, MLX config, and Linux
//! ANE prefill helpers. Execution runs through [`crate::graph_ir`].

#[cfg(target_os = "linux")]
pub mod ane_prefill;
pub mod config;
pub mod draft;
pub mod mlx;
pub mod schema;
pub mod tokenizer;

pub use crate::engine::media::MediaSpan;
pub use config::Config;
