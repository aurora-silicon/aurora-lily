//! Gemma 4 (`gemma4` GGUF and native oMLX / MLX safetensors): configuration
//! and the model graph. The graph follows llama.cpp's (MIT,
//! `src/models/gemma4.cpp`); lily loads both published GGUFs and native MLX
//! checkpoints directly.

#[cfg(target_os = "linux")]
pub mod ane_prefill;
pub mod config;
pub mod draft;
pub mod engine;
pub mod mlx;
pub mod model;
pub mod schema;
pub mod tokenizer;

pub use config::Config;
pub use model::{Gemma4Model, Gemma4State, Logits, MediaSpan, Scratch};
