//! Qwen3.6-35B-A3B (`qwen35moe` GGUF) and Qwen3.5 (`qwen35` GGUF / MLX):
//! shared configuration, tokenizer, and MLX metadata/permutation helpers.
//! Execution runs through [`crate::graph_ir`].

pub mod config;
pub mod mlx;
pub mod tokenizer;

pub use config::Config;
