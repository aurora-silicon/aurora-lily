//! Qwen3.8-Flash-Next (`qwen4_exp`): configuration, checkpoint loading, and
//! the model graph. Shares the Metal kernels with the Qwen3.5 path where the
//! architectures agree (Gated DeltaNet, sparse MoE, dense attention) and adds
//! hyper-connections, the per-layer n-gram embedding, and Qwen Sparse
//! Attention on top.

#[cfg(target_os = "linux")]
pub mod ane_prefill;
pub mod cache_replay;
pub mod config;
pub use crate::dflash2;
pub mod embed;
pub mod expert_cache;
pub mod expert_prefetch;
pub mod expert_replay;
pub mod expert_store;
pub mod gguf;
pub mod image;
pub mod loop_sidecar;
pub mod model;
pub mod ngram;
pub mod positions;
pub mod probe;
pub mod route_predict;
pub(crate) mod spec;
pub mod tokenizer;
pub mod vision;
pub mod vision_weights;
pub mod weights;

pub use expert_cache::ExpertCacheStats;
pub use model::{
    DecodeState, EXPERT_PRED_LOOKAHEADS, EXPERT_PRED_VARIANTS, EXPERT_PRED_WIDTH,
    Encoder, ImageEmbeds, MAX_DRAFTS, Qwen4ExpModel, Scratch, VisionInput,
};
pub use ngram::NgramStorage;
pub use positions::{ImageSpan, Positions, positions_for_prompt};
