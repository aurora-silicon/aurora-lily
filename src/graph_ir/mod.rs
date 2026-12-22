//! Universal declarative graph IR (`ModelGraphSpec`), checkpoint inspector,
//! static verifier, fusion optimizer, native GPU runner, and local-model
//! self-wiring loop (`lily wire`).
//!
//! Instead of writing bespoke Rust for each transformer architecture, a model
//! is described as a compact, versioned JSON graph over Lily's native GPU ops.
//! [`inspect`] summarizes a safetensors checkpoint into < 3 KB so a local LLM
//! can author the spec; [`validate`] checks every tensor, shape, SSA edge, and
//! 100% coverage rule with actionable repair diagnostics; [`optimize`] fuses
//! compatible projections; [`runner`] executes the graph directly on
//! [`crate::metal::MetalContext`].

pub mod inspect;
pub mod optimize;
pub mod presets;
pub mod spec;
pub mod validate;
pub mod wire;

mod deepseek4_exec;
pub mod engine;
pub(crate) mod fit;
mod gemma4_exec;
mod glimmer_exec;
mod glm53_exec;
mod inkling2_exec;
#[cfg(target_os = "linux")]
mod mistral5_exec;
pub(crate) mod qwen4exp_exec;
pub mod runner;
pub(crate) mod scratch;
pub(crate) mod state;
pub(crate) mod vision;

pub use inspect::{
    CheckpointSummary, QuantEntrySummary, TensorPatternSummary, summarize_checkpoint,
};
pub use optimize::{
    OptimizationReport, optimize_spec, optimize_spec_gguf, optimize_spec_with_report,
};
pub use presets::{
    deepseek4_spec_from_config, example_qwen36_hybrid_spec, example_squared_relu_spec,
    gemma4_spec_from_config, gemma4_spec_from_gguf, glimmer_spec,
    glimmer_spec_from_dims, glm53_spec_from_config, inkling2_spec_from_config,
    mistral5_nano_spec, qwen4exp_spec_from_config, qwen36_mlx_spec_from_config,
    qwen36_mlx_spec_from_dir, qwen36_spec_from_config, qwen36_spec_from_gguf,
};
pub use spec::{
    EmbeddingsSpec, GraphOp, HcOpKind, ModelDims, ModelGraphSpec, RopeSpec,
    SCHEMA_VERSION, StreamTopology, example_llama_spec, example_qwen_moe_spec,
};
pub use validate::{
    ValidatedGraph, ValidationError, ValidationReport, WeightStorage, validate_spec,
    validate_spec_gguf,
};
pub use wire::{
    ChatMsg, GraphSynthesizer, OpenAiHttpSynthesizer, WireOptions, WireOutcome,
    auto_wire, auto_wire_with_options,
};

pub use engine::{ARCH, GraphModel, GraphScratch, GraphSnapshot, GraphState};
pub use runner::{GraphRunner, PrefillBatchConfig, SmokeReport};

#[cfg(test)]
#[path = "../../tests/unit/graph_ir.rs"]
mod tests;
