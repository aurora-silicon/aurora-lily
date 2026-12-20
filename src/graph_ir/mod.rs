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
pub mod spec;
pub mod validate;
pub mod wire;

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod engine;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod runner;

pub use inspect::{
    CheckpointSummary, QuantEntrySummary, TensorPatternSummary, summarize_checkpoint,
};
pub use optimize::{OptimizationReport, optimize_spec, optimize_spec_with_report};
pub use spec::{
    EmbeddingsSpec, GraphOp, ModelDims, ModelGraphSpec, RopeSpec, SCHEMA_VERSION,
    example_llama_spec, example_qwen_moe_spec,
};
pub use validate::{
    ValidatedGraph, ValidationError, ValidationReport, WeightStorage, validate_spec,
};
pub use wire::{
    ChatMsg, GraphSynthesizer, OpenAiHttpSynthesizer, WireOptions, WireOutcome,
    auto_wire, auto_wire_with_options,
};

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use engine::{ARCH, GraphModel, GraphScratch, GraphSnapshot, GraphState};
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use runner::{GraphRunner, SmokeReport};

#[cfg(test)]
#[path = "../../tests/unit/graph_ir.rs"]
mod tests;
