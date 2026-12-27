//! Adapts Lily's declarative Graph IR executors ([`LoadedGraph`],
//! [`Gemma4GraphExec`], [`GlimmerGraphExec`], [`Glm53GraphExec`],
//! [`Ds4GraphExec`], [`Qwen4ExpGraphExec`], [`Inkling2GraphExec`], and on
//! Linux [`Mistral5GraphExec`]) to the server, benchmark, and probe
//! [`LanguageModel`] contracts.
//!
//! Each session owns an independent backend state ([`GraphState`]): generic
//! graphs hold position-indexed BF16 KV caches and optional FP32 GDN
//! recurrent states; standalone executors manage their native F16/F32/quantized
//! KV caches, sliding-window rings, compressed caches, and recurrent states.
//! Fully GPU-resident graphs pipeline single-token decode via
//! [`LanguageModel::encode_decode_step`] and continuous batching via
//! [`crate::engine::rows::DeviceGraph`]; graphs requiring host fallbacks (or
//! streamed experts) stay on
//! [`crate::engine::Scheduling::run_adaptive_decode_step`].

use std::path::Path;

use anyhow::Result;

use crate::engine::{Draw, LanguageModel, LoadOptions, ModelState};
use crate::graph_ir::deepseek4_exec::{
    Ds4GraphBatchScratch, Ds4GraphExec, Ds4GraphSnapshot, Ds4GraphState,
};
use crate::graph_ir::gemma4_exec::{
    Gemma4GraphBatchScratch, Gemma4GraphExec, Gemma4GraphSnapshot, Gemma4GraphState,
};
use crate::graph_ir::glimmer_exec::{
    GlimmerGraphBatchScratch, GlimmerGraphExec, GlimmerGraphSnapshot, GlimmerGraphState,
};
use crate::graph_ir::glm53_exec::{
    Glm53GraphBatchScratch, Glm53GraphExec, Glm53GraphSnapshot, Glm53GraphState,
};
use crate::graph_ir::inkling2_exec::{
    Inkling2GraphBatchScratch, Inkling2GraphExec, Inkling2GraphSnapshot,
    Inkling2GraphState,
};
#[cfg(target_os = "linux")]
use crate::graph_ir::mistral5_exec::{
    Mistral5GraphBatchScratch, Mistral5GraphExec, Mistral5GraphSnapshot,
    Mistral5GraphState,
};
use crate::graph_ir::qwen4exp_exec::{
    Qwen4ExpGraphBatchScratch, Qwen4ExpGraphExec, Qwen4ExpGraphSnapshot,
    Qwen4ExpGraphState,
};
use crate::graph_ir::runner::LoadedGraph;
use crate::graph_ir::spec::ModelGraphSpec;
use crate::metal::{EncodedPass, MetalContext};

pub(super) use self::memory::ExecutorMemory;
pub(super) use self::speculation::DraftPolicy;

/// Exact executors determine these together after loading. Generic graphs
/// instead probe each row width against their actual operators.
pub(super) struct DecodeLimits {
    pub max_seq: usize,
    pub gpu_decode: bool,
}
pub(super) use self::session::GenericGraphScratch;
use self::session::{GenericGraphSnapshot, GenericGraphState};

/// Architecture identifier registered in [`crate::generation_backends!`].
pub const ARCH: &str = "graph_ir";

/// Standard split-attention kernel context cap used by every backend except
/// Glimmer (which has its own 1M-token attention kernels).
const STD_KERNEL_CONTEXT: usize = crate::kernels::attention::MAX_SEQ;

// Keep the four boxed enums and their matching arms in lockstep. Generic
// uses the unified runner, so some operations need a separate expression for
// it. Leave executor-specific behavior in explicit matches at the call sites.
macro_rules! define_graph_backends {
    (
        Generic($runner:ty, $gstate:ty, $gscratch:ty, $gsnapshot:ty),
        $(
            $(#[$attr:meta])*
            $variant:ident($executor:ty, $state_ty:ty, $scratch_ty:ty, $snapshot_ty:ty),
        )+
    ) => {
        enum GraphBackend {
            Generic(Box<$runner>),
            $($(#[$attr])* $variant(Box<$executor>),)+
        }

        enum GraphStateInner {
            Generic(Box<$gstate>),
            $($(#[$attr])* $variant(Box<$state_ty>),)+
        }

        enum GraphScratchInner {
            Generic(Box<$gscratch>),
            $($(#[$attr])* $variant(Box<$scratch_ty>),)+
        }

        #[derive(Clone)]
        enum GraphSnapshotInner {
            Generic(Box<$gsnapshot>),
            $($(#[$attr])* $variant(Box<$snapshot_ty>),)+
        }

        macro_rules! dispatch_inner {
            ($kind:ident, $value:expr, |$item:ident| $body:expr) => {
                match $value {
                    $kind::Generic($item) => $body,
                    $($(#[$attr])* $kind::$variant($item) => $body,)+
                }
            };
        }

        macro_rules! dispatch_backend {
            ($value:expr, |$exec:ident| $body:expr) => {
                dispatch_inner!(GraphBackend, $value, |$exec| $body)
            };
            (
                $value:expr,
                generic: |$g:ident| $gbody:expr,
                other: |$exec:ident| $obody:expr
            ) => {
                match $value {
                    GraphBackend::Generic($g) => $gbody,
                    $($(#[$attr])* GraphBackend::$variant($exec) => $obody,)+
                }
            };
        }

        macro_rules! map_backend_to {
            (
                $value:expr, $out:ident,
                generic: |$g:ident| $gbody:expr,
                other: |$exec:ident| $obody:expr
            ) => {
                match $value {
                    GraphBackend::Generic($g) => $out::Generic(Box::new($gbody)),
                    $(
                        $(#[$attr])*
                        GraphBackend::$variant($exec) => {
                            $out::$variant(Box::new($obody))
                        }
                    )+
                }
            };
        }

        macro_rules! map_state_to_snapshot {
            ($value:expr, |$s:ident| $body:expr) => {
                match $value {
                    GraphStateInner::Generic($s) => {
                        GraphSnapshotInner::Generic(Box::new($body))
                    }
                    $(
                        $(#[$attr])*
                        GraphStateInner::$variant($s) => {
                            GraphSnapshotInner::$variant(Box::new($body))
                        }
                    )+
                }
            };
        }

        // Restore pairs a state with a snapshot. Prefix copy pairs two states.
        macro_rules! dispatch_state_pair {
            (
                $dst:expr, $kind:ident => $src:expr,
                |$d:ident, $s:ident| $body:expr, mismatch: $err:literal
            ) => {
                match ($dst, $src) {
                    (GraphStateInner::Generic($d), $kind::Generic($s)) => $body,
                    $(
                        $(#[$attr])*
                        (GraphStateInner::$variant($d), $kind::$variant($s)) => $body,
                    )+
                    _ => bail!($err),
                }
            };
        }

        macro_rules! dispatch_triple {
            (
                $backend:expr, $state:expr, $scratch:expr,
                generic: |$g:ident, $gst:ident, $gsc:ident| $gbody:expr,
                other: |$exec:ident, $st:ident, $b:ident| $obody:expr,
                mismatch: $err:literal
            ) => {
                match ($backend, $state, $scratch) {
                    (
                        GraphBackend::Generic($g),
                        GraphStateInner::Generic($gst),
                        GraphScratchInner::Generic($gsc),
                    ) => $gbody,
                    $(
                        $(#[$attr])*
                        (
                            GraphBackend::$variant($exec),
                            GraphStateInner::$variant($st),
                            GraphScratchInner::$variant($b),
                        ) => $obody,
                    )+
                    _ => bail!($err),
                }
            };
        }
    };
}

define_graph_backends! {
    Generic(LoadedGraph, GenericGraphState, GenericGraphScratch, GenericGraphSnapshot),
    Gemma4(Gemma4GraphExec, Gemma4GraphState,
           Gemma4GraphBatchScratch, Gemma4GraphSnapshot),
    Glimmer(GlimmerGraphExec, GlimmerGraphState,
            GlimmerGraphBatchScratch, GlimmerGraphSnapshot),
    Glm53(Glm53GraphExec, Glm53GraphState,
          Glm53GraphBatchScratch, Glm53GraphSnapshot),
    Ds4(Ds4GraphExec, Ds4GraphState, Ds4GraphBatchScratch, Ds4GraphSnapshot),
    Qwen4Exp(Qwen4ExpGraphExec, Qwen4ExpGraphState,
             Qwen4ExpGraphBatchScratch, Qwen4ExpGraphSnapshot),
    Inkling2(Inkling2GraphExec, Inkling2GraphState,
             Inkling2GraphBatchScratch, Inkling2GraphSnapshot),
    #[cfg(target_os = "linux")]
    Mistral5(Mistral5GraphExec, Mistral5GraphState,
             Mistral5GraphBatchScratch, Mistral5GraphSnapshot),
}

/// Immutable weights and compiled schedule for a declarative `lily-graph.json` model.
pub struct GraphModel {
    backend: GraphBackend,
    spec: ModelGraphSpec,
    max_seq: usize,
    prefill_chunk: usize,
    gpu_decode: bool,
    gpu_batch: bool,
    verify_batch_rows: usize,
}

impl GraphModel {
    /// Loaded declarative graph specification.
    pub fn spec(&self) -> &ModelGraphSpec {
        &self.spec
    }
}

impl ModelState for GraphModel {
    type State = GraphState;
    type Scratch = GraphScratch;
}

impl LanguageModel for GraphModel {
    const MODEL_ID: &'static str = ARCH;
    const KERNEL_CONTEXT: usize = crate::graph_ir::glimmer_exec::CONTEXT;

    fn served_id(path: &Path) -> &'static str {
        loading::served_id(path)
    }

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        loading::gguf_stop_ids(g)
    }

    fn load(ctx: &MetalContext, dir: &Path, options: &LoadOptions) -> Result<Self> {
        Self::load_locked(ctx, dir, options, crate::instance::acquire)
    }

    fn max_position_embeddings(&self) -> usize {
        self.max_seq
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        dispatch_backend!(
            &self.backend,
            generic: |graph| graph.spec.dims.eos_token_ids.clone(),
            other: |exec| exec.eos_token_ids()
        )
    }

    fn vocab_size(&self) -> usize {
        dispatch_backend!(
            &self.backend,
            generic: |graph| graph.spec.dims.vocab_size,
            other: |exec| exec.vocab_size()
        )
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<GraphState> {
        session::new_state(self, ctx, capacity)
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<GraphScratch> {
        session::new_scratch_with_capacity(self, ctx, capacity_tokens)
    }

    fn prepare_step_inputs(
        &self,
        state: &mut GraphState,
        scratch: &GraphScratch,
        token: u32,
    ) -> Result<()> {
        decode::prepare_step_inputs(self, state, scratch, token)
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &GraphState,
        scratch: &GraphScratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        decode::encode_decode_step(self, ctx, state, scratch, slot_in, slot_out, draw)
    }
}

mod decode;
mod loading;
mod memory;
mod prefill;
mod scheduling;
mod session;
mod speculation;

#[cfg(test)]
pub(crate) use self::loading::gemma4_served_id_of;
pub use self::session::{GraphScratch, GraphSnapshot, GraphState};
