//! Unified, composable per-engine scratch substrate shared across `GraphModel`
//! backends.
//!
//! [`GraphScratchCore`] (also exported as [`UnifiedScratch`]) owns the common
//! single-step token/logit buffers, continuous-batching I/O buffers,
//! single-session and per-slot sampler scratch state, and lazily allocated
//! multimodal encoder workspace. Centralizing these fields implements
//! [`ScratchApi`], [`BatchScratch`], `resize_session_slots`, and
//! `move_sampler_counts` once instead of repeating them in every executor.

use anyhow::{Result, ensure};

use crate::engine::rows::{BatchScratch, Buffers};
use crate::engine::scheduling::{resize_slots, swap_session_sampler};
use crate::engine::{CountsSlot, ScratchApi};
use crate::graph_ir::vision::MultimodalScratch;
use crate::kernels::sample::SamplerScratch;
use crate::metal::MetalContext;
use crate::tensor::{DType, Tensor};

/// Alias naming the shared per-engine scratch core when used directly as a
/// standalone scratch container.
#[allow(dead_code)]
pub(crate) type UnifiedScratch = GraphScratchCore;

/// Shared per-engine scratch buffers, sampler slots, and lazy multimodal
/// encoder scratch composed by `GraphModel` executors.
pub(crate) struct GraphScratchCore {
    /// Vocabulary size for logits and dynamically allocated session samplers.
    pub(crate) vocab: usize,
    /// Configured maximum batch rows (logical slot limit for auto-growth).
    pub(crate) max_batch: usize,
    /// `U32 [1]`: single-token decode output slot written by the sampler.
    pub(crate) next_token: Tensor,
    /// `F32 [vocab]`: single-step logits view (row 0 of [`Self::batch_logits`]).
    pub(crate) logits: Tensor,
    /// `U32 [max_batch]`: packed input token IDs for batched decode steps.
    pub(crate) batch_tokens: Tensor,
    /// `F32 [max_batch, vocab]`: packed output logits for batched decode steps.
    pub(crate) batch_logits: Tensor,
    /// `U32 [max_batch]`: packed sampled output tokens for batched decode steps.
    pub(crate) batch_draws: Tensor,
    /// Primary single-session sampler scratch (repetition penalty histogram).
    pub(crate) sampler: SamplerScratch,
    /// Per-slot sampler scratches for continuous batching and session rotation.
    pub(crate) session_samplers: Vec<SamplerScratch>,
    /// Lazily allocated multimodal encoder workspace (zero VRAM on text runs).
    pub(crate) vision: MultimodalScratch,
}

impl GraphScratchCore {
    /// Allocates the shared scratch buffers for `vocab` logits and up to
    /// `max_batch` batched rows.
    ///
    /// [`Self::logits`] aliases row 0 of [`Self::batch_logits`] to avoid
    /// duplicating a vocabulary-sized buffer. [`Self::vision`] starts empty and
    /// allocates no GPU memory until a multimodal encoder is invoked.
    #[allow(dead_code)]
    pub(crate) fn new(
        ctx: &MetalContext,
        vocab: usize,
        max_batch: usize,
    ) -> Result<Self> {
        ensure!(vocab > 0, "scratch vocab size must be greater than 0");
        let batch_cap = max_batch.max(1);
        let next_token = Tensor::zeros(ctx, &[1], DType::U32)?;
        let batch_tokens = Tensor::zeros(ctx, &[batch_cap], DType::U32)?;
        let batch_logits = Tensor::zeros(ctx, &[batch_cap, vocab], DType::F32)?;
        let batch_draws = Tensor::zeros(ctx, &[batch_cap], DType::U32)?;
        let logits = batch_logits.view(0, &[vocab])?;
        let sampler = SamplerScratch::new(ctx, vocab)?;
        Ok(Self {
            vocab,
            max_batch,
            next_token,
            logits,
            batch_tokens,
            batch_logits,
            batch_draws,
            sampler,
            session_samplers: Vec::new(),
            vision: MultimodalScratch::new(),
        })
    }

    /// Composes a [`GraphScratchCore`] from already-allocated buffers when an
    /// executor wraps pre-existing scratch storage.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        vocab: usize,
        max_batch: usize,
        next_token: Tensor,
        logits: Tensor,
        batch_tokens: Tensor,
        batch_logits: Tensor,
        batch_draws: Tensor,
        sampler: SamplerScratch,
    ) -> Self {
        Self {
            vocab,
            max_batch,
            next_token,
            logits,
            batch_tokens,
            batch_logits,
            batch_draws,
            sampler,
            session_samplers: Vec::new(),
            vision: MultimodalScratch::new(),
        }
    }

    /// Ensures [`Self::session_samplers`] holds exactly `slots` entries,
    /// truncating excess slots without reallocating retained samplers.
    #[allow(dead_code)]
    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        slots: usize,
    ) -> Result<()> {
        let vocab = self.vocab;
        resize_slots(&mut self.session_samplers, slots, || {
            SamplerScratch::new(ctx, vocab)
        })
    }

    /// Moves a request's repetition-penalty histogram between `from` and `to`
    /// by O(1) swap with no buffer copy.
    ///
    /// When `to` names a batch slot within [`Self::max_batch`] that has not
    /// been allocated yet, [`Self::session_samplers`] grows to include it.
    #[allow(dead_code)]
    pub(crate) fn move_sampler_counts(
        &mut self,
        ctx: &MetalContext,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        if let CountsSlot::Batch(i) = to
            && i >= self.session_samplers.len()
            && i < self.max_batch
        {
            self.resize_session_slots(ctx, i + 1)?;
        }
        swap_session_sampler(&mut self.sampler, &mut self.session_samplers, from, to)
    }

    /// Resets per-request sampler state (repetition histogram) when idle.
    #[allow(dead_code)]
    pub(crate) fn begin_request(&self) {
        self.sampler.reset_counts();
    }

    /// Total GPU bytes held by the core token, logit, and draw buffers.
    #[allow(dead_code)]
    pub(crate) fn io_bytes(&self) -> usize {
        self.next_token.byte_len()
            + self.batch_tokens.byte_len()
            + self.batch_logits.byte_len()
            + self.batch_draws.byte_len()
    }
}

impl ScratchApi for GraphScratchCore {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn logits(&self) -> &Tensor {
        &self.logits
    }

    fn begin_request(&self) {
        self.sampler.reset_counts();
    }

    fn sampler(&self, slot: CountsSlot) -> Option<&SamplerScratch> {
        match slot {
            CountsSlot::Engine => Some(&self.sampler),
            CountsSlot::Batch(i) => self.session_samplers.get(i),
        }
    }
}

impl BatchScratch for GraphScratchCore {
    fn buffers(&self) -> Buffers<'_> {
        Buffers {
            tokens: &self.batch_tokens,
            logits: &self.batch_logits,
            draws: &self.batch_draws,
        }
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.session_samplers.get(slot)
    }
}
