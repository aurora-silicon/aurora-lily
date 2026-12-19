//! Read back a completed DFlash2 block or MTP chain. Keep confidence trimming and the
//! verifier's record of sampled proposals in lockstep across model families.

use crate::dflash2::gate_dflash2_proposals_with_cost;
use crate::tensor::{DType, Tensor};
use anyhow::{Result, ensure};

pub(crate) use super::calibration::VerifyCost;

/// Some targets share the draft token buffer with the anchor in slot zero.
/// Probabilities always start at slot zero. Borrow the live prefix only after
/// the producer pass has completed and before the next GPU write.
pub(crate) struct Proposals<'a> {
    tokens: &'a Tensor,
    probs: &'a Tensor,
    start: usize,
}

impl<'a> Proposals<'a> {
    pub fn new(tokens: &'a Tensor, probs: &'a Tensor) -> Self {
        Self { tokens, probs, start: 0 }
    }

    pub fn after_anchor(tokens: &'a Tensor, probs: &'a Tensor) -> Self {
        Self { tokens, probs, start: 1 }
    }

    fn ids(&self, n: usize) -> Result<&[u32]> {
        ensure!(
            self.tokens.dtype() == DType::U32
                && n <= self.tokens.numel().saturating_sub(self.start),
            "invalid draft token buffer for {n} proposals"
        );
        let ids: &[u32] = bytemuck::cast_slice(self.tokens.raw_bytes());
        Ok(&ids[self.start..self.start + n])
    }

    fn scores(&self, n: usize) -> Result<&[f32]> {
        ensure!(
            self.probs.dtype() == DType::F32 && n <= self.probs.numel(),
            "invalid draft probability buffer for {n} proposals"
        );
        let probs: &[f32] = bytemuck::cast_slice(self.probs.raw_bytes());
        Ok(&probs[..n])
    }

    /// MTP policies see exactly the live chain, without allocating temporary
    /// vectors for unused slots or duplicating selector probabilities.
    pub fn stage_chain(
        &self,
        n: usize,
        staged: &mut Vec<u32>,
        select: impl FnOnce(&[u32], &[f32]) -> Vec<u32>,
    ) -> Result<Vec<u32>> {
        staged.clear();
        if n == 0 {
            return Ok(Vec::new());
        }
        let kept = select(self.ids(n)?, self.scores(n)?);
        staged.extend_from_slice(&kept);
        Ok(kept)
    }

    /// A disabled gate does not need initialized selector probabilities.
    pub fn read(&self, n: usize, gate: Option<VerifyCost>) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let tokens = self.ids(n)?.to_vec();
        let Some(cost) = gate else { return Ok(tokens) };
        Ok(gate_dflash2_proposals_with_cost(
            tokens,
            self.scores(n)?,
            cost.first,
            cost.marginal,
            false,
        ))
    }

    /// Only these tokens may reuse the assistant's distributions. Clear
    /// stale proposals even for an empty block or a failed read.
    pub fn stage(
        &self,
        n: usize,
        gate: Option<VerifyCost>,
        staged: &mut Vec<u32>,
    ) -> Result<Vec<u32>> {
        staged.clear();
        let kept = self.read(n, gate)?;
        staged.extend_from_slice(&kept);
        Ok(kept)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/proposals.rs"]
mod tests;

/// Queue a GPU-selected draft before reading the verifier on the host.
/// The next pass may read the draws but must leave them intact. The caller
/// retains both handles for profiling and for finishing speculation.
pub(crate) fn queue_draft<'a>(
    verify: crate::metal::PendingPass<'a>,
    draft: crate::metal::EncodedPass<'a>,
    draws: &Tensor,
    rows: usize,
    committed: impl FnOnce(),
) -> Result<(crate::metal::CompletedPass, Vec<u32>, crate::metal::PendingPass<'a>)> {
    let pending = draft.commit()?;
    committed();
    let done = verify.wait_retain_polled()?;
    let tokens = draws.view(0, &[rows])?.to_u32()?;
    Ok((done, tokens, pending))
}
