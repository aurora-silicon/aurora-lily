//! Read back a completed DFlash2 block. Keep confidence trimming and the
//! verifier's record of sampled proposals in lockstep across model families.

use super::gate_dflash2_proposals_with_cost;
use crate::tensor::{DType, Tensor};
use anyhow::{Result, ensure};

/// Relative to a single target row. The first proposal can cost more than
/// subsequent ones when it changes which verifier kernels run.
#[derive(Clone, Copy)]
pub(crate) struct VerifyCost {
    pub first: f32,
    pub marginal: f32,
}

impl VerifyCost {
    /// The original Qwen4 cost curve, also the fallback without a calibration.
    pub const DEFAULT: Self = Self { first: 1.16, marginal: 0.16 };
}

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

    /// A disabled gate does not need initialized selector probabilities.
    pub fn read(&self, n: usize, gate: Option<VerifyCost>) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        ensure!(
            self.tokens.dtype() == DType::U32
                && n <= self.tokens.numel().saturating_sub(self.start),
            "invalid DFlash2 token buffer for {n} proposals"
        );
        let ids: &[u32] = bytemuck::cast_slice(self.tokens.raw_bytes());
        let tokens = ids[self.start..self.start + n].to_vec();
        let Some(cost) = gate else { return Ok(tokens) };
        ensure!(
            self.probs.dtype() == DType::F32 && n <= self.probs.numel(),
            "invalid DFlash2 probability buffer for {n} proposals"
        );
        let probs: &[f32] = bytemuck::cast_slice(self.probs.raw_bytes());
        Ok(gate_dflash2_proposals_with_cost(
            tokens,
            &probs[..n],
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
#[path = "../../tests/unit/dflash2/proposals.rs"]
mod tests;
