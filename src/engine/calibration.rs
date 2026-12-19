//! Measured verifier policy. The device gate controls scratch allocation at
//! load. Proposal gating uses the cost curve for the loaded graph at decode.

pub const WIDE_VERIFY_MIN_RAM: u64 = 48 << 30;

pub(crate) fn wide_verify_ok(
    memory_limit: Option<u64>,
    recommended_working_set: u64,
) -> bool {
    memory_limit.is_none() && recommended_working_set >= WIDE_VERIFY_MIN_RAM
}

/// Relative to a single target row. The first proposal can cost more than
/// subsequent ones when it changes which verifier kernels run.
#[derive(Clone, Copy)]
pub(crate) struct VerifyCost {
    pub first: f32,
    pub marginal: f32,
}

impl VerifyCost {
    /// Preserve each backend's gating eligibility and measured fallback.
    pub fn gate(
        self,
        enabled: bool,
        head: Option<&crate::dflash2::DFlash2Weights>,
    ) -> Option<Self> {
        enabled.then(|| head.and_then(|d| d.verify_cost).unwrap_or(self))
    }

    pub const DENSE: Self = Self { first: 1.06, marginal: 0.06 };
    pub const INKLING: Self = Self { first: 1.07, marginal: 0.07 };
    pub const LARGE_MOE: Self = Self { first: 1.32, marginal: 0.24 };
    /// The original Qwen4 cost curve, also the fallback without a calibration.
    pub const DEFAULT: Self = Self { first: 1.16, marginal: 0.16 };
}
