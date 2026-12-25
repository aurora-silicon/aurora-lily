//! Measured verifier policy. The device gate controls scratch allocation at
//! load. Proposal gating uses the cost curve for the loaded graph at decode.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub const WIDE_VERIFY_MIN_RAM: u64 = 48 << 30;

static M5_ULTRA_DEFAULT: AtomicBool = AtomicBool::new(false);

/// Records that a DFlash2 model is running on an 80-core Apple M5 Ultra
/// (`G17D`) so [`VerifyCost::gate`] selects [`VerifyCost::M5_ULTRA`] in place
/// of [`VerifyCost::DEFAULT`] when no explicit calibration override is active.
pub(crate) fn note_m5_ultra(is_m5_ultra: bool) {
    if is_m5_ultra {
        M5_ULTRA_DEFAULT.store(true, Ordering::Relaxed);
    }
}

fn parse_verify_cost_env(raw: &str) -> Option<VerifyCost> {
    let (first, marginal) = raw.split_once(',')?;
    let first: f32 = first.trim().parse().ok()?;
    let marginal: f32 = marginal.trim().parse().ok()?;
    (first.is_finite() && marginal.is_finite() && first > 0.0 && marginal >= 0.0)
        .then_some(VerifyCost { first, marginal })
}

fn verify_cost_env() -> Option<VerifyCost> {
    static OVERRIDE: OnceLock<Option<VerifyCost>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("LILY_VERIFY_COST")
            .ok()
            .as_deref()
            .and_then(parse_verify_cost_env)
    })
}

pub(crate) fn wide_verify_ok(
    memory_limit: Option<u64>,
    recommended_working_set: u64,
) -> bool {
    memory_limit.is_none() && recommended_working_set >= WIDE_VERIFY_MIN_RAM
}

/// Relative to a single target row. The first proposal can cost more than
/// subsequent ones when it changes which verifier kernels run.
#[derive(Clone, Copy, Debug, PartialEq)]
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
        enabled.then(|| {
            if let Some(cost) = verify_cost_env() {
                return cost;
            }
            if let Some(cost) = head.and_then(|d| d.verify_cost) {
                return cost;
            }
            if M5_ULTRA_DEFAULT.load(Ordering::Relaxed) && self == Self::DEFAULT {
                return Self::M5_ULTRA;
            }
            self
        })
    }

    pub const DENSE: Self = Self { first: 1.06, marginal: 0.06 };
    pub const INKLING: Self = Self { first: 1.07, marginal: 0.07 };
    pub const LARGE_MOE: Self = Self { first: 1.32, marginal: 0.24 };
    /// Measured 80-core M5 Ultra (`G17D`) Qwen4-35B-A3B DFlash2 cost curve
    /// (2026-12-25): `m = 5..8` marginal verify cost flattens to ~4–6% per
    /// extra token, so `DEFAULT` (`0.16`) over-trimmed 85–90% accepted chains.
    pub const M5_ULTRA: Self = Self { first: 1.09, marginal: 0.08 };
    /// The original Qwen4 cost curve, also the fallback without a calibration.
    pub const DEFAULT: Self = Self { first: 1.16, marginal: 0.16 };
}
