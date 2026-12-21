//! Inkling 2 engine policies that depend on memory pressure or on the
//! environment: how much automatic ANE prefill may take under a memory
//! limit, who sets the DFlash2 verify depth, and the verify cost DFlash2's
//! confidence gate prices proposals with.

use std::sync::OnceLock;

use crate::dflash2::VerifyCost;

/// `LILY_DFLASH2_SELF_GATE`: `1` lets DFlash2's confidence gate alone set
/// the verify depth on every load, `0` hands it to `AdaptiveDepth` on every
/// load. Unset, the load decides ([`dflash2_self_gates`]).
pub(crate) const SELF_GATE_ENV: &str = "LILY_DFLASH2_SELF_GATE";

/// `LILY_VERIFY_COST=first,marginal`: the verify cost curve DFlash2's
/// confidence gate uses instead of [`VerifyCost::INKLING`] or a tuned one.
pub(crate) const VERIFY_COST_ENV: &str = "LILY_VERIFY_COST";

/// A value of [`SELF_GATE_ENV`]: `Some(on)` for a recognised setting.
pub(crate) fn self_gate_setting(value: Option<&str>) -> Option<bool> {
    let v = value?.trim();
    let is = |words: &[&str]| words.iter().any(|w| v.eq_ignore_ascii_case(w));
    if is(&["1", "on", "true", "yes"]) {
        Some(true)
    } else if is(&["0", "off", "false", "no"]) {
        Some(false)
    } else {
        None
    }
}

/// [`SELF_GATE_ENV`] as set when first asked; an unrecognised value counts
/// as unset and is reported once.
pub(crate) fn self_gate_env() -> Option<bool> {
    static SETTING: OnceLock<Option<bool>> = OnceLock::new();
    *SETTING.get_or_init(|| {
        let value = std::env::var(SELF_GATE_ENV).ok()?;
        let setting = self_gate_setting(Some(&value));
        if setting.is_none() {
            eprintln!(
                "inkling2: ignoring {SELF_GATE_ENV}={value:?}: \
                 expected 0/1 (or on/off, true/false, yes/no)"
            );
        }
        setting
    })
}

/// Whether DFlash2's confidence gate alone sets the verify depth, so the
/// generator drafts at its maximum depth instead of `AdaptiveDepth`'s.
///
/// The gate prices each extra proposal with a fixed [`VerifyCost`] measured
/// with every expert resident. When routed experts stream from SSD or a
/// memory limit caps their slab, a wider verify also touches more experts
/// that may miss, and the fixed curve keeps the depth at its maximum however
/// slow those steps get. `AdaptiveDepth` then sets the depth from measured
/// step times, with the gate still trimming proposals below it. `overridden`
/// is [`SELF_GATE_ENV`]; the draft gate itself (`LILY_DRAFT_GATE`) must be on.
pub(crate) fn dflash2_self_gates(
    use_dflash2: bool,
    draft_gate: bool,
    memory_bound: bool,
    overridden: Option<bool>,
) -> bool {
    use_dflash2 && draft_gate && overridden.unwrap_or(!memory_bound)
}

/// A [`VERIFY_COST_ENV`] value `first,marginal`, both finite and positive.
pub(crate) fn parse_verify_cost(value: &str) -> Option<VerifyCost> {
    let (first, marginal) = value.split_once(',')?;
    let first: f32 = first.trim().parse().ok()?;
    let marginal: f32 = marginal.trim().parse().ok()?;
    let ok = |v: f32| v.is_finite() && v > 0.0;
    (ok(first) && ok(marginal)).then_some(VerifyCost { first, marginal })
}

/// [`VERIFY_COST_ENV`] as set when first asked; a malformed value counts as
/// unset and is reported once.
pub(crate) fn verify_cost_env() -> Option<VerifyCost> {
    static COST: OnceLock<Option<VerifyCost>> = OnceLock::new();
    *COST.get_or_init(|| {
        let value = std::env::var(VERIFY_COST_ENV).ok()?;
        let cost = parse_verify_cost(&value);
        if cost.is_none() {
            eprintln!(
                "inkling2: ignoring {VERIFY_COST_ENV}={value:?}: expected two finite \
                 positive numbers, first,marginal"
            );
        }
        cost
    })
}

/// The cost curve DFlash2's gate uses, or `None` with the gate off. An
/// explicit `overridden` curve wins over a tuned one (`tuned`), which wins
/// over [`VerifyCost::INKLING`].
pub(crate) fn proposal_gate(
    draft_gate: bool,
    overridden: Option<VerifyCost>,
    tuned: Option<VerifyCost>,
) -> Option<VerifyCost> {
    draft_gate.then(|| overridden.or(tuned).unwrap_or(VerifyCost::INKLING))
}

#[cfg(target_os = "linux")]
/// What automatic ANE prefill may take under a memory limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AneBudget {
    /// Load ANE prefill with at most this many bytes (`None`: no limit).
    Load(Option<u64>),
    /// Leave ANE prefill out: it would leave fewer than 75% of the routed
    /// experts resident.
    Skip,
}

#[cfg(target_os = "linux")]
/// Memory figures of a load under `--memory-limit-gb`, for [`LoadMemory::ane_budget`].
pub(crate) struct LoadMemory {
    pub(crate) limit: u64,
    /// Resident already: Vulkan allocations and ANE memory outside Vulkan.
    pub(crate) used: u64,
    pub(crate) recurrent: u64,
    pub(crate) checkpoints: u64,
    pub(crate) bytes_per_token: u64,
    /// For routed experts streaming from SSD: the bytes of all of them and
    /// of the smallest slab.
    pub(crate) streaming: Option<(u64, u64)>,
}

#[cfg(target_os = "linux")]
impl LoadMemory {
    /// Scratch kept free besides the session.
    const SCRATCH: u64 = 512 << 20;

    /// A session of `tokens` tokens with its checkpoints.
    fn session(&self, tokens: u64) -> u64 {
        self.recurrent
            .saturating_mul(1 + self.checkpoints)
            .saturating_add(tokens.saturating_mul(self.bytes_per_token))
    }

    /// The budget of ANE prefill. A third of the spare memory (up to
    /// 1.5 GiB) when experts stream, half of it (up to 2 GiB) otherwise.
    ///
    /// Automatic ANE prefill (`auto`) on a streaming load must also leave at
    /// least 75% of the routed experts resident, with room for a 4096-token
    /// session. The ANE memory comes out of that same room, so the budget is
    /// capped at what lies above the 75% mark: comparing the room before
    /// ANE takes its share would let a load that passes the check end up
    /// below it. Without any room above the mark ANE is skipped.
    pub(crate) fn ane_budget(&self, auto: bool) -> AneBudget {
        let min_slab = self.streaming.map_or(0, |(_, slab)| slab);
        let spare = self.limit.saturating_sub(
            self.used
                .saturating_add(self.session(512))
                .saturating_add(Self::SCRATCH)
                .saturating_add(min_slab),
        );
        let budget = if self.streaming.is_some() {
            (spare / 3).min(1536 << 20)
        } else {
            (spare / 2).min(2048 << 20)
        };
        let Some((experts, _)) = self.streaming.filter(|_| auto) else {
            return AneBudget::Load(Some(budget));
        };
        let room = self.limit.saturating_sub(
            self.used.saturating_add(self.session(4096)).saturating_add(Self::SCRATCH),
        );
        let resident_floor = experts.saturating_mul(3).div_ceil(4);
        match room.checked_sub(resident_floor) {
            Some(above) if above > 0 => AneBudget::Load(Some(budget.min(above))),
            _ => AneBudget::Skip,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/inkling2/policy.rs"]
mod tests;
