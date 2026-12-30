//! Constrained decoding: which tokens the next draw may return.
//!
//! The engine knows a constraint only as a source of token masks
//! ([`TokenConstraint`]). What it enforces, and the grammar library behind
//! it, is the caller's (the server compiles a request's `response_format`).
//!
//! A mask depends on every token before it, so a constrained generation
//! decodes one token at a time with nothing committed ahead, and does not
//! speculate. See [`crate::generate::GenerateOptions::constraint`].

use std::cell::RefCell;

use anyhow::{Context as _, Result};

use crate::kernels::sample::{SamplerScratch, SamplingParams};

/// The state of one generation's constraint.
pub trait TokenConstraint: Send {
    /// The ids the next token may be, as bit `id % 32` of word `id / 32`, or
    /// `None` where any token may come (inside a reasoning block). At least
    /// one bit is set: the end of the constrained text is a stop token.
    fn mask(&self) -> Option<&[u32]>;

    /// Moves past `token`, drawn or inserted, which the generation goes on
    /// from, to the mask of the token after it. A stop token that ends the
    /// generation is not reported. After an error there is no mask to go on
    /// with, and the generation must end.
    fn accept(&mut self, token: u32) -> Result<()>;
}

/// A generation's constraint as the decode loops share it.
pub type SharedConstraint = RefCell<Box<dyn TokenConstraint>>;

/// Prepares the next draw: writes the constraint's mask into `sampler` and
/// returns `params` with [`SamplingParams::masked`] set to match. Without a
/// constraint `params` comes back as it is and `sampler` is not touched.
/// Call it right before the pass that draws is encoded, with the GPU idle.
pub fn arm(
    constraint: Option<&SharedConstraint>,
    sampler: Option<&SamplerScratch>,
    params: &SamplingParams,
) -> Result<SamplingParams> {
    let Some(constraint) = constraint else { return Ok(*params) };
    let constraint = constraint.borrow();
    let mask = constraint.mask();
    if let Some(mask) = mask {
        sampler.context("this model cannot mask its draws")?.set_mask(mask)?;
    }
    Ok(SamplingParams { masked: mask.is_some(), ..*params })
}

/// Reports `tokens` to the constraint, if there is one.
pub fn accept(constraint: Option<&SharedConstraint>, tokens: &[u32]) -> Result<()> {
    if let Some(constraint) = constraint {
        let mut constraint = constraint.borrow_mut();
        for &token in tokens {
            constraint.accept(token)?;
        }
    }
    Ok(())
}
