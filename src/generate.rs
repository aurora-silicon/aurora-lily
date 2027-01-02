//! Checkpoint tokenization and the pipelined decode loop.
//!
//! The loop keeps one decode pass in flight while it encodes the next, and
//! commits the encoded pass only once the host has seen the token it consumes
//! (some models stage per-token host inputs, see
//! [`LanguageModel::prepare_step_inputs`]). Tokens are delivered to a callback
//! as they are drawn, so callers stream them and can stop early.
//!
//! A caller can also have recurrent-state checkpoints taken along the way
//! ([`DecodeCheckpointer`], [`Generator::generate_checkpointed`]): when one
//! is due, the loop lets its pipeline drain for one step, so that nothing is
//! in flight and no speculative step is pending, and hands the caller the
//! state at rest.
//!
//! A generation can carry thinking controls ([`crate::thinking`]): tokens
//! the control inserts are emitted and fed like drawn ones. Where it acts,
//! the loop comes to rest as for a checkpoint (nothing in flight, no
//! speculative step pending), feeds what was inserted the way a prompt is
//! fed ([`crate::engine::Prefill::prefill`]), and carries on from the last inserted
//! token, re-proposing with the draft head as after the prefill.

use std::cell::{Cell, RefCell};
use std::path::Path;

use anyhow::{Result, ensure};

use crate::chat::Conversation;
use crate::constraint::{self, SharedConstraint};
use crate::engine::{
    CountsSlot, DecodeStateApi, Draw, LanguageModel, ScratchApi, submit_decode,
};
use crate::kernels::sample::{SamplingParams, samples};
use crate::spec::control::{
    DraftPolicy, MAX_COPY, NARROW_COPY, PlannedProposals, ProposalSource,
    SpecController, TextCodec, VerifiedPrefix, adaptive_depth_env, context_copy_env,
    trace_spec_env, verified_prefix,
};

use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::thinking::{Action, ThinkingControl};
pub use crate::tokenizer::Thinking;
use crate::tokenizer::Tokenizer;

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A configured stop token was drawn (it is the last token returned).
    StopToken,
    /// `max_tokens` tokens were drawn.
    Length,
    /// The token callback asked to stop (stop string, client gone, ...).
    Callback,
}

pub struct Generation {
    pub tokens: Vec<u32>,
    pub finish: FinishReason,
    /// Number of prompt and generated tokens actually fed into the state
    /// (the final generated token is drawn but never fed).
    pub fed: usize,
    /// Speculative decoding: draft tokens verified and accepted.
    pub drafted: usize,
    pub accepted: usize,
}

fn ends_with_stop_token(tokens: &[u32], stop_tokens: &[u32]) -> bool {
    tokens.last().is_some_and(|token| stop_tokens.contains(token))
}

/// One generation's settings.
pub struct GenerateOptions<'a> {
    pub max_tokens: usize,
    pub sampling: &'a SamplingParams,
    /// Ids that end the generation, in addition to the tokenizer's.
    pub stop_tokens: &'a [u32],
    /// Ignore the model/tokenizer EOS stop tokens (`Generator::stop_tokens`)
    /// and keep decoding until `max_tokens`, a caller stop token in
    /// `stop_tokens`, or the callback stops the generation.
    pub ignore_eos: bool,
    /// Draft tokens per speculative step (capped by the model; `0` decodes
    /// one token per step).
    pub drafts: usize,
    /// The request's thinking controls; `None` decodes exactly as without
    /// them. Behind a `RefCell` because the control outlives one loop: a
    /// batch row moves between the single-session loop and batched steps
    /// with the same control.
    ///
    /// A draw is keyed by `(seed, index)`, and the index is the token's
    /// place in the generation, inserted tokens included: an insertion of
    /// `n` tokens skips `n` indices of the seed's stream. Every loop (plain,
    /// speculative, batched) counts the same way, so a seeded request with
    /// the same controls draws the same tokens whichever loop runs it; it
    /// draws differently from the same request without them past the first
    /// insertion, as it should.
    pub thinking: Option<&'a RefCell<ThinkingControl>>,
    /// What the request's tokens are held to ([`crate::constraint`]). With
    /// one, `drafts` only says whether the draft head is kept in step: the
    /// generation decodes a token at a time ([`Generator::resume`]).
    pub constraint: Option<&'a SharedConstraint>,
}

/// A generation's thinking control with the tokenizer that gives it the
/// text of each token.
pub struct ThinkingHook<'a> {
    pub control: &'a RefCell<ThinkingControl>,
    pub tokenizer: &'a Tokenizer,
}

impl ThinkingHook<'_> {
    /// [`ThinkingControl::decide`] on `token` as it is about to be emitted,
    /// or [`ThinkingControl::decide_stop`] when it is a stop token (`stop`).
    pub fn decide(&self, token: u32, stop: bool) -> Result<Action> {
        // Once the block is closed nothing acts: no decode per token.
        if !self.control.borrow().is_open() {
            return Ok(Action::Keep);
        }
        if stop {
            return Ok(self.control.borrow_mut().decide_stop());
        }
        let text = self.tokenizer.decode(&[token], false)?;
        Ok(self.control.borrow_mut().decide(token, &text))
    }

    /// [`ThinkingControl::may_act_next`].
    pub fn may_act_next(&self) -> bool {
        self.control.borrow().may_act_next()
    }
}

/// Pushes `group`, tokens the thinking control inserted (with, for a close
/// in front of a draw, that draw last), delivering each. A group is emitted
/// whole: a callback that asks to stop (a stop string, a departed client,
/// the batch scheduler's preemption, which resumes the request later) ends
/// the generation after the group, never inside it, so a resumed request
/// never finds half a close. Only `max_tokens` cuts it short. Returns why
/// the generation ends there, if it does.
pub fn push_group(
    tokens: &mut Vec<u32>,
    group: &[u32],
    max_tokens: usize,
    on_token: &mut dyn FnMut(u32) -> Result<bool>,
) -> Result<Option<FinishReason>> {
    let mut finish = None;
    for &token in group {
        if tokens.len() >= max_tokens {
            break;
        }
        tokens.push(token);
        if !on_token(token)? {
            finish.get_or_insert(FinishReason::Callback);
        }
    }
    if tokens.len() >= max_tokens {
        finish.get_or_insert(FinishReason::Length);
    }
    Ok(finish)
}

/// Emits `drawn`, a draw the thinking control acted on (`action` is not
/// [`Action::Keep`]), with what the control inserts: the close and then the
/// draw ([`Action::Before`]), the draw and then the close
/// ([`Action::After`]), or the close alone, the draw (a stop token) dropped
/// ([`Action::Replace`]). Returns why the generation ends, if it does.
pub fn emit_acted(
    action: Action,
    drawn: u32,
    tokens: &mut Vec<u32>,
    max_tokens: usize,
    on_token: &mut dyn FnMut(u32) -> Result<bool>,
) -> Result<Option<FinishReason>> {
    match action {
        Action::Keep => anyhow::bail!("emit_acted with nothing to insert"),
        Action::Before(mut group) => {
            group.push(drawn);
            push_group(tokens, &group, max_tokens, on_token)
        }
        Action::Replace(group) => push_group(tokens, &group, max_tokens, on_token),
        Action::After(group) => {
            tokens.push(drawn);
            let stop = !on_token(drawn)?;
            let rest = push_group(tokens, &group, max_tokens, on_token)?;
            Ok(if stop { Some(FinishReason::Callback) } else { rest })
        }
    }
}

/// Feeds the tokens of `tokens` the state has not fed yet, all but the last
/// (the next step's input), as a prefill without a draw; `base` is the
/// state's position of `tokens[0]`. The state must be at rest. This is how
/// inserted tokens reach the state: exactly as a prompt's would, the draft
/// head's caches included, so the head can propose from the last one
/// ([`crate::engine::Speculation::draft_initial`]) as it does after the prefill.
pub fn feed_inserted<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    state: &mut M::State,
    scratch: &mut M::Scratch,
    tokens: &[u32],
    base: usize,
) -> Result<()> {
    let fed = state
        .pos()
        .checked_sub(base)
        .ok_or_else(|| anyhow::anyhow!("decode state behind its generation"))?;
    let rest = tokens.len().saturating_sub(1);
    ensure!(
        fed <= rest,
        "decode state fed {fed} of {} generated tokens before an insertion",
        tokens.len()
    );
    if fed < rest {
        model.prefill(ctx, state, scratch, &tokens[fed..rest], None)?;
    }
    ensure!(
        state.pos() == base + rest,
        "inserted tokens left the state at {} instead of {}",
        state.pos(),
        base + rest
    );
    Ok(())
}

/// Recurrent-state checkpoints taken during a generation (the session
/// cache's decode checkpoints). Before the loop pipelines the step that
/// would carry the state past a point of rest, it asks [`Self::due`] with
/// the number of tokens the state holds there; on a yes it lets the pipeline
/// drain at that point (no pass in flight, no step parked, no speculative
/// step pending) and calls [`Self::take`].
pub trait DecodeCheckpointer<S: DecodeStateApi> {
    /// Whether a checkpoint is due once the state holds `pos` tokens. It may
    /// be asked more than once for the same `pos` before [`Self::take`] and
    /// must give the same answer each time.
    fn due(&mut self, pos: usize) -> bool;
    /// Takes the checkpoint: `state` is at rest at a position [`Self::due`]
    /// accepted, holding the prompt and every drawn token but the last one
    /// (the next step's input).
    fn take(&mut self, ctx: &MetalContext, state: &S) -> Result<()>;
}

/// Synchronous verifiers have already waited on the pass that wrote
/// `draws`. Read only its live rows and satisfy the same completion contract
/// as a verifier that returns a real draft pass still in flight.
pub(crate) fn completed_verification<'a>(
    ctx: &'a MetalContext,
    draws: &crate::tensor::Tensor,
    rows: usize,
) -> Result<(Vec<u32>, PendingPass<'a>)> {
    let draws = draws.view(0, &[rows])?.to_u32()?;
    Ok((draws, PendingPass::already_done(ctx)))
}

/// What [`speculate`] reports.
pub struct Speculated {
    pub finish: FinishReason,
    pub drafted: usize,
    pub accepted: usize,
}

/// What [`Generator::resume`] reports.
pub struct Resumed {
    pub finish: FinishReason,
    /// Speculative decoding: draft tokens verified and accepted.
    pub drafted: usize,
    pub accepted: usize,
    /// The decode loop ended with a step parked, which then ran on the final
    /// draw: the state has fed every token of `tokens`, and this is what
    /// that step drew (a valid next draw, already counted by the sampler).
    /// `None` when the final draw is not fed.
    pub parked_draw: Option<u32>,
}

/// Speculative decoding through a model's draft head, from a state that has
/// fed everything but the last of `tokens` (the draws so far, all already
/// delivered; the prefill's single draw for a new request). Each step
/// verifies the pending token plus the current drafts in one pass, emits the
/// confirmed prefix and one fresh draw, then rolls back and proposes again.
/// Tokens reach `on_token` as they are confirmed; `is_stop` ends the
/// generation at that token (which is still pushed).
#[allow(clippy::too_many_arguments)]
pub fn speculate<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    state: &mut M::State,
    scratch: &mut M::Scratch,
    params: &SamplingParams,
    drafts: usize,
    max_tokens: usize,
    tokens: &mut Vec<u32>,
    is_stop: &dyn Fn(u32) -> bool,
    on_token: &mut dyn FnMut(u32) -> Result<bool>,
) -> Result<Speculated> {
    model.reset_draft_rng(state);
    speculate_checkpointed(
        ctx, model, state, scratch, params, drafts, max_tokens, tokens, None, None,
        is_stop, None, None, None, on_token,
    )
}

/// [`speculate`] seeded with `prompt_tokens` for zero-compute context-copy
/// n-gram suffix drafting on edit-heavy and repetitive turns.
#[allow(clippy::too_many_arguments)]
pub fn speculate_with_prompt<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    state: &mut M::State,
    scratch: &mut M::Scratch,
    params: &SamplingParams,
    drafts: usize,
    max_tokens: usize,
    tokens: &mut Vec<u32>,
    prompt_tokens: &[u32],
    is_stop: &dyn Fn(u32) -> bool,
    on_token: &mut dyn FnMut(u32) -> Result<bool>,
) -> Result<Speculated> {
    model.reset_draft_rng(state);
    speculate_checkpointed(
        ctx,
        model,
        state,
        scratch,
        params,
        drafts,
        max_tokens,
        tokens,
        Some(prompt_tokens),
        None,
        is_stop,
        None,
        None,
        None,
        on_token,
    )
}

/// Between turns the trunk has committed one complete verifier step and the
/// draft head has already proposed the next block. Restarting the head here
/// can change a seeded sample. Keep the proposals and their controller with
/// this request. The corresponding GPU distributions travel with its sampler.
struct Speculation {
    controller: SpecController,
    proposals: Vec<u32>,
    source: ProposalSource,
    proposals_self_gated: bool,
}

/// The callback can ask to rotate sessions without terminating a partially
/// accepted block. A real stop still takes effect on the exact token.
#[derive(Default)]
pub struct SpeculationTurn {
    requested: Cell<bool>,
    continuation: Cell<Option<Speculation>>,
}

impl SpeculationTurn {
    /// A packed target pass can use these predictions once before it
    /// advances the prefix and invalidates the rest of the continuation,
    /// preserving whether they originated from the suffix-copy drafter
    /// (`ProposalSource::ContextCopy`).
    pub fn into_proposals_with_copy(self) -> (Vec<u32>, bool) {
        self.continuation.into_inner().map_or_else(
            || (Vec::new(), false),
            |s| (s.proposals, s.source == ProposalSource::ContextCopy),
        )
    }

    pub fn yield_after_step(&self) {
        self.requested.set(true);
    }
}

/// A sampled chain consumes draft RNG steps and changes which draws a
/// seed realises. Keep its shape even when a caller resumes at a new limit.
struct DraftBudget {
    max_tokens: usize,
    greedy: bool,
    can_trim: bool,
}

impl DraftBudget {
    /// Even a complete match emits one more draw than the proposal count.
    /// Shorten only where the target reduction is invariant across widths.
    fn allowance(&self, generated: usize) -> usize {
        if self.greedy && self.can_trim {
            self.max_tokens.saturating_sub(generated).saturating_sub(1)
        } else {
            usize::MAX
        }
    }

    /// Before verification the guaranteed progress is one draw, even if
    /// every proposal misses. At the very last draw any greedy verifier
    /// can skip lookahead without changing the current pass's width.
    fn queued_allowance(&self, generated: usize) -> usize {
        let earliest = generated.saturating_add(1);
        if self.greedy && earliest >= self.max_tokens {
            0
        } else {
            self.allowance(earliest)
        }
    }

    /// Maximum `ContextCopy` proposal width allowed for `generated` tokens
    /// emitted so far. In sampled mode (`!greedy`), caps copy proposals to
    /// `MAX_COPY` (or `max_k`) so `DraftDists` stays bounded to neural verify
    /// size; in greedy mode, avoids verifying wide bursts past `max_tokens`.
    fn copy_limit(&self, max_copy: usize, max_k: usize, generated: usize) -> usize {
        copy_limit_for_budget(
            max_copy,
            max_k,
            self.greedy,
            self.can_trim,
            self.max_tokens.saturating_sub(generated).saturating_sub(1),
        )
    }
}

pub(crate) fn copy_limit_for_budget(
    max_copy: usize,
    max_k: usize,
    greedy: bool,
    can_trim: bool,
    remaining: usize,
) -> usize {
    if !greedy {
        return max_copy.min(MAX_COPY).max(max_k);
    }
    if can_trim {
        max_copy.min(remaining)
    } else {
        max_copy.min(remaining.max(MAX_COPY).max(max_k))
    }
}

/// [`speculate`] with decode checkpoints. A step after which one is due
/// completes its verify pass without proposals
/// ([`crate::engine::Speculation::finish_speculation`] without `propose`, as at the end
/// of a generation), so the state is at rest with the accepted rows fed; the
/// checkpoint is taken there and the head proposes afresh for the fresh draw
/// ([`crate::engine::Speculation::draft_initial`], as after the prefill). The emitted
/// tokens are the trunk's draws either way; only the proposals after the
/// restart can differ, which under sampling changes which draws a seed
/// realises, not their distribution.
///
/// With a thinking control, every confirmed row's token is put to it before
/// it is emitted, a stop token too. Where the control acts at row `j`, the
/// step ends there as a generation would (the state keeps the rows before
/// `j`, and row `j`'s token stays the unfed last one when the insertion
/// follows it), the inserted tokens are emitted and fed ([`feed_inserted`]),
/// and the head proposes afresh from the last of them, as after a
/// checkpoint. A sampled `<tool_call>` the control closes thinking in front
/// of is thus fed after the close, never before it, and a stop token it
/// replaces (even one inside the accepted run) is never fed: the run ends
/// at its row.
#[allow(clippy::too_many_arguments)]
fn speculate_checkpointed<M: LanguageModel>(
    ctx: &MetalContext,
    model: &M,
    state: &mut M::State,
    scratch: &mut M::Scratch,
    params: &SamplingParams,
    drafts: usize,
    max_tokens: usize,
    tokens: &mut Vec<u32>,
    prompt_tokens: Option<&[u32]>,
    codec: Option<&dyn TextCodec>,
    is_stop: &dyn Fn(u32) -> bool,
    mut checkpoints: Option<&mut dyn DecodeCheckpointer<M::State>>,
    thinking: Option<&ThinkingHook<'_>>,
    turn: Option<&SpeculationTurn>,
    on_token: &mut dyn FnMut(u32) -> Result<bool>,
) -> Result<Speculated> {
    let max_k = drafts.min(model.max_drafts()).max(1);
    let greedy = !samples(params);
    let max_copy = if greedy {
        model.max_copy_drafts().max(max_k)
    } else {
        model.max_copy_drafts().min(MAX_COPY).max(max_k)
    };
    let budget =
        DraftBudget { max_tokens, greedy, can_trim: model.can_trim_drafts(max_k) };
    // The last drawn token is the one not yet fed: the prefill's draw for a
    // new request, or where a resumed request left off.
    let last =
        *tokens.last().ok_or_else(|| anyhow::anyhow!("speculation without a draw"))?;
    // The state holds the prompt and every draw but the last, here and at
    // every later point of rest: `base` is where the prompt ends.
    let base = state
        .pos()
        .checked_sub(tokens.len() - 1)
        .ok_or_else(|| anyhow::anyhow!("speculation from a state behind its draws"))?;
    let (mut drafted, mut accepted) = (0usize, 0usize);
    let Speculation {
        mut controller,
        mut proposals,
        mut source,
        mut proposals_self_gated,
    } = if let Some(saved) = turn.and_then(|t| t.continuation.take()) {
        saved
    } else {
        let allow_copy =
            context_copy_env() && (greedy || model.supports_sampled_copy());
        let wide_copy = max_copy > NARROW_COPY;
        let proposals_self_gated = model.self_gating_drafts(state, max_k);
        let policy = if proposals_self_gated {
            DraftPolicy::DFlash2 { max_drafts: max_k, gated: true, tree_enabled: false }
        } else {
            DraftPolicy::Mtp {
                max_drafts: max_k,
                gated: false,
                narrow_head: false,
                serial_ramp: model.serial_draft_ramp(),
            }
        };
        let mut controller = SpecController::new(
            policy,
            allow_copy,
            wide_copy,
            adaptive_depth_env(),
            model.verifies_plain_steps(),
        );
        if let Some(prompt) = prompt_tokens {
            controller.ingest(prompt);
        }
        controller.ingest(tokens);
        let allowance = budget.allowance(tokens.len());
        let init_k = controller.next_verify_draft_budget_with_gating(
            allowance,
            false,
            proposals_self_gated,
        );
        let mtp_init = model.draft_initial_tree(
            ctx,
            state,
            scratch,
            last,
            init_k,
            params,
            tokens.len(),
        )?;
        let copy_limit = budget.copy_limit(max_copy, max_k, tokens.len());
        let mut proposals = Vec::with_capacity(max_copy.max(max_k));
        let source = match controller.plan_next_proposals_into(
            &mtp_init,
            false,
            allowance,
            copy_limit,
            greedy,
            proposals_self_gated,
            &mut proposals,
        ) {
            PlannedProposals::UseProposals(src) => src,
            PlannedProposals::PlainStep | PlannedProposals::DraftFresh { .. } => {
                ProposalSource::None
            }
        };
        Speculation { controller, proposals, source, proposals_self_gated }
    };
    loop {
        if let Some(turn) = turn
            && turn.requested.replace(false)
        {
            model.flush_deferred_gdn(ctx, state, scratch)?;
            turn.continuation.set(Some(Speculation {
                controller,
                proposals,
                source,
                proposals_self_gated,
            }));
            return Ok(Speculated {
                finish: FinishReason::Callback,
                drafted,
                accepted,
            });
        }
        let step_started = std::time::Instant::now();
        let pending = *tokens
            .last()
            .ok_or_else(|| anyhow::anyhow!("speculation lost its pending token"))?;
        let step0 = tokens.len();
        let used_copy = source == ProposalSource::ContextCopy;
        if used_copy && !greedy {
            model.set_copy_draft_dists(scratch, &proposals)?;
        }
        let next_self_gated = model.self_gating_drafts(state, max_k);
        let next_k = controller.next_verify_draft_budget_with_gating(
            budget.queued_allowance(step0),
            used_copy,
            next_self_gated,
        );
        let tree_res = if !used_copy {
            model.verify_tree(
                ctx, state, scratch, pending, &proposals, params, step0, next_k,
            )?
        } else {
            None
        };
        let (sampled, draft, prefix) = if let Some((outcome, draft)) = tree_res {
            let confirmed = outcome.tokens.len().saturating_sub(1);
            let prefix = VerifiedPrefix { verified: outcome.verified, confirmed };
            (outcome.tokens, draft, prefix)
        } else {
            let (sampled, draft) = model.verify(
                ctx, state, scratch, pending, &proposals, params, step0, next_k,
            )?;
            let prefix = verified_prefix(&proposals, &sampled)?;
            (sampled, draft, prefix)
        };
        if trace_spec_env() {
            let props: &[u32] = &proposals;
            eprintln!(
                "trace step0={step0} pending={pending} k={next_k} copy={used_copy} proposals={props:?} sampled={sampled:?}"
            );
        }
        let mut kept = 0usize;
        let mut finish = None;
        // Tokens the thinking control inserts where the step ends.
        let mut group: Option<Vec<u32>> = None;
        let callbacks_began = std::time::Instant::now();
        for (j, &token) in sampled[..=prefix.confirmed].iter().enumerate() {
            let action = match thinking {
                Some(hook) => hook.decide(token, is_stop(token))?,
                None => Action::Keep,
            };
            let instead = match &action {
                // The state keeps the rows before this one; the token is
                // emitted, and fed, after the close.
                Action::Before(close) => Some([close.as_slice(), &[token]].concat()),
                // The stop token is dropped: neither emitted nor fed.
                Action::Replace(close) => Some(close.clone()),
                Action::Keep | Action::After(_) => None,
            };
            if let Some(close) = instead {
                group = Some(close);
                kept = j;
                break;
            }
            tokens.push(token);
            if is_stop(token) {
                finish = Some(FinishReason::StopToken);
            } else if !on_token(token)? {
                finish = Some(FinishReason::Callback);
            } else if tokens.len() >= max_tokens {
                finish = Some(FinishReason::Length);
            }
            kept = j;
            if let Action::After(close) = action {
                // Emitted whole even when the callback asked to stop (see
                // `push_group`); only the length leaves no room for it.
                if finish != Some(FinishReason::Length) {
                    group = Some(close);
                }
                break;
            }
            if finish.is_some() {
                break;
            }
        }
        let verified = prefix.verified;
        drafted += verified;
        accepted += kept;
        if std::env::var_os("LILY_PROFILE").is_some() {
            eprintln!(
                "profile host callbacks: {:.2} ms for {} tokens",
                callbacks_began.elapsed().as_secs_f64() * 1e3,
                kept + 1
            );
        }
        if let Some(group) = group {
            // At rest with the kept rows fed, as at the end of a generation.
            model.finish_speculation(ctx, state, scratch, kept, false, draft)?;
            if let Some(end) = push_group(tokens, &group, max_tokens, on_token)? {
                finish.get_or_insert(end);
            }
            feed_inserted(ctx, model, state, scratch, tokens, base)?;
            if let Some(finish) = finish {
                return Ok(Speculated { finish, drafted, accepted });
            }
            if let Some(c) = checkpoints.as_mut()
                && c.due(state.pos())
            {
                c.take(ctx, &*state)?;
            }
            controller.ingest(&group);
            let last = *tokens.last().ok_or_else(|| {
                anyhow::anyhow!("an inserted group left tokens empty")
            })?;
            proposals_self_gated = model.self_gating_drafts(state, max_k);
            let allowance = budget.allowance(tokens.len());
            let k = controller.next_verify_draft_budget_with_gating(
                allowance,
                false,
                proposals_self_gated,
            );
            let mtp = model.draft_initial_tree(
                ctx,
                state,
                scratch,
                last,
                k,
                params,
                tokens.len(),
            )?;
            let copy_limit = budget.copy_limit(max_copy, max_k, tokens.len());
            source = match controller.plan_next_proposals_into(
                &mtp,
                false,
                allowance,
                copy_limit,
                greedy,
                proposals_self_gated,
                &mut proposals,
            ) {
                PlannedProposals::UseProposals(src) => src,
                PlannedProposals::PlainStep | PlannedProposals::DraftFresh { .. } => {
                    ProposalSource::None
                }
            };
            continue;
        }
        match finish {
            Some(finish) => {
                model.finish_speculation(ctx, state, scratch, kept, false, draft)?;
                return Ok(Speculated { finish, drafted, accepted });
            }
            None => {
                let rest = base + tokens.len() - 1;
                controller.ingest(&sampled[..=kept]);
                if let Some(codec) = codec {
                    controller.index_tool_text(codec);
                }
                let clamped = used_copy && verified < proposals.len();
                let checkpoint = checkpoints.as_mut().is_some_and(|c| c.due(rest));
                // With only the final pending input left, finish rollback
                // and catch-up but skip proposal readback and verify-ahead.
                let allowance = budget.allowance(tokens.len());
                let mtp = model.finish_speculation(
                    ctx,
                    state,
                    scratch,
                    kept,
                    !checkpoint && allowance > 0,
                    draft,
                )?;
                let step_ms = step_started.elapsed().as_secs_f64() * 1e3;
                let _transition = controller.observe_verify_with_gating(
                    rest,
                    source,
                    verified,
                    kept,
                    step_ms,
                    clamped,
                    proposals_self_gated,
                );
                model.observe_spec_step(
                    state, max_k, verified, kept, step_ms, used_copy,
                );
                let now_self_gated = model.self_gating_drafts(state, max_k);
                // Checkpointing discards the follow-up pass. Otherwise its
                // drafter owns the proposals already in the pipeline.
                let was_self_gated =
                    if checkpoint { proposals_self_gated } else { next_self_gated };
                controller.sync_self_gating(
                    was_self_gated,
                    now_self_gated,
                    max_k,
                    model.serial_draft_ramp(),
                );
                let copy_limit = budget.copy_limit(max_copy, max_k, tokens.len());
                let fresh_budget = if checkpoint {
                    ensure!(
                        state.pos() == rest,
                        "speculation came to rest at {} instead of {rest}",
                        state.pos()
                    );
                    if let Some(c) = checkpoints.as_mut() {
                        c.take(ctx, &*state)?;
                    }
                    Some(controller.next_verify_draft_budget_with_gating(
                        allowance,
                        false,
                        now_self_gated,
                    ))
                } else {
                    match controller.plan_next_proposals_into(
                        &mtp,
                        next_k == 0,
                        allowance,
                        copy_limit,
                        greedy,
                        now_self_gated,
                        &mut proposals,
                    ) {
                        PlannedProposals::UseProposals(next_source) => {
                            source = next_source;
                            proposals_self_gated = next_self_gated;
                            continue;
                        }
                        PlannedProposals::PlainStep => {
                            source = ProposalSource::None;
                            proposals_self_gated = next_self_gated;
                            continue;
                        }
                        PlannedProposals::DraftFresh { budget: fresh_k, .. } => {
                            Some(fresh_k)
                        }
                    }
                };
                // A checkpoint, or the end of a copy streak with drafting
                // skipped, starts a fresh chain under the updated drafter.
                if let Some(target_k) = fresh_budget {
                    let fresh = model.draft_initial_tree(
                        ctx,
                        state,
                        scratch,
                        sampled[kept],
                        target_k,
                        params,
                        tokens.len(),
                    )?;
                    source = match controller.plan_next_proposals_into(
                        &fresh,
                        false,
                        allowance,
                        copy_limit,
                        greedy,
                        now_self_gated,
                        &mut proposals,
                    ) {
                        PlannedProposals::UseProposals(src) => src,
                        PlannedProposals::PlainStep
                        | PlannedProposals::DraftFresh { .. } => ProposalSource::None,
                    };
                    proposals_self_gated = now_self_gated;
                }
            }
        }
    }
}

pub struct Generator {
    tokenizer: Tokenizer,
    stop_tokens: Vec<u32>,
}

impl Generator {
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_model_dir(dir)?;
        let stop_tokens = tokenizer.stop_tokens().to_vec();
        Ok(Self { tokenizer, stop_tokens })
    }

    pub fn add_stop_tokens(&mut self, ids: &[u32]) {
        for &id in ids {
            if !self.stop_tokens.contains(&id) {
                self.stop_tokens.push(id);
            }
        }
    }

    pub fn stop_tokens(&self) -> &[u32] {
        &self.stop_tokens
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn encode_chat(
        &self,
        messages: &Conversation,
        thinking: Thinking,
    ) -> Result<Vec<u32>> {
        ensure!(!messages.is_empty(), "empty conversation");
        self.tokenizer.encode_conversation(messages, thinking)
    }

    pub fn decode_text(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer.decode(tokens, true)
    }

    /// Whether `token` ends a generation under `options`.
    pub fn is_stop(&self, token: u32, options: &GenerateOptions<'_>) -> bool {
        (!options.ignore_eos && self.stop_tokens.contains(&token))
            || options.stop_tokens.contains(&token)
    }

    /// The thinking control of `options` with this tokenizer, if it has one.
    pub fn thinking_hook<'a>(
        &'a self,
        options: &GenerateOptions<'a>,
    ) -> Option<ThinkingHook<'a>> {
        options
            .thinking
            .map(|control| ThinkingHook { control, tokenizer: &self.tokenizer })
    }

    /// The start of a request: clears the per-request sampler state, feeds
    /// `prompt_ids` (the not yet cached suffix) and returns the first draw
    /// (draw 0 of the request, not fed). What [`Self::generate`] does before
    /// its loops, for a caller that runs the loops itself (the server's
    /// batch scheduler).
    #[allow(clippy::too_many_arguments)]
    pub fn begin<M: LanguageModel>(
        &self,
        ctx: &MetalContext,
        model: &M,
        state: &mut M::State,
        scratch: &mut M::Scratch,
        prompt_ids: &[u32],
        params: &SamplingParams,
        constraint: Option<&SharedConstraint>,
    ) -> Result<u32> {
        ensure!(!prompt_ids.is_empty(), "empty prompt");
        scratch.begin_request();
        model.reset_draft_rng(state);
        let params =
            &constraint::arm(constraint, scratch.sampler(CountsSlot::Engine), params)?;
        model.prefill(
            ctx,
            state,
            scratch,
            prompt_ids,
            Some(Draw { params, step: 0 }),
        )?;
        Ok(scratch.next_token().view(0, &[1])?.to_u32()?[0])
    }

    /// Feeds `prompt_ids` (the not yet cached suffix) and generates greedily
    /// or by sampling, delivering each token to `on_token`; a `false` return
    /// stops after that token.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<M: LanguageModel>(
        &self,
        ctx: &MetalContext,
        model: &M,
        state: &mut M::State,
        scratch: &mut M::Scratch,
        prompt_ids: &[u32],
        options: &GenerateOptions<'_>,
        on_token: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<Generation> {
        self.generate_checkpointed(
            ctx, model, state, scratch, prompt_ids, options, None, on_token,
        )
    }

    /// [`Self::generate`], taking a checkpoint of the state whenever
    /// `checkpoints` says one is due ([`DecodeCheckpointer`]).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_checkpointed<M: LanguageModel>(
        &self,
        ctx: &MetalContext,
        model: &M,
        state: &mut M::State,
        scratch: &mut M::Scratch,
        prompt_ids: &[u32],
        options: &GenerateOptions<'_>,
        checkpoints: Option<&mut dyn DecodeCheckpointer<M::State>>,
        on_token: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<Generation> {
        ensure!(!prompt_ids.is_empty(), "empty prompt");
        ensure!(options.max_tokens > 0, "max_tokens must be positive");
        let pos_before = state.pos();
        let first = self.begin(
            ctx,
            model,
            state,
            scratch,
            prompt_ids,
            options.sampling,
            options.constraint,
        )?;

        let mut tokens = Vec::with_capacity(options.max_tokens.min(4096));
        let (mut drafted, mut accepted) = (0usize, 0usize);
        let action = match self.thinking_hook(options) {
            Some(hook) => hook.decide(first, self.is_stop(first, options))?,
            None => Action::Keep,
        };
        let end = if action == Action::Keep {
            tokens.push(first);
            if self.is_stop(first, options) {
                Some(FinishReason::StopToken)
            } else if !on_token(first)? {
                Some(FinishReason::Callback)
            } else if tokens.len() >= options.max_tokens {
                Some(FinishReason::Length)
            } else {
                None
            }
        } else {
            // Thinking ends at the prefill's draw (a tool call right after
            // the generation prompt's `<think>\n`, a budget of 1, or a stop
            // token replaced).
            let end =
                emit_acted(action, first, &mut tokens, options.max_tokens, on_token)?;
            feed_inserted(
                ctx,
                model,
                state,
                scratch,
                &tokens,
                pos_before + prompt_ids.len(),
            )?;
            end
        };
        let finish = match end {
            Some(end) => end,
            None => {
                constraint::accept(options.constraint, &tokens)?;
                let resumed = self.resume_with_prompt(
                    ctx,
                    model,
                    state,
                    scratch,
                    &mut tokens,
                    Some(prompt_ids),
                    options,
                    checkpoints,
                    on_token,
                )?;
                drafted = resumed.drafted;
                accepted = resumed.accepted;
                resumed.finish
            }
        };
        let fed = state
            .pos()
            .checked_sub(pos_before)
            .ok_or_else(|| anyhow::anyhow!("decode state moved backwards"))?;
        // The last drawn token is fed only when a parked step consumed it.
        let drawn = prompt_ids.len() + tokens.len();
        ensure!(
            fed == drawn - 1 || fed == drawn,
            "state fed {fed} tokens for {} prompt and {} drawn",
            prompt_ids.len(),
            tokens.len()
        );
        Ok(Generation { tokens, finish, fed, drafted, accepted })
    }

    /// Continues a generation from a state that has fed everything but the
    /// last of `tokens` (the draws so far, all delivered): the speculative
    /// loop when `options.drafts` and the model allow it, the pipelined decode
    /// loop otherwise ([`Self::constrained_loop`] under a constraint, whatever
    /// `options.drafts`), until a stop token, `options.max_tokens` draws in all
    /// or `on_token` returning false. New draws are appended to `tokens`.
    /// [`Self::generate`] runs this after the first draw; the server's batch
    /// scheduler runs it for a request that decodes alone, also after a
    /// batched stretch (the draw indices continue from `tokens.len()`).
    #[allow(clippy::too_many_arguments)]
    pub fn resume<M: LanguageModel>(
        &self,
        ctx: &MetalContext,
        model: &M,
        state: &mut M::State,
        scratch: &mut M::Scratch,
        tokens: &mut Vec<u32>,
        options: &GenerateOptions<'_>,
        checkpoints: Option<&mut dyn DecodeCheckpointer<M::State>>,
        on_token: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<Resumed> {
        self.resume_with_prompt(
            ctx,
            model,
            state,
            scratch,
            tokens,
            None,
            options,
            checkpoints,
            on_token,
        )
    }

    /// [`Self::resume`] with optional prompt token history to seed context-copy
    /// n-gram suffix drafting.
    #[allow(clippy::too_many_arguments)]
    pub fn resume_with_prompt<M: LanguageModel>(
        &self,
        ctx: &MetalContext,
        model: &M,
        state: &mut M::State,
        scratch: &mut M::Scratch,
        tokens: &mut Vec<u32>,
        prompt_tokens: Option<&[u32]>,
        options: &GenerateOptions<'_>,
        checkpoints: Option<&mut dyn DecodeCheckpointer<M::State>>,
        on_token: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<Resumed> {
        self.resume_turn(
            ctx,
            model,
            state,
            scratch,
            tokens,
            prompt_tokens,
            options,
            checkpoints,
            None,
            on_token,
        )
    }

    /// A rotating session also resumes its in-progress draft chain. The
    /// caller must restore that session's sampler before continuing it.
    #[allow(clippy::too_many_arguments)]
    pub fn resume_turn<M: LanguageModel>(
        &self,
        ctx: &MetalContext,
        model: &M,
        state: &mut M::State,
        scratch: &mut M::Scratch,
        tokens: &mut Vec<u32>,
        prompt_tokens: Option<&[u32]>,
        options: &GenerateOptions<'_>,
        checkpoints: Option<&mut dyn DecodeCheckpointer<M::State>>,
        turn: Option<&SpeculationTurn>,
        on_token: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<Resumed> {
        ensure!(!tokens.is_empty(), "a generation resumes after a draw");
        if tokens.len() >= options.max_tokens {
            return Ok(Resumed {
                finish: FinishReason::Length,
                drafted: 0,
                accepted: 0,
                parked_draw: None,
            });
        }
        let hook = self.thinking_hook(options);
        if let Some(constraint) = options.constraint {
            ensure!(turn.is_none(), "a constrained generation has no draft to resume");
            let finish = self.constrained_loop(
                ctx,
                model,
                state,
                scratch,
                tokens,
                options,
                constraint,
                checkpoints,
                hook.as_ref(),
                on_token,
            )?;
            return Ok(Resumed { finish, drafted: 0, accepted: 0, parked_draw: None });
        }
        if options.drafts > 0 && model.max_drafts() > 0 {
            let is_stop = |t: u32| self.is_stop(t, options);
            let outcome = speculate_checkpointed(
                ctx,
                model,
                state,
                scratch,
                options.sampling,
                options.drafts,
                options.max_tokens,
                tokens,
                prompt_tokens,
                Some(&self.tokenizer),
                &is_stop,
                checkpoints,
                hook.as_ref(),
                turn,
                on_token,
            )?;
            Ok(Resumed {
                finish: outcome.finish,
                drafted: outcome.drafted,
                accepted: outcome.accepted,
                parked_draw: None,
            })
        } else {
            // The state's position of `tokens[0]`: it holds all but the last.
            let base =
                (state.pos() + 1).checked_sub(tokens.len()).ok_or_else(|| {
                    anyhow::anyhow!("decoding from a state behind its draws")
                })?;
            let mut checkpoints = checkpoints;
            let mut parked_draw = None;
            let finish = loop {
                // The loop's first step reads its input from slot 0, where
                // the prefill's draw left it; anything since (another
                // request's prefill, batched steps, an insertion's prefill)
                // may have overwritten it. The GPU is idle here. After a
                // prefill with a draw this rewrites the value it holds.
                let last = *tokens.last().expect("checked above");
                scratch
                    .next_token()
                    .view(0, &[1])?
                    .write_bytes(bytemuck::cast_slice(&[last]))?;
                let exit = self.decode_loop(
                    ctx,
                    model,
                    state,
                    scratch,
                    options,
                    tokens,
                    checkpoints
                        .as_mut()
                        .map(|c| &mut **c as &mut dyn DecodeCheckpointer<M::State>),
                    hook.as_ref(),
                    on_token,
                    &mut parked_draw,
                )?;
                match exit {
                    LoopExit::Finished(finish) => break finish,
                    LoopExit::Inserted(end) => {
                        feed_inserted(ctx, model, state, scratch, tokens, base)?;
                        if let Some(finish) = end {
                            break finish;
                        }
                    }
                }
            };
            Ok(Resumed { finish, drafted: 0, accepted: 0, parked_draw })
        }
    }

    /// Decodes under a constraint: each step waits for the token before it,
    /// whose successor's mask it needs, so nothing is encoded or parked ahead
    /// and the state is at rest between any two steps.
    ///
    /// With a draft head in use the steps are verify passes without
    /// proposals, which keep the head's context as every speculative step
    /// does. The session's next request may then speculate from here.
    #[allow(clippy::too_many_arguments)]
    fn constrained_loop<M: LanguageModel>(
        &self,
        ctx: &MetalContext,
        model: &M,
        state: &mut M::State,
        scratch: &mut M::Scratch,
        tokens: &mut Vec<u32>,
        options: &GenerateOptions<'_>,
        constraint: &SharedConstraint,
        mut checkpoints: Option<&mut dyn DecodeCheckpointer<M::State>>,
        thinking: Option<&ThinkingHook<'_>>,
        on_token: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<FinishReason> {
        let constraint = Some(constraint);
        let has_head = options.drafts > 0 && model.max_drafts() > 0;
        let base = (state.pos() + 1)
            .checked_sub(tokens.len())
            .ok_or_else(|| anyhow::anyhow!("decoding from a state behind its draws"))?;
        while tokens.len() < options.max_tokens {
            if let Some(c) = checkpoints.as_mut()
                && c.due(state.pos())
            {
                c.take(ctx, &*state)?;
            }
            let input = *tokens
                .last()
                .ok_or_else(|| anyhow::anyhow!("a generation resumes after a draw"))?;
            let step = tokens.len();
            let params = &constraint::arm(
                constraint,
                scratch.sampler(CountsSlot::Engine),
                options.sampling,
            )?;
            let drawn = if has_head {
                let (draws, pending) =
                    model.verify(ctx, state, scratch, input, &[], params, step, 0)?;
                model.finish_speculation(ctx, state, scratch, 0, false, pending)?;
                *draws
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("a verify pass drew nothing"))?
            } else {
                if state.pos() >= state.capacity() {
                    state.ensure_capacity(ctx, state.pos() + 1)?;
                }
                let slots = scratch.next_token();
                slots.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[input]))?;
                let draw = Draw { params, step };
                submit_decode(model, ctx, state, scratch, 0, input, draw)?
                    .wait_polled()?;
                scratch.next_token().view(1, &[1])?.to_u32()?[0]
            };
            let stop = self.is_stop(drawn, options);
            let action = match thinking {
                Some(hook) => hook.decide(drawn, stop)?,
                None => Action::Keep,
            };
            let finish = if action == Action::Keep {
                tokens.push(drawn);
                if stop {
                    Some(FinishReason::StopToken)
                } else if !on_token(drawn)? {
                    Some(FinishReason::Callback)
                } else {
                    None
                }
            } else {
                let end =
                    emit_acted(action, drawn, tokens, options.max_tokens, on_token)?;
                feed_inserted(ctx, model, state, scratch, tokens, base)?;
                end
            };
            // Before a yield too: the request goes on from this token later.
            if finish != Some(FinishReason::StopToken) {
                constraint::accept(constraint, &tokens[step..])?;
            }
            if let Some(finish) = finish {
                return Ok(finish);
            }
        }
        Ok(FinishReason::Length)
    }

    /// The pipelined loop proper. `tokens` holds the tokens drawn so far, the
    /// last of which is the input of the next step; returns why it stopped.
    ///
    /// Two protocols, chosen by [`crate::engine::Scheduling::supports_parking`]. Parking:
    /// step N+1 is encoded and committed while step N runs and waits on the
    /// GPU for its host inputs; once N's token is read and staged it is
    /// released, so the command-buffer submission never sits between two
    /// steps. When the generation stops with a step parked, that step runs
    /// anyway (fed with the final token, which a continued conversation wants
    /// in the state). Without parking the next step is only encoded ahead and
    /// committed after staging.
    ///
    /// When a decode checkpoint is due at the position the current step
    /// leaves the state at, the following step is not encoded ahead: once
    /// the current step completes nothing is in flight, and the top of the
    /// loop takes the checkpoint before it encodes the next step unparked.
    ///
    /// Likewise when the thinking control may act on the current step's
    /// draw ([`ThinkingHook::may_act_next`]): a step committed behind it
    /// would feed the draw before anything the control inserts, or feed a
    /// stop token the control replaces. That is every step inside the
    /// reasoning block with a budget, and every line start there with only
    /// tool calls ending thinking. When the control acts, the loop emits
    /// the draw and the inserted tokens (the inserted tokens alone in place
    /// of a stop token) and returns [`LoopExit::Inserted`] with nothing in
    /// flight, for the caller to feed them and come back.
    #[allow(clippy::too_many_arguments)]
    fn decode_loop<M: LanguageModel>(
        &self,
        ctx: &MetalContext,
        model: &M,
        state: &mut M::State,
        scratch: &M::Scratch,
        options: &GenerateOptions<'_>,
        tokens: &mut Vec<u32>,
        mut checkpoints: Option<&mut dyn DecodeCheckpointer<M::State>>,
        thinking: Option<&ThinkingHook<'_>>,
        on_token: &mut dyn FnMut(u32) -> Result<bool>,
        parked_draw: &mut Option<u32>,
    ) -> Result<LoopExit> {
        let params = options.sampling;
        let is_stop = |t: u32| self.is_stop(t, options);
        let read_slot = |slot: usize| -> Result<u32> {
            Ok(scratch.next_token().view(slot, &[1])?.to_u32()?[0])
        };
        let parking = model.supports_parking();
        let adaptive_decode = model.uses_adaptive_decode();
        // The slot holding the next step's input token.
        let mut slot_in = 0usize;
        // A step encoded ahead of time (reads `slot_in`, writes the other
        // slot, at the state's current position): parked and committed, or
        // merely encoded.
        let mut parked: Option<PendingPass<'_>> = None;
        let mut ahead: Option<EncodedPass<'_>> = None;
        // On any error a parked pass must not be left blocking the queue.
        // Declared after `parked` so that it drops first: dropping a pending
        // pass waits for it, and a parked one never finishes unreleased.
        let _release = ReleaseOnExit { model, scratch };
        while tokens.len() < options.max_tokens {
            let input = *tokens.last().expect("tokens holds the prefill draw");
            // The GPU is idle here (every committed pass has been waited on
            // and nothing was parked past the capacity), so the caches may
            // grow. An encoded-ahead pass would reference the old buffers
            // and is discarded.
            if state.pos() >= state.capacity() {
                ensure!(
                    parked.is_none(),
                    "parked step beyond the state's capacity (position {}, capacity {}, {} of {} tokens drawn)",
                    state.pos(),
                    state.capacity(),
                    tokens.len(),
                    options.max_tokens
                );
                ahead = None;
                state.ensure_capacity(ctx, state.pos() + 1)?;
            }
            // Nothing in flight and nothing encoded: the state is at rest,
            // holding every drawn token but `input`.
            if parked.is_none() && ahead.is_none() {
                let pos = state.pos();
                if let Some(c) = checkpoints.as_mut()
                    && c.due(pos)
                {
                    c.take(ctx, &*state)?;
                }
            }
            let step = tokens.len();
            let pending = match parked.take() {
                Some(pass) => {
                    // Released before a staging error propagates: `pass`
                    // would wait for itself when dropped.
                    let staged = model.prepare_step_inputs(state, scratch, input);
                    model.release_parked(scratch)?;
                    staged?;
                    pass
                }
                None => {
                    if adaptive_decode
                        && ahead.is_none()
                        && let Some(pass) = model.run_adaptive_decode_step(
                            ctx,
                            state,
                            scratch,
                            slot_in,
                            1 - slot_in,
                            input,
                            Draw { params, step },
                        )?
                    {
                        pass
                    } else {
                        let encoded = match ahead.take() {
                            Some(pass) => pass,
                            None => model.encode_decode_step(
                                ctx,
                                state,
                                scratch,
                                slot_in,
                                1 - slot_in,
                                Draw { params, step },
                            )?,
                        };
                        model.prepare_step_inputs(state, scratch, input)?;
                        let pass = encoded.commit()?;
                        state.advance(1);
                        pass
                    }
                }
            };
            // Encode the following step while this one runs, when there will
            // be one and the caches have room for it and for the step after
            // it: a parked step is committed against the current cache
            // buffers, and the top of the loop must be able to grow the
            // caches without one outstanding. Prompts that end within a few
            // hundred tokens below a capacity step hit this every time;
            // skipping the pipelining for one step there costs nothing.
            let pos = state.pos();
            let rest_due = checkpoints.as_mut().is_some_and(|c| c.due(pos))
                || thinking.is_some_and(ThinkingHook::may_act_next);
            if !adaptive_decode
                && tokens.len() + 1 < options.max_tokens
                && state.pos() + 1 < state.capacity()
                && !rest_due
            {
                let draw = Draw { params, step: step + 1 };
                if parking {
                    let pass = model
                        .encode_parked_step(
                            ctx,
                            state,
                            scratch,
                            1 - slot_in,
                            slot_in,
                            draw,
                        )?
                        .commit()?;
                    state.advance(1);
                    parked = Some(pass);
                } else {
                    ahead = Some(model.encode_decode_step(
                        ctx,
                        state,
                        scratch,
                        1 - slot_in,
                        slot_in,
                        draw,
                    )?);
                }
            }
            // Polled: wakes about 0.015 ms after the step's end on average
            // and 0.03 ms at most, where a blocked thread wakes about
            // 0.09 ms after it.
            pending.wait_polled()?;
            slot_in = 1 - slot_in;
            let drawn = read_slot(slot_in)?;
            if let Some(hook) = thinking {
                let action = hook.decide(drawn, is_stop(drawn))?;
                if action != Action::Keep {
                    ensure!(
                        parked.is_none() && ahead.is_none(),
                        "the thinking control acted with a step committed ahead"
                    );
                    let end = emit_acted(
                        action,
                        drawn,
                        tokens,
                        options.max_tokens,
                        on_token,
                    )?;
                    return Ok(LoopExit::Inserted(end));
                }
            }
            tokens.push(drawn);
            let finish = if is_stop(drawn) {
                Some(FinishReason::StopToken)
            } else if !on_token(drawn)? {
                Some(FinishReason::Callback)
            } else {
                None
            };
            if let Some(finish) = finish {
                if let Some(pass) = parked.take() {
                    // Already committed and counted as fed: let it consume
                    // the final token rather than leave the queue blocked
                    // (released before a staging error propagates, as above).
                    let staged = model.prepare_step_inputs(state, scratch, drawn);
                    model.release_parked(scratch)?;
                    staged?;
                    pass.wait()?;
                    // It drew the token after `drawn` (draw `tokens.len()`)
                    // into the other slot: a caller that continues the
                    // generation later takes it as its next draw.
                    *parked_draw = Some(read_slot(1 - slot_in)?);
                }
                return Ok(LoopExit::Finished(finish));
            }
        }
        Ok(LoopExit::Finished(FinishReason::Length))
    }
}

/// How [`Generator::decode_loop`] returned.
enum LoopExit {
    Finished(FinishReason),
    /// The thinking control acted: the draw and the inserted tokens were
    /// emitted, the state is at rest without them, and the generation ends
    /// once they are fed when this says why.
    Inserted(Option<FinishReason>),
}

/// Releases a parked decode step when the loop exits early (an error), so
/// the committed pass cannot hold the command queue forever.
struct ReleaseOnExit<'m, M: LanguageModel> {
    model: &'m M,
    scratch: &'m M::Scratch,
}

impl<M: LanguageModel> Drop for ReleaseOnExit<'_, M> {
    fn drop(&mut self) {
        let _ = self.model.release_parked(self.scratch);
    }
}

/// Whether `tokens` ends in one of `stop_tokens` (the pre-streaming check
/// kept for the unit test and for callers that collect first).
pub fn stopped_by_token(tokens: &[u32], stop_tokens: &[u32]) -> bool {
    ends_with_stop_token(tokens, stop_tokens)
}

#[cfg(test)]
#[path = "../tests/unit/generate.rs"]
mod tests;
