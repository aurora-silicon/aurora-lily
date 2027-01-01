//! Unified speculative decoding controller: adaptive draft budgeting,
//! acceptance tracking, draft policy, branching/Markov tree verification, and
//! shared host-side acceptance and rollback bookkeeping.
//!
//! Every speculative architecture (`qwen4exp`, `glimmer`, `qwen36`, `glm53`,
//! `mistral5`, `deepseek4`, `gemma4`, `inkling2`) and packed batch
//! verification (`serve::batch::verify`) consume these primitives instead of
//! maintaining separate copies of environment parsing, acceptance EWMAs,
//! tree traversal, or prefix/penalty rollback logic.
//!
//! Model-specific GPU dispatch (`spec_accept`, `VerifyAhead`, pipelined
//! draft/verify overlap, and GPU compaction kernels) remains inside each
//! model module so zero hot-path overhead is introduced.

pub mod accept;
pub mod control;
pub mod tree;

pub use accept::{
    RollbackState, SpecSession, VerifiedStep, apply_rollback, truncate_prefix_at_stop,
    use_spec_sampling, validate_copy_drafts,
};
pub use control::{
    AcceptanceTracker, AdaptiveDepth, AdaptiveDraftBudget, ContextCopy, DraftPolicy,
    DrafterKind, HybridDrafter, MAX_COPY, NARROW_COPY, SUFFIX_ENTER_MATCH,
    SUFFIX_MAX_MATCH, TextCodec, VerifiedPrefix, adaptive_depth_env, context_copy_env,
    dflash2_hybrid_env, draft_gate_env, gate_dflash2_proposals,
    gate_dflash2_proposals_with_cost, gate_mtp_proposals, kept_rows, narrow_head_env,
    parse_env_bool_default_on, trace_spec_env, tree_enabled_env, tree_min_logp_env,
    tree_usize_env, verified_prefix,
};
pub use tree::{
    MarkovScorer, StepCosts, TreeAccept, TreeBuildConfig, TreeParams, TreePolicy,
    VerifyBudget, VerifyTree, VerifyTreeRow, accept_greedy_tree, accept_sampled_tree,
    build_tree_from_candidates, log_softmax, markov_edge_score,
};
