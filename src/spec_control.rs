//! Compatibility re-exports for [`crate::spec::control`].
//!
//! New code should import speculative decoding primitives from [`crate::spec`].

pub use crate::spec::control::{
    AcceptanceTracker, AdaptiveDepth, AdaptiveDraftBudget, ContextCopy, DraftPolicy,
    DrafterKind, HybridDrafter, MAX_COPY, NARROW_COPY, SUFFIX_ENTER_MATCH,
    SUFFIX_MAX_MATCH, VerifiedPrefix, adaptive_depth_env, context_copy_env,
    dflash2_hybrid_env, draft_gate_env, gate_dflash2_proposals,
    gate_dflash2_proposals_with_cost, gate_mtp_proposals, kept_rows, narrow_head_env,
    trace_spec_env, verified_prefix,
};
