//! Targeted dispatch tests for [`GraphState`] position, capacity,
//! truncation, and rollback helpers.

use super::*;
use crate::graph_ir::glimmer_exec::GlimmerGraphState;
use crate::graph_ir::glm53_exec::Glm53GraphState;
use crate::graph_ir::state::{LayerStatePlan, UnifiedState};
use crate::kernels::attention::KvFormat;

#[test]
fn graph_state_glimmer_cursor_and_rollback_preserve_verified_end() -> Result<()> {
    let ctx = MetalContext::new()?;
    let plans =
        [LayerStatePlan::LinearKv { kv_heads: 1, head_dim: 4, format: KvFormat::Bf16 }];
    let core = UnifiedState::new(&ctx, &plans, 8, 16, false)?;
    let mut state = GraphState {
        inner: GraphStateInner::Glimmer(Box::new(GlimmerGraphState::from_core(core))),
    };

    assert_eq!(state.pos(), 0);
    assert_eq!(state.capacity(), 8);

    state.advance(6);
    assert_eq!(state.pos(), 6);

    state.truncate(10);
    assert_eq!(state.pos(), 6);
    state.truncate(5);
    assert_eq!(state.pos(), 5);
    let end_after_truncate = match &state.inner {
        GraphStateInner::Glimmer(s) => s.core.verified_end(),
        _ => unreachable!(),
    };
    assert!(end_after_truncate > 5);

    let err = state.rollback(6).expect_err("rollback past pos must fail");
    assert_eq!(err.to_string(), "cannot rollback from 5 to 6");
    assert_eq!(state.pos(), 5);

    state.rollback(5)?;
    assert_eq!(state.pos(), 5);

    state.rollback(2)?;
    assert_eq!(state.pos(), 2);
    let end_after_rollback = match &state.inner {
        GraphStateInner::Glimmer(s) => s.core.verified_end(),
        _ => unreachable!(),
    };
    assert_eq!(end_after_rollback - 2, end_after_truncate - 5);
    Ok(())
}

#[test]
fn graph_state_glm53_cursor_and_rollback() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut state = GraphState {
        inner: GraphStateInner::Glm53(Box::new(Glm53GraphState::empty_for_test(
            &ctx, 12,
        )?)),
    };

    assert_eq!(state.pos(), 0);
    assert_eq!(state.capacity(), 12);

    state.advance(7);
    assert_eq!(state.pos(), 7);

    state.truncate(9);
    assert_eq!(state.pos(), 7);
    state.truncate(5);
    assert_eq!(state.pos(), 5);

    let err = state.rollback(6).expect_err("rollback past pos must fail");
    assert_eq!(err.to_string(), "cannot rollback from 5 to 6");
    assert_eq!(state.pos(), 5);

    state.rollback(5)?;
    assert_eq!(state.pos(), 5);
    state.rollback(3)?;
    assert_eq!(state.pos(), 3);
    Ok(())
}
