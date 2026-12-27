//! Batch drafting must preserve the request's sampler slot and reject a
//! mixed group before an executor can stage any inputs.

use super::*;
use crate::graph_ir::glm53_exec::Glm53GraphState;
use crate::graph_ir::state::UnifiedState;
use crate::kernels::sample::SamplingParams;

#[test]
fn draft_rows_reborrow_the_right_state_and_reject_a_mixed_batch() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut a = GraphState {
        inner: GraphStateInner::Glimmer(Box::new(GlimmerGraphState::from_core(
            UnifiedState::new(&ctx, &[], 8, 16, false)?,
        ))),
    };
    let mut b = GraphState {
        inner: GraphStateInner::Glm53(Box::new(Glm53GraphState::empty_for_test(
            &ctx, 8,
        )?)),
    };
    fn glimmer(state: &mut GraphStateInner) -> Option<&mut GlimmerGraphState> {
        match state {
            GraphStateInner::Glimmer(s) => Some(s),
            _ => None,
        }
    }
    let mut requests = [
        DraftRequest {
            state: &mut a,
            slot: 3,
            first: 101,
            drafts: 2,
            params: SamplingParams::greedy(),
            step0: 7,
        },
        DraftRequest {
            state: &mut b,
            slot: 0,
            first: 202,
            drafts: 1,
            params: SamplingParams::greedy(),
            step0: 4,
        },
    ];
    assert!(draft_rows(&mut requests, glimmer).is_err());
    let mut valid = draft_rows(&mut requests[..1], glimmer)?;
    let row = &mut valid[0];
    assert_eq!((row.slot, row.first, row.drafts, row.step0), (3, 101, 2, 7));
    row.state.core.advance(1);
    assert_eq!(a.pos(), 1);
    assert_eq!(b.pos(), 0);
    Ok(())
}
