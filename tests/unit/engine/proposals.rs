use super::*;
use crate::metal::MetalContext;

#[test]
fn collects_only_the_live_prefix_with_either_token_layout() -> Result<()> {
    let ctx = MetalContext::new()?;
    let ids = [99u32, 7, 11, 23, 42, 53, 101];
    let scores = [0.99f32, 0.90, 0.25, 0.90, 0.90, 1.0];
    let tokens =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[7], DType::U32)?;
    let probs =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&scores), &[6], DType::F32)?;
    let plain = tokens.view(1, &[6])?;
    for output in
        [Proposals::new(&plain, &probs), Proposals::after_anchor(&tokens, &probs)]
    {
        let mut staged = vec![999];
        for cost in [
            VerifyCost::DEFAULT,
            VerifyCost { first: 1.06, marginal: 0.06 },
            VerifyCost { first: 1.07, marginal: 0.07 },
            VerifyCost { first: 1.32, marginal: 0.24 },
        ] {
            for n in 1..=5 {
                let expected = gate_dflash2_proposals_with_cost(
                    ids[1..=n].to_vec(),
                    &scores[..n],
                    cost.first,
                    cost.marginal,
                    false,
                );
                assert_eq!(output.stage(n, Some(cost), &mut staged)?, expected);
                assert_eq!(staged, expected);
            }
        }
        assert_eq!(output.stage(5, None, &mut staged)?, ids[1..=5]);
        assert!(output.stage(0, None, &mut staged)?.is_empty());
        assert!(staged.is_empty());
        staged.push(7);
        assert!(output.stage(7, None, &mut staged).is_err());
        assert!(staged.is_empty());
    }
    let short = probs.view(0, &[1])?;
    let output = Proposals::after_anchor(&tokens, &short);
    assert_eq!(output.read(2, None)?, [7, 11]);
    assert!(output.read(2, Some(VerifyCost::DEFAULT)).is_err());
    Ok(())
}

#[test]
fn mtp_selection_never_stages_the_anchor_or_a_stale_tail() -> Result<()> {
    let ctx = MetalContext::new()?;
    let ids = [42u32, 11, 12, 13, 14];
    let tokens =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[5], DType::U32)?;
    let probs = Tensor::from_f32(&ctx, &[0.95, 0.5, 0.25], &[3])?;
    let output = Proposals::after_anchor(&tokens, &probs);
    let mut staged = vec![99];
    let kept = output.stage_chain(2, &mut staged, |ids, p| {
        assert_eq!(ids, [11, 12]);
        assert_eq!(p, [0.95, 0.5]);
        ids[..1].to_vec()
    })?;
    assert_eq!(kept, [11]);
    assert_eq!(staged, kept);
    assert!(output.stage_chain(4, &mut staged, |_, _| unreachable!()).is_err());
    assert!(staged.is_empty());
    staged.push(42);
    assert!(output.stage_chain(0, &mut staged, |_, _| unreachable!())?.is_empty());
    assert!(staged.is_empty());
    Ok(())
}
