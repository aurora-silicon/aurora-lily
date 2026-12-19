//! Check logical row order, speculative overwrite and physical copy offsets.

use super::*;
use crate::tensor::DType;

#[test]
fn runs_pack_the_live_window_in_order() {
    for window in 1..=8 {
        for slots in window..=window + 6 {
            let ring = Ring { window, slots };
            for pos in 0..=3 * slots {
                let mut packed = Vec::new();
                for (from, to, len) in ring.transfers(pos, 3) {
                    assert_eq!(to, packed.len());
                    assert!(len > 0 && from + len <= slots * 3);
                    packed.extend(from..from + len);
                }
                let expected: Vec<_> = (pos.saturating_sub(window) * 3..pos * 3)
                    .map(|b| b % (slots * 3))
                    .collect();
                assert_eq!(packed, expected);
            }
        }
    }
}

#[test]
fn rejected_rows_can_overwrite_an_older_checkpoint() {
    let ring = Ring { window: 8, slots: 12 };
    assert!(ring.holds(24, 8, 22, 2));
    assert!(!ring.holds(24, 8, 22, 3));
    assert!(!ring.holds(24, 23, 22, 0));
    assert!(!ring.holds(24, 8, 25, 0));
    assert!(!ring.holds(1, 0, 1, 13));
}

#[test]
fn cache_copies_preserve_offsets_and_unused_capacity() -> Result<()> {
    let ctx = MetalContext::new()?;
    let src = Tensor::from_f32(&ctx, &[1., 2., 3., 4.], &[4])?;
    let dst = Tensor::zeros(&ctx, &[6], DType::F32)?;
    host_copy_at(&src.view(1, &[3])?, 4, &dst, 8, 8);
    assert_eq!(dst.to_f32()?, [0., 0., 3., 4., 0., 0.]);
    let saved = clone_tensor(&ctx, &dst)?;
    copy_prefix(&src, &dst, 2)?;
    assert_eq!(dst.to_f32()?, [1., 2., 3., 4., 0., 0.]);
    assert!(copy_prefix(&src, &dst, 5).is_err());
    assert_eq!(saved.to_f32()?, [0., 0., 3., 4., 0., 0.]);
    blit_tensors(&ctx, [(&src, &saved)].into_iter())?;
    assert_eq!(saved.to_f32()?, dst.to_f32()?);
    Ok(())
}
