//! GLM sessions include the MTP allocation even when the head is inactive.
use super::*;
use crate::engine::checkpoint::tests::{pattern, round_trip};
use crate::glm53::{Config, LayerKind};

#[test]
fn pooled_prefix_and_recurrent_session_bytes() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut cfg = Config::glm53_flash();
    cfg.kinds = vec![LayerKind::Kda, LayerKind::Dsa, LayerKind::Dsa];
    cfg.n_trunk = 2;
    cfg.n_layer = 3;
    let mut st = Glm53State::new(&ctx, &cfg, 7)?;
    let mut dst = Glm53State::new(&ctx, &cfg, 4)?;
    for cap in [7, 17] {
        st.ensure_capacity(&ctx, cap)?;
        let snapshot = st.snapshot(&ctx)?;
        assert_eq!(
            session_size(&cfg, cap, 2, 0),
            Some((st.bytes() + 2 * snapshot.bytes()) as u64)
        );
        assert_eq!(
            session_size(&cfg, cap, 2, 1024),
            Some((st.bytes() + 2 * snapshot.bytes() + 3072) as u64)
        );
    }
    assert_eq!(session_size(&cfg, usize::MAX, 0, 0), None);
    for (i, t) in recurrent(&st).into_iter().enumerate() {
        pattern(t, i)?;
    }
    for layer in &st.layers {
        if let LayerState::Dsa { latent, pooled, .. } = layer {
            pattern(latent, 7)?;
            pattern(pooled, 8)?;
        }
    }
    st.pos = 16;
    round_trip(&ctx, &st, &mut dst, |r| read_recurrent(&cfg, &ctx, r))
}
