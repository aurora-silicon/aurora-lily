//! A Qwen4 session with DFlash2 on disk: the drafter section behind the
//! recurrent state, and what is left of a session without it.

use super::*;
use crate::dflash2::DFlash2State;

/// A state of one GDN and one attention layer and a drafter, with an MTP
/// fallback beside it.
fn state(ctx: &MetalContext, cfg: &DFlash2Config) -> Result<Qwen4ExpGraphState> {
    let filled = |shape: &[usize], dtype, seed: usize| -> Result<Tensor> {
        let t = Tensor::zeros(ctx, shape, dtype)?;
        let bytes: Vec<u8> = (0..t.byte_len()).map(|i| (i * 3 + seed) as u8).collect();
        t.write_bytes(&bytes)?;
        Ok(t)
    };
    let idx_rows = 1024;
    let key_rope = (32, 10_000.0);
    let attn =
        alloc_attn_caches(ctx, KvFormat::Bf16, 1, 32, key_rope, 4, 64, idx_rows)?;
    for ring in raw_key_rings(std::slice::from_ref(&attn), None) {
        let bytes: Vec<u8> = (0..ring.byte_len()).map(|i| (i % 251) as u8).collect();
        ring.write_bytes(&bytes)?;
    }
    Ok(Qwen4ExpGraphState {
        id: u64::MAX,
        pos: 0,
        capacity: 64,
        max_capacity: 64,
        rope_delta: 0,
        layers: vec![
            LayerState::Gdn {
                state: filled(&[1, 32, 32], DType::F32, 1)?,
                conv_windows: [
                    filled(&[8, 3], DType::BF16, 2)?,
                    filled(&[8, 3], DType::BF16, 3)?,
                ],
            },
            attn,
        ],
        conv_slot: 0,
        ple: None,
        mtp: None,
        dflash2: Some(DFlash2State::disk_test(ctx, cfg)?),
        dflash2_full_layers: vec![1],
        hybrid: Some(HybridDrafter::new(cfg.sliding_window)),
        last_draft_dflash2: true,
        last_verified_dflash2: true,
        spec: None,
        #[cfg(target_os = "linux")]
        deferred_gdn: None,
        #[cfg(target_os = "linux")]
        tree: None,
        #[cfg(target_os = "linux")]
        ahead: Default::default(),
        draft_vocab: Default::default(),
        kv_format: KvFormat::Bf16,
        cached_states: CachedStates::Exact,
        kv_heads: 1,
        head_dim: 32,
        key_rope,
        ratio: 4,
        idx_rows,
        lender: None,
        snapshot_bytes: 0,
    })
}

fn bytes(layout: Vec<Segment>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    // SAFETY: the states outlive the call and the GPU is idle on them.
    unsafe { crate::engine::write_layout(&layout, &mut out, None) }?;
    Ok(out)
}

#[test]
fn qwen4_disk_snapshot_carries_the_drafter_and_the_mtp_validity() -> Result<()> {
    let ctx = MetalContext::new()?;
    let cfg = DFlash2Config::disk_test();
    let slots = cfg.ring_slots + 24;
    let pos = 11;
    for (cached_states, mtp_valid) in
        [(CachedStates::Exact, true), (CachedStates::Int8, false)]
    {
        let mut saved = state(&ctx, &cfg)?;
        saved.cached_states = cached_states;
        saved.pos = pos;
        saved.hybrid.as_ref().expect("hybrid").set_mtp_valid(mtp_valid);
        let snapshot = saved.snapshot(&ctx)?;
        let file = bytes(snapshot.layout()?)?;
        if cached_states == CachedStates::Exact {
            assert_eq!(file, bytes(saved.live_layout()?)?);
        }
        let drafter = saved.dflash2.as_ref().expect("drafter");
        let target = file.len() - bytes(drafter.section(pos, mtp_valid))?.len();
        let context = drafter.context_rows(pos);
        let section = &file[target..];
        // The raw indexer keys of the last four tokens come right before it.
        let raw_keys = saved.live_raw_tail();
        assert_eq!(raw_keys.len(), 4 * INDEXER_D * 2);
        assert!(raw_keys.iter().any(|&b| b != 0));
        assert!(file[..target].ends_with(&raw_keys));

        for (tail, drafts) in [(section, true), (&section[..90], false), (&[], false)] {
            let (dflash2, hybrid_mtp_valid) =
                read_drafter(&ctx, Some((&cfg, slots)), pos, &mut &tail[..])?;
            let read =
                Qwen4ExpGraphSnapshot { dflash2, hybrid_mtp_valid, ..snapshot.clone() };
            let mut resumed = state(&ctx, &cfg)?;
            resumed.restore(&ctx, &read)?;
            assert_eq!(resumed.pos, pos);
            let rows = resumed.dflash2.as_ref().expect("drafter").context_rows(pos);
            if drafts {
                assert_eq!(rows, context);
            } else {
                assert!(rows.iter().flatten().all(|&b| b == 0), "stale context");
            }
            // Nobody vouches for the MTP caches without the section.
            let valid = resumed.hybrid.as_ref().expect("hybrid").mtp_valid();
            assert_eq!(valid, drafts && mtp_valid);
        }

        // A load without a drafter passes over the section.
        let (none, valid) = read_drafter(&ctx, None, pos, &mut &section[..])?;
        assert!(none.is_none() && valid);
        assert!(read_drafter(&ctx, None, pos, &mut &section[1..]).is_err());
    }
    Ok(())
}
