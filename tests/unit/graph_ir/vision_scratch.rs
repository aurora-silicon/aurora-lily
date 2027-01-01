//! Size and lifetime of the Gemma 4 encoder scratch in `MultimodalScratch`.

use half::bf16;

use super::*;
use crate::embeddinggemma2::mmproj::{ClipClamp, MmProjConfig, VisionConfig};
use crate::embeddinggemma2::vision::{VisionLayerW, VisionTower as Gemma4Tower};
use crate::gguf::GgmlType;
use crate::kernels::glm53::QWeight;

/// An image of `side` x `side` soft tokens (3 x 3 patches each).
fn image(side: usize) -> EmbeddingVisionInput {
    let grid = 3 * side;
    let n = grid * grid;
    EmbeddingVisionInput {
        patches: (0..n * 768).map(|i| ((i * 37 + side) % 101) as f32 / 101.0).collect(),
        pos_x: (0..n).map(|i| (i % grid) as u32).collect(),
        pos_y: (0..n).map(|i| (i / grid) as u32).collect(),
        grid_w: grid,
        grid_h: grid,
        n_patches: n,
        soft_tokens: side * side,
    }
}

/// Only the counts, for the packing rules.
fn counts(soft_tokens: usize) -> EmbeddingVisionInput {
    EmbeddingVisionInput {
        patches: Vec::new(),
        pos_x: Vec::new(),
        pos_y: Vec::new(),
        grid_w: 0,
        grid_h: 0,
        n_patches: 9 * soft_tokens,
        soft_tokens,
    }
}

#[test]
fn largest_pass_follows_the_images_of_the_request() {
    let largest = |soft: &[usize], mu: bool| {
        let images: Vec<_> = soft.iter().map(|&s| counts(s)).collect();
        largest_pass_patches(&images.iter().collect::<Vec<_>>(), mu)
    };
    for mu in [false, true] {
        assert_eq!(largest(&[], mu), 0);
        assert_eq!(largest(&[100], mu), 900);
    }
    // One image a pass without matrix units, wherever the largest stands.
    assert_eq!(largest(&[100, 560, 280], false), 5040);
    // With them images share a pass of at most 16384 patches.
    assert_eq!(largest(&[100, 560, 280], true), 8460);
    assert_eq!(largest(&[1120, 700, 1], true), 1820 * 9);
    assert_eq!(largest(&[1120, 1120, 560], true), 1680 * 9);
}

fn weight(ctx: &MetalContext, cols: usize, rows: usize) -> QWeight {
    let bytes: Vec<u8> = (0..cols * rows)
        .flat_map(|i| {
            let v = ((i * 7919 + rows) % 211) as f32 / 211.0 - 0.5;
            bf16::from_f32(0.08 * v).to_bits().to_le_bytes()
        })
        .collect();
    QWeight::from_bytes(ctx, &bytes, GgmlType::Bf16, cols, rows).unwrap()
}

fn tower(ctx: &MetalContext) -> MultimodalTower {
    let mut cfg = VisionConfig::embeddinggemma_2();
    cfg.n_layer = 2;
    cfg.ff = 768;
    cfg.pos_size = 32;
    let h = cfg.hidden;
    let ones = |n: usize| Tensor::from_f32(ctx, &vec![1.0; n], &[n]).unwrap();
    let layers = (0..cfg.n_layer)
        .map(|_| VisionLayerW {
            ln1: ones(h),
            q: weight(ctx, h, h),
            k: weight(ctx, h, h),
            v: weight(ctx, h, h),
            attn_out: weight(ctx, h, h),
            q_norm: ones(cfg.head_dim),
            k_norm: ones(cfg.head_dim),
            attn_post_norm: ones(h),
            ln2: ones(h),
            ffn_gate: weight(ctx, h, cfg.ff),
            ffn_up: weight(ctx, h, cfg.ff),
            ffn_down: weight(ctx, cfg.ff, h),
            ffn_post_norm: ones(h),
            q_clamp: ClipClamp::default(),
            k_clamp: ClipClamp::default(),
            v_clamp: ClipClamp::default(),
            attn_out_clamp: ClipClamp::default(),
            ffn_gate_clamp: ClipClamp::default(),
            ffn_up_clamp: ClipClamp::default(),
            ffn_down_clamp: ClipClamp::default(),
        })
        .collect();
    let patch = weight(ctx, 3 * cfg.patch_size * cfg.patch_size, h);
    let pos = ones(2 * cfg.pos_size * h);
    let proj = weight(ctx, h, cfg.proj_dim);
    let vision =
        Gemma4Tower::from_parts(ctx, cfg.clone(), patch, pos, layers, proj).unwrap();
    let cfg = MmProjConfig { vision: Some(cfg), audio: None };
    MultimodalTower::Gemma4 {
        mmproj: Box::new(MmProj::from_parts(cfg, Some(vision), None)),
    }
}

#[test]
fn gemma4_scratch_is_freed_unless_kept_and_the_rows_do_not_change() {
    let ctx = MetalContext::new().expect("gpu ctx");
    let tower = tower(&ctx);
    let mut start = 0;
    let media: Vec<PreparedMedia> = [2usize, 8, 5]
        .into_iter()
        .map(|side| {
            let span = MediaSpan { start, len: side * side, non_causal: true };
            start = span.end() + 2;
            PreparedMedia {
                payload: MediaPayload::Image(image(side)),
                spans: vec![span],
                digest: [side as u8; 32],
            }
        })
        .collect();

    let mut kept = MultimodalScratch::new();
    let mut freed = MultimodalScratch::new();
    let want = tower.encode_media(&ctx, &mut kept, &media, 0, true).unwrap();
    assert_eq!(kept.gemma4_vision.as_ref().unwrap().max_patches, 4096);

    // The first call above also made the context's reusable pass memory.
    let before = ctx.current_allocated();
    for _ in 0..2 {
        let got = tower.encode_media(&ctx, &mut freed, &media, 0, false).unwrap();
        assert!(freed.gemma4_vision.is_none());
        assert_eq!(ctx.current_allocated(), before);
        assert!(got == want, "rows depend on the scratch size");
    }

    // A failed encode leaves nothing behind either.
    let mut bad = media;
    let MediaPayload::Image(v) = &mut bad[1].payload else { unreachable!() };
    v.pos_x.pop();
    assert!(tower.encode_media(&ctx, &mut freed, &bad, 0, false).is_err());
    assert!(freed.gemma4_vision.is_none());
    assert_eq!(ctx.current_allocated(), before);
}
