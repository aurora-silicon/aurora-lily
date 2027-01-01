use super::*;
use crate::engine::proposals::VerifyCost;

#[test]
fn batch_verify_cost_preserves_solo_and_scales_for_batch() {
    let base = VerifyCost::DEFAULT;
    let solo = batch_verify_cost(base, 1);
    assert_eq!(solo.first, base.first);
    assert_eq!(solo.marginal, base.marginal);

    let b2 = batch_verify_cost(base, 2);
    let b4 = batch_verify_cost(base, 4);
    assert!(b2.first > 1.0 && b2.first < base.first);
    assert!(b2.marginal > 0.0 && b2.marginal < base.marginal);
    assert!(b4.first > 1.0 && b4.first < b2.first);
    assert!(b4.marginal > 0.0 && b4.marginal < b2.marginal);
}

#[test]
fn apply_batched_dflash2_budget_shifts_rows_toward_high_confidence_sessions() {
    let proposals = vec![
        // High-confidence boilerplate stream.
        DFlash2BatchProposal {
            tokens: vec![10, 11, 12, 13, 14, 15, 16],
            probs: vec![0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93],
        },
        // High-entropy creative stream.
        DFlash2BatchProposal {
            tokens: vec![20, 21, 22, 23, 24, 25, 26],
            probs: vec![0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05],
        },
        // Medium-confidence stream that drops off after 2 tokens.
        DFlash2BatchProposal {
            tokens: vec![30, 31, 32, 33, 34, 35, 36],
            probs: vec![0.96, 0.92, 0.20, 0.15, 0.10, 0.10, 0.10],
        },
        // Very low confidence stream.
        DFlash2BatchProposal {
            tokens: vec![40, 41, 42, 43, 44, 45, 46],
            probs: vec![0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        },
    ];
    let caps = [7, 7, 7, 7];
    let (tokens, alloc) = apply_batched_dflash2_budget(
        &proposals,
        &caps,
        12,
        4,
        Some(VerifyCost::DEFAULT),
    );

    let total: usize = alloc.iter().sum();
    assert!(total <= 12, "allocated {total} exceeds spare=12");
    assert!(
        alloc[0] > alloc[2] && alloc[2] > alloc[1] && alloc[1] == 0 && alloc[3] == 0,
        "expected skewed allocation favoring high-confidence sessions, got {alloc:?}"
    );
    for (toks, (prop, &k)) in tokens.iter().zip(proposals.iter().zip(&alloc)) {
        assert_eq!(toks.len(), k);
        assert_eq!(toks.as_slice(), &prop.tokens[..k]);
    }
}

#[test]
fn apply_batched_dflash2_budget_handles_ungated_and_nonfinite_probs() {
    let proposals = vec![
        DFlash2BatchProposal {
            tokens: vec![1, 2, 3, 4],
            probs: vec![0.9, 0.8, f32::NAN, 0.9],
        },
        DFlash2BatchProposal {
            tokens: vec![5, 6, 7, 8],
            probs: vec![0.7, 0.6, 0.5, 0.4],
        },
    ];
    let caps = [4, 3];
    let (tokens, alloc) = apply_batched_dflash2_budget(&proposals, &caps, 4, 2, None);
    assert_eq!(alloc.iter().sum::<usize>(), 4);
    assert!(alloc[0] <= 2, "NaN probability at index 2 must stop allocation");
    assert!(alloc[1] <= 3);
    assert_eq!(tokens[0].len(), alloc[0]);
    assert_eq!(tokens[1].len(), alloc[1]);
}

#[test]
fn apply_batched_dflash2_budget_respects_mixed_spare_and_full_batch_width() {
    // Simulates a B = 4 packed batch where 1 session already consumed 6 copy
    // rows (leaving `spare = 6`) and 1 session has `left == 1`, so only 2
    // neural sessions draft. The allocator must stay within `spare = 6` and
    // preserve the highest-confidence stream rather than over-allocating and
    // relying on index-order trimming.
    let proposals = vec![
        DFlash2BatchProposal {
            tokens: vec![1, 2, 3, 4, 5, 6],
            probs: vec![0.99, 0.98, 0.97, 0.96, 0.95, 0.94],
        },
        DFlash2BatchProposal {
            tokens: vec![10, 11, 12, 13, 14, 15],
            probs: vec![0.60, 0.55, 0.50, 0.45, 0.40, 0.35],
        },
    ];
    let caps = [6, 6];
    let (tokens, alloc) = apply_batched_dflash2_budget(
        &proposals,
        &caps,
        6,
        4,
        Some(VerifyCost::DEFAULT),
    );
    let total: usize = alloc.iter().sum();
    assert!(total <= 6, "allocated {total} exceeds remaining spare=6");
    assert!(
        alloc[0] > alloc[1],
        "higher-confidence stream should receive the bulk of remaining spare: {alloc:?}"
    );
    assert_eq!(tokens[0].len(), alloc[0]);
    assert_eq!(tokens[1].len(), alloc[1]);
}

#[cfg(target_os = "linux")]
mod gpu_tests {
    use super::*;
    use crate::dflash2::{
        DFlash2Config, DFlash2ConvWeights, DFlash2LayerWeights, DFlash2Scratch,
        DFlash2SelectorWeights, DFlash2State, DFlash2Weights, SoftcapMode,
        quantize_bf16_to_q8_0, quantize_bf16_to_q8_0_nax_tile_into,
        ring_slots_for_window,
    };
    use crate::gguf::GgmlType;
    use crate::kernels::qwen_gguf::QWeight;
    use crate::kernels::sample::{DraftDists, SamplingParams};
    use crate::metal::MetalContext;
    use crate::moe_ffn::embed_rows;
    use crate::weights::{GgufLinear, LinearWeights};
    use half::bf16;

    struct SyntheticFixture {
        ctx: MetalContext,
        cfg: DFlash2Config,
        weights: DFlash2Weights,
        embed_tokens: LinearWeights,
        lm_head: LinearWeights,
        rng: std::cell::Cell<u64>,
    }

    impl SyntheticFixture {
        fn new(is_causal: bool, with_conv_and_selector: bool) -> Result<Self> {
            Self::new_configured(
                is_causal,
                with_conv_and_selector,
                256,
                false,
                GgmlType::Bf16,
            )
        }

        fn new_configured(
            is_causal: bool,
            with_conv_and_selector: bool,
            vocab: usize,
            repack_draft_q8: bool,
            lm_head_ty: GgmlType,
        ) -> Result<Self> {
            let ctx = MetalContext::new()?;
            let (h, nq, nkv, hd, ff, window) = (128usize, 2, 1, 128, 256, 512);
            let ring_slots = ring_slots_for_window(window)?;
            let cfg = DFlash2Config {
                is_v2: with_conv_and_selector,
                hidden_size: h,
                vocab_size: vocab,
                valid_vocab_size: vocab,
                num_hidden_layers: 2,
                intermediate_size: ff,
                num_attention_heads: nq,
                num_key_value_heads: nkv,
                head_dim: hd,
                rms_norm_eps: 1e-6,
                is_causal,
                layer_is_causal: vec![is_causal; 2],
                layer_sliding_window: vec![Some(window); 2],
                sliding_window: window,
                ring_slots,
                rope_theta: 10_000.0,
                block_size: 8,
                target_layer_ids: vec![0, 1],
                mask_token_id: (vocab - 1) as u32,
                conv_kernel_size: if with_conv_and_selector { 2 } else { 0 },
                conv_group_size: if with_conv_and_selector { 16 } else { 0 },
                selector_rank: if with_conv_and_selector { 64 } else { 0 },
                selector_top_k: 16,
                output_multiplier: 1.0,
                final_logit_softcapping: 0.0,
                softcap_mode: SoftcapMode::BeforeCorrection,
                identity: [0; 32],
            };

            let rng = std::cell::Cell::new(0x1234_5678_9abc_def0u64);
            let next_bf16 = || -> u16 {
                let next = rng
                    .get()
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                rng.set(next);
                let f = (((next >> 33) as u32) as f32 / (u32::MAX as f32)) * 0.4 - 0.2;
                bf16::from_f32(f).to_bits()
            };
            let make_bf16 = |shape: &[usize]| -> Result<Tensor> {
                let n: usize = shape.iter().product();
                let data: Vec<u16> = (0..n).map(|_| next_bf16()).collect();
                Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&data),
                    shape,
                    DType::BF16,
                )
            };
            let make_lin_bf16 = |rows: usize, cols: usize| -> Result<LinearWeights> {
                let data: Vec<u16> = (0..rows * cols).map(|_| next_bf16()).collect();
                let qw = QWeight::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&data),
                    GgmlType::Bf16,
                    cols,
                    rows,
                )?;
                Ok(LinearWeights::Gguf(GgufLinear { parts: vec![qw] }))
            };
            let make_draft_lin = |rows: usize, cols: usize| -> Result<LinearWeights> {
                let data: Vec<u16> = (0..rows * cols).map(|_| next_bf16()).collect();
                let raw_bf16 = bytemuck::cast_slice(&data);
                let qw = if repack_draft_q8 && cols.is_multiple_of(32) {
                    let out_bytes =
                        crate::kernels::glm53::repack_q8_0_nax_tile_bytes(cols, rows)?;
                    let mut rep = vec![0u8; out_bytes];
                    quantize_bf16_to_q8_0_nax_tile_into(raw_bf16, cols, rows, &mut rep);
                    let t = Tensor::from_bytes(&ctx, &rep, &[out_bytes], DType::I8)?;
                    QWeight::new_repacked_q8_0(t, cols, rows)?
                } else {
                    QWeight::from_bytes(&ctx, raw_bf16, GgmlType::Bf16, cols, rows)?
                };
                Ok(LinearWeights::Gguf(GgufLinear { parts: vec![qw] }))
            };
            let make_head_lin = |rows: usize, cols: usize| -> Result<LinearWeights> {
                let data: Vec<u16> = (0..rows * cols).map(|_| next_bf16()).collect();
                let raw_bf16 = bytemuck::cast_slice(&data);
                let qw = match lm_head_ty {
                    GgmlType::Q8_0 => {
                        let q8 = quantize_bf16_to_q8_0(raw_bf16, rows, cols);
                        QWeight::from_bytes(&ctx, &q8, GgmlType::Q8_0, cols, rows)?
                    }
                    GgmlType::Bf16 => {
                        QWeight::from_bytes(&ctx, raw_bf16, GgmlType::Bf16, cols, rows)?
                    }
                    other => anyhow::bail!("unsupported test lm_head dtype {other:?}"),
                };
                Ok(LinearWeights::Gguf(GgufLinear { parts: vec![qw] }))
            };

            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for _ in 0..cfg.num_hidden_layers {
                let (attention_conv, mlp_conv) = if with_conv_and_selector {
                    (
                        Some(DFlash2ConvWeights {
                            base_kernel: make_bf16(&[2, cfg.conv_kernel_size, h])?,
                            kernel_projection: make_draft_lin(cfg.conv_proj_out(), h)?,
                        }),
                        Some(DFlash2ConvWeights {
                            base_kernel: make_bf16(&[2, cfg.conv_kernel_size, h])?,
                            kernel_projection: make_draft_lin(cfg.conv_proj_out(), h)?,
                        }),
                    )
                } else {
                    (None, None)
                };
                layers.push(DFlash2LayerWeights {
                    input_layernorm: make_bf16(&[h])?,
                    post_attention_layernorm: make_bf16(&[h])?,
                    q_norm: make_bf16(&[hd])?,
                    k_norm: make_bf16(&[hd])?,
                    q_proj: make_draft_lin(nq * hd, h)?,
                    k_proj: make_draft_lin(nkv * hd, h)?,
                    v_proj: make_draft_lin(nkv * hd, h)?,
                    o_proj: make_draft_lin(h, nq * hd)?,
                    gate_proj: make_draft_lin(ff, h)?,
                    up_proj: make_draft_lin(ff, h)?,
                    down_proj: make_draft_lin(h, ff)?,
                    attention_conv,
                    mlp_conv,
                });
            }
            let selector = if with_conv_and_selector {
                Some(DFlash2SelectorWeights {
                    hidden_projection: make_draft_lin(cfg.selector_rank, h)?,
                    predecessor_codebook: make_bf16(&[vocab, cfg.selector_rank])?,
                    successor_codebook: make_bf16(&[vocab, cfg.selector_rank])?,
                })
            } else {
                None
            };
            let weights = DFlash2Weights {
                verify_cost: None,
                hybrid_path: None,
                config: cfg.clone(),
                fc: make_draft_lin(h, cfg.target_layer_ids.len() * h)?,
                hidden_norm: make_bf16(&[h])?,
                layers,
                norm: make_bf16(&[h])?,
                selector,
                buffers: Vec::new(),
                bytes: 0,
            };
            let embed_tokens = make_lin_bf16(vocab, h)?;
            let lm_head = make_head_lin(vocab, h)?;
            Ok(Self { ctx, cfg, weights, embed_tokens, lm_head, rng })
        }

        fn random_bf16(&self, shape: &[usize]) -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let mut data = Vec::with_capacity(n);
            for _ in 0..n {
                let next = self
                    .rng
                    .get()
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                self.rng.set(next);
                let f = (((next >> 33) as u32) as f32 / (u32::MAX as f32)) * 0.5 - 0.25;
                data.push(bf16::from_f32(f).to_bits());
            }
            Tensor::from_bytes(
                &self.ctx,
                bytemuck::cast_slice(&data),
                shape,
                DType::BF16,
            )
        }

        fn make_populated_state(
            &self,
            pos: usize,
            rope_delta: i64,
        ) -> Result<DFlash2State> {
            let state = DFlash2State::new(&self.ctx, &self.cfg)?;
            let sc =
                DFlash2Scratch::new(&self.ctx, &self.cfg, self.cfg.block_size, None)?;
            let dequant = Tensor::zeros(
                &self.ctx,
                &[self.cfg.dequant_scratch_elems(pos.max(1))],
                DType::BF16,
            )?;
            let k_taps = self.cfg.target_layer_ids.len();
            let fill_rows = pos.min(self.cfg.sliding_window);
            let start_pos = pos - fill_rows;
            if fill_rows > 0 {
                let aux =
                    self.random_bf16(&[fill_rows, k_taps * self.cfg.hidden_size])?;
                let pass = self.ctx.begin()?;
                self.weights.materialize_ctx(
                    &self.ctx, &pass, &state, &sc, &aux, fill_rows, fill_rows,
                    start_pos, rope_delta, &dequant,
                )?;
                pass.commit_wait()?;
            }
            Ok(state)
        }

        fn run_single(
            &self,
            state: &DFlash2State,
            pos: usize,
            rope_delta: i64,
            first: u32,
            drafts: usize,
            params: SamplingParams,
        ) -> Result<DFlash2BatchProposal> {
            self.run_single_with_head(
                state,
                pos,
                rope_delta,
                first,
                drafts,
                params,
                &self.lm_head,
                true,
                None,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn run_single_with_head(
            &self,
            state: &DFlash2State,
            pos: usize,
            rope_delta: i64,
            first: u32,
            drafts: usize,
            params: SamplingParams,
            lm_head: &LinearWeights,
            wide_head: bool,
            narrow_range: Option<(usize, usize)>,
        ) -> Result<DFlash2BatchProposal> {
            let sc = DFlash2Scratch::new(
                &self.ctx,
                &self.cfg,
                self.cfg.block_size,
                narrow_range,
            )?;
            let dequant = Tensor::zeros(
                &self.ctx,
                &[self.cfg.dequant_scratch_elems(self.cfg.block_size)],
                DType::BF16,
            )?;
            let out_tokens = Tensor::zeros(&self.ctx, &[drafts], DType::U32)?;
            let out_probs = Tensor::zeros(&self.ctx, &[drafts], DType::F32)?;
            let dists = DraftDists::new(&self.ctx, self.cfg.max_drafts())?;
            let block_len = self.cfg.attn_block_len(drafts);
            let mut ids = vec![self.cfg.mask_token_id; block_len];
            ids[0] = first;
            let ids_view = sc.block_ids.view(0, &[block_len])?;
            ids_view.write_bytes(bytemuck::cast_slice(&ids))?;

            let pass = self.ctx.begin_concurrent()?;
            let x_view = sc.x.view(0, &[block_len, self.cfg.hidden_size])?;
            embed_rows(&self.ctx, &pass, &self.embed_tokens, &ids_view, &x_view)?;
            pass.level_barrier(&[&x_view])?;
            let step = state.next_rng_step(drafts);
            self.weights.encode_draft_block(
                &self.ctx,
                &pass,
                state,
                &sc,
                lm_head,
                wide_head,
                &sc.block_ids,
                Pos::host(pos),
                rope_delta,
                drafts,
                &params,
                step,
                &out_tokens,
                &out_probs,
                &dists,
                &dequant,
            )?;
            pass.end()?.commit()?.wait_polled()?;
            Ok(DFlash2BatchProposal {
                tokens: out_tokens.to_u32()?,
                probs: out_probs.to_f32()?,
            })
        }
    }

    /// The real Qwen4 drafter has both 512-row convolution projections
    /// and wide QKV and MLP groups. Feed seeded activations so the test
    /// fits on a non-matrix GPU without loading the target model.
    #[test]
    #[ignore = "requires LILY_DFLASH2 pointing at Qwen4-35B-A3B-Dflash2 on a G16 GPU"]
    fn qwen4_bf16_checkpoint_batched_body_matches_serial() -> Result<()> {
        qwen4_bf16_checkpoint_body(false)
    }

    /// Compare this case in interleaved builds on the same device. The old
    /// packed reduction fails the final parity check after printing all rows.
    #[test]
    #[ignore = "timing only, requires LILY_DFLASH2 on a G16 GPU"]
    fn qwen4_bf16_checkpoint_batched_body_timing() -> Result<()> {
        qwen4_bf16_checkpoint_body(true)
    }

    fn qwen4_bf16_checkpoint_body(measure: bool) -> Result<()> {
        use crate::dflash2::{DFlash2Pack, DFlash2TargetInfo, dflash2_dir_from_env};
        use crate::kernels::qwen_gguf::use_g16_kernels;
        use rand::{Rng, SeedableRng, rngs::StdRng};
        use std::time::{Duration, Instant};

        let dir = dflash2_dir_from_env()
            .ok_or_else(|| anyhow::anyhow!("set LILY_DFLASH2"))?;
        crate::instance::acquire()?;
        let ctx = MetalContext::new()?;
        ensure!(
            use_g16_kernels(&ctx) && ctx.max_workgroup_invocations() >= 256,
            "requires G16 kernels and 256-thread workgroups"
        );
        ensure!(!measure || !ctx.profiling(), "timing requires LILY_KERNEL_PROFILE=0");
        let target = DFlash2TargetInfo {
            hidden_size: 2048,
            vocab_size: 248320,
            valid_vocab_size: 248320,
            num_hidden_layers: 40,
            allow_final_norm_tap: false,
        };
        let weights =
            DFlash2Weights::load_with_pack(&ctx, &dir, target, DFlash2Pack::Bf16)?;
        let cfg = &weights.config;
        ensure!(
            cfg.is_causal && cfg.block_size == 8 && cfg.conv_proj_out() == 512,
            "expected the causal Qwen4 DFlash2 checkpoint"
        );
        let h = cfg.hidden_size;
        let b = cfg.block_size;
        let solo = DFlash2Scratch::new_with_prefill_cap(&ctx, cfg, 300, b, None)?;
        let batch = DFlash2Scratch::new_with_batch(&ctx, cfg, b, b, 2, None)?;
        let dequant =
            Tensor::zeros(&ctx, &[cfg.dequant_scratch_elems(300)], DType::BF16)?;
        let mut rng = StdRng::seed_from_u64(1703);
        let mut fill = |t: &Tensor| {
            let bits: Vec<u16> = (0..t.numel())
                .map(|_| bf16::from_f32(rng.gen_range(-0.25..0.25)).to_bits())
                .collect();
            t.write_bytes(bytemuck::cast_slice(&bits))
        };

        // Exercise both one-chunk and split attention with the same KV
        // rings in each run. Only context materialization writes the rings.
        let states = [DFlash2State::new(&ctx, cfg)?, DFlash2State::new(&ctx, cfg)?];
        let sessions = [(&states[0], 7usize, 0i64), (&states[1], 300, -2)];
        for (state, pos, delta) in sessions {
            let aux = prefix_rows(&solo.aux_prefill, pos)?;
            fill(&aux)?;
            let pass = ctx.begin()?;
            weights.materialize_ctx(
                &ctx, &pass, state, &solo, &aux, pos, pos, 0, delta, &dequant,
            )?;
            pass.commit_wait()?;
        }

        let mut mismatches = 0;
        for drafts in [[7usize, 5], [4, 4], [3, 3]] {
            let block = cfg.attn_block_len(drafts[0].max(drafts[1]));
            let rows = 2 * block;
            let input = prefix_rows(&batch.x, rows)?;
            fill(&input)?;
            // The residual adds mutate x. Restore each input before the timer,
            // including padding. Never overlap writes with an in-flight pass.
            let seed = input.raw_bytes().to_vec();
            let serial = |i: usize| -> Result<(Tensor, Duration)> {
                let (state, pos, delta) = sessions[i];
                let n = drafts[i];
                let len = cfg.attn_block_len(n);
                let start = 2 * i * block * h;
                let end = start + 2 * len * h;
                prefix_rows(&solo.x, len)?.write_bytes(&seed[start..end])?;
                let t = Instant::now();
                let pass = ctx.begin_concurrent()?;
                let pred = weights.encode_draft_block_body(
                    &ctx,
                    &pass,
                    state,
                    &solo,
                    Pos::host(pos),
                    delta,
                    n,
                    &dequant,
                )?;
                pass.end()?.commit()?.wait_polled()?;
                Ok((pred, t.elapsed()))
            };
            let mut expected = Vec::new();
            for i in 0..sessions.len() {
                let (pred, _) = serial(i)?;
                let values = pred.to_f32()?;
                assert!(values.iter().all(|v| v.is_finite()));
                assert!(values.iter().any(|&v| v != 0.0));
                expected.push(pred.raw_bytes().to_vec());
            }

            // Match run_dflash2_draft_batch including the shorter lane's
            // logical length and the padding before the next session.
            let lanes = [0, 1].map(|i| {
                let (state, pos, delta) = sessions[i];
                (state, pos, delta, i * block, cfg.attn_block_len(drafts[i]))
            });
            let run_batch = || -> Result<(Tensor, Duration)> {
                input.write_bytes(&seed)?;
                let t = Instant::now();
                let pass = ctx.begin_concurrent()?;
                pass.set_label("qwen4_bf16_checkpoint_batch");
                pass.set_short();
                let packed = encode_draft_block_body_batch_lanes(
                    &weights, &ctx, &pass, &lanes, &batch, block, &dequant,
                )?;
                pass.end()?.commit()?.wait_polled()?;
                Ok((packed, t.elapsed()))
            };
            let (packed, _) = run_batch()?;

            for (i, reference) in expected.iter().enumerate() {
                let actual = packed.view((i * block + 1) * h, &[drafts[i], h])?;
                assert_eq!(actual.byte_len(), reference.len());
                let different = actual
                    .raw_bytes()
                    .chunks_exact(2)
                    .zip(reference.chunks_exact(2))
                    .filter(|(a, b)| a != b)
                    .count();
                // Print a compact serial fingerprint for comparison with
                // the control build. The assertion compares every BF16 bit.
                let digest =
                    reference.iter().fold(0xcbf29ce484222325u64, |hash, &x| {
                        (hash ^ u64::from(x)).wrapping_mul(0x100000001b3)
                    });
                eprintln!(
                    "drafts={drafts:?} lane={i} serial={digest:016x} different={different}/{}",
                    actual.numel()
                );
                mismatches += different;
            }

            if measure {
                // Check replay against each build's own first output. The
                // serial-vs-packed assertion still runs on both builds.
                let saved = packed.raw_bytes().to_vec();
                let run_serial = || -> Result<Duration> {
                    let mut elapsed = Duration::ZERO;
                    for (i, reference) in expected.iter().enumerate() {
                        let (pred, dt) = serial(i)?;
                        elapsed += dt;
                        ensure!(
                            pred.raw_bytes() == reference.as_slice(),
                            "serial replay drift at {rows} rows, lane {i}"
                        );
                    }
                    Ok(elapsed)
                };
                let run_packed = || -> Result<Duration> {
                    let (pred, dt) = run_batch()?;
                    for (i, reference) in expected.iter().enumerate() {
                        let start = 2 * (i * block + 1) * h;
                        let end = start + reference.len();
                        ensure!(
                            pred.raw_bytes()[start..end] == saved[start..end],
                            "packed replay drift at {rows} rows, lane {i}"
                        );
                    }
                    Ok(dt)
                };
                const WARM: usize = 8;
                const REPS: usize = 32;
                let mut times = Vec::with_capacity(REPS);
                for j in 0..WARM + REPS {
                    let (solo, batch) = if j % 2 == 0 {
                        (run_serial()?, run_packed()?)
                    } else {
                        let dt = run_packed()?;
                        (run_serial()?, dt)
                    };
                    if j >= WARM {
                        times.push((solo.as_nanos(), batch.as_nanos()));
                    }
                }
                for (j, (serial_ns, packed_ns)) in times.into_iter().enumerate() {
                    eprintln!(
                        "dfbody rows={rows} sample={j} serial_ns={serial_ns} packed_ns={packed_ns}"
                    );
                }
            }

            if ctx.profiling() {
                let kernels: Vec<_> = crate::metal::profile::take()
                    .into_iter()
                    .filter(|p| p.label == "qwen4_bf16_checkpoint_batch")
                    .flat_map(|p| p.kernels)
                    .map(|k| k.name)
                    .collect();
                let count = |name: &str| kernels.iter().filter(|&&k| k == name).count();
                let wide = count("dflash2_g16_bf16");
                let narrow = count("dflash2_g16_bf16_narrow");
                eprintln!("rows={rows} wide={wide} narrow={narrow}");
                assert!(!kernels.is_empty());
                let layers =
                    if rows > GEMV_MAX_ROWS_WIDE { cfg.num_hidden_layers } else { 0 };
                assert_eq!((wide, narrow), (4 * layers, 2 * layers));
            }
        }
        assert_eq!(mismatches, 0, "batched BF16 prediction values changed");
        Ok(())
    }

    #[test]
    fn batched_dflash2_matches_single_request_bit_for_bit_b2_and_b4() -> Result<()> {
        for is_causal in [true, false] {
            let fx = SyntheticFixture::new(is_causal, true)?;
            let params = SamplingParams::greedy();

            // Test both B = 2 and B = 4 with diverse positions (including
            // short context, split-K >= 256, and ring wrap > 544) and
            // distinct per-session rope_deltas.
            type SessionSpec = (usize, i64, u32, usize);
            let cases: &[(&[SessionSpec], &str)] = &[
                (&[(7, 0, 12, 3), (300, -2, 77, 3)], "B=2 equal drafts=3"),
                (&[(9, 0, 5, 7), (560, 1, 99, 5)], "B=2 wrap + mixed drafts"),
                (
                    &[(5, 0, 11, 3), (42, -1, 33, 3), (280, 0, 55, 3), (570, 2, 88, 2)],
                    "B=4 mixed pos/rope_delta/drafts",
                ),
                (
                    &[(8, 0, 15, 5), (50, 0, 44, 5), (275, -1, 66, 5), (555, 1, 91, 5)],
                    "B=4 wide total_pred=20 chunked lm_head",
                ),
            ];

            for &(sessions, label) in cases {
                let batch = sessions.len();
                let states: Vec<DFlash2State> = sessions
                    .iter()
                    .map(|&(pos, delta, _, _)| fx.make_populated_state(pos, delta))
                    .collect::<Result<_>>()?;

                // Single-request golden reference.
                let mut expected = Vec::with_capacity(batch);
                for (st, &(pos, delta, first, drafts)) in states.iter().zip(sessions) {
                    st.reset_rng();
                    expected
                        .push(fx.run_single(st, pos, delta, first, drafts, params)?);
                }

                // Reset RNG counters and run ONE shared batched GPU pass.
                for st in &states {
                    st.reset_rng();
                }
                let batch_sc =
                    DFlash2BatchScratch::new(&fx.ctx, &fx.cfg, batch, None, false)?;
                let dists: Vec<DraftDists> = (0..batch)
                    .map(|_| DraftDists::new(&fx.ctx, fx.cfg.max_drafts()))
                    .collect::<Result<_>>()?;
                let reqs: Vec<DFlash2BatchRequest<'_>> = states
                    .iter()
                    .zip(sessions.iter())
                    .zip(dists.iter())
                    .map(|((st, &(pos, delta, first, drafts)), d)| {
                        DFlash2BatchRequest {
                            state: st,
                            pos,
                            rope_delta: delta,
                            first,
                            drafts,
                            params,
                            wide_head: true,
                            dists: d,
                        }
                    })
                    .collect();

                let actual = run_dflash2_draft_batch(
                    &fx.weights,
                    &fx.ctx,
                    &fx.lm_head,
                    &batch_sc,
                    &batch_sc.dequant,
                    &reqs,
                    |pass, ids, x| embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x),
                )?;

                let block_len = sessions
                    .iter()
                    .map(|&(_, _, _, d)| fx.cfg.attn_block_len(d))
                    .max()
                    .unwrap_or(0);
                let total_rows = batch * block_len;
                assert_eq!(actual.len(), expected.len());
                for (bi, (got, exp)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        got.tokens, exp.tokens,
                        "token mismatch (is_causal={is_causal}, {label}, session {bi})"
                    );
                    if total_rows <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT {
                        let got_bits: Vec<u32> =
                            got.probs.iter().map(|p| p.to_bits()).collect();
                        let exp_bits: Vec<u32> =
                            exp.probs.iter().map(|p| p.to_bits()).collect();
                        assert_eq!(
                            got_bits, exp_bits,
                            "prob bit mismatch (is_causal={is_causal}, {label}, session {bi}): got {:?} vs exp {:?}",
                            got.probs, exp.probs
                        );
                    } else {
                        for (j, (&gp, &ep)) in
                            got.probs.iter().zip(&exp.probs).enumerate()
                        {
                            assert!(
                                (gp - ep).abs() <= 1e-4,
                                "prob mismatch > 1e-4 (is_causal={is_causal}, {label}, session {bi}, pos {j}): got {gp} vs exp {ep}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn batched_dflash2_isolates_per_session_kv_rings() -> Result<()> {
        let fx = SyntheticFixture::new(true, true)?;
        let params = SamplingParams::greedy();
        let mut states = vec![
            fx.make_populated_state(24, 0)?,
            fx.make_populated_state(48, 0)?,
            fx.make_populated_state(12, 0)?,
            fx.make_populated_state(300, 0)?,
        ];
        let batch_sc = DFlash2BatchScratch::new(&fx.ctx, &fx.cfg, 4, None, false)?;
        let dists: Vec<DraftDists> = (0..4)
            .map(|_| DraftDists::new(&fx.ctx, fx.cfg.max_drafts()))
            .collect::<Result<_>>()?;
        let anchors = [10u32, 20, 30, 40];
        let positions = [24usize, 48, 12, 300];

        let run_once = |sts: &[DFlash2State]| -> Result<Vec<DFlash2BatchProposal>> {
            for st in sts {
                st.reset_rng();
            }
            let reqs: Vec<DFlash2BatchRequest<'_>> = (0..4)
                .map(|i| DFlash2BatchRequest {
                    state: &sts[i],
                    pos: positions[i],
                    rope_delta: 0,
                    first: anchors[i],
                    drafts: 4,
                    params,
                    wide_head: true,
                    dists: &dists[i],
                })
                .collect();
            run_dflash2_draft_batch(
                &fx.weights,
                &fx.ctx,
                &fx.lm_head,
                &batch_sc,
                &batch_sc.dequant,
                &reqs,
                |pass, ids, x| embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x),
            )
        };

        let before = run_once(&states)?;
        // Replace session 0's KV ring with completely different data.
        states[0] = fx.make_populated_state(24, 0)?;
        let after = run_once(&states)?;

        // Sessions 1..4 must be bit-for-bit unaffected by session 0's ring change.
        for i in 1..4 {
            assert_eq!(before[i].tokens, after[i].tokens, "session {i} tokens leaked");
            let b_bits: Vec<u32> =
                before[i].probs.iter().map(|p| p.to_bits()).collect();
            let a_bits: Vec<u32> = after[i].probs.iter().map(|p| p.to_bits()).collect();
            assert_eq!(b_bits, a_bits, "session {i} probs leaked");
        }
        Ok(())
    }

    #[test]
    fn batched_dflash2_b1_b2_b4_b8_mixed_pos_wraps_joins_and_departures() -> Result<()>
    {
        for is_causal in [true, false] {
            let fx = SyntheticFixture::new(is_causal, true)?;
            let params = SamplingParams::greedy();
            let max_batch = 8usize;
            let batch_sc =
                DFlash2BatchScratch::new(&fx.ctx, &fx.cfg, max_batch, None, false)?;
            let dists: Vec<DraftDists> = (0..max_batch)
                .map(|_| DraftDists::new(&fx.ctx, fx.cfg.max_drafts()))
                .collect::<Result<_>>()?;

            // Simulate dynamic joins, departures, inactive (drafts = 0) slots,
            // mixed positions (short, 1K, 4K, 16K across ring wrap boundaries),
            // and varying draft lengths reusing ONE preallocated scratch.
            type SessionSpec = (usize, i64, u32, usize);
            let steps: &[(&[SessionSpec], &str)] = &[
                (&[(12, 0, 7, 4)], "step1 B=1 solo fast path"),
                (&[(12, 0, 7, 4), (1024, -1, 41, 7)], "step2 B=2 join 1K"),
                (
                    &[
                        (16, 0, 9, 3),
                        (1030, -1, 42, 7),
                        (4096, 2, 83, 5),
                        (16_384, -3, 121, 2),
                    ],
                    "step3 B=4 join 4K + 16K",
                ),
                (
                    &[
                        (20, 0, 10, 5),
                        (543, 1, 22, 0), // inactive/empty slot at wrap edge
                        (544, -2, 33, 6),
                        (1035, 0, 44, 3),
                        (2048, 3, 55, 7),
                        (4100, -1, 66, 4),
                        (8192, 0, 77, 0), // second inactive/empty slot
                        (16_390, 2, 88, 7),
                    ],
                    "step4 B=8 mixed 1K/4K/16K + wraps + empty lanes",
                ),
                (
                    &[(545, -2, 34, 7), (4108, -1, 67, 2), (16_400, 2, 89, 5)],
                    "step5 B=3 after departures",
                ),
                (&[(4115, -1, 68, 6)], "step6 B=1 return to solo after B=8"),
            ];

            for &(sessions, label) in steps {
                let states: Vec<DFlash2State> = sessions
                    .iter()
                    .map(|&(pos, delta, _, _)| fx.make_populated_state(pos, delta))
                    .collect::<Result<_>>()?;

                let mut expected = Vec::with_capacity(sessions.len());
                for (st, &(pos, delta, first, drafts)) in states.iter().zip(sessions) {
                    if drafts == 0 {
                        expected.push(DFlash2BatchProposal {
                            tokens: Vec::new(),
                            probs: Vec::new(),
                        });
                    } else {
                        st.reset_rng();
                        expected.push(
                            fx.run_single(st, pos, delta, first, drafts, params)?,
                        );
                    }
                }

                for st in &states {
                    st.reset_rng();
                }
                let reqs: Vec<DFlash2BatchRequest<'_>> = states
                    .iter()
                    .zip(sessions.iter())
                    .zip(dists.iter())
                    .map(|((st, &(pos, delta, first, drafts)), d)| {
                        DFlash2BatchRequest {
                            state: st,
                            pos,
                            rope_delta: delta,
                            first,
                            drafts,
                            params,
                            wide_head: true,
                            dists: d,
                        }
                    })
                    .collect();

                let actual = run_dflash2_draft_batch(
                    &fx.weights,
                    &fx.ctx,
                    &fx.lm_head,
                    &batch_sc,
                    &batch_sc.dequant,
                    &reqs,
                    |pass, ids, x| embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x),
                )?;

                let active_count =
                    sessions.iter().filter(|&&(_, _, _, d)| d > 0).count();
                let block_len = sessions
                    .iter()
                    .filter(|&&(_, _, _, d)| d > 0)
                    .map(|&(_, _, _, d)| fx.cfg.attn_block_len(d))
                    .max()
                    .unwrap_or(0);
                let total_rows = active_count * block_len;

                assert_eq!(actual.len(), expected.len());
                for (bi, (got, exp)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        got.tokens, exp.tokens,
                        "token mismatch (is_causal={is_causal}, {label}, session {bi})"
                    );
                    if total_rows <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT {
                        let got_bits: Vec<u32> =
                            got.probs.iter().map(|p| p.to_bits()).collect();
                        let exp_bits: Vec<u32> =
                            exp.probs.iter().map(|p| p.to_bits()).collect();
                        assert_eq!(
                            got_bits, exp_bits,
                            "prob bit mismatch (is_causal={is_causal}, {label}, session {bi})"
                        );
                    } else {
                        for (j, (&gp, &ep)) in
                            got.probs.iter().zip(&exp.probs).enumerate()
                        {
                            assert!(
                                (gp - ep).abs() <= 1e-4,
                                "prob mismatch > 1e-4 (is_causal={is_causal}, {label}, session {bi}, pos {j}): got {gp} vs exp {ep}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn encode_draft_block_body_batch_glimmer_path_matches_solo_b1_to_b8() -> Result<()>
    {
        for is_causal in [true, false] {
            let fx = SyntheticFixture::new(is_causal, true)?;
            let max_batch = 8usize;
            let sc = DFlash2Scratch::new_with_batch(
                &fx.ctx,
                &fx.cfg,
                fx.cfg.block_size,
                fx.cfg.block_size,
                max_batch,
                None,
            )?;
            let dequant = Tensor::zeros(
                &fx.ctx,
                &[fx.cfg.dequant_scratch_elems(max_batch * fx.cfg.block_size)],
                DType::BF16,
            )?;
            let sc_solo =
                DFlash2Scratch::new(&fx.ctx, &fx.cfg, fx.cfg.block_size, None)?;

            let positions = [7usize, 300, 544, 1024, 2080, 4096, 8192, 16_384];
            let states: Vec<DFlash2State> = positions
                .iter()
                .map(|&pos| fx.make_populated_state(pos, -2))
                .collect::<Result<_>>()?;

            for &batch in &[1usize, 2, 4, 8] {
                let block_len = fx.cfg.block_size;
                let total_rows = batch * block_len;
                let h = fx.cfg.hidden_size;
                let x_in = fx.random_bf16(&[total_rows, h])?;

                // Run solo per-session reference using encode_draft_block_body_batch(B=1).
                let mut expected_bytes = Vec::with_capacity(total_rows * h * 2);
                for bi in 0..batch {
                    let row_bytes = block_len * h * 2;
                    sc_solo.x.view(0, &[block_len, h])?.write_bytes(
                        &x_in.raw_bytes()[bi * row_bytes..(bi + 1) * row_bytes],
                    )?;
                    let pass = fx.ctx.begin_concurrent()?;
                    let out = fx.weights.encode_draft_block_body_batch(
                        &fx.ctx,
                        &pass,
                        &[(&states[bi], positions[bi])],
                        &sc_solo,
                        -2,
                        &dequant,
                    )?;
                    pass.end()?.commit()?.wait_polled()?;
                    expected_bytes.extend_from_slice(out.raw_bytes());
                }

                // Run batched path across all `batch` sessions.
                sc.x.view(0, &[total_rows, h])?.write_bytes(x_in.raw_bytes())?;
                let state_pos: Vec<(&DFlash2State, usize)> =
                    (0..batch).map(|bi| (&states[bi], positions[bi])).collect();
                let pass = fx.ctx.begin_concurrent()?;
                let out_batch = fx.weights.encode_draft_block_body_batch(
                    &fx.ctx, &pass, &state_pos, &sc, -2, &dequant,
                )?;
                pass.end()?.commit()?.wait_polled()?;

                if total_rows <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT {
                    assert_eq!(
                        out_batch.raw_bytes(),
                        expected_bytes.as_slice(),
                        "body_batch bit mismatch (is_causal={is_causal}, B={batch})"
                    );
                } else {
                    let got = out_batch.to_f32()?;
                    let exp_u16: &[u16] = bytemuck::cast_slice(&expected_bytes);
                    for (idx, (&g, &eb)) in got.iter().zip(exp_u16).enumerate() {
                        let e = bf16::from_bits(eb).to_f32();
                        assert!(
                            (g - e).abs() <= 2e-2,
                            "body_batch mismatch > 2e-2 (is_causal={is_causal}, B={batch}, idx={idx}): got {g} vs exp {e}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn batched_dflash2_repacked_q8_matches_single_request_b2_and_b4() -> Result<()> {
        if !MetalContext::new()?.matrix_units() {
            return Ok(());
        }
        for is_causal in [true, false] {
            for lm_head_ty in [GgmlType::Bf16, GgmlType::Q8_0] {
                let fx = SyntheticFixture::new_configured(
                    is_causal, true, 1280, true, lm_head_ty,
                )?;
                let params = SamplingParams::greedy();

                // 1. Body-level bit invariance: repacked Q8_0 CMAT
                // (`dflash2_cmat_q8_0_repacked_sk*`) must produce bit-identical
                // hidden states between solo and B=2/B=4 for total_rows <= 16.
                let body_block_len = if is_causal { 4usize } else { fx.cfg.block_size };
                let body_batches: &[usize] =
                    if body_block_len <= 4 { &[2, 4] } else { &[2] };
                let body_positions = [7usize, 300, 560, 1024];
                let body_deltas = [0i64, -2, 1, 3];
                let body_states: Vec<DFlash2State> = body_positions
                    .iter()
                    .zip(body_deltas)
                    .map(|(&pos, delta)| fx.make_populated_state(pos, delta))
                    .collect::<Result<_>>()?;
                let sc_solo =
                    DFlash2Scratch::new(&fx.ctx, &fx.cfg, fx.cfg.block_size, None)?;
                let sc_batch = DFlash2Scratch::new_with_batch(
                    &fx.ctx,
                    &fx.cfg,
                    fx.cfg.block_size,
                    fx.cfg.block_size,
                    4,
                    None,
                )?;
                let dequant_body = Tensor::zeros(
                    &fx.ctx,
                    &[fx.cfg.dequant_scratch_elems(4 * fx.cfg.block_size)],
                    DType::BF16,
                )?;
                for &batch in body_batches {
                    let h = fx.cfg.hidden_size;
                    let total_rows = batch * body_block_len;
                    let x_in = fx.random_bf16(&[total_rows, h])?;
                    let mut expected_bytes = Vec::with_capacity(total_rows * h * 2);
                    for bi in 0..batch {
                        let row_bytes = body_block_len * h * 2;
                        sc_solo.x.view(0, &[body_block_len, h])?.write_bytes(
                            &x_in.raw_bytes()[bi * row_bytes..(bi + 1) * row_bytes],
                        )?;
                        let pass = fx.ctx.begin_concurrent()?;
                        let pred = fx.weights.encode_draft_block_body(
                            &fx.ctx,
                            &pass,
                            &body_states[bi],
                            &sc_solo,
                            Pos::host(body_positions[bi]),
                            body_deltas[bi],
                            body_block_len - 1,
                            &dequant_body,
                        )?;
                        pass.end()?.commit()?.wait_polled()?;
                        expected_bytes.extend_from_slice(pred.raw_bytes());
                    }

                    sc_batch
                        .x
                        .view(0, &[total_rows, h])?
                        .write_bytes(x_in.raw_bytes())?;
                    let states_arg: Vec<(&DFlash2State, usize, i64)> = (0..batch)
                        .map(|bi| {
                            (&body_states[bi], body_positions[bi], body_deltas[bi])
                        })
                        .collect();
                    let pass = fx.ctx.begin_concurrent()?;
                    let all_norm = encode_draft_block_body_batch_varlen(
                        &fx.weights,
                        &fx.ctx,
                        &pass,
                        &states_arg,
                        &sc_batch,
                        body_block_len,
                        &dequant_body,
                    )?;
                    pass.end()?.commit()?.wait_polled()?;
                    let mut actual_bytes = Vec::with_capacity(total_rows * h * 2);
                    let row_stride = h * 2;
                    for bi in 0..batch {
                        let start = (bi * body_block_len + 1) * row_stride;
                        let end = (bi + 1) * body_block_len * row_stride;
                        actual_bytes
                            .extend_from_slice(&all_norm.raw_bytes()[start..end]);
                    }
                    assert_eq!(
                        actual_bytes, expected_bytes,
                        "repacked Q8 body bit mismatch (is_causal={is_causal}, lm_head={lm_head_ty:?}, B={batch})"
                    );
                }

                // 2. Full end-to-end batched drafting at B=2 and B=4 (including
                // exact c=4 shape: 4x3 = 12 preds, 16 body rows, plus mixed lengths
                // and >16-row fallback).
                type SessionSpec = (usize, i64, u32, usize);
                let cases: &[(&[SessionSpec], &str)] = &[
                    (&[(7, 0, 12, 3), (300, -2, 77, 3)], "B=2 equal drafts=3"),
                    (&[(9, 0, 5, 7), (560, 1, 99, 5)], "B=2 wrap + mixed drafts=12"),
                    (
                        &[
                            (5, 0, 11, 3),
                            (42, -1, 33, 3),
                            (280, 0, 55, 3),
                            (570, 2, 88, 3),
                        ],
                        "B=4 equal drafts=3 (16 rows, 12 preds)",
                    ),
                    (
                        &[
                            (5, 0, 11, 3),
                            (42, -1, 33, 2),
                            (280, 0, 55, 3),
                            (570, 2, 88, 2),
                        ],
                        "B=4 mixed drafts (16 rows, 10 preds)",
                    ),
                    (
                        &[
                            (8, 0, 15, 5),
                            (50, 0, 44, 5),
                            (275, -1, 66, 5),
                            (555, 1, 91, 5),
                        ],
                        "B=4 wide (24 rows, 20 preds)",
                    ),
                ];

                for &(sessions, label) in cases {
                    let batch = sessions.len();
                    let states: Vec<DFlash2State> = sessions
                        .iter()
                        .map(|&(pos, delta, _, _)| fx.make_populated_state(pos, delta))
                        .collect::<Result<_>>()?;

                    let mut expected = Vec::with_capacity(batch);
                    for (st, &(pos, delta, first, drafts)) in
                        states.iter().zip(sessions)
                    {
                        st.reset_rng();
                        expected.push(
                            fx.run_single(st, pos, delta, first, drafts, params)?,
                        );
                    }

                    for st in &states {
                        st.reset_rng();
                    }
                    let batch_sc =
                        DFlash2BatchScratch::new(&fx.ctx, &fx.cfg, batch, None, false)?;
                    let dists: Vec<DraftDists> = (0..batch)
                        .map(|_| DraftDists::new(&fx.ctx, fx.cfg.max_drafts()))
                        .collect::<Result<_>>()?;
                    let reqs: Vec<DFlash2BatchRequest<'_>> = states
                        .iter()
                        .zip(sessions.iter())
                        .zip(dists.iter())
                        .map(|((st, &(pos, delta, first, drafts)), d)| {
                            DFlash2BatchRequest {
                                state: st,
                                pos,
                                rope_delta: delta,
                                first,
                                drafts,
                                params,
                                wide_head: true,
                                dists: d,
                            }
                        })
                        .collect();

                    let actual = run_dflash2_draft_batch(
                        &fx.weights,
                        &fx.ctx,
                        &fx.lm_head,
                        &batch_sc,
                        &batch_sc.dequant,
                        &reqs,
                        |pass, ids, x| {
                            embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x)
                        },
                    )?;

                    let block_len = sessions
                        .iter()
                        .map(|&(_, _, _, d)| fx.cfg.attn_block_len(d))
                        .max()
                        .unwrap_or(0);
                    let total_rows = batch * block_len;
                    let total_pred: usize = sessions.iter().map(|s| s.3).sum();
                    // BF16 lm_head with vocab >= 1024 uses the same CMAT variant for
                    // all m <= 16, giving bit-exact probs whenever body is also <= 16.
                    // Q8_0 lm_head switches from G16 (m <= 8) to CMAT (m = 9..=16),
                    // which has different FP32 summation order within ~1e-3.
                    let expect_exact_bits = lm_head_ty == GgmlType::Bf16
                        && total_rows <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT
                        && total_pred <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT;
                    assert_eq!(actual.len(), expected.len());
                    for (bi, (got, exp)) in actual.iter().zip(&expected).enumerate() {
                        if expect_exact_bits {
                            assert_eq!(
                                got.tokens, exp.tokens,
                                "token mismatch (repacked Q8, is_causal={is_causal}, lm_head={lm_head_ty:?}, {label}, session {bi})"
                            );
                            let got_bits: Vec<u32> =
                                got.probs.iter().map(|p| p.to_bits()).collect();
                            let exp_bits: Vec<u32> =
                                exp.probs.iter().map(|p| p.to_bits()).collect();
                            assert_eq!(
                                got_bits, exp_bits,
                                "prob bit mismatch (repacked Q8, is_causal={is_causal}, lm_head={lm_head_ty:?}, {label}, session {bi})"
                            );
                        } else {
                            let tol = if total_rows
                                > crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT
                            {
                                1.5e-2
                            } else {
                                2e-3
                            };
                            for (j, (&gp, &ep)) in
                                got.probs.iter().zip(&exp.probs).enumerate()
                            {
                                assert!(
                                    (gp - ep).abs() <= tol,
                                    "prob mismatch > {tol} (repacked Q8, is_causal={is_causal}, lm_head={lm_head_ty:?}, {label}, session {bi}, pos {j}): got {gp} vs exp {ep}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn batched_dflash2_narrow_lm_head_cmat_preserves_holes_and_wide_fallback()
    -> Result<()> {
        // Vocab = 4096 with narrow split (low_rows = 2048 >= 1024, spec_from = 4032,
        // spec_rows = 64 < 1024) exercises the exact split-variant CMAT path
        // (`n16_sk4` on low + `n16_sk16`/`n16_sk8` on spec) used by Qwen4-35B-A3B
        // while keeping `low_wgs + high_wgs == topk_part_wgs(vocab) == 2`.
        let vocab = 4096usize;
        let low_rows = 2048usize;
        let spec_from = 4032usize;
        let narrow_range = Some((low_rows, spec_from));
        let planted_mid_tok = 3000u32;

        let repack_draft_q8 = MetalContext::new()?.matrix_units();
        for lm_head_ty in [GgmlType::Q8_0, GgmlType::Bf16] {
            let fx = SyntheticFixture::new_configured(
                true,
                true,
                vocab,
                repack_draft_q8,
                lm_head_ty,
            )?;
            let params = SamplingParams::greedy();
            let h = fx.cfg.hidden_size;

            type SessionSpec = (usize, i64, u32, usize);
            let cases: &[(&[SessionSpec], &str)] = &[
                (
                    &[(7, 0, 12, 3), (45, -1, 33, 3), (280, 0, 55, 2), (570, 2, 88, 1)],
                    "B=4 mixed odd (total_pred=9 single CMAT narrow)",
                ),
                (
                    &[(7, 0, 12, 3), (45, -1, 33, 3), (280, 0, 55, 3), (570, 2, 88, 3)],
                    "B=4x3 (total_pred=12 single CMAT narrow)",
                ),
                (
                    &[(7, 0, 12, 3), (45, -1, 33, 2), (280, 0, 55, 3), (570, 2, 88, 2)],
                    "B=4 mixed (total_pred=10 single CMAT narrow)",
                ),
                (
                    &[(8, 0, 15, 5), (50, 0, 44, 4), (275, -1, 66, 4), (555, 1, 91, 4)],
                    "B=4 mixed odd tail (total_pred=17 chunked 16+1 narrow)",
                ),
                (
                    &[(8, 0, 15, 5), (50, 0, 44, 5), (275, -1, 66, 5), (555, 1, 91, 5)],
                    "B=4x5 (total_pred=20 chunked 16+4 narrow)",
                ),
            ];

            for &(sessions, label) in cases {
                let batch = sessions.len();
                let states: Vec<DFlash2State> = sessions
                    .iter()
                    .map(|&(pos, delta, _, _)| fx.make_populated_state(pos, delta))
                    .collect::<Result<_>>()?;
                let mut expected_narrow = Vec::with_capacity(batch);
                for (st, &(pos, delta, first, drafts)) in states.iter().zip(sessions) {
                    st.reset_rng();
                    expected_narrow.push(fx.run_single_with_head(
                        st,
                        pos,
                        delta,
                        first,
                        drafts,
                        params,
                        &fx.lm_head,
                        false,
                        narrow_range,
                    )?);
                }

                for st in &states {
                    st.reset_rng();
                }
                let batch_sc = DFlash2BatchScratch::new(
                    &fx.ctx,
                    &fx.cfg,
                    batch,
                    narrow_range,
                    true,
                )?;
                let dists: Vec<DraftDists> = (0..batch)
                    .map(|_| DraftDists::new(&fx.ctx, fx.cfg.max_drafts()))
                    .collect::<Result<_>>()?;
                let reqs: Vec<DFlash2BatchRequest<'_>> = states
                    .iter()
                    .zip(sessions.iter())
                    .zip(dists.iter())
                    .map(|((st, &(pos, delta, first, drafts)), d)| {
                        DFlash2BatchRequest {
                            state: st,
                            pos,
                            rope_delta: delta,
                            first,
                            drafts,
                            params,
                            wide_head: false,
                            dists: d,
                        }
                    })
                    .collect();

                let actual = run_dflash2_draft_batch(
                    &fx.weights,
                    &fx.ctx,
                    &fx.lm_head,
                    &batch_sc,
                    &batch_sc.dequant,
                    &reqs,
                    |pass, ids, x| embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x),
                )?;

                let total_pred: usize = sessions.iter().map(|s| s.3).sum();
                let narrow_buf = batch_sc
                    .batch_pred_logits_narrow
                    .as_ref()
                    .expect("strided narrow buffer allocated");
                let narrow_vals =
                    narrow_buf.view(0, &[total_pred * vocab])?.to_f32()?;
                for r in 0..total_pred {
                    let row = &narrow_vals[r * vocab..(r + 1) * vocab];
                    for (c, &v) in row[..low_rows].iter().enumerate() {
                        assert!(
                            v.is_finite(),
                            "narrow low logit non-finite ({lm_head_ty:?}, {label}, row {r}, col {c}): {v}"
                        );
                    }
                    for (c, &v) in row[low_rows..spec_from].iter().enumerate() {
                        assert!(
                            v.is_infinite() && v.is_sign_negative(),
                            "narrow hole corrupted ({lm_head_ty:?}, {label}, row {r}, col {}): {v}",
                            low_rows + c
                        );
                    }
                    for (c, &v) in row[spec_from..vocab].iter().enumerate() {
                        assert!(
                            v.is_finite(),
                            "narrow spec logit non-finite ({lm_head_ty:?}, {label}, row {r}, col {}): {v}",
                            spec_from + c
                        );
                    }
                }

                for (bi, (got, exp)) in actual.iter().zip(&expected_narrow).enumerate()
                {
                    for &tok in &got.tokens {
                        assert!(
                            (tok as usize) < low_rows || (tok as usize) >= spec_from,
                            "narrow batch emitted excluded token {tok} ({lm_head_ty:?}, {label}, session {bi})"
                        );
                    }
                    let block_len = sessions
                        .iter()
                        .map(|&(_, _, _, d)| fx.cfg.attn_block_len(d))
                        .max()
                        .unwrap_or(0);
                    let tol = if batch * block_len
                        > crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT
                    {
                        1.5e-2
                    } else {
                        2e-3
                    };
                    for (j, (&gp, &ep)) in got.probs.iter().zip(&exp.probs).enumerate()
                    {
                        assert!(
                            (gp - ep).abs() <= tol,
                            "narrow prob mismatch ({lm_head_ty:?}, {label}, session {bi}, pos {j}): got {gp} vs exp {ep}"
                        );
                    }
                }
            }

            // Multilingual / wide_head fallback: construct an lm_head whose excluded
            // row `planted_mid_tok` is strongly aligned with session 0's first
            // prediction hidden state so full-vocab mode MUST pick it while narrow
            // mode MUST ignore it and leave its slot at `-inf`.
            let sessions: [(usize, i64, u32, usize); 4] =
                [(7, 0, 12, 3), (45, -1, 33, 3), (280, 0, 55, 3), (570, 2, 88, 3)];
            let states: Vec<DFlash2State> = sessions
                .iter()
                .map(|&(pos, delta, _, _)| fx.make_populated_state(pos, delta))
                .collect::<Result<_>>()?;
            let batch_sc =
                DFlash2BatchScratch::new(&fx.ctx, &fx.cfg, 4, narrow_range, true)?;
            let dists: Vec<DraftDists> = (0..4)
                .map(|_| DraftDists::new(&fx.ctx, fx.cfg.max_drafts()))
                .collect::<Result<_>>()?;

            // Run once to inspect session 0's exact prediction hidden state row 0.
            let base_reqs: Vec<DFlash2BatchRequest<'_>> = states
                .iter()
                .zip(sessions.iter())
                .zip(dists.iter())
                .map(|((st, &(pos, delta, first, drafts)), d)| DFlash2BatchRequest {
                    state: st,
                    pos,
                    rope_delta: delta,
                    first,
                    drafts,
                    params,
                    wide_head: false,
                    dists: d,
                })
                .collect();
            let _ = run_dflash2_draft_batch(
                &fx.weights,
                &fx.ctx,
                &fx.lm_head,
                &batch_sc,
                &batch_sc.dequant,
                &base_reqs,
                |pass, ids, x| embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x),
            )?;
            let pred0_hs = batch_sc.batch_pred_hs.view(0, &[h])?.to_f32()?;

            // Build a test lm_head where row `planted_mid_tok` aligns with `pred0_hs`
            // (producing a huge positive logit) while all other rows stay small.
            let mut head_bf16 = vec![0u16; vocab * h];
            for r in 0..vocab {
                for c in 0..h {
                    let v = if r == planted_mid_tok as usize {
                        if pred0_hs[c] >= 0.0 { 2.0f32 } else { -2.0f32 }
                    } else if r == 7 {
                        if pred0_hs[c] >= 0.0 { 0.25f32 } else { -0.25f32 }
                    } else {
                        0.0f32
                    };
                    head_bf16[r * h + c] = bf16::from_f32(v).to_bits();
                }
            }
            let raw_head = bytemuck::cast_slice(&head_bf16);
            let planted_qw = match lm_head_ty {
                GgmlType::Q8_0 => {
                    let q8 = quantize_bf16_to_q8_0(raw_head, vocab, h);
                    QWeight::from_bytes(&fx.ctx, &q8, GgmlType::Q8_0, h, vocab)?
                }
                GgmlType::Bf16 => {
                    QWeight::from_bytes(&fx.ctx, raw_head, GgmlType::Bf16, h, vocab)?
                }
                other => anyhow::bail!("unsupported lm_head_ty {other:?}"),
            };
            let planted_head =
                LinearWeights::Gguf(GgufLinear { parts: vec![planted_qw] });

            // All narrow (`wide_head = false`): session 0 MUST select token 7 and
            // NEVER `planted_mid_tok`, leaving `planted_mid_tok` at `-inf`.
            for st in &states {
                st.reset_rng();
            }
            let narrow_reqs: Vec<DFlash2BatchRequest<'_>> = states
                .iter()
                .zip(sessions.iter())
                .zip(dists.iter())
                .map(|((st, &(pos, delta, first, drafts)), d)| DFlash2BatchRequest {
                    state: st,
                    pos,
                    rope_delta: delta,
                    first,
                    drafts,
                    params,
                    wide_head: false,
                    dists: d,
                })
                .collect();
            let got_narrow = run_dflash2_draft_batch(
                &fx.weights,
                &fx.ctx,
                &planted_head,
                &batch_sc,
                &batch_sc.dequant,
                &narrow_reqs,
                |pass, ids, x| embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x),
            )?;
            assert_eq!(
                got_narrow[0].tokens[0], 7,
                "narrow mode must pick low-vocab token 7 ({lm_head_ty:?})"
            );
            let narrow_row0 = batch_sc
                .batch_pred_logits_narrow
                .as_ref()
                .expect("narrow buf")
                .view(0, &[vocab])?
                .to_f32()?;
            assert!(
                narrow_row0[planted_mid_tok as usize].is_infinite()
                    && narrow_row0[planted_mid_tok as usize].is_sign_negative(),
                "narrow mode must keep excluded slot at -inf ({lm_head_ty:?})"
            );

            // Any single session requesting `wide_head = true` triggers full-vocab
            // fallback for the batch, so session 0 now picks `planted_mid_tok`.
            for st in &states {
                st.reset_rng();
            }
            let mixed_wide_reqs: Vec<DFlash2BatchRequest<'_>> = states
                .iter()
                .zip(sessions.iter())
                .zip(dists.iter())
                .enumerate()
                .map(|(bi, ((st, &(pos, delta, first, drafts)), d))| {
                    DFlash2BatchRequest {
                        state: st,
                        pos,
                        rope_delta: delta,
                        first,
                        drafts,
                        params,
                        wide_head: bi == 2,
                        dists: d,
                    }
                })
                .collect();
            let got_wide = run_dflash2_draft_batch(
                &fx.weights,
                &fx.ctx,
                &planted_head,
                &batch_sc,
                &batch_sc.dequant,
                &mixed_wide_reqs,
                |pass, ids, x| embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x),
            )?;
            assert_eq!(
                got_wide[0].tokens[0], planted_mid_tok,
                "wide_head fallback must score full vocab and pick planted token ({lm_head_ty:?})"
            );
        }
        Ok(())
    }

    /// A scratch capped at the rows its caller asks for drafts the same tokens,
    /// refuses more rows before it touches the GPU, and is smaller by exactly
    /// the rows left out.
    #[test]
    fn capped_batch_scratch_drafts_the_same_and_refuses_more_rows() -> Result<()> {
        let vocab = 4096usize;
        let narrow = Some((2048usize, 4032usize));
        let fx =
            SyntheticFixture::new_configured(true, true, vocab, false, GgmlType::Bf16)?;
        let sessions = [(7usize, 12u32), (45, 33), (280, 55), (570, 88)];
        let states: Vec<DFlash2State> = sessions
            .iter()
            .map(|&(pos, _)| fx.make_populated_state(pos, 0))
            .collect::<Result<_>>()?;
        let dists: Vec<DraftDists> = (0..4)
            .map(|_| DraftDists::new(&fx.ctx, fx.cfg.max_drafts()))
            .collect::<Result<_>>()?;
        let full = DFlash2BatchScratch::new(&fx.ctx, &fx.cfg, 4, narrow, true)?;
        let capped = DFlash2BatchScratch::new_with_max_pred(
            &fx.ctx, &fx.cfg, 4, 16, narrow, true,
        )?;
        let run = |sc: &DFlash2BatchScratch, drafts: usize, wide_head: bool| {
            let reqs: Vec<DFlash2BatchRequest<'_>> = states
                .iter()
                .zip(&sessions)
                .zip(&dists)
                .map(|((state, &(pos, first)), dists)| {
                    state.reset_rng();
                    DFlash2BatchRequest {
                        state,
                        pos,
                        rope_delta: 0,
                        first,
                        drafts,
                        params: SamplingParams::greedy(),
                        wide_head,
                        dists,
                    }
                })
                .collect();
            run_dflash2_draft_batch(
                &fx.weights,
                &fx.ctx,
                &fx.lm_head,
                sc,
                &sc.dequant,
                &reqs,
                |pass, ids, x| embed_rows(&fx.ctx, pass, &fx.embed_tokens, ids, x),
            )
        };
        for wide_head in [false, true] {
            for drafts in [3, 4] {
                assert_eq!(
                    run(&capped, drafts, wide_head)?,
                    run(&full, drafts, wide_head)?,
                    "{drafts} drafts each, wide_head={wide_head}"
                );
            }
            assert!(run(&capped, 5, wide_head).is_err(), "20 rows in a scratch of 16");
        }

        // 28 rows against 16, of 4096 F32 logits, in both buffers.
        let logits = |sc: &DFlash2BatchScratch| {
            sc.batch_pred_logits.byte_len()
                + sc.batch_pred_logits_narrow.as_ref().map_or(0, Tensor::byte_len)
        };
        assert_eq!(logits(&full) - logits(&capped), 393_216);
        Ok(())
    }

    /// An affine narrow head gathers its two ranges in `inner.pred_logits`, so
    /// that head, and only that one, must still get the buffer.
    #[test]
    fn only_an_affine_narrow_head_gets_compact_logits() -> Result<()> {
        let fx = SyntheticFixture::new(true, true)?;
        let numel = |narrow, strided| -> Result<usize> {
            let sc = DFlash2BatchScratch::new(&fx.ctx, &fx.cfg, 4, narrow, strided)?;
            assert_eq!(sc.inner.narrow_range, narrow);
            Ok(sc.inner.pred_logits.numel())
        };
        let narrow = Some((128usize, 240usize));
        assert_eq!(numel(narrow, false)?, 7 * 256);
        assert_eq!(numel(narrow, true)?, 1);
        assert_eq!(numel(None, false)?, 1);
        Ok(())
    }
}
