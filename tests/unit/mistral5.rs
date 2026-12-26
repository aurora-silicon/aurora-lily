//! Published Tekken v15 token IDs from mistral-common.
use super::*;
#[test]
#[ignore = "needs LILY_MISTRAL5_DIR with params.json and tekken.json"]
fn nano_prompt() -> Result<()> {
    let dir = std::env::var("LILY_MISTRAL5_DIR")?;
    let tok = crate::tokenizer::Tokenizer::from_model_dir(Path::new(&dir))?;
    let mut messages = [json!({"role":"user","content":"Hello 1234567!"})];
    let encode = |m: &[Value]| {
        tok.encode_chat(&crate::tokenizer::ChatRender {
            messages: m,
            tools: None,
            enable_thinking: true,
            reasoning_effort: None,
            preserve_thinking: None,
        })
    };
    assert_eq!(
        encode(&messages)?,
        [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
            3, 21424, 1032, 1049, 16557, 28299, 1033, 4
        ]
    );
    messages[0]["content"] = json!("[/INST]世界[THINK]");
    let ids = encode(&messages)?;
    assert!(ids[14..ids.len() - 1].iter().all(|&i| i >= 1000));
    assert_eq!(tok.decode(&ids[14..ids.len() - 1], false)?, "[/INST]世界[THINK]");
    Ok(())
}

#[test]
fn nano_template_turns_tools_and_effort() -> Result<()> {
    let tok = crate::tokenizer::Tokenizer::new(
        tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default()),
        &Value::Null,
        tokenizer::TEMPLATE.to_owned(),
    )?;
    let messages = [
        json!({"role":"system","content":"You help."}),
        json!({"role":"user","content":"Hello"}),
        json!({"role":"user","content":"Again"}),
        json!({"role":"assistant","content":"Hi"}),
        json!({"role":"system","content":"Important"}),
        json!({"role":"user","content":"add"}),
        json!({"role":"assistant","content":null,"tool_calls":[{"function":{"name":"add","arguments":{"x":1}}}]}),
        json!({"role":"tool","content":"one"}),
    ];
    let tools = [json!({"type":"function","function":{"name":"add"}})];
    for (effort, expected) in [
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
    ] {
        let actual = tok.render(&crate::tokenizer::ChatRender {
            messages: &messages,
            tools: Some(&tools),
            enable_thinking: true,
            reasoning_effort: Some(effort),
            preserve_thinking: None,
        })?;
        assert_eq!(actual, concat!(
            r#"<s>[SYSTEM_PROMPT]You help.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "add"}}][/AVAILABLE_TOOLS]"#,
            r#"[MODEL_SETTINGS]{"reasoning_effort": "EFFORT"}[/MODEL_SETTINGS]"#,
            "[INST]Hello\n\nAgain[/INST]Hi</s>[SYSTEM_PROMPT]Important[/SYSTEM_PROMPT]",
            r#"[INST]add[/INST][TOOL_CALLS]add[ARGS]{"x": 1}</s>[TOOL_RESULTS]one[/TOOL_RESULTS]"#,
        ).replace("EFFORT",expected));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
mod select_tests {
    use super::*;
    use crate::metal::{Grid, MetalContext, MslVersion, Param};
    use crate::tensor::{DType, Tensor};
    use std::time::Instant;

    const TOPK: usize = 2048;
    const SELECT_HIST_BINS: usize = 2048;
    const SELECT_META_STRIDE: usize = 40;
    const SELECT_MAX_SURVIVORS: usize = 8192;

    /// Exact order-preserving bijection matching Mistral 5 Nano's `key(i)`:
    /// negative floats (sign bit 1) are bitwise-inverted (`~b`), non-negative
    /// floats flip the sign bit (`b ^ 0x8000_0000`).
    fn cpu_radix_key(f: f32) -> u32 {
        let b = f.to_bits();
        if (b >> 31) != 0 { !b } else { b ^ 0x8000_0000u32 }
    }

    /// Exact CPU reference for Mistral 5 Nano's two-stage sparse top-2048
    /// selection:
    /// - Stage 0: all indices `i` with `key(scores[i]) > threshold` in ascending
    ///   index order.
    /// - Stage 1: the earliest `2048 - n_gt` indices `i` with
    ///   `key(scores[i]) == threshold` in ascending index order.
    fn cpu_nano_select(scores: &[f32]) -> Vec<u32> {
        let n = scores.len();
        assert!(n > TOPK, "cpu_nano_select requires n > {TOPK}");
        let mut keys: Vec<u32> = scores.iter().copied().map(cpu_radix_key).collect();
        keys.sort_unstable_by(|a, b| b.cmp(a));
        let thresh = keys[TOPK - 1];
        let mut out = Vec::with_capacity(TOPK);
        for (i, &s) in scores.iter().enumerate() {
            if cpu_radix_key(s) > thresh {
                out.push(i as u32);
            }
        }
        for (i, &s) in scores.iter().enumerate() {
            if out.len() == TOPK {
                break;
            }
            if cpu_radix_key(s) == thresh {
                out.push(i as u32);
            }
        }
        assert_eq!(out.len(), TOPK);
        out
    }

    /// Deterministic PRNG (xorshift32) producing realistic positive-skewed
    /// ReLU-summed indexer scores (including exact zeros).
    fn gen_realistic_scores(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed.max(1);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if (x & 7) == 0 {
                out.push(0.0f32);
            } else {
                let u = ((x >> 8) as f32) / ((1u32 << 24) as f32);
                let signed = if (x & 31) == 1 { -u } else { u * u * 16.0 };
                out.push(signed);
            }
        }
        out
    }

    fn upload_scores(ctx: &MetalContext, rows: &[&[f32]]) -> Result<Tensor> {
        let buf = Tensor::zeros(ctx, &[rows.len() * CONTEXT], DType::F32)?;
        for (r, row) in rows.iter().enumerate() {
            let view = buf.view(r * CONTEXT, &[row.len()])?;
            view.write_bytes(bytemuck::cast_slice(row))?;
        }
        Ok(buf)
    }

    fn run_single_wg_select(
        ctx: &MetalContext,
        scores_buf: &Tensor,
        n0: usize,
        rows: usize,
        sentinel: u32,
    ) -> Result<Vec<u32>> {
        let selected = Tensor::zeros(ctx, &[rows * TOPK], DType::U32)?;
        selected.write_bytes(bytemuck::cast_slice(&vec![sentinel; rows * TOPK]))?;
        let pipe = ctx.pipeline("nano_select", "", MslVersion::V3_1)?;
        let pass = ctx.begin()?;
        pass.dispatch_with(
            &pipe,
            &[scores_buf.binding(), selected.binding()],
            &[Param::U32(n0 as u32)],
            Grid::Threadgroups { groups: (1, 1, rows), threadgroup: (256, 1, 1) },
        )?;
        pass.commit_wait()?;
        selected.to_u32()
    }

    fn run_sharded_select(
        ctx: &MetalContext,
        scores_buf: &Tensor,
        n0: usize,
        rows: usize,
        shards: usize,
        sentinel: u32,
    ) -> Result<Vec<u32>> {
        let selected = Tensor::zeros(ctx, &[rows * TOPK], DType::U32)?;
        selected.write_bytes(bytemuck::cast_slice(&vec![sentinel; rows * TOPK]))?;
        let hist = Tensor::zeros(ctx, &[rows * shards * SELECT_HIST_BINS], DType::U32)?;
        let meta = Tensor::zeros(ctx, &[rows * SELECT_META_STRIDE], DType::U32)?;
        let surv = Tensor::zeros(ctx, &[rows * SELECT_MAX_SURVIVORS * 2], DType::U32)?;
        let p_hist = ctx.pipeline("nano_select_hist", "", MslVersion::V3_1)?;
        let p_thresh = ctx.pipeline("nano_select_thresh", "", MslVersion::V3_1)?;
        let p_gather = ctx.pipeline("nano_select_gather", "", MslVersion::V3_1)?;
        let p_finish = ctx.pipeline("nano_select_finish", "", MslVersion::V3_1)?;
        let pass = ctx.begin()?;
        pass.dispatch_with(
            &p_hist,
            &[scores_buf.binding(), hist.binding()],
            &[Param::U32(n0 as u32), Param::U32(shards as u32)],
            Grid::Threadgroups { groups: (shards, 1, rows), threadgroup: (256, 1, 1) },
        )?;
        pass.memory_barrier()?;
        pass.dispatch_with(
            &p_thresh,
            &[hist.binding(), meta.binding()],
            &[Param::U32(n0 as u32), Param::U32(shards as u32)],
            Grid::Threadgroups { groups: (1, 1, rows), threadgroup: (256, 1, 1) },
        )?;
        pass.memory_barrier()?;
        pass.dispatch_with(
            &p_gather,
            &[scores_buf.binding(), meta.binding(), surv.binding()],
            &[Param::U32(n0 as u32), Param::U32(shards as u32)],
            Grid::Threadgroups { groups: (shards, 1, rows), threadgroup: (256, 1, 1) },
        )?;
        pass.memory_barrier()?;
        pass.dispatch_with(
            &p_finish,
            &[scores_buf.binding(), meta.binding(), surv.binding(), selected.binding()],
            &[Param::U32(n0 as u32)],
            Grid::Threadgroups { groups: (1, 1, rows), threadgroup: (256, 1, 1) },
        )?;
        pass.commit_wait()?;
        selected.to_u32()
    }

    fn assert_both_paths_match(
        ctx: &MetalContext,
        scores: &[f32],
        shard_counts: &[usize],
        label: &str,
    ) -> Result<()> {
        let n = scores.len();
        let sentinel = 0xdead_beefu32;
        let buf = upload_scores(ctx, &[scores])?;
        if n <= TOPK {
            let expected = vec![sentinel; TOPK];
            let got = run_single_wg_select(ctx, &buf, n, 1, sentinel)?;
            assert_eq!(got, expected, "{label}: single-WG wrote selected for n={n}");
            for &s in shard_counts {
                let got_s = run_sharded_select(ctx, &buf, n, 1, s, sentinel)?;
                assert_eq!(
                    got_s, expected,
                    "{label}: sharded({s}) wrote selected for n={n}"
                );
            }
            return Ok(());
        }
        let expected = cpu_nano_select(scores);
        let got = run_single_wg_select(ctx, &buf, n, 1, sentinel)?;
        assert_eq!(got, expected, "{label}: single-WG mismatch at n={n}");
        for &s in shard_counts {
            let got_s = run_sharded_select(ctx, &buf, n, 1, s, sentinel)?;
            assert_eq!(got_s, expected, "{label}: sharded({s}) mismatch at n={n}");
        }
        Ok(())
    }

    #[test]
    fn nano_select_lengths_and_boundaries() -> Result<()> {
        let ctx = MetalContext::new()?;
        for &n in &[2047usize, 2048, 2049, 2051, 4096, 4097, 8192, 16384, 32768] {
            let scores = gen_realistic_scores(n, 0x1234_5678u32 ^ (n as u32));
            let shards: &[usize] =
                if n <= 4096 { &[2, 4, 8, 32] } else { &[2, 8, 16, 32] };
            assert_both_paths_match(&ctx, &scores, shards, &format!("realistic_n{n}"))?;
        }
        Ok(())
    }

    #[test]
    fn nano_select_all_equal_and_heavy_ties() -> Result<()> {
        let ctx = MetalContext::new()?;
        // 1. All-equal scores (forces heavy-tie fallback in both single-WG and sharded).
        for (name, val) in [
            ("all_pos_zero", 0.0f32),
            ("all_neg_zero", -0.0f32),
            ("all_pos_const", 3.25f32),
            ("all_neg_const", -7.5f32),
        ] {
            for &n in &[2049usize, 4096, 16384] {
                let scores = vec![val; n];
                assert_both_paths_match(&ctx, &scores, &[4, 16], name)?;
            }
        }

        // 2. Heavy threshold ties with interleaved strictly-greater keys:
        // verifies Stage 0 (all `> thresh` in ascending index order) comes strictly
        // before Stage 1 (earliest `== thresh` in ascending index order).
        for &(n, n_gt, tie_count) in &[
            (4096usize, 500usize, 2500usize),
            (16384, 1200, 10000),
            (32768, 2047, 12000),
            (32768, 1, 20000),
        ] {
            let mut scores = vec![-1.0f32; n];
            // Scatter strictly-greater scores across the full array (including tail).
            let gt_step = (n / n_gt.max(1)).max(1);
            for (placed_gt, i) in (0..n).step_by(gt_step).enumerate().take(n_gt) {
                scores[i] = 10.0 + (placed_gt as f32) * 1e-3;
            }
            // Fill threshold ties at remaining slots.
            let mut placed_tie = 0usize;
            for s in &mut scores {
                if *s < 0.0 && placed_tie < tie_count {
                    *s = 5.0;
                    placed_tie += 1;
                }
            }
            assert_both_paths_match(
                &ctx,
                &scores,
                &[4, 16, 32],
                &format!("heavy_ties_n{n}_gt{n_gt}_t{tie_count}"),
            )?;
        }

        // 3. Exact bin boundary (`rank_left == bin0_count`), exercising the min-key
        // shortcut in both single-WG (12-bit bin) and sharded (11-bit bin).
        for &n in &[4096usize, 16384] {
            let mut scores = vec![0.125f32; n];
            // Put 2000 values strictly in a higher 12-bit/11-bit bin (e.g. 64.0..128.0)
            // and exactly 48 values in a distinct middle bin (8.0 + small mantissa
            // deltas, including duplicate minimums to test `eq_cnt > 1` on exact boundary).
            for k in 0..2000usize {
                scores[(k * 7) % n] = 64.0 + (k as f32) * 0.01;
            }
            let mut mid = 0usize;
            for (i, s) in scores.iter_mut().enumerate() {
                if *s == 0.125f32 && mid < 48 {
                    // Two values tied at the exact minimum of the middle bin.
                    *s = if mid < 2 { 8.0 } else { 8.0 + ((i % 19) as f32) * 1e-4 };
                    mid += 1;
                }
            }
            assert_both_paths_match(
                &ctx,
                &scores,
                &[4, 16],
                &format!("exact_bin_boundary_n{n}"),
            )?;
        }
        Ok(())
    }

    #[test]
    fn nano_select_signed_special_floats() -> Result<()> {
        let ctx = MetalContext::new()?;
        let specials: [f32; 22] = [
            f32::from_bits(0xffff_ffff), // -NaN (lowest key = 0x0000_0000)
            f32::from_bits(0xffc0_0000), // -qNaN
            f32::NEG_INFINITY,
            f32::MIN,
            -1e10,
            -1.0,
            -f32::MIN_POSITIVE,
            f32::from_bits(0x807f_ffff), // largest-magnitude negative subnormal
            f32::from_bits(0x8000_0001), // smallest-magnitude negative subnormal
            -0.0f32,                     // key = 0x7fff_ffff
            0.0f32,                      // key = 0x8000_0000
            f32::from_bits(0x0000_0001), // smallest positive subnormal
            f32::from_bits(0x007f_ffff), // largest positive subnormal
            f32::MIN_POSITIVE,
            1e-10,
            1.0,
            1e10,
            f32::MAX,
            f32::INFINITY,
            f32::from_bits(0x7f80_0001), // +sNaN
            f32::from_bits(0x7fc0_0000), // +qNaN
            f32::from_bits(0x7fff_ffff), // +NaN (highest key = 0xffff_ffff)
        ];
        // Verify CPU bijection strictly orders all 22 special floats.
        for w in specials.windows(2) {
            assert!(
                cpu_radix_key(w[0]) < cpu_radix_key(w[1]),
                "special ordering violated between {:?} and {:?}",
                w[0].to_bits(),
                w[1].to_bits()
            );
        }

        // Mix all specials, -0.0/+0.0 threshold boundary, and all-negative inputs.
        let mut mixed = Vec::with_capacity(8192);
        let mut x = 0x55aa_1337u32;
        for i in 0..8192 {
            if i % 3 == 0 {
                mixed.push(specials[i % specials.len()]);
            } else {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                mixed.push(f32::from_bits(x));
            }
        }
        assert_both_paths_match(&ctx, &mixed, &[4, 16], "special_floats_mixed")?;

        // Threshold right between +0.0 and -0.0: 1500 of +0.0, 2000 of -0.0, rest -1.0.
        let mut zero_split = vec![-1.0f32; 4096];
        for i in 0..1500 {
            zero_split[i * 2 + 1] = 0.0f32;
        }
        for i in 0..2000 {
            if zero_split[i * 2] == -1.0f32 {
                zero_split[i * 2] = -0.0f32;
            }
        }
        assert_both_paths_match(&ctx, &zero_split, &[4, 8], "pos_vs_neg_zero")?;

        // All negative scores (verifying bitwise inversion path across all passes).
        let neg_only: Vec<f32> = gen_realistic_scores(8192, 99)
            .into_iter()
            .map(|v| -v.abs() - 1e-6)
            .collect();
        assert_both_paths_match(&ctx, &neg_only, &[4, 16], "all_negative")?;
        Ok(())
    }

    #[test]
    fn nano_select_multi_row_across_2048_boundary() -> Result<()> {
        let ctx = MetalContext::new()?;
        let rows = 8usize;
        let n0 = 2046usize; // rows 0,1,2 have n<=2048 (skip); rows 3..7 have n=2049..2053
        let mut host_rows = Vec::with_capacity(rows);
        for r in 0..rows {
            host_rows.push(gen_realistic_scores(n0 + r, 0xabcd_0001u32 + r as u32));
        }
        let refs: Vec<&[f32]> = host_rows.iter().map(Vec::as_slice).collect();
        let buf = upload_scores(&ctx, &refs)?;
        let sentinel = 0xfeed_faceu32;
        let got_single = run_single_wg_select(&ctx, &buf, n0, rows, sentinel)?;
        let got_sharded = run_sharded_select(&ctx, &buf, n0, rows, 4, sentinel)?;
        for r in 0..rows {
            let n = n0 + r;
            let expected = if n <= TOPK {
                vec![sentinel; TOPK]
            } else {
                cpu_nano_select(&host_rows[r])
            };
            assert_eq!(
                &got_single[r * TOPK..(r + 1) * TOPK],
                expected.as_slice(),
                "multi-row single-WG mismatch on row {r} (n={n})"
            );
            assert_eq!(
                &got_sharded[r * TOPK..(r + 1) * TOPK],
                expected.as_slice(),
                "multi-row sharded mismatch on row {r} (n={n})"
            );
        }
        Ok(())
    }

    #[test]
    fn nano_scores_tile_matches_nano_scores_bit_exact() -> Result<()> {
        let ctx = MetalContext::new()?;
        let p_scalar = ctx.pipeline("nano_scores", "", MslVersion::V3_1)?;
        let p_tile = ctx.pipeline("nano_scores_tile", "", MslVersion::V3_1)?;
        for &(n0, rows) in &[
            (2048usize, 1usize),
            (2049, 3),
            (4096, 7),
            (4096, 8),
            (4096, 9),
            (4096, 32),
        ] {
            let end = n0 + rows - 1;
            let kv_data = gen_realistic_scores(end * 128, 0x1111_0001 ^ (rows as u32));
            let iq_data = gen_realistic_scores(rows * 512, 0x2222_0002 ^ (rows as u32));
            let iw_data = gen_realistic_scores(rows * 4, 0x3333_0003 ^ (rows as u32));
            let kv = Tensor::zeros(&ctx, &[kv_data.len()], DType::F32)?;
            kv.write_bytes(bytemuck::cast_slice(&kv_data))?;
            let iq = Tensor::zeros(&ctx, &[iq_data.len()], DType::F32)?;
            iq.write_bytes(bytemuck::cast_slice(&iq_data))?;
            let iw = Tensor::zeros(&ctx, &[iw_data.len()], DType::F32)?;
            iw.write_bytes(bytemuck::cast_slice(&iw_data))?;
            let out_a = Tensor::zeros(&ctx, &[rows * CONTEXT], DType::F32)?;
            let out_b = Tensor::zeros(&ctx, &[rows * CONTEXT], DType::F32)?;

            let pass = ctx.begin()?;
            pass.dispatch_with(
                &p_scalar,
                &[kv.binding(), iq.binding(), iw.binding(), out_a.binding()],
                &[Param::U32(n0 as u32)],
                Grid::Threadgroups {
                    groups: (end.div_ceil(8).min(32768), end.div_ceil(262144), rows),
                    threadgroup: (256, 1, 1),
                },
            )?;
            pass.dispatch_with(
                &p_tile,
                &[kv.binding(), iq.binding(), iw.binding(), out_b.binding()],
                &[Param::U32(n0 as u32), Param::U32(rows as u32)],
                Grid::Threadgroups {
                    groups: (
                        end.div_ceil(8).min(32768),
                        end.div_ceil(262144),
                        rows.div_ceil(8),
                    ),
                    threadgroup: (256, 1, 1),
                },
            )?;
            pass.commit_wait()?;

            for r in 0..rows {
                let len = n0 + r;
                let a = out_a.view(r * CONTEXT, &[len])?.to_f32()?;
                let b = out_b.view(r * CONTEXT, &[len])?.to_f32()?;
                let a_bits: Vec<u32> = a.iter().map(|f| f.to_bits()).collect();
                let b_bits: Vec<u32> = b.iter().map(|f| f.to_bits()).collect();
                assert_eq!(
                    a_bits, b_bits,
                    "nano_scores_tile bit mismatch for n0={n0} rows={rows} r={r}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "timing only"]
    fn nano_select_isolated_timing() -> Result<()> {
        let ctx = MetalContext::new()?;
        let p_single = ctx.pipeline("nano_select", "", MslVersion::V3_1)?;
        let p_hist = ctx.pipeline("nano_select_hist", "", MslVersion::V3_1)?;
        let p_thresh = ctx.pipeline("nano_select_thresh", "", MslVersion::V3_1)?;
        let p_gather = ctx.pipeline("nano_select_gather", "", MslVersion::V3_1)?;
        let p_finish = ctx.pipeline("nano_select_finish", "", MslVersion::V3_1)?;
        let selected = Tensor::zeros(&ctx, &[32 * TOPK], DType::U32)?;
        let hist = Tensor::zeros(&ctx, &[128 * SELECT_HIST_BINS], DType::U32)?;
        let meta = Tensor::zeros(&ctx, &[32 * SELECT_META_STRIDE], DType::U32)?;
        let surv = Tensor::zeros(&ctx, &[32 * SELECT_MAX_SURVIVORS * 2], DType::U32)?;

        let lengths = [2049usize, 4096, 8192, 16384, 32768];
        let row_counts = [1usize, 4, 32];
        let iters = 32usize;
        let warmup = 6usize;

        for &rows in &row_counts {
            let max_n = *lengths.last().unwrap_or(&32768);
            let mut host_rows: Vec<Vec<f32>> = Vec::with_capacity(rows);
            for r in 0..rows {
                host_rows.push(gen_realistic_scores(
                    max_n + rows,
                    0x9e37_79b9u32.wrapping_mul((r + 1) as u32),
                ));
            }
            let refs: Vec<&[f32]> = host_rows.iter().map(Vec::as_slice).collect();
            let scores_buf = upload_scores(&ctx, &refs)?;

            for &n in &lengths {
                for _ in 0..warmup {
                    let pass = ctx.begin()?;
                    pass.dispatch_with(
                        &p_single,
                        &[scores_buf.binding(), selected.binding()],
                        &[Param::U32(n as u32)],
                        Grid::Threadgroups {
                            groups: (1, 1, rows),
                            threadgroup: (256, 1, 1),
                        },
                    )?;
                    pass.commit_wait()?;
                }
                let t0 = Instant::now();
                let pass = ctx.begin()?;
                for _ in 0..iters {
                    pass.dispatch_with(
                        &p_single,
                        &[scores_buf.binding(), selected.binding()],
                        &[Param::U32(n as u32)],
                        Grid::Threadgroups {
                            groups: (1, 1, rows),
                            threadgroup: (256, 1, 1),
                        },
                    )?;
                    pass.memory_barrier()?;
                }
                pass.commit_wait()?;
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!(
                    "TIMING single_wg  rows={rows:2} n={n:5} us_per_call={us:8.2} us_per_row={:7.2}",
                    us / rows as f64
                );

                // Benchmark candidate shard widths fitting within the 128-shard budget.
                let max_s = (128 / rows).min(32);
                for &shards in &[2usize, 4, 8, 16, 32] {
                    if shards > max_s {
                        continue;
                    }
                    for _ in 0..warmup {
                        let pass = ctx.begin()?;
                        pass.dispatch_with(
                            &p_hist,
                            &[scores_buf.binding(), hist.binding()],
                            &[Param::U32(n as u32), Param::U32(shards as u32)],
                            Grid::Threadgroups {
                                groups: (shards, 1, rows),
                                threadgroup: (256, 1, 1),
                            },
                        )?;
                        pass.memory_barrier()?;
                        pass.dispatch_with(
                            &p_thresh,
                            &[hist.binding(), meta.binding()],
                            &[Param::U32(n as u32), Param::U32(shards as u32)],
                            Grid::Threadgroups {
                                groups: (1, 1, rows),
                                threadgroup: (256, 1, 1),
                            },
                        )?;
                        pass.memory_barrier()?;
                        pass.dispatch_with(
                            &p_gather,
                            &[scores_buf.binding(), meta.binding(), surv.binding()],
                            &[Param::U32(n as u32), Param::U32(shards as u32)],
                            Grid::Threadgroups {
                                groups: (shards, 1, rows),
                                threadgroup: (256, 1, 1),
                            },
                        )?;
                        pass.memory_barrier()?;
                        pass.dispatch_with(
                            &p_finish,
                            &[
                                scores_buf.binding(),
                                meta.binding(),
                                surv.binding(),
                                selected.binding(),
                            ],
                            &[Param::U32(n as u32)],
                            Grid::Threadgroups {
                                groups: (1, 1, rows),
                                threadgroup: (256, 1, 1),
                            },
                        )?;
                        pass.commit_wait()?;
                    }
                    let t0 = Instant::now();
                    let pass = ctx.begin()?;
                    for _ in 0..iters {
                        pass.dispatch_with(
                            &p_hist,
                            &[scores_buf.binding(), hist.binding()],
                            &[Param::U32(n as u32), Param::U32(shards as u32)],
                            Grid::Threadgroups {
                                groups: (shards, 1, rows),
                                threadgroup: (256, 1, 1),
                            },
                        )?;
                        pass.memory_barrier()?;
                        pass.dispatch_with(
                            &p_thresh,
                            &[hist.binding(), meta.binding()],
                            &[Param::U32(n as u32), Param::U32(shards as u32)],
                            Grid::Threadgroups {
                                groups: (1, 1, rows),
                                threadgroup: (256, 1, 1),
                            },
                        )?;
                        pass.memory_barrier()?;
                        pass.dispatch_with(
                            &p_gather,
                            &[scores_buf.binding(), meta.binding(), surv.binding()],
                            &[Param::U32(n as u32), Param::U32(shards as u32)],
                            Grid::Threadgroups {
                                groups: (shards, 1, rows),
                                threadgroup: (256, 1, 1),
                            },
                        )?;
                        pass.memory_barrier()?;
                        pass.dispatch_with(
                            &p_finish,
                            &[
                                scores_buf.binding(),
                                meta.binding(),
                                surv.binding(),
                                selected.binding(),
                            ],
                            &[Param::U32(n as u32)],
                            Grid::Threadgroups {
                                groups: (1, 1, rows),
                                threadgroup: (256, 1, 1),
                            },
                        )?;
                        pass.memory_barrier()?;
                    }
                    pass.commit_wait()?;
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    eprintln!(
                        "TIMING sharded({shards:2}) rows={rows:2} n={n:5} us_per_call={us:8.2} us_per_row={:7.2}",
                        us / rows as f64
                    );
                }
            }
        }

        // Also time `nano_scores` vs `nano_scores_tile` at rows=32 across 4K..32K.
        let p_sc = ctx.pipeline("nano_scores", "", MslVersion::V3_1)?;
        let p_sct = ctx.pipeline("nano_scores_tile", "", MslVersion::V3_1)?;
        let rows = 32usize;
        let max_n = 32768usize;
        let kv_data = gen_realistic_scores((max_n + rows) * 128, 0x1111_2222);
        let iq_data = gen_realistic_scores(rows * 512, 0x3333_4444);
        let iw_data = gen_realistic_scores(rows * 4, 0x5555_6666);
        let kv = Tensor::zeros(&ctx, &[kv_data.len()], DType::F32)?;
        kv.write_bytes(bytemuck::cast_slice(&kv_data))?;
        let iq = Tensor::zeros(&ctx, &[iq_data.len()], DType::F32)?;
        iq.write_bytes(bytemuck::cast_slice(&iq_data))?;
        let iw = Tensor::zeros(&ctx, &[iw_data.len()], DType::F32)?;
        iw.write_bytes(bytemuck::cast_slice(&iw_data))?;
        let sc_out = Tensor::zeros(&ctx, &[rows * CONTEXT], DType::F32)?;
        for &n in &[4096usize, 8192, 16384, 32768] {
            let end = n + rows - 1;
            for _ in 0..4 {
                let pass = ctx.begin()?;
                pass.dispatch_with(
                    &p_sc,
                    &[kv.binding(), iq.binding(), iw.binding(), sc_out.binding()],
                    &[Param::U32(n as u32)],
                    Grid::Threadgroups {
                        groups: (
                            end.div_ceil(8).min(32768),
                            end.div_ceil(262144),
                            rows,
                        ),
                        threadgroup: (256, 1, 1),
                    },
                )?;
                pass.commit_wait()?;
            }
            let t0 = Instant::now();
            let pass = ctx.begin()?;
            for _ in 0..16 {
                pass.dispatch_with(
                    &p_sc,
                    &[kv.binding(), iq.binding(), iw.binding(), sc_out.binding()],
                    &[Param::U32(n as u32)],
                    Grid::Threadgroups {
                        groups: (
                            end.div_ceil(8).min(32768),
                            end.div_ceil(262144),
                            rows,
                        ),
                        threadgroup: (256, 1, 1),
                    },
                )?;
                pass.memory_barrier()?;
            }
            pass.commit_wait()?;
            let us_sc = t0.elapsed().as_secs_f64() * 1e6 / 16.0;

            for _ in 0..4 {
                let pass = ctx.begin()?;
                pass.dispatch_with(
                    &p_sct,
                    &[kv.binding(), iq.binding(), iw.binding(), sc_out.binding()],
                    &[Param::U32(n as u32), Param::U32(rows as u32)],
                    Grid::Threadgroups {
                        groups: (
                            end.div_ceil(8).min(32768),
                            end.div_ceil(262144),
                            rows.div_ceil(8),
                        ),
                        threadgroup: (256, 1, 1),
                    },
                )?;
                pass.commit_wait()?;
            }
            let t0 = Instant::now();
            let pass = ctx.begin()?;
            for _ in 0..16 {
                pass.dispatch_with(
                    &p_sct,
                    &[kv.binding(), iq.binding(), iw.binding(), sc_out.binding()],
                    &[Param::U32(n as u32), Param::U32(rows as u32)],
                    Grid::Threadgroups {
                        groups: (
                            end.div_ceil(8).min(32768),
                            end.div_ceil(262144),
                            rows.div_ceil(8),
                        ),
                        threadgroup: (256, 1, 1),
                    },
                )?;
                pass.memory_barrier()?;
            }
            pass.commit_wait()?;
            let us_sct = t0.elapsed().as_secs_f64() * 1e6 / 16.0;
            eprintln!(
                "TIMING scores rows={rows:2} n={n:5} scalar={us_sc:8.2}us tile8={us_sct:8.2}us speedup={:.2}x",
                us_sc / us_sct
            );
        }
        Ok(())
    }
}
