//! A tiny synthetic Transcribe GGUF exercises the actual GPU draft, verify,
//! and commit paths without loading a checkpoint or relying on a near-tie.

use super::*;
use crate::gguf::Value;
use crate::kernels::sample::{SamplerScratch, SamplingParams};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::io::{Seek, SeekFrom, Write};

const H: usize = 128;
const VOCAB: usize = 256;
const CAP: usize = 32;

#[test]
fn nemotron_mtp_rejects_invalid_masked_winners() {
    use super::super::spec::check_transcribe_draws;
    let mask = [f32::NEG_INFINITY, 0.0];
    let mut logits = [f32::NEG_INFINITY, 2.0, 0.0, 3.0];
    assert!(check_transcribe_draws(&logits, &mask, &[1, 1]).is_ok());
    for id in [0, 2] {
        assert!(check_transcribe_draws(&logits, &mask, &[1, id]).is_err());
    }
    for invalid in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        logits[3] = invalid;
        assert!(check_transcribe_draws(&logits, &mask, &[1, 1]).is_err());
    }
}

fn tiny_transcribe(check: impl FnOnce(&Gguf) -> Result<()>) -> Result<()> {
    use GgmlType::{Bf16, F32, Iq4Nl, Q8_0};
    let mut tensors = vec![];
    let mut add = |name: &str, dims: &[u64], ty| {
        tensors.push((name.to_owned(), dims.to_vec(), ty))
    };
    add("token_embd.weight", &[128, 256], Bf16);
    add("output.weight", &[128, 256], Bf16);
    add("output_norm.weight", &[128], F32);
    for i in 0..4 {
        add(&format!("blk.{i}.attn_norm.weight"), &[128], F32);
    }
    // 8 SSM heads, two groups, 128-wide state: xBC = 128 + 2 * 2 * 128.
    add("blk.0.ssm_in.weight", &[128, 776], Q8_0);
    add("blk.0.ssm_out.weight", &[128, 128], Q8_0);
    add("blk.0.ssm_conv1d.weight", &[4, 640], F32);
    add("blk.0.ssm_conv1d.bias", &[640], F32);
    add("blk.0.ssm_norm.weight", &[128], F32);
    for name in ["ssm_a", "ssm_d", "ssm_dt.bias"] {
        add(&format!("blk.0.{name}"), &[8], F32);
    }
    for i in [1, 3] {
        add(&format!("blk.{i}.attn_q.weight"), &[128, 256], Q8_0);
        add(&format!("blk.{i}.attn_k.weight"), &[128, 128], Q8_0);
        add(&format!("blk.{i}.attn_v.weight"), &[128, 128], Q8_0);
        add(&format!("blk.{i}.attn_output.weight"), &[256, 128], Q8_0);
    }
    for i in [2, 3] {
        add(&format!("blk.{i}.ffn_gate_inp.weight"), &[128, 4], Bf16);
        add(&format!("blk.{i}.exp_probs_b.bias"), &[4], F32);
        for dir in ["up", "down"] {
            add(&format!("blk.{i}.ffn_{dir}_exps.weight"), &[128, 128, 4], Iq4Nl);
            add(&format!("blk.{i}.ffn_{dir}_shexp.weight"), &[128, 128], Q8_0);
        }
    }
    add("blk.3.post_attention_norm.weight", &[128], F32);
    add("blk.3.nextn.eh_proj.weight", &[256, 128], Bf16);
    for name in ["hnorm", "enorm", "shared_head_norm"] {
        add(&format!("blk.3.nextn.{name}.weight"), &[128], F32);
    }
    crate::fixtures::with_gguf_table("nt-mtp", &tensors, |mut g, mut file| {
        let mut rng = StdRng::seed_from_u64(301);
        for t in &g.tensors {
            file.seek(SeekFrom::Start(t.offset))?;
            let n = t.bytes as usize;
            let data = match t.ty {
                F32 => {
                    let center = if t.name.contains("norm") { 1.0 } else { -0.1 };
                    let values: Vec<f32> =
                        (0..n / 4).map(|_| center + rng.gen_range(-0.1..0.1)).collect();
                    bytemuck::cast_slice(&values).to_vec()
                }
                Bf16 => {
                    let values: Vec<_> = (0..n / 2)
                        .map(|_| bf16::from_f32(rng.gen_range(-0.09..0.09)))
                        .collect();
                    bytemuck::cast_slice(&values).to_vec()
                }
                Q8_0 | Iq4Nl => {
                    let mut data = vec![0; n];
                    rng.fill(&mut data[..]);
                    for b in data.chunks_exact_mut(if t.ty == Q8_0 { 34 } else { 18 }) {
                        b[..2].copy_from_slice(&f16::from_f32(0.0004).to_le_bytes());
                    }
                    data
                }
                _ => unreachable!(),
            };
            file.write_all(&data)?;
        }
        let arch = crate::nemotron_h::ARCH;
        let key = |k: &str| format!("{arch}.{k}");
        let m = &mut g.metadata;
        m.insert("general.architecture".into(), Value::Str(arch.into()));
        m.insert("nemo_speech.speech_model".into(), Value::Str("test".into()));
        m.insert("tokenizer.ggml.eos_token_id".into(), Value::U32(11));
        for (k, v) in [
            ("block_count", 4),
            ("nextn_predict_layers", 1),
            ("context_length", 32),
            ("embedding_length", 128),
            ("attention.head_count", 2),
            ("attention.key_length", 128),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 128),
            ("expert_shared_feed_forward_length", 128),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 2),
            ("ssm.inner_size", 128),
            ("ssm.time_step_rank", 8),
        ] {
            m.insert(key(k), Value::U32(v));
        }
        for (k, vals) in [
            ("attention.head_count_kv", [0, 1, 0, 1]),
            ("feed_forward_length", [0, 0, 128, 128]),
        ] {
            m.insert(key(k), Value::Array(vals.into_iter().map(Value::U32).collect()));
        }
        m.insert(key("attention.layer_norm_epsilon"), Value::F32(1e-5));
        m.insert(key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5));
        m.insert(key("expert_weights_norm"), Value::Bool(true));
        m.insert(key("expert_weights_scale"), Value::F32(2.5));
        check(&g)
    })
}

#[test]
fn nemotron_mtp_verify_matches_serial_with_media_and_rollback() -> Result<()> {
    let ctx = MetalContext::new()?;
    tiny_transcribe(|g| {
        let cfg = crate::nemotron_h::Config::from_gguf(g)?;
        let mut spec = crate::graph_ir::presets::nemotron_h_spec_from_config(&cfg);
        spec.embeddings.logits_bf16 = true;
        let (spec, _) = crate::graph_ir::optimize::optimize_spec_gguf(&spec, g);
        let mut options = GraphLoadOptions { mtp_drafts: 1, ..Default::default() };
        let plain = LoadedGraph::load_gguf_inner(&ctx, g, &spec, &options)?;
        assert!(!plain.has_drafter());
        assert_eq!(plain.max_spec_verify_rows(&ctx), 0);
        options.transcribe_mtp = true;
        let mut graph = LoadedGraph::load_gguf_inner(&ctx, g, &spec, &options)?;
        // A random head has no confidence; still force a proposal each step.
        graph.draft_min_prob = 0.0;
        assert_eq!(graph.max_spec_verify_rows(&ctx), 2);
        assert_eq!(graph.max_drafts(), 1);
        assert_eq!(graph.layers.len(), 3);
        assert_eq!(graph.kv_shapes.len(), 1);
        let mut target =
            UnifiedState::new(&ctx, &plain.state_plans(), CAP, CAP, false)?;
        let mut state = UnifiedState::new(&ctx, &graph.state_plans(), CAP, CAP, false)?;
        let mut ss = GraphSpecState::new_with_capacity(&ctx, &graph, CAP, CAP)?;
        let mut sc = GraphSpecScratch::new(&ctx, &graph)?;
        let exec = ExecScratch::new(&ctx, &graph, CAP)?;
        let logits = Tensor::zeros(&ctx, &[2, VOCAB], DType::F32)?;
        let reference = Tensor::zeros(&ctx, &[1, VOCAB], DType::F32)?;
        let sampler = SamplerScratch::new(&ctx, VOCAB)?;
        let params = SamplingParams::greedy();
        let media: Vec<_> = (0..H).map(|i| (i as f32 * 0.1).sin()).collect();
        exec.media_rows
            .borrow_mut()
            .push((1, Tensor::from_f32_as_bf16(&ctx, &media, &[1, H])?));
        let prompt = [4, 0, 5];
        plain.forward_chunk(&ctx, &mut target, &exec, &reference, &prompt, false)?;
        graph.prefill_mtp_chunk(
            &ctx, &mut state, &exec, &reference, &mut ss, &mut sc, &prompt,
        )?;
        // Catch-up only computes K/V. A full forward with those same
        // pairs must store exactly the same unrotated, unnormalized keys.
        let embeddings = sc.mtp_e_f32.view(H, &[H])?.to_f32()?;
        assert_eq!(embeddings, crate::cpu_ref::round_bf16(&media));
        let full = GenericMtpState::new(&ctx, 1, H, H, CAP, CAP)?;
        let mut pass = None;
        graph.encode_mtp_hidden_into(
            &ctx,
            &mut pass,
            &full,
            &exec,
            &sc,
            &sc.mtp_tokens_buf.view(0, &[prompt.len()])?,
            &sc.mtp_hbuf.view(0, &[prompt.len() * H])?,
            0,
            prompt.len(),
            1,
            &sc.mtp_hn,
        )?;
        flush_pass(&mut pass)?;
        let cached = ss.mtp_state().context("missing draft cache")?;
        assert!(cached.k.values.contents() == full.k.values.contents());
        assert!(cached.v.values.contents() == full.v.values.contents());
        // Remove the learned scale: LayerNorm centers its output, RMSNorm does not.
        let gamma = graph.mtp.as_ref().unwrap().head_norm.to_f32()?;
        let normalized = sc.mtp_hn.view(0, &[H])?.to_f32()?;
        let mean =
            normalized.iter().zip(gamma).map(|(x, w)| x / w).sum::<f32>() / H as f32;
        assert!(mean.abs() < 0.002, "MTP head is not centered: {mean}");
        // Independently rebuild the committed draft prefix one row at a
        // time; neither speculative folding nor rollback runs on this path.
        let mut replay =
            UnifiedState::new(&ctx, &graph.state_plans(), CAP, CAP, false)?;
        let mut replay_ss = GraphSpecState::new_with_capacity(&ctx, &graph, CAP, CAP)?;
        let mut replay_sc = GraphSpecScratch::new(&ctx, &graph)?;
        graph.prefill_mtp_chunk(
            &ctx,
            &mut replay,
            &exec,
            &reference,
            &mut replay_ss,
            &mut replay_sc,
            &prompt,
        )?;
        exec.media_rows.borrow_mut().clear();
        let mut serial_tokens = Vec::new();
        let mut pending = 9;
        let mut proposals = graph.draft_initial_with_exec(
            &ctx,
            &exec,
            &sampler,
            &mut ss,
            &mut sc,
            state.pos(),
            CAP,
            pending,
            1,
            &params,
            0,
        )?;
        assert_eq!(proposals.len(), 1);
        for (step, accept) in
            [false, true, true, false, false, true].into_iter().enumerate()
        {
            let serial = |st: &mut UnifiedState, tok| -> Result<u32> {
                plain.forward_chunk(&ctx, st, &exec, &reference, &[tok], true)?;
                let xs = reference.to_f32()?;
                ensure!(xs.iter().all(|x| x.is_finite()), "nonfinite reference");
                Ok(crate::nemotron_transcribe::policy::greedy_pick(&xs) as u32)
            };
            let first = serial(&mut target, pending)?;
            serial_tokens.push(first);
            let proposal = if accept { first } else { (first + 1) % VOCAB as u32 };
            let expected = if accept { serial(&mut target, first)? } else { first };
            if accept {
                serial_tokens.push(expected);
            }
            let (draws, pass) = graph.verify(
                &ctx,
                &mut state,
                CAP,
                &exec,
                &logits,
                &sampler,
                &mut ss,
                &mut sc,
                pending,
                &[proposal],
                &params,
                step,
                1,
            )?;
            assert_eq!(draws[0], first);
            let accepted = usize::from(accept);
            assert_eq!(draws[accepted], expected);
            proposals = graph.finish_speculation_with_exec(
                &ctx, &mut state, CAP, &exec, &sampler, &mut ss, &mut sc, accepted,
                true, pass,
            )?;
            assert_eq!(proposals.len(), 1);
            for id in [pending, proposal].into_iter().take(1 + accepted) {
                graph.prefill_mtp_chunk(
                    &ctx,
                    &mut replay,
                    &exec,
                    &reference,
                    &mut replay_ss,
                    &mut replay_sc,
                    &[id],
                )?;
            }
            let draft = ss.mtp_state().unwrap();
            let rebuilt = replay_ss.mtp_state().unwrap();
            assert_eq!(rebuilt.pos, state.pos());
            // With a follow-up proposal, the folded head is one ahead.
            assert_eq!(draft.pos, state.pos() + 1);
            assert!(draft.pending_h.contents() == rebuilt.pending_h.contents());
            let bytes = state.pos() * H * DType::BF16.size();
            assert!(
                draft.k.values.contents()[..bytes]
                    == rebuilt.k.values.contents()[..bytes]
            );
            assert!(
                draft.v.values.contents()[..bytes]
                    == rebuilt.v.values.contents()[..bytes]
            );
            pending = expected;
            assert_eq!(state.pos(), target.pos());
            let got = gdn_slot(&state, 1, 0)?;
            let want = gdn_slot(&target, 1, 0)?;
            assert!(got.state.contents().iter().any(|&v| v != 0));
            assert!(got.conv.contents() == want.conv.contents(), "conv step {step}");
            assert!(got.state.contents() == want.state.contents(), "state step {step}");
        }
        // Exercise the same entry point SALM uses, including a partial
        // media span straddling a chunk boundary and an enforced script
        // guard. Only the stop ID is legal, so no callback may fire.
        use crate::engine::{
            DecodeStateApi, LanguageModel, Prefill, Speculation, media::MediaSpan,
        };
        let mut model = crate::graph_ir::GraphModel::from_graph(&ctx, graph, CAP);
        model.set_prefill_chunk_size(2)?;
        let mut session = model.new_state(&ctx, CAP)?;
        let mut scratch = model.new_scratch_with_capacity(&ctx, CAP)?;
        let span = MediaSpan { start: 1, len: 2, non_causal: false };
        let rows = media.repeat(2);
        let count = model.prefill_until_media(
            &ctx,
            &mut session,
            &mut scratch,
            &[4, 0, 0, 5],
            &[(span, &rows)],
            &|| false,
        )?;
        assert_eq!(count, 4);
        let banned: Vec<_> = (0..VOCAB).filter(|&id| id != 11).collect();
        let (tokens, outcome) = model.speculate_transcribe(
            &ctx,
            &mut session,
            &mut scratch,
            9,
            6,
            11,
            &banned,
            &mut |_| bail!("stop token reached callback"),
        )?;
        assert_eq!(tokens, [11]);
        assert!(matches!(outcome.finish, crate::generate::FinishReason::StopToken));

        // Reuse the session and scratch after a guarded request. No mask
        // or rejected recurrent row should affect the next request.
        session.reset()?;
        let span = MediaSpan { start: 1, len: 1, non_causal: false };
        model.set_prefill_chunk_size(3)?;
        model.prefill_until_media(
            &ctx,
            &mut session,
            &mut scratch,
            &prompt,
            &[(span, &media)],
            &|| false,
        )?;
        let stop = (0..VOCAB as u32).find(|id| !serial_tokens.contains(id)).unwrap();
        let mut streamed = vec![];
        let (tokens, outcome) = model.speculate_transcribe(
            &ctx,
            &mut session,
            &mut scratch,
            9,
            serial_tokens.len(),
            stop,
            &[],
            &mut |id| {
                streamed.push(id);
                Ok(true)
            },
        )?;
        assert_eq!(tokens, serial_tokens);
        assert_eq!(streamed, serial_tokens);
        assert!(outcome.drafted > 0);
        assert!(matches!(outcome.finish, crate::generate::FinishReason::Length));
        assert_eq!(session.pos(), prompt.len() + serial_tokens.len());

        // Cancel from inside a verified window. The verifier must still
        // discard its speculative row, not just reset the cursor on reuse.
        session.reset()?;
        model.prefill_until_media(
            &ctx,
            &mut session,
            &mut scratch,
            &prompt,
            &[(span, &media)],
            &|| false,
        )?;
        let mut first = None;
        let cancelled = model.speculate_transcribe(
            &ctx,
            &mut session,
            &mut scratch,
            9,
            serial_tokens.len(),
            stop,
            &[serial_tokens[1] as usize],
            &mut |id| {
                first = Some(id);
                bail!("client disconnected")
            },
        );
        assert_eq!(cancelled.err().unwrap().to_string(), "client disconnected");
        assert_eq!(session.pos(), prompt.len() + 1);
        assert!(first.is_some());
        // Bypass the speech wrapper (which would install a new mask).
        // Even when the mask changed the first draw, feeding the reference
        // draw must resume from the same committed prefix as serial decode.
        let (draws, pass) = model.verify(
            &ctx,
            &mut session,
            &mut scratch,
            serial_tokens[0],
            &[],
            &params,
            1,
            0,
        )?;
        model.finish_speculation(&ctx, &mut session, &mut scratch, 0, false, pass)?;
        assert_eq!(draws, [serial_tokens[1]]);
        assert_eq!(session.pos(), prompt.len() + 2);
        Ok(())
    })
}

/// Keep the adversarial post-EOT sequence even when real speech is available.
/// Optionally encode a WAV first, releasing its weights before decoder load.
#[test]
#[ignore = "requires LILY_TRANSCRIBE_GGUF and LILY_NEMOTRON_TRANSCRIBE_MTP=1"]
fn nemotron_mtp_checkpoint_greedy_parity() -> Result<()> {
    use crate::engine::{
        self, DecodeStateApi, Draw, LanguageModel, LoadOptions, Prefill, ScratchApi,
        Speculation, media::MediaSpan,
    };
    use crate::graph_ir::GraphModel;
    use crate::nemotron_transcribe::{audio, pee, policy};
    let path = std::env::var("LILY_TRANSCRIBE_GGUF")?;
    let ctx = MetalContext::new()?;
    crate::instance::acquire()?;
    let mut cases = Vec::new();
    if let Some(wav) = std::env::var_os("LILY_TRANSCRIBE_WAV") {
        let encoder = std::env::var("LILY_NEMOTRON_ENCODER_GGUF")?;
        let encoder = pee::PeeEncoder::load(&ctx, Path::new(&encoder))?;
        let samples = audio::load_audio(&std::fs::read(wav)?)?.samples;
        let encoded = encoder.encode(&ctx, &samples)?;
        ensure!(encoded.speech, "expected a non-silent speech fixture");
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(Path::new(&path))?;
        let stop = tokenizer.encode("<|im_end|>")?[0];
        for instruction in [policy::TRANSCRIPTION_PROMPT, policy::SPEAKER_PROMPT] {
            let prefix = instruction.strip_suffix(policy::AUDIO_LOCATOR).unwrap();
            let mut ids =
                tokenizer.encode(&format!("{}{prefix}", policy::CHAT_PREFIX))?;
            let span =
                MediaSpan { start: ids.len(), len: encoded.frames, non_causal: false };
            ids.resize(span.end(), 0);
            ids.extend(tokenizer.encode(policy::CHAT_SUFFIX)?);
            cases.push((ids, span, encoded.llm_rows_host()?, Some(stop)));
        }
    }
    // Exercise SALM's BF16 KV for speech, and keep the original checkpoint
    // regression on the default Q8 KV when only the decoder is supplied.
    let mut options = LoadOptions { mtp_drafts: 1, ..Default::default() };
    if !cases.is_empty() {
        options.kv_format = crate::kernels::attention::KvFormat::Bf16;
    }
    let model = GraphModel::load(&ctx, Path::new(&path), &options)?;
    ensure!(model.max_drafts() == 1, "native MTP not enabled");
    let span = MediaSpan { start: 1, len: 8, non_causal: false };
    let rows: Vec<_> = (0..span.len * model.spec().dims.hidden_size)
        .map(|i| (i as f32 * 0.01).sin() * 0.05)
        .collect();
    cases.insert(0, (vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 5, 9], span, rows, None));
    for (ids, span, rows, eot) in cases {
        let (&last, prompt) = ids.split_last().unwrap();
        let budget = if eot.is_some() { 96 } else { 24 };
        let capacity = (ids.len() + budget + 1).max(64);
        let mut scratch = model.new_scratch_with_capacity(&ctx, capacity)?;
        let prefill = |scratch: &mut crate::graph_ir::GraphScratch| {
            let mut state = model.new_state(&ctx, capacity)?;
            scratch.begin_request();
            let fed = model.prefill_until_media(
                &ctx,
                &mut state,
                scratch,
                prompt,
                &[(span, &rows)],
                &|| false,
            )?;
            assert_eq!(fed, prompt.len());
            Ok::<_, anyhow::Error>(state)
        };
        let step_once = |state: &mut crate::graph_ir::GraphState,
                         scratch: &crate::graph_ir::GraphScratch,
                         pending: u32,
                         step: usize|
         -> Result<u32> {
            let slot = step % 2;
            scratch
                .next_token()
                .view(slot, &[1])?
                .write_bytes(bytemuck::bytes_of(&pending))?;
            engine::submit_decode(
                &model,
                &ctx,
                state,
                scratch,
                slot,
                pending,
                Draw { params: &SamplingParams::greedy(), step },
            )?
            .wait()?;
            Ok(scratch.next_token().to_u32()?[1 - slot])
        };
        let mut state = prefill(&mut scratch)?;
        let mut pending = last;
        let mut serial = Vec::new();
        for step in 0..budget {
            pending = step_once(&mut state, &scratch, pending, step)?;
            serial.push(pending);
            if Some(pending) == eot {
                break;
            }
        }
        let stop = eot.unwrap_or_else(|| {
            (0..model.vocab_size() as u32).find(|id| !serial.contains(id)).unwrap()
        });
        // Matching winners alone can hide a different committed state.
        // Probe both continuations with the same last (not yet fed) draw.
        step_once(&mut state, &scratch, pending, serial.len())?;
        let reference = scratch.logits().contents().to_vec();
        drop(state);
        let mut state = prefill(&mut scratch)?;
        let mut streamed = vec![];
        let (actual, outcome) = model.speculate_transcribe(
            &ctx,
            &mut state,
            &mut scratch,
            last,
            budget,
            stop,
            &[],
            &mut |id| {
                streamed.push(id);
                Ok(true)
            },
        )?;
        eprintln!(
            "{} draws, {} verified, {} accepted",
            actual.len(),
            outcome.drafted,
            outcome.accepted
        );
        assert_eq!(actual, serial);
        assert!(outcome.drafted > 0, "no native drafts verified");
        assert!(outcome.accepted <= outcome.drafted);
        assert!(outcome.drafted + outcome.accepted <= actual.len());
        assert!(streamed.len() > 1, "expected nontrivial output before stop");
        assert_eq!(state.pos(), prompt.len() + actual.len());
        let stopped = actual.last() == Some(&stop);
        assert_eq!(streamed, actual[..actual.len() - usize::from(stopped)]);
        assert_eq!(
            outcome.finish,
            if stopped {
                crate::generate::FinishReason::StopToken
            } else {
                crate::generate::FinishReason::Length
            }
        );
        step_once(&mut state, &scratch, pending, actual.len())?;
        assert!(
            scratch.logits().contents() == reference,
            "continuation logits diverged"
        );
    }
    Ok(())
}
