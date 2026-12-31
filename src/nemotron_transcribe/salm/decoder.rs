//! Splice the encoder rows into a causal ChatML prompt. The model's
//! recurrent state belongs to one attempt, never to the next utterance.

use std::{path::Path, time::Instant};

use anyhow::{Context, Result, ensure};

use crate::{
    engine::{
        self, DecodeStateApi, Draw, LanguageModel, LoadOptions, Prefill, ScratchApi,
        Speculation, media::MediaSpan,
    },
    gguf::{Gguf, Value},
    graph_ir::{GraphModel, GraphScratch, GraphState},
    kernels::{attention::KvFormat, sample::SamplingParams},
    metal::MetalContext,
    tokenizer::Tokenizer,
};

use super::{SpeechOptions, SpeechResult, check_cancelled, policy, sampling::Sampler};
use policy::{AUDIO_LOCATOR, CHAT_PREFIX, CHAT_SUFFIX, PolicyError};

pub(super) struct Decoder {
    model: GraphModel,
    state: GraphState,
    scratch: GraphScratch,
    tokenizer: Tokenizer,
    pieces: Vec<Vec<u8>>,
    banned: Vec<usize>,
    im_end: usize,
    gpu_bf16: bool,
    pub(super) context: usize,
    pub(super) hidden: usize,
    pub(super) special: Vec<String>,
}

// GPT-2 byte-level BPE spells every non-printing byte with an extra
// codepoint above U+00FF. A single token can end inside a UTF-8 character,
// so decoding one token to String at a time loses information.
fn piece_bytes(token: &str) -> Result<Vec<u8>> {
    token
        .chars()
        .map(|c| {
            Ok(match c as u32 {
                n @ (33..=126 | 161..=172 | 174..=255) => n as u8,
                n @ 256..=288 => (n - 256) as u8,
                n @ 289..=322 => (n - 289 + 127) as u8,
                323 => 173,
                _ => anyhow::bail!("unexpected byte-level BPE character {c:?}"),
            })
        })
        .collect()
}

pub(super) struct Prompt {
    tokens: Vec<u32>,
    audio: MediaSpan,
    budget: usize,
}

impl Prompt {
    fn new(
        mut prefix: Vec<u32>,
        suffix: &[u32],
        frames: usize,
        context: usize,
        budget: usize,
    ) -> Result<Self> {
        ensure!(!suffix.is_empty(), "missing SALM chat suffix");
        let audio = MediaSpan { start: prefix.len(), len: frames, non_causal: false };
        let prompt = audio.end() + suffix.len();
        // Keep one spare position, as in salm_engine's admission check.
        let room = context.saturating_sub(prompt + 1);
        if room == 0 {
            return Err(PolicyError::new(format!(
                "SALM: audio too long: the prompt takes {prompt} tokens, the context holds {context}"
            )).into());
        }
        prefix.resize(audio.end(), 0);
        prefix.extend_from_slice(suffix);
        Ok(Self { tokens: prefix, audio, budget: budget.min(room) })
    }
}

pub(super) struct Request<'a> {
    pub(super) options: &'a SpeechOptions,
    pub(super) latin: bool,
    pub(super) rows: &'a [f32],
    pub(super) on_text: &'a mut dyn FnMut(&str) -> Result<()>,
    pub(super) cancelled: &'a dyn Fn() -> bool,
}

impl Decoder {
    pub(super) fn load(
        ctx: &MetalContext,
        path: &Path,
        context: usize,
    ) -> Result<Self> {
        ensure!(context > 0, "SALM context must be positive");
        let g = Gguf::open(path)?;
        let cfg = crate::nemotron_h::Config::from_gguf(&g)?;
        let tokenizer = Tokenizer::from_gguf(path)?;
        let end = tokenizer.encode("<|im_end|>")?;
        ensure!(end.len() == 1, "<|im_end|> must be one token");
        let im_end = end[0] as usize;
        let Some(Value::Array(tokens)) = g.get("tokenizer.ggml.tokens") else {
            anyhow::bail!("missing Nemotron token vocabulary");
        };
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut banned = Vec::new();
        let mut special = Vec::new();
        for (i, token) in tokens.iter().enumerate() {
            let text = token.as_str().context("non-string Nemotron token")?;
            let bytes = if tokenizer.is_added(i as u32) {
                special.push(text.to_owned());
                text.as_bytes().to_vec()
            } else {
                piece_bytes(text)?
            };
            if !policy::is_latin_script(&bytes) {
                banned.push(i);
            }
            pieces.push(bytes);
        }
        // GraphModel's Nemotron preset enables the BF16 logit post-pass
        // for exactly these checkpoints (graph_ir/engine/loading.rs).
        let gpu_bf16 = g.get("nemo_speech.speech_model").is_some();
        drop(g);
        // Only the native one-token head supports rollback of both Mamba
        // buffers. Leave it unloaded unless specifically requested.
        let mtp = gpu_bf16
            && std::env::var_os("LILY_NEMOTRON_TRANSCRIBE_MTP")
                .is_some_and(|v| v == "1");
        let model = GraphModel::load(
            ctx,
            path,
            &LoadOptions {
                kv_format: KvFormat::Bf16,
                mtp_drafts: usize::from(mtp),
                ..LoadOptions::default()
            },
        )?;
        ensure!(
            pieces.len() == model.vocab_size() && im_end < pieces.len(),
            "SALM vocabulary mismatch"
        );
        let context = context.min(model.max_position_embeddings());
        let state = model.new_state(ctx, context.min(1024))?;
        let scratch = model.new_scratch_with_capacity(ctx, context)?;
        Ok(Self {
            model,
            state,
            scratch,
            tokenizer,
            pieces,
            banned,
            im_end,
            gpu_bf16,
            context,
            hidden: cfg.hidden,
            special,
        })
    }

    pub(super) fn check_instruction(&self, instruction: &str) -> Result<()> {
        let ids = self.tokenizer.encode(instruction)?;
        policy::special_token_in(instruction, |_| {
            ids.into_iter().filter(|&id| self.tokenizer.is_added(id)).map(|id| {
                policy::TokenInfo {
                    text: String::from_utf8_lossy(&self.pieces[id as usize])
                        .into_owned(),
                    special: true,
                }
            })
        })?;
        Ok(())
    }

    pub(super) fn prompt(
        &self,
        turn: &str,
        frames: usize,
        budget: usize,
    ) -> Result<Prompt> {
        let (before, after) =
            turn.split_once(AUDIO_LOCATOR).context("missing SALM locator")?;
        let prefix = self.tokenizer.encode(&format!("{CHAT_PREFIX}{before}"))?;
        let suffix = self.tokenizer.encode(&format!("{after}{CHAT_SUFFIX}"))?;
        Prompt::new(prefix, &suffix, frames, self.context, budget)
    }

    // True means that the attempt emitted nothing but whitespace. Only
    // such an attempt can be replaced without retracting streamed text.
    pub(super) fn run(
        &mut self,
        ctx: &MetalContext,
        prompt: Prompt,
        request: &mut Request,
        result: &mut SpeechResult,
    ) -> Result<bool> {
        let start = Instant::now();
        self.state.reset()?;
        self.scratch.begin_request();
        // Reserve only the original admission budget. Ordinary recordings
        // should not pay for unused dense-speech headroom. The generic MTP
        // verifier grows both caches before each batch, including lookahead.
        let reserve = policy::output_budget(
            result.duration_s,
            policy::BudgetLimits::new(self.context as i64),
        )? as usize;
        let initial = prompt.tokens.len() + reserve.min(prompt.budget) + 1;
        self.state.ensure_capacity(ctx, initial)?;
        // prefill_until_media intentionally requests LogitsMode::None.
        // Leave the final suffix id out and run it through the ordinary
        // one-token path to get the first prediction at exactly that row.
        let (&last, tokens) =
            prompt.tokens.split_last().context("empty SALM prompt")?;
        let fed = self.model.prefill_until_media(
            ctx,
            &mut self.state,
            &mut self.scratch,
            tokens,
            &[(prompt.audio, request.rows)],
            request.cancelled,
        )?;
        ensure!(fed == tokens.len(), "SALM: request cancelled");
        check_cancelled(request.cancelled)?;
        let gpu_pick = self.gpu_bf16 && policy::is_greedy(request.options.temperature);
        let speculative = gpu_pick && self.model.max_drafts() == 1;
        if !speculative {
            self.step(ctx, last, 0)?;
        }
        *result.timings.entry("prefill_s".into()).or_default() +=
            start.elapsed().as_secs_f64();

        let start = Instant::now();
        let mut sampler = Sampler::new(request.options)?;
        let mut output = Output::default();
        let mut generated = 0;
        let mut ended = false;
        if speculative {
            let banned: &[usize] = if request.latin { &self.banned } else { &[] };
            let (ids, stats) = self.model.speculate_transcribe(
                ctx,
                &mut self.state,
                &mut self.scratch,
                last,
                prompt.budget,
                self.im_end as u32,
                banned,
                &mut |id| {
                    check_cancelled(request.cancelled)?;
                    let piece = self
                        .pieces
                        .get(id as usize)
                        .context("invalid speculative token")?;
                    Ok(!output.commit(id as usize, piece, request.on_text)?)
                },
            )?;
            if std::env::var_os("LILY_TRANSCRIBE_MTP_STATS").is_some() {
                eprintln!(
                    "SALM MTP: drafted={} accepted={}",
                    stats.drafted, stats.accepted
                );
            }
            ended = matches!(stats.finish, crate::generate::FinishReason::StopToken);
            generated = ids.len().saturating_sub(usize::from(ended));
            result.finish_reason =
                if matches!(stats.finish, crate::generate::FinishReason::Length) {
                    "length"
                } else {
                    "stop"
                }
                .into();
        } else {
            for step in 0..prompt.budget {
                let banned: &[usize] = if request.latin { &self.banned } else { &[] };
                check_cancelled(request.cancelled)?;
                // Removing other candidates cannot change a legal winner. In
                // the common case only read one id, not the whole vocabulary.
                let winner = if gpu_pick {
                    let id = self.scratch.next_token().to_u32()?[1 - step % 2] as usize;
                    ensure!(id < self.pieces.len(), "invalid SALM token id {id}");
                    Some(id).filter(|id| banned.binary_search(id).is_err())
                } else {
                    None
                };
                let id = if let Some(id) = winner {
                    id
                } else {
                    let mut logits = self.scratch.logits().to_f32()?;
                    ensure!(
                        logits.len() == self.pieces.len(),
                        "SALM logits size mismatch"
                    );
                    sampler.pick(&mut logits, banned)?
                };
                let eot = id == self.im_end;
                let limit = step + 1 == prompt.budget;
                let runaway =
                    !eot && output.commit(id, &self.pieces[id], request.on_text)?;
                if eot || runaway || limit {
                    result.finish_reason =
                        if limit && !eot && !runaway { "length" } else { "stop" }
                            .into();
                    generated = step + usize::from(!eot);
                    ended = eot;
                    break;
                }
                check_cancelled(request.cancelled)?;
                self.step(ctx, id as u32, step + 1)?;
            }
        }
        let usage = policy::decode_usage(
            (prompt.tokens.len() - prompt.audio.len) as i64,
            prompt.audio.len as i64,
            generated as i64,
            ended,
        );
        let mut total = Some(result.usage);
        policy::add_usage(&mut total, Some(usage));
        result.usage = total.unwrap_or_default();
        *result.timings.entry("decode_s".into()).or_default() +=
            start.elapsed().as_secs_f64();
        result.text = output.text;
        Ok(!output.nonblank)
    }

    fn step(&mut self, ctx: &MetalContext, input: u32, step: usize) -> Result<()> {
        // Each previous pass has finished before we can replace KV buffers.
        if self.state.pos() == self.state.capacity() {
            self.state.ensure_capacity(ctx, self.state.pos() + 1)?;
        }
        // submit_decode embeds the device slot, not its host argument.
        // The last prompt id and any CPU-selected id must land there too.
        let slot = step % 2;
        self.scratch
            .next_token()
            .view(slot, &[1])?
            .write_bytes(bytemuck::bytes_of(&input))?;
        engine::submit_decode(
            &self.model,
            ctx,
            &mut self.state,
            &self.scratch,
            slot,
            input,
            Draw { params: &SamplingParams::greedy(), step },
        )?
        .wait()
    }
}

#[derive(Default)]
struct Output {
    guard: policy::LoopGuard,
    stream: policy::ResponseTextStream,
    pending: Vec<u8>,
    text: String,
    nonblank: bool,
}

impl Output {
    fn commit(
        &mut self,
        id: usize,
        piece: &[u8],
        on_text: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<bool> {
        self.nonblank |=
            !policy::response_text(&String::from_utf8_lossy(piece)).is_empty();
        self.pending.extend_from_slice(piece);
        let end = self.pending.len() - policy::utf8_pending(&self.pending);
        // Keep an incomplete tail for the next piece. If the decode ends,
        // dropping that tail is exactly utf8_finish's end-of-text rule.
        let delta = self.stream.push(&policy::utf8_lossy(&self.pending[..end]));
        self.pending.drain(..end);
        if !delta.is_empty() {
            on_text(&delta)?;
            self.text.push_str(&delta);
        }
        Ok(self.guard.push(id as i32))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/nemotron_transcribe/salm_decoder.rs"]
mod tests;
