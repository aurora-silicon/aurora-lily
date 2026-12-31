//! One resident Nemotron Transcribe encoder and speech language model.

use std::{collections::BTreeMap, path::Path, time::Instant};

use anyhow::{Context, Result, ensure};

use crate::metal::MetalContext;

use super::{align, audio, pee, policy, spm::SentencePiece};
use decoder::{Decoder, Request};
use policy::PolicyError;

mod decoder;
mod sampling;

#[derive(Debug, Clone, Default)]
pub struct SpeechOptions {
    pub prompt: policy::PromptRequest,
    pub diarize: bool,
    pub timestamps: bool,
    pub max_tokens: Option<usize>,
    pub temperature: f32,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct SpeechResult {
    pub text: String,
    pub words: Vec<align::SpeechLmWord>,
    /// Words omitted from the alignment. When nonzero, reconstructing
    /// text from the timed words would lose part of the transcript.
    pub unaligned_words: usize,
    pub segments: Vec<align::Segment>,
    pub usage: policy::Usage,
    pub duration_s: f64,
    pub finish_reason: String,
    /// Wall time per stage, in seconds.
    pub timings: BTreeMap<String, f64>,
}

/// A single-owner speech session. Reuse it across requests; decoder
/// scratch and state grow with demand rather than loading new weights.
pub struct SpeechEngine {
    decoder: Decoder,
    encoder: pee::PeeEncoder,
    spm: Option<SentencePiece>,
    ctx: MetalContext,
}

fn check_cancelled(cancelled: &dyn Fn() -> bool) -> Result<()> {
    ensure!(!cancelled(), "SALM: request cancelled");
    Ok(())
}

impl SpeechOptions {
    fn plan(&self) -> Result<policy::PromptPlan> {
        let mut prompt = self.prompt.clone();
        prompt.instruction =
            policy::recognizer_instruction(prompt.instruction.as_deref(), self.diarize)
                .map(str::to_owned);
        prompt.language = prompt.language.filter(|s| !s.is_empty() && s != "auto");
        Ok(policy::plan_prompt(&policy::PromptConfig::default(), &prompt)?)
    }

    fn budget(&self, seconds: f64, context: usize) -> Result<usize> {
        if let Some(error) =
            policy::duration_limit_error(seconds, policy::MAX_DURATION_SECONDS)
        {
            return Err(PolicyError::new(error).into());
        }
        let budget = policy::generation_budget(seconds, context as i64)? as usize;
        match self.max_tokens {
            Some(0) => Err(PolicyError::with_param(
                "max_tokens must be positive",
                "max_tokens",
            )
            .into()),
            Some(cap) => Ok(cap.min(budget)),
            None => Ok(budget),
        }
    }
}

impl SpeechEngine {
    pub fn load(decoder: &Path, encoder_path: &Path, context: usize) -> Result<Self> {
        let ctx = MetalContext::new()?;
        let decoder =
            Decoder::load(&ctx, decoder, context).context("loading SALM decoder")?;
        let encoder = pee::PeeEncoder::load(&ctx, encoder_path)
            .context("loading SALM encoder")?;
        ensure!(
            encoder.cfg.proj_dim == decoder.hidden,
            "SALM encoder projects to {} dimensions, decoder requires {}",
            encoder.cfg.proj_dim,
            decoder.hidden
        );
        ensure!(encoder.cfg.num_speakers > 0, "SALM encoder has no speaker channels");
        let spm = if encoder.ctc.is_some() {
            Some(
                SentencePiece::from_gguf(encoder_path)
                    .context("loading SALM CTC tokenizer")?,
            )
        } else {
            None
        };
        Ok(Self { decoder, encoder, spm, ctx })
    }

    pub fn has_timestamps(&self) -> bool {
        self.spm.is_some()
    }

    /// Accept mono PCM at 16 kHz. Returning an error from the incremental
    /// text callback cancels inference. The concatenated deltas are exactly
    /// the returned transcript, including any speaker or event tags.
    pub fn recognize(
        &mut self,
        samples: &[f32],
        options: &SpeechOptions,
        on_text: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<SpeechResult> {
        self.recognize_cancellable(samples, options, on_text, &|| false)
    }

    /// Poll for disconnects between synchronous encoder and CTC passes,
    /// during prefill and token generation, and throughout forced alignment.
    /// Once cancelled, the callback should continue returning true.
    pub fn recognize_cancellable(
        &mut self,
        samples: &[f32],
        options: &SpeechOptions,
        on_text: &mut dyn FnMut(&str) -> Result<()>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeechResult> {
        let start = Instant::now();
        check_cancelled(cancelled)?;
        let timings = options.timestamps || options.diarize;
        if timings && !self.has_timestamps() {
            return Err(PolicyError::new("SALM word timestamps and diarization need the CTC timestamp head, which this encoder file does not carry").into());
        }
        policy::validate_temperature(options.temperature)?;
        let instruction = options.prompt.instruction.as_deref().unwrap_or_default();
        if !instruction.is_empty() {
            self.decoder.check_instruction(instruction)?;
        }
        let plan = options.plan()?;
        let seconds = samples.len() as f64 / f64::from(audio::TARGET_RATE);
        let budget = options.budget(seconds, self.decoder.context)?;
        let mut result = SpeechResult {
            duration_s: seconds,
            finish_reason: "stop".into(),
            ..SpeechResult::default()
        };
        if let Some(encoded) = self.encode(samples, &mut result, cancelled)? {
            if encoded.speech {
                let prompt =
                    self.decoder.prompt(&plan.user_turn, encoded.frames, budget)?;
                let rows = encoded.llm_rows_host()?;
                let mut request = Request {
                    options,
                    latin: policy::script_guard(
                        &plan.language,
                        !instruction.is_empty(),
                    ),
                    rows: &rows,
                    on_text,
                    cancelled,
                };
                let empty =
                    self.decoder.run(&self.ctx, prompt, &mut request, &mut result)?;
                // Failure to admit the fallback leaves the empty first
                // result in place. Never swallow a callback or GPU error.
                if empty
                    && policy::empty_retry_armed(options.prompt.task, timings, &plan)
                    && let Ok(retry) = self.decoder.prompt(
                        policy::FALLBACK_PROMPT,
                        encoded.frames,
                        budget,
                    )
                {
                    check_cancelled(cancelled)?;
                    self.decoder.run(&self.ctx, retry, &mut request, &mut result)?;
                }
            }
            if timings && !result.text.is_empty() {
                check_cancelled(cancelled)?;
                self.align(&encoded, &mut result, cancelled)?;
            }
        }
        check_cancelled(cancelled)?;
        result.timings.insert("total_s".into(), start.elapsed().as_secs_f64());
        Ok(result)
    }

    /// Standalone diarization reads only the 10 ms speaker activity.
    /// No decoder context, voice gate, prompt or CTC search is needed.
    pub fn diarize_cancellable(
        &mut self,
        samples: &[f32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeechResult> {
        let start = Instant::now();
        check_cancelled(cancelled)?;
        if !self.has_timestamps() {
            return Err(PolicyError::new("SALM diarization needs the CTC timestamp head, which this encoder file does not carry").into());
        }
        let seconds = samples.len() as f64 / f64::from(audio::TARGET_RATE);
        if let Some(error) =
            policy::duration_limit_error(seconds, policy::MAX_DURATION_SECONDS)
        {
            return Err(PolicyError::new(error).into());
        }
        let mut result = SpeechResult {
            duration_s: seconds,
            finish_reason: "stop".into(),
            ..SpeechResult::default()
        };
        if let Some(encoded) = self.encode(samples, &mut result, cancelled)? {
            let speakers = self.encoder.cfg.num_speakers;
            result.segments = align::diarization_segments(
                &encoded.p10,
                encoded.p10.len() / speakers,
                speakers,
                align::LABEL_SECONDS,
                seconds,
                0.0,
            );
            for segment in &mut result.segments {
                segment.start = align::round_decimals(segment.start, 3);
                segment.end = align::round_decimals(segment.end, 3);
            }
        }
        check_cancelled(cancelled)?;
        result.timings.insert("total_s".into(), start.elapsed().as_secs_f64());
        Ok(result)
    }

    fn encode(
        &self,
        samples: &[f32],
        result: &mut SpeechResult,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<pee::EncoderOutput>> {
        if !samples.iter().all(|s| s.is_finite()) {
            return Err(
                PolicyError::new("invalid SALM audio: non-finite sample").into()
            );
        }
        if policy::near_silent(samples) {
            return Ok(None);
        }
        if samples.len() < audio::MIN_SAMPLES {
            return Err(PolicyError::new("SALM: audio too short").into());
        }
        check_cancelled(cancelled)?;
        let t = Instant::now();
        let (encoded, stages) = self.encoder.encode_timed_cancellable(
            &self.ctx,
            samples,
            pee::EncodeOptions::default(),
            cancelled,
        )?;
        for (name, time) in [
            ("encode_s", t.elapsed().as_secs_f64()),
            ("mel_s", stages.mel_s),
            ("speaker_s", stages.speaker_s),
            ("asr_s", stages.asr_s),
            ("fusion_s", stages.fusion_s),
        ] {
            result.timings.insert(name.into(), time);
        }
        check_cancelled(cancelled)?;
        Ok(Some(encoded))
    }

    fn align(
        &self,
        encoded: &pee::EncoderOutput,
        result: &mut SpeechResult,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let ctc = self.encoder.ctc.as_ref().context("missing SALM CTC head")?;
        let spm = self.spm.as_ref().context("missing SALM CTC tokenizer")?;
        let start = Instant::now();
        let evidence = ctc.run_cancellable(
            &self.ctx,
            &encoded.asr_states16,
            encoded.frames,
            cancelled,
        );
        result.timings.insert("ctc_s".into(), start.elapsed().as_secs_f64());
        check_cancelled(cancelled)?;
        // As with an impossible alignment, unavailable timestamp evidence
        // must not discard a completed (possibly already streamed) transcript.
        let evidence = match evidence {
            Ok(evidence) => evidence,
            Err(_) => {
                result.unaligned_words =
                    align::missing_units(&result.text, &self.decoder.special);
                eprintln!(
                    "SALM: word timestamps unavailable: ctc_evidence_unavailable"
                );
                return Ok(());
            }
        };
        let start = Instant::now();
        let head = Head { ctx: &self.ctx, ctc, evidence, cancelled };
        let speakers = self.encoder.cfg.num_speakers;
        let input = align::TimestampEvidence {
            head: Some(&head),
            encoder_frames: encoded.frames,
            upsampling: head.evidence.upsampling,
            blank: ctc.blank_id() as u32,
            activity: Some(&encoded.p80),
            activity_frames: encoded.frames,
            activity10: Some(&encoded.p10),
            activity10_frames: encoded.p10.len() / speakers,
            speakers,
            duration_seconds: result.duration_s,
        };
        // A failed forced alignment does not invalidate the transcript.
        let details = align::word_timestamps_cancellable(
            spm,
            &ctc.cfg.model_name,
            &input,
            &result.text,
            &self.decoder.special,
            cancelled,
        );
        check_cancelled(cancelled)?;
        // Tokenizer and alignment errors may quote private transcript content.
        if let Some(reason) = details.failure_reason {
            eprintln!("SALM: word timestamps unavailable: {reason}");
        }
        for warning in &details.warnings {
            eprintln!("SALM: {warning}");
        }
        result.unaligned_words = details.unaligned_words;
        result.words = details.words;
        result.segments = details.diarization;
        result.timings.insert("align_s".into(), start.elapsed().as_secs_f64());
        Ok(())
    }
}

// Alignment chooses columns from the transcript. Only their log probabilities
// need to leave the device, rounded to BF16 just like NeMo's timestamp head.
struct Head<'a> {
    ctx: &'a MetalContext,
    ctc: &'a pee::CtcHead,
    evidence: pee::CtcEvidence,
    cancelled: &'a dyn Fn() -> bool,
}

impl align::Emissions for Head<'_> {
    fn emissions(&self, columns: &[u32]) -> Result<Vec<f32>> {
        self.ctc.emissions_cancellable(
            self.ctx,
            &self.evidence,
            columns,
            true,
            self.cancelled,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/salm.rs"]
mod tests;
