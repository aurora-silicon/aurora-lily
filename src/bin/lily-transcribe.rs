//! Offline Nemotron speech inference. Keep stdout machine-readable so a benchmark
//! can compare the same recording and checkpoints with NeMo-Speech.cpp.

use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use lily::nemotron_transcribe::{audio, policy, salm, subtitles};
use serde_json::json;

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Text,
    Json,
    Srt,
    Vtt,
}

#[derive(Parser)]
#[command(
    about = "Transcribe or translate a WAV, FLAC or MP3 with Nemotron 3.5 Transcribe"
)]
struct Cli {
    /// Nemotron Transcribe decoder GGUF (IQ4_NL).
    #[arg(long)]
    model: PathBuf,
    /// Matching Encoder-F16 GGUF.
    #[arg(long)]
    encoder: PathBuf,
    /// Combined audio, instructions and output token capacity.
    #[arg(long, default_value_t = 73728)]
    context: usize,
    #[arg(long, default_value = "transcribe", value_parser = ["transcribe", "translate"])]
    task: String,
    /// Source language code, e.g. it. Omit for automatic detection.
    #[arg(long)]
    language: Option<String>,
    /// Translation language code (defaults to English).
    #[arg(long)]
    target_language: Option<String>,
    #[arg(long)]
    instruction: Option<String>,
    #[arg(long)]
    max_tokens: Option<usize>,
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long)]
    seed: Option<u64>,
    /// Include aligned words in JSON. Implied by diarization and subtitles.
    #[arg(long)]
    timestamps: bool,
    /// Request speaker attribution and include speech segments in JSON.
    #[arg(long)]
    diarize: bool,
    #[arg(long, value_enum, default_value = "text")]
    format: Format,
    file: PathBuf,
}

fn main() -> std::process::ExitCode {
    lily::init_vulkan_env();
    lily::instance::exit_code(run())
}

const INPUT_LIMIT: u64 = 512 * 1024 * 1024;

fn bounded_input(mut reader: impl Read, limit: u64) -> Result<Vec<u8>> {
    // Do not trust metadata alone: files can grow while being read.
    let mut bytes = Vec::new();
    reader.by_ref().take(limit).read_to_end(&mut bytes)?;
    // Probe separately so an extra byte cannot double the allocation.
    if bytes.len() as u64 == limit {
        ensure!(reader.read(&mut [0])? == 0, "audio input exceeds the byte limit");
    }
    Ok(bytes)
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let task = policy::Task::parse(&cli.task)?;
    let timestamps = cli.timestamps
        || cli.diarize
        || matches!(cli.format, Format::Srt | Format::Vtt);
    ensure!((1..=73728).contains(&cli.context), "context must be 1..=73728");
    ensure!(cli.max_tokens != Some(0), "max-tokens must be positive");
    ensure!(
        task == policy::Task::Translate || cli.target_language.is_none(),
        "--target-language requires --task translate"
    );
    ensure!(
        task == policy::Task::Transcribe || !timestamps,
        "cannot align translated words to source speech"
    );
    let options = salm::SpeechOptions {
        prompt: policy::PromptRequest {
            task,
            instruction: cli.instruction,
            language: cli.language.filter(|s| !s.is_empty() && s != "auto"),
            target_language: cli.target_language,
        },
        timestamps,
        diarize: cli.diarize,
        max_tokens: cli.max_tokens,
        temperature: cli.temperature,
        seed: cli.seed,
    };
    let start = Instant::now();
    let meta = std::fs::metadata(&cli.file)
        .with_context(|| format!("reading {}", cli.file.display()))?;
    ensure!(meta.is_file(), "audio input must be a regular file");
    ensure!(meta.len() <= INPUT_LIMIT, "audio input exceeds 512 MiB");
    let file = std::fs::File::open(&cli.file)
        .with_context(|| format!("opening {}", cli.file.display()))?;
    let bytes = bounded_input(file, INPUT_LIMIT)
        .with_context(|| format!("reading {}", cli.file.display()))?;
    let audio = audio::load_audio(&bytes)?;
    drop(bytes);
    let ingest_s = start.elapsed().as_secs_f64();
    lily::instance::acquire()?;
    let load = Instant::now();
    let mut engine = salm::SpeechEngine::load(&cli.model, &cli.encoder, cli.context)?;
    let load_s = load.elapsed().as_secs_f64();
    let inference = Instant::now();
    let mut result = engine.recognize(&audio.samples, &options, &mut |_| Ok(()))?;
    let inference_s = inference.elapsed().as_secs_f64();
    result.timings.insert("ingest_s".into(), ingest_s);
    result.timings.insert("load_s".into(), load_s);
    result.timings.insert("inference_s".into(), inference_s);
    let aligned = subtitles::aligned_transcript(
        &result.words,
        cli.diarize,
        &subtitles::sanitize_punctuation_spacing,
    );
    // A failed speaker stream must not remove its words from the transcript.
    let text = if aligned.words.is_empty() || result.unaligned_words > 0 {
        subtitles::sanitize_punctuation_spacing(
            policy::strip_speaker_tags(&result.text).trim(),
        )
    } else {
        aligned.transcript
    };
    let mut out = io::stdout().lock();
    match cli.format {
        Format::Json => {
            let words: Vec<_> = result
                .words
                .iter()
                .map(|w| {
                    json!({
                        "word": w.word, "start": w.start, "end": w.end,
                        "speaker": (cli.diarize && w.speaker >= 0).then_some(w.speaker),
                        "speaker_slot": w.speaker_slot,
                    })
                })
                .collect();
            let segments: Vec<_> = result
                .segments
                .iter()
                .map(|s| {
                    json!({
                        "speaker": s.speaker, "start": s.start, "end": s.end,
                    })
                })
                .collect();
            serde_json::to_writer(
                &mut out,
                &json!({
                    "text": text, "words": words, "segments": segments,
                    "duration": result.duration_s, "finish_reason": result.finish_reason,
                    "unaligned_words": result.unaligned_words,
                    "usage": {"prompt_tokens": result.usage.prompt_tokens,
                        "completion_tokens": result.usage.completion_tokens,
                        "audio_tokens": result.usage.audio_tokens},
                    "timings": result.timings,
                }),
            )?;
            writeln!(out)?;
        }
        Format::Text => writeln!(out, "{text}")?,
        Format::Srt | Format::Vtt => {
            // An empty word list tells the renderer to use the complete
            // transcript as a single cue instead of silently omitting speech.
            let words = if result.unaligned_words == 0 {
                subtitles::subtitle_words(&aligned.words)
            } else {
                eprintln!("partial alignment; using a single subtitle cue");
                Vec::new()
            };
            let cues = subtitles::make_cues(
                &words,
                &text,
                (result.duration_s * 1000.0).round() as i32,
            );
            write!(
                out,
                "{}",
                subtitles::render_cues(&cues, matches!(cli.format, Format::Vtt))
            )?;
        }
    }
    out.flush()?;
    eprintln!(
        "{:.2}s audio, {load_s:.2}s load, {inference_s:.3}s inference",
        result.duration_s
    );
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/lily_transcribe.rs"]
mod tests;
