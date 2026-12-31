use super::*;

#[test]
fn options_select_the_speaker_prompt_without_overriding_client_text() {
    let mut options = SpeechOptions { diarize: true, ..SpeechOptions::default() };
    options.prompt.language = Some("auto".into());
    let plan = options.plan().unwrap();
    assert_eq!(plan.user_turn, policy::SPEAKER_PROMPT);
    assert_eq!(plan.language, "und");
    options.prompt.instruction = Some("Custom".into());
    assert_eq!(options.plan().unwrap().user_turn, "Custom <|audio|>");
}

#[test]
fn max_tokens_only_lowers_duration_budget_and_never_bypasses_admission() {
    let mut options =
        SpeechOptions { max_tokens: Some(999), ..SpeechOptions::default() };
    assert_eq!(options.budget(1., 512).unwrap(), 36);
    options.max_tokens = Some(2);
    assert_eq!(options.budget(1., 512).unwrap(), 2);
    assert!(options.budget(1., 160).is_err());
    assert!(options.budget(3601., 100000).is_err());
    let defaults = SpeechOptions::default();
    assert_eq!(defaults.budget(3600., 73_728).unwrap(), 28_600);
    assert!(defaults.budget(3600., 65_536).is_err());
    options.max_tokens = Some(0);
    assert!(options.budget(1., 512).unwrap_err().is::<PolicyError>());
}

#[test]
fn dense_speech_uses_spare_context_without_raising_admission_or_client_limits() {
    let mut options = SpeechOptions { diarize: true, ..SpeechOptions::default() };
    // A dense 260 s recording ran past 2,364 tokens including speaker tags.
    // NeMo's 1,584-token admission floor must not truncate it on a roomy model.
    assert_eq!(options.budget(260., 73_728).unwrap(), 3_144);
    let prompt = 3_250 + 128;
    assert!(options.budget(260., prompt + 1_583).is_err());
    assert_eq!(options.budget(260., prompt + 1_584).unwrap(), 1_584);
    assert_eq!(options.budget(260., prompt + 2_000).unwrap(), 2_000);
    options.max_tokens = Some(1_750);
    assert_eq!(options.budget(260., 73_728).unwrap(), 1_750);
    assert_eq!(options.budget(260., prompt + 1_584).unwrap(), 1_584);
    assert_eq!(options.budget(0., 512).unwrap(), 24);
}

// Use NeMo-Speech.cpp's test_files/asr/wav/test/jfk.wav. Keep the fixture,
// all model outputs, and the checkpoints themselves outside the repository.
#[test]
#[ignore = "requires LILY_NEMOTRON_TRANSCRIBE_GGUF, LILY_NEMOTRON_ENCODER_GGUF and LILY_NEMOTRON_JFK_WAV"]
fn checkpoint_streaming_alignment_and_reset() -> Result<()> {
    let decoder = std::env::var("LILY_NEMOTRON_TRANSCRIBE_GGUF")?;
    let encoder = std::env::var("LILY_NEMOTRON_ENCODER_GGUF")?;
    let audio = std::fs::read(std::env::var("LILY_NEMOTRON_JFK_WAV")?)?;
    let samples = audio::load_audio(&audio)?.samples;
    let mut engine =
        SpeechEngine::load(Path::new(&decoder), Path::new(&encoder), 2048)?;
    let options = SpeechOptions { timestamps: true, ..SpeechOptions::default() };
    let mut stream = String::new();
    let first = engine.recognize(&samples, &options, &mut |s| {
        stream.push_str(s);
        Ok(())
    })?;
    assert_eq!(stream, first.text);
    assert!(stream.to_lowercase().contains("country"));
    assert!(!first.words.is_empty());
    assert!(!first.segments.is_empty());
    assert!(first.usage.audio_tokens.is_some_and(|n| n > 0));
    let err = engine
        .recognize(&samples, &options, &mut |_| anyhow::bail!("disconnect"))
        .unwrap_err();
    assert_eq!(err.to_string(), "disconnect");
    let retry = engine.recognize(&samples, &options, &mut |_| Ok(()))?;
    assert_eq!(first.text, retry.text);
    assert_eq!(first.words, retry.words);
    let diar = engine.diarize_cancellable(&samples, &|| false)?;
    assert!(!diar.segments.is_empty());
    assert_eq!(diar.usage, policy::Usage::default());
    let silent = engine.recognize(&[0.; 320], &options, &mut |_| unreachable!())?;
    assert!(silent.text.is_empty());
    assert_eq!(silent.usage, policy::Usage::default());
    Ok(())
}
