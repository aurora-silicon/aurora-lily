//! NVIDIA Nemotron 3.5 Transcribe 30B-A4B, the speech LLM ("SALM"): the
//! decoder is a Nemotron-H GGUF (`crate::nemotron_h`, run by the generic graph
//! runner); this module holds everything around it, ported from NVIDIA's
//! NeMo-Speech.cpp (docs/nemotron-transcribe.md):
//!
//! - `audio`: decoding (WAV, FLAC, MP3), mono mixdown, resampling to 16 kHz,
//!   silence gate.
//! - `mel`: the log-mel front end and per-utterance statistics.
//! - `pee`: the Parallel Expert Encoder (ASR expert, streaming Sortformer
//!   speaker expert, fusion and the projection to the LLM), and the CTC
//!   timestamp head network.
//! - `spm`: the SentencePiece tokenizer of the CTC head.
//! - `align`: CTC units, forced alignment, speaker mapping, diarization
//!   segments and word-time refinement.
//! - `subtitles`: SRT / VTT cue building.
//! - `policy`: the request rules (prompts, language hint, budget, duration
//!   limit, silence, greedy pick, loop and script guards, response text,
//!   usage), pure CPU, pinned by the reference's goldens.
//! - `salm`: the request flow around the decoder.

pub mod align;
pub mod audio;
pub mod mel;
pub mod pee;
pub mod policy;
pub mod salm;
pub mod spm;
pub mod subtitles;
