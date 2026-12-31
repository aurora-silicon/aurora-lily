# Nemotron 3.5 Transcribe goldens

- `timestamp_golden.json`, `timestamp_units_golden.json`, `timestamp_aligner_golden.json`:
  copied unchanged from NVIDIA NeMo-Speech.cpp (`tests/cpp/speechlm/data/`, commit 0ebf18b,
  Apache-2.0, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES). They were generated there from
  NeMo main 6f558408db (`ctc_timestamp_utils.py`, NumPy, PyTorch, SciPy) and check the word
  aligner of `src/nemotron_transcribe/align.rs`.
- `spm_golden.jsonl`: recorded for this repository with libsentencepiece at commit 31646a46 (the
  version NeMo-Speech.cpp pins) on the CTC head's own SentencePiece model
  (`ctc.tokenizer.spm_model` of the Nemotron 3.5 Transcribe encoder GGUF), over 8430 strings:
  the goldens' transcripts, words and characters, every single-character piece, and synthetic
  mixes of vocabulary pieces, tags, compatibility characters and other scripts. One JSON object per
  line: `t` text, `i` `Encode` ids, `n` `Normalize` output (omitted when it is `▁` + the text with
  spaces as `▁`), `d` `Decode(i)` (omitted when equal to `t`), `p` `PieceToId(t)` (omitted when
  0, the unknown id).
- `e2e_reference.json`: outputs of the reference `nemo-speech transcribe` CLI (CPU build, IQ4_NL
  decoder, F16 encoder) on NeMo-Speech.cpp's `test_files` jfk.wav (11 s) and
  ami_en2002d_2132.wav (60 s meeting), `--format json` and `--format srt`, with and without
  `--diarize`, all with `--word-times`: text only (the JSON without its `file` path), for
  end-to-end tests. The SRT of each run is reproduced from its JSON words by
  `subtitles::make_cues`.
