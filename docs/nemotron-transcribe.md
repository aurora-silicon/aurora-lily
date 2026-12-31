# Nemotron 3.5 Transcribe on Vulkan

Use [NVIDIA's Transcribe GGUFs](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF),
not the standalone Lightning language model. This is offline speech recognition:
one request contains the complete recording. Chat can stream generated text,
not accept live microphone input.

## Run a recording

Build the two binaries from the repository root and point them at the matching
files. Neither the weights nor a separate speech runtime are bundled.

```sh
cargo build --release --locked --bin lily-transcribe --bin lily
prefix=/models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B
export DECODER=${prefix}-IQ4_NL.gguf
export ENCODER=${prefix}-Encoder-F16.gguf

target/release/lily-transcribe --model "$DECODER" --encoder "$ENCODER" \
  --language it --timestamps --format json recording.wav
```

Omit `--language` for automatic detection. Use `--diarize` for speaker tags,
`--format srt` or `--format vtt` for subtitles, or `--task translate
--target-language en` for translation without word alignment. See the
[CLI reference](server.md#offline-speech-cli-in-development) for limits and
output fields. Test on a short recording first. Long recordings need room for
both the acoustic prompt and the output; the weight file size alone does not
predict peak memory use. For dense speech, check JSON `finish_reason` for
`length` before using the transcript. Lily uses spare context for extra
speaker tags and text in one pass so a streaming client never receives
a replayed prefix.

## Serve an agent

Stop other model processes before starting the server. It uses the same
single-instance lock as the CLI. This example only listens on loopback.

```sh
target/release/lily --model "$DECODER" --speech-encoder "$ENCODER" \
  --bind 127.0.0.1:8080 --stats-db off
```

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=salm -F file=@recording.wav -F language=it \
  -F response_format=verbose_json -F diarization=true
```

The [speech API](speech-server.md) describes authentication, multipart uploads,
translation, standalone diarization and chat with `input_audio`. Word speaker
numbers on multipart routes start at one. CLI JSON and chat speaker tags start
at zero. A detected speaker is a local recording label, not an identity.

## How the paths fit together

The CPU decodes and mixes the recording to mono, resamples to 16 kHz and
computes log-mel features. The Vulkan encoder runs the ASR and speaker branches,
fuses their features and projects them to the language model width. The graph
runner substitutes those rows for the audio span during prompt prefill. The
Nemotron-H decoder uses recurrent Mamba2 state, attention and sparse ReLU²
experts. The default path does not require an external draft model.

For timestamps the GPU runs the CTC head. The host tokenizes the decoded text
with the encoder's SentencePiece vocabulary, maps speaker streams, and searches
for an alignment. Timestamp failure does not invalidate the transcript. Check
that `words` is populated before consuming word times. If the transcript has no
speaker tags and the selected speaker track cannot accommodate the words, the
aligner retries across the full recording. These word times have no speaker
attribution; independently detected speaker segments remain available.

The inference timings
include overlapping substage measurements; do not sum them to estimate wall
time. See [prefill comparisons](performance.md#nemotron-h-speech-prefill).

## Optional native draft head

Set `LILY_NEMOTRON_TRANSCRIBE_MTP=1` before starting the CLI or speech server
for experimental one-token speculation with the decoder GGUF's embedded head.
The speech engine sets the draft depth automatically. Use greedy decoding
(`--temperature 0` on the CLI); sampling uses the ordinary decoder. No DFlash2
file is needed. Leave the variable unset for the default serial decoder.

Set `LILY_TRANSCRIBE_MTP_STATS=1` to print proposal and acceptance counts to
stderr for each speculative decode. Compare both text and word rows with the
serial result before measuring speed. The verifier uses the serial expert
reductions even when the prompt uses grouped prefill. See
[architecture](architecture.md) for rollback details.

## Verify

`tools/e2e/speech.py --help` describes the loopback smoke test (run with
Python 3). The [comparison harness](../tools/bench/nemotron_transcribe/README.md)
compares the CLI with NeMo-Speech.cpp or human references. Agreement with the
same quantized checkpoint is a porting check, not a measure of recognition
accuracy. Keep input audio, generated output and private reference dumps outside
the checkout.
