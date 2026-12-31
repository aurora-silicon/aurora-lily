# Nemotron Transcribe HTTP server

Run the `lily` binary from `lily-serve` with **both** GGUF files. The decoder
goes in `--model`, the matching PEE encoder in `--speech-encoder`:

```sh
lily --model /models/decoder.gguf --speech-encoder /models/encoder.gguf \
  --bind 127.0.0.1:8000 --max-seq 73728 --queue 32 --stats-db off
```

This selects a dedicated server, not a second model alongside text
generation. The model stays resident. Speech mode uses the instance lock,
`--bind`, `--api-key-file` (or `--api-key`), `--queue` and `--max-seq`
(defaults above). It does not open the dashboard, statistics database or
session caches, and does not apply the text server's generation, scheduling
or memory settings. Without `--speech-encoder` the regular server is unchanged.

## Access and limits

- `GET /health`, `GET /version` and `GET /ready` respond without a key
  after the model has loaded.
  `GET /v1/models` lists `salm`, `speech-translation`, and `diarization`
  when the encoder includes the CTC head. The transcription entry reports
  `word_timestamps` and `speaker_diarization`. Its `streaming:false` means
  input must be a complete file: chat can still stream the **output**.
- As in [the text server](server.md#who-may-call-it), non-loopback binds
  require a key. Prefer `--api-key-file /path/to/key` with mode 0600. Add
  `-H "Authorization: Bearer $KEY"` to all `/v1/` calls when configured.
  Without credentials, Lily checks the loopback Host and any Origin.
  There is no CORS preflight support, TLS, or WebSocket endpoint.
- Send one HTTP/1.1 request per connection with `Content-Length`, not a
  chunked request. Maximum body including framing: 512 MiB multipart,
  256 MiB chat JSON. Use fewer than 64 multipart parts, at most 8 KiB
  per part header and 256 KiB combined text fields. Lily holds a 1 GiB
  shared upload budget for incoming and queued bodies, released after
  parsing and audio decoding, before inference. Read/write timeouts match
  the regular server. One worker decodes and runs requests serially. A
  disconnect cancels queued work and interrupts audio decoding or inference
  at the next cancellation check. Stop with SIGINT or SIGTERM; a second signal exits immediately.
- Audio is downmixed and resampled to mono 16 kHz. Send at least 20 ms,
  at most one hour, sampled at 8–96 kHz. An hour needs 66,752 context
  tokens (45,000 audio rows, 128 prompt tokens and 21,624 output tokens).
  These are admission requirements, not a hard cap on dense speech. Lily
  allows up to 12 output tokens per second plus 24, bounded by the remaining
  context. The 73,728 default leaves a nominal 28,600 output tokens for an
  hour; 65,536 would reject that upload. Smaller
  contexts or limited memory may require splitting long recordings.
- Errors are JSON under `error` with `message`, `type`, `param` and `code`.
  Common statuses: 400 invalid option or malformed input, 401 missing or
  wrong key, 403 forbidden Host/Origin, 404 unknown model or path,
  413 too large, 415 wrong Content-Type, 422 undecodable audio or
  unavailable chat subtitles, 429 queue full, 503 backend or capacity
  failure. Retry overloads with backoff.

## Multipart WAV

```sh
base=http://127.0.0.1:8000
curl -sS "$base/v1/audio/transcriptions" -F file=@meeting.wav \
  -F model=salm -F language=it -F response_format=verbose_json -F diarization=true
curl -sS "$base/v1/audio/transcriptions" -F file=@meeting.wav \
  -F response_format=vtt -o meeting.vtt
curl -sS "$base/v1/audio/translations" -F file=@meeting.wav -F target_language=en
curl -sS "$base/v1/audio/diarizations" -F file=@meeting.wav -F mode=offline
```

Use a single binary `file` part (RIFF WAV). The optional `model` may be
`salm`, the decoder filename, or the route-specific id from `/v1/models`.
Conflicting values for a repeated scalar field are rejected.

- **Transcriptions** default to `response_format=json` (`{"text":"…"}`).
  `text` returns the transcript and a newline. `verbose_json` adds `task`,
  `duration` in seconds, `language`, and `words` with `word`, `start`, `end`
  and `confidence` (0, not calibrated). `diarization=true` asks for speaker
  tags and adds one-based `speaker` values to attributed words. It requires
  `verbose_json`, as does repeatable `timestamp_granularities[]=word` or
  `segment` (either returns words). `max_speaker_count` is validated but
  does not constrain the speaker model. `srt` and `vtt` return subtitles;
  if alignment is missing or partial they use the full transcript as one
  cue. Verbose output reports `unaligned_words` alongside the available
  timed words. Verbose and subtitle output require the CTC head.
- **Translations** default to English. Set `target_language` to a supported
  language code. Use `json`, `text`, or `verbose_json`; verbose output adds
  `task: "translate"`, target `language` and `duration`, not word timings.
- On both routes, `language` is the source language (`auto` or omitted for
  no hint). Punctuation is automatic, there is no ITN or profanity list,
  and the compatibility booleans `automatic_punctuation`, `verbatim` and
  `profanity_filter` have no effect. Phrase boosting (`prompt`,
  `speech_contexts`) is unsupported. Use chat for instructions.
- **Diarizations** (also `/v1/diarizations`) run only the encoder, require
  the CTC head and return `{"segments":[{"start":0.2,"end":1.8,"speaker":1}]}`.
  Speaker slots here are one-based; overlapping activity is allowed.
  Both `mode=streaming` (default) and `offline` operate on a complete file.

## Chat with input audio

```sh
python3 - <<'PY' | curl -sSN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @-
import base64, json
with open("meeting.wav", "rb") as f:
    data = base64.b64encode(f.read()).decode("ascii")
print(json.dumps({
    "model": "salm", "stream": True, "stream_options": {"include_usage": True},
    "word_timestamps": True,
    "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
        {"type": "text", "text": "Transcribe this recording."}
    ]}]
}))
PY
```

Use JSON objects, not positional arrays, for the request, messages, parts,
`input_audio`, `stream_options` and `response_format`. Send exactly one user message, one `input_audio` part (canonical padded
base64, no data URI or whitespace; WAV, FLAC or MP3), and optionally one
text instruction. Use a lowercase container name. Text and `language` are
limited to 256 KiB each. Optional `temperature` is in [0,1] and `seed` is a
nonnegative integer. The output is always one text choice. Tools, audio
output and token limits are unsupported: the budget follows audio duration.

The normal response has `choices[0].message.content`, optional token
`usage` and a structured `transcription`. Use `word_timestamps:true` or
`timestamp_granularities:["word"]` (not both) for words, subtitle cues
and alignment status. When aligned, it includes grouped speaker words
and diarization timestamps. Chat preserves inline speaker tags and uses
zero-based slots, unlike the multipart routes. For rendered subtitles,
also set `subtitle_format` to `srt` or `vtt` **without streaming**.
If only some words align, `word_timestamp_alignment.status` is `partial`
and `word_timestamp_alignment.unaligned_words` counts the missing words.
The response retains the full text and available timings but returns no
`subtitle_cues` entries. Requesting rendered subtitles then returns 422.

With `stream:true`, server-sent events carry the assistant role, text
deltas, a final choice chunk with the full `transcription`, optionally a usage
chunk (`stream_options.include_usage`), then `data: [DONE]`. Failures before
any text retain their HTTP status; later failures emit an error event
followed by `[DONE]`. Silence may have no token usage. In both response
modes, `choices[0].finish_reason` is `length` when the decoder exhausts
its budget and `stop` on normal completion.
