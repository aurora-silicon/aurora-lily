# Nemotron Transcribe CLI comparison

From the lily checkout with Python 3.11+ (stdlib only), in the same environment
used to run the Vulkan CLI:

```sh
B=tools/bench/nemotron_transcribe
E=$HOME/models/nemotron-transcribe/eval
python3 -m unittest discover -s "$B" -v             # fake CLIs, no model
python3 "$B/prepare.py"                            # once; skip if $E already exists
python3 "$B/bench.py" --long "$E/long.wav"         # dry run, prints commands

# --out explicitly starts inference. Choose a new directory outside the repo.
R=$HOME/models/nemotron-transcribe/results/$(date +%Y%m%d-%H%M%S)
python3 "$B/bench.py" --only jfk --out "$R/smoke"
python3 "$B/bench.py" --long "$E/long.wav" --repeat 4 --out "$R/paired"
python3 "$B/bench.py" --manifest "$E/cases.jsonl" --out "$R/quality"
```

Without a manifest the cases are NeMo's JFK (transcript from
`tests/ci/model_smoke.py`) and diarized AMI EN2002d (manual speaker turns
from `test_files/diar`, CC BY 4.0). `--long FILE.wav` adds an arbitrary PCM
file for **parity only** (`--long-language en` by default). The prepared
manifest scores the same long file against **ground truth** too. Use
`--only fleurs-it-1787 --only fleurs-it-1787-en` with the manifest for a
quick Italian ASR and speech translation check. `--engine lily` runs only
lily. All input WAVs must be readable by Python's `wave` (use mono 16 kHz PCM).

Defaults (override with `--help` options):

* `--lily target/release-test/lily-transcribe` relative to the checkout,
  `--context 73728`; build with `cargo build --profile release-test --locked --bin lily-transcribe`.
* `--nemo-root ~/github.com/NVIDIA/NeMo-Speech.cpp`, `--nemo` defaults to
  its `build/cpu-server/bin/nemo-speech`, `--nemo-device cpu`. The harness
  prepends the binary directory to `LD_LIBRARY_PATH` for NeMo only. CLI and
  fixture formats checked against NeMo commit `0ebf18b708e45a699177cb90814f81217eb0e598`.
* Both receive the same `--model` IQ4_NL and `--encoder` Encoder-F16 GGUF
  from `~/models/nemotron-transcribe/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-*`.
  Use local paths. Match device and model settings before comparing runs.

Each trial starts fresh processes serially, alternating AB/BA for repeats.
Use mains power, a quiet machine and repeats before making speed claims.
This measures cold process startup, **not** a warm server or guaranteed cold
page cache. The reference does not implement lily's lock, so the harness
holds it for NeMo on Linux accounts with a regular home and `/etc/machine-id`.
Exit 75 means busy: retry later in a fresh directory. Don't run other model
loads concurrently. A failed CLI or timeout (default 3600 s per file) stops
the run; inspect its log. Dry runs inspect references and WAV headers only.

## Same-binary comparisons

Use `--compare` instead of `--engine` for two lily configurations. For example:

```sh
python3 "$B/bench.py" --compare mtp --out "$R/mtp"  # JFK and AMI
for variant in mtp grouped-off int8-off staged-off fa-off; do
    python3 "$B/bench.py" --manifest "$E/cases.jsonl" --only long \
        --compare "$variant" --repeat 4 --out "$R/long-$variant" || break
done
```

A is the default. B enables native MTP or disables **one** of grouped
ReLU² experts, grouped INT8, staged Mamba2 or head-dimension-128 flash
attention respectively. Both processes clear these five environment overrides;
other tuning is inherited. For each `*-off` comparison the harness sets
`LILY_TRANSCRIBE_TRACE_ROUTES=1` on both arms and records the observed
`routes` in each row. Every A log must contain the exact line `SALM route: NAME`
with `NAME` set to the selected route (`grouped`, `int8`, `staged` or `fa`).
Every B log must lack it. A device or clip that never exercises that route
cannot provide a comparison. Follow the [performance method](../../../docs/performance.md#method)
for power, fans and noise. The script does not change machine settings.

Each case starts with a BA warmup (trial 0), followed by four measured pairs
by default (AB, BA, AB, BA). Inspect `runs.jsonl`, including warmup, for
`matches_default` (exact JSON field comparisons), `vs_default` (normalized
scores against A), usage and finish reason. MTP runs also record drafted and
accepted counts for each speculative decode. Missing statistics in B, zero
drafts, or MTP statistics in A abort the comparison. MTP charges the last
prompt token to decode instead of prefill, so both arms report `decoder_s`
(prefill + decode) instead of separate stage times or token rates. The raw
CLI JSON retains the original timings. Check stability across repeats and
inspect changed outputs before comparing times.

`summary.json` and per-case `pairs.json` exclude warmup. The latter reports
median and range of seconds, paired speedup (A seconds / B
seconds, so **above 1 favors B**) and B win counts for wall and available
nonzero stages. These are elapsed times, not fixed-token throughput.

## Results

`plan.json` records commands, arguments, references, binary and audio SHA-256
and model sizes (not weight hashes). Record model revisions, build environment,
configuration overrides and hardware separately. Keep this directory private:
it contains raw JSON transcripts and stderr logs named `ID-TRIAL-ENGINE.*`.
`runs.jsonl` has a row per completed engine/trial; `summary.json` groups by
dataset and engine over all repeats. `truth` uses human references;
`vs_nemo` treats the paired NeMo output as reference, not as ground truth.

* WER is Levenshtein edits / reference tokens, not percent. Normalize with
  Unicode NFKC, casefold, remove apostrophes, split on other non-alphanumerics.
  Accents and digits remain; no number expansion, ITN or alternate spellings.
  Empty references give null WER. Summary WER pools counts, not utterance rates.
* cpWER concatenates words per speaker in supplied order, then minimizes total
  edits over all one-to-one assignments, padding with empty speakers. Uses
  `word.speaker` (zero is valid), not `speaker_slot`. Missing hypothesis labels
  share an anonymous stream; missing words count as deletions. Only reported
  with fully speaker-labelled reference words. For AMI, ordinary WER orders
  turns by start, so overlap can inflate it. Prefer cpWER; this isn't DER.
* `alignment` flags missing/out-of-bounds times (1 ms end tolerance), backwards
  starts, missing labels, unknown segment slots and incomplete word text.
  `matched` / `timed_ref` and start/end MAE in seconds use ordered exact
  normalized token blocks (`SequenceMatcher`, no autojunk), not position-wise
  comparisons. Split tokens inherit word boundaries. Repeated phrases can
  make matching ambiguous. AMI turns are **not** word times; use `vs_nemo`
  for timestamp agreement where no human word boundaries are available.
* Translation uses the **target** text: mean sentence chrF2 (0–100, case
  sensitive, whitespace removed, character orders 1–6 available on both sides,
  beta 2) and normalized WER for literal agreement. A single translation isn't
  exhaustive. No alignment or diarization for translated output.
* `wall` and `stages` give seconds, RTF (seconds / WAV duration; lower wins)
  and RTFx (inverse). `wall_speedup` is paired NeMo / lily wall seconds.
  Prefill/decode also report prompt/completion tokens per second when available.
  Summary RTF is total wall / total audio; stage RTFs are medians. `total_s`,
  `inference_s`, `encode_s` and substages overlap; do not sum them. Stock NeMo
  JSON has no stage timings; these are left absent rather than estimated.

## Fixtures and other corpora

`prepare.py` uses curl and ffmpeg, needs an empty `--out` directory, and
requests at most five 4 MiB payloads (two TSVs and three archive prefixes).
It saves only selected clips, references and source notes. Public CC BY 4.0
sources: [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
(test, two Italian and two English recordings; target texts joined by parallel
sentence ID) and [LibriSpeech](https://www.openslr.org/12/) (six test-clean
utterances from one chapter). `long.wav` repeats the eight English clips four
times with 250 ms gaps, a 216 s stress test, not independent samples. These
are smoke fixtures, **not** corpus-level benchmarks. No Earnings21 calls are
downloaded; use your own cleared files and matching transcripts.

`--manifest PATH` replaces defaults and can be repeated. UTF-8 JSON Lines,
unique alphanumeric/underscore/hyphen IDs, paths relative to each manifest.
Use separate dataset names for languages, splits and translation directions:

```jsonl
{"id":"clean-1","dataset":"librispeech-test-clean","audio":"1.wav","language":"en","text":"The sun rose."}
{"id":"it-en-1","dataset":"translate-it-en","audio":"it.wav","language":"it","target_language":"en","text":"The sun rose."}
{"id":"call-1","dataset":"earnings21","audio":"call.wav","language":"en","diarize":true,"reference":"call.nlp"}
{"id":"meeting-1","dataset":"ami","audio":"meeting.wav","language":"en","diarize":true,"reference":"turns.json"}
```

Use `text` or `reference`. JSON references accept NeMo-style `{text,words}`
with optional `speaker,start,end` (seconds) on each `word`, or AMI turn arrays
`[{"speaker":"A","start_time":0,"words":"Good morning"}]`. For
[Earnings21](https://github.com/revdotcom/speech-datasets/tree/main/earnings21)
use the pipe-separated `.nlp` header `token|speaker|ts|endTs|...`; times may
be blank. This is normalized literal WER, **not** Rev's alternate-aware scorer.
Convert recordings with `ffmpeg -i input.mp3 -ac 1 -ar 16000 -c:a pcm_s16le call.wav`.
For calls exceeding model context, supply matching audio/reference excerpts
with relative timestamps and distinct IDs; the harness does not chunk for you.
