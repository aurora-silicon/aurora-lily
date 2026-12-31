# The server

What the HTTP server does beyond the OpenAI API it speaks, for clients and
operators. `lily --help` lists every flag; how the engine works inside is in
[architecture.md](architecture.md).

For [Muse Glimmer 1.5](glimmer.md), pass the INT4 GGUF as `--model`
and optionally the assistant safetensors directory as `--dflash2`.
Glimmer uses FP16 KV and supports text chat, tools and raw completions.
Without a memory limit, both configurations support [continuous
batching](#batching). Sessions with the assistant remain in memory.
The target alone also supports the disk cache.

## Offline speech CLI (in development)

See the [speech guide](nemotron-transcribe.md) for setup and the
[speech API](speech-server.md) for `--speech-encoder` and HTTP requests.

`lily-transcribe` targets the matching IQ4_NL decoder and Encoder-F16 files
from [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF).
The CLI defaults to the NeMo-Speech.cpp speech context of 73,728 tokens.
One hour reserves 45,000 audio tokens, 128 instruction tokens and 21,624
output tokens for admission. A smaller context can reject a recording before
decoding. For dense speech Lily can spend spare context up to 12 tokens per
second plus 24, instead of stopping at NeMo's six-per-second admission
budget. `--max-tokens` can lower that limit, not bypass admission. If JSON
reports `finish_reason: "length"`, split the recording or increase context
when context is the limiting factor. Aligned words do not guarantee that the
decoder reached the end of the audio.

```sh
lily-transcribe --model "$DECODER" --encoder "$ENCODER" --diarize --format json meeting.wav
lily-transcribe --model "$DECODER" --encoder "$ENCODER" --language it --format srt talk.flac
lily-transcribe --model "$DECODER" --encoder "$ENCODER" --task translate --target-language en talk.mp3
```

The CLI takes one regular WAV, FLAC or MP3 file (up to 512 MiB and one hour).
If alignment is incomplete, subtitle output uses a single cue containing the
full transcript. JSON retains available word times and reports `unaligned_words`. It writes
text, JSON, SRT or VTT to stdout and diagnostics to stderr. JSON includes
usage, duration and stage timings in seconds. Use `--timestamps` for word
rows or `--diarize` for words and speaker segments. Word speaker tags are
zero-based; `speaker_slot` refers to the corresponding encoder stream.
Translation defaults to English and does not support source-word alignment,
diarization or subtitle formats. The CLI shares the server's model lock;
exit status 75 means another instance holds it.

## The API

[Mistral 5 Nano Preview](mistral5.md) serves text chat and completions on
Linux. Use `reasoning_effort` to select `low`, `high` (default) or `max`.
The model can emit reasoning at every level. Lily returns it separately
in `reasoning_content`. Tool calls are delivered at the end of the turn.
Resident Nano automatically uses [matrix prefill](mistral5.md#matrix-prefill)
and [ANE projections](mistral5.md#ane-prefill) when supported. Set
`LILY_ANE_PREFILL=0` for GPU only, `LILY_ANE_GPU_SPLIT=<0..1|auto|off>` (which
takes precedence over legacy `LILY_ANE_FFN_SPLIT`) to control simultaneous
ANE+GPU prefill splitting across supported models, or `LILY_NANO_MATRIX=0` to
restore the original float path with automatic offload disabled.

A `gemma-embedding2` checkpoint (with `--mmproj` for images, audio and video;
[embeddinggemma2.md](embeddinggemma2.md)) or a `mistral_contrastive` checkpoint
(Mistral-Multimodal-Embed-1B for text, images and video;
[mistral-embed.md](mistral-embed.md)) serves `POST /v1/embeddings` in place of
the chat routes. The rest of this section is about the chat models (which also
accept `--mmproj` when a companion vision/audio GGUF is supported, such as on
Gemma 4, Qwen4-35B-A3B, and Inkling 2).

`POST /v1/chat/completions` (streaming or not), `POST /v1/completions`,
`GET /v1/models` and `GET /health`, with tools, `reasoning_content` and
`prompt_cache_key`. It is developed against opencode. Where it differs from
other OpenAI-compatible servers:

- **Images** are base64 data URIs (PNG or JPEG, no count limit beyond the
  context); the server never fetches URLs. A 1920 x 1080 screenshot costs
  about 2 000 prompt tokens. No video. Pass `--no-vision` (shorthand for
  `--vision off`, also accepted by `lily-bench`) on any multimodal model
  (`Qwen4`, `Qwen3.8`, `Gemma 4`, `Inkling 2`, `Glimmer`,
  `EmbeddingGemma 2`) to skip loading vision weights and reject image inputs
  with a clear error. Passing `--no-vision` together with an explicit
  `--vision auto` or `--mmproj` is refused at startup.
- **Request limits.** A body may take 32 MiB plus 4 MiB for every image of
  the largest size the context holds (288 MiB at the default 131 072 tokens
  and 2 048-token image cap; 32 MiB without a vision tower); bodies held at
  once take at most four times that, counted as their bytes arrive and
  until the request is parsed (503 past it). The request line and headers
  take at most 64 KiB and 30 s, the whole request 300 s (408 past either);
  a body declared longer than the limit is a 413. Past `--queue` waiting
  requests (checked before the body is read) and past twice `--queue` plus
  64 open connections, the answer is 503. A response written in one piece
  must be taken by the client within 30 s, and a streamed one is given up
  when the client has taken nothing for 120 s while bytes wait for it, or
  is 4 096 messages (about as many tokens) behind the engine.
  These limits are per server, not per client: all clients share them, and
  one that keeps its connections open to their limits leaves fewer for the
  others.
- **A silent stream stays open.** A tool call is sent whole once it is
  complete, which can take minutes for one that carries a file. After every
  10 s without output a streamed response gets an SSE comment
  (`: keepalive`), which clients skip, so their read timeouts do not fire.
- **`--tool-loop-max-repeats N`** (default `0`, off; at least 2) ends a chat
  turn when the model makes the same tool call N times in a row. Counted are
  the calls since the last user message, those in the request's history
  included, with the same name, the same arguments and, where the client
  answered them, the same result. The N-th call is withheld, the response
  ends with `finish_reason: "stop"` and the log names the tool. It also stops
  a deliberate poll whose result never changes, and does not notice a loop
  whose calls vary.
- **Message text is always text.** A special token spelled in a message, a
  tool result or a tool definition (`<|im_end|>`, `<|image_pad|>`) is
  tokenized as the characters it is, never as conversation structure or an
  image placeholder; only the chat template's own markup is special.
  `/v1/completions` takes its raw prompt as written, special tokens
  included.
- **`max_tokens`** beyond the context is clamped, not refused.
- **`ignore_eos`** (`bool`, default `false`) on `/v1/chat/completions` and
  `/v1/completions` keeps decoding past the model's end-of-sequence tokens
  until `max_tokens` or an explicit `stop` string is reached.
- **Half an emoji** (a lone `\ud83d`, from a client that cut text by UTF-16
  units) is read as U+FFFD, not refused, so a conversation that has one in
  its history goes on.
- **An optional field sent as `null`** counts as left out, and an empty
  `stop` string is ignored.
- **Every response carries a `timings` object** with prefill and decode
  rates, cached tokens and draft acceptance. `GET /v1/timings` keeps the
  last 32; `tools/opencode-plugin-timings/` shows them in opencode.

### Who may call it

These routes answer only what a client on this machine (or holding the API
key) sends:

- On a loopback `--bind` (the default `127.0.0.1:8000`) without a key, the
  `Host` header must be lily's own address and port: `127.0.0.1`,
  `localhost`, `[::1]` or the `--bind` address, with lily's port (which may
  be left out when it is 80, here as for the dashboard). Any other `Host`
  gets 403. A forwarded port must therefore keep the port number (`ssh -L
  8000:127.0.0.1:8000`, not `-L 9000:127.0.0.1:8000`), or the server runs
  with an API key: a request that carries the key passes under any `Host`,
  so forwarded ports and proxies under another name or port work with it.
- A POST needs `Content-Type: application/json` (charset parameters pass;
  415 otherwise), and a request that carries an `Origin` other than lily's
  own gets 403 unless it carries the API key. A browser sends either to
  another origin only after a CORS preflight, which lily never answers.
  The OpenAI SDKs and `curl -H 'Content-Type: application/json'` send what
  is needed.
- `--api-key-file <path>` makes every route but `/health` require
  `Authorization: Bearer <key>` (401 otherwise), the key being the file's
  text without its final line ending (printable ASCII without spaces; an
  empty file is refused). Keep the file readable by lily's account only
  (`chmod 600`). A `--bind` that is not a loopback address (`0.0.0.0`, a
  LAN address) refuses to start without a key. `--api-key <key>` takes the
  key itself and is kept for a machine with a single account: a command
  line is visible to the other accounts of the machine, so prefer the file.
- `GET /v1/timings` lists the recent requests of every client, so it
  answers loopback peers only (403 otherwise), as the dashboard does.

**One principal.** Lily serves one user (or one set of clients that trust
each other), not several who must be kept apart. The session cache is
shared by every client: a prompt resumes from whichever cached
conversation shares its longest prefix, whoever sent it, and the response
says how many tokens it reused (`cached_tokens`, and the prefill time).
`prompt_cache_key` only breaks ties between equally good sessions; it
does not isolate them. The cache is not partitioned by client, and the
reused token count is reported to every client. Run one server per
principal (and keep the API key to the one user) rather than sharing one
between parties that must be kept apart.

## The dashboard

`http://127.0.0.1:8000/` (the `--bind` address) serves a dashboard built into
the binary: what the server is doing, its cache tiers, recent requests, the
last 7 days and every setting. It reads `/v1/lily/status`, `/sessions`,
`/requests`, `/history` and `/settings`, which answer from what the engine
already publishes and from the recorder's database, so an open page never
wakes an idle or unloaded engine. Every dashboard route answers loopback
peers only, under `127.0.0.1`, `localhost` or `[::1]` with lily's port as
`Host` (the port may be left out when it is 80; 403 otherwise, whatever
`--bind` says), and forbids framing. A path
that is not the dashboard's (no `/v1/lily/` route, no file of the app) gets
the app only when a browser navigates to it: a GET or HEAD of a path with no
extension, outside `/api/` and `/v1/`, whose `Accept` names `text/html`, so
the app's own routes survive a reload. Anything else (a client probing
`/models`, `/api/tags`, `/version` or `/metrics`) answers the server's
`404` `{"error": {"message": "not found", "type": "invalid_request_error"}}`,
as before the dashboard.

The history lives in a SQLite database, `--stats-db <path>` (an absolute
path; default `$XDG_STATE_HOME/lily/lily.sqlite`, i.e.
`~/.local/state/lily/lily.sqlite`, no `~` expansion): one row of numbers per
finished request (counts, durations, rates, never text or tokens), per-minute
rollups, machine load and the cache tiers, all kept 7 days and an hour. A
directory lily creates for it is `0700`, the database and its WAL files
`0600`. A recorder thread of its own opens and writes it, so the start never
waits on SQLite: an open that fails is retried (1 s, 2 s, 5 s, then every
30 s) while `/v1/lily/status` says `recorder.state: "opening"` with the error.
The engine only offers each row to a bounded channel; a full one drops the row
(counted as `recorder.dropped_rows`, as are rows of a batch that failed
twice). A file that is not a database or is corrupt is renamed to
`<path>.corrupt-<unix seconds>` and a fresh one started; a database written by
a newer lily is left untouched and the history stays off (`state: "failed"`).
On shutdown the recorder gets up to 2 s to write what it holds and checkpoint
the WAL. `--stats-db off` records nothing: the history routes answer 503 and
the per-session figures cover the last 1 024 requests. The design is
[dashboard.md](dashboard.md).

### Machine power, GPU and temperatures

`--machine-stats on|off` (default `on`, restart-only, listed read-only in the
Settings view) controls the machine-sensor sampler thread (`crates/lily-serve/src/machine.rs`).
On Aurora Linux there is currently no hardware sensor source exposing per-rail
CPU/GPU/ANE power and GPU activity/frequency together (`LinuxSensors`): with
`--machine-stats on`, the sampler logs that once at startup, sets
`machine.sampler` to `"failed"`, and stops its thread, leaving
`machine.power`, `gpu_active`, `gpu_freq_mhz`, and `temp_c` as `null` in
`/v1/lily/status` and in history buckets. Pass `--machine-stats off` to skip
starting the sampler thread (`machine.sampler: "off"`).

CPU load, RAM, swap, process RSS, and memory pressure are probed directly by
lily (`src/stats.rs`) and continue working regardless of `--machine-stats`.

**Idle wake-ups.** How often the recorder thread wakes, by state (the engine's
own idle timers, the pin's hold and the disk tier's write-ahead, are not the
dashboard's and are unchanged):

| state | recorder (`lily-recorder`) |
|---|---|
| engine unloaded, no page within 10 s | every 60 s (and at the hour, to prune) |
| engine loaded and idle, no page | every 10 s |
| page open (a dashboard request within 10 s) | every 10 s |
| a request running, a load, a reload, a recovery | every 10 s |
| `--stats-db off` | no thread |

The recorder's 60 s cadence holds while the engine is unloaded after a load
with no request open and no dashboard request came within 10 s. It blocks on
its channel until the next sample is due, so a request's row and a settings
change still arrive at once, and a row that finds lily busy again brings the
next sample forward; the minute rows aggregate whatever samples a minute got,
so the history stays complete. The database is at schema 3 (power coverage and
temperature columns remain in the schema so history stays forward-compatible
when a Linux sensor source is wired in). A lily from before schema 3 refuses a
v3 database as newer and runs with history off (leaving the file untouched).

### Runtime settings

Eighteen settings change without a restart, from the dashboard's Settings
view or its routes; every other flag is shown read-only.

| settings | a change applies |
|---|---|
| `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` (the defaults a request that sets none gets) | at the next request |
| `--reasoning-effort` (`low`, `medium` or `xhigh`; `high` and `max` are stored as `xhigh`), `--thinking-budget`, `--thinking-budget-tool-turn-factor`, `--thinking-budget-grace`, `--thinking-nudges`, `--tool-call-ends-thinking`, `--strict-thinking` | at the next request |
| `--durable-min-tokens` | at the next request's admission |
| `--idle-unload` | at once: the timer is re-armed, the new delay counting from the last request (a delay shorter than the time already idle unloads now; the page asks first) |
| `--pin-hold` | at once, the same way: a shorter hold than the time since the last request releases the pin now |
| `--disk-cache-ttl` | at the next expiry pass (every lookup and store) |

A request is prepared from one look at the settings, so a change never
reaches a request already running. `--queue` (it sizes the engine's
channel when the server starts) and `--decode-checkpoint-tokens` (a
running generation keeps the interval it was admitted with while the batch
admission budgets newcomers by the store's, and the automatic native
expert plan disables decode checkpoints regardless of the flag) stay restart-only.

**Test and benchmark servers** run with `--stats-db off`. Every lily on the
machine shares the default database, so a server started for an e2e run, a
benchmark or a bisect would otherwise take the settings stored from the
dashboard over its own flags (a stored temperature or thinking budget
changes what is measured) and add its requests to the history of the
service. With `--stats-db off` the flags are the whole configuration and
nothing is recorded. `tools/e2e/durable.py` and `tools/e2e/vision.py` pass
it to the servers they start; a server started by hand for
`tools/bench/http_bench.py` needs it on its command line. `lily-bench` and
`lily-probe` read and write no database.

**Limits**, the same for a flag and a runtime setting: durations at most
365 days (`duration "400d" is longer than the 365-day cap`), thinking
budgets and the grace at most 1 048 576 tokens, the tool-turn factor a
positive number of at most 100.

**Where a value comes from**: the database's override, else the flag, else
the default. Overrides live in the `settings` table of `--stats-db` and are
applied over the command line once the recorder has opened the database
(until then the flags are in effect, and the startup lines that state the
idle unload, the pin hold and the disk TTL say "the flag's value; database
overrides may apply"); the log then says
`settings: from the database, over the command line: <name> <value>, ...`
at every start. The disk tier runs no expiry pass before that (at most
30 s after the start), so the flag's TTL never deletes an entry the stored
one keeps. A stored override for a setting this lily cannot change at
runtime, or whose value no longer passes the flag's checks, is logged,
left out and kept in the database; if the `settings` table cannot be read
at all, the flags stay in effect and changes are refused (503) while the
history works on.

**The change log** (`settings_log`, kept 7 days) holds every change from
the dashboard, and an entry at startup for each stored override that
differs from the flag's or default value it replaces. Setting a value that
is already in effect changes nothing and logs nothing; setting the flag's
value while an override is in effect keeps an override with that value
(it pins it against a later change of the flag).

**Routes** (same loopback and write guard as the rest of the dashboard:
writes need `Content-Type: application/json` and, when an `Origin` is
sent, lily's own; a write's body is at most 64 KiB, 413 past it):

- `GET /v1/lily/settings`: every setting with its value, `source`
  (`database`, `flag` or `default`), `editable` and `applies`. With
  `--stats-db off` the runtime settings are listed `editable: false`, the
  reason in their `help`.
- `PATCH /v1/lily/settings` with `{"<name>": value, ...}`: all of it or
  none, each name once (twice is a 400). A value is the flag's text, not
  trimmed (`"30m"`, `"low=8000,xhigh=16000"`), or a JSON number or boolean
  standing for it, checked by the flag's own parser and limits, so a value
  the command line would refuse is refused with the same message. Answers
  `{"updated": [...]}` (the settings that changed, as they are now) once
  the change is in the database and in effect; 404 for an unknown name,
  409 for a restart-only one, 400 for an invalid value (`error.setting`
  names it), 403 from the guard.
- `DELETE /v1/lily/settings/{name}`: deletes the override (the row by
  name, also a stale one the start ignored); the setting is back at its
  flag or default value. Answers `{"setting": {...}}`.
- `GET /v1/lily/settings/log`: the change log, newest first.

A change is written before it takes effect, and a write's 5xx says what
happened: 503 nothing changed (no open database, settings that could not
be read, a write the database refused, or one the recorder did not take
up within 3 s), 504 the outcome is unknown (the recorder took the change
up but did not confirm it within 3 s: "the change may still apply; reload
to see the current value"; the page reloads the settings and the log after
any 5xx), 500 the change could not be worked out. The change log answers
503 without the database.

## Startup calibration

On Linux, set `LILY_CALIBRATION_DIR` to a writable directory to measure
eligible kernel choices, DFlash2 verification costs and Nano ANE prompt
thresholds before accepting requests. This is off by default. Allow
extra time for the first load. See [startup calibration](performance.md#startup-calibration-on-linux)
for cache invalidation, numerical differences and manual overrides.

## Batching

The server admits up to four active requests, capped by `--max-batch`
and the cache budget. `--max-batch 1` serves one at a time. Prefills run
one at a time and can yield to ongoing decodes between chunks. Extra
requests wait in the queue (`--queue`), with HTTP 503 when it fills. A
request too large for the free cache budget lets up to four later ones that
fit start first.

A request whose session has to be read back from the disk cache does not
stop the others: they decode on while a background thread reads it. The
request's timings count that wait as time in the queue, and its log line
names the read. A stop request answers it with 503, like a queued one.

Qwen4 can decode up to four requests in one GPU pass, and on Linux Vulkan
with DFlash2 supports wide batched verification up to 64 total packed rows
(`LILY_BATCH_VERIFY_MAX_ROWS`, gated by the two-regime step-cost threshold
`LILY_WIDE_VERIFY_CLIFF`). Fully resident Qwen3.5/3.6, Gemma 4 and Muse
Glimmer 1.5 can also share GPU passes with or without a drafter. Inkling 2,
GLM 5.3 Flash, DeepSeek V4 Flash and Mistral 5 Nano can share passes on
resident loads without a drafter. An explicit or automatic memory limit that
fits just one session keeps the load serial. The Qwen4 expert-cache plan
rejects an explicit `--max-batch` above 1.

When both shared GPU steps and speculation are available, Lily measures
the total tokens per second across the active requests. A comparison
needs room for 256 more tokens across the group, estimated from the
shortest remaining request budget times the number of requests. Short
groups start on shared steps. If the budget gets too short to compare
again, Lily keeps the winning mode. For longer groups it tries eight
shared steps, then one speculative turn per request targeting 12 tokens
each. It chooses turns when their measured throughput exceeds that of
shared steps by more than 3%. It checks again after about 256 more tokens
across the requests and starts a fresh comparison when the group changes.

Qwen3.5/3.6, Gemma 4, Glimmer, DeepSeek V4 Flash and Mistral 5 Nano
can use spare rows in a shared step to check predictions for several
requests together. By default Lily looks for a repeated sequence of at
least 12 tokens in each request's own history and reuses proposals left
over from speculative turns. This helps most on repetitive output.
When there are no predictions or no room, each request takes one
ordinary step. Short prompts and unrelated prose may see no gain.

Four requests can check one prediction each in an eight-row pass when
the model has enough scratch. The server times the tokens actually
delivered, including the cost of rolling back rejected guesses. If deeper
predictions fail to pay off, Lily tries one per request. If that also
loses, it returns to ordinary steps for 16 to 64 steps before retrying.
The single-request draft limit is unchanged.

* `LILY_BATCH_VERIFY=0` disables shared verification. The scheduler
  can still compare plain shared steps with speculative turns.
* `--mtp-drafts 0` disables drafting. To keep the assistant unloaded
  and allow suffix copies during overlap, set `LILY_BATCH_VERIFY=copy`
  with that flag. This works on resident DeepSeek and Nano base loads.
  `LILY_CONTEXT_COPY=0` disables suffix copies in every mode.
* When wide copies are available, Lily can draft repeated one-token edits,
  such as a rename, after seeing the same replacement twice in a copied
  span. The target model still verifies every proposal. Set
  `LILY_CONTEXT_COPY_SUBSTITUTE=0` to disable just this predictor.
* A file quoted in a tool result as a JSON string, or with line numbers,
  has other tokens than the code a model writes back. When a request that
  decodes alone starts to repeat such a line, Lily decodes that part of the
  prompt once and copies from its plain text. Set
  `LILY_CONTEXT_COPY_UNESCAPE=0` to copy exact tokens only.
* `LILY_BATCH_VERIFY=neural` is experimental. Where shared verification
  is available, it replaces the turn comparison with shared steps and
  can run the drafter separately for each request lacking predictions.
  The extra GPU work can cost more than it saves.
* `LILY_BATCH_SPEC=0` keeps overlapping requests on plain shared
  steps, disabling both shared verification and speculative turns.
  A lone request can still speculate.

Each request keeps its own sampler and cache. When a new request joins an
active generation or triggers solo-to-batch preemption, valid in-flight
drafts keyed to `(anchor_pos, anchor_token)` are preserved per request
(`join-preserves-drafts`) instead of discarded. Qwen3.5/3.6 and Glimmer
finish the current verifier step before yielding a speculative turn
and retain the next proposals and their probabilities for that request.
Stops and cancellations still take effect at individual tokens. Shared
steps, including those between prefill chunks, advance each drafter's
context and discard outdated proposals. Switching modes can change the
tokens drawn for a given seed. Check `timings.batch.max_rows` and
`batched_tokens` for shared steps. `solo_tokens` includes speculative turns.
The draft and acceptance counts include suffix copies checked in a batch,
even on a load without an assistant.

When the same requests continue together, Lily can queue one more GPU
step before reading the current draws. The scheduler pauses this overlap
for admission, cache growth, checkpoints and possible token insertions.
`lily-bench --batch-rows 4 --no-park` disables the overlap for comparison.

The older `LILY_SESSION_RR=1` rotation flag has no effect on these
shared GPU paths. Use `--max-batch 1` for serial service.

## Memory

At startup the server reports resident, scratch and paged bytes, the
effective working set, the cache budget and an estimate of a full
session. On Linux the working set uses the smaller of heap size and
the live Vulkan budget when available. The estimate includes checkpoints
when the backend supplies a session cost. Otherwise it uses bytes per
token times the context length. A cache floor or explicit cache size
does not raise the admission limit for active sessions. The server uses
the smaller of the session cache budget and the remaining working set.
A lone request can still start when the estimate exceeds that limit.

With an explicit `--memory-limit-gb`, GLM 5.3 and DeepSeek V4 measure
scratch at load and fit the largest context that leaves room for one
session, including verification, cache growth and configured checkpoints.
Startup fails if even 512 tokens do not fit. DeepSeek charges DSpark
support rings once per live session. GLM charges DFlash2 rings for both
the session and each checkpoint.

On resident Inkling 2 base loads, prompts up to 256 tokens start with
smaller local attention caches. They grow before the first wrap. A
checkpoint stores only the live part of each window and each visit's
convolution history. The startup checkpoint estimate uses the configured
maximum context, so a short conversation can cost substantially less.
See [Inkling 2 memory and timings](inkling2.md#short-sessions-and-checkpoint-costs-2026-12-19).

The session cache keeps recent conversations' state in GPU memory and
can spill the rest to disk (`--disk-cache-bytes`). All eight generation
backends support disk reuse for base text checkpoints. The new Gemma 4
and Inkling 2 formats require GGUF loads without vision or ANE. Gemma 4
also requires a load without an external drafter. Inkling 2 stores the
DFlash2 context with the session and disables reuse with DSpark. Glimmer and
Qwen4 store it in a section of its own behind the session, with a checksum and
the drafter's identity. Without a usable section the session still resumes, and
DFlash2 starts with an empty context, so fewer drafts are accepted until its
window fills again. DeepSeek
disables reuse with DSpark, and GLM with DFlash2. The server keeps
incompatible layouts separate by checkpoint, drafter and execution
settings.

`--disk-cache-daily-writes 50` lets the disk tier write at most 50 GB in any
24 hours, to limit the wear of a soldered SSD (default `0`: no limit). The
count covers all formats under `--disk-cache-dir` and survives a restart
(`write-ledger.json` there). It goes by the hour, so a write counts for 24 to
25 hours. Once the budget is used up, nothing fails: a session or durable
prefix that does not fit is not written, sessions stay in memory, and one
evicted from there is dropped, so its next prompt is prefilled again. What is
on disk already can still be read. The log says so at most once an hour.

The following KV sizes and defaults apply to Qwen3.8-Flash-Next.

| | default | otherwise |
|---|---|---|
| `--kv-cache` | `q8`: 8-bit attention K/V caches (q8_0), 14 976 bytes per token of context (Inkling 2 also defaults to `q8` on GPUs without matrix units, `17/32` of F16) | `q4`: affine 4-bit block-32 K/V caches (`q4_gs32`, 20 bytes per 32 values = `0.625 B/val`, 1.7x smaller than `q8` and 3.2x smaller than `bf16`, shared across Qwen4 and generic GraphIR full-attention models such as Qwen3.5/3.6 and wired checkpoints; rejected on Inkling 2, ignored by specialized non-`KvCache` backends such as Gemma 4, Glimmer, Mistral 5, GLM 5.3, and DeepSeek V4); `nvfp4`: block-16 E2M1 K/V caches; `nvfp4h`: `nvfp4` hardened against outliers, Qwen4 only ([K/V cache formats](architecture.md)); `bf16`: the model's precision, 27 456 bytes per token (F16 on Inkling 2) |
| `--cached-states` | `int8`: block-32 INT8 codes + BF16 scales for cached GDN recurrent-state checkpoints (~3.76x smaller than FP32; overridden by `LILY_CACHED_STATES`) | `exact`: uncompressed FP32 recurrent-state checkpoints |
| `--cache-bytes` | the remaining working set after weights and headroom, subject to the model floor and memory limit | explicit budgets must meet the model's minimum. Without a model floor, bf16 requires at least 8 GiB |
| `--max-batch` | 4 | 1 serves one request at a time |
| `--pin-weights` / `--pin-hold` | `auto` / `1m`: sets Vulkan buffer memory priority to `1.0` (`VK_EXT_pageable_device_local_memory`) and locks the server's own host mappings on fault (`mlock2`, within `RLIMIT_MEMLOCK`) while requests are active, resetting and unlocking after `--pin-hold` or under memory pressure | `always` pins whenever below the limit; `off` disables pinning (recommended on large GGUF loads where weights are read-only page-cache mappings) |
| `--repack-q8` / `--repack-q4k` | off (`LILY_REPACK_Q8=1` / `LILY_REPACK_Q4K=1`) | repacks `Q8_0` or `Q4_K` projections into `16×32` NAX tiles at load time on matrix-unit GPUs for coalesced `U32x4` loads |

q8 runs at the same speed as bf16, at a teacher-forced KL of about 2e-3 to
4e-3 against it (see [architecture.md](architecture.md), "The 8-bit K/V
cache"). Each format and each checkpoint (q4, q4-xl, a re-conversion)
keeps its own disk-tier directory, so sessions persisted under one are not
read under another. The tier holds the conversations' tokens and state, so
the directories lily creates for it are `0700` and its files `0600`. At
the start, what an earlier lily left there with a looser mode is made
private too: the directory of every format under `--disk-cache-dir`, the
entries in it and their files. Anything else in that directory is not
touched, and a directory that is a link or another account's is left as it
is (with a line in the log when it is the format's own).

On Qwen4, `LILY_KV_CACHE` overrides `--kv-cache` for the live K/V caches and
the memory reserved for them. The automatic native affine expert plan reserves
room for three prompt checkpoints and disables decode checkpoints. The startup
session estimate counts only the checkpoints the store is configured to
keep. GGUF expert planning and context fitting include decode checkpoints
when enabled. The minimum explicit cache budget for Qwen4 is the larger
of a 256-token session without snapshots and 1 MiB.

With the Qwen4 expert cache enabled (see
[low-ram-experts.md](low-ram-experts.md)) the caches default to q8 and
requests are served one at a time. Lily rejects `--kv-cache bf16` and
`--max-batch` above 1 even with explicit `--cache-bytes`. Only the automatic
native plan defaults to a fixed budget of one full `--max-seq` session.
GGUF and explicit `LILY_EXPERT_SLOTS` use the configured checkpoint policy.
While active sessions sit below peak KV or vision reservation, the
expert cache dynamically borrows idle headroom for extra expert slots and
reclaims them deterministically before KV cache growth or vision passes.

For multi-turn conversations where client re-tokenization shifts a prior
assistant reply or tool call, `--decode-checkpoint-tokens` (default `2048`,
restart-only; `0` disables) works alongside 64-token prefix-block decode
checkpoints and assistant-turn boundary analysis so follow-up turns cut back
only to the nearest matching 64-token boundary instead of re-prefilling the
whole conversation.

When `--mtp-drafts 0` is set, or when `--dflash2` supersedes the built-in
MTP head without hybrid fallback (`LILY_DFLASH2_HYBRID=0`, a memory-limited
load, or `--max-seq` within DFlash2's sliding window), Lily skips loading and
budgeting the idle MTP head weights. DFlash2 checkpoints stream-quantize
their BF16 weights on load in bounded ~4 MiB chunks rather than staging a
full BF16 copy in host RAM.

Qwen3.6 can spill sessions to disk with or without MTP. Restores recover
the attention prefix, recurrent state, draft vocabulary history and MTP
position. Changing the checkpoint, draft head, cache format or execution
layout can start a fresh cache. Qwen3.6 sessions using DFlash2 remain
in memory only.

A Qwen3.8-Flash-Next GGUF (ds4's Q2, [qwen38-q2.md](qwen38-q2.md)) pages its
n-gram table from a lily checkpoint of the model, `--ngram-checkpoint <dir>`
(`LILY_NGRAM_TABLE` when not given). A Qwen4-35B-A3B 2-file GGUF
([qwen4-35b-a3b.md](qwen4-35b-a3b.md)) automatically discovers its sibling
`*-00002-of-00002.gguf` engram file and pages it directly from disk (`BF16`,
`Q8_0`, `Q5_1` or `IQ4_NL`); `--ngram-checkpoint <file>` overrides it with
another engram GGUF (such as Unsloth's standalone `engram-BF16.gguf_file`).
Under `--memory-limit-gb` it fits its context
to the limit (weights, a full-chunk scratch and one session at its largest, with
its checkpoints), which caps `--max-seq`; it then serves one request at a time,
and the session cache, which takes what is left, keeps that session free before
each request allocates (other sessions spill to the disk tier first). The n-gram table's background preload
(`--ngram-preload`, on by default) is skipped where the machine's memory, less what
the GPU allocated, cannot hold the table and a 12 GB reserve; `--ngram-lock`
preloads regardless.

### Speculative depth

On Linux, [Mistral 5 Nano](mistral5.md) uses GPU confidence to choose
one to three native MTP proposals per step. The GPU skips the remaining
work when a proposal falls below the continuation threshold. ContextCopy
can substitute up to 15 candidates on long repeated spans in greedy or
sampled requests, depending on the verification scratch budget. The
target always uses the original BF16 vocabulary projection. Streaming the
experts disables MTP.

On Linux, fully resident Qwen4-35B-A3B GGUF with Q8_0 routed experts,
Q8 KV, compatible 16×16 matrix kernels and a wide verification window
(at least 48 GiB of GPU working set) can use up to seven neural drafts.
Native MTP starts each request at three and adjusts between one and seven
using recent acceptance and measured step times. Two consecutive misses
halve the depth. Long runs of accepted drafts let it try wider steps.
The confidence gate can shorten an individual chain before verification.
These wider defaults require the trunk to support the same calculations
at every verification width from one to eight rows.

On Linux, fully resident Qwen3.8-Flash-Next with 48 layers, affine Q4
experts (group size 64), compatible Q8 hyper-connection weights, Q8 KV
and matrix units can also use up to seven drafts. Native MTP starts at
two, grows beyond two after consecutive fully accepted chains and returns
to two when a longer step rejects a proposal. The controller judges the
chain it just verified, even if it has already requested a longer one.
This also applies when DFlash2 hands off to native MTP.

On Qwen4, if you supply a DFlash2 checkpoint and both heads fit, DFlash2 can trim
its proposals using confidence within the same ceiling, limited by its
block size. Cost-aware multi-branch Markov tree verification
(`LILY_QWEN4_TREE`, default on; `LILY_QWEN4_TREE=0` disables,
`LILY_QWEN4_TREE_BUDGET` and `LILY_QWEN4_TREE_OVERHEAD` tune pruning)
automatically falls back to linear drafting when branching does not pay off.
Past DFlash2's sliding window, low acceptance triggers a timed probe of
native MTP. Qwen4 and Glimmer sessions with DFlash2 persist to disk, and
resident Qwen4, Qwen3.5/3.6 and Glimmer loads can batch requests with it.

On Qwen4-35B-A3B, `--loop-sidecar <path>` (`LILY_LOOP_SIDECAR`;
[qwen4-35b-a3b.md](qwen4-35b-a3b.md)) loads an Adaptive-Looped-Qwen4 core
sidecar (`--loop-passes`, `--loop-adaptive`, `--loop-tau-p1`, `--loop-tau-p2`),
defaults `--mtp-drafts` to `0`, disables continuous batching, and isolates
disk-tier sessions by sidecar identity.

An explicit `--mtp-drafts` sets the neural ceiling. Use `--mtp-drafts 0` to turn
drafting off. With `LILY_ADAPTIVE_DEPTH=0`, the default remains three for
native Qwen4 GGUF and two for Flash Q4 and DFlash2. `LILY_DRAFT_GATE=0`
disables confidence trimming and keeps the Flash Q4 and DFlash2 defaults
at two. With adaptive depth disabled, Nano defaults to two as well.
Its gate and ContextCopy are independent of the adaptive depth setting.
Other models and memory-limited loads default to two when supported.

ContextCopy can propose longer verbatim matches within the verification
window: up to 15 candidates on standard verify passes, and up to 255
candidates per step via prefill-path burst verification on Qwen4 (with
immediate handoff back to DFlash2 when a verbatim streak exits). On the
seven-draft Flash Q4 path, the pending token and up to
seven proposals fit the same eight-row fused calculation. Lowering the
ceiling to two also limits copies to two on this path. This can slow long
verbatim runs. Explicit ceilings above seven can switch to a different
reduction and change greedy output.

Inkling 2 with DSpark and Mistral 5 Nano can take a plain one-row step
while keeping the drafter's context current. Adaptive depth drops to zero
when measured step times favor plain decoding under both the recent and
longer-term acceptance estimates. A plain step measures no
acceptance, so after 16 plain steps it drafts again for four steps; each
such probe that ends back at zero doubles the interval, up to 64 steps. On
a base M5 MacBook Air with Inkling 2 Mini, served steps took 32.4 ms plain,
47.5 ms with one draft and 57.7 ms with two (2026-12-14), so one draft
loses below an acceptance of about 0.47. Where an extra verify row costs
little, a plain step can win only a near-tie within the timing noise. Plain
steps need a ceiling of two drafts or more: at `--mtp-drafts 1` the depth
does not adapt.

## Thinking

Thinking is on by default. `reasoning_effort` (`none`, `low`, `medium`,
`high`, `xhigh`) sets it per request; `--thinking` and `--reasoning-effort` set
the server's default. On models whose chat template uses `('xhigh', 'high',
'low', 'off')` (Qwen4-35B-A3B), `medium` maps to `high`. A checkpoint whose vocabulary has no `</think>` (Gemma 4's
GGUFs) gets none of the thinking controls below, so no budget can end its
reasoning. A request bounded by `max_tokens` could then spend all of it
reasoning and return an empty `content`. There thinking is off by default:
`--thinking true` turns the default back on, and a request's
`enable_thinking` or `reasoning_effort` turns it on for that request. The
startup line says so (`thinking controls: unavailable ...`).

### Thinking controls

The model sometimes reasons for many thousands of tokens without closing its
`<think>` block, writes a tool call inside the block, or ends its turn there,
so an agent receives nothing but reasoning. Four controls act on the token
stream while it is drawn; for chat requests the first three are on by default:

| flag | default | request field |
|---|---|---|
| `--thinking-budget` | `low=8000,medium=8000,xhigh=16000` | `thinking_budget` |
| `--thinking-nudges` | `true` | `thinking_nudges` |
| `--tool-call-ends-thinking` | `true` | `tool_call_ends_thinking` |
| `--strict-thinking` | `false` | `strict_thinking` |

On a captured opencode turn where the model kept reasoning (56K tokens of
context, `low` effort, 30 samples each, 4-bit checkpoint), the defaults
took the runaway reasoning blocks from 16 of 30 to none and the turns that
went on to a tool call from 9 to 18. The 16 000 at `xhigh` is not measured.

- **`thinking_budget`** (a positive token count; a negative one turns a
  server default off, 0 is refused). The server's budget follows the
  canonical reasoning effort (`low`, `medium`, or `high`/`xhigh`, which is
  also the template's default; on Qwen4-35B-A3B, `medium` still uses the
  `medium` budget even though the template renders it as `high`), or one number for all, or `off`. Once the reasoning
  block holds that many of the model's tokens, it is closed at the next line
  end (after a grace window also a sentence end, after a second one
  anywhere), never inside a code fence or a tool call (it waits for them to
  end; a fence never closed means no close), with a short action-oriented
  preface and `</think>`. With a budget, an end of turn the model draws
  inside the block is replaced, once, by `</think>` alone, and the model
  goes on to its tool call or answer. `--thinking-budget-tool-turn-factor`
  scales the server's budget for a turn whose last message is a tool
  result; `--thinking-budget-grace` sets the windows (128 tokens).
- **`thinking_nudges`** (with a budget): sentences of increasingly firm
  wording inserted into the reasoning at 50, 75 and 90 % of the budget, each
  only at a line end within the grace window (otherwise skipped).
- **`tool_call_ends_thinking`** (chat requests with tools): a `<tool_call>`
  at a line start inside the reasoning block, outside a code fence
  (CommonMark's rules) and outside a tool call the block kept, ends the
  block, with `</think>` inserted in front of it. One mid-line or in a fence
  is reasoning text.
- **`strict_thinking`** (off by default; ignored when thinking is off or
  `ignore_eos` is set): even with `--thinking-budget off`, a stop token drawn
  while the reasoning block is open does not end the turn with reasoning alone;
  it is replaced once by `\n</think>\n\n` (the same seam-safe close used with
  a budget, with no GPU sampler overhead across model families), so the model
  continues to its answer or tool call.

Request fields go at the top level or in `chat_template_kwargs` (which
wins). `/v1/completions` takes only the request fields, and only for a
prompt that ends with `<think>\n`. `--thinking-budget off`,
`--thinking-nudges false`, `--tool-call-ends-thinking false`, and
`--strict-thinking true`/`false` configure the server defaults. `--thinking-texts` replaces the inserted texts with a JSON
file (`{"close": ["..."], "nudges": [{"at": 0.5, "texts": ["..."]}]}`);
texts containing special tokens are refused.

**What the client sees.** Inserted tokens are fed to the model like
generated ones, appear in the stream (the texts in `reasoning_content`) and
count as completion tokens. They are the ids the whole text encodes to, so
a next turn that sends the reasoning back reuses the session cache through
them.

**What it costs.** Inside the reasoning block, a budget makes a decode that
would pipeline its steps rest at every token (the plain loop, and batched
steps, which park nothing while such a row thinks);
`tool_call_ends_thinking` alone does so at every line start there. Measured:
nothing for a request decoding alone with drafts, about 1 % without drafts,
2 to 4 % with two to four batched requests. Module docs:
`src/thinking.rs`; the decode-loop details: [architecture.md](architecture.md).

## Self-wiring checkpoints (`lily wire`)

`lily wire` inspects an arbitrary safetensors checkpoint directory, asks a
local OpenAI-compatible model endpoint to synthesize a declarative
`ModelGraphSpec`, strictly validates 100% tensor coverage and SSA dimensions
(feeding machine-readable repair prompts back to the synthesizer for up to
`--max-rounds` rounds), runs fusion optimization (`Q/K/V`, `gate/up`), and
writes `<model-dir>/lily-graph.json`.

```sh
lily wire \
  --model-dir /path/to/mlx-checkpoint \
  --wire-url http://127.0.0.1:8000/v1/chat/completions \
  --wire-model local-model \
  --max-rounds 5
```

- Pass `LILY_WIRE_API_KEY` in the environment (or `--wire-api-key`) if the
  synthesizer endpoint requires a bearer token.
- `--out <path>` overrides the default `<model-dir>/lily-graph.json` output
  path.
- `--verify-gpu` acquires the machine-wide instance lock (`lily::instance`,
  exiting 75 if another instance is running), loads the wired graph onto the
  GPU with KV caches capped at `--verify-max-seq` (default `4096`), and runs
  a finite-logit forward smoke test.

`GraphModel` (`src/graph_ir/`) is the single, default, unified generation
engine for all 8 generation model families (`qwen36`, `gemma4`, `glimmer`,
`glm53`, `deepseek4`, `qwen4exp`, `inkling2`, and `mistral5`) plus any wired
`<model-dir>/lily-graph.json` checkpoint (`lily wire` / `--auto-wire`).
`lily`, `lily-bench`, `lily-probe`, `lily-qwen38`, and `lily-inkling2` all
load generation checkpoints through `GraphModel`, while embedding models
(`embeddinggemma2`, `mistral_embed`) remain on `EmbeddingBackend`. Stop ids
and context length are read from `config.json` with fallback to
`lily-graph.json`'s `dims` (and context capped by `dims.max_position_embeddings`
when running a generic `lily-graph.json` graph). `GraphModel` supports
vision/multimodal input (`MultimodalTower`), SSD `ExpertCache` streaming, ANE
prefill, speculative decoding (MTP, DFlash2, DSpark, SpecInfer tree,
ContextCopy, and Gemma 4 draft), continuous batching, parked decode steps, and
disk-tier session persistence. The checkpoint conformance test uses
`LILY_GRAPH_IR_DIR` when pointing at a wired directory.

To wire and immediately serve or benchmark an unknown safetensors checkpoint in
one command, pass `--auto-wire <URL>` (with optional `--auto-wire-model <NAME>`
and `--auto-wire-max-rounds <N>`, default `5`, minimum `1`; reads
`LILY_WIRE_API_KEY` if set):

```sh
lily \
  --model /path/to/mlx-checkpoint \
  --auto-wire http://127.0.0.1:8000/v1/chat/completions \
  --auto-wire-model local-model
```

Qwen4 oMLX directories containing `tiktoken.model` (without `tokenizer.json` or
`chat_template.jinja`) load directly without pre-conversion; directories lacking
both a template and ChatML tokens remain usable on raw `/v1/completions` and
refuse `/v1/chat/completions`.

## Runtime LoRA adapters (`--lora`)

Pass `--lora <DIR>` to `lily` or `lily-bench` to apply a LoRA adapter at
runtime without modifying or re-quantizing the base checkpoint.

- **Supported adapter formats:**
  - **HuggingFace PEFT:** `adapter_config.json` (`r`, `lora_alpha`, optional
    `use_rslora`, `rank_pattern`, `alpha_pattern`) + `adapter_model.safetensors`
    (or sharded `adapter_model.safetensors.index.json`), with `lora_A`
    (`[r, K]`) and `lora_B` (`[N, r]`) tensors in `BF16`, `F16`, or `F32`.
  - **MLX-LM:** `adapter_config.json` (`lora_parameters.rank`,
    `lora_parameters.scale`, or top-level `rank`/`scale`) +
    `adapters.safetensors` (or sharded `adapters.safetensors.index.json`), with
    `lora_a` (`[K, r]`) and `lora_b` (`[r, N]`) tensors transposed to Lily's
    canonical BF16 layout on load.
- **Execution and overhead:** matched projections attach an optional low-rank
  BF16 side-branch (`y += scale * (x @ A^T) @ B^T`) on top of the base linear
  output across single-token decode, speculative verify/batching, and prefill.
  When `--lora` is omitted, no LoRA buffers or dispatches are allocated or run
  (zero hot-path overhead). Passing `--lora` disables ANE prefill offload and
  isolates disk-tier session caches by adapter identity.
- **Matched projections and models:** supported across Qwen4/Qwen3.8 (GGUF and
  MLX/oMLX), Qwen3.5/Qwen3.6 and self-wired `lily-graph.json` models (GGUF and
  MLX/safetensors), and GGUF loads of Gemma 4, Muse Glimmer 1.5, GLM 5.3,
  DeepSeek V4, and Inkling 2. Targets dense attention projections (`q_proj`,
  `k_proj`, `v_proj`, `o_proj`, MLA `q_a`/`q_b`/`kv_a`/`kv_b`), GDN
  projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`,
  `out_proj`), dense MLP and MoE shared-expert projections (`gate_proj`,
  `up_proj`, `down_proj`, router `mlp.gate`, `shared_expert_gate`), and
  `lm_head`. Startup logs matched vs unmatched targets and fails if zero
  adapter tensors match the loaded model.
