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
the chat routes. The rest of this section is about the chat models, which
ignore `--mmproj`.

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
  when the client has taken nothing for 120 s while bytes wait for it.
  These limits are per server, not per client: all clients share them, and
  one that keeps its connections open to their limits leaves fewer for the
  others.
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
path; default `~/Library/Application Support/lily/lily.sqlite`, no `~`
expansion): one row of numbers per finished request (counts, durations,
rates, never text or tokens), per-minute rollups, machine load and the cache
tiers, all kept 7 days and an hour. A directory lily creates for it is
`0700`, the database and its WAL files `0600`. A recorder thread of its own
opens and writes it, so the start never waits on SQLite: an open that fails
is retried (1 s, 2 s, 5 s, then every 30 s) while `/v1/lily/status` says
`recorder.state: "opening"` with the error. The engine only offers each row
to a bounded channel; a full one drops the row (counted as
`recorder.dropped_rows`, as are rows of a batch that failed twice). A file
that is not a database or is corrupt is renamed to
`<path>.corrupt-<unix seconds>` and a fresh one started; a database written
by a newer lily is left untouched and the history stays off
(`state: "failed"`). On shutdown the recorder gets up to 2 s to write what
it holds and checkpoint the WAL. `--stats-db off` records nothing: the
history routes answer 503 and the per-session figures cover the last 1 024
requests. The design is [dashboard.md](dashboard.md).

### Machine power, GPU and temperatures

`--machine-stats on|off` (default `on`, restart-only, listed read-only in the
Settings view) runs a sampler thread of its own, at the utility quality of
service, over the `macmon` crate (IOReport and the SMC, no root): system, CPU,
GPU and ANE power, the GPU's activity and frequency and the CPU and GPU
temperatures. The thread creates the sampler (about 0.7 s), never while the
server starts, and takes a reading 2 s after the previous one while a request
is running or a dashboard request came in within the last 10 s, 30 s after it
otherwise, so the history has idle samples too. lily does the waiting itself
(`macmon` is asked for no window after the first, so it measures exactly the
time since its last call): the wait is cut short when the page opens (a
dashboard request after the page was closed) and when the engine starts work
(a request taken on, a reload, a recovery after a GPU fault), and ends at once
at shutdown, so a page opened or a request arriving in the middle of an idle
wait gets a fresh reading immediately. Nothing polls in between: the engine
pays a fence and a relaxed load per request, and a lock and a notify only when
it finds the sampler in an idle wait.

**Idle wake-ups.** How often lily's own threads wake, by state (the engine's
own idle timers, the pin's hold and the disk tier's write-ahead, are not the
dashboard's and are unchanged):

| state | sampler (`lily-machine`) | recorder (`lily-recorder`) |
|---|---|---|
| engine unloaded, no page within 10 s | every 30 s | every 60 s (and at the hour, to prune) |
| engine loaded and idle, no page | every 30 s | every 10 s |
| page open (a dashboard request within 10 s) | every 2 s | every 10 s |
| a request running, a load, a reload, a recovery | every 2 s | every 10 s |
| `--machine-stats off` | no thread | as above, the sampler's column never short |
| `--stats-db off` | as above | no thread |

The recorder's 60 s cadence holds while the engine is unloaded after a load
with no request open, no dashboard request came within 10 s and the sampler is
not at its 2 s cadence. It blocks on its channel until the next sample is
due, so a request's row and a settings change still arrive at once, and a row
that finds lily busy again brings the next sample forward; the minute rows
aggregate whatever samples a minute got, so the history stays complete. A page
or a request that starts during the recorder's 60 s wait is sampled at its
end, at most a minute late (the sampler's power readings are not delayed).

`/v1/lily/status` shows the latest reading as `machine.power`, `gpu_active`,
`gpu_freq_mhz` and `temp_c` while it is younger than three waits (6 s, or 90 s
after an idle one) and `null` otherwise. `machine.power.sys_w` is `null` when
the SMC does not report the system's power: macmon then gives 0, or exactly
the sum of the parts (it never reports less, so a sum means the SMC read below
them). The parts are still shown. `machine.sampler` is `ok` (the thread
runs; the figures can be `null` until the first fresh reading), `off`
(`--machine-stats off`: no thread) or `failed` (it could not start, or stopped
after repeated errors).

`machine.power.lily` is lily's own share of that power, **an estimate**:
`{ w, cpu_w, gpu_w }` in watts, `w` being the sum. `cpu_w` is the change of
lily's CPU energy over the reading's window (the kernel's per-process account,
`proc_pid_rusage` `ri_energy_nj`, both core clusters), `gpu_w` the reading's
GPU power times lily's GPU busy time (its command buffers' spans from Metal's
commit feedback) over the GPU's active time in the window, at most all of it.
The ANE, DRAM and the rest of the SoC are not attributed, so `w` stays below
what lily costs the machine, by a lot while decoding (DRAM). It is `null`
when it cannot be told for a reading (a counter call failed, a counter went
back, a value out of range); the rest of the reading is shown regardless.
The dashboard labels it "lily CPU+GPU (est.)"; dashboard.md § 6 has the
method and its limits.

`machine.power.rest_w` is the system power the parts do not account for:
`sys_w` minus CPU, GPU and ANE (never below 0, `null` with `sys_w`). It is
memory, fabric, display, storage, board and conversion losses, measured only
as a whole. While lily decoded on 2026-10-15 (macOS 26.6) it was about half
the system's power, the memory side about 40 W of it; macOS 27 gives no split
of it, so it is attributed to no one (dashboard.md § 6).

A reading that fails, is not finite, or is out of range (a power or the system
power above 1 000 W, a frequency above 10 000 MHz, a temperature outside
-20 to 150 °C) is skipped and counted, and one good reading resets the count;
the first skip and every 100th are logged. Five failures in a row, a panic, or
a sampler that cannot be created (IOReport refuses where a sandbox blocks it)
log `machine: <what> failed: <cause>; the dashboard shows no power, ...` once;
the sampler is then `failed`, its thread ends and the figures stay `null`;
nothing else is affected, and a restart tries again. A Rust panic in the
sampler is caught; a crash inside `macmon`'s FFI (a NULL CoreFoundation object
dereferenced) would end the whole process, which a subprocess probe would
prevent (a `TODO(dashboard)` in `src/serve/machine.rs`; the owner's decision).
CPU load, memory, swap and pressure are lily's own probes and do not depend on
the sampler.

The recorder keeps each window in the `machine` table, spread over the
minutes it overlaps: per minute the system power's least, time-weighted mean
and most, the GPU's power, activity and frequency, the hottest temperatures,
`power_covered_ms` (the milliseconds of the minute the windows covered, never
more than 60 000) and `sys_covered_ms` (of those, the ones that had a system
power). The history's power series are those means weighted by the covered
time, and the summary's **energy is the sum over minutes of mean system power
times the time that had a system power**: a minute the sampler did not cover (it
was off or failed, lily was not running, a stall) or that had no system power
adds nothing and is never filled in, so `summary.energy_wh` is what the machine
used while it was being measured, not an extrapolation over the range, and
`power_avg_w` is the mean over the same time. Both are `null` while no minute
has a system power. lily's own estimated power is kept the same way, one
series with a coverage of its own (`lily_w_mean`, `lily_covered_ms`): the
buckets' `lily_power_w` and the summary's `lily_energy_wh`, `null` where no
reading had a figure. The database is at schema 3 (`power_covered_ms`,
`sys_covered_ms` and the temperature columns are added to a v1 database, the
two lily columns to a v1 or v2 one, when it is opened). A lily from before
schema 3 refuses a v3 database as newer and runs with history off (the file
untouched): rolling the service back to such a binary stops the history until
a schema-3 lily runs again.

### Runtime settings

Seventeen settings change without a restart, from the dashboard's Settings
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
admission budgets newcomers by the store's, and the expert cache's plan
turns checkpoints off whatever the flag says) stay restart-only.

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
requests wait in the queue (`--queue`), with HTTP 503 when it fills.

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
DFlash2 context with the session and disables reuse with DSpark. DeepSeek
disables reuse with DSpark, and GLM with DFlash2. The server keeps
incompatible layouts separate by checkpoint, drafter and execution
settings.

The following KV sizes and defaults apply to Qwen3.8-Flash-Next.

| | default | otherwise |
|---|---|---|
| `--kv-cache` | `q8`: 8-bit attention K/V caches (q8_0), 18 304 bytes per token of context (Inkling 2 also defaults to `q8` on GPUs without matrix units, `17/32` of F16) | `q4`: affine 4-bit block-32 K/V caches (`q4_gs32`, 20 bytes per 32 values = `0.625 B/val`, 1.7x smaller than `q8` and 3.2x smaller than `bf16`, shared across Qwen4 and generic GraphIR full-attention models such as Qwen3.5/3.6 and wired checkpoints; rejected on Inkling 2, ignored by specialized non-`KvCache` backends such as Gemma 4, Glimmer, Mistral 5, GLM 5.3, and DeepSeek V4); `nvfp4`: block-16 E2M1 K/V caches; `bf16`: the model's precision, 30 784 bytes per token (F16 on Inkling 2) |
| `--cache-bytes` | what the working set leaves after the weights and 8 GiB of headroom, at least 5 GiB with q8 (8 GiB with bf16, about the same context) | any size with q8; with bf16 at least 8 GiB, or the server refuses to start |
| `--max-batch` | 4 | 1 serves one request at a time |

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

With the Qwen4 expert cache enabled (see
[low-ram-experts.md](low-ram-experts.md)) the caches are q8 and requests
are served one at a time: `--kv-cache bf16` or `--max-batch` above 1
refuses to start there. Its default budget is the one full `--max-seq`
session the plan reserved (2.7 GB at 131 072 tokens), not the floor
above. While active sessions sit below peak KV or vision reservation, the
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
native MTP. DFlash2 disables disk persistence, while resident Qwen4,
Qwen3.5/3.6 and Glimmer loads can still batch requests with it.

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
