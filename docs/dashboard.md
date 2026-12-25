# Dashboard

A small web dashboard served by lily itself at `/`: what the server is doing
now, what it did over the last 7 days, host load and memory pressure, cache
tiers, and the settings that can change without a restart. The implementation
lives in `src/serve/dashboard.rs` (routes), `src/serve/dashboard/`
(`contract.rs`, `history.rs`, `settings.rs`), `src/serve/recorder.rs` (SQLite
history), `src/serve/machine.rs` (machine sensor hook), and `dashboard/`
(Vue 3 + Vite + TypeScript UI embedded from `dashboard/dist`).

## 1. Goals and non-goals

Goals:

- Answer, at first look: **is it up and busy**, and **what is the machine
  paying** (CPU load, memory pressure, swap, process RSS).
- Throughput overall and per session (cache entry), over 15 min, 1 h, 24 h,
  and 7 d, averaged and max.
- Cache usage by tier.
- Show every setting; edit the runtime ones, persisted across restarts.

Non-goals:

- Access from other devices. Loopback only, always (§ 3.2).
- Authentication. The guard in § 3.2 is against cross-site writes from a
  browser, not against local processes.
- Editing restart-only settings (`--max-seq`, `--kv-cache`, `--max-batch`,
  ...). They are shown read-only.
- Actions on the engine (evict a session, unload now, drop the disk tier).
- A log tail.

## 2. Hard rules

1. **Numbers only.** Nothing stored or served by the dashboard contains prompt
   text, generated text, token ids, image data, or tool arguments. Request
   rows hold counts, durations, and rates.
2. **The dashboard never wakes the engine.** No dashboard route loads the
   model, wakes the GPU, takes an activity assertion (`src/activity.rs`),
   counts as an arrival, or resets the idle-unload timer or the pin hold.
   Everything it shows comes from state the server already keeps or from the
   recorder (§ 4).
3. **Never on the engine thread's critical path.** The engine hands finished
   request numbers to the recorder through a bounded channel with `try_send`;
   a full channel drops the row and counts the drop (shown on the page). No
   SQLite call, no machine sampling, and no JSON rendering runs on the engine
   thread.
4. **A broken probe never breaks serving.** SQLite unavailable, a missing
   sensor source, or a corrupt database: the dashboard shows the gap and the
   server serves on.

## 3. Server

### 3.1 Routes

All on lily's existing listener (`--bind`, default `127.0.0.1:8000`).

| Method | Path | What |
|---|---|---|
| GET | `/` | The Vue app's `index.html` |
| GET | `/assets/*` | The app's hashed JS, CSS, fonts (immutable cache headers) |
| GET | `/v1/lily/status` | Now: lifecycle state, queue, batch occupancy, sessions per tier, machine sample, recorder health |
| GET | `/v1/lily/history?range=15m\|1h\|24h\|7d` | Rolled-up time series (§ 5) |
| GET | `/v1/lily/sessions` | Cache entries: tier, tokens, last used, durable, lineage id, throughput summary |
| GET | `/v1/lily/sessions/{lineage}/history?range=...` | One entry's throughput series |
| GET | `/v1/lily/requests?limit=` | Recent request rows (numbers only) |
| GET | `/v1/lily/settings` | Every setting: value, source (flag, default, database), editable, constraints |
| PATCH | `/v1/lily/settings` | Change runtime settings (§ 7) |
| DELETE | `/v1/lily/settings/{name}` | Reset one setting to its flag or default value |
| GET | `/v1/lily/settings/log` | Change history |

The response shapes are defined once in `dashboard/src/api/types.ts`: that
file is the contract the server implements (§ 3.4).

Existing routes (`/health`, `/v1/models`, `/v1/timings`, `/v1/completions`,
`/v1/chat/completions`, `/v1/embeddings`) stay as they are. An unknown GET or
HEAD serves `index.html`, so client-side routes survive a reload, only when it
is a browser navigation: a path with no extension, not under `/api/` or
`/v1/`, with an `Accept` that names `text/html`. Every other unknown path
(e.g., `/models`, `/api/tags`, `/version`, `/metrics`, or missing assets) gets
the server's 404 JSON error and does not count as the page being open.

### 3.2 Loopback only, and the write guard

- Every `/`, `/assets/*`, and `/v1/lily/*` request checks the **peer address**
  and refuses anything not loopback with 403, whatever `--bind` says, and
  checks that `Host` matches `127.0.0.1`, `localhost`, or `[::1]` with lily's
  port (or no port when listening on 80). Framing is forbidden.
- Writes (`PATCH`, `DELETE`) also require `Content-Type: application/json`
  (charset parameters pass) and, when an `Origin` header is present, an origin
  equal to lily's own (`http://127.0.0.1:<port>` or `http://localhost:<port>`).
  Anything else is 403.

### 3.3 Serving the app

The built `dashboard/dist/` is committed and embedded with `include_bytes!`
through a generated manifest (path, content type, bytes), so `cargo build`
never needs Node. `src/serve/http.rs` serves static responses with
`Content-Type` and `Cache-Control` (`no-cache` for `index.html`, `immutable`
for hashed assets).

### 3.4 Contract rules

`dashboard/src/api/types.ts` holds every shape; these rules hold across it:

- `snake_case` fields; timestamps in unix ms; bytes, ms, tok/s, ratios in
  `0..1`.
- A value lily does not have is `null`, never `0` or an absent field: a rate
  of zero tokens, a missing machine sample, or a tier that is off (disk budget
  0, expert cache outside small-machine mode).
- Lists come wrapped (`{sessions: [...]}`).
- History is the complete grid from `now - range` to `now` at `step_s`,
  oldest first; buckets with no data are `null` (counts `0`). Steps: `15m` and
  `1h` at 60 s, `24h` at 900 s, `7d` at 3 600 s.
- `recorder.state` is `off` (`--stats-db off`), `opening`, `open`, or
  `failed` (`error` explains why); history routes answer 503 unless `open`.
- Memory pressure uses `normal`, `warning`, `critical`, or `null`; a history
  bucket carries the worst pressure seen in it.
- Machine power is `{cpu_w, gpu_w, ane_w, sys_w, rest_w, lily}` or `null`,
  with `machine.sampler` reporting `ok`, `off`, or `failed` (§ 6).
- Durations in settings are flag text parsed by `parse_duration_secs`, plus
  `value_s`.
- `PATCH /v1/lily/settings` applies all listed settings atomically and returns
  `{updated: [...]}`; `DELETE` returns `{setting}`. Errors return
  `{"error": {"message", "setting"?}}` with 404 (unknown setting), 409
  (restart-only), 400 (invalid value), 403 (write guard), 413 (body > 64 KiB),
  503 (no open database or write timed out before taking effect), 504 (outcome
  unknown), or 500. Setting the value already in effect is a no-op omitted
  from `updated`.
- **API-only fields:** the server populates `live.active_sessions`,
  `machine.power.ane_w`, `recorder.db_bytes`, `recorder.oldest`, history
  `queue_ms_p50`/`queue_ms_max`/`sessions_max`, and setting `value_s`; they
  stay part of the contract and its fixture tests (`LILY_UPDATE_FIXTURES=1`).

## 4. Recorder and database

A **recorder thread** (`src/serve/recorder.rs`) owns the SQLite database
(`rusqlite` with `bundled` SQLite, WAL mode). It receives:

- one `RequestRow` per finished request from the engine (`try_send` over a
  1 024-row bounded channel, § 2.3),
- optional machine sensor samples when a sensor source is active (§ 6),
- host load / memory / pressure samples (every 10 s active, every 60 s while
  unloaded and quiet) and cache-tier snapshots (once a minute) taken directly
  from shared counters without involving the engine.

Location: `--stats-db <path>` (absolute path, no `~` expansion) or
`--stats-db off`. Default: `$XDG_STATE_HOME/lily/lily.sqlite`
(`~/.local/state/lily/lily.sqlite`). Created directories are `0700`; database
and WAL files are `0600`.

Operational guarantees:

- HTTP handlers open a separate read-only connection per request with a 250 ms
  busy timeout; nothing holds a lock the engine takes.
- The recorder thread opens the database asynchronously with retry backoff
  (1 s, 2 s, 5 s, then every 30 s) so startup never blocks on SQLite.
- Schema version lives in `PRAGMA user_version` (currently schema 3;
  forward-only migrations). A corrupt file is renamed to
  `<path>.corrupt-<unix seconds>` (alongside `-wal` and `-shm`) and replaced;
  a newer schema is never touched and puts the recorder in `failed`.
- Failed batches retry once, then drop and increment `recorder.dropped_rows`.
- Hourly pruning drops data older than `7 d + 1 h` (preserving the oldest 7d
  bucket whole), followed by `incremental_vacuum` and
  `wal_checkpoint(TRUNCATE)`. `settings` rows are never pruned; `settings_log`
  is pruned at 7 days.
- On shutdown, `Recorder::finish` flushes pending rows and checkpoints the WAL
  within a 2 s cap.

### 4.1 Tables

| Table | Rows | Kept |
|---|---|---|
| `requests` | one per finished request: time, lineage id, prompt/cached/prefill/generated tokens, prefill/decode ms and rates, drafted/accepted, queue ms, batch size, cancelled, pinned, forced thinking close | 7 d |
| `minute` | one per minute: per-series sum, count, max, busy ms (§ 5) | 7 d |
| `minute_session` | one per minute and lineage id active in it: tokens, busy ms, max rate | 7 d |
| `machine` | one per minute: load, memory pressure, swap (min/mean/max), plus optional power/GPU/temperature columns and coverage ms (§ 6) | 7 d |
| `tiers` | one per minute: bytes and entries per cache tier | 7 d |
| `settings` | one per overridden setting: name, JSON value, changed at | until reset |
| `settings_log` | every change: time, name, old, new, source (`dashboard`, `startup`) | 7 d |

### 4.2 Session identity (lineage id)

Every resident session gets a monotonic `u64` **lineage id** on creation,
persisted into disk-tier metadata (`src/serve/disk.rs`, `src/serve/session.rs`,
`#[serde(default)]` for backwards compatibility) and restored when the session
returns from disk. Forks get a fresh lineage id; durable prefix entries keep
their own. Once the database opens, the lineage counter advances above the
maximum id stored in `requests` and on disk.

## 5. Metrics

Throughput, per series (decode, prefill, combined):

- **Average over an interval** = tokens in the interval / **busy** time in the
  interval (union of overlapping request intervals so concurrent batched
  requests measure aggregate throughput rather than wall idleness).
- **Max over an interval** = best 1-minute bucket in the range (avoids noisy
  single-request spikes).
- Prefill rates count computed tokens only (`cached_tokens` do not inflate
  them). Per-session series filter by lineage id.

Additional series: requests per minute, speculative acceptance ratio, cache
hit %, queue ms (`p50`, `max`), concurrent sessions (`max`), and batch
occupancy.

Cache tiers reported (bytes used / budget, entries):

- GPU-resident sessions (`--cache-bytes`, `--max-sessions`)
- disk tier, split durable vs evicted (`DiskStore::used_bytes`, `durable_len`)
- expert cache (`ExpertCacheStats`: slots, hit rate) when active
- n-gram table residency (page-cache share)
- weight residency pin state (`--pin-weights`, held until)

Machine metrics: CPU load, memory pressure (`stats::pressure_level`), swap
used, lily's resident memory (`stats::task_memory`), and optional power / GPU
activity / frequency / temperatures when a sensor source is present (§ 6).

Ranges in the UI: `15m`, `1h`, `24h`, `7d` (§ 3.4). Live status polls every
2 s only while the tab is visible (`dashboard/src/lib/poller.ts`); history,
sessions, and requests poll every 60 s and on range changes.

## 6. Machine sampling

`src/serve/machine.rs` defines the `Source` trait for sampling per-rail power
(`cpu_w`, `gpu_w`, `ane_w`, `sys_w`, `rest_w`, and estimated per-process
`lily` CPU+GPU watts via `src/gpu_stats.rs`), GPU activity, GPU frequency, and
CPU/GPU temperatures on a dedicated background thread (`--machine-stats
on|off`).

On Aurora Linux, `LinuxSensors` currently returns unavailable because no
unprivileged kernel interface exposes all required per-rail power and GPU
activity/frequency counters together:

- With `--machine-stats on` (default), the sampler thread logs the reason
  once, sets `machine.sampler = "failed"`, and exits cleanly. Power, GPU
  activity/frequency, and temperature fields stay `null` in `/v1/lily/status`
  and in history buckets.
- With `--machine-stats off`, no sampler thread starts (`machine.sampler =
  "off"`).
- Host CPU load, RAM, swap, process RSS, and memory pressure are read directly
  by `src/stats.rs` from `/proc` and do not depend on the sampler.
- The schema-3 `machine` table retains the power/temperature/coverage columns
  (`power_covered_ms`, `sys_covered_ms`, `lily_w_mean`, `lily_covered_ms`) so
  adding a Linux sensor backend later requires no database migration.

**Idle wake-up budget** (see also [server.md](server.md#machine-power-gpu-and-temperatures)):

| state | recorder (`lily-recorder`) |
|---|---|
| engine unloaded, no page within 10 s | every 60 s, and hourly to prune |
| engine loaded and idle, no page | every 10 s |
| page open (dashboard request within 10 s) | every 10 s |
| request running, load, reload, recovery | every 10 s |

## 7. Settings

### 7.1 Runtime-editable

Seventeen settings apply without a restart (see [server.md](server.md#runtime-settings)
for full descriptions and limits):

| Setting | Flag | Applies |
|---|---|---|
| sampling defaults | `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` | next request |
| thinking controls | `--reasoning-effort`, `--thinking-budget`, `--thinking-budget-tool-turn-factor`, `--thinking-budget-grace`, `--thinking-nudges`, `--tool-call-ends-thinking`, `--strict-thinking` | next request |
| durable prefix threshold | `--durable-min-tokens` | next request |
| idle unload | `--idle-unload` | timer re-armed immediately from last request |
| pin hold | `--pin-hold` | hold re-armed immediately (shorter hold releases now) |
| disk cache TTL | `--disk-cache-ttl` | next expiry pass |

`--queue` and `--decode-checkpoint-tokens` remain restart-only, along with all
model/memory/hardware flags.

### 7.2 Mechanism

Consumers read from a shared `RuntimeSettings` snapshot (`src/serve/runtime.rs`)
at request admission so in-flight requests are never mutated. Validation
reuses the CLI flag parsers and limits (durations <= 365 days, thinking
budgets and grace <= 1 048 576 tokens, tool-turn factor in `(0, 100]`).

### 7.3 Persistence

Startup precedence: database override > CLI flag > built-in default. Once the
recorder opens `--stats-db`, stored overrides are applied over CLI flags and
logged (`settings: from the database, over the command line: ...`). Writes
persist to SQLite before taking effect; with `--stats-db off`, runtime
settings are read-only and mutations answer 503.

## 8. Frontend

- Vue 3 + Vite + TypeScript in `dashboard/` (Node version pinned in
  `.tool-versions`).
- `dashboard/dist/` is committed; run `npm test`, `npm run typecheck`,
  `npm run build`, and `npm run check:dist` inside `dashboard/` after editing
  `dashboard/src/`.
- Hand-written SVG charts (no charting library) and vendored `@fontsource`
  fonts (Shippori Mincho, IBM Plex Sans; OFL licenses in
  `dashboard/dist/assets/licenses.txt`) so the UI works completely offline.
- Light/dark theme toggle and paper texture preference stored in
  `localStorage`.
- Views: Overview, Sessions, Requests, Engine (schematic flow), Settings.
- `npm run dev:mock` runs the UI against deterministic mock data in
  `dashboard/src/mock/`.
