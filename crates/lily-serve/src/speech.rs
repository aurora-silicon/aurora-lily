//! Dedicated SALM HTTP mode (docs/speech-server.md). Only the engine thread
//! expands uploads into PCM. A queue of compressed files must not become a
//! queue of hour-long float buffers, nor can a slow reader stall the GPU.

mod chat;
mod form;
mod response;

use crate::{ApiGate, ApiKey, admission, embedding, http};
use anyhow::{Context, Result, ensure};
use lily::nemotron_transcribe::{
    audio, policy,
    salm::{SpeechEngine, SpeechOptions, SpeechResult},
};
use serde_json::{Value, json};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, SyncSender, TrySendError},
};
use std::time::{Duration, Instant};

const JSON: &str = "application/json";
const UPLOAD_LIMIT: usize = 512 << 20;
const CHAT_LIMIT: usize = 256 << 20;
const TEXT_LIMIT: usize = 256 << 10;
const NO_STORE: (&str, &str) = ("Cache-Control", "no-store");

#[derive(Debug)]
struct Error {
    status: u16,
    message: String,
    param: Option<&'static str>,
    code: Option<&'static str>,
}

impl Error {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self { status, message: message.into(), param: None, code: None }
    }

    fn bad(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }

    fn field(param: &'static str, message: impl Into<String>) -> Self {
        Self { param: Some(param), ..Self::bad(message) }
    }

    fn backend() -> Self {
        Self::new(503, "backend request failed")
    }

    fn json(&self, chat: bool) -> Value {
        let kind = match self.status {
            429 => "rate_limit_error",
            500.. => "server_error",
            _ => "invalid_request_error",
        };
        let code = self.code.or_else(|| {
            chat.then_some(match self.status {
                413 => "payload_too_large",
                415 => "unsupported_media_type",
                429 => "overloaded",
                503 => "engine_error",
                _ => "invalid_request",
            })
        });
        json!({"error":{"message":self.message, "type":kind, "param":self.param, "code":code}})
    }
}

impl From<policy::PolicyError> for Error {
    fn from(error: policy::PolicyError) -> Self {
        Self { param: error.param, ..Self::bad(error.message) }
    }
}

type ApiResult<T> = Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    Transcribe,
    Translate,
    Diarize,
    Chat,
}

struct Model {
    filename: String,
    ctc: Option<Ctc>,
}

/// The public recognizer returns words, not the CTC grid. Retain the
/// encoder's metadata once at startup for the chat alignment descriptor.
struct Ctc {
    name: String,
    subsampling: usize,
    upsampling: usize,
}

impl Ctc {
    fn read(path: &Path) -> Result<Self> {
        let header = lily::gguf::Gguf::open(path)?;
        let name = match header.str("ctc.model_name") {
            Ok(name) if !name.is_empty() => name.to_owned(),
            _ => lily::nemotron_transcribe::align::default_model_name(
                header.u64("ctc.vocab_size")? as usize,
            ),
        };
        let subsampling =
            header.u64("pee.asr.subsampling_factor").unwrap_or(8) as usize;
        let upsampling = header.u64("ctc.upsampling_factor").unwrap_or(1) as usize;
        ensure!(subsampling > 0 && upsampling > 0, "invalid CTC grid");
        Ok(Self { name, subsampling, upsampling })
    }

    fn frames(&self, samples: usize) -> usize {
        use lily::nemotron_transcribe::mel::MelFrontend;
        MelFrontend::frames_for(samples).div_ceil(self.subsampling) * self.upsampling
    }
}

impl Model {
    fn check(&self, requested: &str, route: Route) -> ApiResult<()> {
        // The original id is echoed on every streamed token. Do not let
        // a long run of leading dots turn that into an unbounded response.
        if requested.len() > 1024 {
            return Err(Error::field("model", "model identifier is too long"));
        }
        let id = requested.trim_start_matches('.');
        if (requested.is_empty() && route != Route::Chat)
            || id == "salm"
            || id == self.filename.trim_start_matches('.')
            || (route == Route::Translate && id == "speech-translation")
            || (route == Route::Diarize && id == "diarization")
        {
            return Ok(());
        }
        Err(Error {
            status: 404,
            code: Some("unknown_model"),
            ..Error::field("model", "requested model is not available")
        })
    }

    fn inventory(&self) -> Value {
        let mut data = vec![json!({"id":"salm","object":"model","owned_by":"local",
            "capability":"transcription","streaming":false,"word_timestamps":self.ctc.is_some(),
            "speaker_diarization":self.ctc.is_some(),"source_language_required":false,"device":"vulkan"})];
        for capability in ["diarization", "speech-translation"] {
            if capability != "diarization" || self.ctc.is_some() {
                data.push(json!({"id":capability,"object":"model","owned_by":"local",
                    "capability":capability,"device":"vulkan"}));
            }
        }
        json!({"object":"list","data":data})
    }
}

struct Front {
    address: SocketAddr,
    key: Option<ApiKey>,
    model: Arc<Model>,
    bodies: admission::BodyBudget,
    jobs: SyncSender<Job>,
}

struct Job {
    route: Route,
    boundary: String,
    body: Vec<u8>,
    held: admission::BodyHeld,
    cancelled: Arc<AtomicBool>,
    events: SyncSender<Event>,
}

enum Event {
    Delta(String),
    Finish(ApiResult<Reply>),
}

enum Reply {
    Body(&'static str, String),
    Stream(Vec<String>),
}

impl Reply {
    fn json(value: Value) -> Self {
        Self::Body(JSON, value.to_string())
    }
}

/// As in the text server, acquire the instance lock before binding and
/// keep all model work on one thread. Never advertise readiness before load.
pub fn run(
    decoder: &Path,
    encoder: &Path,
    bind: &str,
    context: usize,
    queue: usize,
    key: Option<ApiKey>,
) -> Result<()> {
    let address = bind.to_socket_addrs()?.next().context("missing bind address")?;
    crate::check_bind_auth(address, key.as_ref().map(ApiKey::as_str))?;
    ensure!(context > 0, "--max-seq must be positive");
    lily::instance::acquire()?;
    let signals = crate::signal::Signals::block()?;
    let listener = TcpListener::bind(address)?;
    let address = listener.local_addr()?;
    let stop = Arc::new(AtomicBool::new(false));
    let stopping = stop.clone();
    signals.spawn_handler(move |_| {
        if stopping.swap(true, Ordering::AcqRel) {
            std::process::exit(130);
        }
        let _ = TcpStream::connect_timeout(
            &crate::loopback_of(address),
            Duration::from_secs(1),
        );
    })?;
    let mut engine = SpeechEngine::load(decoder, encoder, context)?;
    let model = Arc::new(Model {
        filename: decoder
            .file_name()
            .context("missing decoder filename")?
            .to_string_lossy()
            .into_owned(),
        ctc: engine.has_timestamps().then(|| Ctc::read(encoder)).transpose()?,
    });
    let (jobs, rx) = mpsc::sync_channel(queue);
    let front = Arc::new(Front {
        address,
        key,
        model: model.clone(),
        jobs,
        bodies: admission::BodyBudget::new(2 * UPLOAD_LIMIT),
    });
    let closing = stop.clone();
    let accept = std::thread::Builder::new().name("lily-speech-http".into()).spawn(
        move || {
            let mut log = admission::RefusalLog::default();
            embedding::listen(
                listener,
                queue,
                front,
                || closing.load(Ordering::Acquire),
                |stream| crate::busy(stream, &mut log),
                handle,
            )
        },
    )?;
    eprintln!("listening on http://{address} (Nemotron Transcribe)");
    // A client still uploading owns a sender; never wait for all of
    // them to close before starting the bounded shutdown drain.
    while !stop.load(Ordering::Acquire) {
        let job = match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(job) => job,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let cancelled = job.cancelled.clone();
        let diarize = job.route == Route::Diarize;
        let cancelled =
            || cancelled.load(Ordering::Relaxed) || stop.load(Ordering::Acquire);
        execute(job, &model, &cancelled, |samples, options, callback| {
            if diarize {
                engine.diarize_cancellable(samples, &cancelled)
            } else {
                engine.recognize_cancellable(samples, options, callback, &cancelled)
            }
        });
    }
    drop(rx);
    let connections =
        accept.join().map_err(|_| anyhow::anyhow!("speech listener failed"))?;
    let deadline = Instant::now() + crate::SHUTDOWN_DRAIN;
    while connections.load(Ordering::Acquire) > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

fn reject(stream: TcpStream, error: Error, chat: bool) {
    let body = error.json(chat).to_string();
    let length = body.len().to_string();
    let _ = http::respond_unread(
        stream,
        error.status,
        JSON,
        &[NO_STORE, ("Content-Length", &length)],
        body.as_bytes(),
    );
}

fn handle(front: &Front, stream: TcpStream) {
    let (mut req, body) =
        match http::read_head_within(&stream, UPLOAD_LIMIT, http::Deadlines::default())
        {
            Ok(pair) => pair,
            Err(e) => {
                return reject(
                    stream,
                    Error::new(
                        crate::unread_status(&e),
                        if e.is::<http::BodyTooLarge>() {
                            "request body exceeds the upload limit"
                        } else {
                            "invalid HTTP request"
                        },
                    ),
                    false,
                );
            }
        };
    let path = req.path.split('?').next().unwrap_or_default();
    let chat = path == "/v1/chat/completions";
    for name in [
        "Host",
        "Origin",
        "Authorization",
        "Content-Type",
        "Content-Length",
        "Transfer-Encoding",
    ] {
        if req.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case(name)).count() > 1
        {
            return reject(stream, Error::bad("duplicate HTTP header"), chat);
        }
    }
    let gate = ApiGate {
        loopback_listener: front.address.ip().to_canonical().is_loopback(),
        local: stream.local_addr().ok(),
        port: front.address.port(),
        peer: stream.peer_addr().ok(),
        api_key: front.key.as_ref().map(ApiKey::as_str),
    };
    if let Err((status, why)) = crate::guard_request(
        &req,
        if matches!(path, "/ready" | "/version") { "/health" } else { path },
        &gate,
        false,
    ) {
        return reject(stream, Error::new(status, why), chat);
    }
    let route = match path {
        "/health" if req.method == "GET" => {
            return crate::send_json(
                stream,
                200,
                &json!({"status":"ok","version":env!("CARGO_PKG_VERSION")}),
            );
        }
        "/version" if req.method == "GET" => {
            return crate::send_json(
                stream,
                200,
                &json!({"version":env!("CARGO_PKG_VERSION")}),
            );
        }
        "/ready" if req.method == "GET" => {
            let mut capabilities = vec!["transcription", "speech-translation"];
            if front.model.ctc.is_some() {
                capabilities.push("diarization");
            }
            return crate::send_json(
                stream,
                200,
                &json!({"ready":true,"device":"vulkan","capabilities":capabilities}),
            );
        }
        "/v1/models" if req.method == "GET" => {
            return crate::send_json(stream, 200, &front.model.inventory());
        }
        "/v1/audio/transcriptions" => Route::Transcribe,
        "/v1/audio/translations" => Route::Translate,
        "/v1/audio/diarizations" | "/v1/diarizations" => Route::Diarize,
        "/v1/chat/completions" => Route::Chat,
        _ => return reject(stream, Error::new(404, "API route not found"), chat),
    };
    if req.method != "POST" {
        let _ = http::respond_unread(
            stream,
            405,
            JSON,
            &[("Allow", "POST"), ("Content-Length", "0")],
            &[],
        );
        return;
    }
    let limit = if chat { CHAT_LIMIT } else { UPLOAD_LIMIT };
    if body.len() > limit {
        return reject(
            stream,
            Error::new(
                413,
                format!("request body exceeds the {limit}-byte upload limit"),
            ),
            chat,
        );
    }
    let media = req.header("Content-Type").unwrap_or_default();
    let boundary = if chat {
        if crate::dashboard::write_guard(Some(media), None, gate.port).is_err() {
            return reject(
                stream,
                Error::new(415, "Content-Type must be application/json"),
                true,
            );
        }
        String::new()
    } else {
        match form::boundary(media) {
            Ok(b) => b,
            Err(e) => return reject(stream, e, false),
        }
    };
    // Move the reservation with the bytes: queued uploads count against
    // the budget, but inference and slow response readers do not.
    let held = match admission::read_body(&front.bodies, &mut req, body) {
        Ok(held) => held,
        Err((status, _, message)) => {
            return reject(stream, Error::new(status, message), chat);
        }
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    let watched = http::Watched::new(stream, cancelled.clone());
    let (events, rx) = mpsc::sync_channel(256);
    let job = Job { route, boundary, body: req.body, held, cancelled, events };
    let result = match front.jobs.try_send(job) {
        Ok(()) => relay(watched, rx, chat),
        Err(TrySendError::Full(_)) => {
            failure(watched, Error::new(429, "SALM: queue is full"), chat)
        }
        Err(TrySendError::Disconnected(_)) => failure(watched, Error::backend(), chat),
    };
    // Watched signals cancellation on write failures.
    let _ = result;
}

fn failure(watched: http::Watched, error: Error, chat: bool) -> Result<()> {
    watched.respond_with(
        error.status,
        JSON,
        error.json(chat).to_string().as_bytes(),
        &[NO_STORE],
    )
}

fn relay(watched: http::Watched, rx: Receiver<Event>, chat: bool) -> Result<()> {
    let mut socket = Some(watched);
    let mut sse = None;
    loop {
        let event = rx.recv().unwrap_or_else(|_| Event::Finish(Err(Error::backend())));
        let (chunks, done) = match event {
            Event::Delta(chunk) => (vec![chunk], false),
            Event::Finish(Ok(Reply::Stream(chunks))) => (chunks, true),
            Event::Finish(Ok(Reply::Body(media, body))) => {
                return socket
                    .take()
                    .context("unexpected body after SSE")?
                    .respond_with(200, media, body.as_bytes(), &[NO_STORE]);
            }
            Event::Finish(Err(error)) => match socket.take() {
                Some(watched) => return failure(watched, error, chat),
                None => (vec![error.json(chat).to_string()], true),
            },
        };
        if let Some(watched) = socket.take() {
            sse =
                Some(http::ChunkedResponse::start(watched, 200, "text/event-stream")?);
        }
        let mut stream = sse.take().context("missing event stream")?;
        for chunk in chunks {
            stream.write_chunk(format!("data: {chunk}\n\n").as_bytes())?;
        }
        if done {
            stream.write_chunk(b"data: [DONE]\n\n")?;
            return stream.finish();
        }
        sse = Some(stream);
    }
}

struct Input {
    options: SpeechOptions,
    samples: Vec<f32>,
    output: response::Output,
}

fn decode(data: &[u8], cancelled: &dyn Fn() -> bool) -> ApiResult<Vec<f32>> {
    audio::load_audio_cancellable(data, cancelled)
        .map(|audio| audio.samples)
        .map_err(|e| Error::new(e.status, e.message))
}

fn execute(
    job: Job,
    model: &Model,
    cancelled: &dyn Fn() -> bool,
    recognize: impl FnOnce(
        &[f32],
        &SpeechOptions,
        &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<SpeechResult>,
) {
    if cancelled() {
        return;
    }
    let result = (|| {
        let parsed = if job.route == Route::Chat {
            chat::parse(&job.body, model, cancelled)
        } else {
            form::parse(&job.body, &job.boundary, job.route, model, cancelled)
        };
        drop(job.body);
        drop(job.held);
        let Input { options, samples, mut output } = parsed?;
        if options.timestamps && model.ctc.is_none() {
            return Err(if job.route == Route::Chat {
                Error {
                    code: Some("timestamp_unavailable"),
                    ..Error::new(422, "word timestamps are unavailable")
                }
            } else {
                Error::bad(
                    "SALM word timestamps and diarization need the CTC timestamp head, which this encoder file does not carry",
                )
            });
        }
        if cancelled() {
            return Err(Error::backend());
        }
        let result = recognize(&samples, &options, &mut |part| {
            ensure!(!cancelled(), "speech request cancelled");
            output.delta(part, &job.events)
        })
        .map_err(|e| {
            if let Some(policy) = e.downcast_ref::<policy::PolicyError>() {
                Error { param: policy.param, ..Error::bad(&policy.message) }
            } else {
                Error::backend()
            }
        })?;
        output.finish(&options, result)
    })();
    let _ = job.events.try_send(Event::Finish(result));
}

#[cfg(test)]
#[path = "../tests/unit/serve/speech.rs"]
mod tests;
