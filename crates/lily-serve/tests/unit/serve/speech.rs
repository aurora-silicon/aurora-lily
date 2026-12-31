//! Exercise real loopback sockets, admission, audio decoding and wire
//! framing. Only the GPU call is replaced, with synthetic words and deltas.

use super::*;
use lily::nemotron_transcribe::align::{Segment, SpeechLmWord};
use std::io::{Read, Write};

fn model() -> Model {
    Model {
        filename: "test.gguf".into(),
        ctc: Some(Ctc { name: "test-ctc".into(), subsampling: 8, upsampling: 2 }),
    }
}

fn wav() -> Vec<u8> {
    let mut bytes = b"RIFF".to_vec();
    bytes.extend(3236u32.to_le_bytes());
    bytes.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    bytes.extend(16000u32.to_le_bytes());
    bytes.extend(32000u32.to_le_bytes());
    bytes.extend(b"\x02\0\x10\0data");
    bytes.extend(3200u32.to_le_bytes());
    bytes.resize(3244, 0x80);
    bytes
}

const MULTIPART: &str = "multipart/form-data; boundary=\"edge\"";

fn multipart(fields: &[(&str, &str)], file: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in fields {
        write!(body,"--edge\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").unwrap();
    }
    body.extend(b"--edge\r\nContent-Disposition: form-data; filename=\"a; name=f.wav\"; name=\"file\"\r\nContent-Type: audio/wav\r\n\r\n");
    body.extend(file);
    body.extend(b"\r\n--edge--\r\n");
    body
}

fn request() -> Value {
    json!({"model":"salm","messages":[{"role":"user","content":[
        {"type":"input_audio","input_audio":{"data":lily::base64::encode_base64(&wav()),"format":"wav"}},
        {"type":"text","text":"  Listen.  "}
    ]}]})
}

fn fixture() -> SpeechResult {
    SpeechResult {
        text: "Hello!".into(),
        duration_s: 0.1,
        finish_reason: "stop".into(),
        words: vec![SpeechLmWord {
            word: "Hello!".into(),
            display: "".into(),
            joins_previous: false,
            word_index: 0,
            start: 0.01,
            end: 0.09,
            speaker: 0,
            speaker_slot: Some(2),
            speaker_confidence: 0.8,
        }],
        segments: vec![Segment { start: 0.0007, end: 0.09, speaker: 2 }],
        usage: policy::Usage {
            prompt_tokens: 40,
            completion_tokens: 2,
            audio_tokens: Some(4),
        },
        ..Default::default()
    }
}

#[test]
fn unavailable_alignment_preserves_text_and_missing_count() {
    let mut result = fixture();
    result.text = "Hello world".into();
    result.words.clear();
    result.unaligned_words = 2;
    let options = SpeechOptions { timestamps: true, ..Default::default() };
    let output = response::Output::Audio(response::Format::Verbose);
    let Reply::Body(_, text) = output.finish(&options, result).unwrap() else {
        panic!("expected a transcript");
    };
    let body: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(body["text"], "Hello world");
    assert_eq!(body["unaligned_words"], 2);
    assert_eq!(body["words"], serde_json::json!([]));
}

#[test]
fn partial_alignment_keeps_decoded_speakers_and_only_the_aligned_words() {
    let mut result = fixture();
    result.text = "<spk:0> Hello! <spk:1> Yes .".into();
    result.unaligned_words = 1;
    let options =
        SpeechOptions { timestamps: true, diarize: true, ..Default::default() };
    let output = response::Output::Audio(response::Format::Verbose);
    for format in [response::Format::Srt, response::Format::Vtt] {
        let caption = response::Output::Audio(format);
        let Reply::Body(_, text) = caption.finish(&options, result.clone()).unwrap()
        else {
            panic!()
        };
        assert!(text.contains("Hello! Yes."), "{text}");
        assert_eq!(text.matches("-->").count(), 1);
    }
    let Reply::Body(_, text) = output.finish(&options, result).unwrap() else {
        panic!("expected a transcript");
    };
    let body: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(body["text"], "Hello! Yes.");
    assert_eq!(body["unaligned_words"], 1);
    assert_eq!(body["words"].as_array().unwrap().len(), 1);
    assert_eq!(body["words"][0]["word"], "Hello!");
    assert_eq!(body["words"][0]["speaker"], 1);
}

fn exchange(
    method: &str,
    path: &str,
    headers: &str,
    body: &[u8],
    key: Option<&str>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let (jobs, rx) = mpsc::sync_channel(1);
    let front = Front {
        address,
        key: key.map(|k| ApiKey::new(k.to_owned())),
        model: Arc::new(model()),
        jobs,
        bodies: admission::BodyBudget::new(1 << 20),
    };
    let handler = std::thread::spawn(move || {
        handle(&front, listener.accept().unwrap().0);
        assert_eq!(front.bodies.used(), 0);
    });
    let worker = std::thread::spawn(move || {
        for job in rx {
            let flag = job.cancelled.clone();
            execute(
                job,
                &model(),
                &|| flag.load(Ordering::Relaxed),
                |samples, opts, on_text| {
                    assert_eq!(samples.len(), 1600);
                    if opts.prompt.language.as_deref() == Some("empty") {
                        return Ok(SpeechResult::default());
                    }
                    if opts.prompt.language.as_deref() == Some("early") {
                        anyhow::bail!("private backend detail");
                    }
                    on_text("Hel")?;
                    if opts.prompt.language.as_deref() == Some("late") {
                        anyhow::bail!("private backend detail");
                    }
                    on_text("lo")?;
                    let mut result = fixture();
                    if opts.prompt.language.as_deref() == Some("partial") {
                        result.text.push_str(" Yes.");
                        result.unaligned_words = 1;
                        result.finish_reason = "length".into();
                    }
                    Ok(result)
                },
            );
        }
    });
    let mut stream = TcpStream::connect(address).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut wire =
        format!("{method} {path} HTTP/1.1\r\nHost: {address}\r\n{headers}\r\n")
            .into_bytes();
    if !headers.contains("Content-Length:") {
        write!(wire, "Content-Length: {}\r\n", body.len()).unwrap();
    }
    wire.extend(b"\r\n");
    wire.extend(body);
    stream.write_all(&wire).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    drop(stream);
    handler.join().unwrap();
    worker.join().unwrap();
    response
}

fn post(path: &str, media: &str, body: &[u8]) -> String {
    exchange("POST", path, &format!("Content-Type: {media}"), body, None)
}

fn json_body(response: &str, status: u16) -> Value {
    assert!(response.starts_with(&format!("HTTP/1.1 {status} ")), "{response}");
    serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn chat_reply(req: &Value) -> String {
    post("/v1/chat/completions", JSON, req.to_string().as_bytes())
}

fn events(response: &str) -> Vec<Value> {
    let (headers, mut rest) = response.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("HTTP/1.1 200"));
    assert!(headers.contains("Content-Type: text/event-stream"));
    let mut events = Vec::new();
    loop {
        let (size, body) = rest.split_once("\r\n").unwrap();
        let size = usize::from_str_radix(size, 16).unwrap();
        let (event, tail) = body.split_at(size);
        rest = tail.strip_prefix("\r\n").unwrap();
        if event == "data: [DONE]\n\n" {
            assert_eq!(rest, "0\r\n\r\n");
            return events;
        }
        let data = event.strip_prefix("data: ").unwrap().strip_suffix("\n\n").unwrap();
        events.push(serde_json::from_str(data).unwrap());
    }
}

#[test]
fn cancelled_and_unsupported_jobs_never_reach_the_decoder() {
    let model = Model { filename: "decoder.gguf".into(), ctc: None };
    assert_eq!(model.inventory()["data"].as_array().unwrap().len(), 2);
    for cancelled in [true, false] {
        let (events, rx) = mpsc::sync_channel(2);
        let mut req = request();
        req["word_timestamps"] = json!(true);
        let job = Job {
            route: Route::Chat,
            boundary: String::new(),
            body: req.to_string().into_bytes(),
            held: admission::BodyBudget::new(1 << 20).hold(),
            cancelled: Arc::new(AtomicBool::new(cancelled)),
            events,
        };
        let flag = job.cancelled.clone();
        execute(job, &model, &|| flag.load(Ordering::Relaxed), |_, _, _| {
            panic!("should not decode")
        });
        if cancelled {
            assert!(rx.recv().is_err());
        } else {
            assert!(matches!(
                rx.recv(),
                Ok(Event::Finish(Err(Error {
                    status: 422,
                    code: Some("timestamp_unavailable"),
                    ..
                })))
            ));
        }
    }
}

#[test]
fn deltas_are_published_before_recognition_finishes() {
    let (events, rx) = mpsc::sync_channel(4);
    let mut req = request();
    req["stream"] = json!(true);
    let job = Job {
        route: Route::Chat,
        boundary: String::new(),
        body: req.to_string().into_bytes(),
        held: admission::BodyBudget::new(1 << 20).hold(),
        cancelled: Arc::new(AtomicBool::new(false)),
        events,
    };
    execute(job, &model(), &|| false, |_, _, on_text| {
        on_text("Hel")?;
        assert!(
            matches!(rx.try_recv(), Ok(Event::Delta(role)) if role.contains("assistant"))
        );
        assert!(
            matches!(rx.try_recv(), Ok(Event::Delta(text)) if text.contains("Hel"))
        );
        Ok(fixture())
    });
    assert!(matches!(rx.recv(), Ok(Event::Finish(Ok(Reply::Stream(_))))));
}

#[test]
fn queued_uploads_count_until_parsed_but_not_while_waiting_for_a_reply() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let upload = multipart(&[], &wav());
    let (jobs, rx) = mpsc::sync_channel(1);
    let front = Arc::new(Front {
        address,
        key: None,
        model: Arc::new(model()),
        jobs,
        bodies: admission::BodyBudget::new(upload.len() + 1),
    });
    let send = |bytes: &[u8], length: usize| {
        let mut client = TcpStream::connect(address).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        write!(client, "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {address}\r\nContent-Type: {MULTIPART}\r\nContent-Length: {length}\r\n\r\n").unwrap();
        client.write_all(bytes).unwrap();
        if bytes.len() < length {
            client.shutdown(std::net::Shutdown::Write).unwrap();
        }
        let front = front.clone();
        let server = listener.accept().unwrap().0;
        (client, std::thread::spawn(move || handle(&front, server)))
    };
    let read = |(mut client, handler): (TcpStream, std::thread::JoinHandle<()>),
                status| {
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        handler.join().unwrap();
        json_body(&response, status)
    };
    read(send(&upload[..100], upload.len()), 400);
    assert_eq!(front.bodies.used(), 0);

    let first = send(&upload, upload.len());
    let next = || rx.recv_timeout(Duration::from_secs(5)).unwrap();
    // Receive and requeue to synchronize without polling or sleeps.
    front.jobs.try_send(next()).unwrap();
    assert_eq!(front.bodies.used(), upload.len());
    read(send(&upload, upload.len()), 503);
    read(send(b"x", 1), 429);
    assert_eq!(front.bodies.used(), upload.len());

    let mut second = None;
    execute(next(), &model(), &|| false, |_, _, _| {
        assert_eq!(front.bodies.used(), 0);
        let pending = send(&upload, upload.len());
        second = Some((pending, next()));
        Ok(fixture())
    });
    read(first, 200);
    let (pending, job) = second.unwrap();
    let polls = std::cell::Cell::new(0);
    execute(
        job,
        &model(),
        &|| {
            polls.set(polls.get() + 1);
            polls.get() >= 3
        },
        |_, _, _| panic!("cancelled during audio decoding"),
    );
    read(pending, 499);
    assert_eq!(front.bodies.used(), 0);
}

#[test]
fn multipart_bounds_and_binary_delimiters() {
    assert_eq!(form::boundary(MULTIPART).unwrap(), "edge");
    for b in ["".into(), "a".repeat(71), "bad\n".into()] {
        assert!(
            form::boundary(&format!("multipart/form-data; boundary=\"{b}\"")).is_err()
        );
    }
    let mut audio = wav();
    audio[44..54].copy_from_slice(b"\r\n--edgeXX");
    let mut good = multipart(&[], &audio);
    let parse = |bytes: &[u8]| {
        form::parse(bytes, "edge", Route::Transcribe, &model(), &|| false)
    };
    assert_eq!(parse(&good).unwrap().samples.len(), 1600);
    good.truncate(good.len() - 5);
    assert!(parse(&good).is_err());
    let mut duplicate = multipart(&[], &audio);
    duplicate.truncate(duplicate.len() - 10);
    duplicate.extend(multipart(&[], &audio));
    assert!(parse(&duplicate).is_err());
    for bytes in [
        multipart(&[("a", &"x".repeat(TEXT_LIMIT + 1))], &audio),
        multipart(&[("a", "b"); 65], &audio),
        multipart(&[(&"x".repeat(8192), "b")], &audio),
        b"--edge--\r\n".to_vec(),
    ] {
        assert!(parse(&bytes).is_err());
    }
}

#[test]
fn form_options_and_invalid_combinations() {
    let parse = |fields: &[(&str, &str)], route| {
        form::parse(&multipart(fields, &wav()), "edge", route, &model(), &|| false)
    };
    let input = parse(
        &[
            ("response_format", "verbose_json"),
            ("diarization", "YES"),
            ("max_speaker_count", "2"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "segment"),
            ("language", "auto"),
        ],
        Route::Transcribe,
    )
    .unwrap();
    assert!(input.options.diarize && input.options.timestamps);
    assert_eq!(input.options.prompt.language, None);
    for fields in [
        vec![("diarization", "true")],
        vec![("language", "it"), ("language", "en")],
        vec![("response_format", "json"), ("response_format", "text")],
        vec![("diarization", "never")],
        vec![("response_format", "invalid")],
        vec![("timestamp_granularities", "word")],
        vec![("prompt", "hint")],
        vec![("speech_contexts", "{}")],
        vec![
            ("diarization", "on"),
            ("response_format", "verbose_json"),
            ("max_speaker_count", "0"),
        ],
    ] {
        assert!(parse(&fields, Route::Transcribe).is_err());
    }
    assert!(parse(&[("mode", "x")], Route::Diarize).is_err());
    assert!(parse(&[("target_language", "zzzz")], Route::Translate).is_err());
    assert!(parse(&[("response_format", "srt")], Route::Translate).is_err());
}

#[test]
fn multipart_routes_and_formats() {
    let upload = |route: &str, fields: &[(&str, &str)]| {
        post(route, MULTIPART, &multipart(fields, &wav()))
    };
    let asr = "/v1/audio/transcriptions";
    assert_eq!(json_body(&upload(asr, &[]), 200), json!({"text":"Hello!"}));
    let verbose = json_body(
        &upload(
            asr,
            &[
                ("response_format", "verbose_json"),
                ("diarization", "on"),
                ("language", "it"),
            ],
        ),
        200,
    );
    assert_eq!(verbose["language"], "it");
    assert_eq!(verbose["words"][0]["speaker"], 1);
    assert_eq!(verbose["words"][0]["start"], 0.01);
    let text = upload(asr, &[("response_format", "text")]);
    assert!(text.ends_with("\r\n\r\nHello!\n"));
    let vtt = upload(asr, &[("response_format", "vtt")]);
    assert!(vtt.contains("text/vtt") && vtt.contains("WEBVTT\n\n00:00:00.010 -->"));
    assert!(upload(asr, &[("response_format", "srt")]).contains("1\n00:00:00,010 -->"));
    let translation = json_body(
        &upload(
            "/v1/audio/translations",
            &[
                ("response_format", "verbose_json"),
                ("target_language", "it"),
                ("model", "speech-translation"),
            ],
        ),
        200,
    );
    assert_eq!(
        translation,
        json!({"task":"translate","duration":0.1,"language":"it","text":"Hello!"})
    );
    for path in ["/v1/audio/diarizations", "/v1/diarizations"] {
        let diar = json_body(&upload(path, &[("mode", "offline")]), 200);
        assert_eq!(diar, json!({"segments":[{"start":0.001,"end":0.09,"speaker":3}]}));
    }
    let error = json_body(&upload(asr, &[("model", "unknown")]), 404);
    assert_eq!(error["error"]["code"], "unknown_model");
    assert_eq!(
        json_body(&post(asr, MULTIPART, &multipart(&[], b"bad")), 422)["error"]["type"],
        "invalid_request_error"
    );
}

#[test]
fn guards_and_limits_precede_upload() {
    let headers = "Content-Type: multipart/form-data; boundary=edge\r\nExpect: 100-continue\r\nContent-Length: 10000";
    for (extra, key, code) in [
        ("", Some("secret"), 401),
        ("\r\nAuthorization: Bearer wrong", Some("secret"), 401),
        (
            "\r\nAuthorization: Bearer secret\r\nauthorization: Bearer wrong",
            Some("secret"),
            400,
        ),
        ("\r\nhost: example.com", None, 400),
        ("\r\nOrigin: https://example.com", None, 403),
    ] {
        let res = exchange(
            "POST",
            "/v1/audio/transcriptions",
            &format!("{headers}{extra}"),
            &[],
            key,
        );
        json_body(&res, code);
        assert!(!res.contains("100 Continue"));
    }
    let authorized = exchange(
        "POST",
        "/v1/audio/transcriptions",
        &format!(
            "Content-Type: {MULTIPART}\r\nAuthorization: Bearer secret\r\nExpect: 100-continue"
        ),
        &multipart(&[], &wav()),
        Some("secret"),
    );
    let final_response =
        authorized.strip_prefix("HTTP/1.1 100 Continue\r\n\r\n").unwrap();
    assert_eq!(json_body(final_response, 200)["text"], "Hello!");
    let models = exchange(
        "GET",
        "/v1/models",
        "Authorization: Bearer secret",
        &[],
        Some("secret"),
    );
    assert_eq!(json_body(&models, 200)["data"][0]["word_timestamps"], true);
    json_body(
        &exchange("GET", "/health", "Content-Length: 0", &[], Some("secret")),
        200,
    );
    json_body(
        &exchange(
            "POST",
            "/v1/chat/completions",
            "Content-Length: 268435457",
            &[],
            None,
        ),
        413,
    );
    json_body(
        &exchange(
            "POST",
            "/v1/audio/transcriptions",
            "Content-Length: 536870913",
            &[],
            None,
        ),
        413,
    );
    json_body(&post("/v1/chat/completions", "text/plain", b"{}"), 415);
    json_body(&post("/v1/audio/translations", JSON, b"{}"), 415);
    let get = exchange("GET", "/v1/chat/completions", "Content-Length: 0", &[], None);
    assert!(get.starts_with("HTTP/1.1 405") && get.contains("Allow: POST"));
}

#[test]
fn chat_strict_json_audio_and_options() {
    let parse =
        |req: &Value| chat::parse(req.to_string().as_bytes(), &model(), &|| false);
    let mut valid = request();
    valid["temperature"] = json!(0.25);
    valid["seed"] = json!(42);
    let opts = parse(&valid).unwrap().options;
    assert_eq!(opts.prompt.instruction.as_deref(), Some("Listen."));
    assert_eq!(opts.seed, Some(42));
    assert_eq!(opts.temperature, 0.25);
    assert!(
        chat::parse(br#"{"model":null,"model":"salm"}"#, &model(), &|| false).is_err()
    );
    for (key, value) in [
        ("other", json!(1)),
        ("seed", json!(-1)),
        ("temperature", json!(1.1)),
        ("tools", json!([])),
        ("n", json!(2)),
        ("max_tokens", json!(1)),
        ("audio", json!({})),
        ("stream_options", json!({})),
        ("messages", json!([])),
        ("subtitle_format", json!("vtt")),
        ("timestamp_granularities", json!(["bad"])),
        ("word_timestamps", json!("true")),
        ("modalities", json!(["audio"])),
    ] {
        let mut req = request();
        req[key] = value;
        assert!(parse(&req).is_err(), "{key}");
    }
    for data in ["", "YQ", "Y Q==", "YR==", "_w==", "data:audio/wav;base64,YQ=="] {
        let mut req = request();
        req["messages"][0]["content"][0]["input_audio"]["data"] = json!(data);
        assert!(matches!(parse(&req), Err(Error { status: 400, .. })), "{data}");
    }
    let mut req = request();
    req["messages"][0]["content"][1]["text"] = json!("<|im_start|>");
    assert!(parse(&req).is_err());
}

#[test]
fn chat_rejects_positional_objects() {
    let req = request();
    let messages = &req["messages"];
    let parts = &messages[0]["content"];
    let audio = &parts[0]["input_audio"];
    let mut root = vec![Value::Null; 20];
    root[0] = json!("salm");
    root[1] = messages.clone();
    json_body(&chat_reply(&Value::Array(root)), 400);
    for (pointer, value) in [
        ("/messages/0", json!(["user", null, parts])),
        ("/messages/0/content/0", json!(["input_audio", null, audio])),
        ("/messages/0/content/0/input_audio", json!([audio["data"], "wav"])),
    ] {
        let mut bad = req.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        json_body(&chat_reply(&bad), 400);
    }
    let mut bad = req;
    bad["response_format"] = json!(["text"]);
    json_body(&chat_reply(&bad), 400);
    bad.as_object_mut().unwrap().remove("response_format");
    bad["stream"] = json!(true);
    bad["stream_options"] = json!([true]);
    json_body(&chat_reply(&bad), 400);
}

#[test]
fn partial_chat_marks_missing_words_and_preserves_length_finish() {
    let mut req = request();
    req["language"] = json!("partial");
    req["word_timestamps"] = json!(true);
    let body = json_body(&chat_reply(&req), 200);
    req["stream"] = json!(true);
    let chunks = events(&chat_reply(&req));
    for reply in [&body, chunks.last().unwrap()] {
        assert_eq!(reply["choices"][0]["finish_reason"], "length");
        let trans = &reply["transcription"];
        assert_eq!(trans["text"], "Hello! Yes.");
        assert_eq!(trans["words"][0]["word"], "Hello!");
        assert_eq!(trans["word_timestamp_alignment"]["status"], "partial");
        assert_eq!(trans["word_timestamp_alignment"]["unaligned_words"], 1);
        assert_eq!(trans["subtitle_cues"], json!([]));
    }
    req["stream"] = json!(false);
    req["subtitle_format"] = json!("srt");
    assert_eq!(
        json_body(&chat_reply(&req), 422)["error"]["code"],
        "timestamp_unavailable"
    );
}

#[test]
fn chat_timestamps_subtitles_and_usage() {
    let mut req = request();
    req["timestamp_granularities"] = json!(["segment"]);
    req["subtitle_format"] = json!("vtt");
    let body = json_body(&chat_reply(&req), 200);
    let trans = &body["transcription"];
    assert_eq!(trans["text"], body["choices"][0]["message"]["content"]);
    assert_eq!(trans["words"][0]["speaker"], "spk:0");
    assert_eq!(trans["speaker_word_timestamps"]["spk:0"], trans["words"]);
    assert_eq!(trans["diarization_timestamps"][0]["speaker"], 2);
    assert_eq!(trans["word_timestamp_alignment"]["status"], "aligned");
    assert_eq!(trans["word_timestamp_alignment"]["model"], "test-ctc");
    assert_eq!(trans["word_timestamp_alignment"]["frame_stride_seconds"], 0.025);
    assert!(trans["subtitles"]["text"].as_str().unwrap().starts_with("WEBVTT"));
    assert_eq!(body["usage"]["prompt_tokens_details"]["audio_tokens"], 4);
    req["language"] = json!("empty");
    assert_eq!(
        json_body(&chat_reply(&req), 422)["error"]["code"],
        "timestamp_unavailable"
    );
    req["stream"] = json!(true);
    assert_eq!(json_body(&chat_reply(&req), 400)["error"]["param"], "subtitle_format");
}

#[test]
fn chat_stream_order_tail_and_errors() {
    let mut req = request();
    req["stream"] = json!(true);
    req["stream_options"] = json!({"include_usage":true});
    let chunks = events(&chat_reply(&req));
    assert_eq!(chunks.len(), 6);
    assert!(chunks.iter().all(|c| c["id"] == chunks[0]["id"]));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let content: String = chunks[1..4]
        .iter()
        .map(|c| c["choices"][0]["delta"]["content"].as_str().unwrap())
        .collect();
    assert_eq!(content, "Hello!");
    assert_eq!(chunks[4]["choices"][0]["finish_reason"], "stop");
    assert_eq!(chunks[4]["transcription"]["text"], content);
    assert_eq!(chunks[5]["choices"], json!([]));
    assert_eq!(chunks[5]["usage"]["total_tokens"], 42);
    req["language"] = json!("early");
    let early = chat_reply(&req);
    assert!(!early.contains("private backend"));
    assert_eq!(json_body(&early, 503)["error"]["code"], "engine_error");
    req["language"] = json!("late");
    let late = events(&chat_reply(&req));
    assert_eq!(late.last().unwrap()["error"]["code"], "engine_error");
    req["language"] = json!("empty");
    let silence = events(&chat_reply(&req));
    assert_eq!(silence[1]["transcription"]["text"], "");
}
