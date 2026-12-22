//! The audio routes end to end on the CPU: the tiny Whisper behind real HTTP
//! with multipart uploads of speech.wav; every transcript is the one
//! transformers gives (attunellm-model's make_whisper_fixtures.py).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use attunellm_cli::server::speech::{SpeechEngine, router};
use attunellm_cli::server::{self, EngineThread, LiveEngine};
use attunellm_cli::speech::{SpeechFront, open_model};
use attunellm_cli::{Device, PrecisionChoice};
use attunellm_model::WhisperLayout;
use serde_json::Value;

fn crate_dir(parts: &[&str]) -> PathBuf {
    let mut p: PathBuf = [env!("CARGO_MANIFEST_DIR"), ".."].iter().collect();
    p.extend(parts);
    p
}

fn tiny() -> PathBuf {
    crate_dir(&["attunellm-model", "tests", "fixtures", "tiny_whisper"])
}

fn transcript() -> String {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(crate_dir(&[
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_whisper_ref.json",
        ]))
        .unwrap(),
    )
    .unwrap();
    json["transcript"].as_str().unwrap().to_string()
}

/// A running server; stops when dropped.
struct Running {
    port: u16,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.stop.take().unwrap().send(());
        self.thread.take().unwrap().join().unwrap();
    }
}

fn start() -> Running {
    let engine = EngineThread::start(|| {
        let layout = WhisperLayout {
            page_size: 16,
            max_batch: 4,
            max_tokens: 64,
            max_media: 2,
        };
        let (model, description) = open_model(&tiny(), Device::Cpu, PrecisionChoice::Auto, layout)
            .map_err(|e| e.to_string())?;
        Ok(Box::new(SpeechEngine { model, description }) as Box<dyn LiveEngine>)
    })
    .unwrap();
    let front = Arc::new(SpeechFront::open(&tiny()).unwrap());
    let routes = router("tiny-whisper".to_string(), front, &engine);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let thread = std::thread::spawn(move || {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            server::run(listener, routes, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
        });
        engine.stop();
    });
    Running {
        port,
        stop: Some(stop),
        thread: Some(thread),
    }
}

const BOUNDARY: &str = "attunellm-test-boundary";

/// A multipart form: (name, file name if a file, bytes).
fn form(parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, file, bytes) in parts {
        write!(
            body,
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\""
        )
        .unwrap();
        if let Some(f) = file {
            write!(body, "; filename=\"{f}\"\r\nContent-Type: audio/wav").unwrap();
        }
        body.extend_from_slice(b"\r\n\r\n");
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    write!(body, "--{BOUNDARY}--\r\n").unwrap();
    body
}

/// One HTTP/1.1 request; returns the status and the body.
fn http(port: u16, method: &str, path: &str, content_type: &str, body: &[u8]) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {content_type}\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .unwrap();
    s.write_all(body).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let raw = String::from_utf8(raw).unwrap();
    let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (status, rest.to_string())
}

fn upload(port: u16, path: &str, parts: &[(&str, Option<&str>, &[u8])]) -> (u16, String) {
    http(
        port,
        "POST",
        path,
        &format!("multipart/form-data; boundary={BOUNDARY}"),
        &form(parts),
    )
}

fn wav() -> Vec<u8> {
    std::fs::read(crate_dir(&[
        "attunellm-audio",
        "tests",
        "fixtures",
        "speech.wav",
    ]))
    .unwrap()
}

#[test]
fn a_file_is_transcribed_as_transformers_does() {
    let s = start();
    let audio = wav();
    let (status, body) = upload(
        s.port,
        "/v1/audio/transcriptions",
        &[
            ("model", None, b"tiny-whisper"),
            ("file", Some("speech.wav"), &audio),
        ],
    );
    assert_eq!(status, 200, "{body}");
    let json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["text"], transcript());
    // As plain text, and with the details.
    let (status, body) = upload(
        s.port,
        "/v1/audio/transcriptions",
        &[
            ("file", Some("speech.wav"), &audio),
            ("response_format", None, b"text"),
        ],
    );
    assert_eq!((status, body), (200, transcript()));
    let (_, body) = upload(
        s.port,
        "/v1/audio/transcriptions",
        &[
            ("file", Some("speech.wav"), &audio),
            ("response_format", None, b"verbose_json"),
            ("language", None, b"en"),
        ],
    );
    let json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["duration"], 2.5);
    assert_eq!(json["task"], "transcribe");
    assert_eq!(json["text"], transcript());
}

#[test]
fn requests_at_the_same_time_each_get_their_own_transcript() {
    let s = start();
    let port = s.port;
    let threads: Vec<_> = (0..3)
        .map(|_| {
            std::thread::spawn(move || {
                upload(
                    port,
                    "/v1/audio/transcriptions",
                    &[("file", Some("speech.wav"), &wav())],
                )
            })
        })
        .collect();
    for t in threads {
        let (status, body) = t.join().unwrap();
        assert_eq!(status, 200, "{body}");
        let json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(json["text"], transcript());
    }
}

#[test]
fn bad_requests_are_refused() {
    let s = start();
    let audio = wav();
    let path = "/v1/audio/transcriptions";
    let (status, _) = upload(s.port, path, &[("model", None, b"tiny-whisper")]);
    assert_eq!(status, 400);
    let (status, body) = upload(
        s.port,
        path,
        &[("file", Some("x.wav"), &audio), ("language", None, b"fr")],
    );
    assert_eq!(status, 400, "{body}");
    let (status, _) = upload(s.port, path, &[("file", Some("x.wav"), b"not audio")]);
    assert_eq!(status, 400);
    let (status, _) = upload(
        s.port,
        path,
        &[
            ("file", Some("x.wav"), &audio),
            ("response_format", None, b"srt"),
        ],
    );
    assert_eq!(status, 400);
    // The tiny model has no translate task.
    let (status, _) = upload(
        s.port,
        "/v1/audio/translations",
        &[("file", Some("x.wav"), &audio)],
    );
    assert_eq!(status, 400);
    let (status, body) = http(s.port, "GET", "/v1/models", "application/json", b"");
    assert_eq!(status, 200);
    assert!(body.contains("tiny-whisper"));
}
