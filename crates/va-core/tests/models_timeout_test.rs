//! Models-fetch timeout end-to-end (ADR-073): a slow Router must
//! fail the historical 900 ms default, answer under a raised
//! timeout from the environment or an explicit override, and a
//! malformed override must refuse before any call.
//!
//! This file is its own test binary with exactly one test function,
//! run sequentially through every phase — the isolation strategy
//! for the process-environment mutation, same as
//! `va-harness/tests/router_endpoint_test.rs`. The pure precedence
//! and validation rules are unit-tested in
//! `va_core::router_client` without touching the environment.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use va_core::router_client::{
    fetch_v1_models_detailed_default, resolve_models_timeout_ms, DEFAULT_MODELS_TIMEOUT_MS,
};

const GUARDED_VARS: [&str; 6] = [
    "VIBE_ROUTER_URL",
    "VIBE_ROUTER_HOST",
    "VIBE_ROUTER_PORT",
    "VIBE_ROUTER_PATH",
    "VIBE_ROUTER_CHAT_PATH",
    "VIBE_ROUTER_MODELS_TIMEOUT_MS",
];

/// Save the guarded variables, clear them, and restore on drop — a
/// panic mid-test must not leak a redirected endpoint or timeout.
struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn cleared() -> Self {
        let saved = GUARDED_VARS
            .iter()
            .map(|name| (*name, std::env::var(name).ok()))
            .collect();
        for name in GUARDED_VARS {
            std::env::remove_var(name);
        }
        Self { saved }
    }

    fn set(&self, name: &str, value: &str) {
        std::env::set_var(name, value);
    }

    fn remove(&self, name: &str) {
        std::env::remove_var(name);
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (name, value) in &self.saved {
            match value {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        }
    }
}

/// How long the mock waits before answering `GET /v1/models`:
/// past the 900 ms default, well inside a raised timeout.
const SLOW_DELAY: Duration = Duration::from_millis(1_200);

/// A mock Router whose models list answers slowly. Each connection
/// is served on its own thread so a client that timed out and hung
/// up cannot queue the next phase behind its sleep. The accept
/// loop runs until the test process exits.
fn slow_mock_router() -> (u16, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let requests = Arc::new(AtomicUsize::new(0));
    let requests_in_thread = Arc::clone(&requests);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let requests = Arc::clone(&requests_in_thread);
            thread::spawn(move || {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                requests.fetch_add(1, Ordering::SeqCst);
                thread::sleep(SLOW_DELAY);
                let body = r#"{"data":[{"id":"slow-model"}]}"#;
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            });
        }
    });
    (port, requests)
}

#[test]
fn slow_models_endpoint_honours_the_raised_timeout() {
    let env = EnvGuard::cleared();
    let (port, requests) = slow_mock_router();
    env.set("VIBE_ROUTER_URL", &format!("http://127.0.0.1:{port}"));

    // Phase 1: nothing set — the 900 ms default, unchanged, fails
    // fast against the slow mock instead of waiting it out.
    assert_eq!(DEFAULT_MODELS_TIMEOUT_MS, 900);
    let timeout_ms = resolve_models_timeout_ms(None).unwrap();
    assert_eq!(timeout_ms, 900);
    let started = Instant::now();
    let fetched = fetch_v1_models_detailed_default(timeout_ms);
    let elapsed = started.elapsed();
    assert!(fetched.is_err(), "default must time out: {fetched:?}");
    assert!(
        elapsed < SLOW_DELAY,
        "default must fail before the mock answers, took {elapsed:?}"
    );

    // Phase 2: the environment raises the timeout — the same slow
    // mock now answers.
    env.set("VIBE_ROUTER_MODELS_TIMEOUT_MS", "4000");
    let timeout_ms = resolve_models_timeout_ms(None).unwrap();
    assert_eq!(timeout_ms, 4_000);
    let started = Instant::now();
    let models = fetch_v1_models_detailed_default(timeout_ms)
        .expect("raised environment timeout must honour the slow mock");
    assert!(
        started.elapsed() >= SLOW_DELAY,
        "the answer really came from the slow mock"
    );
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "slow-model");

    // Phase 3: an explicit override (the CLI flag / MCP argument)
    // wins over the environment — here over a value that would
    // itself time out.
    env.set("VIBE_ROUTER_MODELS_TIMEOUT_MS", "100");
    let timeout_ms = resolve_models_timeout_ms(Some(4_000)).unwrap();
    assert_eq!(timeout_ms, 4_000);
    let models = fetch_v1_models_detailed_default(timeout_ms)
        .expect("explicit override must win over the environment");
    assert_eq!(models[0].id, "slow-model");

    // Phase 4: malformed and out-of-range environment values are
    // refused at resolution, before any call — the mock must see
    // no new request, and nothing falls back to the default.
    let before = requests.load(Ordering::SeqCst);
    for bad in ["junk", "5s", "99", "30001"] {
        env.set("VIBE_ROUTER_MODELS_TIMEOUT_MS", bad);
        let err = resolve_models_timeout_ms(None).unwrap_err();
        assert!(
            err.contains("VIBE_ROUTER_MODELS_TIMEOUT_MS") && err.contains(bad),
            "value {bad:?}: {err}"
        );
    }
    env.remove("VIBE_ROUTER_MODELS_TIMEOUT_MS");
    assert_eq!(
        requests.load(Ordering::SeqCst),
        before,
        "a refused timeout must make no Router call"
    );
}
