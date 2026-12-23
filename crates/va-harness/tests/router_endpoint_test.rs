//! Router endpoint resolution end-to-end (ADR-057): the environment
//! override must move completions, not just the pre-flight.
//!
//! This file is its own test binary with exactly one test function,
//! run sequentially through every phase. That is the isolation
//! strategy for the process-environment mutation: no parallel test
//! in this process can observe a redirected endpoint mid-flight, and
//! other test binaries are separate processes. The pure precedence
//! and validation rules are unit-tested in
//! `va_core::router_client` without touching the environment.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;

use va_core::modes::ExecutionMode;
use va_harness::agent_run::{run_agent_task, AgentRunRequest};
use va_harness::live_planner::{LivePlannerConfig, LiveRouterPlanner};
use va_harness::session::Session;

const ENDPOINT_VARS: [&str; 5] = [
    "VIBE_ROUTER_URL",
    "VIBE_ROUTER_HOST",
    "VIBE_ROUTER_PORT",
    "VIBE_ROUTER_PATH",
    "VIBE_ROUTER_CHAT_PATH",
];

/// Save the endpoint variables, clear them, and restore on drop —
/// a panic mid-test must not leak a redirected endpoint.
struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn cleared() -> Self {
        let saved = ENDPOINT_VARS
            .iter()
            .map(|name| (*name, std::env::var(name).ok()))
            .collect();
        for name in ENDPOINT_VARS {
            std::env::remove_var(name);
        }
        Self { saved }
    }

    fn set(&self, name: &str, value: &str) {
        std::env::set_var(name, value);
    }

    fn clear_all(&self) {
        for name in ENDPOINT_VARS {
            std::env::remove_var(name);
        }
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

fn temp_repo() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("va-router-endpoint-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".ai")).unwrap();
    std::fs::write(
        dir.join(".ai").join("agent_roles.json"),
        r#"{"version": 1, "roles": {"chat": {"model": "mock-model"}}}"#,
    )
    .unwrap();
    dir
}

/// A mock Router recording every request line. Serves the models
/// list and one chat answer; anything else is a 404. The accept
/// loop runs until the test process exits.
fn mock_router() -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_in_thread = Arc::clone(&seen);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let request_line = loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break String::new();
                }
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf);
                if let Some(head_end) = text.find("\r\n\r\n") {
                    let head = &text[..head_end];
                    let length = head
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.eq_ignore_ascii_case("content-length") {
                                v.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    if buf.len() >= head_end + 4 + length {
                        break head.lines().next().unwrap_or_default().to_string();
                    }
                }
            };
            seen_in_thread.lock().unwrap().push(request_line.clone());
            let (status, body) = if request_line.starts_with("GET /v1/models") {
                ("200 OK", r#"{"data":[{"id":"mock-model"}]}"#.to_string())
            } else if request_line.starts_with("POST /v1/chat/completions") {
                (
                    "200 OK",
                    r#"{"choices":[{"message":{"role":"assistant","content":"mock answer"}}]}"#
                        .to_string(),
                )
            } else {
                ("404 Not Found", "{}".to_string())
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });
    (port, seen)
}

#[test]
fn router_endpoint_override_moves_preflight_and_completions() {
    let env = EnvGuard::cleared();
    let repo = temp_repo();
    let (port, seen) = mock_router();
    let request_count = |seen: &Arc<Mutex<Vec<String>>>| seen.lock().unwrap().len();

    // Phase 1: nothing set — the historical default, unchanged.
    let config = LivePlannerConfig::default_for(&repo);
    assert_eq!(config.router_host, "127.0.0.1");
    assert_eq!(config.router_port, 20128);
    assert_eq!(config.router_path, "/v1/chat/completions");
    assert_eq!(config.router_assignment_path, "/v1/assignment");
    assert!(config.endpoint_error.is_none());

    // Phase 2: the install-documented switch, VIBE_ROUTER_URL. The
    // whole agent run — pre-flight models fetch AND the completion —
    // must land on the mock, not on 20128.
    env.set("VIBE_ROUTER_URL", &format!("http://127.0.0.1:{port}"));
    let result = run_agent_task(
        &repo,
        AgentRunRequest {
            task: "what does this repo do?".to_string(),
            mode: ExecutionMode::Chat,
            ..Default::default()
        },
    );
    assert_eq!(result.status, "ok", "error: {:?}", result.error);
    assert!(
        result
            .answer
            .as_deref()
            .unwrap_or_default()
            .contains("mock answer"),
        "answer must come from the override Router: {:?}",
        result.answer
    );
    {
        let seen = seen.lock().unwrap();
        assert!(
            seen.iter().any(|l| l.starts_with("GET /v1/models")),
            "pre-flight must hit the override: {seen:?}"
        );
        assert!(
            seen.iter()
                .any(|l| l.starts_with("POST /v1/chat/completions")),
            "completion must hit the override: {seen:?}"
        );
    }

    // Phase 3: HOST/PORT override (URL cleared) moves the planner's
    // completions too — before ADR-057 only the pre-flight moved.
    env.clear_all();
    env.set("VIBE_ROUTER_HOST", "127.0.0.1");
    env.set("VIBE_ROUTER_PORT", &port.to_string());
    let before = request_count(&seen);
    let mut config = LivePlannerConfig::default_for(&repo);
    assert_eq!(config.router_port, port);
    config.model = Some("mock-model".to_string());
    config.timeout_ms = 5_000;
    let mut planner = LiveRouterPlanner::with_config(config);
    let answer = planner
        .ask("what does this repo do?", &Session::new())
        .expect("planner ask against the HOST/PORT override");
    assert!(answer.contains("mock answer"), "{answer}");
    assert!(
        request_count(&seen) > before,
        "completion must reach the HOST/PORT override"
    );

    // Phase 4: malformed override — structured refusal before any
    // call, at both the agent-run and planner layers. The mock must
    // see nothing new, and nothing may fall back to 20128.
    env.clear_all();
    env.set("VIBE_ROUTER_PORT", "not-a-port");
    let before = request_count(&seen);
    let result = run_agent_task(
        &repo,
        AgentRunRequest {
            task: "what does this repo do?".to_string(),
            mode: ExecutionMode::Chat,
            ..Default::default()
        },
    );
    assert_eq!(result.status, "refused", "result: {result:?}");
    assert_eq!(
        result.error_kind.as_deref(),
        Some("invalid_router_endpoint")
    );
    assert!(
        result
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("VIBE_ROUTER_PORT"),
        "refusal must name the variable: {:?}",
        result.error
    );

    let mut config = LivePlannerConfig::default_for(&repo);
    assert!(config.endpoint_error.is_some());
    config.model = Some("mock-model".to_string());
    config.timeout_ms = 5_000;
    let mut planner = LiveRouterPlanner::with_config(config);
    let err = planner
        .ask("what does this repo do?", &Session::new())
        .unwrap_err();
    assert!(
        err.to_string().contains("invalid router endpoint"),
        "planner must refuse with the reason: {err}"
    );
    assert_eq!(
        request_count(&seen),
        before,
        "a malformed override must make no Router call at all"
    );

    // Phase 5: the same malformed override does not block a run that
    // never calls the Router.
    let result = run_agent_task(
        &repo,
        AgentRunRequest {
            task: "what does this repo do?".to_string(),
            mode: ExecutionMode::Chat,
            offline_mock: true,
            ..Default::default()
        },
    );
    assert_eq!(result.status, "ok", "error: {:?}", result.error);

    let _ = std::fs::remove_dir_all(&repo);
}
