//! Early checkpoint + unparseable stop reason end-to-end (ADR-070):
//! a run dying at its first code call — the 2026-12-16 wordfreq
//! shape, plan exists, code reply stays unparseable after repair —
//! must report `stop_reason: unparseable_output` on every surface
//! and must have a session checkpoint, so resume re-enters (and
//! re-plans) instead of refusing with `run_checkpoint_missing`.
//!
//! Like `router_endpoint_test`, this file is its own test binary
//! with exactly one test function: the Router endpoint override is
//! process environment, and no parallel test in this process may
//! observe it mid-flight.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;

use va_core::modes::ExecutionMode;
use va_harness::agent_events::AgentEventKind;
use va_harness::agent_run::{
    resume_agent_run, run_agent_task, should_auto_resume_with_stop_reason, AgentRunRequest,
    ResumeRequest,
};
use va_harness::agent_runs::{has_usable_checkpoint, load_record, read_events, summarize_run};
use va_harness::engine::StopReason;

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
    let dir = std::env::temp_dir().join(format!("va-early-checkpoint-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".ai")).unwrap();
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(
        dir.join(".ai").join("agent_roles.json"),
        r#"{"version": 3, "roles": {"boss": {"model": "mock-model"}, "code": {"model": "mock-model"}, "debug": {"model": "mock-model"}}}"#,
    )
    .unwrap();
    // A tiny real crate, so the resumed segment's canonical gate
    // (`cargo check` + `cargo test`) passes on the final state.
    std::fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"early-checkpoint-fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(dir.join("src").join("lib.rs"), "pub fn greet() {}\n").unwrap();
    dir
}

/// One fake chat-completion body carrying `content`.
fn chat_body(content: &str) -> String {
    serde_json::json!({
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "model": "mock-model"
    })
    .to_string()
}

/// A scripted mock Router: each accepted connection gets the next
/// queued body (the script must cover every request, including
/// both segments' pre-flight models fetches — an unscripted
/// request is a 500, which fails the test loudly instead of
/// hanging). Records request lines so the test can prove the
/// resume re-planned.
fn scripted_router(bodies: Vec<String>) -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let queue = Arc::new(Mutex::new(VecDeque::from(bodies)));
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
            seen_in_thread.lock().unwrap().push(request_line);
            let (status, body) = match queue.lock().unwrap().pop_front() {
                Some(body) => ("200 OK", body),
                None => ("500 Error", "{}".to_string()),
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
fn death_at_first_code_call_is_unparseable_and_resumable() {
    let _env = EnvGuard::cleared();
    let repo = temp_repo();
    let garbage = "not json at all {{{";
    // ADR-081: each segment also fetches the assignment once for
    // tier signals; the scripted assignment (coder, 64k, ticket S)
    // derives Standard, so sizing is exactly as before.
    let assignment = r#"{"roles":{"code":{"model":"mock-model","class":"coder","context_window":65536,"recommended_ticket_size":"S"}}}"#
        .to_string();
    let (port, seen) = scripted_router(vec![
        // Segment 1: pre-flight, assignment, Boss plan, code
        // garbage, repair garbage.
        r#"{"data":[{"id":"mock-model"}]}"#.to_string(),
        assignment.clone(),
        chat_body(r#"{"files":["src/lib.rs"],"done":false}"#),
        chat_body(garbage),
        chat_body(garbage),
        // Segment 2 (resume): pre-flight, assignment, Boss
        // re-plans and says done, completion review accepts after
        // the gate passes.
        r#"{"data":[{"id":"mock-model"}]}"#.to_string(),
        assignment,
        chat_body(r#"{"done":true}"#),
        chat_body(r#"{"complete":true,"missing":[]}"#),
    ]);
    std::env::set_var("VIBE_ROUTER_URL", format!("http://127.0.0.1:{port}"));

    let first = run_agent_task(
        &repo,
        AgentRunRequest {
            task: "add a greet function to src/lib.rs".to_string(),
            mode: ExecutionMode::Code,
            ..Default::default()
        },
    );
    assert_eq!(first.status, "error", "result: {first:?}");
    assert_eq!(first.steps, 1, "the death is at step 1: {first:?}");
    assert_eq!(first.patches, 0);
    // ADR-070 (a): the typed reason, with the message and the
    // error kind byte-identical to the pre-ADR-070 abort shape.
    assert_eq!(first.stop_reason, StopReason::UnparseableOutput);
    assert_eq!(first.budget_kind, None);
    assert_eq!(first.error_kind.as_deref(), Some("error"));
    assert_eq!(
        first.error.as_deref(),
        Some(format!("aborted: code returned no parseable JSON: {garbage}").as_str())
    );
    // Auto-resume must not retry it: same model, same prompt,
    // same garble.
    assert!(!should_auto_resume_with_stop_reason(
        first.error.as_deref(),
        first.error_kind.as_deref(),
        first.stop_reason,
    ));

    // ADR-070 (b): the checkpoint was written when the plan
    // existed, before the first code call died — the session file
    // loads, the record lists the checkpoint at completed-step 0,
    // and the summary honestly claims resumable.
    assert!(
        has_usable_checkpoint(&repo, &first.run_id),
        "a step-1 death after planning must leave a usable checkpoint"
    );
    let record = load_record(&repo, &first.run_id).unwrap();
    assert_eq!(record.stop_reason, Some(StopReason::UnparseableOutput));
    // ADR-129: a checkpoint also precedes gate-baseline
    // resolution, so a step-1 death records two step-0
    // checkpoints (baseline, then plan) — either resumes.
    assert_eq!(record.checkpoints.len(), 2, "record: {record:?}");
    assert_eq!(record.checkpoints[0].step, 0);
    let summary = summarize_run(&repo, &first.run_id).unwrap();
    assert_eq!(summary.stop_reason, StopReason::UnparseableOutput);
    assert!(summary.resumable, "summary: {summary:?}");
    assert!(
        summary
            .lines
            .iter()
            .any(|l| l == "stop reason: unparseable_output"),
        "summary lines: {:?}",
        summary.lines
    );
    // The event log shows the checkpoint before the repair/death,
    // and the terminal event carries the typed reason.
    let (events, skipped) = read_events(&repo, &first.run_id).unwrap();
    assert_eq!(skipped, 0);
    let checkpoint_at = events
        .iter()
        .position(|e| matches!(e.kind, AgentEventKind::Checkpoint { .. }))
        .expect("a checkpoint event");
    let repair_at = events
        .iter()
        .position(|e| matches!(e.kind, AgentEventKind::JsonRepair { .. }))
        .expect("a json repair event");
    assert!(
        checkpoint_at < repair_at,
        "checkpoint precedes the first code call's repair: {events:?}"
    );
    match &events.last().expect("terminal event").kind {
        AgentEventKind::RunFinished {
            stop_reason,
            summary,
            ..
        } => {
            assert_eq!(*stop_reason, StopReason::UnparseableOutput);
            let embedded = summary.as_ref().expect("embedded summary");
            assert_eq!(embedded.stop_reason, StopReason::UnparseableOutput);
            assert!(embedded.resumable);
        }
        other => panic!("expected run_finished, got {other:?}"),
    }

    // Resume re-enters cleanly from the early checkpoint: the
    // planner state (the plan) was not persisted, so the Boss
    // re-plans — here it judges the task done, the canonical gate
    // passes on the tiny crate, and the completion review accepts.
    let resumed = resume_agent_run(&repo, &first.run_id, ResumeRequest::default(), None);
    assert_eq!(resumed.status, "ok", "resumed: {resumed:?}");
    assert_eq!(resumed.stop_reason, StopReason::Complete);
    assert_eq!(resumed.run_id, first.run_id);
    let record = load_record(&repo, &first.run_id).unwrap();
    assert_eq!(record.resumes, 1);
    // Two pre-flights and five completions (plan, code, repair,
    // re-plan, review): the resume really called the Boss again.
    let seen = seen.lock().unwrap();
    assert_eq!(
        seen.iter()
            .filter(|l| l.starts_with("GET /v1/models"))
            .count(),
        2,
        "seen: {seen:?}"
    );
    assert_eq!(
        seen.iter()
            .filter(|l| l.starts_with("POST /v1/chat/completions"))
            .count(),
        5,
        "seen: {seen:?}"
    );
    drop(seen);

    let _ = std::fs::remove_dir_all(&repo);
}
