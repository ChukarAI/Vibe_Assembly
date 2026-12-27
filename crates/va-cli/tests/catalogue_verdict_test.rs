//! ADR-544 stranger-test regressions: one readiness verdict
//! on every surface. A catalogue-only gateway (`GET
//! /v1/models` answers, `GET /v1/assignment` 404s) used to
//! read as live_ready on the agent surfaces while the human
//! doctor/status/models called the same gateway offline and
//! presented seeded roles as the allocation; `up` in an
//! empty directory prescribed doctor/a first task; human
//! doctor with no Router read all-green. Honest label: a
//! cold internal agent rehearsal, not an external human
//! trial.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;
use std::thread;

fn spawn_catalogue_gateway() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buf = Vec::new();
            let mut byte = [0u8; 1];
            while let Ok(1) = stream.read(&mut byte) {
                buf.push(byte[0]);
                if buf.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            let request = String::from_utf8_lossy(&buf).to_string();
            let response = if request.starts_with("GET /v1/models") {
                let body = r#"{"object":"list","data":[{"id":"model-a"},{"id":"model-b"},{"id":"model-c"}]}"#;
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            } else {
                let body = r#"{"error":"not found"}"#;
                format!(
                    "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            };
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

fn run_cli(cwd: &Path, args: &[&str], port: u16) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(args)
        .current_dir(cwd)
        .env("VIBE_ROUTER_PORT", port.to_string())
        .env_remove("VIBE_ROUTER_URL")
        .env_remove("VIBE_ROUTER_HOST")
        .env_remove("VIBE_ROUTER_PATH")
        .output()
        .expect("run vibe-assembly");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

fn json_of(stdout: &str) -> serde_json::Value {
    serde_json::from_str(stdout).unwrap_or_else(|e| panic!("stdout is not JSON: {e}\n{stdout}"))
}

#[test]
fn catalogue_only_gateway_states_one_verdict_on_every_surface() {
    let port = spawn_catalogue_gateway();
    let base = std::env::temp_dir().join(format!("va-catalogue-verdict-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // up in an empty directory: init first, ready/live_ready
    // never imply a task can run here.
    let (code, out, err) = run_cli(&base, &["up", "--json"], port);
    assert_eq!(code, 0, "{out} {err}");
    let up = json_of(&out);
    assert_eq!(up["workspace_present"], false, "{up}");
    assert_eq!(up["ready"], false, "{up}");
    assert_eq!(up["live_ready"], false, "{up}");
    assert_eq!(up["router_verdict"], "catalogue_only", "{up}");
    assert_eq!(up["next_action"], "init_workspace", "{up}");
    assert!(
        up["next_action_detail"]
            .as_str()
            .unwrap()
            .contains("init ."),
        "{up}"
    );

    let (code, out, err) = run_cli(&base, &["init", ".", "--json"], port);
    assert_eq!(code, 0, "{out} {err}");
    let init = json_of(&out);
    assert!(
        !init["next_action_detail"]
            .as_str()
            .unwrap()
            .contains("--json --json"),
        "{init}"
    );

    // up in the workspace: catalogue-only, not live_ready.
    let (code, out, err) = run_cli(&base, &["up", "--json"], port);
    assert_eq!(code, 0, "{out} {err}");
    let up = json_of(&out);
    assert_eq!(up["workspace_present"], true, "{up}");
    assert_eq!(up["ready"], true, "{up}");
    assert_eq!(up["live_ready"], false, "{up}");
    assert_eq!(up["status"], "catalogue_only", "{up}");
    assert_eq!(up["router_verdict"], "catalogue_only", "{up}");
    assert_eq!(up["next_action"], "pin_roles_or_start_router", "{up}");
    assert_eq!(up["router_assignment"]["verdict"], "catalogue_only", "{up}");
    assert!(
        up["router_assignment"]["detail"]
            .as_str()
            .unwrap()
            .contains("not a Router assignment"),
        "{up}"
    );

    // Human doctor: warn verdict, exit 0, same next move.
    let (code, out, err) = run_cli(&base, &["doctor", "--json"], port);
    assert_eq!(code, 0, "{out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["router_verdict"], "catalogue_only", "{doc}");
    assert_eq!(doc["router_live"], false, "{doc}");
    assert_eq!(doc["status"], "warn", "{doc}");
    assert_eq!(doc["failed"], false, "{doc}");
    assert!(doc["warnings"].as_u64().unwrap() >= 1, "{doc}");
    assert_eq!(doc["next_action"], "pin_roles_or_start_router", "{doc}");
    let router_check = doc["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "Vibe Router connectivity")
        .unwrap();
    assert_eq!(router_check["status"], "warn", "{doc}");
    assert_eq!(router_check["ok"], false, "{doc}");

    // Human status: same verdict, seeded roles labelled.
    let (code, out, err) = run_cli(&base, &["status", "--json"], port);
    assert_eq!(code, 0, "{out} {err}");
    let status = json_of(&out);
    assert_eq!(
        status["router_assignment"]["verdict"], "catalogue_only",
        "{status}"
    );
    assert_eq!(status["router_assignment"]["is_live"], false, "{status}");
    assert!(
        status["router_assignment"]["source"]
            .as_str()
            .unwrap()
            .contains("offline defaults"),
        "{status}"
    );

    // Human models: catalogue auto-combo, labelled not live.
    let (code, out, err) = run_cli(&base, &["models", "--json"], port);
    assert_eq!(code, 0, "{out} {err}");
    let models = json_of(&out);
    assert_eq!(models["live"], false, "{models}");
    assert_eq!(models["verdict"], "catalogue_only", "{models}");
    assert_eq!(
        models["next_action"], "pin_roles_or_start_router",
        "{models}"
    );
    let (code, out, err) = run_cli(&base, &["models"], port);
    assert_eq!(code, 0, "{out} {err}");
    assert!(out.contains("CATALOGUE ONLY"), "{out}");
    assert!(out.contains("NOT A LIVE ALLOCATION"), "{out}");

    // Agent doctor: router_assignment warns, never passes
    // as an answered assignment.
    let (code, out, err) = run_cli(&base, &["agent", "doctor", "--json"], port);
    let doc = json_of(&out);
    let check = doc["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "router_assignment")
        .unwrap_or_else(|| panic!("no router_assignment check (code {code}): {out} {err}"));
    assert_eq!(check["status"], "warn", "{doc}");
    assert!(
        check["detail"].as_str().unwrap().contains("catalogue only"),
        "{doc}"
    );
    assert_eq!(doc["next_action"], "doctor_probe", "{doc}");

    // Agent models lists the catalogue and claims no
    // assignment verdict.
    let (code, out, err) = run_cli(&base, &["agent", "models", "--json"], port);
    assert_eq!(code, 0, "{out} {err}");
    let models = json_of(&out);
    assert_eq!(models["total"], 3, "{models}");
    assert!(
        models["source"].as_str().unwrap().contains("catalogue"),
        "{models}"
    );

    // runs summary for an unknown id names the exact
    // runnable list command.
    let (code, out, err) = run_cli(
        &base,
        &["agent", "runs", "summary", "run-nope", "--json"],
        port,
    );
    assert_ne!(code, 0, "{out} {err}");
    assert!(
        out.contains("vibe-assembly-agent runs --json"),
        "{out} {err}"
    );
    assert!(!out.contains("`agent runs`"), "{out}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn human_doctor_without_router_warns_instead_of_reading_all_green() {
    // ADR-544: exit stays 0 (the documented contract), but
    // the machine verdict is warn, not ok:true all-green.
    let base = std::env::temp_dir().join(format!("va-doctor-warn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, out, err) = run_cli(&base, &["init", ".", "--json"], 20199);
    assert_eq!(code, 0, "{out} {err}");
    let (code, out, err) = run_cli(&base, &["doctor", "--json"], 20199);
    assert_eq!(code, 0, "{out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["status"], "warn", "{doc}");
    assert_eq!(doc["router_verdict"], "offline", "{doc}");
    assert_eq!(doc["next_action"], "start_router", "{doc}");
    assert_eq!(doc["failures"], 0, "{doc}");
    assert_eq!(doc["failed"], false, "{doc}");
    assert!(doc["warnings"].as_u64().unwrap() >= 1, "{doc}");
    let router_check = doc["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "Vibe Router connectivity")
        .unwrap();
    assert_eq!(router_check["ok"], false, "{doc}");
    assert_eq!(router_check["status"], "warn", "{doc}");
    // The proxy hostname never leaks into the detail.
    assert!(
        !router_check["detail"]
            .as_str()
            .unwrap()
            .contains("detected active host proxy:"),
        "{doc}"
    );
    let _ = std::fs::remove_dir_all(&base);
}
