//! Stranger README rehearsal (ADR-492, wave 407): a fresh
//! workspace driven only by commands the README documents,
//! asserting every `next_action` binds to the documented
//! vocabulary and names the exact next command, so a cold
//! agent never guesses. Honest limit: this is an internal
//! scripted rehearsal, not an external user trial.

use std::path::Path;
use std::process::Command;

fn run_cli(cwd: &Path, args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("run vibe-assembly");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

fn json_of(stdout: &str) -> serde_json::Value {
    serde_json::from_str(stdout).unwrap_or_else(|e| panic!("stdout is not JSON: {e}\n{stdout}"))
}

#[test]
fn stranger_follows_readme_next_actions_without_guessing() {
    // Every command the rehearsal runs is documented in the
    // README verbatim; if a command leaves the README, this
    // rehearsal stops proving a stranger can find it.
    let readme =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../README.md"))
            .unwrap();
    for documented in [
        "vibe-assembly init .",
        "vibe-assembly doctor",
        "vibe-assembly status",
        "vibe-assembly run --offline-mock",
        "vibe-assembly-agent explore --budget-bytes 2000 --json",
        "vibe-assembly-agent orient --query",
    ] {
        assert!(
            readme.contains(documented),
            "README must document the rehearsed command: {documented}"
        );
    }

    let base = std::env::temp_dir().join(format!("va-stranger-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("src")).unwrap();
    std::fs::write(base.join("src/lib.rs"), "pub fn greet() -> u32 { 42 }\n").unwrap();

    // init --json prescribes doctor, keeping the JSON shape.
    let (ok, out, err) = run_cli(&base, &["init", ".", "--json"]);
    assert!(ok, "init failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["next_action"], "doctor", "{out}");
    assert!(
        doc["next_action_detail"]
            .as_str()
            .unwrap()
            .contains("doctor --json"),
        "the prescribed next command keeps --json: {out}"
    );

    // doctor --json answers one documented next_action with
    // the exact command in its detail, whichever way the
    // Router probe lands in this environment.
    let (ok, out, err) = run_cli(&base, &["doctor", "--json"]);
    assert!(ok, "doctor failed: {out} {err}");
    let doc = json_of(&out);
    let action = doc["next_action"].as_str().unwrap();
    assert!(
        [
            "run_task",
            "start_router",
            "pin_roles_or_start_router",
            "fix_doctor_checks"
        ]
        .contains(&action),
        "undocumented doctor next_action {action}: {out}"
    );
    assert!(
        doc["next_action_detail"]
            .as_str()
            .unwrap()
            .contains("vibe-assembly"),
        "doctor detail names the exact command: {out}"
    );

    // status --json states its next move instead of leaving
    // suggested_phrase to guess from (ADR-492).
    let (ok, out, err) = run_cli(&base, &["status", "--json"]);
    assert!(ok, "status failed: {out} {err}");
    let doc = json_of(&out);
    assert!(
        ["run_task", "resume", "inspect"].contains(&doc["next_action"].as_str().unwrap()),
        "{out}"
    );
    assert!(
        doc["next_action_detail"]
            .as_str()
            .unwrap()
            .contains("vibe-assembly"),
        "{out}"
    );

    // explore on the tiny tree routes to the light entry.
    let (ok, out, err) = run_cli(
        &base,
        &["agent", "explore", "--budget-bytes", "2000", "--json"],
    );
    assert!(ok, "explore failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["next_action"], "light_entry", "{out}");

    // orient binds its documented vocabulary.
    let (ok, out, err) = run_cli(
        &base,
        &[
            "agent",
            "orient",
            "--query",
            "greet",
            "--budget-bytes",
            "4000",
            "--json",
        ],
    );
    assert!(ok, "orient failed: {out} {err}");
    let doc = json_of(&out);
    assert!(
        ["expand", "cut_slice", "budget_exhausted"].contains(&doc["next_action"].as_str().unwrap()),
        "{out}"
    );

    // The documented first success needs no Router.
    let (ok, out, err) = run_cli(&base, &["run", "--offline-mock"]);
    assert!(ok, "offline mock failed: {out} {err}");
    assert!(out.contains("Offline mock"), "{out}");

    // --help alone names the entry commands a stranger needs.
    let (ok, out, err) = run_cli(&base, &["--help"]);
    assert!(ok, "--help failed: {out} {err}");
    for command in ["init", "doctor", "status", "explore", "orient", "run"] {
        assert!(out.contains(command), "--help must name {command}: {out}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn human_live_surfaces_refuse_fast_when_no_router_answers() {
    // ADR-614 (wave 529 cold stranger rehearsal): following the
    // README Quick start with no Router running, the human live
    // surfaces entered the planner and waited silently inside
    // the 180 s transport-retry budget (measured: prompt, run
    // --live, and chat all still silent past 12-60 s), while the
    // agent run refused at once by name. The human surfaces now
    // pre-flight the same way: a named refusal in well under
    // the retry budget, exit 1, nothing executed or persisted,
    // and the offline mock beside them still succeeds.
    use std::io::Write;
    use std::process::Stdio;
    use std::time::Instant;

    let base = std::env::temp_dir().join(format!("va-stranger-live-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let dead = |args: &[&str]| {
        let started = Instant::now();
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
            started.elapsed(),
        )
    };

    let (code, out, err, _) = dead(&["init", "."]);
    assert_eq!(code, Some(0), "init failed: {out} {err}");

    for args in [
        vec!["prompt", "hello", "--mode", "chat"],
        vec!["prompt", "Add a health endpoint", "--mode", "code"],
        vec!["run", "--live"],
        vec!["run", "--live", "--auto-combo", "--tournament"],
    ] {
        let (code, out, err, elapsed) = dead(&args);
        assert_eq!(code, Some(1), "{args:?} must refuse: {out} {err}");
        assert!(
            elapsed.as_secs() < 10,
            "{args:?} waited {elapsed:?} instead of refusing fast"
        );
        let combined = format!("{out}{err}");
        assert!(
            combined.contains("router_unreachable")
                && combined.contains("--offline-mock")
                && !combined.contains("LIVE RUN"),
            "{args:?} refusal must name the cause and the offline path: {combined}"
        );
    }

    // The JSON shape carries the switchable next_action.
    let (code, out, err, elapsed) = dead(&["prompt", "hello", "--mode", "chat", "--json"]);
    assert_eq!(code, Some(1), "prompt --json must refuse: {out} {err}");
    assert!(elapsed.as_secs() < 10, "prompt --json waited {elapsed:?}");
    let doc = json_of(&out);
    assert_eq!(doc["error"]["code"], "router_unreachable", "{out}");
    assert_eq!(doc["next_action"], "start_router_or_offline_mock", "{out}");

    // The stream shape is one error event, executed:false.
    let (code, out, err, _) = dead(&["run", "--live", "--stream-jsonl"]);
    assert_eq!(code, Some(1), "run --live --stream-jsonl: {out} {err}");
    let doc = json_of(out.trim());
    assert_eq!(doc["event"], "error", "{out}");
    assert_eq!(doc["executed"], false, "{out}");
    assert_eq!(doc["next_action"], "start_router_or_offline_mock", "{out}");

    // Chat refuses the question by name, persists nothing, and
    // the loop stays open for /exit.
    let started = Instant::now();
    let mut child = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(["chat", "--lang", "rust"])
        .current_dir(&base)
        .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn chat");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"hello\n/exit\n")
        .unwrap();
    let output = child.wait_with_output().expect("chat exits");
    assert!(started.elapsed().as_secs() < 10, "chat waited silently");
    assert!(output.status.success(), "chat /exit after refusal");
    let out = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(
        out.contains("router_unreachable") && out.contains("not sent or saved"),
        "chat refusal must name the cause: {out}"
    );
    let chats = base.join(".ai/chats");
    assert!(
        !chats.exists()
            || std::fs::read_dir(&chats)
                .map(|mut entries| entries.next().is_none())
                .unwrap_or(false),
        "a refused chat question persists no conversation"
    );

    // The offline first success beside the refusals still works,
    // and its auto language in a fresh empty workspace is Rust,
    // never Go by census tie-break (ADR-614).
    let (code, out, err, _) = dead(&["prompt", "hello", "--mode", "chat", "--offline-mock"]);
    assert_eq!(code, Some(0), "offline mock: {out} {err}");
    assert!(out.contains("language=rust"), "{out}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn answered_but_refused_router_names_its_own_fix() {
    // ADR-616 (wave 531 adjacent hunt on the ADR-614
    // pre-flight): a Router that is running but refuses the
    // catalogue (401) or advertises no model was reported as
    // "did not answer" with the fix "start your Vibe Router",
    // a forced guess for a stranger whose Router is already
    // up. The refusal now states that something answered and
    // names the fix that can bind, on the human surface.
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let base = std::env::temp_dir().join(format!("va-stranger-answered-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (ok, out, err) = run_cli(&base, &["init", "."]);
    assert!(ok, "init failed: {out} {err}");

    let stub = |response: &'static str| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        port
    };
    let prompt_against = |port: u16| {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(["prompt", "hello", "--mode", "chat"])
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", format!("http://127.0.0.1:{port}"))
            .output()
            .expect("run vibe-assembly");
        (
            output.status.code(),
            format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            ),
        )
    };

    let port =
        stub("HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
    let (code, combined) = prompt_against(port);
    assert_eq!(code, Some(1), "{combined}");
    assert!(
        combined.contains("answered GET /v1/models with HTTP 401")
            && combined.contains("VIBE_ROUTER_TOKEN")
            && !combined.contains("did not answer")
            && !combined.contains("start your Vibe Router"),
        "401 refusal must name the credential fix: {combined}"
    );

    let body = "{\"object\":\"list\",\"data\":[]}";
    let response: &'static str = Box::leak(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )
        .into_boxed_str(),
    );
    let port = stub(response);
    let (code, combined) = prompt_against(port);
    assert_eq!(code, Some(1), "{combined}");
    assert!(
        combined.contains("empty catalogue")
            && !combined.contains("did not answer")
            && !combined.contains("start your Vibe Router"),
        "empty-catalogue refusal must name the catalogue fix: {combined}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn answered_but_refused_router_names_its_own_fix_on_doctor_and_models() {
    // ADR-617 (wave 532 adjacent hunt on ADR-616): the prompt
    // refusal learned to name the credential fix, but doctor
    // and models still told a stranger whose Router answered
    // 401 that no Router answered and to start one.
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let base = std::env::temp_dir().join(format!(
        "va-stranger-answered-doctor-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (ok, out, err) = run_cli(&base, &["init", "."]);
    assert!(ok, "init failed: {out} {err}");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(
                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
            );
        }
    });
    let against = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", format!("http://127.0.0.1:{port}"))
            .env_remove("VIBE_ROUTER_TOKEN")
            .env_remove("VIBE_ROUTER_API_KEY")
            .output()
            .expect("run vibe-assembly");
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    };
    for args in [
        &["doctor", "--json"][..],
        &["doctor"][..],
        &["models", "--json"][..],
        &["models"][..],
        &["agent", "doctor", "--json"][..],
        &["agent", "doctor", "--probe", "--json"][..],
    ] {
        let combined = against(args);
        assert!(
            combined.contains("VIBE_ROUTER_TOKEN")
                && !combined.contains("start your Vibe Router")
                && !combined.contains("start your Router")
                && !combined.contains("start yours")
                && !combined.contains("no Router answered")
                && !combined.contains("No Router assignment answered")
                && !combined.contains("no Router assignment answered"),
            "{args:?} must name the credential fix, not start a running Router: {combined}"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn answered_but_refused_router_names_its_own_fix_on_up_and_mid_run() {
    // ADR-618 (wave 533 adjacent hunt on ADR-617): `up` still
    // prescribed starting a Router that answered 401 (the
    // ADR-617 residual), a mid-run completion auth refusal
    // (`gateway returned 401 - set VIBE_ROUTER_TOKEN...`)
    // received the start-your-Router fix contradicting its
    // own error, chat mode printed no fix at all, and the
    // interactive chat pre-flight refusal told the caller to
    // start a Router that had just answered.
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::process::Stdio;

    let base = std::env::temp_dir().join(format!("va-stranger-answered-up-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (ok, out, err) = run_cli(&base, &["init", "."]);
    assert!(ok, "init failed: {out} {err}");

    // Every path answers 401: a running Router refusing the
    // credential, never silence.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(
                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
            );
        }
    });
    let against = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", format!("http://127.0.0.1:{port}"))
            .env_remove("VIBE_ROUTER_TOKEN")
            .env_remove("VIBE_ROUTER_API_KEY")
            .output()
            .expect("run vibe-assembly");
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    };
    for args in [&["up", "--json"][..], &["up"][..]] {
        let combined = against(args);
        assert!(
            combined.contains("VIBE_ROUTER_TOKEN"),
            "{args:?} must name the credential fix: {combined}"
        );
        assert!(
            !combined.contains("start your Vibe Router")
                && !combined.contains("not a working Router")
                && !combined.contains("Start your Router"),
            "{args:?} must not prescribe starting a running Router: {combined}"
        );
    }

    // Interactive chat: the question is refused by the 401
    // pre-flight; the loop line must not say start it.
    let mut child = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(["chat", "--lang", "rust"])
        .current_dir(&base)
        .env("VIBE_ROUTER_URL", format!("http://127.0.0.1:{port}"))
        .env_remove("VIBE_ROUTER_TOKEN")
        .env_remove("VIBE_ROUTER_API_KEY")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn chat");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"hello\n/exit\n")
        .unwrap();
    let output = child.wait_with_output().expect("chat exits");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("not sent or saved")
            && combined.contains("VIBE_ROUTER_TOKEN")
            && !combined.contains("Start your Router"),
        "chat refusal must name the credential fix, not a start: {combined}"
    );

    // Catalogue answers, completions refuse 401 mid-run: the
    // execution error's fix names the credential, in code and
    // chat mode alike.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buf = [0u8; 16384];
            let read = stream.read(&mut buf).unwrap_or(0);
            let request = String::from_utf8_lossy(&buf[..read]);
            if request.starts_with("GET /v1/models") {
                let body = "{\"object\":\"list\",\"data\":[{\"id\":\"stub-model\"}]}";
                let _ = stream.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .as_bytes(),
                );
            } else {
                let _ = stream.write_all(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                );
            }
        }
    });
    let against = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", format!("http://127.0.0.1:{port}"))
            .env_remove("VIBE_ROUTER_TOKEN")
            .env_remove("VIBE_ROUTER_API_KEY")
            .output()
            .expect("run vibe-assembly");
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    };
    for args in [
        &[
            "prompt",
            "Add a health endpoint",
            "--mode",
            "code",
            "--json",
        ][..],
        &["prompt", "hello", "--mode", "chat"][..],
    ] {
        let combined = against(args);
        assert!(
            combined.contains("gateway returned 401")
                && combined.contains("Fix:")
                && combined.contains("VIBE_ROUTER_TOKEN")
                && !combined.contains("start your Vibe Router"),
            "{args:?} mid-run auth refusal must name the credential fix: {combined}"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}
