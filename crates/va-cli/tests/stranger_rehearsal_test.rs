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
