//! Integration test: a fresh `init` workspace must pass `doctor`.
//! Regression guard for the init/doctor mismatch where the bare init
//! path never seeded `.ai/ticket_contract.md` or `.ai/project_config.md`
//! even though doctor hard-requires both.

use std::path::Path;
use std::process::Command;

fn run_cli(cwd: &Path, args: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("run vibe-assembly");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).to_string(),
    )
}

#[test]
fn fresh_init_passes_doctor() {
    let base = std::env::temp_dir().join(format!("va-init-doctor-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let (ok, stdout) = run_cli(&base, &["init", "demo"]);
    assert!(ok, "init failed: {stdout}");

    // The two files whose absence failed doctor on the shipped binary.
    let ai = base.join("demo").join(".ai");
    assert!(ai.join("ticket_contract.md").is_file());
    assert!(ai.join("project_config.md").is_file());

    let (ok, stdout) = run_cli(&base, &["--root", "demo", "doctor"]);
    assert!(ok, "doctor must pass on a fresh init: {stdout}");
    assert!(
        stdout.contains(".ai/ticket_contract.md present"),
        "doctor output: {stdout}"
    );
    assert!(
        stdout.contains("project configured"),
        "doctor output: {stdout}"
    );
    assert!(!stdout.contains('✘'), "doctor output: {stdout}");
    // ADR-152: with a live Router this is "All checks passed";
    // without one, doctor must say files are healthy but live runs
    // are not ready, with the next step — never a bare "healthy".
    assert!(
        stdout.contains("All checks passed")
            || (stdout.contains("Workspace files are healthy")
                && stdout.contains("--offline-mock")),
        "doctor output: {stdout}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

fn run_cli_full(cwd: &Path, args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(args)
        .current_dir(cwd)
        .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
        .output()
        .expect("run vibe-assembly");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

#[test]
fn first_touch_error_paths_fail_closed() {
    // ADR-179 hostile first-touch pass: every case here used to
    // report success (or prose where JSON was promised) while
    // doing something other than what was asked.
    let base = std::env::temp_dir().join(format!("va-first-touch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // `--json` outside a workspace is a JSON document, not prose.
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 1);
    assert!(
        stdout.contains("\"next_action\": \"init_workspace\"")
            || stdout.contains("\"next_action\":\"init_workspace\""),
        "{stdout}"
    );
    // Delegated agent doctor reports its checks outside a
    // workspace, like the agent binary.
    let (code, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    assert_eq!(code, 1);
    assert!(stdout.contains("workspace_initialised"), "{stdout}");

    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(base.join("afile"), "x").unwrap();
    std::fs::create_dir_all(base.join("sub/deep")).unwrap();

    // An explicit `--root` naming a file or a missing directory
    // must not silently doctor the cwd workspace. ADR-346
    // names the root itself as the refusal (exit 2), where the
    // old shape reported a generic missing workspace.
    for root in ["afile", "nope", "nope/deeper"] {
        let (code, stdout, _) = run_cli_full(&base, &["doctor", "--root", root, "--json"]);
        assert_eq!(code, 2, "--root {root}: {stdout}");
        assert!(stdout.contains("--root"), "--root {root}: {stdout}");
    }
    // A real subdirectory resolves upward, with a non-empty root.
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--root", "sub/deep", "--json"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"root\": \".\""), "{stdout}");

    // Invalid values refuse instead of being silently ignored.
    for args in [
        vec!["run", "--profile", "bogus"],
        vec!["run", "--max-steps", "0"],
        vec!["profile", "--profile", "bogus"],
        vec!["run", "--live", "--offline-mock"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
    }

    // Plain `run` is a plan preview and says it executed nothing.
    let (code, stdout, _) = run_cli_full(&base, &["run"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("This plan executed nothing"), "{stdout}");
    let (code, stdout, _) = run_cli_full(&base, &["run", "--stream-jsonl"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("\"executed\":false"), "{stdout}");
    assert!(stdout.contains("run_live_or_offline_mock"), "{stdout}");

    // `--offline-mock --stream-jsonl` actually executes the mock
    // and reports it; it is not labelled a live run.
    let (code, stdout, _) = run_cli_full(&base, &["run", "--offline-mock", "--stream-jsonl"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"executed\":true"), "{stdout}");
    assert!(stdout.contains("\"offline_mock\":true"), "{stdout}");
    let (code, stdout, _) = run_cli_full(&base, &["run", "--offline-mock"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("OFFLINE MOCK RUN"), "{stdout}");
    assert!(!stdout.contains("LIVE RUN"), "{stdout}");

    // A bogus template writes nothing (no partial workspace whose
    // retry then refuses as "already exists"), and an explicit
    // missing --templates-dir is not silently ignored.
    let (code, _, stderr) = run_cli_full(&base, &["init", "newproj", "-t", "bogus-template"]);
    assert_eq!(code, 1, "{stderr}");
    assert!(stderr.contains("nothing was written"), "{stderr}");
    assert!(!base.join("newproj").exists());
    let (code, _, stderr) = run_cli_full(
        &base,
        &["init", "newproj", "--templates-dir", "no-such-dir"],
    );
    assert_eq!(code, 1, "{stderr}");
    assert!(!base.join("newproj").exists());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cli_engine_enforces_role_tool_scope_and_invalid_map_refuses() {
    // ADR-620: code.tools.patch=false bound the agent/MCP
    // surface but the human CLI engine patched freely; the
    // same policy now binds run and prompt, and an invalid
    // role map refuses before execution.
    let base = std::env::temp_dir().join(format!(
        "va-cli-tool-scope-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    let readme = base.join("README.md");
    if !readme.exists() {
        std::fs::write(&readme, "# Demo\n\nBody.\n").unwrap();
    }
    let before = std::fs::read_to_string(&readme).unwrap();
    std::fs::write(
        base.join(".ai/agent_roles.json"),
        r#"{"version":3,"roles":{"code":{"model":"m","tools":{"patch":false,"verify":false}}}}"#,
    )
    .unwrap();
    for args in [
        vec!["run", "--offline-mock", "--stream-jsonl"],
        vec!["prompt", "change it", "--offline-mock", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_ne!(code, 0, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("scope") || stderr.contains("scope"),
            "{args:?}: {stdout} {stderr}"
        );
        assert_eq!(std::fs::read_to_string(&readme).unwrap(), before);
    }
    std::fs::write(base.join(".ai/agent_roles.json"), "not json").unwrap();
    let (code, stdout, stderr) =
        run_cli_full(&base, &["prompt", "change it", "--offline-mock", "--json"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("invalid role map"), "{stdout}");
    assert_eq!(std::fs::read_to_string(&readme).unwrap(), before);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn diagnose_failure_is_visible_in_exit_code_and_json() {
    // Wave 251 hostile hunt: `diagnose` discarded the compiler
    // exit code, so a failing check exited 0 and `--json`
    // printed a bare `[]`, indistinguishable from a clean run
    // for the agent or CI job reading it.
    let base = std::env::temp_dir().join(format!("va-diagnose-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    let (code, stdout, _) = run_cli_full(&base, &["diagnose", "--json", "--command", "exit 3"]);
    assert_eq!(code, 1, "failing diagnose must exit 1: {stdout}");
    assert!(
        stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
        "{stdout}"
    );
    assert!(stdout.contains("\"exit_code\": 3"), "{stdout}");
    assert!(stdout.contains("\"diagnostics\": []"), "{stdout}");

    // ADR-444: a failing command whose output pins nothing
    // states that output in the JSON document; the bare
    // verdict forced the reader to guess what failed.
    let command = if cfg!(windows) {
        "echo stated-boom & exit 3"
    } else {
        "echo stated-boom; exit 3"
    };
    let (code, stdout, _) = run_cli_full(&base, &["diagnose", "--json", "--command", command]);
    assert_eq!(code, 1, "failing diagnose must exit 1: {stdout}");
    assert!(stdout.contains("\"output\""), "{stdout}");
    assert!(stdout.contains("stated-boom"), "{stdout}");
    assert!(
        stdout.contains("\"unpinned_error_diagnostics\": 0"),
        "{stdout}"
    );

    let (code, stdout, _) = run_cli_full(&base, &["diagnose", "--command", "exit 3"]);
    assert_eq!(code, 1, "human diagnose must exit 1: {stdout}");
    assert!(stdout.contains("non-zero exit code"), "{stdout}");

    let (code, stdout, _) = run_cli_full(&base, &["diagnose", "--json", "--command", "exit 0"]);
    assert_eq!(code, 0, "clean diagnose must exit 0: {stdout}");
    assert!(stdout.contains("\"status\": \"ok\""), "{stdout}");
    assert!(stdout.contains("\"exit_code\": 0"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn json_refusals_are_json_and_status_binds_its_verdict() {
    // Wave 252 hostile hunt: `--json` promised a document and
    // the dispatch refusals delivered prose, `status --json`
    // was an unexpected argument while every sibling command
    // takes it there, status JSON exited 0 on a contract
    // violation the human rendering exits 2 on, and a corrupt
    // session file read as an empty session a mutation then
    // overwrote.
    let base = std::env::temp_dir().join(format!("va-json-refusal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    let (code, stdout, stderr) = run_cli_full(&base, &["status", "--json"]);
    assert_eq!(code, 0, "status --json: {stdout} {stderr}");
    assert!(stdout.contains("\"contract_violation\": null"), "{stdout}");

    for args in [
        vec!["prompt", "x", "--json", "--mode", "bogus"],
        vec!["prompt", "x", "--json", "--max-steps", "0"],
        vec!["profile", "--json", "--profile", "bogus"],
        vec!["run", "--stream-jsonl", "--effort", "bogus"],
        vec!["chat", "--lang", "bogus", "list", "--json"],
        vec![
            "session",
            "rollback",
            "--to-verified",
            "--to",
            "3",
            "--json",
        ],
        vec!["session", "rollback", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
            "{args:?} must refuse in JSON on stdout: {stdout} {stderr}"
        );
    }

    // A contract violation exits 2 in JSON exactly as human.
    let task = base.join(".ai/active_task.md");
    let original = std::fs::read_to_string(&task).unwrap();
    std::fs::write(&task, "garbage\n").unwrap();
    let (code, stdout, _) = run_cli_full(&base, &["status", "--json"]);
    assert_eq!(code, 2, "violation status --json: {stdout}");
    assert!(stdout.contains("contract_violation"), "{stdout}");
    std::fs::write(&task, original).unwrap();

    // A corrupt session file refuses and is never overwritten.
    let session_file = base.join(".ai/session.jsonl");
    std::fs::write(&session_file, "not json\n").unwrap();
    for args in [
        vec!["session", "status", "--json"],
        vec!["session", "fork", "0", "--json"],
        vec!["session", "rollback", "--to-verified", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        assert!(stdout.contains("\"status\""), "{args:?}: {stdout}");
        assert_eq!(
            std::fs::read_to_string(&session_file).unwrap(),
            "not json\n",
            "{args:?} must not overwrite a corrupt session"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn global_json_and_summary_bind_every_command() {
    // Wave 253 hostile hunt: the top-level `--json` was accepted
    // before every subcommand and then silently ignored by all
    // but status, so `--json blocks a.rs`, `--json chat list`
    // and `--json session status` printed prose to the agent
    // that asked for a document, `--json run --offline-mock`
    // executed in prose, and `--summary doctor` / `--json
    // --summary` silently dropped one of the two flags.
    let base = std::env::temp_dir().join(format!("va-global-json-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(base.join("a.rs"), "fn main() {}\n").unwrap();

    // Global --json reaches every handler that has a JSON shape.
    for (args, needle) in [
        (vec!["--json", "blocks", "a.rs"], "\"blocks\""),
        (vec!["blocks", "a.rs", "--json"], "\"blocks\""),
        (vec!["--json", "harness", "inspect"], "\"surfaces\""),
        (vec!["--json", "computer-use", "policy"], "\"default_mode\""),
        (vec!["--json", "graph"], "\"nodes\""),
        (vec!["--json", "repomap"], "\"files\""),
        (vec!["--json", "chat", "list"], "[]"),
        (vec!["--json", "session", "status"], "\"len\""),
        (vec!["--json", "doctor"], "\"checks\""),
        (vec!["reset", "--json"], "\"status\""),
        (vec!["--json", "reset"], "\"status\""),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
        assert!(stdout.contains(needle), "{args:?}: {stdout}");
    }

    // Refusals under global --json are JSON documents too.
    for (args, want) in [
        (vec!["--json", "patch", "--target", "FFFF", "a.rs", "x"], 2),
        (vec!["--json", "sync", "inspect", "missing.bundle"], 1),
        (vec!["--json", "init", "."], 1),
        (vec!["--json", "profile", "--profile", "bogus"], 2),
        (vec!["--json", "prompt", "x", "--mode", "bogus"], 2),
        (vec!["--json", "graph", "path", "a.rs", "b.rs"], 1),
        (vec!["graph", "--json", "path", "a.rs", "b.rs"], 1),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, want, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("\"status\": \"error\"")
                || stdout.contains("\"status\":\"error\"")
                || stdout.contains("\"found\": false")
                || stdout.contains("\"error\":"),
            "{args:?} must refuse in JSON: {stdout} {stderr}"
        );
    }

    // Commands with no JSON shape in that position refuse
    // instead of silently running in prose.
    for args in [
        vec!["--json", "run", "--offline-mock"],
        vec!["--json", "tui"],
        vec!["--json", "mcp"],
        vec!["--json", "chat"],
        vec!["--json", "chat", "handoff", "nope"],
        vec!["--json", "agent", "roles"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
            "{args:?} must refuse in JSON: {stdout} {stderr}"
        );
        assert!(!stdout.contains("OFFLINE MOCK"), "{args:?}: {stdout}");
    }

    // --summary binds only alone; combined it refuses instead
    // of silently dropping one flag.
    let (code, stdout, _) = run_cli_full(&base, &["--summary"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("Wave Report"), "{stdout}");
    let (code, _, stderr) = run_cli_full(&base, &["--summary", "doctor"]);
    assert_eq!(code, 2, "{stderr}");
    let (code, stdout, _) = run_cli_full(&base, &["--json", "--summary"]);
    assert_eq!(code, 2, "{stdout}");
    assert!(
        stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
        "{stdout}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn subcommand_flags_bind_or_refuse_never_silently_drop() {
    // ADR-341: contradictory subcommand flags used to drop one
    // silently and exit 0: export-diagram --out beside --check
    // never wrote the out file, graph --resolved beside
    // export-diagram resolved nothing, patch --list dropped its
    // --target and replacement (yet demanded a dummy --target),
    // and chat list/show/handoff dropped --model, --judge-model,
    // --continue and an explicit --lang.
    let base = std::env::temp_dir().join(format!("va-flag-bind-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(base.join("code.rs"), "fn main() {}\n").unwrap();
    std::fs::write(
        base.join("Cargo.toml"),
        "[workspace]\nmembers = [\".\"]\n\n[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\ndescription = \"demo\"\n",
    )
    .unwrap();

    // Survivors: each flag alone still binds.
    let (code, _, stderr) =
        run_cli_full(&base, &["graph", "export-diagram", "--out", "diagram.json"]);
    assert_eq!(code, 0, "{stderr}");
    assert!(base.join("diagram.json").is_file());
    let (code, stdout, _) = run_cli_full(
        &base,
        &["graph", "export-diagram", "--check", "diagram.json"],
    );
    assert_eq!(code, 0, "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["patch", "code.rs", "--list"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("lines"), "{stdout}");
    let (code, _, stderr) = run_cli_full(&base, &["chat", "list"]);
    assert_eq!(code, 0, "{stderr}");

    // Contradictions refuse at exit 2 naming the dropped flag,
    // and nothing is written or patched.
    for (args, needle) in [
        (
            vec![
                "graph",
                "export-diagram",
                "--out",
                "never.json",
                "--check",
                "diagram.json",
            ],
            "--out",
        ),
        (
            vec![
                "graph",
                "--resolved",
                "export-diagram",
                "--check",
                "diagram.json",
            ],
            "--resolved",
        ),
        (
            vec![
                "patch",
                "code.rs",
                "--list",
                "--target",
                "ABCD",
                "fn other() {}",
            ],
            "--list",
        ),
        (vec!["chat", "--model", "some-model", "list"], "--model"),
        (
            vec!["chat", "--judge-model", "some-model", "list"],
            "--judge-model",
        ),
        (vec!["chat", "--continue", "abc123", "list"], "--continue"),
        (vec!["chat", "--lang", "rust", "list"], "--lang"),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(needle) || stderr.contains(needle),
            "{args:?} must name {needle}: {stdout} {stderr}"
        );
    }
    assert!(!base.join("never.json").exists());
    assert_eq!(
        std::fs::read_to_string(base.join("code.rs")).unwrap(),
        "fn main() {}\n"
    );

    // A JSON-promised refusal stays JSON.
    let (code, stdout, _) = run_cli_full(
        &base,
        &[
            "graph",
            "--json",
            "export-diagram",
            "--out",
            "never2.json",
            "--check",
            "diagram.json",
        ],
    );
    assert_eq!(code, 2, "{stdout}");
    assert!(
        stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
        "{stdout}"
    );
    assert!(!base.join("never2.json").exists());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn numeric_bounds_bind_or_refuse_never_reinterpret() {
    // ADR-342: stated bounds used to reinterpret silently:
    // repomap --max-tokens 0 rendered at the 2048 default, the
    // JSON map ignored --max-tokens and --priority entirely, a
    // huge budget overflowed the char-limit multiply, graph
    // path clamped --max-hops into 1..=8, and chat handoff
    // --max-bytes 0 printed nothing at exit 0.
    let base = std::env::temp_dir().join(format!("va-numeric-bounds-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(
        base.join("code.rs"),
        "pub fn alpha() {}\npub fn beta() { alpha(); }\n",
    )
    .unwrap();

    // Survivors: in-range bounds bind, a huge budget is a
    // budget (saturating), not a panic or a wrapped small one.
    for args in [
        vec!["repomap", "--max-tokens", "64"],
        vec!["repomap", "--max-tokens", "18446744073709551615"],
        vec!["repomap", "--json"],
        vec![
            "graph",
            "--json",
            "path",
            "alpha",
            "alpha",
            "--max-hops",
            "8",
        ],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
    }

    for (args, needle) in [
        (vec!["repomap", "--max-tokens", "0"], "--max-tokens"),
        (
            vec!["repomap", "--json", "--max-tokens", "10"],
            "--max-tokens",
        ),
        (
            vec!["repomap", "--json", "--full", "--priority", "code.rs"],
            "--priority",
        ),
        (
            vec!["repomap", "--full", "--max-tokens", "10"],
            "--max-tokens",
        ),
        (
            vec![
                "graph",
                "--json",
                "path",
                "beta",
                "alpha",
                "--max-hops",
                "0",
            ],
            "--max-hops",
        ),
        (
            vec![
                "graph",
                "--json",
                "path",
                "beta",
                "alpha",
                "--max-hops",
                "99",
            ],
            "--max-hops",
        ),
        (
            vec!["chat", "handoff", "nope", "--max-bytes", "0"],
            "--max-bytes",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(needle) || stderr.contains(needle),
            "{args:?} must name {needle}: {stdout} {stderr}"
        );
    }
    // JSON-promised bound refusals stay JSON.
    let (code, stdout, _) = run_cli_full(&base, &["repomap", "--json", "--max-tokens", "0"]);
    assert_eq!(code, 2, "{stdout}");
    assert!(
        stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
        "{stdout}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn repomap_json_bounded_by_default_full_exact() {
    // ADR-639: `repomap --json` returned every block and
    // symbol of every file (10,742,142 stdout bytes on this
    // repo) while the text rendering beside it was already
    // token-budgeted. The default document now fits 8192
    // pretty-printed bytes with the omission counted and the
    // exact retrieval named; --full is the exact document,
    // --full without --json the exact text rendering, and a
    // small map is byte-identical either way.
    let base = std::env::temp_dir().join(format!("va-repomap-bounded-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("src")).unwrap();
    for i in 0..201 {
        let mut content = String::new();
        for j in 0..40 {
            content.push_str(&format!(
                "pub fn func_{i}_{j}(x: i32) -> i32 {{ x + {j} }}\n"
            ));
        }
        std::fs::write(base.join(format!("src/mod{i:03}.rs")), content).unwrap();
    }

    let (code, stdout, stderr) = run_cli_full(&base, &["repomap", "--json"]);
    assert_eq!(code, 0, "{stderr}");
    assert!(
        stdout.len() <= 8192 + 1,
        "default document is {} stdout bytes",
        stdout.len()
    );
    assert!(stdout.contains("\"document_omitted\""), "{stdout}");
    assert!(
        stdout.contains("vibe-assembly repomap --json --full"),
        "{stdout}"
    );
    assert!(stdout.contains("\"files\": 201"), "{stdout}");

    // A stated priority binds in the bounded document: the
    // priority file keeps its full entry.
    let (code, stdout, stderr) =
        run_cli_full(&base, &["repomap", "--json", "--priority", "src/mod200.rs"]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.len() <= 8192 + 1, "{}", stdout.len());
    assert!(stdout.contains("func_200_0"), "{stdout}");

    // --full is exact: every file, no omission accounting.
    let (code, stdout, stderr) = run_cli_full(&base, &["repomap", "--json", "--full"]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.len() > 8192, "{}", stdout.len());
    assert!(stdout.contains("mod200.rs"), "full map truncated");
    assert!(!stdout.contains("document_omitted"), "full map bounded");

    // --full without --json is the exact text rendering.
    let (code, stdout, stderr) = run_cli_full(&base, &["repomap", "--full"]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("func_200_39"), "full text truncated");
    assert!(stdout.len() > 8192, "{}", stdout.len());

    // Small map: default and --full byte-identical.
    let small = base.join("small");
    std::fs::create_dir_all(&small).unwrap();
    std::fs::write(small.join("lib.rs"), "pub fn a() {}\n").unwrap();
    let (code, default_out, stderr) = run_cli_full(&small, &["repomap", "--json"]);
    assert_eq!(code, 0, "{stderr}");
    let (code, full_out, stderr) = run_cli_full(&small, &["repomap", "--json", "--full"]);
    assert_eq!(code, 0, "{stderr}");
    // Byte-identical apart from the scan stamps two separate
    // processes state.
    let unstamped = |text: &str| {
        text.lines()
            .filter(|line| !line.contains("_at_ms"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(unstamped(&default_out), unstamped(&full_out));
    assert!(!default_out.contains("document_omitted"), "{default_out}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn run_prompt_flags_bind_or_refuse_never_silently_drop() {
    // ADR-344: run/prompt dropped stated flags and empty tasks
    // silently at exit 0: prompt "" and run --prompt "" executed
    // the mock (the agent surface refuses an empty task), the
    // run plan preview ignored --model/--judge-model/--prompt
    // and an explicit --mode/--lang/--effort while reporting
    // ready, --offline-mock ignored a pinned model/judge/effort
    // (and prompt JSON still reported the pinned judge), and
    // prompt --mode chat ignored --judge-model and an explicit
    // --max-steps on its single read-only ask.
    let base = std::env::temp_dir().join(format!("va-run-prompt-bind-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    // Survivors: each flag in a binding position still binds.
    for args in [
        vec!["run", "--stream-jsonl"],
        vec!["run", "--offline-mock", "--prompt", "hi", "--stream-jsonl"],
        vec!["prompt", "hi", "--offline-mock", "--json"],
        vec!["prompt", "hi", "--mode", "chat", "--offline-mock", "--json"],
        vec![
            "prompt",
            "hi",
            "--offline-mock",
            "--max-steps",
            "1",
            "--json",
        ],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
    }

    for (args, needle) in [
        (vec!["prompt", "", "--offline-mock", "--json"], "empty"),
        (vec!["prompt", "   ", "--offline-mock", "--json"], "empty"),
        (
            vec!["run", "--offline-mock", "--prompt", "", "--stream-jsonl"],
            "--prompt",
        ),
        (
            vec!["run", "--model", "pinned", "--stream-jsonl"],
            "--model",
        ),
        (
            vec!["run", "--judge-model", "pinned", "--stream-jsonl"],
            "--judge-model",
        ),
        (
            vec!["run", "--prompt", "do it", "--stream-jsonl"],
            "--prompt",
        ),
        (vec!["run", "--mode", "chat", "--stream-jsonl"], "--mode"),
        (vec!["run", "--lang", "rust", "--stream-jsonl"], "--lang"),
        (
            vec!["run", "--effort", "high", "--stream-jsonl"],
            "--effort",
        ),
        (
            vec![
                "run",
                "--offline-mock",
                "--model",
                "pinned",
                "--prompt",
                "hi",
                "--stream-jsonl",
            ],
            "--model",
        ),
        (
            vec![
                "prompt",
                "hi",
                "--offline-mock",
                "--judge-model",
                "pinned",
                "--json",
            ],
            "--judge-model",
        ),
        (
            vec![
                "prompt",
                "hi",
                "--offline-mock",
                "--effort",
                "high",
                "--json",
            ],
            "--effort",
        ),
        (
            vec![
                "prompt",
                "hi",
                "--mode",
                "chat",
                "--judge-model",
                "pinned",
                "--json",
            ],
            "--judge-model",
        ),
        (
            vec![
                "prompt",
                "hi",
                "--mode",
                "chat",
                "--offline-mock",
                "--max-steps",
                "1",
                "--json",
            ],
            "--max-steps",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(needle) || stderr.contains(needle),
            "{args:?} must name {needle}: {stdout} {stderr}"
        );
        // A JSON-promised refusal stays JSON.
        assert!(
            stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
            "{args:?}: {stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn recursive_and_tournament_refuse_where_they_cannot_bind() {
    // ADR-464: --recursive-k ran its contrastive probes before
    // dispatch in every run shape: the plan preview, which
    // states nothing executes, executed the workspace
    // verification command three times, recorded a lesson, and
    // persisted the session; the offline mock, a deterministic
    // no-op smoke run, did the same; and beside --stream-jsonl
    // its prose summary line landed on stdout ahead of the
    // JSONL events, corrupting the stream a machine caller
    // parses line by line. --tournament beside --offline-mock
    // was silently dropped: the mock is one deterministic step
    // and forks no branches. Execution-only flags refuse
    // where they cannot bind, like the ADR-344 set.
    let base = std::env::temp_dir().join(format!("va-recursive-bind-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    for (args, needle) in [
        (vec!["run", "--recursive-k", "1"], "--recursive-k"),
        (
            vec!["run", "--recursive-k", "1", "--stream-jsonl"],
            "--recursive-k",
        ),
        (
            vec![
                "run",
                "--offline-mock",
                "--recursive-k",
                "1",
                "--prompt",
                "hi",
            ],
            "--recursive-k",
        ),
        (
            vec![
                "run",
                "--offline-mock",
                "--stream-jsonl",
                "--recursive-k",
                "1",
                "--prompt",
                "hi",
            ],
            "--recursive-k",
        ),
        (
            vec![
                "run",
                "--live",
                "--stream-jsonl",
                "--recursive-k",
                "1",
                "--prompt",
                "hi",
            ],
            "--recursive-k",
        ),
        (
            vec!["run", "--offline-mock", "--tournament", "--prompt", "hi"],
            "--tournament",
        ),
        (
            vec![
                "run",
                "--offline-mock",
                "--stream-jsonl",
                "--tournament",
                "--prompt",
                "hi",
            ],
            "--tournament",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(needle) || stderr.contains(needle),
            "{args:?} must name {needle}: {stdout} {stderr}"
        );
        assert!(
            !stdout.contains("probes="),
            "{args:?} must not run probes: {stdout}"
        );
        if args.contains(&"--stream-jsonl") {
            assert!(
                stdout.contains("\"status\":\"error\"") || stdout.contains("\"status\": \"error\""),
                "{args:?} refusal stays JSON: {stdout}"
            );
        }
    }
    // No refused shape executed a probe: the session and
    // experience records a probe persists were never created.
    assert!(!base.join(".ai/session.jsonl").exists());
    assert!(!base.join(".ai/EXPERIENCE.md").exists());

    // Survivors: tournament still binds in the plan preview
    // (it renders as plan state) and the plain mock still runs.
    let (code, stdout, stderr) = run_cli_full(&base, &["run", "--tournament"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("Tournament Mode: ACTIVE"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["run", "--offline-mock", "--prompt", "hi"]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn explicit_root_binds_or_refuses_never_silently_drops() {
    // ADR-346: a stated --root naming a missing directory or a
    // file was silently reinterpreted by the commands that fall
    // back to the start path: graph/repomap reported an empty
    // project at exit 0, harness inspect reported pristine
    // defaults, up reported ready, and agent roles reported an
    // empty map, while blocks/patch/sync inspect ignored even a
    // valid --root and read or patched the cwd file instead of
    // the file under the stated root.
    let base = std::env::temp_dir().join(format!("va-root-bind-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("other")).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(base.join("code.rs"), "fn main() {}\n").unwrap();
    std::fs::write(base.join("other/code.rs"), "fn other() {}\n").unwrap();
    std::fs::write(base.join("afile"), "x").unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["sync", "export", "bundle.jsonl", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Survivors: a stated existing root binds, init creates
    // under a stated parent, and the rootless file commands
    // keep reading the cwd path.
    for args in [
        vec!["--root", ".", "graph", "--json"],
        vec!["--root", "other", "repomap", "--json"],
        vec!["blocks", "code.rs", "--json"],
        vec!["sync", "inspect", "bundle.jsonl", "--json"],
        vec!["--root", "newparent", "init", "proj", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
    }
    assert!(base.join("newparent/proj/.ai").is_dir());
    // A relative file path beside a stated root resolves
    // under that root, not the cwd: blocks and patch list the
    // other directory's file, and sync inspect reads the
    // bundle copy placed there.
    std::fs::copy(base.join("bundle.jsonl"), base.join("other/bundle.jsonl")).unwrap();
    for args in [
        vec!["--root", "other", "blocks", "code.rs", "--json"],
        vec!["patch", "code.rs", "--list", "--root", "other", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
        assert!(stdout.contains("fn other"), "{args:?}: {stdout}");
    }
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "--root",
            "other",
            "sync",
            "inspect",
            "bundle.jsonl",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");

    // A stated root that is not an existing directory refuses
    // at exit 2 (the delegated agent surface keeps its exit 1),
    // in JSON where a document was promised.
    for (args, want) in [
        (vec!["--root", "nope", "graph", "--json"], 2),
        (vec!["--root", "afile", "repomap", "--json"], 2),
        (vec!["--root", "nope", "harness", "inspect", "--json"], 2),
        (vec!["--root", "nope", "up", "--json"], 2),
        (vec!["--root", "nope", "profile", "--json"], 2),
        (
            vec!["--root", "nope", "computer-use", "policy", "--json"],
            2,
        ),
        (
            vec!["--root", "nope", "diagnose", "--json", "--command", "true"],
            2,
        ),
        (vec!["--root", "nope", "status", "--json"], 2),
        (vec!["--root", "nope", "agent", "roles", "--json"], 1),
        (vec!["--root", "nope", "blocks", "code.rs", "--json"], 2),
        (
            vec!["patch", "code.rs", "--list", "--root", "nope", "--json"],
            2,
        ),
        (
            vec![
                "--root",
                "nope",
                "sync",
                "inspect",
                "bundle.jsonl",
                "--json",
            ],
            2,
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, want, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("--root") || stderr.contains("--root"),
            "{args:?} must name --root: {stdout} {stderr}"
        );
        assert!(
            stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
            "{args:?}: {stdout}"
        );
    }
    // The MCP server refuses a missing root before speaking
    // stdio, in prose (no JSON document was promised).
    let (code, _, stderr) = run_cli_full(&base, &["--root", "nope", "mcp"]);
    assert_eq!(code, 2, "{stderr}");
    assert!(stderr.contains("--root"), "{stderr}");
    // Nothing was patched under either root.
    assert_eq!(
        std::fs::read_to_string(base.join("code.rs")).unwrap(),
        "fn main() {}\n"
    );
    assert_eq!(
        std::fs::read_to_string(base.join("other/code.rs")).unwrap(),
        "fn other() {}\n"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn empty_stated_values_refuse_never_silently_pass_or_drop() {
    // ADR-347: an empty stated value passed or dropped
    // silently: diagnose --command "" ran an empty shell
    // command and reported status ok with no diagnostics at
    // exit 0, a pinned --model "" was dropped for the combo
    // model and the live run proceeded under a model the
    // caller never named, and an empty --router-token beside
    // an offline mock exited 0 with the credential discarded.
    let base = std::env::temp_dir().join(format!("va-empty-values-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    // Survivors: stated non-empty values bind as before.
    // (A non-empty credential beside --offline-mock is no
    // longer a survivor: ADR-353 refuses the discarded
    // credential, covered in agent_cli_test.)
    for args in [
        vec!["diagnose", "--json", "--command", "true"],
        vec!["prompt", "hi", "--offline-mock", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
    }

    // Diagnose first: it is the silent-pass case.
    for (args, want, needle) in [
        (vec!["diagnose", "--json", "--command", ""], 2, "--command"),
        (
            vec!["diagnose", "--json", "--command", "   "],
            2,
            "--command",
        ),
        (
            vec![
                "run",
                "--live",
                "--model",
                "",
                "--prompt",
                "hi",
                "--stream-jsonl",
            ],
            2,
            "--model",
        ),
        (
            vec!["prompt", "hi", "--mode", "chat", "--model", " ", "--json"],
            2,
            "--model",
        ),
        (
            vec!["prompt", "hi", "--judge-model", "", "--json"],
            2,
            "--judge-model",
        ),
        (vec!["chat", "--judge-model", ""], 2, "--judge-model"),
        (vec!["tui", "--model", ""], 2, "--model"),
        (
            vec![
                "agent",
                "run",
                "--task",
                "hi",
                "--offline-mock",
                "--router-token",
                "",
                "--json",
            ],
            1,
            "--router-token",
        ),
        (
            vec![
                "agent",
                "run",
                "--task",
                "hi",
                "--offline-mock",
                "--router-api-key",
                " ",
                "--json",
            ],
            1,
            "--router-api-key",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, want, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(needle) || stderr.contains(needle),
            "{args:?} must name {needle}: {stdout} {stderr}"
        );
        assert!(
            stdout.contains("empty") || stderr.contains("empty"),
            "{args:?} must state the value is empty: {stdout} {stderr}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn relative_path_arguments_bind_to_stated_root_never_cwd() {
    // ADR-349: ADR-346 bound blocks/patch/sync paths to a
    // stated --root, but the other relative path arguments
    // still resolved from the cwd: graph export-diagram
    // --out wrote the cwd file and --check compared it (a
    // drift check passing on a file the stated workspace
    // never had), computer-use dry-run simulated the cwd
    // plan (the live twin would execute it), delegated
    // agent plan-create read the cwd plan file, and init
    // --templates-dir copied the cwd template.
    let base = std::env::temp_dir().join(format!("va-root-paths-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for args in [vec!["init", "."], vec!["init", "other"]] {
        let (code, _, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stderr}");
    }
    // Cwd decoys beside the stated root's real files.
    let target = r#"{"app_name":"TestApp","window_title":"Doc","domain":null,"field_hint":null,"is_password_or_payment":false}"#;
    std::fs::write(
        base.join("plan.json"),
        format!(
            r#"{{"target":{target},"policy":{{"allowed_apps":["TestApp"]}},"actions":[{{"type":"click","button":"left","x":10,"y":10}}]}}"#
        ),
    )
    .unwrap();
    std::fs::write(
        base.join("other/plan.json"),
        format!(
            r#"{{"target":{target},"policy":{{"allowed_apps":["TestApp"]}},"actions":[{{"type":"screenshot"}}]}}"#
        ),
    )
    .unwrap();
    std::fs::write(
        base.join("task-plan.json"),
        r#"{"steps":[{"role":"code","task":"cwd task"}]}"#,
    )
    .unwrap();
    std::fs::write(
        base.join("other/task-plan.json"),
        r#"{"steps":[{"role":"code","task":"other task"}]}"#,
    )
    .unwrap();
    std::fs::create_dir_all(base.join("tpl/starter/app")).unwrap();
    std::fs::create_dir_all(base.join("other/tpl/starter/app")).unwrap();
    std::fs::write(base.join("tpl/starter/app/marker.txt"), "cwd").unwrap();
    std::fs::write(base.join("other/tpl/starter/app/marker.txt"), "other").unwrap();
    // The stated root is a real Cargo workspace so the
    // diagram export has manifests to read.
    std::fs::create_dir_all(base.join("other/crates/a")).unwrap();
    std::fs::write(
        base.join("other/Cargo.toml"),
        "[workspace]\nmembers = [\"crates/a\"]\n",
    )
    .unwrap();
    std::fs::write(
        base.join("other/crates/a/Cargo.toml"),
        "[package]\nname = \"a\"\ndescription = \"x\"\n",
    )
    .unwrap();

    // The dry-run simulates the stated root's plan, not the
    // cwd decoy (mutating, would need approval).
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "--root",
            "other",
            "computer-use",
            "dry-run",
            "plan.json",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"verdict\": \"allowed\""), "{stdout}");
    assert!(stdout.contains("\"executed\": 1"), "{stdout}");

    // Export writes under the stated root; the cwd file is
    // never created, and --check compares the root's file:
    // a correct cwd copy cannot mask drift in the root.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "--root",
            "other",
            "graph",
            "--json",
            "export-diagram",
            "--out",
            "diagram.json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(base.join("other/diagram.json").is_file(), "{stdout}");
    assert!(!base.join("diagram.json").exists(), "{stdout}");
    std::fs::copy(base.join("other/diagram.json"), base.join("diagram.json")).unwrap();
    std::fs::write(base.join("other/diagram.json"), "drift").unwrap();
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "--root",
            "other",
            "graph",
            "--json",
            "export-diagram",
            "--check",
            "diagram.json",
        ],
    );
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("drift"), "{stdout}");
    std::fs::copy(base.join("diagram.json"), base.join("other/diagram.json")).unwrap();
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "--root",
            "other",
            "graph",
            "--json",
            "export-diagram",
            "--check",
            "diagram.json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");

    // The delegated agent surface reads the stated root's
    // plan file, not the cwd decoy.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "--root",
            "other",
            "agent",
            "plan-create",
            "--file",
            "task-plan.json",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("other task"), "{stdout}");
    assert!(!stdout.contains("cwd task"), "{stdout}");

    // Init copies the template from under its stated parent.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "--root",
            "other",
            "init",
            "proj2",
            "--template",
            "starter",
            "--templates-dir",
            "tpl",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(
        std::fs::read_to_string(base.join("other/proj2/app/marker.txt")).unwrap(),
        "other"
    );

    // Survivors: without a stated root the cwd path binds as
    // before, and an absolute path stands as given.
    let (code, stdout, stderr) =
        run_cli_full(&base, &["computer-use", "dry-run", "plan.json", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("needs_approval"), "{stdout}");
    let absolute = base.join("other/plan.json");
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "--root",
            "other",
            "computer-use",
            "dry-run",
            absolute.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"executed\": 1"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn empty_record_values_refuse_never_falsify_the_record() {
    // ADR-350: the empty-value census ADR-347 left behind.
    // A stated empty record value was written as if it were
    // the record: session compact --summary "" replaced the
    // range with an empty summary at exit 0, session fork
    // --reason "" and agent plan-cancel --reason "" recorded
    // an empty reason instead of the default, plan-step
    // --summary "" marked an external step done with no
    // account of what was done, --files-touched "" recorded
    // no files, computer-use live --approver "" would write
    // an empty approver into the audit log, and agent eval
    // --only "" filtered to zero fixtures and died naming
    // the fixtures dir instead of the empty flag.
    let base = std::env::temp_dir().join(format!("va-empty-record-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    // Seed a two-node trajectory (legacy label lines).
    // Reseed before each mutation: a persisted legacy node
    // does not reload under the modern integrity check.
    let seed_session = |base: &Path| {
        std::fs::write(
            base.join(".ai/session.jsonl"),
            "{\"id\":1,\"parents\":[],\"label\":\"prompt\",\"content_hash\":0,\"state_hash\":0}\n{\"id\":2,\"parents\":[1],\"label\":\"thought\",\"content_hash\":0,\"state_hash\":0}\n",
        )
        .unwrap();
    };

    // Survivors: stated non-empty record values bind.
    for args in [
        vec![
            "session",
            "compact",
            "--from",
            "1",
            "--to",
            "2",
            "--summary",
            "kept",
            "--json",
        ],
        vec!["session", "fork", "1", "--reason", "why", "--json"],
    ] {
        seed_session(&base);
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
    }
    seed_session(&base);
    let session_before = std::fs::read_to_string(base.join(".ai/session.jsonl")).unwrap();

    for (args, want, needle) in [
        (
            vec![
                "session",
                "compact",
                "--from",
                "1",
                "--to",
                "2",
                "--summary",
                "",
                "--json",
            ],
            2,
            "--summary",
        ),
        (
            vec![
                "session",
                "compact",
                "--from",
                "1",
                "--to",
                "2",
                "--summary",
                "  ",
                "--json",
            ],
            2,
            "--summary",
        ),
        (
            vec!["session", "fork", "1", "--reason", "", "--json"],
            2,
            "--reason",
        ),
        (
            vec!["session", "fork", "1", "--reason", " ", "--json"],
            2,
            "--reason",
        ),
        (
            vec![
                "computer-use",
                "live",
                "missing-plan.json",
                "--enable-live",
                "--allow-app",
                "TestApp",
                "--approver",
                "",
                "--json",
            ],
            1,
            "--approver",
        ),
        (vec!["agent", "eval", "--only", "", "--json"], 1, "--only"),
        (
            vec!["agent", "eval", "--only", " , ", "--json"],
            1,
            "--only",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, want, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(needle) || stderr.contains(needle),
            "{args:?} must name {needle}: {stdout} {stderr}"
        );
        assert!(
            stdout.contains("empty") || stderr.contains("empty"),
            "{args:?} must state the value is empty: {stdout} {stderr}"
        );
    }
    // No refused compaction or fork touched the trajectory.
    assert_eq!(
        std::fs::read_to_string(base.join(".ai/session.jsonl")).unwrap(),
        session_before
    );

    // An external plan step pauses for the caller; its
    // outcome record refuses empty stated values, then a
    // stated outcome binds.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "agent",
            "roles-set",
            "--role",
            "code",
            "--external",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    let make_plan = |task: &str| -> String {
        let steps = format!(r#"[{{"role":"code","task":"{task}"}}]"#);
        let (code, stdout, stderr) = run_cli_full(
            &base,
            &["agent", "plan-create", "--steps", &steps, "--json"],
        );
        assert_eq!(code, 0, "{stdout} {stderr}");
        let start = stdout
            .find("\"plan_id\": \"plan-")
            .map(|i| i + "\"plan_id\": \"".len())
            .expect("plan id in output");
        stdout[start..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect()
    };
    let plan_id = make_plan("caller step");
    let (code, stdout, stderr) = run_cli_full(&base, &["agent", "plan-run", &plan_id, "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    for (args, needle) in [
        (
            vec![
                "agent",
                "plan-step",
                plan_id.as_str(),
                "--summary",
                "",
                "--json",
            ],
            "--summary",
        ),
        (
            vec![
                "agent",
                "plan-step",
                plan_id.as_str(),
                "--summary",
                "did it",
                "--files-touched",
                "",
                "--json",
            ],
            "--files-touched",
        ),
        (
            vec![
                "agent",
                "plan-step",
                plan_id.as_str(),
                "--summary",
                "did it",
                "--files-touched",
                " , ",
                "--json",
            ],
            "--files-touched",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(needle) && stdout.contains("empty"),
            "{args:?} must name {needle} as empty: {stdout} {stderr}"
        );
    }
    // The step is still waiting after the refusals.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "agent",
            "plan-step",
            &plan_id,
            "--summary",
            "did it",
            "--files-touched",
            "a.rs",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"status\": \"done\""), "{stdout}");
    assert!(stdout.contains("a.rs"), "{stdout}");

    let cancel_id = make_plan("cancel me");
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &["agent", "plan-cancel", &cancel_id, "--reason", "", "--json"],
    );
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(
        stdout.contains("empty"),
        "cancel refusal must state the reason is empty: {stdout} {stderr}"
    );
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "agent",
            "plan-cancel",
            &cancel_id,
            "--reason",
            "stop",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn repomap_priority_binds_or_refuses_never_silently_drops() {
    // A stated --priority that matched no scanned file used to
    // drop silently at exit 0: a typo, an absolute path under
    // the root, a directory, and an escaping path all rendered
    // the unprioritised map while the caller believed the file
    // was emphasized (the repomap --priority residual ADR-349
    // named). A priority must bind to a scanned file or refuse
    // by name.
    let base = std::env::temp_dir().join(format!("va-repomap-priority-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("sub")).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(base.join("aaa.rs"), "pub fn aaa() {}\n").unwrap();
    std::fs::write(base.join("zzz.rs"), "pub fn zzz() {}\n").unwrap();

    // Survivors bind: root-relative, ./-prefixed, lexically
    // normalised, and absolute-under-root spellings all put
    // zzz.rs ahead of the alphabetical aaa.rs.
    let absolute = base.join("zzz.rs").to_string_lossy().to_string();
    for priority in ["zzz.rs", "./zzz.rs", "sub/../zzz.rs", absolute.as_str()] {
        let (code, stdout, stderr) = run_cli_full(&base, &["repomap", "--priority", priority]);
        assert_eq!(code, 0, "{priority}: {stdout} {stderr}");
        let zzz = stdout.find("zzz.rs").expect("zzz.rs in map");
        let aaa = stdout.find("aaa.rs").expect("aaa.rs in map");
        assert!(zzz < aaa, "{priority} must bind: {stdout}");
    }
    // Beside a stated --root the priority is root-relative,
    // never cwd-relative (ADR-349).
    let parent = base.parent().unwrap();
    let leaf = base.file_name().unwrap().to_string_lossy().to_string();
    let (code, stdout, stderr) = run_cli_full(
        parent,
        &["--root", &leaf, "repomap", "--priority", "zzz.rs"],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.find("zzz.rs").unwrap() < stdout.find("aaa.rs").unwrap(),
        "{stdout}"
    );

    // Refusals name the stated value and exit 2; a partial
    // list refuses whole rather than honouring the good half.
    let outside = parent.join("va-priority-outside.rs");
    let outside = outside.to_string_lossy().to_string();
    for priority in ["typo.rs", "", "sub", "../zzz.rs", outside.as_str()] {
        let (code, stdout, stderr) = run_cli_full(&base, &["repomap", "--priority", priority]);
        assert_eq!(code, 2, "{priority:?}: {stdout} {stderr}");
        assert!(
            stderr.contains("--priority") && stderr.contains(priority),
            "{priority:?} must be named: {stdout} {stderr}"
        );
    }
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &["repomap", "--priority", "zzz.rs", "--priority", "typo.rs"],
    );
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stderr.contains("typo.rs"), "{stdout} {stderr}");

    let _ = std::fs::remove_dir_all(&base);
}

fn run_cli_env(cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> (i32, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"));
    command
        .args(args)
        .current_dir(cwd)
        .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
        .env_remove("VIBE_LOCAL_HOST")
        .env_remove("VIBE_LOCAL_PORT")
        .env_remove("VIBE_LOCAL_DISCOVERY_PORT");
    for (key, value) in env {
        command.env(key, value);
    }
    let output = command.output().expect("run vibe-assembly");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

#[test]
fn doctor_fails_stated_local_config_that_cannot_bind() {
    // Wave 272 hostile hunt: a stated-but-invalid Vibe Local or
    // LAN discovery value rendered as a passing doctor check
    // (ok:true, failures:0, exit 0) with "configuration invalid"
    // buried in the detail, while a malformed Router endpoint
    // in the same report already failed its check. An absent
    // optional node stays a pass; a stated value that cannot
    // bind must fail by name.
    let base = std::env::temp_dir().join(format!("va-doctor-local-env-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Survivor: no stated local config, dead Router. The
    // optional node is absent, which is a pass, and doctor
    // still exits 0 with the start_router next action.
    let (code, stdout, _) = run_cli_env(&base, &["doctor", "--json"], &[]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    assert!(stdout.contains("\"failed\": false"), "{stdout}");

    for (env, check_name, var_name) in [
        (
            vec![("VIBE_LOCAL_PORT", "2013O")],
            "Vibe Local inference node",
            "VIBE_LOCAL_PORT",
        ),
        (
            vec![("VIBE_LOCAL_HOST", "evil.com/path")],
            "Vibe Local inference node",
            "VIBE_LOCAL_HOST",
        ),
        (
            vec![("VIBE_LOCAL_DISCOVERY_PORT", "bogus")],
            "LAN discovery",
            "VIBE_LOCAL_DISCOVERY_PORT",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_env(&base, &["doctor", "--json"], &env);
        assert_eq!(code, 2, "{env:?}: {stdout} {stderr}");
        assert!(stdout.contains("\"failed\": true"), "{env:?}: {stdout}");
        assert!(stdout.contains("\"failures\": 1"), "{env:?}: {stdout}");
        assert!(
            stdout.contains(&format!("\"name\": \"{check_name}\"")),
            "{env:?}: {stdout}"
        );
        assert!(stdout.contains(var_name), "{env:?}: {stdout}");
        assert!(
            stdout.contains("\"next_action\": \"fix_doctor_checks\""),
            "{env:?}: {stdout}"
        );
    }

    // Both stated values invalid at once: two failed checks,
    // and the human report marks them with the failure glyph.
    let both = [
        ("VIBE_LOCAL_PORT", "2013O"),
        ("VIBE_LOCAL_DISCOVERY_PORT", "bogus"),
    ];
    let (code, stdout, _) = run_cli_env(&base, &["doctor", "--json"], &both);
    assert_eq!(code, 2, "{stdout}");
    assert!(stdout.contains("\"failures\": 2"), "{stdout}");
    let (code, stdout, _) = run_cli_env(&base, &["doctor"], &both);
    assert_eq!(code, 2, "{stdout}");
    assert!(stdout.contains('✘'), "{stdout}");
    assert!(stdout.contains("2 issue(s) found"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn shipped_template_init_passes_doctor() {
    // Wave 273 hostile hunt: every shipped template seeded a
    // project_config.md carrying CHANGE_ME_GIT_REMOTE_URL (and
    // a note naming CHANGE_ME_*), so `init -t todo` printed
    // "Next: doctor" and doctor then failed the fresh
    // workspace at exit 2 for a placeholder the template
    // itself had written. The bare init path was already
    // held to passing doctor; the template path was not.
    let base = std::env::temp_dir().join(format!("va-template-doctor-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    // ADR-362: no --templates-dir and no ./templates under
    // the temp base, the installed-binary shape: the shipped
    // starters resolve from the binary itself.
    for template in ["planner", "todo", "website"] {
        let project = format!("{template}-proj");
        let (code, stdout, stderr) = run_cli_full(&base, &["init", &project, "-t", template]);
        assert_eq!(code, 0, "{template}: {stdout} {stderr}");
        assert!(
            base.join(&project).join("app/index.html").is_file(),
            "{template}: starter entry missing"
        );
        let config =
            std::fs::read_to_string(base.join(&project).join(".ai/project_config.md")).unwrap();
        assert!(
            !config.contains("CHANGE_ME_"),
            "{template}: seeded config still carries a placeholder: {config}"
        );
        assert!(
            config.contains(&project),
            "{template}: project name must bind: {config}"
        );
        let (code, stdout, stderr) = run_cli_full(&base, &["--root", &project, "doctor", "--json"]);
        assert_eq!(code, 0, "{template}: {stdout} {stderr}");
        assert!(stdout.contains("\"failures\": 0"), "{template}: {stdout}");
        assert!(stdout.contains("\"failed\": false"), "{template}: {stdout}");
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn init_next_command_binds_the_stated_root() {
    // ADR-376: a stated --root binds where init creates
    // (ADR-346), but the printed next command still named the
    // bare project, so `init demo --root ../b` from a sibling
    // directory prescribed `cd demo` where no demo exists,
    // and `init . --root ../c` prescribed doctor alone in a
    // directory that is not the workspace. The next command
    // must enter the directory init actually created; the
    // plain shape keeps the short form.
    let base = std::env::temp_dir().join(format!("va-init-root-next-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let here = base.join("a");
    let there = base.join("b");
    let inplace = base.join("c");
    std::fs::create_dir_all(&here).unwrap();
    std::fs::create_dir_all(&there).unwrap();
    std::fs::create_dir_all(&inplace).unwrap();

    let (code, stdout, stderr) = run_cli_full(&here, &["--root", "../b", "init", "demo"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(there.join("demo/.ai").is_dir());
    let sep = if cfg!(windows) { "\\" } else { "/" };
    assert!(
        stdout.contains(&format!("cd \"..{sep}b{sep}demo\" && vibe-assembly doctor")),
        "{stdout}"
    );
    assert!(!stdout.contains("`cd demo &&"), "{stdout}");

    // The JSON next_action_detail carries the same command.
    let (code, stdout, stderr) =
        run_cli_full(&here, &["--root", "../b", "init", "demo2", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let json_sep = if cfg!(windows) { "\\\\" } else { "/" };
    assert!(
        stdout.contains(&format!(
            "cd \\\"..{json_sep}b{json_sep}demo2\\\" && vibe-assembly doctor"
        )),
        "{stdout}"
    );

    // In-place init under a stated root elsewhere must enter
    // that directory before doctor, never doctor here.
    let (code, stdout, stderr) = run_cli_full(&here, &["--root", "../c", "init", "."]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(inplace.join(".ai").is_dir());
    assert!(
        stdout.contains(&format!("cd \"..{sep}c\" && vibe-assembly doctor")),
        "{stdout}"
    );

    // A retry against the existing directory prescribes
    // entering the stated target, not the bare name.
    let (code, _, stderr) = run_cli_full(&here, &["--root", "../b", "init", "demo"]);
    assert_eq!(code, 1, "{stderr}");
    assert!(
        stderr.contains(&format!("cd \"../b{sep}demo\"")),
        "{stderr}"
    );
    assert!(!stderr.contains("`cd demo`"), "{stderr}");

    // The plain shape and a root naming the cwd keep the
    // short exact command.
    let (code, stdout, stderr) = run_cli_full(&here, &["init", "plain"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.contains("cd plain && vibe-assembly doctor"),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_full(&here, &["--root", ".", "init", "dotted"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.contains("cd dotted && vibe-assembly doctor"),
        "{stdout}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn doctor_fails_stated_model_config_that_cannot_bind() {
    // Wave 294 hostile hunt: doctor judged the ticket contract
    // and stated environment values, but never the stated model
    // configuration files a run binds. Measured on the shipped
    // binary: a garbage .ai/agent_roles.json, a YAML-style
    // `boss: some-model` combo line, and a garbage
    // .ai/model_knowledge.json each left the human doctor at
    // "Workspace files are healthy" exit 0, and the agent
    // doctor passed the combo and knowledge shapes beside its
    // role-map check, while `models` and `agent roles` refused
    // the same files. A stated file that cannot bind must fail
    // doctor by name on both surfaces; an absent file keeps the
    // default pass.
    let base = std::env::temp_dir().join(format!("va-doctor-model-config-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let ai = base.join(".ai");
    let seeded_combo = std::fs::read_to_string(ai.join("model_combo.txt")).unwrap();
    let seeded_knowledge = std::fs::read_to_string(ai.join("model_knowledge.json")).unwrap();

    // Survivor: the seeded workspace passes both doctors on
    // every model-config check.
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    let (_, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    for check in ["model_combo_valid", "model_knowledge_valid"] {
        assert!(
            stdout.contains(&format!("\"name\":\"{check}\",\"status\":\"pass\"")),
            "{check}: {stdout}"
        );
    }

    // Each stated file broken in turn fails the human doctor
    // with exactly one failure naming the file, and the agent
    // doctor fails its matching check.
    for (file, body, human_name, agent_check) in [
        (
            "agent_roles.json",
            "not json",
            ".ai/agent_roles.json valid",
            "role_map_valid",
        ),
        (
            "model_combo.txt",
            "boss: some-model\n",
            ".ai/model_combo.txt valid",
            "model_combo_valid",
        ),
        (
            "model_combo.txt",
            "# only a comment\n",
            ".ai/model_combo.txt valid",
            "model_combo_valid",
        ),
        (
            "model_knowledge.json",
            "garbage",
            ".ai/model_knowledge.json valid",
            "model_knowledge_valid",
        ),
    ] {
        std::fs::write(ai.join(file), body).unwrap();
        let (code, stdout, stderr) = run_cli_full(&base, &["doctor", "--json"]);
        assert_eq!(code, 2, "{file}: {stdout} {stderr}");
        assert!(stdout.contains("\"failures\": 1"), "{file}: {stdout}");
        assert!(
            stdout.contains(&format!("\"name\": \"{human_name}\"")),
            "{file}: {stdout}"
        );
        let (_, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
        assert!(
            stdout.contains(&format!("\"name\":\"{agent_check}\",\"status\":\"fail\"")),
            "{file}: {stdout}"
        );
        std::fs::write(ai.join("model_combo.txt"), &seeded_combo).unwrap();
        std::fs::write(ai.join("model_knowledge.json"), &seeded_knowledge).unwrap();
        let _ = std::fs::remove_file(ai.join("agent_roles.json"));
    }

    // Absent stated files keep the default pass on both
    // surfaces: absence is not a stated mistake.
    std::fs::remove_file(ai.join("model_combo.txt")).unwrap();
    std::fs::remove_file(ai.join("model_knowledge.json")).unwrap();
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    let (_, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    for check in ["model_combo_valid", "model_knowledge_valid"] {
        assert!(
            stdout.contains(&format!("\"name\":\"{check}\",\"status\":\"pass\"")),
            "{check}: {stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn doctor_fails_core_contract_files_that_are_not_readable_files() {
    // Wave 296 hostile hunt: the human doctor presence checks
    // for the core contract files used exists(), and the ticket
    // contract consistency check was silently omitted when
    // active_task.md could not be read. Measured on the shipped
    // binary: each of active_task.md, current_state.md, and
    // ticket_contract.md replaced by a directory left doctor at
    // failures 0 exit 0, while `status` refused the same
    // workspace with a contract violation. A core file that is
    // not a readable regular file must fail doctor by name.
    let base = std::env::temp_dir().join(format!("va-doctor-core-files-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let ai = base.join(".ai");

    // Survivor: the seeded workspace passes.
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");

    // Each core file replaced by a directory fails exactly its
    // own presence check, naming the shape; restoring it passes.
    for file in ["active_task.md", "current_state.md", "ticket_contract.md"] {
        let seeded = std::fs::read_to_string(ai.join(file)).unwrap();
        std::fs::remove_file(ai.join(file)).unwrap();
        std::fs::create_dir(ai.join(file)).unwrap();
        let (code, stdout, stderr) = run_cli_full(&base, &["doctor", "--json"]);
        assert_eq!(code, 2, "{file}: {stdout} {stderr}");
        assert!(
            stdout.contains(&format!("\"name\": \".ai/{file} present\"")),
            "{file}: {stdout}"
        );
        assert!(stdout.contains("not a regular file"), "{file}: {stdout}");
        std::fs::remove_dir(ai.join(file)).unwrap();
        std::fs::write(ai.join(file), seeded).unwrap();
    }

    // A non-UTF8 active_task.md is unreadable to every state
    // surface; doctor must fail it by name, not omit the
    // contract check and pass.
    let seeded = std::fs::read(ai.join("active_task.md")).unwrap();
    std::fs::write(ai.join("active_task.md"), [0xff, 0xfe, 0xfd]).unwrap();
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 2, "{stdout}");
    assert!(
        stdout.contains("\"name\": \".ai/active_task.md present\""),
        "{stdout}"
    );
    std::fs::write(ai.join("active_task.md"), seeded).unwrap();

    // project_config.md as a directory fails naming the shape,
    // never mislabelled as merely missing.
    let seeded = std::fs::read_to_string(ai.join("project_config.md")).unwrap();
    std::fs::remove_file(ai.join("project_config.md")).unwrap();
    std::fs::create_dir(ai.join("project_config.md")).unwrap();
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 2, "{stdout}");
    assert!(stdout.contains("project_config.md"), "{stdout}");
    assert!(stdout.contains("not a regular file"), "{stdout}");
    std::fs::remove_dir(ai.join("project_config.md")).unwrap();
    std::fs::write(ai.join("project_config.md"), seeded).unwrap();

    // Restored workspace passes again.
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn up_fails_stated_local_config_that_cannot_bind() {
    // Wave 297 hostile hunt: ADR-357/360 made both doctors fail
    // a stated VIBE_LOCAL_* value that cannot bind, but `up`
    // still dropped it. Measured on the shipped binary: a
    // malformed VIBE_LOCAL_DISCOVERY_PORT left `up --json` at
    // exit 0 with ready true, lan_workers empty exactly as if
    // discovery had run and found nothing, and a next_action
    // naming only the Router; a malformed VIBE_LOCAL_PORT was
    // stated in vibe_local but the verdict and next_action
    // ignored it the same way. A stated local value that
    // cannot bind must fail `up` by name.
    let base = std::env::temp_dir().join(format!("va-up-local-config-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Survivor: clean stated configuration keeps the offline
    // verdict at exit 0 with no lan_discovery field.
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.contains("\"next_action\": \"start_router_or_offline_mock\""),
        "{stdout}"
    );
    assert!(!stdout.contains("lan_discovery"), "{stdout}");

    // A malformed discovery port fails by name: nonzero exit,
    // the fix_local_configuration next action, and the variable
    // named in the lan_discovery detail.
    let (code, stdout, _) = run_cli_env(
        &base,
        &["up", "--json"],
        &[("VIBE_LOCAL_DISCOVERY_PORT", "bogus")],
    );
    assert_ne!(code, 0, "{stdout}");
    assert!(
        stdout.contains("\"next_action\": \"fix_local_configuration\""),
        "{stdout}"
    );
    assert!(stdout.contains("lan_discovery"), "{stdout}");
    assert!(stdout.contains("VIBE_LOCAL_DISCOVERY_PORT"), "{stdout}");

    // A malformed local port fails the same way, named in the
    // vibe_local detail.
    let (code, stdout, _) = run_cli_env(&base, &["up", "--json"], &[("VIBE_LOCAL_PORT", "bogus")]);
    assert_ne!(code, 0, "{stdout}");
    assert!(
        stdout.contains("\"next_action\": \"fix_local_configuration\""),
        "{stdout}"
    );
    assert!(stdout.contains("VIBE_LOCAL_PORT"), "{stdout}");

    // Both stated wrong names both variables in one report.
    let (code, stdout, _) = run_cli_env(
        &base,
        &["up", "--json"],
        &[
            ("VIBE_LOCAL_PORT", "bogus"),
            ("VIBE_LOCAL_DISCOVERY_PORT", "bogus"),
        ],
    );
    assert_ne!(code, 0, "{stdout}");
    assert!(stdout.contains("VIBE_LOCAL_PORT"), "{stdout}");
    assert!(stdout.contains("VIBE_LOCAL_DISCOVERY_PORT"), "{stdout}");

    // Human output names the variable and the fix, exit nonzero.
    let (code, stdout, _) = run_cli_env(&base, &["up"], &[("VIBE_LOCAL_DISCOVERY_PORT", "bogus")]);
    assert_ne!(code, 0, "{stdout}");
    assert!(stdout.contains("VIBE_LOCAL_DISCOVERY_PORT"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn session_rollback_to_verified_on_empty_session_refuses() {
    // ADR-383: a fresh init seeds no session.jsonl, and
    // `session rollback --to-verified` on that empty session
    // reported rolled_back with new_head 0 at exit 0 and
    // planted an empty session.jsonl, inventing a node that
    // does not exist.
    let base = std::env::temp_dir().join(format!("va-empty-rollback-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    assert!(!base.join(".ai/session.jsonl").exists());

    let (code, stdout, stderr) =
        run_cli_full(&base, &["session", "rollback", "--to-verified", "--json"]);
    assert_ne!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"status\":\"error\""), "{stdout}");
    assert!(stdout.contains("empty"), "{stdout}");
    assert!(
        !base.join(".ai/session.jsonl").exists(),
        "a refused rollback plants no session file"
    );

    // Human shape refuses the same way.
    let (code, stdout, stderr) = run_cli_full(&base, &["session", "rollback", "--to-verified"]);
    assert_ne!(code, 0, "{stdout} {stderr}");
    assert!(!base.join(".ai/session.jsonl").exists());

    // Survivor: a session with nodes still rolls back, to the
    // root when no verification is on the path.
    std::fs::write(
        base.join(".ai/session.jsonl"),
        "{\"id\":1,\"parents\":[],\"label\":\"prompt\",\"content_hash\":0,\"state_hash\":0}\n{\"id\":2,\"parents\":[1],\"label\":\"thought\",\"content_hash\":0,\"state_hash\":0}\n",
    )
    .unwrap();
    let (code, stdout, stderr) =
        run_cli_full(&base, &["session", "rollback", "--to-verified", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"new_head\":1"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn summary_binds_contract_violation() {
    // ADR-385: `--summary` is the Boss wave report, but it
    // dropped the contract violation status exits 2 on: a
    // garbage active_task.md reported "0/0 tickets done" at
    // exit 0, a clean wave that does not exist.
    let base = std::env::temp_dir().join(format!("va-summary-violation-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    // Survivor: a consistent workspace still reports at exit 0.
    let (code, stdout, stderr) = run_cli_full(&base, &["--summary"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("# Wave Report"), "{stdout}");
    assert!(!stdout.contains("CONTRACT VIOLATION"), "{stdout}");

    let task = base.join(".ai/active_task.md");
    let original = std::fs::read_to_string(&task).unwrap();
    std::fs::write(&task, "garbage\n").unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["--summary"]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("CONTRACT VIOLATION"), "{stdout}");
    assert!(
        !stdout.contains("tickets done"),
        "a violated contract states no progress: {stdout}"
    );

    // Restoring the contract restores the report.
    std::fs::write(&task, original).unwrap();
    let (code, stdout, _) = run_cli_full(&base, &["--summary"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("tickets done"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn stated_model_ids_are_one_trustworthy_token() {
    // ADR-386: a stated --model / --role-model still took
    // whitespace and direction-override ids every other
    // boundary refuses, so the run proceeded under an
    // identity no request can state as written.
    let base = std::env::temp_dir().join(format!("va-model-token-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    for args in [
        vec![
            "prompt",
            "hi",
            "--mode",
            "chat",
            "--model",
            "hello world",
            "--json",
        ],
        vec![
            "prompt",
            "hi",
            "--mode",
            "chat",
            "--model",
            "gpt\u{202e}4o",
            "--json",
        ],
        vec!["run", "--judge-model", "gpt\u{200b}4o", "--stream-jsonl"],
        vec![
            "agent",
            "run",
            "--task",
            "x",
            "--role-model",
            "boss=hello world",
            "--dry-run",
            "--json",
        ],
        vec![
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--model",
            "gpt\u{202e}4o",
            "--json",
        ],
        vec![
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--model",
            "real-model",
            "--fallbacks",
            "gpt\u{2066}4o",
            "--json",
        ],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_ne!(code, 0, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("model") || stderr.contains("model"),
            "{args:?} must name the model refusal: {stdout} {stderr}"
        );
    }
    assert!(
        !base.join(".ai/agent_roles.json").exists(),
        "a refused roles-set plants no role map"
    );

    // Survivor: a real id still sets.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--model",
            "qwen/qwen3-coder:free",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("qwen/qwen3-coder:free"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn stated_run_environment_binds_cli_execution() {
    // ADR-387: the agent run refused a malformed
    // VIBE_ASSEMBLY_EDIT_FORMAT before the run existed
    // (ADR-207) and `profile` refused a malformed
    // VIBE_ASSEMBLY_PROFILE, but the CLI execution surfaces
    // dropped both: prompt and run executed under the
    // registry edit format and the auto profile the
    // operator never stated.
    let base = std::env::temp_dir().join(format!("va-run-env-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stderr}");

    let edit = [("VIBE_ASSEMBLY_EDIT_FORMAT", "bogus")];
    for args in [
        vec!["prompt", "hi", "--mode", "chat", "--offline-mock", "--json"],
        vec!["prompt", "hi", "--offline-mock", "--json"],
        vec!["run", "--offline-mock", "--stream-jsonl"],
        vec!["chat"],
    ] {
        let (code, stdout, stderr) = run_cli_env(&base, &args, &edit);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("VIBE_ASSEMBLY_EDIT_FORMAT")
                || stderr.contains("VIBE_ASSEMBLY_EDIT_FORMAT"),
            "{args:?} must name the variable: {stdout} {stderr}"
        );
    }
    assert!(
        !base.join(".ai/session.jsonl").exists(),
        "a refused execution plants no session"
    );
    // The plan preview executes nothing and dispatches no
    // edit format, so it still previews, like the agent
    // dry-run.
    let (code, stdout, stderr) = run_cli_env(&base, &["run"], &edit);
    assert_eq!(code, 0, "{stdout} {stderr}");

    let profile = [("VIBE_ASSEMBLY_PROFILE", "bogus")];
    for args in [
        vec!["run"],
        vec!["run", "--stream-jsonl"],
        vec!["run", "--offline-mock"],
    ] {
        let (code, stdout, stderr) = run_cli_env(&base, &args, &profile);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("VIBE_ASSEMBLY_PROFILE") || stderr.contains("VIBE_ASSEMBLY_PROFILE"),
            "{args:?} must name the variable: {stdout} {stderr}"
        );
    }
    // An explicit --profile wins and the environment is not
    // consulted, the detect_system_specs rule.
    let (code, stdout, stderr) = run_cli_env(&base, &["run", "--profile", "vps"], &profile);
    assert_eq!(code, 0, "{stdout} {stderr}");
    // Prompt resolves no hardware profile, so the variable
    // does not bind there.
    let (code, stdout, stderr) = run_cli_env(
        &base,
        &["prompt", "hi", "--mode", "chat", "--offline-mock", "--json"],
        &profile,
    );
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Survivors: stated valid values and blanks execute.
    let (code, stdout, stderr) = run_cli_env(
        &base,
        &["prompt", "hi", "--mode", "chat", "--offline-mock", "--json"],
        &[("VIBE_ASSEMBLY_EDIT_FORMAT", "hashline")],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    let (code, stdout, stderr) = run_cli_env(
        &base,
        &["run", "--offline-mock"],
        &[
            ("VIBE_ASSEMBLY_EDIT_FORMAT", " "),
            ("VIBE_ASSEMBLY_PROFILE", " "),
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn doctors_and_up_judge_stated_run_environment() {
    // ADR-388: both doctors and `up` certified readiness
    // over a malformed stated run environment the execution
    // surfaces refuse (ADR-387): the human doctor reported
    // failures 0 and `up` ready at exit 0 while
    // VIBE_ASSEMBLY_EDIT_FORMAT, VIBE_ASSEMBLY_PROFILE, or
    // VIBE_ROUTER_MODELS_TIMEOUT_MS held a value no run can
    // bind.
    let base = std::env::temp_dir().join(format!("va-doctor-env-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stderr}");

    // Clean survivors keep their exact shapes.
    let (code, stdout, stderr) = run_cli_env(&base, &["doctor", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    assert!(!stdout.contains("stated run environment"), "{stdout}");
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(!stdout.contains("run_environment"), "{stdout}");
    let (_, stdout, _) = run_cli_env(&base, &["agent", "doctor", "--json"], &[]);
    assert!(!stdout.contains("stated_run_environment"), "{stdout}");

    for var in [
        "VIBE_ASSEMBLY_EDIT_FORMAT",
        "VIBE_ASSEMBLY_PROFILE",
        "VIBE_ROUTER_MODELS_TIMEOUT_MS",
    ] {
        let env = [(var, "bogus")];
        let (code, stdout, stderr) = run_cli_env(&base, &["doctor", "--json"], &env);
        assert_eq!(code, 2, "{var}: {stdout} {stderr}");
        assert!(stdout.contains(var), "{var} named by doctor: {stdout}");
        assert!(!stdout.contains("\"failures\": 0"), "{var}: {stdout}");

        let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &env);
        assert_eq!(code, 1, "{var}: {stdout} {stderr}");
        assert!(stdout.contains(var), "{var} named by up: {stdout}");
        assert!(
            stdout.contains("\"next_action\": \"fix_run_configuration\""),
            "{var}: {stdout}"
        );
        assert!(stdout.contains("run_environment"), "{var}: {stdout}");

        let (_, stdout, stderr) = run_cli_env(&base, &["agent", "doctor", "--json"], &env);
        assert!(
            stdout.contains(var) || stderr.contains(var),
            "{var} named by agent doctor: {stdout} {stderr}"
        );
    }

    // All three wrong name all three, human shapes included.
    let all = [
        ("VIBE_ASSEMBLY_EDIT_FORMAT", "bogus"),
        ("VIBE_ASSEMBLY_PROFILE", "bogus"),
        ("VIBE_ROUTER_MODELS_TIMEOUT_MS", "bogus"),
    ];
    let (code, stdout, stderr) = run_cli_env(&base, &["doctor"], &all);
    assert_eq!(code, 2, "{stdout} {stderr}");
    for var in [
        "VIBE_ASSEMBLY_EDIT_FORMAT",
        "VIBE_ASSEMBLY_PROFILE",
        "VIBE_ROUTER_MODELS_TIMEOUT_MS",
    ] {
        assert!(stdout.contains(var), "{var}: {stdout}");
    }
    let (code, stdout, stderr) = run_cli_env(&base, &["up"], &all);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("NOT READY"), "{stdout}");
    assert!(stdout.contains("VIBE_ASSEMBLY_EDIT_FORMAT"), "{stdout}");

    // Stated valid values pass exactly as clean.
    let valid = [
        ("VIBE_ASSEMBLY_EDIT_FORMAT", "hashline"),
        ("VIBE_ASSEMBLY_PROFILE", "vps"),
        ("VIBE_ROUTER_MODELS_TIMEOUT_MS", "5000"),
    ];
    let (code, stdout, stderr) = run_cli_env(&base, &["doctor", "--json"], &valid);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &valid);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(!stdout.contains("run_environment"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn doctors_and_up_judge_stated_prompt_registries() {
    // ADR-415: both doctors and `up` certified readiness
    // over stated rules and recipes no run can bind. A
    // nested rule and a nested recipe (ADR-409/410 refuse
    // both at discovery) left the human doctor at failures
    // 0 with files healthy, the agent doctor naming no
    // prompt-registry failure, and `up` ready at exit 0,
    // while the Boss catalog and the coder slice refuse
    // the same files before any model call.
    let base = std::env::temp_dir().join(format!("va-doctor-prompt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    // Clean survivors keep their exact shapes: the new
    // verdict rides only when a stated registry cannot bind.
    let (code, stdout, stderr) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    assert!(!stdout.contains("stated prompt registries"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["up", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(!stdout.contains("prompt_registries"), "{stdout}");
    let (_, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    assert!(!stdout.contains("stated_prompt_registries"), "{stdout}");

    // Nested stated guidance in both registries: every
    // readiness surface fails naming both stated files.
    std::fs::create_dir_all(base.join(".ai/rules/sub")).unwrap();
    std::fs::write(
        base.join(".ai/rules/sub/nested.md"),
        "---\nglobs: src/**/*.rs\n---\nNever unwrap.\n",
    )
    .unwrap();
    std::fs::create_dir_all(base.join(".ai/recipes/sub")).unwrap();
    std::fs::write(
        base.join(".ai/recipes/sub/nested.md"),
        "---\nname: nested\ndescription: Nested guidance.\n---\nSteps.\n",
    )
    .unwrap();

    let (code, stdout, stderr) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("stated prompt registries"), "{stdout}");
    assert!(stdout.contains("sub/nested.md"), "{stdout}");
    assert!(!stdout.contains("\"failures\": 0"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["doctor"]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("sub/nested.md"), "{stdout}");

    let (_, stdout, stderr) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    assert!(
        stdout.contains("stated_prompt_registries"),
        "{stdout} {stderr}"
    );
    assert!(stdout.contains("sub/nested.md"), "{stdout} {stderr}");

    let (code, stdout, stderr) = run_cli_full(&base, &["up", "--json"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("prompt_registries"), "{stdout}");
    assert!(stdout.contains("sub/nested.md"), "{stdout}");
    assert!(
        stdout.contains("\"next_action\": \"fix_prompt_registries\""),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_full(&base, &["up"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("NOT READY"), "{stdout}");
    assert!(stdout.contains("sub/nested.md"), "{stdout}");

    // The same guidance stated where it binds passes
    // exactly as clean on every surface.
    std::fs::remove_dir_all(base.join(".ai/rules/sub")).unwrap();
    std::fs::remove_dir_all(base.join(".ai/recipes/sub")).unwrap();
    std::fs::write(
        base.join(".ai/rules/rust.md"),
        "---\nglobs: src/**/*.rs\n---\nNever unwrap.\n",
    )
    .unwrap();
    std::fs::write(
        base.join(".ai/recipes/nested.md"),
        "---\nname: nested\ndescription: Nested guidance.\n---\nSteps.\n",
    )
    .unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["up", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(!stdout.contains("prompt_registries"), "{stdout}");
    let (_, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    assert!(!stdout.contains("stated_prompt_registries"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn doctors_and_up_judge_stated_role_scopes() {
    // ADR-628: wave 542 residual. The engine refuses every
    // write-mode run up front when the role map states
    // debug verify=false (ADR-627), because the terminal
    // gate verification runs as debug — but both doctors
    // certified the same workspace healthy and `up`
    // reported ready, so the first refusal arrived only
    // when the operator trusted the pre-flight and ran.
    let base = std::env::temp_dir().join(format!("va-doctor-scopes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    // Clean survivors keep their exact shapes: the new
    // verdict rides only when a stated scope dooms a run.
    let (code, stdout, stderr) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    assert!(!stdout.contains("stated role scopes"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["up", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(!stdout.contains("role_scopes"), "{stdout}");
    let (_, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    assert!(!stdout.contains("stated_role_scopes"), "{stdout}");

    // The doomed shape: debug may patch but never verify.
    std::fs::write(
        base.join(".ai/agent_roles.json"),
        r#"{"version":3,"roles":{"debug":{"model":"healthy-model","tools":{"patch":true,"verify":false}}}}"#,
    )
    .unwrap();

    let (code, stdout, stderr) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("stated role scopes"), "{stdout}");
    assert!(stdout.contains("verify=false"), "{stdout}");
    assert!(!stdout.contains("\"failures\": 0"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["doctor"]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("verify=false"), "{stdout}");

    let (_, stdout, stderr) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    assert!(stdout.contains("stated_role_scopes"), "{stdout} {stderr}");
    assert!(stdout.contains("verify=false"), "{stdout} {stderr}");

    let (code, stdout, stderr) = run_cli_full(&base, &["up", "--json"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("role_scopes"), "{stdout}");
    assert!(stdout.contains("verify=false"), "{stdout}");
    assert!(
        stdout.contains("\"next_action\": \"fix_role_scopes\""),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_full(&base, &["up"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("NOT READY"), "{stdout}");
    assert!(stdout.contains("verify=false"), "{stdout}");

    // Restricted but runnable scopes pass exactly as clean:
    // a patch=false coder and a verify-only debug can both
    // finish a run, so neither is flagged.
    std::fs::write(
        base.join(".ai/agent_roles.json"),
        r#"{"version":3,"roles":{"code":{"model":"healthy-model","tools":{"patch":false,"verify":false}},"debug":{"model":"healthy-model","tools":{"patch":false,"verify":true}}}}"#,
    )
    .unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    assert!(!stdout.contains("stated role scopes"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["up", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(!stdout.contains("role_scopes"), "{stdout}");
    let (_, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
    assert!(!stdout.contains("stated_role_scopes"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn graph_resolved_json_states_the_resolved_outcome() {
    // ADR-392: `graph --resolved --json` stated its outcome
    // only on stderr (the honest limit ADR-389 named), so a
    // JSON caller asking for type-resolved edges held a
    // document indistinguishable from the text-edge fallback
    // at exit 0, and `graph --json path` dropped it too.
    let base = std::env::temp_dir().join(format!("va-graph-resolved-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(base.join("code.rs"), "fn alpha() {}\nfn beta() {}\n").unwrap();
    let run_env = |args: &[&str], timeout: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .env("VIBE_RUST_ANALYZER_TIMEOUT_MS", timeout)
            .output()
            .expect("run vibe-assembly");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
        )
    };
    // No --resolved stated: the document keeps its shape.
    let (code, stdout, stderr) = run_env(&["graph", "--json"], "0");
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc.get("resolved").is_none(), "clean shape: {stdout}");
    // Disabled by the stated timeout: stated in the document,
    // with the stderr note unchanged.
    let (code, stdout, stderr) = run_env(&["graph", "--json", "--resolved"], "0");
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["resolved"]["source"], "disabled", "{stdout}");
    assert_eq!(doc["resolved"]["edges"], 0, "{stdout}");
    assert!(
        stderr.contains("text edges shown"),
        "human note kept: {stderr}"
    );
    // A malformed timeout never attempts rust-analyzer, and
    // the document names why instead of dropping it.
    let (code, stdout, stderr) = run_env(&["graph", "--json", "--resolved"], "bogus");
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["resolved"]["source"], "not_attempted", "{stdout}");
    assert_eq!(doc["resolved"]["edges"], 0, "{stdout}");
    assert!(
        doc["resolved"]["reason"]
            .as_str()
            .is_some_and(|reason| reason.contains("VIBE_RUST_ANALYZER_TIMEOUT_MS")),
        "reason names the variable: {stdout}"
    );
    // The path document states it too.
    let (code, stdout, stderr) = run_env(
        &["graph", "--json", "--resolved", "path", "alpha", "beta"],
        "0",
    );
    assert_eq!(code, 1, "no path still exits 1: {stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["resolved"]["source"], "disabled", "{stdout}");
    assert_eq!(doc["found"], false, "{stdout}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn chat_list_and_show_default_bounded_full_and_tail_exact() {
    // ADR-638: CLI chat list/show printed unbounded (seeded
    // fixture on the shipped binary: list human 105,237
    // bytes, list --json 128,550, show human 100,412, show
    // --json 112,919). Defaults now fit 8192 printed bytes
    // with the omission counted and the exact retrieval
    // named; --full and --tail return exactly what they
    // state, and --full beside --tail refuses.
    let base = std::env::temp_dir().join(format!("va-chat-bounded-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    let chats = base.join(".ai").join("chats");
    std::fs::create_dir_all(&chats).unwrap();
    for i in 0..60 {
        std::fs::write(
            chats.join(format!("chat-{i:03}.jsonl")),
            format!(
                "{{\"type\":\"conversation\",\"id\":\"chat-{i:03}\",\"title\":\"{}\",\"created_ms\":{}}}\n{{\"type\":\"message\",\"role\":\"user\",\"text\":\"hello\",\"at_ms\":{}}}\n",
                "t".repeat(500),
                1000 + i,
                1000 + i
            ),
        )
        .unwrap();
    }
    let mut thread = String::from(
        "{\"type\":\"conversation\",\"id\":\"chat-census\",\"title\":\"census\",\"created_ms\":1}\n",
    );
    for i in 0..200 {
        thread.push_str(&format!(
            "{{\"type\":\"message\",\"role\":\"{}\",\"text\":\"message {i} {}\",\"at_ms\":{}}}\n",
            if i % 2 == 0 { "user" } else { "assistant" },
            "x".repeat(480),
            i + 2
        ));
    }
    std::fs::write(chats.join("chat-census.jsonl"), thread).unwrap();

    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "list"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.len() + stderr.len() <= 8192,
        "bounded human list {} bytes",
        stdout.len() + stderr.len()
    );
    assert!(stdout.contains("chat list --full"), "{stdout}");
    let (code, stdout, _) = run_cli_full(&base, &["chat", "list", "--full"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(
        stdout.len() > 8192,
        "full list exact: {} bytes",
        stdout.len()
    );
    assert_eq!(stdout.lines().count(), 61, "{stdout}");

    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "list", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.len() <= 8193,
        "bounded JSON list {} bytes",
        stdout.len()
    );
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["total"], 61, "{stdout}");
    assert!(
        doc["document_omitted"]["conversations"]["dropped"]
            .as_u64()
            .unwrap()
            > 0,
        "{stdout}"
    );
    let (code, stdout, _) = run_cli_full(&base, &["chat", "list", "--json", "--full"]);
    assert_eq!(code, 0, "{stdout}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc.as_array().unwrap().len(), 61, "{stdout}");

    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "show", "chat-census"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.len() <= 8192,
        "bounded human show {} bytes",
        stdout.len()
    );
    assert!(stdout.contains("message 199"), "{stdout}");
    assert!(stdout.contains("chat show chat-census --full"), "{stdout}");
    let (code, stdout, _) = run_cli_full(&base, &["chat", "show", "chat-census", "--full"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("message 0"), "{stdout}");
    let (code, stdout, _) = run_cli_full(&base, &["chat", "show", "chat-census", "--tail", "200"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("message 0"), "{stdout}");

    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "show", "chat-census", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.len() <= 8193,
        "bounded JSON show {} bytes",
        stdout.len()
    );
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["messages_total"], 200, "{stdout}");
    assert!(
        doc["document_omitted"]["messages"]["dropped"]
            .as_u64()
            .unwrap()
            > 0,
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &["chat", "show", "chat-census", "--full", "--tail", "1"],
    );
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stderr.contains("--full and --tail"), "{stdout} {stderr}");
    let (code, stdout, stderr) =
        run_cli_full(&base, &["chat", "show", "chat-census", "--tail", "0"]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn chat_list_states_unreadable_conversations() {
    // ADR-393: a corrupt conversation vanished from the CLI
    // chat list document. The MCP chat list states its errors
    // in the document and the CLI exits 1 with the error on
    // stderr, but `chat list --json` printed a bare empty
    // array indistinguishable from a fresh workspace to a
    // caller capturing stdout, and the human shape claimed
    // no persisted conversations yet beside the corrupt file.
    let base = std::env::temp_dir().join(format!("va-chat-list-unreadable-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    // Clean registry: the bare array, unchanged.
    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "list", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(stdout.trim(), "[]", "{stdout}");
    // One readable conversation beside one corrupt file.
    let chats = base.join(".ai").join("chats");
    std::fs::create_dir_all(&chats).unwrap();
    std::fs::write(
        chats.join("chat-good.jsonl"),
        "{\"type\":\"conversation\",\"id\":\"chat-good\",\"title\":\"Good\",\"created_ms\":1}\n",
    )
    .unwrap();
    std::fs::write(chats.join("chat-bad.jsonl"), "not json at all\n").unwrap();
    // JSON states the omission beside the readable row, and
    // the exit code still binds the failure.
    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "list", "--json"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    let rows = doc["conversations"]
        .as_array()
        .expect("conversations stated beside errors");
    assert_eq!(rows.len(), 1, "{stdout}");
    assert_eq!(rows[0]["id"], "chat-good", "{stdout}");
    let errors = doc["errors"].as_array().expect("errors stated");
    assert_eq!(errors.len(), 1, "{stdout}");
    assert!(
        errors[0]
            .as_str()
            .is_some_and(|error| error.contains("chat-bad.jsonl")),
        "error names the file: {stdout}"
    );
    // The global --json position states it too.
    let (code, stdout, _) = run_cli_full(&base, &["--json", "chat", "list"]);
    assert_eq!(code, 1, "{stdout}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["errors"].as_array().map(|errors| errors.len()), Some(1));
    // The human shape names the omission instead of claiming
    // an empty registry, and still lists the readable row.
    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "list"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("chat-good"), "{stdout}");
    assert!(
        !stdout.contains("No persisted conversations yet"),
        "human list must not claim an empty registry: {stdout}"
    );
    assert!(
        stdout.contains("could not be read"),
        "human list states the omission: {stdout}"
    );
    // Corrupt only: still no empty-registry claim.
    std::fs::remove_file(chats.join("chat-good.jsonl")).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "list"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(
        !stdout.contains("No persisted conversations yet"),
        "human list must not claim an empty registry: {stdout}"
    );
    assert!(
        stdout.contains("could not be read"),
        "human list states the omission: {stdout}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn harness_inspect_refuses_unreadable_or_incoherent_experience() {
    // ADR-396: harness inspect is the audit surface for the
    // durable lessons, and it already refuses a stored
    // overlay that will not load instead of reporting a
    // pristine base. The lessons beside it loaded leniently:
    // EXPERIENCE.md as a directory, and an incoherent entry
    // beside a coherent one, both reported lessons [] or a
    // partial list at exit 0 with pristine true.
    let base = std::env::temp_dir().join(format!(
        "va-harness-experience-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join(".ai")).unwrap();
    // Survivor: no EXPERIENCE.md is an empty lesson list.
    let (code, stdout, stderr) = run_cli_full(&base, &["harness", "inspect", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"lessons\": []"), "{stdout}");
    // A coherent lesson lists.
    let honest = "# EXPERIENCE\n\n### 2026-12-22 - rust / workspace\n\
        - **Signature:** `sig`\n- **Candidate:** invariant\n\
        - **Lesson:** clone before moving\n- **Rationale:** evidence won\n";
    std::fs::write(base.join(".ai/EXPERIENCE.md"), honest).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["harness", "inspect", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("clone before moving"), "{stdout}");
    // An incoherent entry beside it refuses, naming the file
    // and the dropped entry, in JSON and human shapes.
    let mut mixed = honest.to_string();
    mixed.push_str(
        "\n### 2099-01-01 - rust / workspace\n- **Signature:** ``\n\
         - **Candidate:** invariant\n- **Lesson:** \n- **Rationale:** forged\n",
    );
    std::fs::write(base.join(".ai/EXPERIENCE.md"), mixed).unwrap();
    for args in [
        vec!["harness", "inspect", "--json"],
        vec!["--json", "harness", "inspect"],
        vec!["harness", "inspect"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("EXPERIENCE.md") || stderr.contains("EXPERIENCE.md"),
            "{args:?}: {stdout} {stderr}"
        );
        assert!(!stdout.contains("\"pristine\": true"), "{args:?}: {stdout}");
    }
    // Unreadable shape: a directory where the file belongs.
    std::fs::remove_file(base.join(".ai/EXPERIENCE.md")).unwrap();
    std::fs::create_dir_all(base.join(".ai/EXPERIENCE.md")).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["harness", "inspect", "--json"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("EXPERIENCE.md"), "{stdout}");
    std::fs::remove_dir_all(base.join(".ai/EXPERIENCE.md")).unwrap();
    // ADR-416: lessons stated where a cold agent guesses
    // first (the workspace root, a lowercase name inside
    // .ai) refuse naming the stated file in both JSON
    // positions and the human shape, never zero lessons
    // beside a pristine base; the canonical store alone
    // lists again once the stated copy is gone.
    std::fs::write(base.join(".ai/EXPERIENCE.md"), honest).unwrap();
    // On a case-insensitive filesystem the lowercase name is
    // the canonical file itself, not a stated copy beside it.
    let stated: &[&str] = if cfg!(windows) {
        &["EXPERIENCE.md"]
    } else {
        &["EXPERIENCE.md", ".ai/experience.md"]
    };
    for rel in stated.iter().copied() {
        std::fs::write(base.join(rel), honest).unwrap();
        for args in [
            vec!["harness", "inspect", "--json"],
            vec!["--json", "harness", "inspect"],
            vec!["harness", "inspect"],
        ] {
            let (code, stdout, stderr) = run_cli_full(&base, &args);
            assert_eq!(code, 1, "{rel} {args:?}: {stdout} {stderr}");
            assert!(
                stdout.contains(rel) || stderr.contains(rel),
                "{rel} {args:?}: {stdout} {stderr}"
            );
            assert!(
                !stdout.contains("\"pristine\": true"),
                "{rel} {args:?}: {stdout}"
            );
        }
        std::fs::remove_file(base.join(rel)).unwrap();
    }
    let (code, stdout, stderr) = run_cli_full(&base, &["harness", "inspect", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("clone before moving"), "{stdout}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn harness_inspect_refuses_unknown_overlay_surface_file() {
    // ADR-397: a typo'd overlay file name stated custom rules
    // that never bound, while harness inspect reported the
    // pristine base at exit 0. The audit surface refuses
    // naming the file instead, in both JSON positions and the
    // human shape; a known overlay still binds.
    let base = std::env::temp_dir().join(format!(
        "va-harness-overlay-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join(".ai/harness_overlays/task1");
    std::fs::create_dir_all(&dir).unwrap();
    // Survivor: a known overlay binds and is not pristine.
    std::fs::write(dir.join("c4_tool_guidance.md"), "CUSTOM GUIDANCE").unwrap();
    let (code, stdout, stderr) =
        run_cli_full(&base, &["harness", "inspect", "--task", "task1", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("CUSTOM GUIDANCE"), "{stdout}");
    assert!(stdout.contains("\"pristine\": false"), "{stdout}");
    // A typo'd surface file beside it refuses whole.
    std::fs::write(dir.join("c1_system_promt.md"), "CUSTOM RULES").unwrap();
    for args in [
        vec!["harness", "inspect", "--task", "task1", "--json"],
        vec!["--json", "harness", "inspect", "--task", "task1"],
        vec!["harness", "inspect", "--task", "task1"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("c1_system_promt.md") || stderr.contains("c1_system_promt.md"),
            "{args:?}: {stdout} {stderr}"
        );
        assert!(!stdout.contains("\"pristine\": true"), "{args:?}: {stdout}");
        assert!(
            !stdout.contains("Pristine base: true"),
            "{args:?}: {stdout}"
        );
    }
    // ADR-414: an overlay stated directly in
    // `.ai/harness_overlays/`, one folder up, refuses the
    // task load and the base audit alike instead of
    // reporting pristine beside rules no task binds.
    std::fs::remove_file(dir.join("c1_system_promt.md")).unwrap();
    std::fs::write(
        base.join(".ai/harness_overlays/c1_system_prompt.md"),
        "CUSTOM RULES",
    )
    .unwrap();
    for args in [
        vec!["harness", "inspect", "--task", "task1", "--json"],
        vec!["harness", "inspect", "--json"],
        vec!["--json", "harness", "inspect"],
        vec!["harness", "inspect"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains("c1_system_prompt.md") || stderr.contains("c1_system_prompt.md"),
            "{args:?}: {stdout} {stderr}"
        );
        assert!(!stdout.contains("\"pristine\": true"), "{args:?}: {stdout}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cli_run_offline_mock_and_plain_preview_never_call_the_router() {
    // ADR-462: `run --offline-mock` promises it never calls
    // the Router, and a plain plan preview without
    // --auto-combo has no Router pool to resolve, yet
    // run_execute fetched the assignment unconditionally:
    // a counting listener saw GET /v1/assignment for the
    // mock, the plain preview, and the mock beside
    // --auto-combo, which also completed at exit 0. The
    // agent and prompt mock twins already stayed silent.
    use std::io::{Read as _, Write as _};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    let base = std::env::temp_dir().join(format!("va-adr462-offline-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["init", ".", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let server = {
        let hits = Arc::clone(&hits);
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        hits.fetch_add(1, Ordering::SeqCst);
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                        let mut buf = [0u8; 4096];
                        let _ = stream.read(&mut buf);
                        let body = br#"{"data":[{"id":"mock-model"}]}"#;
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(body);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        })
    };
    let run_counted = |args: &[&str]| -> (i32, String, String, usize) {
        hits.store(0, Ordering::SeqCst);
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", format!("http://127.0.0.1:{port}"))
            .env("NO_PROXY", "127.0.0.1")
            .env("no_proxy", "127.0.0.1")
            .env_remove("HTTP_PROXY")
            .env_remove("HTTPS_PROXY")
            .env_remove("http_proxy")
            .env_remove("https_proxy")
            .output()
            .expect("run vibe-assembly");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
            hits.load(Ordering::SeqCst),
        )
    };

    // The mock and the plain preview stay off the network.
    for args in [&["run", "--offline-mock"][..], &["run"][..]] {
        let (code, stdout, stderr, seen) = run_counted(args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
        assert_eq!(seen, 0, "{args:?} called the Router: {stdout} {stderr}");
    }
    // --auto-combo resolves its pool from the Router, so
    // beside the mock it refuses by name instead of
    // calling the Router or dropping silently.
    let (code, stdout, stderr, seen) = run_counted(&["run", "--offline-mock", "--auto-combo"]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert_eq!(seen, 0, "refused mock called the Router: {stdout} {stderr}");
    assert!(
        stderr.contains("--auto-combo") && stderr.contains("--offline-mock"),
        "{stdout} {stderr}"
    );
    // The preview survivor still resolves from the Router.
    let (code, stdout, stderr, seen) = run_counted(&["run", "--auto-combo"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(
        seen, 1,
        "preview --auto-combo must fetch once: {stdout} {stderr}"
    );

    stop.store(true, Ordering::SeqCst);
    let _ = server.join();
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn unknown_chat_slash_commands_refuse_locally_instead_of_sending_to_the_model() {
    // ADR-467: the interactive chat banner states its
    // commands (/exit, /status, /handoff), but only the
    // exact spellings bound: a typo or a guessed command
    // (/bogus, /help, /EXIT) and a known command with
    // trailing words (/exit extra) fell through to the
    // architect question path, so the stated command was
    // persisted as a user turn and sent to the Router,
    // hanging on retries where no Router answered instead
    // of refusing by name. A slash-command-shaped line now
    // refuses locally, sends nothing, and persists no turn;
    // the exact commands still bind.
    let base = std::env::temp_dir().join(format!("va-chat-slash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");

    let mut child = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .arg("chat")
        .current_dir(&base)
        .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn vibe-assembly chat");
    {
        use std::io::Write as _;
        let stdin = child.stdin.as_mut().expect("chat stdin");
        stdin
            .write_all(
                b"/bogus\n/help\n/EXIT\n/exit extra\n/status extra\n/handoff extra\n/status\n/handoff\n/exit\n",
            )
            .expect("write chat stdin");
    }
    let output = child.wait_with_output().expect("wait for chat");
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    assert_eq!(output.status.code(), Some(0), "{stdout} {stderr}");
    for phrase in [
        "unknown chat command `/bogus`",
        "unknown chat command `/help`",
        "unknown chat command `/EXIT`",
        "`/exit` takes no arguments",
        "`/status` takes no arguments",
        "`/handoff` takes no arguments",
        "nothing was sent",
        "/exit, /quit, /status, /handoff",
    ] {
        assert!(stdout.contains(phrase), "missing {phrase:?}: {stdout}");
    }
    assert!(!stdout.contains("architect>"), "{stdout}");
    // Survivors: the exact /status and /handoff commands
    // still bind after the refusals, and /exit still exits.
    assert!(stdout.contains("model="), "{stdout}");
    // ADR-468: refused lines alone persist no conversation
    // at all, so nothing claims a save and no zero-turn
    // thread is listed.
    assert!(stdout.contains("nothing was saved"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "list", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(stdout.trim(), "[]", "{stdout}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn empty_chat_persists_no_conversation_and_never_wipes_the_session() {
    // ADR-468: interactive chat created and persisted an
    // empty "New chat" conversation before the first line
    // was read, and on exit overwrote .ai/session.jsonl
    // with its own empty session. A stranger who opened
    // chat and left (EOF, /exit, only refused slash
    // commands, or a non-UTF-8 line) polluted `chat list`
    // with a zero-turn thread and wiped the recorded
    // session trajectory, in a mode the banner calls
    // read-only. Nothing persists until a real question is
    // asked; a continued conversation with no new question
    // is left byte-identical too.
    let base = std::env::temp_dir().join(format!("va-empty-chat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    let session_seed = "{\"id\":1,\"parents\":[],\"label\":\"prompt\",\"content_hash\":0,\"state_hash\":0}\n{\"id\":2,\"parents\":[1],\"label\":\"thought\",\"content_hash\":0,\"state_hash\":0}\n";
    std::fs::write(base.join(".ai/session.jsonl"), session_seed).unwrap();

    let run_chat_stdin = |args: &[&str], stdin_bytes: &[u8]| -> (i32, String, String) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn vibe-assembly chat");
        {
            use std::io::Write as _;
            child
                .stdin
                .as_mut()
                .expect("chat stdin")
                .write_all(stdin_bytes)
                .expect("write chat stdin");
        }
        let output = child.wait_with_output().expect("wait for chat");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
        )
    };
    let assert_nothing_persisted = |stdout: &str| {
        assert_eq!(
            std::fs::read_to_string(base.join(".ai/session.jsonl")).unwrap(),
            session_seed,
            "empty chat must not wipe the session trajectory: {stdout}"
        );
        let chats = base.join(".ai/chats");
        let persisted: Vec<_> = if chats.is_dir() {
            std::fs::read_dir(&chats).unwrap().collect()
        } else {
            Vec::new()
        };
        assert!(
            persisted.is_empty(),
            "empty chat must persist no conversation file: {stdout}"
        );
    };

    for (stdin_bytes, want_code) in [
        (&b""[..], 0),
        (&b"/bogus\n/status\n/handoff\n/exit\n"[..], 0),
        (&b"\xff\xfe\n"[..], 1),
    ] {
        let (code, stdout, stderr) = run_chat_stdin(&["chat"], stdin_bytes);
        assert_eq!(code, want_code, "{stdout} {stderr}");
        assert_nothing_persisted(&stdout);
        if want_code == 0 {
            assert!(
                stdout.contains("nothing was saved"),
                "empty chat states nothing was saved: {stdout}"
            );
            assert!(
                !stdout.contains(" saved ·"),
                "empty chat never claims a save: {stdout}"
            );
        }
    }
    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "list", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(stdout.trim(), "[]", "no zero-turn thread listed: {stdout}");

    // Survivor: continuing a persisted conversation and
    // asking nothing leaves both files byte-identical and
    // states the conversation is unchanged, not saved.
    std::fs::create_dir_all(base.join(".ai/chats")).unwrap();
    let conversation_seed =
        "{\"type\":\"conversation\",\"id\":\"chat-seeded\",\"title\":\"Seeded\",\"created_ms\":1}\n";
    std::fs::write(base.join(".ai/chats/chat-seeded.jsonl"), conversation_seed).unwrap();
    let (code, stdout, stderr) = run_chat_stdin(&["chat", "--continue", "chat-seeded"], b"/exit\n");
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.contains("unchanged"),
        "continued empty chat states unchanged: {stdout}"
    );
    assert_eq!(
        std::fs::read_to_string(base.join(".ai/chats/chat-seeded.jsonl")).unwrap(),
        conversation_seed
    );
    assert_eq!(
        std::fs::read_to_string(base.join(".ai/session.jsonl")).unwrap(),
        session_seed
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn blocks_and_patch_refuse_secret_and_ai_state_files() {
    // ADR-472: `blocks` and `patch` handed the caller-named
    // file straight to the reader, so a block signature (the
    // full trimmed first line) printed a secret file's first
    // line in text and JSON, and `patch` rewrote secret or
    // `.ai/` state files, bypassing the ADR-042 denylist the
    // MCP twins enforce. Fixture contents are harmless
    // placeholders; only the path shapes matter.
    let base = std::env::temp_dir().join(format!("va-blocks-patch-guard-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join(".ai")).unwrap();
    std::fs::write(base.join(".env"), "placeholder-first-line\nsecond\n").unwrap();
    std::fs::write(
        base.join(".ai/state.txt"),
        "placeholder-state-line\nsecond\n",
    )
    .unwrap();
    std::fs::write(base.join("code.rs"), "fn main() {}\n").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(base.join(".env"), base.join("alias.rs")).unwrap();
        std::os::unix::fs::symlink(base.join(".ai/state.txt"), base.join("state-alias.rs"))
            .unwrap();
    }

    // Secret and state shapes refuse on every surface, in
    // JSON with fix_arguments, and print no file content.
    // The symlink cases below push only on unix, so the mut
    // is unused on Windows (ADR-495: the Windows clippy job
    // failed on exactly this).
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut refused: Vec<Vec<&str>> = vec![
        vec!["blocks", ".env", "--json"],
        vec!["blocks", ".env"],
        vec!["blocks", ".ai/state.txt", "--json"],
        vec!["patch", ".env", "--list", "--json"],
        vec!["patch", ".ai/state.txt", "--list", "--json"],
        vec!["patch", ".env", "--target", "0000", "replacement", "--json"],
        vec![
            "patch",
            ".ai/state.txt",
            "--target",
            "0000",
            "replacement",
            "--json",
        ],
    ];
    #[cfg(unix)]
    {
        refused.push(vec!["blocks", "alias.rs", "--json"]);
        refused.push(vec!["blocks", "state-alias.rs", "--json"]);
        refused.push(vec![
            "patch",
            "alias.rs",
            "--target",
            "0000",
            "replacement",
            "--json",
        ]);
        refused.push(vec![
            "patch",
            "state-alias.rs",
            "--target",
            "0000",
            "replacement",
            "--json",
        ]);
    }
    for args in &refused {
        let (code, stdout, stderr) = run_cli_full(&base, args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(
            !stdout.contains("placeholder") && !stderr.contains("placeholder"),
            "{args:?} printed file content: {stdout} {stderr}"
        );
        if args.contains(&"--json") {
            assert!(
                stdout.contains("\"next_action\":\"fix_arguments\""),
                "{args:?}: {stdout}"
            );
        }
        assert!(
            stdout.contains("secret")
                || stdout.contains(".ai/")
                || stderr.contains("secret")
                || stderr.contains(".ai/"),
            "{args:?} must name the refusal: {stdout} {stderr}"
        );
    }
    assert_eq!(
        std::fs::read_to_string(base.join(".env")).unwrap(),
        "placeholder-first-line\nsecond\n"
    );
    assert_eq!(
        std::fs::read_to_string(base.join(".ai/state.txt")).unwrap(),
        "placeholder-state-line\nsecond\n"
    );

    // Survivors: an ordinary file lists and patches as before.
    let (code, stdout, stderr) = run_cli_full(&base, &["blocks", "code.rs", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("fn main"), "{stdout}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    let hash = doc["blocks"][0]["full_hash"].as_str().unwrap().to_string();
    let (code, stdout, stderr) = run_cli_full(&base, &["patch", "code.rs", "--list", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "patch",
            "code.rs",
            "--target",
            &hash,
            "fn main() { let _x = 1; }\n",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(
        std::fs::read_to_string(base.join("code.rs")).unwrap(),
        "fn main() { let _x = 1; }\n"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn blocks_bounded_by_default_full_exact() {
    // ADR-640: `blocks` printed every block unbounded on
    // both shapes (774,827 compact JSON / 362,292 human
    // stdout bytes on this repo's largest source file). The
    // default now fits 8192 bytes keeping the file-order
    // prefix with the omission counted and --full named,
    // --full is exact on both shapes and beside
    // `patch --list`, --full without --list refuses instead
    // of dropping beside a patch, and a small file is
    // unchanged.
    let base = std::env::temp_dir().join(format!("va-blocks-bounded-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let mut content = String::new();
    for i in 0..201 {
        content.push_str(&format!(
            "pub fn func_{i}(x: i32) -> i32 {{\n    x + {i}\n}}\n"
        ));
    }
    std::fs::write(base.join("big.rs"), &content).unwrap();
    std::fs::write(base.join("small.rs"), "pub fn a() {}\n").unwrap();

    let (code, stdout, stderr) = run_cli_full(&base, &["blocks", "big.rs", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.len() <= 8192,
        "bounded JSON is {} bytes",
        stdout.len()
    );
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["file"], "big.rs");
    let total = doc["blocks_total"].as_u64().unwrap() as usize;
    let shown = doc["blocks_shown"].as_u64().unwrap() as usize;
    assert!(total > shown && shown > 0, "total {total} shown {shown}");
    assert_eq!(shown, doc["blocks"].as_array().unwrap().len());
    assert_eq!(doc["document_omitted"]["blocks"]["dropped"], total - shown);
    assert_eq!(
        doc["document_full"],
        "vibe-assembly blocks big.rs --full --json"
    );
    assert_eq!(
        doc["blocks"][0]["signature"],
        "pub fn func_0(x: i32) -> i32 {"
    );

    let (code, stdout, stderr) = run_cli_full(&base, &["blocks", "big.rs"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.len() <= 8192,
        "bounded human is {} bytes",
        stdout.len()
    );
    assert!(
        stdout.contains(&format!("({} of {total} blocks omitted;", total - shown))
            || stdout.contains("blocks omitted;"),
        "{stdout}"
    );
    assert!(
        stdout.contains("exact list: vibe-assembly blocks big.rs --full)"),
        "{stdout}"
    );
    assert!(stdout.contains("func_0"), "{stdout}");
    assert!(!stdout.contains("func_200"), "bounded human kept the tail");

    // --full is exact on both shapes, and beside patch --list.
    let (code, stdout, stderr) = run_cli_full(&base, &["blocks", "big.rs", "--json", "--full"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.len() > 8192, "full JSON is {} bytes", stdout.len());
    let full_doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(full_doc["blocks"].as_array().unwrap().len(), total);
    assert!(full_doc.get("document_omitted").is_none(), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["patch", "big.rs", "--list", "--full"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("func_200"), "full list truncated");
    assert!(!stdout.contains("blocks omitted"), "full list bounded");

    // --full without --list would drop beside a patch: refuse.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "patch",
            "small.rs",
            "--target",
            "0000",
            "pub fn b() {}",
            "--full",
        ],
    );
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(
        stdout.contains("--full only binds beside --list")
            || stderr.contains("--full only binds beside --list"),
        "{stdout} {stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(base.join("small.rs")).unwrap(),
        "pub fn a() {}\n"
    );

    // Small file: unchanged, no omission accounting.
    let (code, stdout, stderr) = run_cli_full(&base, &["blocks", "small.rs", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(!stdout.contains("document_omitted"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["blocks", "small.rs"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("pub fn a() {}"), "{stdout}");
    assert!(!stdout.contains("omitted"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn graph_bounded_by_default_full_exact() {
    // ADR-641: `graph` printed the whole dependency graph
    // unbounded on both shapes (348,088 JSON / 98,827 human
    // stdout bytes on this repo). The default now fits 8192
    // bytes keeping identity and totals with every omission
    // counted and --full named, --full is exact on both
    // shapes, --full beside `path` / `export-diagram` refuses
    // instead of dropping, and a small graph is unchanged.
    let base = std::env::temp_dir().join(format!("va-graph-bounded-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for i in 0..60 {
        let mut content =
            format!("pub fn func_{i}() {{}}\nfn unused_{i}() {{}}\npub fn call_{i}() {{\n");
        for j in 0..60 {
            content.push_str(&format!("    func_{j}();\n"));
        }
        content.push_str("}\n");
        std::fs::write(base.join(format!("mod_{i}.rs")), &content).unwrap();
    }

    let (code, stdout, stderr) = run_cli_full(&base, &["graph", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.len() <= 8192,
        "bounded JSON is {} bytes",
        stdout.len()
    );
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["edges_total"], 60 * 59, "{doc}");
    assert_eq!(doc["nodes_total"], 60, "{doc}");
    assert_eq!(doc["dead_candidates_total"], 60, "{doc}");
    assert_eq!(doc["cycles_total"], 0, "{doc}");
    assert!(doc["fingerprint"].as_u64().is_some(), "{doc}");
    assert_eq!(doc["document_budget_bytes"], 8192, "{doc}");
    assert_eq!(
        doc["document_full"], "vibe-assembly graph --json --full",
        "{doc}"
    );
    assert!(doc["document_full_bytes"].as_u64().unwrap() > 8192, "{doc}");
    for section in ["nodes", "edges", "cycles", "dead_candidates"] {
        let total = doc[format!("{section}_total")].as_u64().unwrap() as usize;
        let shown = doc[format!("{section}_shown")].as_u64().unwrap() as usize;
        assert_eq!(shown, doc[section].as_array().unwrap().len(), "{section}");
        assert_eq!(
            doc["document_omitted"][section]["dropped"]
                .as_u64()
                .unwrap() as usize,
            total - shown,
            "{section} counts do not reconcile"
        );
    }
    let edges_shown = doc["edges_shown"].as_u64().unwrap() as usize;
    assert!(edges_shown > 0 && edges_shown < 60 * 59, "{doc}");

    let (code, stdout, stderr) = run_cli_full(&base, &["graph"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.len() <= 8192,
        "bounded human is {} bytes",
        stdout.len()
    );
    assert!(
        stdout.starts_with("graph: 60 files, 3540 file edges,"),
        "{stdout}"
    );
    assert!(stdout.contains("edges omitted"), "{stdout}");
    assert!(
        stdout.contains("exact graph: vibe-assembly graph --full)"),
        "{stdout}"
    );

    // --full is exact on both shapes.
    let (code, stdout, stderr) = run_cli_full(&base, &["graph", "--json", "--full"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.len() > 8192, "full JSON is {} bytes", stdout.len());
    let full_doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(full_doc["edges"].as_array().unwrap().len(), 60 * 59);
    assert_eq!(full_doc["nodes"].as_array().unwrap().len(), 60);
    assert!(full_doc.get("document_omitted").is_none(), "{stdout}");
    assert!(full_doc.get("edges_total").is_none(), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["graph", "--full"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.len() > 8192, "full human is {} bytes", stdout.len());
    assert!(!stdout.contains("edges omitted"), "full human bounded");
    assert!(
        stdout.contains("dead-code candidates: 60"),
        "full human truncated"
    );

    // --full beside a subcommand that cannot honour it refuses.
    for args in [
        vec!["graph", "--full", "path", "func_0", "func_1"],
        vec!["graph", "--full", "export-diagram"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?} {stdout} {stderr}");
        assert!(
            stdout.contains("--full") || stderr.contains("--full"),
            "{args:?} {stdout} {stderr}"
        );
    }

    // Small graph: unchanged, no omission accounting.
    let small = base.join("small");
    std::fs::create_dir_all(&small).unwrap();
    std::fs::write(small.join("a.rs"), "pub fn aye() { bee(); }\n").unwrap();
    std::fs::write(small.join("b.rs"), "pub fn bee() {}\n").unwrap();
    let (code, stdout, stderr) = run_cli_full(&small, &["graph", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(!stdout.contains("document_omitted"), "{stdout}");
    assert!(!stdout.contains("edges_total"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&small, &["graph"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("a.rs -> b.rs"), "{stdout}");
    assert!(!stdout.contains("omitted"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn broken_ai_marker_refuses_by_name_instead_of_absent() {
    // ADR-477: a `.ai` that exists but is not a directory (a
    // regular file, a symlink to a file, a dangling symlink)
    // stops discovery by design (ADR-332), but every refusal
    // read it as absent: doctor/status answered "no .ai/
    // directory found" with next_action init_workspace, and
    // the prescribed `init .` then refused "already has a
    // .ai/ directory; run doctor" — a loop naming neither
    // the marker nor its shape. The refusal must name the
    // broken marker and prescribe moving it aside, and init
    // must name the shape it actually found.
    let base = std::env::temp_dir().join(format!("va-broken-marker-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    for shape in ["file", "symlink_file", "dangling"] {
        let dir = base.join(shape);
        std::fs::create_dir_all(&dir).unwrap();
        match shape {
            "file" => std::fs::write(dir.join(".ai"), "not a directory").unwrap(),
            "symlink_file" => {
                std::fs::write(dir.join("real"), "x").unwrap();
                #[cfg(unix)]
                std::os::unix::fs::symlink("real", dir.join(".ai")).unwrap();
            }
            _ => {
                #[cfg(unix)]
                std::os::unix::fs::symlink("no-such-target", dir.join(".ai")).unwrap();
            }
        }
        if dir.join(".ai").symlink_metadata().is_err() {
            continue; // symlink shapes are unix-only fixtures
        }
        for args in [
            vec!["doctor", "--json"],
            vec!["status", "--json"],
            vec!["sync", "export", "bundle.json", "--json"],
            vec!["agent", "plan-status", "plan-abc", "--json"],
        ] {
            let (code, stdout, stderr) = run_cli_full(&dir, &args);
            assert_eq!(code, 1, "{shape} {args:?}: {stdout} {stderr}");
            assert!(
                stdout.contains("broken .ai marker"),
                "{shape} {args:?} must name the broken marker: {stdout}"
            );
            assert!(
                !stdout.contains("init_workspace"),
                "{shape} {args:?} must not prescribe init over the marker: {stdout}"
            );
            assert!(
                stdout.contains("inspect"),
                "{shape} {args:?} names inspect: {stdout}"
            );
        }
        // The prescribed remedy binds: init names the shape
        // instead of claiming a directory is already there.
        let (code, stdout, stderr) = run_cli_full(&dir, &["init", ".", "--json"]);
        assert_eq!(code, 1, "{shape} init: {stdout} {stderr}");
        assert!(
            !stdout.contains("already has a .ai/ directory"),
            "{shape} init must not claim a directory: {stdout}"
        );
        assert!(
            stdout.contains("not a directory"),
            "{shape} init names the shape: {stdout}"
        );
        // Nothing was created or overwritten beside the marker.
        assert!(!dir.join("bundle.json").exists(), "{shape}");
    }

    // A genuinely absent marker keeps the init prescription.
    let empty = base.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let (code, stdout, _) = run_cli_full(&empty, &["doctor", "--json"]);
    assert_eq!(code, 1);
    assert!(stdout.contains("init_workspace"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn case_variant_ai_marker_refuses_instead_of_forking_workspace() {
    // ADR-500: a stated workspace under a case-variant
    // marker (`.AI`, the shape a restore or a hand-made
    // directory states on a case-sensitive filesystem)
    // read as absent: status prescribed `init .`, init
    // seeded a second `.ai/` beside the stated state,
    // and discovery from below ascended past it to an
    // ancestor workspace. The marker must refuse by name
    // with the rename that binds it, init must create
    // nothing beside it, and the renamed marker binds.
    let base = std::env::temp_dir().join(format!("va-case-marker-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    // The ancestor workspace discovery must not claim.
    let (code, stdout, stderr) = run_cli_full(&base, &["init", ".", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    // A full stated workspace, under the variant name.
    let seed = base.join("seed");
    let (code, stdout, stderr) = run_cli_full(&base, &["init", "seed", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let nested = base.join("nested");
    std::fs::create_dir_all(nested.join("deep")).unwrap();
    std::fs::rename(seed.join(".ai"), nested.join(".AI")).unwrap();
    if nested.join(".ai").symlink_metadata().is_ok() {
        // Case-insensitive filesystem: `.AI` is `.ai`
        // itself, so there is no variant to refuse.
        let _ = std::fs::remove_dir_all(&base);
        return;
    }
    for args in [
        vec!["doctor", "--json"],
        vec!["status", "--json"],
        vec!["agent", "plan-status", "plan-abc", "--json"],
        vec!["agent", "doctor", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&nested.join("deep"), &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(".AI") && stdout.contains("case-variant"),
            "{args:?} must name the stated marker: {stdout}"
        );
        assert!(
            stdout.contains("rename"),
            "{args:?} must prescribe the rename that binds it: {stdout}"
        );
        assert!(
            !stdout.contains("init_workspace"),
            "{args:?} must not prescribe init over the marker: {stdout}"
        );
    }
    // Init creates no second workspace beside the stated one.
    let (code, stdout, stderr) = run_cli_full(&nested, &["init", ".", "--json"]);
    assert_eq!(code, 1, "init: {stdout} {stderr}");
    assert!(
        stdout.contains(".AI") && stdout.contains("rename"),
        "init names the marker and the rename: {stdout}"
    );
    assert!(
        nested.join(".ai").symlink_metadata().is_err(),
        "init planted a canonical .ai beside the stated .AI"
    );
    assert!(nested.join(".AI/active_task.md").is_file());
    // The prescribed rename binds the stated workspace.
    std::fs::rename(nested.join(".AI"), nested.join(".ai")).unwrap();
    let (code, stdout, stderr) = run_cli_full(&nested.join("deep"), &["status", "--json"]);
    assert_eq!(code, 0, "renamed marker binds: {stdout} {stderr}");
    assert!(stdout.contains("nested"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn graph_path_json_names_next_action_for_every_outcome() {
    // ADR-479: the graph path result document was the one
    // status:error JSON document with no next_action pair, so a
    // cold agent had to parse the note prose (or a null note) to
    // learn whether it mistyped an endpoint or no path binds
    // within the hop bound. Every outcome now names its move:
    // an unknown endpoint is fix_arguments, a bounded no-path
    // is inspect, and a found path is none.
    let base = std::env::temp_dir().join(format!("va-graph-path-action-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("src")).unwrap();
    std::fs::write(
        base.join("src/a.rs"),
        "pub fn start_here() { middle_step(); }\n",
    )
    .unwrap();
    std::fs::write(
        base.join("src/b.rs"),
        "pub fn middle_step() { final_step(); }\n",
    )
    .unwrap();
    std::fs::write(base.join("src/c.rs"), "pub fn final_step() {}\n").unwrap();
    std::fs::write(base.join("src/d.rs"), "pub fn isolated() {}\n").unwrap();

    let (code, stdout, stderr) = run_cli_full(
        &base,
        &["graph", "--json", "path", "start_here", "nosuchsymbol"],
    );
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["status"], "error", "{stdout}");
    assert_eq!(doc["next_action"], "fix_arguments", "{stdout}");
    assert!(
        doc["next_action_detail"]
            .as_str()
            .is_some_and(|d| d.contains("nosuchsymbol")),
        "{stdout}"
    );

    let (code, stdout, stderr) = run_cli_full(
        &base,
        &["graph", "--json", "path", "isolated", "final_step"],
    );
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["status"], "error", "{stdout}");
    assert_eq!(doc["next_action"], "inspect", "{stdout}");
    assert!(
        doc["next_action_detail"]
            .as_str()
            .is_some_and(|d| d.contains("--max-hops")),
        "{stdout}"
    );

    let (code, stdout, stderr) = run_cli_full(
        &base,
        &["graph", "--json", "path", "start_here", "final_step"],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["status"], "ok", "{stdout}");
    assert_eq!(doc["found"], true, "{stdout}");
    assert_eq!(doc["next_action"], "none", "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn doctors_fail_unreadable_local_offer_record_instead_of_certifying_it() {
    // ADR-481 hostile hunt: a recorded local-node offer answer
    // that cannot bind (corrupt canonical record, or a stated
    // answer under a name no loader binds) rendered as a
    // passing human doctor check (ok:true, failures:0, exit 0,
    // "workspace files are healthy") and a mere agent-doctor
    // warning, with "offer record unreadable" buried in the
    // detail. Absence of the optional node stays a pass and a
    // coherent declined answer stays a pass; a stated record
    // that cannot bind fails both doctors by name, the verdict
    // stated local environment values already earned
    // (ADR-357/360).
    let base = std::env::temp_dir().join(format!("va-doctor-local-offer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Survivor: no recorded answer, dead Router. The optional
    // node is absent, which is a pass.
    let (code, stdout, _) = run_cli_env(&base, &["doctor", "--json"], &[]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");

    // Survivor: a coherent declined answer is a pass.
    std::fs::write(
        base.join(".ai/local_node.json"),
        "{\"version\":1,\"state\":\"declined\",\"host\":\"127.0.0.1\",\"port\":20129}",
    )
    .unwrap();
    let (code, stdout, _) = run_cli_env(&base, &["doctor", "--json"], &[]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    assert!(stdout.contains("offer declined"), "{stdout}");

    // A corrupt canonical record fails the human doctor.
    std::fs::write(base.join(".ai/local_node.json"), "not json").unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["doctor", "--json"], &[]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["failed"], true, "{stdout}");
    assert_eq!(doc["failures"], 1, "{stdout}");
    assert_eq!(doc["next_action"], "fix_doctor_checks", "{stdout}");
    let local = doc["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == "Vibe Local inference node")
        .expect("local check present");
    assert_eq!(local["ok"], false, "{stdout}");
    assert!(
        local["detail"]
            .as_str()
            .is_some_and(|d| d.contains("offer record unreadable")),
        "{stdout}"
    );

    // The agent doctor fails the same record, not a warning.
    let (code, stdout, stderr) = run_cli_env(&base, &["agent", "doctor", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    let local = doc["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == "vibe_local_reachable")
        .expect("local check present");
    assert_eq!(local["status"], "fail", "{stdout}");

    // A stated answer under a name no loader binds fails the
    // same way beside an absent canonical record.
    std::fs::remove_file(base.join(".ai/local_node.json")).unwrap();
    std::fs::write(
        base.join("local-node.json"),
        "{\"version\":1,\"state\":\"declined\",\"host\":\"127.0.0.1\",\"port\":20129}",
    )
    .unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["doctor", "--json"], &[]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("\"failures\": 1"), "{stdout}");
    assert!(stdout.contains("local-node.json"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn misplaced_session_trajectory_refuses_instead_of_reading_as_empty() {
    // ADR-482 hostile hunt: a session trajectory stated where
    // no loader binds it (at the workspace root, or inside
    // .ai/ under a case-variant, hyphen, backup, or .json
    // name) read as an empty session at exit 0, because every
    // session loader judged only the canonical
    // .ai/session.jsonl, so a restored or moved trajectory
    // looked lost and the next persist planted a fresh
    // canonical file beside the stated history. A stated
    // trajectory that cannot bind refuses by name on the
    // checked session surface; an absent trajectory and a
    // generic root session.json stay unjudged.
    let base = std::env::temp_dir().join(format!("va-session-misplaced-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Survivor: no trajectory stated anywhere is an empty
    // session, and a generic root session.json is not
    // Assembly state.
    std::fs::write(base.join("session.json"), "{}\n").unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["session", "status", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"len\": 0"), "{stdout}");
    std::fs::remove_file(base.join("session.json")).unwrap();

    for stated in [
        "session.jsonl",
        ".ai/Session.jsonl",
        ".ai/session-jsonl",
        ".ai/session.json",
        ".ai/session.jsonl.bak",
    ] {
        std::fs::write(base.join(stated), "garbage\n").unwrap();
        let (code, stdout, stderr) = run_cli_env(&base, &["session", "status", "--json"], &[]);
        assert_eq!(code, 1, "{stated}: {stdout} {stderr}");
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(doc["next_action"], "inspect", "{stated}: {stdout}");
        assert!(
            doc["error"]
                .as_str()
                .is_some_and(|e| e.contains(stated) && e.contains(".ai/session.jsonl")),
            "{stated}: {stdout}"
        );
        // A mutation refuses the same way and plants no
        // canonical file beside the stated trajectory.
        let (code, stdout, stderr) = run_cli_env(
            &base,
            &["session", "rollback", "--to-verified", "--json"],
            &[],
        );
        assert_eq!(code, 1, "{stated}: {stdout} {stderr}");
        assert!(stdout.contains(stated), "{stated}: {stdout}");
        // On a case-insensitive filesystem (Windows) the
        // case-variant stated file IS the canonical path, so
        // existence there is the stated file itself, not a
        // planted canonical (ADR-495 CI fix).
        if !stated.eq_ignore_ascii_case(".ai/session.jsonl") {
            assert!(
                !base.join(".ai/session.jsonl").exists(),
                "{stated}: canonical planted beside stated trajectory"
            );
        }
        std::fs::remove_file(base.join(stated)).unwrap();
    }

    // Survivor again once the stated file is gone.
    let (code, stdout, stderr) = run_cli_env(&base, &["session", "status", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"len\": 0"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn up_refuses_unreadable_local_offer_record_instead_of_certifying_ready() {
    // ADR-483 hostile hunt: `up` judged every stated
    // configuration census the doctors judge (local
    // environment, run environment, prompt registries, core
    // contract files, per-mode pins) except the recorded
    // local-node offer answer, so a corrupt or misplaced
    // record answered ready at exit 0 with next_action
    // start_router_or_offline_mock and vibe_local plain
    // offline, certifying readiness over stated consent no
    // loader could bind (local routing off, no offer made)
    // one wave after both doctors learned to fail it
    // (ADR-481). Absence of the optional node and a coherent
    // declined answer stay ready; a record that cannot bind
    // fails `up` by name.
    let base = std::env::temp_dir().join(format!("va-up-local-offer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Survivor: no recorded answer, dead Router.
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        doc["next_action"], "start_router_or_offline_mock",
        "{stdout}"
    );
    assert!(doc.get("local_offer_record").is_none(), "{stdout}");

    // Survivor: a coherent declined answer stays ready.
    std::fs::write(
        base.join(".ai/local_node.json"),
        "{\"version\":1,\"state\":\"declined\",\"host\":\"127.0.0.1\",\"port\":20129}",
    )
    .unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc.get("local_offer_record").is_none(), "{stdout}");

    // A corrupt canonical record fails `up` by name.
    std::fs::write(base.join(".ai/local_node.json"), "not json").unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["next_action"], "fix_local_offer_record", "{stdout}");
    assert_eq!(
        doc["local_offer_record"]["status"], "invalid_configuration",
        "{stdout}"
    );
    assert!(
        doc["local_offer_record"]["detail"]
            .as_str()
            .is_some_and(|d| d.contains("local_node.json")),
        "{stdout}"
    );

    // The human report states NOT READY and names the record.
    let (code, stdout, stderr) = run_cli_env(&base, &["up"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("NOT READY"), "{stdout}");
    assert!(stdout.contains("local_node.json"), "{stdout}");

    // A stated answer under a name no loader binds fails the
    // same way beside an absent canonical record.
    std::fs::remove_file(base.join(".ai/local_node.json")).unwrap();
    std::fs::write(
        base.join("local-node.json"),
        "{\"version\":1,\"state\":\"declined\",\"host\":\"127.0.0.1\",\"port\":20129}",
    )
    .unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["next_action"], "fix_local_offer_record", "{stdout}");
    assert!(
        doc["local_offer_record"]["detail"]
            .as_str()
            .is_some_and(|d| d.contains("local-node.json")),
        "{stdout}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn up_refuses_garbage_model_files_instead_of_certifying_ready() {
    // ADR-502 hostile hunt: `up` judged every stated
    // configuration census the doctors judge (local
    // environment, run environment, prompt registries, core
    // contract files, per-mode pins, the local offer record)
    // except the stated model files themselves, so a garbage
    // .ai/model_combo.txt, .ai/model_knowledge.json, or
    // .ai/agent_roles.json answered ready at exit 0 with
    // next_action start_router_or_offline_mock while both
    // doctors failed all three (ADR-379) and `models`
    // refused the workspace outright. Seeded files and an
    // absent role map stay ready; a stated model file that
    // cannot bind fails `up` by name.
    let base = std::env::temp_dir().join(format!("va-up-model-files-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let ai = base.join(".ai");
    let seeded_knowledge = std::fs::read_to_string(ai.join("model_knowledge.json")).unwrap();

    // Survivor: seeded combo and knowledge, no role map.
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        doc["next_action"], "start_router_or_offline_mock",
        "{stdout}"
    );
    assert!(doc.get("model_files").is_none(), "{stdout}");

    // Each garbage stated model file fails `up` by name.
    for (file, garbage, restore) in [
        (
            "model_combo.txt",
            "boss: not a model line\n",
            Some("gpt-4o-mini\n".to_string()),
        ),
        (
            "model_knowledge.json",
            "garbage{",
            Some(seeded_knowledge.clone()),
        ),
        ("agent_roles.json", "garbage{", None),
    ] {
        std::fs::write(ai.join(file), garbage).unwrap();
        let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
        assert_eq!(code, 1, "{file}: {stdout} {stderr}");
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(doc["next_action"], "fix_model_files", "{file}: {stdout}");
        assert_eq!(
            doc["model_files"]["status"], "invalid_configuration",
            "{file}: {stdout}"
        );
        assert!(
            doc["model_files"]["detail"]
                .as_str()
                .is_some_and(|d| d.contains(file)),
            "{file}: {stdout}"
        );
        match restore {
            Some(body) => std::fs::write(ai.join(file), body).unwrap(),
            None => std::fs::remove_file(ai.join(file)).unwrap(),
        }
    }

    // The human report states NOT READY and names the file.
    std::fs::write(ai.join("agent_roles.json"), "garbage{").unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["up"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("NOT READY"), "{stdout}");
    assert!(stdout.contains("agent_roles.json"), "{stdout}");
    std::fs::remove_file(ai.join("agent_roles.json")).unwrap();

    // Survivor again once every stated file binds.
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc.get("model_files").is_none(), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_doctor_and_up_fail_violated_ticket_contract_instead_of_certifying_it() {
    // ADR-503 hostile hunt: the agent doctor judged every
    // stated census beside the ticket contract itself
    // (role map, model files, run environment, prompt
    // registries, core contract placement, per-mode pins,
    // session trajectory, current-state singletons), and
    // `up` judged the same censuses, but neither judged
    // .ai/active_task.md: a Queue stating duplicate ticket
    // ids passed the agent doctor with no contract check
    // at all and answered `up` ready at exit 0 while
    // status exited 2 on the contract violation and the
    // human doctor failed it. A missing active_task.md
    // beside a stated .ai/ certified the same way. The
    // seeded contract stays a pass with no check riding;
    // a violated or missing contract fails both surfaces
    // by name.
    let base = std::env::temp_dir().join(format!("va-ticket-contract-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let task_path = base.join(".ai/active_task.md");
    let pristine = std::fs::read_to_string(&task_path).unwrap();

    // Survivor: seeded contract, dead Router. The agent
    // doctor still fails router_reachable in this harness,
    // so the survivor claim is the absent contract check.
    let (code, stdout, stderr) = run_cli_env(&base, &["agent", "doctor", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(!stdout.contains("ticket_contract_consistent"), "{stdout}");
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc.get("ticket_contract").is_none(), "{stdout}");

    // A violated contract fails both surfaces by name.
    let violated = pristine
        .replace("- **current_ticket:** none", "- **current_ticket:** T-1")
        .replace(
            "- **remaining_tickets:** none",
            "- **remaining_tickets:** T-1",
        )
        .replace("- **id:** none", "- **id:** T-1")
        .replace(
            "|------:|----|-------|--------|--------|------------|",
            "|------:|----|-------|--------|--------|------------|\n\
             | 1 | T-1 | First | pending | S | none |\n\
             | 2 | T-1 | Duplicate id | done | S | none |",
        );
    std::fs::write(&task_path, &violated).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["agent", "doctor", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(
        stdout.contains("\"ticket_contract_consistent\"")
            && stdout.contains("\"status\":\"fail\"")
            && stdout.contains("duplicate id T-1"),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["next_action"], "fix_ticket_contract", "{stdout}");
    assert_eq!(
        doc["ticket_contract"]["status"], "invalid_configuration",
        "{stdout}"
    );
    assert!(
        doc["ticket_contract"]["detail"]
            .as_str()
            .is_some_and(|d| d.contains("duplicate id T-1")),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_env(&base, &["up"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("NOT READY"), "{stdout}");
    assert!(stdout.contains("duplicate id T-1"), "{stdout}");

    // A missing contract beside a stated .ai/ fails the
    // same way instead of reading as no work scoped.
    std::fs::remove_file(&task_path).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["agent", "doctor", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(
        stdout.contains("\"ticket_contract_consistent\"")
            && stdout.contains("active_task.md is missing"),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["next_action"], "fix_ticket_contract", "{stdout}");
    assert!(
        doc["ticket_contract"]["detail"]
            .as_str()
            .is_some_and(|d| d.contains("active_task.md is missing")),
        "{stdout}"
    );

    // Survivor again once the seeded contract binds.
    std::fs::write(&task_path, &pristine).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc.get("ticket_contract").is_none(), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn up_fails_duplicate_current_state_singletons_and_misplaced_trajectory() {
    // ADR-505 hostile hunt: `up` judged the ticket
    // contract (ADR-503) and every stated model file
    // (ADR-502) but not the two stated-state censuses both
    // doctors judge beside them: a current_state.md
    // stating Blockers twice (ADR-499) and a session
    // trajectory stated where no loader binds it
    // (ADR-484) each answered `up --json` ready at exit 0
    // with next_action start_router_or_offline_mock while
    // status exited 2 on the singleton ambiguity and both
    // doctors failed each shape by name. Seeded state and
    // an absent trajectory stay ready; each stated shape
    // that cannot bind fails `up` by name.
    let base = std::env::temp_dir().join(format!("va-up-stated-state-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let state_path = base.join(".ai/current_state.md");
    let pristine = std::fs::read_to_string(&state_path).unwrap();

    // Survivor: seeded singletons, no trajectory stated.
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc.get("current_state_singletons").is_none(), "{stdout}");
    assert!(doc.get("stated_session_trajectory").is_none(), "{stdout}");

    // A second stated Blockers fails `up` by name.
    std::fs::write(
        &state_path,
        format!("{pristine}- **Blockers:** second stated blocker.\n"),
    )
    .unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        doc["next_action"], "fix_current_state_singletons",
        "{stdout}"
    );
    assert_eq!(
        doc["current_state_singletons"]["status"], "invalid_configuration",
        "{stdout}"
    );
    assert!(
        doc["current_state_singletons"]["detail"]
            .as_str()
            .is_some_and(|d| d.contains("`Blockers` stated 2 times")),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_env(&base, &["up"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("NOT READY"), "{stdout}");
    assert!(stdout.contains("Blockers"), "{stdout}");
    std::fs::write(&state_path, &pristine).unwrap();

    // A trajectory stated where no loader binds it fails
    // the same way.
    std::fs::write(base.join(".ai/session.json"), "{}\n").unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["next_action"], "fix_session_trajectory", "{stdout}");
    assert_eq!(
        doc["stated_session_trajectory"]["status"], "invalid_configuration",
        "{stdout}"
    );
    assert!(
        doc["stated_session_trajectory"]["detail"]
            .as_str()
            .is_some_and(|d| d.contains(".ai/session.json")),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_env(&base, &["up"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("NOT READY"), "{stdout}");
    assert!(stdout.contains(".ai/session.json"), "{stdout}");
    std::fs::remove_file(base.join(".ai/session.json")).unwrap();

    // Survivor again once every stated shape binds.
    let (code, stdout, stderr) = run_cli_env(&base, &["up", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc.get("current_state_singletons").is_none(), "{stdout}");
    assert!(doc.get("stated_session_trajectory").is_none(), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn status_json_states_blockers_instead_of_answering_run_task_over_them() {
    // ADR-506 hostile hunt: the human status prints the
    // stated Blockers from .ai/current_state.md, but
    // `status --json` omitted them entirely and still
    // answered next_action run_task (or resume over scoped
    // work), so a cold agent switching on the JSON verdict
    // started work over a blocker the workspace stated in
    // plain text. No stated blockers keep blockers null
    // and the run_task/resume verdicts; stated blockers
    // ride the document and answer inspect naming them.
    let base = std::env::temp_dir().join(format!("va-status-blockers-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let state_path = base.join(".ai/current_state.md");
    let pristine = std::fs::read_to_string(&state_path).unwrap();

    // Survivor: seeded Blockers: None. states no blocker.
    let (code, stdout, stderr) = run_cli_env(&base, &["status", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc["blockers"].is_null(), "{stdout}");
    assert_eq!(doc["next_action"], "run_task", "{stdout}");

    // A stated blocker rides the JSON document and the
    // verdict names it instead of answering run_task.
    let blocked = pristine.replace(
        "- **Blockers:** None.",
        "- **Blockers:** waiting on owner API key approval.",
    );
    std::fs::write(&state_path, &blocked).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["status"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(
        stdout.contains("Blockers: waiting on owner API key approval."),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_env(&base, &["status", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        doc["blockers"], "waiting on owner API key approval.",
        "{stdout}"
    );
    assert_eq!(doc["next_action"], "inspect", "{stdout}");
    assert!(
        doc["next_action_detail"]
            .as_str()
            .is_some_and(|d| d.contains("waiting on owner API key approval")),
        "{stdout}"
    );

    // Scoped work under a stated blocker answers inspect,
    // never resume over it.
    let task_path = base.join(".ai/active_task.md");
    let task = std::fs::read_to_string(&task_path).unwrap();
    let scoped = task
        .replace("- **current_ticket:** none", "- **current_ticket:** T-1")
        .replace(
            "- **remaining_tickets:** none",
            "- **remaining_tickets:** T-1",
        )
        .replace("- **id:** none", "- **id:** T-1")
        .replace(
            "|------:|----|-------|--------|--------|------------|",
            "|------:|----|-------|--------|--------|------------|\n\
             | 1 | T-1 | First | pending | S | none |",
        );
    let scoped = format!(
        "{scoped}\n## Ticket T-1\n### Meta\n- **status:** pending\n\
         - **effort:** S\n- **depends_on:** none\n- **files_allowed:**\n  - src/lib.rs\n\n\
         ### Steps\n1. Do the work.\n\n### relay_notes\n- (empty)\n"
    );
    std::fs::write(&task_path, &scoped).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["status", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["next_action"], "inspect", "{stdout}");

    // Clearing the blocker restores the resume verdict.
    std::fs::write(&state_path, &pristine).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["status", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(doc["blockers"].is_null(), "{stdout}");
    assert_eq!(doc["next_action"], "resume", "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn models_and_status_refuse_garbage_role_map_instead_of_certifying_defaults() {
    // ADR-507 hostile hunt: `models` refused a garbage
    // combo and knowledge table (ADR-192) and both doctors
    // and `up` fail a garbage .ai/agent_roles.json
    // (ADR-379/ADR-502), but `models` and `status` silently
    // ignored the stated role map and certified the
    // default allocation and a run_task verdict beside it,
    // while the README model-files sentence claimed
    // `models` refuses the stated files. An absent or valid
    // role map stays a pass; a stated map that cannot bind
    // refuses both surfaces by name.
    let base = std::env::temp_dir().join(format!("va-role-map-refusal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let roles_path = base.join(".ai/agent_roles.json");

    // Survivor: no role map stated.
    let (code, stdout, stderr) = run_cli_env(&base, &["models", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let (code, stdout, stderr) = run_cli_env(&base, &["status", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    // A garbage stated role map refuses models and status
    // by name, human and JSON.
    std::fs::write(&roles_path, "garbage{").unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["models"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stderr.contains("agent_roles.json"), "{stdout} {stderr}");
    let (code, stdout, stderr) = run_cli_env(&base, &["models", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["next_action"], "inspect", "{stdout}");
    assert!(
        doc["error"]
            .as_str()
            .is_some_and(|e| e.contains("agent_roles.json")),
        "{stdout}"
    );
    let (code, stdout, stderr) = run_cli_env(&base, &["status"], &[]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("agent_roles.json"), "{stdout}");
    let (code, stdout, stderr) = run_cli_env(&base, &["status", "--json"], &[]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!(
        doc["contract_violation"]
            .as_str()
            .is_some_and(|v| v.contains("agent_roles.json")),
        "{stdout}"
    );
    assert_eq!(doc["next_action"], "inspect", "{stdout}");
    assert!(
        doc["next_action_detail"]
            .as_str()
            .is_some_and(|d| d.contains(".ai/agent_roles.json")),
        "{stdout}"
    );
    std::fs::remove_file(&roles_path).unwrap();

    // A role map stated where no loader binds it refuses
    // the same way instead of reading as defaults.
    std::fs::write(base.join("agent_roles.json"), "garbage{").unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["models", "--json"], &[]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("agent_roles.json"), "{stdout}");
    let (code, stdout, stderr) = run_cli_env(&base, &["status", "--json"], &[]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("agent_roles.json"), "{stdout}");
    std::fs::remove_file(base.join("agent_roles.json")).unwrap();

    // Survivor: a valid stated role map binds.
    std::fs::write(
        &roles_path,
        "{\"version\":3,\"roles\":{\"boss\":{\"model\":\"gpt-5\"}}}",
    )
    .unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["models", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let (code, stdout, stderr) = run_cli_env(&base, &["status", "--json"], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn status_refuses_garbage_model_files_instead_of_answering_run_task() {
    // ADR-511 hostile hunt: `models` refuses a garbage
    // combo and knowledge table (ADR-192), both doctors
    // and `up` fail every stated model file that cannot
    // bind (ADR-379/ADR-418/ADR-421/ADR-502), and ADR-507
    // taught `status` the stated role map, but status
    // still certified a run_task verdict at exit 0 beside
    // a garbage .ai/model_combo.txt, a garbage
    // .ai/model_knowledge.json, a per-mode pin stating
    // two models, and a combo stated at the workspace
    // root, because Workspace::load never judged the
    // model files. An absent or valid stated model file
    // stays a pass; one that cannot bind states the load
    // violation status exits 2 on, naming the file.
    let base = std::env::temp_dir().join(format!("va-model-file-status-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    let status_json = |base: &Path| {
        let (code, stdout, stderr) = run_cli_env(base, &["status", "--json"], &[]);
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        (code, doc, stdout, stderr)
    };

    // Survivor: no model file stated.
    let (code, doc, stdout, stderr) = status_json(&base);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(
        doc["contract_violation"],
        serde_json::Value::Null,
        "{stdout}"
    );

    // A garbage combo refuses status by name, human and JSON.
    std::fs::write(base.join(".ai/model_combo.txt"), "- yaml: style\n").unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["status"], &[]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("model_combo.txt"), "{stdout}");
    assert!(!stdout.contains("fix .ai/active_task.md"), "{stdout}");
    let (code, doc, stdout, stderr) = status_json(&base);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(
        doc["contract_violation"]
            .as_str()
            .is_some_and(|v| v.contains("model_combo.txt")),
        "{stdout}"
    );
    assert_eq!(doc["next_action"], "inspect", "{stdout}");
    assert!(
        doc["next_action_detail"]
            .as_str()
            .is_some_and(|d| d.contains("model_combo.txt")),
        "{stdout}"
    );
    std::fs::remove_file(base.join(".ai/model_combo.txt")).unwrap();

    // A garbage knowledge table refuses the same way.
    std::fs::write(base.join(".ai/model_knowledge.json"), "garbage{").unwrap();
    let (code, doc, stdout, stderr) = status_json(&base);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(
        doc["contract_violation"]
            .as_str()
            .is_some_and(|v| v.contains("model_knowledge.json")),
        "{stdout}"
    );
    assert_eq!(doc["next_action"], "inspect", "{stdout}");
    std::fs::remove_file(base.join(".ai/model_knowledge.json")).unwrap();

    // A per-mode pin stating two models refuses by name.
    std::fs::create_dir_all(base.join(".ai/models")).unwrap();
    std::fs::write(
        base.join(".ai/models/code.txt"),
        "first-model\nsecond-model\n",
    )
    .unwrap();
    let (code, doc, stdout, stderr) = status_json(&base);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(
        doc["contract_violation"]
            .as_str()
            .is_some_and(|v| v.contains("code.txt")),
        "{stdout}"
    );
    std::fs::remove_dir_all(base.join(".ai/models")).unwrap();

    // A combo stated where no loader binds it refuses
    // instead of reading as the Router assignment alone.
    std::fs::write(base.join("model_combo.txt"), "some-model\n").unwrap();
    let (code, doc, stdout, stderr) = status_json(&base);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(
        doc["contract_violation"]
            .as_str()
            .is_some_and(|v| v.contains("model_combo.txt")),
        "{stdout}"
    );
    std::fs::remove_file(base.join("model_combo.txt")).unwrap();

    // Survivor: a valid stated combo binds.
    std::fs::write(base.join(".ai/model_combo.txt"), "some-model\n").unwrap();
    let (code, doc, stdout, stderr) = status_json(&base);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(
        doc["contract_violation"],
        serde_json::Value::Null,
        "{stdout}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn doctors_fail_misplaced_session_trajectory_instead_of_certifying_it() {
    // ADR-484 hostile hunt: a session trajectory stated
    // where no loader binds it refused on the checked
    // session surfaces (ADR-482) but both doctors still
    // certified the workspace healthy beside it (human
    // doctor failures 0 at exit 0, agent doctor no session
    // check at all), because neither doctor judged the
    // stated trajectory, so a cold agent pre-flighting
    // with doctor was sent onward over stated history the
    // next session read would refuse. An absent trajectory
    // and a generic root session.json stay passes; a
    // stated trajectory that cannot bind fails both
    // doctors by name.
    let base = std::env::temp_dir().join(format!("va-doctor-session-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_env(&base, &["init", "."], &[]);
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Survivor: no trajectory stated anywhere, and a
    // generic root session.json is not Assembly state.
    std::fs::write(base.join("session.json"), "{}\n").unwrap();
    let (code, stdout, _) = run_cli_env(&base, &["doctor", "--json"], &[]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");
    assert!(!stdout.contains("stated session trajectory"), "{stdout}");
    std::fs::remove_file(base.join("session.json")).unwrap();

    for stated in ["session.jsonl", ".ai/session.jsonl.bak"] {
        std::fs::write(base.join(stated), "garbage\n").unwrap();

        // The human doctor fails it by name.
        let (code, stdout, stderr) = run_cli_env(&base, &["doctor", "--json"], &[]);
        assert_eq!(code, 2, "{stated}: {stdout} {stderr}");
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(doc["failures"], 1, "{stated}: {stdout}");
        assert_eq!(
            doc["next_action"], "fix_doctor_checks",
            "{stated}: {stdout}"
        );
        let session = doc["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "stated session trajectory binds")
            .expect("session check present");
        assert_eq!(session["ok"], false, "{stated}: {stdout}");
        assert!(
            session["detail"]
                .as_str()
                .is_some_and(|d| d.contains(stated) && d.contains(".ai/session.jsonl")),
            "{stated}: {stdout}"
        );

        // The agent doctor fails the same stated file.
        let (code, stdout, stderr) = run_cli_env(&base, &["agent", "doctor", "--json"], &[]);
        assert_eq!(code, 1, "{stated}: {stdout} {stderr}");
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        let session = doc["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "stated_session_trajectory")
            .expect("session check present");
        assert_eq!(session["status"], "fail", "{stated}: {stdout}");
        assert!(
            session["detail"]
                .as_str()
                .is_some_and(|d| d.contains(stated)),
            "{stated}: {stdout}"
        );

        std::fs::remove_file(base.join(stated)).unwrap();
    }

    // Survivor again once the stated file is gone.
    let (code, stdout, _) = run_cli_env(&base, &["doctor", "--json"], &[]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn duplicate_current_state_singletons_fail_status_and_both_doctors() {
    // ADR-499: current_state.md states its operational
    // singletons once. A second Blockers or Active
    // Milestone statement (the append-instead-of-edit
    // shape) was dropped by the first-statement reader:
    // status showed no blocker, contract_violation was
    // null, and both doctors certified the workspace
    // beside a stated launch blocker no surface named.
    let base = std::env::temp_dir().join(format!("va-state-singletons-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["init", ".", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let state_path = base.join(".ai/current_state.md");
    let pristine = std::fs::read_to_string(&state_path).unwrap();

    // Survivor: the seeded singletons bind, and a repeated
    // non-singleton field stays a per-entry field.
    std::fs::write(
        &state_path,
        format!("{pristine}- **Date:** one\n- **Date:** two\n"),
    )
    .unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["status", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"contract_violation\": null"), "{stdout}");
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");

    for (appended, named) in [
        (
            "- **Blockers:** Router credentials missing, launch blocked.\n",
            "Blockers",
        ),
        (
            "- **active milestone:** Second milestone\n",
            "Active Milestone",
        ),
    ] {
        std::fs::write(&state_path, format!("{pristine}{appended}")).unwrap();
        let (code, stdout, stderr) = run_cli_full(&base, &["status", "--json"]);
        assert_eq!(code, 2, "{named}: {stdout} {stderr}");
        assert!(
            stdout.contains("Ambiguous current_state.md")
                && stdout.contains(named)
                && stdout.contains("stated 2 times")
                && stdout.contains("fix .ai/current_state.md"),
            "{named}: {stdout}"
        );
        let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
        assert_eq!(code, 2, "{named}: {stdout}");
        assert!(
            stdout.contains("current state singletons stated once") && stdout.contains(named),
            "{named}: {stdout}"
        );
        let (code, stdout, _) = run_cli_full(&base, &["agent", "doctor", "--json"]);
        assert_eq!(code, 1, "{named}: {stdout}");
        assert!(
            stdout.contains("\"current_state_singletons\"")
                && stdout.contains("\"status\":\"fail\"")
                && stdout.contains(named),
            "{named}: {stdout}"
        );
    }

    // Survivor again once each singleton is stated once.
    std::fs::write(&state_path, &pristine).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["status", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let (code, stdout, _) = run_cli_full(&base, &["doctor", "--json"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("\"failures\": 0"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn session_rollback_head_survives_reload_instead_of_snapping_to_last_node() {
    // ADR-508: `session rollback` reported rolled_back with
    // the new head and persisted the trajectory, but the
    // checkpoint carried only nodes, so the next process
    // loaded the head as the last node and the rollback
    // silently never happened.
    let base = std::env::temp_dir().join(format!("va-rollback-head-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    let session_path = base.join(".ai/session.jsonl");
    let seeded = "{\"id\":1,\"parents\":[],\"label\":\"prompt\",\"content_hash\":0,\"state_hash\":0}\n{\"id\":2,\"parents\":[1],\"label\":\"thought\",\"content_hash\":0,\"state_hash\":0}\n";
    std::fs::write(&session_path, seeded).unwrap();

    // Survivor: the un-rolled trajectory heads at its last node.
    let (code, stdout, stderr) = run_cli_full(&base, &["session", "status", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"head\": 2"), "{stdout}");

    let (code, stdout, stderr) =
        run_cli_full(&base, &["session", "rollback", "--to", "1", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"new_head\":1"), "{stdout}");

    // A fresh process must see the rolled-back head and path,
    // with both nodes still in the DAG.
    let (code, stdout, stderr) = run_cli_full(&base, &["session", "status", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"head\": 1"), "{stdout}");
    assert!(stdout.contains("\"len\": 2"), "{stdout}");

    // Forking from the restored head branches there and the
    // fork marker becomes the head the next process sees.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &["session", "fork", "1", "--reason", "retry", "--json"],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"new_head\":3"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["session", "status", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"head\": 3"), "{stdout}");

    // A stated head that cannot bind refuses instead of
    // loading some other head: unknown node, the last node
    // restated (the writer never states that head), and a
    // head stated before later nodes.
    for hostile in [
        format!("{seeded}{{\"head\":99}}\n"),
        format!("{seeded}{{\"head\":2}}\n"),
        "{\"id\":1,\"parents\":[],\"label\":\"prompt\",\"content_hash\":0,\"state_hash\":0}\n{\"head\":1}\n{\"id\":2,\"parents\":[1],\"label\":\"thought\",\"content_hash\":0,\"state_hash\":0}\n".to_string(),
        "{\"head\":1}\n".to_string(),
    ] {
        std::fs::write(&session_path, &hostile).unwrap();
        let (code, stdout, stderr) = run_cli_full(&base, &["session", "status", "--json"]);
        assert_ne!(code, 0, "{hostile}: {stdout} {stderr}");
        assert!(stdout.contains("head"), "{hostile}: {stdout}");
    }

    // Survivor again: the plain seeded trajectory still loads.
    std::fs::write(&session_path, seeded).unwrap();
    let (code, stdout, stderr) = run_cli_full(&base, &["session", "status", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"head\": 2"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn session_compaction_survives_reload_instead_of_reexpanding_the_surface() {
    // ADR-509: `session compact` reported the collapsed
    // surface and persisted a Compacted node, but the next
    // process rebuilt the surface from every node on the
    // path, Compacted node included, so the compaction
    // silently never happened and the same range compacted
    // again over the full history.
    let base = std::env::temp_dir().join(format!("va-compact-reload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_cli_full(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(
        base.join(".ai/session.jsonl"),
        "{\"id\":1,\"parents\":[],\"label\":\"prompt\",\"content_hash\":0,\"state_hash\":0}\n{\"id\":2,\"parents\":[1],\"label\":\"thought\",\"content_hash\":0,\"state_hash\":0}\n{\"id\":3,\"parents\":[2],\"label\":\"thought\",\"content_hash\":0,\"state_hash\":0}\n",
    )
    .unwrap();

    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "session",
            "compact",
            "--from",
            "1",
            "--to",
            "2",
            "--summary",
            "collapsed one",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"surface_len\":2"), "{stdout}");

    // A range starting inside the recorded summary states
    // no surface boundary after reload; it refuses instead
    // of compacting the re-expanded history, and the DAG
    // keeps exactly the first compaction.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "session",
            "compact",
            "--from",
            "2",
            "--to",
            "3",
            "--summary",
            "overlapping",
            "--json",
        ],
    );
    assert_ne!(code, 0, "{stdout} {stderr}");
    let (code, stdout, stderr) = run_cli_full(&base, &["session", "status", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"len\": 4"), "{stdout}");
    assert!(stdout.contains("\"head\": 4"), "{stdout}");

    // Survivor: widening the recorded summary over node 3
    // collapses the summary item and node 3 into one item;
    // the Compacted node itself is not a surface item.
    let (code, stdout, stderr) = run_cli_full(
        &base,
        &[
            "session",
            "compact",
            "--from",
            "1",
            "--to",
            "3",
            "--summary",
            "collapsed all",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"surface_len\":1"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["session", "status", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("\"len\": 5"), "{stdout}");
    assert!(stdout.contains("\"head\": 5"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}
