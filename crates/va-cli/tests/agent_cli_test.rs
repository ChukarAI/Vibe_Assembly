//! Integration tests for the `agent` command group (ADR-023): the
//! scriptable surface an external agent drives — role maps, Router model
//! discovery, structured runs. Everything here runs offline (no Router);
//! the Router-dependent paths are covered by the MCP unit tests, which
//! assert the unreachable case explicitly.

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

fn fresh_workspace(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let base = std::env::temp_dir().join(format!("va-agent-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (ok, out, err) = run_cli(&base, &["init", "demo"]);
    assert!(ok, "init failed: {out} {err}");
    let root = base.join("demo");
    (base, root)
}

fn json_of(stdout: &str) -> serde_json::Value {
    serde_json::from_str(stdout).unwrap_or_else(|e| panic!("stdout is not JSON: {e}\n{stdout}"))
}

#[test]
fn cli_version_starts_on_a_1mib_main_stack() {
    // Regression guard for the Windows CI stack overflow (0c92780): the
    // debug build of the clap command tree needs ~1.3 MiB of stack at
    // parse time, more than the 1 MiB main-thread stack Windows gives a
    // process — every CLI invocation, even `--version`, aborted before
    // doing anything. The fix runs `main` on a worker thread with an
    // explicit 8 MiB stack (va_core::process::run_with_large_stack); a
    // spawned child gets a 1 MiB main stack on Windows by PE default,
    // so starting the binary at all is the guard.
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .arg("--version")
        .output()
        .expect("run vibe-assembly --version");
    assert!(
        output.status.success(),
        "vibe-assembly --version failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.starts_with("vibe-assembly "),
        "unexpected --version output: {stdout}"
    );
}

#[test]
fn fresh_init_models_json_works() {
    let (base, root) = fresh_workspace("models");
    // Regression guard for F4: `models` used to fail on a fresh workspace
    // because init never seeded .ai/model_knowledge.json.
    assert!(root.join(".ai").join("model_knowledge.json").is_file());
    let (ok, out, err) = run_cli(&root, &["models", "--json"]);
    assert!(ok, "models --json failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["live"], false);
    assert!(
        doc["assignments"]["boss"]["model"].as_str().is_some(),
        "offline allocation must assign a boss: {out}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_roles_round_trip() {
    let (base, root) = fresh_workspace("roles");
    let (ok, out, _) = run_cli(&root, &["agent", "roles", "--json"]);
    assert!(ok, "roles --json failed: {out}");
    assert_eq!(json_of(&out)["file_exists"], false);

    let (ok, out, err) = run_cli(
        &root,
        &[
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--model",
            "gpt-5",
            "--effort",
            "high",
        ],
    );
    assert!(ok, "roles-set failed: {out} {err}");

    // The file on disk must be the strict format (valid by construction).
    let text = std::fs::read_to_string(root.join(".ai").join("agent_roles.json")).unwrap();
    assert!(text.contains("gpt-5"), "saved role map: {text}");

    // Re-setting the model without --effort preserves the effort.
    let (ok, _, err) = run_cli(
        &root,
        &["agent", "roles-set", "--role", "boss", "--model", "gpt-5.1"],
    );
    assert!(ok, "roles-set (effort-preserving) failed: {err}");
    let (ok, out, _) = run_cli(&root, &["agent", "roles", "--json"]);
    assert!(ok, "roles --json failed: {out}");
    let doc = json_of(&out);
    assert_eq!(doc["roles"]["boss"]["model"], "gpt-5.1");
    assert_eq!(doc["roles"]["boss"]["effort"], "high");

    // Unknown roles fail closed, never silently accepted.
    let (ok, _, err) = run_cli(
        &root,
        &["agent", "roles-set", "--role", "bogus", "--model", "x"],
    );
    assert!(!ok, "unknown role must fail");
    assert!(err.contains("unknown role"), "stderr: {err}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_roles_validate_offline_is_unvalidated() {
    let (base, root) = fresh_workspace("validate");
    let (ok, _, err) = run_cli(
        &root,
        &[
            "agent",
            "roles-set",
            "--role",
            "code",
            "--model",
            "qwen3-coder",
        ],
    );
    assert!(ok, "roles-set failed: {err}");
    // The Router is offline in the test sandbox: validation degrades to
    // "unvalidated" and still exits 0 — it must not fail a run that
    // cannot know.
    let (ok, out, err) = run_cli(&root, &["agent", "roles-validate", "--json"]);
    assert!(ok, "roles-validate failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["router_reachable"], false);
    assert_eq!(doc["results"][0]["status"], "unvalidated");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_run_offline_mock_chat_json() {
    let (base, root) = fresh_workspace("run");
    let (ok, out, err) = run_cli(
        &root,
        &[
            "agent",
            "run",
            "--task",
            "Say hello in one sentence.",
            "--mode",
            "chat",
            "--offline-mock",
            "--json",
        ],
    );
    assert!(ok, "agent run failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["mode"], "chat");
    assert_eq!(doc["cost_micros"], 0);
    assert!(
        doc["answer"]
            .as_str()
            .map(|a| !a.is_empty())
            .unwrap_or(false),
        "chat answer missing: {out}"
    );
    // A run with no task is a JSON error, not a bare exit code.
    let (ok, out, _) = run_cli(&root, &["agent", "run", "--mode", "chat", "--json"]);
    assert!(!ok, "run without a task must fail");
    assert_eq!(json_of(&out)["status"], "error");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_models_offline_is_json_error() {
    let (base, root) = fresh_workspace("models-offline");
    let (ok, out, _) = run_cli(&root, &["agent", "models", "--json"]);
    assert!(!ok, "agent models must fail with the Router offline");
    let doc = json_of(&out);
    // ADR-152: structured error with a fix, not a bare status string.
    assert_eq!(doc["error"]["code"], "router_unreachable");
    assert!(doc["error"]["fix"]
        .as_str()
        .unwrap()
        .contains("--offline-mock"));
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
fn agent_surface_flags_bind_or_refuse_never_silently_drop() {
    // ADR-343: the delegated agent surface dropped stated flags
    // silently and exited 0: roles-set ignored a bogus --role and
    // any --effort beside a limit-only change while saving the
    // file, runs --failure-category beside a subcommand filtered
    // nothing, runs --json show printed the prose story, agent
    // run --dry-run --stream-jsonl streamed nothing, and
    // recommend --top 0 asked for an empty ranking (the MCP twin
    // bounds top_n to 1..=500).
    let (base, root) = fresh_workspace("flag-bind");

    // Survivors: each flag alone still binds.
    let (code, _, stderr) = run_cli_full(
        &root,
        &[
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--model",
            "gpt-5",
            "--effort",
            "high",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stderr}");
    let (code, _, stderr) =
        run_cli_full(&root, &["agent", "roles-set", "--max-steps", "5", "--json"]);
    assert_eq!(code, 0, "{stderr}");
    let (code, stdout, stderr) = run_cli_full(
        &root,
        &[
            "agent",
            "run",
            "--task",
            "hi",
            "--offline-mock",
            "--mode",
            "chat",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    let run_id = json_of(&stdout)["run_id"].as_str().unwrap().to_string();
    let (code, stdout, _) = run_cli_full(&root, &["agent", "runs", "show", &run_id]);
    assert_eq!(code, 0, "{stdout}");
    let (code, stdout, _) = run_cli_full(
        &root,
        &["agent", "runs", "--failure-category", "transport", "--json"],
    );
    assert_eq!(code, 0, "{stdout}");
    let (code, stdout, _) = run_cli_full(
        &root,
        &[
            "agent",
            "run",
            "--task",
            "hi",
            "--offline-mock",
            "--dry-run",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout}");

    // Contradictions refuse naming the dropped flag, and the
    // role map on disk stays byte-identical.
    let roles_before = std::fs::read(root.join(".ai").join("agent_roles.json")).unwrap();
    for (args, needle) in [
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "bogus",
                "--max-steps",
                "9",
                "--json",
            ],
            "unknown role",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "code",
                "--max-steps",
                "9",
                "--json",
            ],
            "--role",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--effort",
                "high",
                "--max-steps",
                "9",
                "--json",
            ],
            "--effort",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--effort",
                "bogus",
                "--max-steps",
                "9",
                "--json",
            ],
            "effort",
        ),
        (
            vec![
                "agent",
                "runs",
                "--failure-category",
                "transport",
                "summary",
                run_id.as_str(),
                "--json",
            ],
            "--failure-category",
        ),
        (
            vec!["agent", "runs", "--json", "show", run_id.as_str()],
            "--json",
        ),
        (
            vec![
                "agent",
                "run",
                "--task",
                "hi",
                "--offline-mock",
                "--dry-run",
                "--stream-jsonl",
                "--json",
            ],
            "--stream-jsonl",
        ),
        (
            vec!["agent", "recommend", "code", "--top", "0", "--json"],
            "--top",
        ),
        (
            vec!["agent", "recommend", "code", "--top", "501", "--json"],
            "--top",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&root, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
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
    assert_eq!(
        std::fs::read(root.join(".ai").join("agent_roles.json")).unwrap(),
        roles_before,
        "a refused roles-set must write nothing"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_offline_mock_refuses_stated_router_credentials() {
    // ADR-353: a stated credential beside --offline-mock was
    // discarded at exit 0, so the caller believed an auth
    // override had bound on a run that never calls the Router.
    let (base, root) = fresh_workspace("offline-cred");
    let (code, stdout, stderr) = run_cli_full(
        &root,
        &[
            "agent",
            "plan-create",
            "--steps",
            "[{\"role\":\"code\",\"task\":\"t\"}]",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    let plan_id = json_of(&stdout)["plan_id"].as_str().unwrap().to_string();

    for (args, needle) in [
        (
            vec![
                "agent",
                "run",
                "--task",
                "hi",
                "--mode",
                "chat",
                "--offline-mock",
                "--router-token",
                "secret-token",
                "--json",
            ],
            "--router-token",
        ),
        (
            vec![
                "agent",
                "run",
                "--task",
                "hi",
                "--mode",
                "chat",
                "--offline-mock",
                "--router-api-key",
                "secret-key",
                "--json",
            ],
            "--router-api-key",
        ),
        (
            vec![
                "agent",
                "plan-preview",
                "--steps",
                "[{\"role\":\"code\",\"task\":\"t\"}]",
                "--offline-mock",
                "--router-token",
                "secret-token",
                "--json",
            ],
            "--router-token",
        ),
        (
            vec![
                "agent",
                "plan-run",
                plan_id.as_str(),
                "--offline-mock",
                "--router-api-key",
                "secret-key",
                "--json",
            ],
            "--router-api-key",
        ),
    ] {
        let (code, stdout, stderr) = run_cli_full(&root, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        assert!(
            stdout.contains(needle) && stdout.contains("--offline-mock"),
            "{args:?} must name the dropped flag and the mode: {stdout} {stderr}"
        );
        assert!(
            !stdout.contains("secret-") && !stderr.contains("secret-"),
            "a refused credential must never echo: {stdout} {stderr}"
        );
    }
    // The refused plan-run executed nothing: still pending.
    let (code, stdout, stderr) = run_cli_full(&root, &["agent", "plan-status", &plan_id, "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(json_of(&stdout)["status"], "pending", "{stdout}");

    // Survivors: offline alone, and a credential beside a
    // dry-run preview (flag parity with the live run it
    // previews) still bind as before.
    let (code, stdout, stderr) = run_cli_full(
        &root,
        &[
            "agent",
            "run",
            "--task",
            "hi",
            "--mode",
            "chat",
            "--offline-mock",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    let (code, stdout, stderr) = run_cli_full(
        &root,
        &[
            "agent",
            "run",
            "--task",
            "hi",
            "--mode",
            "chat",
            "--dry-run",
            "--router-token",
            "secret-token",
            "--json",
        ],
    );
    // Exit 3 is the preview refusing the live run (no Router
    // here), not the credential refusal: parity stands.
    assert_eq!(code, 3, "{stdout} {stderr}");
    assert!(!stdout.contains("would be ignored"), "{stdout}");
    assert!(!stdout.contains("secret-"), "{stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_logs_json_states_malformed_lines_skipped() {
    // ADR-390: a corrupted event log read as a complete one
    // under --json. The human shape stated the skipped
    // count on stderr and the MCP logs result carries
    // malformed_lines_skipped, but the CLI JSON array had
    // nowhere to state it, so an outer agent auditing a run
    // could not tell a truncated log from a whole one.
    let (base, root) = fresh_workspace("logs-malformed");
    let (ok, out, err) = run_cli(
        &root,
        &[
            "agent",
            "run",
            "--task",
            "hello",
            "--mode",
            "chat",
            "--offline-mock",
            "--json",
        ],
    );
    assert!(ok, "agent run failed: {out} {err}");
    let run_id = json_of(&out)["run_id"]
        .as_str()
        .expect("run_id in run result")
        .to_string();
    // Clean log: the bare event array, unchanged.
    let (ok, out, err) = run_cli(&root, &["agent", "logs", &run_id, "--json"]);
    assert!(ok, "clean logs failed: {out} {err}");
    let clean = json_of(&out);
    let clean_events = clean.as_array().expect("clean logs stay a bare array");
    assert!(!clean_events.is_empty(), "clean log has events: {out}");
    let clean_len = clean_events.len();
    // Corrupt the log with two malformed lines.
    let events_path = root
        .join(".ai")
        .join("agent_runs")
        .join(format!("{run_id}.events.jsonl"));
    let mut text = std::fs::read_to_string(&events_path).unwrap();
    text.push_str("not json at all\n{\"truncated\":\n");
    std::fs::write(&events_path, text).unwrap();
    // JSON now states the omission beside the same events.
    let (ok, out, err) = run_cli(&root, &["agent", "logs", &run_id, "--json"]);
    assert!(ok, "corrupted logs failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["run_id"], run_id, "{out}");
    assert_eq!(doc["malformed_lines_skipped"], 2, "{out}");
    assert_eq!(
        doc["events"].as_array().map(|events| events.len()),
        Some(clean_len),
        "{out}"
    );
    // A stated tail still binds, and the skipped count
    // still rides beside the truncated event list.
    let (ok, out, err) = run_cli(&root, &["agent", "logs", &run_id, "--tail", "1", "--json"]);
    assert!(ok, "tailed logs failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["malformed_lines_skipped"], 2, "{out}");
    assert_eq!(
        doc["events"].as_array().map(|events| events.len()),
        Some(1),
        "{out}"
    );
    // The human shape keeps its stderr note.
    let (ok, _out, err) = run_cli(&root, &["agent", "logs", &run_id]);
    assert!(ok, "human logs failed: {err}");
    assert!(
        err.contains("(2 malformed log line(s) skipped)"),
        "human logs note: {err}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_runs_list_states_unreadable_records() {
    // ADR-391: a corrupt run record vanished from the runs
    // list at exit 0. `status bad-run` refuses it by name,
    // but the list an outer agent scans first dropped it
    // silently: JSON read as an empty registry, the human
    // shape said no runs yet, and the savings meter excluded
    // it with no count, so a workspace holding a corrupt
    // record was indistinguishable from a fresh one.
    let (base, root) = fresh_workspace("runs-unreadable");
    // Clean registry: no unreadable field, unchanged shape.
    let (ok, out, err) = run_cli(&root, &["agent", "runs", "--json"]);
    assert!(ok, "clean runs failed: {out} {err}");
    let clean = json_of(&out);
    assert_eq!(clean["runs"].as_array().map(|rows| rows.len()), Some(0));
    assert!(
        clean.get("unreadable_runs").is_none(),
        "clean list keeps its shape: {out}"
    );
    // Plant one corrupt record beside the empty registry.
    let runs_dir = root.join(".ai").join("agent_runs");
    std::fs::create_dir_all(&runs_dir).unwrap();
    std::fs::write(runs_dir.join("bad-run.json"), "not json at all").unwrap();
    // JSON states the omission with its error code, the
    // savings meter counts its exclusion, and the next move
    // no longer reads as a fresh workspace.
    let (ok, out, err) = run_cli(&root, &["agent", "runs", "--json"]);
    assert!(ok, "runs with corrupt record failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["runs"].as_array().map(|rows| rows.len()), Some(0));
    let unreadable = doc["unreadable_runs"]
        .as_array()
        .expect("unreadable_runs stated");
    assert_eq!(unreadable.len(), 1, "{out}");
    assert_eq!(unreadable[0]["run_id"], "bad-run", "{out}");
    assert_eq!(unreadable[0]["code"], "run_record_corrupt", "{out}");
    assert_eq!(
        doc["savings_30d"]["excluded_unreadable_records"], 1,
        "{out}"
    );
    assert_eq!(doc["next_action"], "inspect_run", "{out}");
    // The human shape names it instead of claiming no runs.
    let (ok, out, err) = run_cli(&root, &["agent", "runs"]);
    assert!(ok, "human runs failed: {out} {err}");
    assert!(
        !out.contains("No runs yet"),
        "human list must not claim an empty registry: {out}"
    );
    assert!(out.contains("bad-run"), "human list names it: {out}");
    assert!(
        out.contains("could not be read"),
        "human list states the omission: {out}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn orient_cli_and_agent_expand_with_receipt() {
    // ADR-422: top-level `orient` and `agent orient` return
    // the same receipted document; expansion carries seen ids
    // and cumulative spend back with no repeats; a stated
    // zero budget and an unknown flag refuse by name.
    let (base, root) = fresh_workspace("orient");
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(
        root.join("src/lib.rs"),
        "pub mod alpha;\npub fn run() { alpha::parse(); }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("src/alpha.rs"),
        "pub fn parse() { shared(); }\npub fn shared() {}\n",
    )
    .unwrap();
    std::fs::write(root.join("src/beta.rs"), "pub fn shared() {}\n").unwrap();

    let (ok, out, err) = run_cli(
        &root,
        &[
            "orient",
            "--query",
            "parse shared",
            "--budget-bytes",
            "20000",
            "--step-bytes",
            "700",
            "--json",
        ],
    );
    assert!(ok, "orient failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["status"], "ok", "{out}");
    assert_eq!(doc["receipt"]["step"], 0);
    assert!(doc["receipt"]["cumulative_bytes"].as_u64().unwrap() <= 20000);
    assert!(
        ["expand", "cut_slice", "budget_exhausted"].contains(&doc["next_action"].as_str().unwrap()),
        "{out}"
    );
    assert!(
        doc["ambiguous_edges"]
            .as_array()
            .unwrap()
            .iter()
            .all(|edge| edge["confidence"] == "ambiguous" && edge["to_file"].is_null()),
        "{out}"
    );

    // The agent surface answers the same step 0 document.
    let (ok, out, err) = run_cli(
        &root,
        &[
            "agent",
            "orient",
            "--query",
            "parse shared",
            "--budget-bytes",
            "20000",
            "--step-bytes",
            "700",
            "--json",
        ],
    );
    assert!(ok, "agent orient failed: {out} {err}");
    assert_eq!(json_of(&out), doc, "CLI and agent documents must not drift");

    if doc["next_action"] == "expand" {
        let mut args: Vec<String> = vec![
            "orient".into(),
            "--query".into(),
            "parse shared".into(),
            "--budget-bytes".into(),
            "20000".into(),
            "--step-bytes".into(),
            "700".into(),
            "--step".into(),
            "1".into(),
            "--spent-bytes".into(),
            doc["receipt"]["cumulative_bytes"].to_string(),
            "--json".into(),
        ];
        for id in doc["seen_ids"].as_array().unwrap() {
            args.push("--seen-id".into());
            args.push(id.as_str().unwrap().to_string());
        }
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&root)
            .output()
            .expect("run orient expansion");
        assert!(
            output.status.success(),
            "expansion failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let next = json_of(&String::from_utf8_lossy(&output.stdout));
        assert_eq!(next["receipt"]["step"], 1);
        assert_eq!(
            next["receipt"]["cumulative_bytes"].as_u64().unwrap(),
            doc["receipt"]["cumulative_bytes"].as_u64().unwrap()
                + next["receipt"]["bytes_spent_this_step"].as_u64().unwrap()
        );
        let first_ids: Vec<&str> = doc["revealed_ids"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|id| id.as_str())
            .collect();
        for id in next["revealed_ids"].as_array().unwrap() {
            assert!(!first_ids.contains(&id.as_str().unwrap()), "repeat {id}");
        }
    }

    // Human shape states the receipt and next action.
    let (ok, out, err) = run_cli(
        &root,
        &["orient", "--query", "parse", "--budget-bytes", "4000"],
    );
    assert!(ok, "human orient failed: {out} {err}");
    assert!(out.contains("receipt:"), "{out}");
    assert!(out.contains("next_action:"), "{out}");

    // A zero budget refuses naming the flag, in JSON shape too.
    let (ok, out, err) = run_cli(
        &root,
        &[
            "orient",
            "--query",
            "parse",
            "--budget-bytes",
            "0",
            "--json",
        ],
    );
    assert!(!ok, "zero budget must refuse: {out}");
    assert!(
        out.contains("budget_bytes") || err.contains("budget_bytes"),
        "{out} {err}"
    );
    // An unknown flag refuses instead of being dropped.
    let (ok, out, err) = run_cli(
        &root,
        &[
            "orient",
            "--query",
            "parse",
            "--budget-bytes",
            "4000",
            "--bogus",
        ],
    );
    assert!(!ok, "unknown flag must refuse: {out}");
    assert!(err.contains("--bogus"), "{err}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn explore_cli_and_agent_share_one_budgeted_document() {
    // ADR-490, wave 405: cheap exploration on the human CLI
    // and the agent surface returns the same byte-budgeted
    // module map; an out-of-range budget refuses naming the
    // flag instead of being clamped; the human shape states
    // the next action.
    let (base, root) = fresh_workspace("explore");
    std::fs::create_dir_all(root.join("src/core")).unwrap();
    std::fs::write(
        root.join("src/lib.rs"),
        "pub fn run() { helper(); }\npub fn helper() {}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("src/core/engine.rs"),
        "pub fn engine_start() { helper(); }\n",
    )
    .unwrap();
    let (ok, out, err) = run_cli(&root, &["explore", "--budget-bytes", "2000", "--json"]);
    assert!(ok, "explore failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["status"], "ok", "{out}");
    assert_eq!(doc["workspace_scale"], "small", "{out}");
    assert_eq!(doc["recommended_entry"], "light", "{out}");
    assert_eq!(doc["next_action"], "light_entry", "{out}");
    assert!(doc["bytes_used"].as_u64().unwrap() <= 2000, "{out}");
    assert!(
        doc["modules"]
            .as_array()
            .unwrap()
            .iter()
            .any(|module| module["path"] == "src/core"),
        "{out}"
    );
    assert!(
        !out.contains("engine_start() {"),
        "no file content in the summary: {out}"
    );
    let (ok, out, err) = run_cli(
        &root,
        &["agent", "explore", "--budget-bytes", "2000", "--json"],
    );
    assert!(ok, "agent explore failed: {out} {err}");
    assert_eq!(json_of(&out), doc, "CLI and agent documents must not drift");
    let (ok, out, err) = run_cli(&root, &["explore", "--budget-bytes", "2000"]);
    assert!(ok, "human explore failed: {out} {err}");
    assert!(out.contains("next_action: light_entry"), "{out}");
    for budget in ["0", "255", "65537"] {
        let (ok, out, err) = run_cli(&root, &["explore", "--budget-bytes", budget, "--json"]);
        assert!(!ok, "budget {budget} must refuse: {out}");
        assert!(
            out.contains("budget_bytes") || err.contains("budget_bytes"),
            "{out} {err}"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn stated_root_binds_the_nested_tree_on_any_tree_surfaces() {
    // Wave 524 cold-agent measurement: explore/orient stated
    // with --root at a small tree nested inside a workspace
    // silently ascended to the ancestor workspace and
    // answered for the wrong repo (24 small fixture trees,
    // 0/24 reaching their files, 53 forced guesses). A stated
    // --root binds exactly that tree on the read-only
    // any-tree surfaces; only an unstated root discovers
    // upward from the cwd.
    let (base, root) = fresh_workspace("stated-root-nested");
    let nested = root.join("nested");
    std::fs::create_dir_all(nested.join("src")).unwrap();
    std::fs::write(
        nested.join("src/lib.rs"),
        "pub fn greet_nested() -> &'static str { \"hi\" }\n",
    )
    .unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), "pub fn workspace_only() {}\n").unwrap();

    let nested_arg = nested.to_string_lossy().to_string();
    let (ok, out, err) = run_cli(
        &root,
        &[
            "explore",
            "--root",
            &nested_arg,
            "--budget-bytes",
            "2000",
            "--json",
        ],
    );
    assert!(ok, "nested explore failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["total_files"], 1, "stated root is the tree: {out}");
    assert_eq!(doc["workspace_scale"], "small", "{out}");
    assert_eq!(doc["next_action"], "light_entry", "{out}");

    let (ok, out, err) = run_cli(
        &root,
        &[
            "orient",
            "--root",
            &nested_arg,
            "--query",
            "greet nested",
            "--budget-bytes",
            "4000",
            "--json",
        ],
    );
    assert!(ok, "nested orient failed: {out} {err}");
    let doc = json_of(&out);
    assert_eq!(doc["total_files"], 1, "stated root is the tree: {out}");
    assert!(
        doc["files_revealed"]
            .as_array()
            .unwrap()
            .iter()
            .any(|file| file == "src/lib.rs"),
        "{out}"
    );
    assert!(!out.contains("workspace_only"), "{out}");

    let (ok, out, err) = run_cli(&root, &["graph", "--root", &nested_arg, "--json"]);
    assert!(ok, "nested graph failed: {out} {err}");
    let doc = json_of(&out);
    let nodes = doc["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 1, "stated root is the tree: {out}");
    assert_eq!(nodes[0]["id"], "src/lib.rs", "{out}");

    // Unstated root from inside the workspace still discovers
    // the workspace, nested tree included.
    let (ok, out, err) = run_cli(&root, &["explore", "--budget-bytes", "2000", "--json"]);
    assert!(ok, "workspace explore failed: {out} {err}");
    let doc = json_of(&out);
    assert!(
        doc["total_files"].as_u64().unwrap() > 1,
        "unstated root discovers the workspace: {out}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn json_usage_error_is_a_json_document_not_prose() {
    // ADR-448 (wave 363): a caller that stated --json was promised a
    // document, but a clap usage error (typo'd subcommand or flag,
    // missing required argument) answered prose on stderr, so the
    // machine caller got a parse error instead of the refusal and
    // had to guess whether anything ran. The usage refusal now
    // rides the same JSON error shape, exit 2 kept, nothing run;
    // help stays prose at exit 0 and a usage error without --json
    // stays prose on stderr.
    let base = std::env::temp_dir().join(format!("va-json-usage-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for args in [
        vec!["--json", "statu"],
        vec!["status", "--jsoon", "--json"],
        vec!["--json", "init"],
        vec!["agent", "--json", "roles"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .output()
            .expect("run vibe-assembly");
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc = json_of(&stdout);
        assert_eq!(doc["status"], "error", "{args:?}: {stdout}");
        assert_eq!(doc["kind"], "usage_error", "{args:?}: {stdout}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"].as_str().is_some_and(|e| e.contains("error:")),
            "{args:?}: {stdout}"
        );
    }
    // No --json stated: clap prose on stderr, exit 2, as before.
    let (ok, out, err) = run_cli(&base, &["statu"]);
    assert!(
        !ok && out.is_empty() && err.contains("unrecognized subcommand"),
        "{out} {err}"
    );
    // A --json after a bare -- is positional data, not a stated flag:
    // the refusal stays prose.
    let (ok, out, err) = run_cli(&base, &["blocks", "--", "--json"]);
    assert!(!ok, "{out} {err}");
    assert!(
        serde_json::from_str::<serde_json::Value>(&out).is_err() || out.is_empty(),
        "{out}"
    );
    // Help beside --json is not an error: a help document
    // carrying the rendered text, exit 0 (ADR-451).
    let (ok, out, _err) = run_cli(&base, &["--json", "--help"]);
    assert!(ok && out.contains("Usage:"), "{out}");
    assert_eq!(json_of(&out)["kind"], "help", "{out}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn json_error_documents_carry_next_action_instead_of_bare_prose() {
    // ADR-450: the README next_action vocabulary promises no caller
    // parses prose or guesses, and wave 364 gave every MCP error a
    // data.next_action, but the CLI and agent JSON error documents
    // still answered bare {status, error} (the shared refuse and
    // agent_error boundaries), a structured {error: {code, fix}}
    // with no next_action, and a sync {error: {kind, message}}, so
    // the cold agent that stated --json had nothing to switch on
    // exactly when its call was wrong. Every JSON error document
    // now carries a top-level next_action plus detail: argument
    // refusals fix_arguments, runtime failures inspect, and the
    // structured detail is the fix the error already states.
    let (base, root) = fresh_workspace("json-next-action");
    let cases: Vec<(Vec<&str>, i32, &str)> = vec![
        (
            vec!["--json", "--root", "/nonexistent-va-450", "status"],
            2,
            "fix_arguments",
        ),
        (
            vec!["--json", "blocks", "/nonexistent-va-450.rs"],
            1,
            "inspect",
        ),
        (
            vec!["agent", "recommend", "bos", "--json"],
            1,
            "fix_arguments",
        ),
        (vec!["agent", "plan-status", "nope", "--json"], 1, "inspect"),
        (
            vec!["--json", "sync", "inspect", "/nonexistent-va-450.zip"],
            1,
            "inspect",
        ),
    ];
    for (args, code, action) in cases {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&root)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        assert_eq!(output.status.code(), Some(code), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc = json_of(&stdout);
        assert_eq!(doc["next_action"], action, "{args:?}: {stdout}");
        assert!(
            doc["next_action_detail"]
                .as_str()
                .is_some_and(|d| !d.is_empty()),
            "{args:?}: {stdout}"
        );
    }
    // The structured shape keeps its code and fix, and the detail
    // is that fix, not a second prose copy to reconcile.
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(["agent", "plan-status", "nope", "--json"])
        .current_dir(&root)
        .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
        .output()
        .expect("run vibe-assembly");
    let doc = json_of(&String::from_utf8_lossy(&output.stdout));
    assert_eq!(doc["error"]["code"], "plan_not_found", "{doc}");
    assert_eq!(doc["next_action_detail"], doc["error"]["fix"], "{doc}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn stated_json_help_and_version_answer_documents_instead_of_prose() {
    // ADR-451: wave 363 gave a stated --json usage error a JSON
    // document and stated help and version as its honest limit,
    // so `--json --help`, `--json --version`, `--json help
    // status`, and `agent roles --json --help` still answered
    // prose at exit 0 and the machine caller that asked for a
    // document got a parse error on the first-touch probe it
    // runs to learn the surface. A stated --json now answers
    // help and version as documents too; without --json the
    // human rendering is unchanged.
    let base = std::env::temp_dir().join(format!("va-json-display-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for args in [
        vec!["--json", "--help"],
        vec!["--json", "help", "status"],
        vec!["status", "--json", "--help"],
        vec!["agent", "roles", "--json", "--help"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .output()
            .expect("run vibe-assembly");
        assert_eq!(output.status.code(), Some(0), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc = json_of(&stdout);
        assert_eq!(doc["status"], "ok", "{args:?}: {stdout}");
        assert_eq!(doc["kind"], "help", "{args:?}: {stdout}");
        assert!(
            doc["help"].as_str().is_some_and(|h| h.contains("Usage:")),
            "{args:?}: {stdout}"
        );
        assert_eq!(doc["next_action"], "inspect", "{args:?}: {stdout}");
    }
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(["--json", "--version"])
        .current_dir(&base)
        .output()
        .expect("run vibe-assembly");
    assert_eq!(output.status.code(), Some(0));
    let doc = json_of(&String::from_utf8_lossy(&output.stdout));
    assert_eq!(doc["status"], "ok", "{doc}");
    assert_eq!(doc["kind"], "version", "{doc}");
    assert_eq!(doc["name"], "vibe-assembly", "{doc}");
    assert!(
        doc["version"]
            .as_str()
            .is_some_and(|v| v.split('.').count() == 3),
        "{doc}"
    );
    // No --json stated: prose help and version, as before.
    let (ok, out, _err) = run_cli(&base, &["--help"]);
    assert!(ok && out.starts_with("Vibe Assembly CLI"), "{out}");
    let (ok, out, _err) = run_cli(&base, &["--version"]);
    assert!(ok && out.starts_with("vibe-assembly "), "{out}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn stated_argument_refusals_name_fix_arguments_not_inspect() {
    // ADR-452: wave 365 gave every plain agent JSON error a
    // next_action but the shared agent_error boundary could only
    // say inspect, so a stated argument the caller can correct
    // (an unknown role whose structured twin derives
    // fix_arguments from its unknown_ code, a missing task, an
    // invalid init name or template) read as a runtime failure
    // to inspect, and the cold agent had to parse the prose to
    // learn it should fix its arguments. Stated-argument
    // refusals on the agent and init surfaces now name
    // fix_arguments; runtime state failures stay inspect.
    let (base, root) = fresh_workspace("fix-arguments");
    let fix_cases: Vec<(Vec<&str>, &std::path::Path)> = vec![
        (vec!["agent", "recommend", "bos", "--json"], &root),
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "bos",
                "--model",
                "x",
                "--json",
            ],
            &root,
        ),
        (vec!["agent", "roles-set", "--json"], &root),
        (vec!["agent", "run", "--json"], &root),
        (vec!["agent", "plan-create", "--json"], &root),
        (vec!["agent", "up", "--profile", "bogus", "--json"], &root),
        // ADR-454: the pre-dispatch stated --root refusal on
        // the delegated agent surface names fix_arguments too,
        // as the human CLI twin already did.
        (
            vec!["--root", "nope-va-454", "agent", "roles", "--json"],
            &root,
        ),
        (
            vec!["agent", "roles", "--root", "nope-va-454", "--json"],
            &root,
        ),
        (vec!["--json", "init", "con"], &base),
        (
            vec!["--json", "init", "newx", "--template", "nosuchtemplate"],
            &base,
        ),
        (
            vec![
                "--json",
                "init",
                "newy",
                "--templates-dir",
                "/nonexistent-va-452",
            ],
            &base,
        ),
    ];
    for (args, cwd) in &fix_cases {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(cwd)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        assert!(!output.status.success(), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc = json_of(&stdout);
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["next_action_detail"]
                .as_str()
                .is_some_and(|d| !d.is_empty()),
            "{args:?}: {stdout}"
        );
    }
    assert!(
        !base.join("con").exists(),
        "refused init created a directory"
    );
    assert!(
        !base.join("newx").exists(),
        "refused init created a directory"
    );
    // Runtime state failures stay inspect, never mislabelled as
    // an argument refusal: a missing plan and a missing file.
    for args in [
        vec!["agent", "plan-status", "nope", "--json"],
        vec!["--json", "blocks", "/nonexistent-va-452.rs"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&root)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        assert!(!output.status.success(), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        assert_eq!(
            json_of(&stdout)["next_action"],
            "inspect",
            "{args:?}: {stdout}"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn archive_surface_argument_refusals_name_fix_arguments_not_inspect() {
    // ADR-465: the orient, prior-art, and incident-record
    // agent commands answered every harness refusal through
    // the plain inspect boundary, so a stated argument the
    // caller can correct (an empty query, an out-of-range
    // budget, an expansion step with no receipt, a blank
    // incident field) read as runtime state to inspect, while
    // the human CLI twin answered fix_arguments at exit 2 and
    // the MCP twin answered invalid_params with fix_arguments
    // for the same stated values. The cold agent switching on
    // next_action was sent to inspect the workspace instead of
    // fixing its arguments. Stated-argument refusals on these
    // surfaces now name fix_arguments; archive state failures
    // (a duplicate signature, an incoherent incident store)
    // stay inspect. The twins mislabelled the other direction:
    // the human CLI answered exit 2 fix_arguments for archive
    // state failures too, and MCP answered invalid_params, so
    // a caller was sent to fix arguments that were already
    // right; state failures now answer inspect at exit 1 on
    // the human CLI and a tool error on MCP.
    let (base, root) = fresh_workspace("archive-fix-arguments");
    let run = |args: &[&str]| -> (bool, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&root)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        (
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).to_string(),
        )
    };
    for args in [
        vec![
            "agent",
            "orient",
            "--query",
            "",
            "--budget-bytes",
            "4000",
            "--json",
        ],
        vec![
            "agent",
            "orient",
            "--query",
            "hi",
            "--budget-bytes",
            "0",
            "--json",
        ],
        vec![
            "agent",
            "orient",
            "--query",
            "quantum telescope",
            "--budget-bytes",
            "4000",
            "--step",
            "1",
            "--json",
        ],
        vec![
            "agent",
            "orient",
            "--query",
            "quantum telescope",
            "--budget-bytes",
            "4000",
            "--seen-file",
            "nope.rs",
            "--json",
        ],
        vec!["agent", "prior-art", "--query", "", "--json"],
        vec!["agent", "prior-art", "--query", "the and of", "--json"],
        vec![
            "agent",
            "incident-record",
            "--signature",
            "",
            "--symptom",
            "s",
            "--root-cause",
            "r",
            "--verified-fix",
            "f",
            "--regression-guard",
            "g",
            "--json",
        ],
        vec![
            "agent",
            "incident-record",
            "--signature",
            "sig",
            "--symptom",
            " ",
            "--root-cause",
            "r",
            "--verified-fix",
            "f",
            "--regression-guard",
            "g",
            "--json",
        ],
    ] {
        let (ok, stdout) = run(&args);
        assert!(!ok, "{args:?}: {stdout}");
        assert_eq!(
            json_of(&stdout)["next_action"],
            "fix_arguments",
            "{args:?}: {stdout}"
        );
    }
    // State failures stay inspect: recording the same
    // signature twice, then a store stating it twice.
    let record = [
        "agent",
        "incident-record",
        "--signature",
        "dup-sig",
        "--symptom",
        "s",
        "--root-cause",
        "r",
        "--verified-fix",
        "f",
        "--regression-guard",
        "g",
        "--json",
    ];
    let (ok, stdout) = run(&record);
    assert!(ok, "{stdout}");
    let (ok, stdout) = run(&record);
    assert!(!ok, "{stdout}");
    assert_eq!(json_of(&stdout)["next_action"], "inspect", "{stdout}");
    let store = root.join(".ai/INCIDENTS.md");
    let text = std::fs::read_to_string(&store).unwrap();
    let block = text[text.find("### ").unwrap()..].to_string();
    std::fs::write(&store, format!("{text}\n{block}")).unwrap();
    for args in [
        vec![
            "agent",
            "prior-art",
            "--query",
            "quantum telescope",
            "--json",
        ],
        vec!["agent", "incident-list", "--json"],
    ] {
        let (ok, stdout) = run(&args);
        assert!(!ok, "{args:?}: {stdout}");
        assert_eq!(
            json_of(&stdout)["next_action"],
            "inspect",
            "{args:?}: {stdout}"
        );
    }
    // Human CLI twin: stated arguments refuse at exit 2
    // fix_arguments, archive state at exit 1 inspect, with
    // the incoherent store above still stated.
    let run_code = |args: &[&str]| -> (Option<i32>, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&root)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stdout).to_string(),
        )
    };
    for args in [
        vec!["prior-art", "--query", "", "--json"],
        vec![
            "incident-record",
            "--signature",
            "",
            "--symptom",
            "s",
            "--root-cause",
            "r",
            "--verified-fix",
            "f",
            "--regression-guard",
            "g",
            "--json",
        ],
    ] {
        let (code, stdout) = run_code(&args);
        assert_eq!(code, Some(2), "{args:?}: {stdout}");
        assert_eq!(
            json_of(&stdout)["next_action"],
            "fix_arguments",
            "{args:?}: {stdout}"
        );
    }
    for args in [
        vec!["prior-art", "--query", "quantum telescope", "--json"],
        vec!["incident-list", "--json"],
        vec!["archive-baseline", "--json"],
        vec![
            "incident-record",
            "--signature",
            "fresh-sig",
            "--symptom",
            "s",
            "--root-cause",
            "r",
            "--verified-fix",
            "f",
            "--regression-guard",
            "g",
            "--json",
        ],
    ] {
        let (code, stdout) = run_code(&args);
        assert_eq!(code, Some(1), "{args:?}: {stdout}");
        assert_eq!(
            json_of(&stdout)["next_action"],
            "inspect",
            "{args:?}: {stdout}"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn archive_commands_outside_a_workspace_refuse_and_create_nothing() {
    // ADR-486: the human CLI archive commands sat in the
    // no-workspace bucket beside repomap and orient, while
    // the agent and MCP twins are workspace-bound. Outside a
    // workspace `incident-record` and `archive-baseline
    // --record` created a partial `.ai/` holding only the
    // incident store or baseline, after which `init .`
    // refused over the existing `.ai/` and doctor failed the
    // missing contract files: a first-touch trap with no
    // exit but moving the directory aside by hand. The
    // read-only twins certified an empty archive, zero
    // incidents, and no baseline in a directory that was
    // never a workspace. All four now refuse with
    // next_action init_workspace and create nothing, as the
    // agent and MCP surfaces already did.
    let base = std::env::temp_dir().join(format!(
        "va-archive-outside-workspace-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for args in [
        vec!["prior-art", "--query", "quantum telescope", "--json"],
        vec!["incident-list", "--json"],
        vec!["archive-baseline", "--json"],
        vec!["archive-baseline", "--record", "--json"],
        vec![
            "incident-record",
            "--signature",
            "sig",
            "--symptom",
            "s",
            "--root-cause",
            "r",
            "--verified-fix",
            "f",
            "--regression-guard",
            "g",
            "--json",
        ],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        assert_eq!(output.status.code(), Some(1), "{args:?}: {stdout}");
        assert_eq!(
            json_of(&stdout)["next_action"],
            "init_workspace",
            "{args:?}: {stdout}"
        );
        assert!(
            !base.join(".ai").exists(),
            "{args:?} created a partial .ai/"
        );
    }
    // The refusal leaves the directory initialisable: the
    // prescribed next step binds.
    let (ok, out, err) = run_cli(&base, &["init", "."]);
    assert!(ok, "init . after refusal failed: {out} {err}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn help_and_version_refuse_stated_trailing_arguments_instead_of_dropping_them() {
    // ADR-455: clap answers --help and --version the moment it
    // reaches them and never validates what follows, so
    // `--help roles` printed the top-level help at exit 0 with
    // the stated subcommand dropped, `--version --root nope`
    // printed the version, and `-hV` dropped the V. The cold
    // agent that stated one token too many got a false success
    // and had to guess whether its argument bound. A stated
    // argument after a display flag now refuses by name at
    // exit 2 (a JSON usage document when --json was stated);
    // the display forms that bind still answer.
    let base = std::env::temp_dir().join(format!("va-display-trailing-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for args in [
        vec!["--help", "roles"],
        vec!["--help", "bogus"],
        vec!["--version", "bogus"],
        vec!["--version", "--root", "nope"],
        vec!["-V", "--root", "."],
        vec!["-hV"],
        vec!["-Vh"],
        vec!["-hx"],
        vec!["status", "--help", "bogus"],
        vec!["status", "--help", "--root", "."],
        vec!["agent", "--help", "roles"],
        vec!["agent", "roles", "--help", "bogus"],
        vec!["--help", "--version"],
        vec!["--version", "--help"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .output()
            .expect("run vibe-assembly");
        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            stderr.contains("would be dropped") && stderr.contains("nothing was executed"),
            "{args:?}: {stderr}"
        );
    }
    // With --json stated the refusal is the usage document the
    // machine caller switches on, naming fix_arguments.
    for args in [
        vec!["--json", "--help", "bogus"],
        vec!["--help", "--json", "bogus"],
        vec!["--json", "--version", "bogus"],
        vec!["status", "--help", "--json", "bogus"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .output()
            .expect("run vibe-assembly");
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc = json_of(&stdout);
        assert_eq!(doc["kind"], "usage_error", "{args:?}: {stdout}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"]
                .as_str()
                .is_some_and(|e| e.contains("would be dropped")),
            "{args:?}: {stdout}"
        );
    }
    // Survivors: the display flag last, one stated --json on
    // either side of it, valid flags before it, and the help
    // subcommand path clap validates whole.
    for args in [
        vec!["--help"],
        vec!["--version"],
        vec!["--json", "--help"],
        vec!["--help", "--json"],
        vec!["--json", "--version"],
        vec!["--version", "--json"],
        vec!["--root", ".", "--help"],
        vec!["status", "--json", "--help"],
        vec!["status", "--help", "--json"],
        vec!["help", "status"],
        vec!["agent", "roles", "--help"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .output()
            .expect("run vibe-assembly");
        assert_eq!(
            output.status.code(),
            Some(0),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    // The help subcommand path still refuses a stated extra
    // through clap, never a silent display.
    let (ok, _out, err) = run_cli(&base, &["help", "status", "bogus"]);
    assert!(!ok && err.contains("unrecognized subcommand"), "{err}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn stated_json_before_agent_display_binds_instead_of_refusing_by_order() {
    // ADR-456: ADR-451 gave a stated --json display a document
    // and ADR-455 let one --json stand after the display flag,
    // but the agent surfaces had no --json of their own before
    // the display, so `agent --help --json` answered the help
    // document while `agent --json --help` and
    // `agent --json help roles` refused at exit 2, and the
    // agent binary refused `--json --help`, `--json --version`,
    // and `--json help roles` the same way, while the human
    // CLI bound every order. The cold agent had to guess an
    // order no help text stated. A stated --json before an
    // agent display now binds the document; before a real
    // subcommand it still refuses by name, stating where
    // --json binds instead of executing under a dropped flag.
    let base = std::env::temp_dir().join(format!("va-agent-json-order-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for args in [
        vec!["agent", "--json", "--help"],
        vec!["agent", "--json", "-h"],
        vec!["agent", "--json", "help"],
        vec!["agent", "--json", "help", "roles"],
        vec!["agent", "--help", "--json"],
        vec!["--json", "agent", "--help"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        assert_eq!(
            output.status.code(),
            Some(0),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc = json_of(&stdout);
        assert_eq!(doc["kind"], "help", "{args:?}: {stdout}");
        assert!(
            doc["help"].as_str().is_some_and(|h| h.contains("Usage:")),
            "{args:?}: {stdout}"
        );
    }
    // Before a real subcommand the stated --json refuses by
    // name and executes nothing, exactly as the top-level
    // placement already did.
    for args in [
        vec!["agent", "--json", "roles"],
        vec!["agent", "--json", "roles", "--json"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc = json_of(&stdout);
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"]
                .as_str()
                .is_some_and(|e| e.contains("put --json after the agent subcommand")),
            "{args:?}: {stdout}"
        );
    }
    // A stated --json with no agent subcommand at all refuses
    // as a usage document, never a silent display or run.
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(["agent", "--json"])
        .current_dir(&base)
        .output()
        .expect("run vibe-assembly");
    assert_eq!(output.status.code(), Some(2));
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    assert_eq!(json_of(&stdout)["next_action"], "fix_arguments", "{stdout}");
    // The bound placement still answers.
    let (ok, out, err) = run_cli(&base, &["agent", "roles", "--json"]);
    assert!(ok, "{out} {err}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cross_surface_subcommand_guess_names_its_home_instead_of_a_similar_tip() {
    // ADR-457: the two binaries and the delegated agent group
    // share most names, so a cold agent reasonably states a
    // command on the wrong surface first, but clap answered a
    // bare unrecognized subcommand or a misleading similar
    // tip: `vibe-assembly roles --json` tipped `models`,
    // `version --json` tipped `session`, `agent up --json`
    // and `agent init <name> --json` named no twin at all,
    // and the agent binary answered `chat list --json` and
    // `blocks <file> --json` (tipping `logs`) the same way.
    // The caller had to guess which surface owned the name it
    // already knew. An exact cross-surface name now refuses
    // by name at exit 2 stating the exact invocation that
    // binds; a genuine typo keeps clap's similar tip.
    let base = std::env::temp_dir().join(format!("va-cross-surface-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for (args, phrase) in [
        (vec!["roles", "--json"], "vibe-assembly agent roles"),
        (
            vec!["recommend", "boss", "--json"],
            "vibe-assembly agent recommend",
        ),
        (vec!["runs", "--json"], "vibe-assembly agent runs"),
        (vec!["eval", "--json"], "vibe-assembly agent eval"),
        (
            vec!["plan-status", "x", "--json"],
            "vibe-assembly agent plan-status",
        ),
        (vec!["roles-set", "--json"], "vibe-assembly agent roles-set"),
        (vec!["version", "--json"], "--version"),
        (vec!["summary", "--json"], "--summary"),
        (vec!["agent", "up", "--json"], "vibe-assembly up"),
        (
            vec!["agent", "init", "demo457", "--json"],
            "vibe-assembly init",
        ),
        (vec!["agent", "mcp", "--json"], "vibe-assembly mcp"),
        (
            vec!["agent", "chat", "list", "--json"],
            "vibe-assembly chat",
        ),
        (vec!["agent", "version", "--json"], "--version"),
        (vec!["--json", "help", "roles"], "vibe-assembly agent roles"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run vibe-assembly");
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc = json_of(&stdout);
        assert_eq!(doc["kind"], "usage_error", "{args:?}: {stdout}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"]
                .as_str()
                .is_some_and(|e| { e.contains(phrase) && e.contains("nothing was executed") }),
            "{args:?}: {stdout}"
        );
        assert!(!stdout.contains("similar subcommand"), "{args:?}: {stdout}");
    }
    assert!(
        !base.join("demo457").exists(),
        "refused init created a directory"
    );
    // The help path names the home too, in prose without --json.
    for (args, phrase) in [
        (vec!["help", "roles"], "vibe-assembly agent roles"),
        (vec!["agent", "help", "up"], "vibe-assembly up"),
    ] {
        let (ok, _out, err) = run_cli(&base, &args);
        assert!(!ok && err.contains(phrase), "{args:?}: {err}");
    }
    // Survivors: a genuine typo keeps clap's tip, a bound
    // command still binds, a name stated as a value is data,
    // and a project named like an agent command still inits.
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(["statu", "--json"])
        .current_dir(&base)
        .output()
        .expect("run vibe-assembly");
    assert_eq!(output.status.code(), Some(2));
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(stdout.contains("similar subcommand"), "{stdout}");
    let (ok, out, err) = run_cli(&base, &["agent", "roles", "--json"]);
    assert!(ok, "{out} {err}");
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(["--root", "roles", "status", "--json"])
        .current_dir(&base)
        .output()
        .expect("run vibe-assembly");
    assert_eq!(output.status.code(), Some(2));
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(
        json_of(&stdout)["error"]
            .as_str()
            .is_some_and(|e| e.contains("--root 'roles'")),
        "{stdout}"
    );
    let (ok, out, err) = run_cli(&base, &["init", "roles", "--json"]);
    assert!(ok && base.join("roles").join(".ai").exists(), "{out} {err}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn leaf_json_on_a_command_with_no_json_shape_names_the_shape_that_binds() {
    // ADR-459: ADR-338 gave a top-level --json before a
    // command with no JSON shape a refusal naming the fix
    // (`--json run` names --stream-jsonl), but the leaf
    // placement a cold agent states by habit on every other
    // command (`run --json`, `mcp --json`, `tui --json`,
    // `chat --json`, `chat handoff <id> --json`) answered
    // clap's bare unexpected argument, and handoff tipped
    // passing '--json' as a value, so the caller had to
    // guess whether the flag, the placement, or the command
    // was wrong. The leaf placement now refuses by name at
    // exit 2 stating the machine shape that binds, in the
    // same words as the top-level placement.
    let (base, root) = fresh_workspace("leaf-json");
    for (args, phrase) in [
        (vec!["run", "--json"], "run --stream-jsonl"),
        (
            vec!["run", "--offline-mock", "--json"],
            "run --stream-jsonl",
        ),
        (vec!["tui", "--json"], "tui is interactive"),
        (vec!["top", "--json"], "tui is interactive"),
        (vec!["mcp", "--json"], "mcp speaks JSON-RPC"),
        (vec!["chat", "--json"], "chat list --json"),
        (
            vec!["chat", "handoff", "someid", "--json"],
            "chat handoff prints task text",
        ),
        (
            vec!["chat", "handoff", "--json", "someid"],
            "chat handoff prints task text",
        ),
    ] {
        let (code, stdout, _stderr) = run_cli_full(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout}");
        let doc = json_of(&stdout);
        assert_eq!(doc["kind"], "usage_error", "{args:?}: {stdout}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"].as_str().is_some_and(|e| {
                e.contains(phrase)
                    && e.contains("nothing was executed")
                    && !e.contains("unexpected argument")
                    && !e.contains("to pass '--json' as a value")
            }),
            "{args:?}: {stdout}"
        );
    }
    // Survivors: a bound leaf --json still binds, the group
    // placement keeps clap's tip naming the leaf shape, an
    // unknown flag beside --json keeps clap's diagnostic
    // for that flag, and --json stated as data after -- is
    // the handoff id it states, never a flag refusal.
    let (code, stdout, _stderr) = run_cli_full(&root, &["chat", "list", "--json"]);
    assert_eq!(code, 0, "{stdout}");
    let (code, stdout, _stderr) = run_cli_full(&base, &["chat", "--json", "list"]);
    assert_eq!(code, 2, "{stdout}");
    assert!(stdout.contains("list --json"), "{stdout}");
    let (code, stdout, _stderr) = run_cli_full(&base, &["run", "--bogus", "--json"]);
    assert_eq!(code, 2, "{stdout}");
    assert!(stdout.contains("--bogus"), "{stdout}");
    assert!(!stdout.contains("--stream-jsonl"), "{stdout}");
    let (code, stdout, stderr) = run_cli_full(&base, &["chat", "handoff", "--", "--json"]);
    assert_ne!(code, 2, "{stdout} {stderr}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn summary_refusal_honours_a_leaf_json_instead_of_answering_prose() {
    // ADR-460: --summary beside a subcommand refuses (ADR-338),
    // and beside a top-level --json the refusal is the JSON
    // error document, but a --json stated on the leaf, where
    // every bound command teaches it, answered prose on
    // stderr: `--summary status --json` and its agent, chat,
    // sync, session, harness, and computer-use twins dropped
    // the stated machine shape by placement, so the cold
    // agent parsing stdout got nothing and had to guess
    // whether the flag or the placement was wrong. The
    // refusal now honours any stated machine shape.
    let (base, root) = fresh_workspace("summary-leaf-json");
    for args in [
        vec!["--summary", "status", "--json"],
        vec!["--summary", "agent", "roles", "--json"],
        vec!["--summary", "chat", "list", "--json"],
        vec!["--summary", "sync", "inspect", "bundle.zip", "--json"],
        vec!["--summary", "session", "status", "--json"],
        vec!["--summary", "harness", "inspect", "--json"],
        vec!["--summary", "computer-use", "policy", "--json"],
        vec!["--summary", "--json", "status"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&root, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        let doc = json_of(&stdout);
        assert_eq!(doc["status"], "error", "{args:?}: {stdout}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"]
                .as_str()
                .is_some_and(|e| e.contains("--summary is the wave report on its own")),
            "{args:?}: {stdout}"
        );
    }
    // Survivors: no stated machine shape keeps the prose
    // refusal, and --summary alone still answers the report.
    let (code, stdout, stderr) = run_cli_full(&root, &["--summary", "status"]);
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stderr.contains("--summary is the wave report"), "{stderr}");
    let (code, stdout, stderr) = run_cli_full(&root, &["--summary"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn a_root_stated_twice_across_placements_refuses_instead_of_dropping_one() {
    // ADR-461: --root is a clap global, so it binds before
    // the subcommand, after it, and inside the delegated
    // agent group, but stating it in two placements silently
    // kept the last and dropped the first, even a stated
    // root that does not exist: `--root nope status --root .
    // --json` answered the status document at exit 0 while
    // the same placement twice refused cannot-be-used-
    // multiple-times, so a cold agent that restated --root
    // beside the leaf, as every leaf teaches, ran against a
    // workspace it never chose and had to guess which stated
    // root bound. Two stated roots now refuse by name.
    let (base, root) = fresh_workspace("root-twice");
    for args in [
        vec!["--root", "nope", "status", "--root", ".", "--json"],
        vec!["--root", ".", "status", "--root", "nope", "--json"],
        vec!["--root=.", "status", "--root=.", "--json"],
        vec!["--root", "nope", "agent", "roles", "--root", ".", "--json"],
        vec!["--root", "nope", "agent", "--root", ".", "roles", "--json"],
        vec!["--root", ".", "chat", "list", "--root", ".", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&root, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        let doc = json_of(&stdout);
        assert_eq!(doc["kind"], "usage_error", "{args:?}: {stdout}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"]
                .as_str()
                .is_some_and(|e| { e.contains("--root") && e.contains("more than once") }),
            "{args:?}: {stdout}"
        );
    }
    // Survivors: one stated root binds in either placement,
    // and --root stated as data after -- is the handoff id
    // it states, never a second root.
    for args in [
        vec!["--root", ".", "status", "--json"],
        vec!["status", "--root", ".", "--json"],
        vec!["agent", "roles", "--root", ".", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&root, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
    }
    let (code, stdout, stderr) = run_cli_full(&root, &["chat", "handoff", "--", "--root"]);
    assert!(
        !stdout.contains("more than once") && !stderr.contains("more than once"),
        "{code}: {stdout} {stderr}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn invalid_plan_and_chat_ids_name_fix_arguments_not_inspect() {
    // ADR-466: a stated run id that cannot bind answered
    // invalid_run_id with next_action fix_arguments, but the
    // plan and chat twins stated the same class as a missing
    // record to inspect: plan-status, plan-run, and
    // plan-cancel answered plan_not_found / inspect for an
    // empty or traversal plan id, and chat show answered
    // inspect at exit 1 for an empty or traversal
    // conversation id, while the MCP chat twin already
    // answered invalid_params. A cold agent switching on
    // next_action was sent to inspect a registry for an id
    // no registry can hold. Invalid stated ids now refuse
    // as fix_arguments before any registry state is read; a
    // well-formed id with no record stays inspect.
    let (base, root) = fresh_workspace("invalid-ids");
    for args in [
        vec!["agent", "plan-status", "../../etc", "--json"],
        vec!["agent", "plan-status", "", "--json"],
        vec!["agent", "plan-run", "a/b", "--json"],
        vec!["agent", "plan-cancel", "..", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_full(&root, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        let doc = json_of(&stdout);
        assert_eq!(
            doc["error"]["code"], "invalid_plan_id",
            "{args:?}: {stdout}"
        );
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["next_action_detail"]
                .as_str()
                .is_some_and(|d| d.contains("plan-<hex>")),
            "{args:?}: {stdout}"
        );
    }
    for id in ["../../etc", "", "a b"] {
        let (code, stdout, stderr) = run_cli_full(&root, &["chat", "show", id, "--json"]);
        assert_eq!(code, 2, "chat show {id:?}: {stdout} {stderr}");
        let doc = json_of(&stdout);
        assert_eq!(doc["next_action"], "fix_arguments", "{stdout}");
        assert!(
            doc["error"]
                .as_str()
                .is_some_and(|e| e.contains("invalid conversation id") && e.contains("chat list")),
            "{stdout}"
        );
        for args in [vec!["chat", "handoff", id], vec!["chat", "--continue", id]] {
            let (code, stdout, stderr) = run_cli_full(&root, &args);
            assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
            assert!(
                stderr.contains("invalid conversation id") && stderr.contains("chat list"),
                "{args:?}: {stderr}"
            );
        }
    }
    // Survivors: a well-formed id with no record stays a
    // missing record to inspect, on both surfaces.
    let (code, stdout, stderr) = run_cli_full(
        &root,
        &["agent", "plan-status", "plan-0123456789abcdef", "--json"],
    );
    assert_eq!(code, 1, "{stdout} {stderr}");
    let doc = json_of(&stdout);
    assert_eq!(doc["error"]["code"], "plan_not_found", "{stdout}");
    assert_eq!(doc["next_action"], "inspect", "{stdout}");
    let (code, stdout, stderr) =
        run_cli_full(&root, &["chat", "show", "chat-0123456789abcdef", "--json"]);
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert_eq!(json_of(&stdout)["next_action"], "inspect", "{stdout}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn comma_list_empty_entries_refuse_instead_of_clearing_stored_config() {
    // ADR-469: a stated comma list dropped its empty
    // entries silently, so a separator-only value cleared
    // stored configuration at exit 0: `--fallbacks ,,`
    // erased the fallback chain, `--tools ,,` reset a
    // patch+verify role to read-only, and
    // `--gate-exclude-packages ,,` erased the gate
    // exclusion, although the documented clear is an empty
    // value. The same drop hid a mistyped entry in
    // `eval --only a,,b` and `plan-step --files-touched
    // a.rs,,b.rs`. An empty entry now refuses by name
    // before anything is written or looked up; an empty
    // value still clears where the help states it.
    let (base, root) = fresh_workspace("comma-list");
    let (code, out, err) = run_cli_full(
        &root,
        &[
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--model",
            "m1",
            "--fallbacks",
            "x",
            "--tools",
            "patch,verify",
            "--gate-exclude-packages",
            "va-desktop",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{out} {err}");
    let roles_file = root.join(".ai/agent_roles.json");
    let seeded = std::fs::read_to_string(&roles_file).unwrap();

    for (args, flag) in [
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "boss",
                "--fallbacks",
                ",,",
                "--json",
            ],
            "--fallbacks",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "boss",
                "--fallbacks",
                "x,,y",
                "--json",
            ],
            "--fallbacks",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "boss",
                "--fallbacks",
                ",x",
                "--json",
            ],
            "--fallbacks",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "boss",
                "--fallbacks",
                "x,",
                "--json",
            ],
            "--fallbacks",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "boss",
                "--tools",
                ",,",
                "--json",
            ],
            "--tools",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--role",
                "boss",
                "--tools",
                "patch,,verify",
                "--json",
            ],
            "--tools",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--gate-exclude-packages",
                ",,",
                "--json",
            ],
            "--gate-exclude-packages",
        ),
        (
            vec![
                "agent",
                "roles-set",
                "--gate-exclude-packages",
                "va-desktop,,va-cli",
                "--json",
            ],
            "--gate-exclude-packages",
        ),
        (vec!["agent", "eval", "--only", "a,,b", "--json"], "--only"),
        (
            vec![
                "agent",
                "plan-step",
                "plan-x",
                "--status",
                "ok",
                "--files-touched",
                "a.rs,,b.rs",
                "--json",
            ],
            "--files-touched",
        ),
    ] {
        let (code, out, err) = run_cli_full(&root, &args);
        assert_ne!(code, 0, "{args:?} must refuse: {out} {err}");
        assert!(
            out.contains(flag) && out.contains("empty entry"),
            "{args:?} must name {flag} and the empty entry: {out} {err}"
        );
        assert!(
            out.contains("fix_arguments"),
            "{args:?} must name fix_arguments: {out} {err}"
        );
        assert_eq!(
            std::fs::read_to_string(&roles_file).unwrap(),
            seeded,
            "{args:?} must write nothing"
        );
    }

    // Survivors: the documented empty value still clears,
    // and plain comma lists still bind as written.
    for args in [
        vec![
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--fallbacks",
            "",
            "--json",
        ],
        vec![
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--tools",
            "",
            "--json",
        ],
        vec![
            "agent",
            "roles-set",
            "--gate-exclude-packages",
            "",
            "--json",
        ],
        vec![
            "agent",
            "roles-set",
            "--role",
            "boss",
            "--fallbacks",
            "x, y",
            "--tools",
            "patch,verify",
            "--gate-exclude-packages",
            "va-desktop, va-cli",
            "--json",
        ],
    ] {
        let (code, out, err) = run_cli_full(&root, &args);
        assert_eq!(code, 0, "{args:?}: {out} {err}");
    }
    let (code, out, err) = run_cli_full(&root, &["agent", "roles", "--json"]);
    assert_eq!(code, 0, "{out} {err}");
    let doc = json_of(&out);
    assert_eq!(
        doc["roles"]["boss"]["fallbacks"],
        serde_json::json!(["x", "y"])
    );
    assert_eq!(doc["roles"]["boss"]["tools"]["patch"], true);
    assert_eq!(doc["roles"]["boss"]["tools"]["verify"], true);
    assert_eq!(
        doc["limits"]["gate_exclude_packages"],
        serde_json::json!(["va-desktop", "va-cli"])
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn eval_out_refuses_to_destroy_a_stated_destination() {
    // ADR-471: `agent eval --out` overwrote whatever file the
    // caller named, first as the per-attempt checkpoint and
    // again as the final report: an ordinary existing file, a
    // `.env` secret, and a path inside `.ai/` all became the
    // eval report at exit 0, after the attempts had already
    // burned. The destination judgement ADR-470 shared for
    // diagram export never reached this writer. A previous
    // eval report still rewrites in place, checkpoint shape
    // included.
    let (base, root) = fresh_workspace("eval-out");
    let fixture = root.join("fix/already/seed");
    std::fs::create_dir_all(&fixture).unwrap();
    std::fs::write(fixture.join("hello.txt"), "hello\n").unwrap();
    std::fs::write(
        root.join("fix/already/fixture.json"),
        r#"{"kind":"create","task":"Ensure hello.txt contains hello.","check":{"command":"cat hello.txt","stdout_exact":"hello"}}"#,
    )
    .unwrap();
    std::fs::write(root.join("script.json"), r#"["{\"done\":true}"]"#).unwrap();
    let run_eval = |fixtures: &str, out: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args([
                "agent",
                "eval",
                "--fixtures",
                fixtures,
                "--offline-script",
                "script.json",
                "--out",
                out,
                "--json",
            ])
            .current_dir(&root)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run agent eval");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
        )
    };

    // The destination refuses before fixtures load or any
    // attempt runs: even a missing fixtures dir reports the
    // stated --out first, and the file stays byte-identical.
    std::fs::write(root.join("report.json"), "ORIGINAL\n").unwrap();
    let (code, stdout, stderr) = run_eval("no-such-fixtures", "report.json");
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(
        stdout.contains("\"next_action\":\"fix_arguments\""),
        "{stdout}"
    );
    assert!(stdout.contains("not an eval report"), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(root.join("report.json")).unwrap(),
        "ORIGINAL\n"
    );

    // A secret-named destination refuses by name, stated or
    // reached through an innocent symlink.
    std::fs::write(root.join(".env"), "SECRET=1\n").unwrap();
    let (code, stdout, stderr) = run_eval("fix", ".env");
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains("secret"), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(root.join(".env")).unwrap(),
        "SECRET=1\n"
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(root.join(".env"), root.join("link.json")).unwrap();
        let (code, stdout, stderr) = run_eval("fix", "link.json");
        assert_eq!(code, 1, "{stdout} {stderr}");
        assert_eq!(
            std::fs::read_to_string(root.join(".env")).unwrap(),
            "SECRET=1\n"
        );
    }

    // The workspace state tree is never a report destination.
    let (code, stdout, stderr) = run_eval("fix", ".ai/report.json");
    assert_eq!(code, 1, "{stdout} {stderr}");
    assert!(stdout.contains(".ai/"), "{stdout}");
    assert!(!root.join(".ai/report.json").exists());

    // Survivors: a new ordinary path writes the report, and
    // rerunning over the previous report still binds.
    std::fs::remove_file(root.join("report.json")).unwrap();
    let (code, stdout, stderr) = run_eval("fix", "report.json");
    assert_eq!(code, 0, "{stdout} {stderr}");
    let report = std::fs::read_to_string(root.join("report.json")).unwrap();
    assert!(report.contains("\"run_count\": 1"), "{report}");
    let (code, stdout, stderr) = run_eval("fix", "report.json");
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(std::fs::read_to_string(root.join("report.json"))
        .unwrap()
        .contains("\"run_count\": 1"));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn agent_stated_input_files_refuse_secret_and_ai_state_paths() {
    // ADR-474: the agent surface read every stated input
    // file straight into the run. `agent run --file .env`
    // took the secret file as the task text, persisted it in
    // the run registry, session, and event log, and would
    // send it to the Router model on a live run; a plan file,
    // roles file, or offline script under a secret name, and
    // a task file inside `.ai/`, bound the same way, while
    // blocks, patch, and sync already refused those shapes.
    let (base, root) = fresh_workspace("stated-input");
    std::fs::write(root.join(".env"), "placeholder-task-line\n").unwrap();
    std::fs::write(root.join(".ai/state.txt"), "placeholder-state-line\n").unwrap();
    std::fs::write(root.join("task.txt"), "placeholder ordinary task\n").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(".env", root.join("alias.txt")).unwrap();

    let refuse = |args: &[&str]| {
        let (code, stdout, stderr) = run_cli_full(&root, args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        let doc = json_of(&stdout);
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {doc}");
        assert!(
            !stdout.contains("placeholder-task-line") && !stdout.contains("placeholder-state-line"),
            "{args:?}: {stdout}"
        );
        doc
    };

    // Task file: secret name, symlink alias, and .ai/ state
    // all refuse before any run record is created.
    for file in [".env", ".ai/state.txt"] {
        refuse(&["agent", "run", "--file", file, "--offline-mock", "--json"]);
    }
    #[cfg(unix)]
    refuse(&[
        "agent",
        "run",
        "--file",
        "alias.txt",
        "--offline-mock",
        "--json",
    ]);
    let runs = root.join(".ai/agent_runs");
    assert!(
        !runs.exists() || std::fs::read_dir(&runs).unwrap().next().is_none(),
        "a refused task file created a run record"
    );
    // A missing secret-looking task file refuses the same
    // way, so the refusal is no existence oracle.
    refuse(&[
        "agent",
        "run",
        "--file",
        "missing/.env",
        "--offline-mock",
        "--json",
    ]);
    // The ordinary task file still runs.
    let (code, stdout, stderr) = run_cli_full(
        &root,
        &[
            "agent",
            "run",
            "--file",
            "task.txt",
            "--offline-mock",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Plan file: a valid plan under a secret name refuses on
    // preview and create; the ordinary plan previews.
    std::fs::write(
        root.join(".env"),
        r#"{"steps":[{"role":"code","task":"placeholder plan task"}]}"#,
    )
    .unwrap();
    std::fs::write(
        root.join("plan.json"),
        r#"{"steps":[{"role":"code","task":"placeholder plan task"}]}"#,
    )
    .unwrap();
    refuse(&[
        "agent",
        "plan-preview",
        "--file",
        ".env",
        "--offline-mock",
        "--json",
    ]);
    refuse(&["agent", "plan-create", "--file", ".env", "--json"]);
    let (code, stdout, stderr) = run_cli_full(
        &root,
        &[
            "agent",
            "plan-preview",
            "--file",
            "plan.json",
            "--offline-mock",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");

    // Eval inputs: offline script, roles file, and fixtures
    // directory refuse secret and .ai/ shapes before any
    // attempt runs; the ordinary eval still passes.
    let fixture = root.join("fix/already/seed");
    std::fs::create_dir_all(&fixture).unwrap();
    std::fs::write(fixture.join("hello.txt"), "hello\n").unwrap();
    std::fs::write(
        root.join("fix/already/fixture.json"),
        r#"{"kind":"create","task":"Ensure hello.txt contains hello.","check":{"command":"cat hello.txt","stdout_exact":"hello"}}"#,
    )
    .unwrap();
    std::fs::write(root.join("script.json"), r#"["{\"done\":true}"]"#).unwrap();
    std::fs::write(root.join(".env"), r#"["{\"done\":true}"]"#).unwrap();
    refuse(&[
        "agent",
        "eval",
        "--fixtures",
        "fix",
        "--offline-script",
        ".env",
        "--json",
    ]);
    refuse(&[
        "agent",
        "eval",
        "--fixtures",
        "fix",
        "--roles",
        ".env",
        "--offline-script",
        "script.json",
        "--json",
    ]);
    refuse(&[
        "agent",
        "eval",
        "--fixtures",
        ".ai",
        "--offline-script",
        "script.json",
        "--json",
    ]);
    // The workspace default roles path stated by hand
    // refuses with the drop-the-flag remedy named.
    let doc = refuse(&[
        "agent",
        "eval",
        "--fixtures",
        "fix",
        "--roles",
        ".ai/agent_roles.json",
        "--offline-script",
        "script.json",
        "--json",
    ]);
    assert!(
        doc["error"].as_str().unwrap().contains("drop --roles"),
        "{doc}"
    );
    let (code, stdout, stderr) = run_cli_full(
        &root,
        &[
            "agent",
            "eval",
            "--fixtures",
            "fix",
            "--offline-script",
            "script.json",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn pre_record_run_refusal_states_no_invented_run_id() {
    // ADR-478: a run refused before its record exists (an
    // out-of-range stated limit, an over-long wait budget)
    // answered with a freshly generated run_id that bound
    // nothing: `agent status <that id>` called it unknown,
    // because the record is only created after pre-flight.
    // A generated id must not be stated until the run
    // exists; a caller-stated id still echoes, as the
    // invalid-id and duplicate-id refusals already do.
    let (base, root) = fresh_workspace("pre-record-refusal");

    for args in [
        vec!["agent", "run", "--task", "x", "--max-steps", "0", "--json"],
        vec![
            "agent",
            "run",
            "--task",
            "x",
            "--wait-ms",
            "99999999",
            "--json",
        ],
    ] {
        let (ok, stdout, stderr) = run_cli(&root, &args);
        assert!(!ok, "{args:?}: {stdout} {stderr}");
        let doc = json_of(&stdout);
        assert_eq!(doc["status"], "refused", "{args:?}: {doc}");
        assert_eq!(doc["error_kind"], "invalid_limit", "{args:?}: {doc}");
        assert_eq!(
            doc["run_id"], "",
            "{args:?} must not invent a run id: {doc}"
        );
    }

    // A caller-stated id echoes on the same refusal, so the
    // caller can correlate it with what they asked for.
    let (ok, stdout, stderr) = run_cli(
        &root,
        &[
            "agent",
            "run",
            "--task",
            "x",
            "--max-steps",
            "0",
            "--run-id",
            "run-stated1",
            "--json",
        ],
    );
    assert!(!ok, "{stdout} {stderr}");
    let doc = json_of(&stdout);
    assert_eq!(doc["run_id"], "run-stated1", "{doc}");

    // No run record was created by any refusal above.
    let runs_dir = root.join(".ai").join("agent_runs");
    let records: Vec<_> = std::fs::read_dir(&runs_dir)
        .map(|entries| entries.flatten().collect())
        .unwrap_or_default();
    assert!(
        records.is_empty(),
        "pre-record refusals created records: {records:?}"
    );

    let _ = std::fs::remove_dir_all(&base);
}
