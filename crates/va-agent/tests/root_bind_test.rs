//! ADR-346: a stated `--root` binds or refuses in the agent
//! binary too. A missing root used to report empty role
//! defaults and a ready `up` at exit 0, indistinguishable from
//! an empty workspace, and the bare MCP server started on a
//! directory that does not exist.

use std::path::Path;
use std::process::Command;

fn run_agent(cwd: &Path, args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly-agent"))
        .args(args)
        .current_dir(cwd)
        .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
        .stdin(std::process::Stdio::null())
        .output()
        .expect("run vibe-assembly-agent");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

#[test]
fn explicit_root_binds_or_refuses_in_agent_binary() {
    let base = std::env::temp_dir().join(format!("va-agent-root-bind-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let (code, _, stderr) = run_agent(&base, &["init", "."]);
    assert_eq!(code, 0, "{stderr}");
    std::fs::write(base.join("afile"), "x").unwrap();

    // Survivors: an existing root binds, and init still
    // creates under a stated parent that does not exist yet.
    for args in [
        vec!["--root", ".", "roles", "--json"],
        vec!["--root", "newparent", "init", "proj", "--json"],
    ] {
        let (code, stdout, stderr) = run_agent(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stdout} {stderr}");
    }
    assert!(base.join("newparent/proj/.ai").is_dir());

    for args in [
        vec!["--root", "nope", "roles", "--json"],
        vec!["--root", "afile", "roles", "--json"],
        vec!["--root", "nope", "up", "--json"],
        vec!["--root", "nope", "doctor", "--json"],
    ] {
        let (code, stdout, stderr) = run_agent(&base, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        assert!(stdout.contains("--root"), "{args:?}: {stdout}");
        assert!(
            stdout.contains("\"status\": \"error\"") || stdout.contains("\"status\":\"error\""),
            "{args:?}: {stdout}"
        );
    }
    // The bare MCP server and the explicit mcp subcommand
    // refuse in prose before speaking stdio.
    for args in [vec!["--root", "nope"], vec!["--root", "nope", "mcp"]] {
        let (code, _, stderr) = run_agent(&base, &args);
        assert_eq!(code, 1, "{args:?}: {stderr}");
        assert!(stderr.contains("--root"), "{args:?}: {stderr}");
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn relative_file_arguments_bind_to_stated_root_in_agent_binary() {
    // ADR-349: the agent binary read --file from the cwd
    // beside a stated --root, so `agent run --file task.txt`
    // previewed (and a live run would execute) the cwd task
    // in the stated workspace, and plan-create stored the
    // cwd plan there.
    let base = std::env::temp_dir().join(format!("va-agent-root-paths-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    for args in [vec!["init", "."], vec!["init", "other"]] {
        let (code, _, stderr) = run_agent(&base, &args);
        assert_eq!(code, 0, "{args:?}: {stderr}");
    }
    std::fs::write(base.join("task.txt"), "cwd task").unwrap();
    std::fs::write(base.join("other/task.txt"), "other task").unwrap();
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

    let (_, stdout, stderr) = run_agent(
        &base,
        &[
            "--root",
            "other",
            "run",
            "--file",
            "task.txt",
            "--dry-run",
            "--json",
        ],
    );
    assert!(stdout.contains("other task"), "{stdout} {stderr}");
    assert!(!stdout.contains("cwd task"), "{stdout} {stderr}");

    let (code, stdout, stderr) = run_agent(
        &base,
        &[
            "--root",
            "other",
            "plan-create",
            "--file",
            "task-plan.json",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert!(stdout.contains("other task"), "{stdout}");
    assert!(!stdout.contains("cwd task"), "{stdout}");

    // Survivor: without a stated root the cwd file binds.
    let (_, stdout, stderr) =
        run_agent(&base, &["run", "--file", "task.txt", "--dry-run", "--json"]);
    assert!(stdout.contains("cwd task"), "{stdout} {stderr}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn stated_root_refusal_names_fix_arguments_not_inspect() {
    // ADR-454: ADR-452 gave stated-argument refusals on the
    // plain agent boundary the fix_arguments next_action, but
    // the pre-dispatch stated --root refusal in both binaries
    // still went through the plain agent_error boundary and
    // said inspect, while the human CLI twin for the same
    // typo'd root said fix_arguments at exit 2. A cold agent
    // switching on next_action was told to inspect runtime
    // state for an argument only it can correct.
    let base = std::env::temp_dir().join(format!("va-agent-root-label-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("afile"), "x").unwrap();
    for args in [
        vec!["--root", "nope", "roles", "--json"],
        vec!["--root", "afile", "roles", "--json"],
        vec!["--root", "nope", "up", "--json"],
        vec!["--root", "nope", "doctor", "--json"],
        vec!["roles", "--root", "nope", "--json"],
    ] {
        let (code, stdout, stderr) = run_agent(&base, &args);
        assert_eq!(code, 1, "{args:?}: {stdout} {stderr}");
        let doc: serde_json::Value =
            serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{args:?}: {e}: {stdout}"));
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["next_action_detail"]
                .as_str()
                .is_some_and(|d| d.contains("--root")),
            "{args:?}: {stdout}"
        );
    }
    // Survivor: an existing stated root still binds.
    let (code, stdout, stderr) = run_agent(&base, &["--root", ".", "roles", "--json"]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    // ADR-461: a root stated in two placements refuses
    // instead of silently keeping the last, on this binary
    // as on the human CLI.
    for args in [
        vec!["--root", "nope", "roles", "--root", ".", "--json"],
        vec!["--root=.", "roles", "--root=.", "--json"],
    ] {
        let (code, stdout, stderr) = run_agent(&base, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        assert!(stdout.contains("more than once"), "{args:?}: {stdout}");
        assert!(stdout.contains("fix_arguments"), "{args:?}: {stdout}");
    }
    let _ = std::fs::remove_dir_all(&base);
}
