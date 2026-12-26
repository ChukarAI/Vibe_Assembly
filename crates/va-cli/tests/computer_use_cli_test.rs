//! Integration tests for `vibe-assembly computer-use` (binary surface).
//! The dry-run driver never touches the OS, so these are safe anywhere.

use std::process::Command;

fn run_cli(args: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(args)
        .output()
        .expect("run vibe-assembly");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).to_string(),
    )
}

fn run_cli_full(args: &[&str]) -> (Option<i32>, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .args(args)
        .output()
        .expect("run vibe-assembly");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

fn write_plan(tag: &str, plan: serde_json::Value) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("va-cu-plan-{tag}-{}.json", std::process::id()));
    std::fs::write(&path, plan.to_string()).unwrap();
    path
}

fn target() -> serde_json::Value {
    serde_json::json!({
        "app_name": "TestApp", "window_title": "Doc",
        "domain": null, "field_hint": null, "is_password_or_payment": false
    })
}

#[test]
fn computer_use_policy_json_shows_strict_defaults() {
    let (ok, stdout) = run_cli(&["computer-use", "policy", "--json"]);
    assert!(ok);
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["default_mode"], "ask_every_time");
    assert_eq!(value["allowed_apps"], serde_json::json!([]));
    assert_eq!(value["max_steps"], 50);
}

#[test]
fn computer_use_dry_run_readonly_allowed() {
    let plan = write_plan(
        "readonly",
        serde_json::json!({
            "target": target(),
            "policy": { "allowed_apps": ["TestApp"] },
            "actions": [
                { "type": "screenshot" },
                { "type": "move", "x": 10, "y": 10 },
                { "type": "wait", "ms": 5 }
            ]
        }),
    );
    let (ok, stdout) = run_cli(&["computer-use", "dry-run", plan.to_str().unwrap(), "--json"]);
    assert!(ok, "stdout: {stdout}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["verdict"], "allowed");
    assert_eq!(value["executed"], 3);
    let _ = std::fs::remove_file(plan);
}

#[test]
fn computer_use_dry_run_mutating_needs_approval() {
    let plan = write_plan(
        "mutating",
        serde_json::json!({
            "target": target(),
            "policy": { "allowed_apps": ["TestApp"] },
            "actions": [
                { "type": "click", "button": "left", "x": 10, "y": 10 }
            ]
        }),
    );
    let (ok, stdout) = run_cli(&["computer-use", "dry-run", plan.to_str().unwrap(), "--json"]);
    assert!(ok, "stdout: {stdout}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["verdict"], "needs_approval");
    assert_eq!(value["executed"], 0);
    let _ = std::fs::remove_file(plan);
}

#[test]
fn computer_use_dry_run_sensitive_takeover() {
    let mut t = target();
    t["field_hint"] = serde_json::json!("Password");
    let plan = write_plan(
        "sensitive",
        serde_json::json!({
            "target": t,
            "policy": { "allowed_apps": ["TestApp"] },
            "actions": [{ "type": "screenshot" }]
        }),
    );
    let (ok, stdout) = run_cli(&["computer-use", "dry-run", plan.to_str().unwrap(), "--json"]);
    assert!(ok, "stdout: {stdout}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["verdict"], "takeover_required");
    assert_eq!(value["executed"], 0);
    let _ = std::fs::remove_file(plan);
}

#[test]
fn computer_use_dry_run_bare_array_denied_for_unknown_app() {
    // Bare-array plans target the default "unknown" app, which the default
    // policy denies (fail-closed) — exit code must be non-zero.
    let plan = write_plan("bare", serde_json::json!([{ "type": "screenshot" }]));
    let (ok, stdout) = run_cli(&["computer-use", "dry-run", plan.to_str().unwrap(), "--json"]);
    assert!(!ok, "denied plans must fail: {stdout}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["verdict"], "denied");
    let _ = std::fs::remove_file(plan);
}

#[test]
fn computer_use_dry_run_refuses_unknown_plan_fields() {
    // ADR-185: typo'd fields used to simulate with silent defaults.
    for (tag, plan) in [
        (
            "typo-approved",
            serde_json::json!({
                "target": target(),
                "policy": { "allowed_apps": ["TestApp"] },
                "approvd": true,
                "actions": [{ "type": "screenshot" }]
            }),
        ),
        (
            "typo-policy",
            serde_json::json!({
                "target": target(),
                "policy": { "allowed_apps": ["TestApp"], "app_modez": {} },
                "actions": [{ "type": "screenshot" }]
            }),
        ),
        (
            "typo-action",
            serde_json::json!({
                "target": target(),
                "policy": { "allowed_apps": ["TestApp"] },
                "actions": [{ "type": "click", "button": "left", "x": 1, "y": 2, "buton": "right" }]
            }),
        ),
        (
            "approved-string",
            serde_json::json!({
                "target": target(),
                "policy": { "allowed_apps": ["TestApp"] },
                "approved": "true",
                "actions": [{ "type": "screenshot" }]
            }),
        ),
    ] {
        let path = write_plan(tag, plan);
        let (ok, stdout) = run_cli(&["computer-use", "dry-run", path.to_str().unwrap(), "--json"]);
        assert!(!ok, "{tag} must refuse: {stdout}");
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn computer_use_dry_run_over_budget_wait_and_empty_batch_fail() {
    // An over-budget wait used to execute, count, and exit 0 with
    // verdict allowed; an empty batch was allowed too.
    let plan = write_plan(
        "wait-budget",
        serde_json::json!({
            "target": target(),
            "policy": { "allowed_apps": ["TestApp"] },
            "actions": [{ "type": "wait", "ms": 999999999 }]
        }),
    );
    let (ok, stdout) = run_cli(&["computer-use", "dry-run", plan.to_str().unwrap(), "--json"]);
    assert!(!ok, "over-budget wait must fail the exit code: {stdout}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["executed"], 0);
    assert_eq!(value["stopped_reason"], "duration_limit");
    let _ = std::fs::remove_file(plan);

    let plan = write_plan(
        "empty",
        serde_json::json!({
            "target": target(),
            "policy": { "allowed_apps": ["TestApp"] },
            "actions": []
        }),
    );
    let (ok, stdout) = run_cli(&["computer-use", "dry-run", plan.to_str().unwrap(), "--json"]);
    assert!(!ok, "empty batch must fail: {stdout}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["verdict"], "denied");
    let _ = std::fs::remove_file(plan);
}

#[test]
fn computer_use_live_refuses_without_explicit_enable() {
    // ADR-200: dry-run is the default; live without --enable-live
    // and --allow-app refuses before any driver exists.
    let plan = write_plan(
        "live-refused",
        serde_json::json!({
            "target": target(),
            "actions": [{ "type": "click", "button": "left", "x": 10, "y": 10 }]
        }),
    );
    for args in [
        vec!["computer-use", "live", plan.to_str().unwrap()],
        vec![
            "computer-use",
            "live",
            plan.to_str().unwrap(),
            "--enable-live",
        ],
        vec![
            "computer-use",
            "live",
            plan.to_str().unwrap(),
            "--allow-app",
            "TestApp",
        ],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(&args)
            .output()
            .expect("run vibe-assembly");
        assert!(!output.status.success(), "args: {args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--enable-live"), "stderr: {stderr}");
    }
    // ADR-202: a blank --allow-app is not an allowlist and
    // refuses before any driver is constructed.
    for blank in ["", "  "] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args([
                "computer-use",
                "live",
                plan.to_str().unwrap(),
                "--enable-live",
                "--allow-app",
                blank,
            ])
            .output()
            .expect("run vibe-assembly");
        assert!(!output.status.success(), "blank allow-app must refuse");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("blank"), "stderr: {stderr}");
    }
    let _ = std::fs::remove_file(plan);
}

#[test]
fn computer_use_refusals_bind_the_promised_json_document() {
    // ADR-352: every computer-use refusal printed prose on
    // stderr even under --json, so an agent that asked for a
    // document got a parse error instead of the refusal (the
    // census ADR-350 left beside the approver check).
    let missing = std::env::temp_dir().join(format!(
        "va-cu-missing-{}-{}.json",
        std::process::id(),
        "adr352"
    ));
    let _ = std::fs::remove_file(&missing);
    let missing = missing.to_str().unwrap().to_string();
    let typo = write_plan(
        "adr352-typo",
        serde_json::json!({
            "target": target(),
            "approvd": true,
            "actions": [{ "type": "screenshot" }]
        }),
    );
    let typo = typo.to_str().unwrap().to_string();
    let scale = write_plan(
        "adr352-scale",
        serde_json::json!({
            "target": target(),
            "scale": 2.0,
            "actions": [{ "type": "screenshot" }]
        }),
    );
    let scale = scale.to_str().unwrap().to_string();
    let broken = std::env::temp_dir().join(format!("va-cu-broken-{}.json", std::process::id()));
    std::fs::write(&broken, "{not json").unwrap();
    let broken = broken.to_str().unwrap().to_string();

    let cases: Vec<(Vec<&str>, &str)> = vec![
        (
            vec!["computer-use", "dry-run", &missing, "--json"],
            "Cannot read plan",
        ),
        (
            vec!["computer-use", "dry-run", &typo, "--json"],
            "unknown plan field `approvd`",
        ),
        (
            vec!["computer-use", "dry-run", &broken, "--json"],
            "invalid plan JSON",
        ),
        (
            vec!["computer-use", "live", &missing, "--json"],
            "--enable-live",
        ),
        (
            vec![
                "computer-use",
                "live",
                &missing,
                "--enable-live",
                "--allow-app",
                "  ",
                "--json",
            ],
            "must not be blank",
        ),
        (
            vec![
                "computer-use",
                "live",
                &missing,
                "--enable-live",
                "--allow-app",
                "TestApp",
                "--json",
            ],
            "Cannot read plan",
        ),
        (
            vec![
                "computer-use",
                "live",
                &scale,
                "--enable-live",
                "--allow-app",
                "TestApp",
                "--json",
            ],
            "dry-run only",
        ),
        (
            vec![
                "computer-use",
                "live",
                &broken,
                "--enable-live",
                "--allow-app",
                "TestApp",
                "--json",
            ],
            "invalid plan JSON",
        ),
        (
            vec!["--json", "computer-use", "live", &missing],
            "--enable-live",
        ),
    ];
    for (args, needle) in &cases {
        let (code, stdout, stderr) = run_cli_full(args);
        assert_eq!(
            code,
            Some(1),
            "args {args:?} stdout {stdout} stderr {stderr}"
        );
        let value: serde_json::Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
            panic!("args {args:?} stdout not JSON ({e}): {stdout} stderr {stderr}")
        });
        assert_eq!(value["status"], "error", "args {args:?}: {value}");
        assert!(
            value["error"].as_str().is_some_and(|m| m.contains(needle)),
            "args {args:?} error must name {needle:?}: {value}"
        );
        assert!(
            stderr.is_empty(),
            "args {args:?} stderr must stay empty: {stderr}"
        );
    }

    // Survivors: without --json the same refusals stay prose on
    // stderr, and a valid dry-run still returns its verdict.
    let (code, stdout, stderr) = run_cli_full(&["computer-use", "live", &missing]);
    assert_eq!(code, Some(1));
    assert!(stdout.is_empty(), "stdout: {stdout}");
    assert!(stderr.contains("--enable-live"), "stderr: {stderr}");
    let (code, stdout, stderr) = run_cli_full(&["computer-use", "dry-run", &missing]);
    assert_eq!(code, Some(1));
    assert!(stdout.is_empty(), "stdout: {stdout}");
    assert!(stderr.contains("Cannot read plan"), "stderr: {stderr}");
    let good = write_plan(
        "adr352-good",
        serde_json::json!({
            "target": target(),
            "policy": { "allowed_apps": ["TestApp"] },
            "actions": [{ "type": "screenshot" }]
        }),
    );
    let (ok, stdout) = run_cli(&["computer-use", "dry-run", good.to_str().unwrap(), "--json"]);
    assert!(ok, "stdout: {stdout}");
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["verdict"], "allowed");
    let _ = std::fs::remove_file(good);
    let _ = std::fs::remove_file(typo);
    let _ = std::fs::remove_file(scale);
    let _ = std::fs::remove_file(broken);
}

#[test]
fn computer_use_plan_refuses_secret_and_ai_state_paths() {
    // ADR-475: the computer-use plan file was read straight
    // through on both surfaces. A plan under a secret name, a
    // symlink alias to one, or a plan inside `.ai/` answered
    // a plan parse error (or simulated and executed as a
    // valid plan) with next_action inspect, instead of
    // refusing the secret/state path as fix_arguments before
    // any read, the way blocks/patch (ADR-472), sync
    // (ADR-473), and agent inputs (ADR-474) already do.
    let root = std::env::temp_dir().join(format!("va-cu-plan-guard-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join(".ai")).unwrap();
    let plan = serde_json::json!({
        "target": target(),
        "policy": { "allowed_apps": ["TestApp"] },
        "actions": [{ "type": "screenshot" }]
    })
    .to_string();
    std::fs::write(root.join(".env"), &plan).unwrap();
    std::fs::write(root.join(".ai/plan.json"), &plan).unwrap();
    std::fs::write(root.join("plan.json"), &plan).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(".env", root.join("alias.json")).unwrap();

    let run_in_root = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(args)
            .current_dir(&root)
            .output()
            .expect("run vibe-assembly");
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
        )
    };
    let refuse = |args: &[&str]| {
        let (code, stdout, stderr) = run_in_root(args);
        assert_eq!(code, Some(2), "{args:?}: {stdout} {stderr}");
        let doc: serde_json::Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{args:?} stdout not JSON ({e}): {stdout} {stderr}"));
        assert_eq!(doc["status"], "error", "{args:?}: {doc}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {doc}");
        assert!(
            doc.get("verdict").is_none() && doc.get("executed").is_none(),
            "{args:?}: {doc}"
        );
        assert!(stderr.is_empty(), "{args:?}: {stderr}");
        doc
    };

    // Dry-run: secret name, .ai/ state path, symlink alias,
    // and a missing secret-looking path all refuse before
    // any read, so the refusal is no existence oracle.
    for stated in [".env", ".ai/plan.json", "missing/.env"] {
        refuse(&["computer-use", "dry-run", stated, "--json"]);
    }
    #[cfg(unix)]
    refuse(&["computer-use", "dry-run", "alias.json", "--json"]);

    // Live: the same shapes refuse before any read or driver
    // construction, so no live indicator or audit file is
    // created for a refused plan.
    for stated in [".env", ".ai/plan.json", "missing/.env"] {
        refuse(&[
            "computer-use",
            "live",
            stated,
            "--enable-live",
            "--allow-app",
            "TestApp",
            "--json",
        ]);
    }
    #[cfg(unix)]
    refuse(&[
        "computer-use",
        "live",
        "alias.json",
        "--enable-live",
        "--allow-app",
        "TestApp",
        "--json",
    ]);
    assert!(
        !root.join(".ai/computer_use_live.json").exists()
            && !root.join(".ai/computer_use_audit.jsonl").exists(),
        "a refused live plan constructed a driver or started a batch"
    );

    // The ordinary plan still binds on dry-run.
    let (code, stdout, stderr) = run_in_root(&["computer-use", "dry-run", "plan.json", "--json"]);
    assert_eq!(code, Some(0), "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["verdict"], "allowed", "{doc}");
    assert_eq!(doc["executed"], 1, "{doc}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn stated_argument_refusals_name_fix_arguments_not_inspect() {
    // ADR-480: stated arguments the caller can correct on the
    // CLI file surfaces answered next_action inspect at exit 1,
    // because the shared refusal derived its label from the
    // exit code alone: a non-hex patch --target, a malformed
    // computer-use plan, a live plan stating dry-run-only
    // fields, and the live enable/allowlist/approver shapes.
    // Exit codes stay 1; only
    // the label now names the move. A missing plan file stays
    // inspect.
    let broken = std::env::temp_dir().join(format!("va-cu-label-{}.json", std::process::id()));
    std::fs::write(&broken, "{not json").unwrap();
    let broken = broken.to_str().unwrap().to_string();
    let scale = write_plan(
        "label-scale",
        serde_json::json!({
            "target": target(),
            "scale": 2.0,
            "actions": [{ "type": "screenshot" }]
        }),
    );
    let scale = scale.to_str().unwrap().to_string();
    let source = std::env::temp_dir().join(format!("va-patch-label-{}.rs", std::process::id()));
    std::fs::write(&source, "fn alpha() {}\n").unwrap();
    let source = source.to_str().unwrap().to_string();
    let missing = std::env::temp_dir()
        .join(format!("va-cu-label-missing-{}.json", std::process::id()))
        .to_str()
        .unwrap()
        .to_string();

    let fix_cases: Vec<Vec<&str>> = vec![
        vec!["computer-use", "dry-run", &broken, "--json"],
        vec![
            "computer-use",
            "live",
            &broken,
            "--enable-live",
            "--allow-app",
            "TestApp",
            "--json",
        ],
        vec![
            "computer-use",
            "live",
            &scale,
            "--enable-live",
            "--allow-app",
            "TestApp",
            "--json",
        ],
        vec!["computer-use", "live", &broken, "--json"],
        vec![
            "computer-use",
            "live",
            &broken,
            "--enable-live",
            "--allow-app",
            "  ",
            "--json",
        ],
        vec![
            "computer-use",
            "live",
            &broken,
            "--enable-live",
            "--allow-app",
            "TestApp",
            "--approver",
            " ",
            "--json",
        ],
        vec![
            "patch",
            &source,
            "--target",
            "zzzz",
            "--json",
            "fn alpha() {}",
        ],
    ];
    for args in &fix_cases {
        let (code, stdout, stderr) = run_cli_full(args);
        assert_eq!(code, Some(1), "{args:?}: {stdout} {stderr}");
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
    }

    // Survivor: a missing stated plan is runtime state to
    // inspect, not an argument shape to correct.
    let (code, stdout, stderr) = run_cli_full(&["computer-use", "dry-run", &missing, "--json"]);
    assert_eq!(code, Some(1), "{stdout} {stderr}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["next_action"], "inspect", "{stdout}");
}
