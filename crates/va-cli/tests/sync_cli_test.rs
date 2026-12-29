//! Integration tests for `vibe-assembly sync` (ADR-114,
//! binary surface): export, inspect, import, idempotent
//! re-import, and structured failure on a corrupt bundle.
//! Everything runs in temp workspaces; no network, no router.

use std::path::{Path, PathBuf};
use std::process::Command;

fn run_cli(root: &Path, args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .arg("--root")
        .arg(root)
        .args(args)
        .output()
        .expect("run vibe-assembly");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

fn temp_workspace(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("va_sync_cli_{name}_{}", std::process::id()))
        .join("ws");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    std::fs::create_dir_all(dir.join(".ai/chats")).unwrap();
    dir
}

fn seed(root: &Path) {
    std::fs::write(
        root.join(".ai/chats/chat-cli.jsonl"),
        "{\"type\":\"conversation\",\"id\":\"chat-cli\",\"title\":\"CLI\",\"created_ms\":1000}\n\
         {\"type\":\"message\",\"role\":\"user\",\"text\":\"sync me\",\"at_ms\":1100}\n",
    )
    .unwrap();
    std::fs::write(root.join("note.txt"), "hello sync\n").unwrap();
    std::fs::write(root.join(".env"), "TOKEN=never-export-me\n").unwrap();
}

#[test]
fn sync_export_inspect_import_round_trip() {
    let source = temp_workspace("round_src");
    let target = temp_workspace("round_dst");
    seed(&source);
    let bundle = source.parent().unwrap().join("ws.va-sync.jsonl");
    let bundle_arg = bundle.to_str().unwrap();

    let (ok, stdout, stderr) = run_cli(&source, &["sync", "export", bundle_arg, "--json"]);
    assert!(ok, "export failed: {stdout} {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["chats"], 1);
    assert_eq!(report["manifest_files"], 1);
    assert_eq!(report["includes_contents"], false);
    assert_eq!(report["denied_paths"], serde_json::json!([".env"]));
    let bundle_text = std::fs::read_to_string(&bundle).unwrap();
    assert!(!bundle_text.contains("never-export-me"));

    // Export refuses to overwrite without --force.
    let (ok, stdout, _) = run_cli(&source, &["sync", "export", bundle_arg, "--json"]);
    assert!(!ok);
    let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(error["error"]["kind"], "io");

    let (ok, stdout, stderr) = run_cli(&target, &["sync", "inspect", bundle_arg, "--json"]);
    assert!(ok, "inspect failed: {stdout} {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["checksums_verified"], true);
    assert_eq!(report["chats"], 1);

    let (ok, stdout, stderr) = run_cli(&target, &["sync", "import", bundle_arg, "--json"]);
    assert!(ok, "import failed: {stdout} {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["changed"], true);
    assert_eq!(report["chats_added"], 1);
    assert_eq!(report["manifest_missing"], 1);
    // Manifest-only bundle: no workspace file written.
    assert!(!target.join("note.txt").exists());
    assert!(target.join(".ai/chats/chat-cli.jsonl").exists());

    // Idempotent re-import, stated.
    let (ok, stdout, _) = run_cli(&target, &["sync", "import", bundle_arg, "--json"]);
    assert!(ok);
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["changed"], false);
    assert_eq!(report["chats_unchanged"], 1);

    let _ = std::fs::remove_dir_all(source.parent().unwrap());
    let _ = std::fs::remove_dir_all(target.parent().unwrap());
}

#[test]
fn sync_contents_need_both_flags() {
    let source = temp_workspace("contents_src");
    let target = temp_workspace("contents_dst");
    seed(&source);
    let bundle = source.parent().unwrap().join("ws.va-sync.jsonl");
    let bundle_arg = bundle.to_str().unwrap();

    let (ok, stdout, stderr) = run_cli(
        &source,
        &["sync", "export", bundle_arg, "--include-contents", "--json"],
    );
    assert!(ok, "export failed: {stdout} {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["content_files"], 1);

    // No --apply-contents: contents stay in the bundle.
    let (ok, stdout, _) = run_cli(&target, &["sync", "import", bundle_arg, "--json"]);
    assert!(ok);
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["contents_written"], 0);
    assert!(!target.join("note.txt").exists());

    // Explicit flag: the missing file is written.
    let (ok, stdout, _) = run_cli(
        &target,
        &["sync", "import", bundle_arg, "--apply-contents", "--json"],
    );
    assert!(ok);
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["contents_written"], 1);
    assert_eq!(
        std::fs::read_to_string(target.join("note.txt")).unwrap(),
        "hello sync\n"
    );

    let _ = std::fs::remove_dir_all(source.parent().unwrap());
    let _ = std::fs::remove_dir_all(target.parent().unwrap());
}

#[test]
fn sync_export_destination_binds_and_never_carries_itself() {
    // ADR-400: the bundle destination inside the workspace
    // is the natural first-touch shape (the MCP tool even
    // suggests `sync.va-sync.jsonl`), but a re-export with
    // --force listed the previous bundle in its own
    // manifest, and with contents it embedded the old
    // bundle whole, growing every round. Worse, the CLI
    // twin of the MCP destination refusal was missing:
    // `sync export .ai/chats/chat-cli.jsonl --force` and
    // `sync export .env --force` overwrote workspace state
    // and secrets with the bundle at success.
    let source = temp_workspace("dest_src");
    seed(&source);

    // First export inside the workspace, then re-export
    // over it with contents: the manifest still names only
    // the workspace file, never the bundle itself.
    let (ok, stdout, stderr) =
        run_cli(&source, &["sync", "export", "sync.va-sync.jsonl", "--json"]);
    assert!(ok, "export failed: {stdout} {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["manifest_files"], 1, "{report}");
    let (ok, stdout, stderr) = run_cli(
        &source,
        &[
            "sync",
            "export",
            "sync.va-sync.jsonl",
            "--force",
            "--include-contents",
            "--json",
        ],
    );
    assert!(ok, "re-export failed: {stdout} {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["manifest_files"], 1, "{report}");
    assert_eq!(report["content_files"], 1, "{report}");
    assert_eq!(
        report["excluded_destination"], "sync.va-sync.jsonl",
        "{report}"
    );
    let bundle = std::fs::read_to_string(source.join("sync.va-sync.jsonl")).unwrap();
    assert!(
        !bundle.contains("\"id\":\"sync.va-sync.jsonl\""),
        "bundle carries itself: {bundle}"
    );

    // State and secret destinations refuse even with
    // --force, and both files stay byte-identical.
    let chat_before = std::fs::read_to_string(source.join(".ai/chats/chat-cli.jsonl")).unwrap();
    let (ok, stdout, _) = run_cli(
        &source,
        &[
            "sync",
            "export",
            ".ai/chats/chat-cli.jsonl",
            "--force",
            "--json",
        ],
    );
    assert!(!ok, "state destination exported: {stdout}");
    let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(error["error"]["kind"], "invalid_bundle_path", "{error}");
    assert_eq!(
        std::fs::read_to_string(source.join(".ai/chats/chat-cli.jsonl")).unwrap(),
        chat_before
    );
    let (ok, stdout, _) = run_cli(&source, &["sync", "export", ".env", "--force", "--json"]);
    assert!(!ok, "secret destination exported: {stdout}");
    let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(error["error"]["kind"], "secret_path", "{error}");
    assert_eq!(
        std::fs::read_to_string(source.join(".env")).unwrap(),
        "TOKEN=never-export-me\n"
    );
    let _ = std::fs::remove_dir_all(source.parent().unwrap());
}

fn run_cli_code(root: &Path, args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .arg("--root")
        .arg(root)
        .args(args)
        .output()
        .expect("run vibe-assembly");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

#[test]
fn sync_read_refuses_secret_bundle_paths_and_stated_refusals_name_the_next_action() {
    // ADR-473: the CLI read twin of the MCP secret-bundle
    // refusal (ADR-214) was missing, and every sync error
    // answered next_action inspect at exit 1. A valid bundle
    // copied under a secret name inspected and imported at
    // success, a symlink alias to it did the same, and the
    // export destination refusals ADR-400 added sent a
    // caller who could fix the stated path to inspect state
    // instead, as did the no-workspace refusal every other
    // surface answers with init_workspace.
    let source = temp_workspace("secret_read_src");
    seed(&source);
    let (ok, stdout, stderr) =
        run_cli(&source, &["sync", "export", "real.va-sync.jsonl", "--json"]);
    assert!(ok, "export failed: {stdout} {stderr}");
    // The same valid bundle under a secret name, plus an
    // innocent-named symlink alias to it.
    std::fs::copy(source.join("real.va-sync.jsonl"), source.join(".env")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(".env", source.join("alias.va-sync.jsonl")).unwrap();

    for args in [
        vec!["sync", "inspect", ".env", "--json"],
        vec!["sync", "import", ".env", "--json"],
        #[cfg(unix)]
        vec!["sync", "inspect", "alias.va-sync.jsonl", "--json"],
        #[cfg(unix)]
        vec!["sync", "import", "alias.va-sync.jsonl", "--json"],
    ] {
        let (code, stdout, stderr) = run_cli_code(&source, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(error["error"]["kind"], "secret_path", "{args:?}: {error}");
        assert_eq!(error["next_action"], "fix_arguments", "{args:?}: {error}");
    }
    // A missing secret-looking path refuses the same way, so
    // the refusal is no existence oracle.
    let (code, stdout, _) = run_cli_code(&source, &["sync", "inspect", "missing/.env", "--json"]);
    assert_eq!(code, 2, "{stdout}");
    let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(error["error"]["kind"], "secret_path", "{error}");

    // The ordinary bundle still inspects and imports.
    let (ok, stdout, stderr) = run_cli(
        &source,
        &["sync", "inspect", "real.va-sync.jsonl", "--json"],
    );
    assert!(ok, "inspect failed: {stdout} {stderr}");

    // Stated export destinations name fix_arguments at exit
    // 2, and an existing destination without --force names
    // the flag the caller can add.
    for (args, kind) in [
        (
            vec!["sync", "export", ".env", "--force", "--json"],
            "secret_path",
        ),
        (
            vec![
                "sync",
                "export",
                ".ai/chats/chat-cli.jsonl",
                "--force",
                "--json",
            ],
            "invalid_bundle_path",
        ),
        (vec!["sync", "export", "real.va-sync.jsonl", "--json"], "io"),
    ] {
        let (code, stdout, stderr) = run_cli_code(&source, &args);
        assert_eq!(code, 2, "{args:?}: {stdout} {stderr}");
        let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(error["error"]["kind"], kind, "{args:?}: {error}");
        assert_eq!(error["next_action"], "fix_arguments", "{args:?}: {error}");
    }

    // A corrupt ordinary bundle is state to inspect, exit 1.
    std::fs::write(source.join("bad.va-sync.jsonl"), "{\"type\":\"x\"}\n").unwrap();
    let (code, stdout, _) =
        run_cli_code(&source, &["sync", "inspect", "bad.va-sync.jsonl", "--json"]);
    assert_eq!(code, 1, "{stdout}");
    let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(error["error"]["kind"], "corrupt_bundle", "{error}");
    assert_eq!(error["next_action"], "inspect", "{error}");

    // Outside a workspace, export and import name
    // init_workspace like every other surface.
    let bare = source.parent().unwrap().join("bare");
    std::fs::create_dir_all(&bare).unwrap();
    for args in [
        vec!["sync", "export", "b.va-sync.jsonl", "--json"],
        vec!["sync", "import", "b.va-sync.jsonl", "--json"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .current_dir(&bare)
            .args(&args)
            .output()
            .expect("run vibe-assembly");
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(error["error"]["kind"], "no_workspace", "{args:?}: {error}");
        assert_eq!(error["next_action"], "init_workspace", "{args:?}: {error}");
        assert!(
            !error["error"]["message"].as_str().unwrap().contains("  "),
            "{args:?}: {error}"
        );
    }
    let _ = std::fs::remove_dir_all(source.parent().unwrap());
}

#[test]
fn sync_corrupt_bundle_fails_with_structured_error() {
    let target = temp_workspace("corrupt_dst");
    let bundle = target.parent().unwrap().join("bad.va-sync.jsonl");
    std::fs::write(&bundle, "{\"type\":\"sync_bundle_header\"}\n").unwrap();
    let (ok, stdout, _) = run_cli(
        &target,
        &["sync", "import", bundle.to_str().unwrap(), "--json"],
    );
    assert!(!ok);
    let error: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(error["error"]["kind"], "corrupt_bundle");
    let _ = std::fs::remove_dir_all(target.parent().unwrap());
}

#[test]
fn sync_surfaces_state_plaintext_and_bundle_lands_owner_only() {
    // ADR-611: every CLI sync surface states the exact
    // plaintext warning (human and --json), and the bundle
    // file lands owner-only even when --force overwrites a
    // world-readable previous file; imported contents and
    // chat files land owner-only too.
    let source = temp_workspace("warn_src");
    let target = temp_workspace("warn_dst");
    seed(&source);
    let bundle = source.parent().unwrap().join("warn.va-sync.jsonl");
    let bundle_arg = bundle.to_str().unwrap();
    std::fs::write(&bundle, "previous\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bundle, std::fs::Permissions::from_mode(0o644)).unwrap();
    }
    let (ok, stdout, stderr) = run_cli(
        &source,
        &[
            "sync",
            "export",
            bundle_arg,
            "--include-contents",
            "--force",
        ],
    );
    assert!(ok, "export failed: {stdout} {stderr}");
    assert!(
        stdout.contains("not encrypted and not authenticated"),
        "export human output: {stdout}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&bundle).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "bundle file mode {mode:o}");
    }
    let (ok, stdout, stderr) = run_cli(&target, &["sync", "inspect", bundle_arg, "--json"]);
    assert!(ok, "inspect failed: {stdout} {stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["encryption"], "none");
    assert!(report["plaintext_warning"]
        .as_str()
        .unwrap()
        .contains("reseal the checksums"));
    let (ok, stdout, stderr) =
        run_cli(&target, &["sync", "import", bundle_arg, "--apply-contents"]);
    assert!(ok, "import failed: {stdout} {stderr}");
    assert!(
        stdout.contains("not encrypted and not authenticated"),
        "import human output: {stdout}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for rel in ["note.txt", ".ai/chats/chat-cli.jsonl"] {
            let mode = std::fs::metadata(target.join(rel))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "{rel} mode {mode:o}");
        }
    }
    let _ = std::fs::remove_dir_all(source.parent().unwrap());
    let _ = std::fs::remove_dir_all(target.parent().unwrap());
}
