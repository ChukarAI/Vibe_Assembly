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
