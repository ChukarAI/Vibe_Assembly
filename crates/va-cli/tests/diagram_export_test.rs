//! ADR-201 drift guard: the committed architecture diagram spec
//! must byte-match regeneration from the workspace manifests, so
//! the published diagram can never silently disagree with the
//! code. Runs in the normal suite, hence in every CI job.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("crates/va-cli lives two levels below the repo root")
        .to_path_buf()
}

#[test]
fn committed_diagram_spec_matches_the_manifests() {
    let root = repo_root();
    let spec = root.join("docs/architecture.candidate.json");
    assert!(
        spec.exists(),
        "committed diagram spec missing: {}",
        spec.display()
    );
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .arg("--root")
        .arg(&root)
        .args(["graph", "export-diagram", "--check"])
        .arg(&spec)
        .output()
        .expect("run diagram drift check");
    assert!(
        output.status.success(),
        "diagram spec drifted from the manifests; regenerate with \
         `vibe-assembly graph export-diagram --out docs/architecture.candidate.json`\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn diagram_check_fails_closed_on_drift() {
    let root = repo_root();
    let dir = std::env::temp_dir().join(format!("va-diagram-drift-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let stale = dir.join("stale.json");
    std::fs::write(&stale, "{}\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
        .arg("--root")
        .arg(&root)
        .args(["graph", "export-diagram", "--check"])
        .arg(&stale)
        .output()
        .expect("run diagram drift check on stale file");
    assert!(!output.status.success(), "drift must exit nonzero");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("regenerate with"),
        "drift refusal must name the exact regenerate command"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
