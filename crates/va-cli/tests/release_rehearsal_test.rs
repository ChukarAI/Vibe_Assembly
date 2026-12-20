//! Release rehearsal guard (ADR-174): the asset names live in four
//! places that must agree before launch day — the release workflow's
//! staging/checksum/publish lists, the README install table, and the
//! release notes for the workspace version — and the workflow must
//! stay rehearsable (dispatch dry run) and unable to publish from a
//! non-tag ref. A rename in any one place fails here, in CI, instead
//! of on the tag push.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn read(rel: &str) -> String {
    let path = repo_root().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The locked asset scheme (ADR-024): desktop, CLI, and agent per
/// platform, one shared version.
const ASSETS: [&str; 5] = [
    "vibe-assembly-windows-x64.exe",
    "vibe-assembly-cli-windows-x64.exe",
    "vibe-assembly-agent-windows-x64.exe",
    "vibe-assembly-cli-linux-x64",
    "vibe-assembly-agent-linux-x64",
];

fn workspace_version() -> String {
    let cargo = read("Cargo.toml");
    let mut in_package = false;
    for line in cargo.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_package = line == "[workspace.package]";
        } else if in_package && line.starts_with("version") {
            return line
                .split('"')
                .nth(1)
                .expect("workspace version is quoted")
                .to_string();
        }
    }
    panic!("no [workspace.package] version in Cargo.toml");
}

#[test]
fn release_assets_agree_across_workflow_readme_and_notes() {
    let workflow = read(".github/workflows/release.yml");
    let readme = read("README.md");
    let version = workspace_version();
    let notes = read(&format!(".ai/release-notes-v{version}.md"));
    let sums = format!("vibe-assembly-v{version}-SHA256SUMS.txt");

    // The checksum list and the publish list in the workflow each name
    // every asset; a dropped entry ships a release missing a binary
    // (or a checksum file that does not cover it).
    let checksum_step = workflow
        .split("- name: Generate checksums")
        .nth(1)
        .expect("workflow has a Generate checksums step");
    let publish_step = workflow
        .split("- name: Publish the release")
        .nth(1)
        .expect("workflow has a Publish the release step");
    for asset in ASSETS {
        assert!(
            checksum_step.contains(asset),
            "checksum step must cover {asset}"
        );
        assert!(
            publish_step.contains(&format!("dist/{asset}")),
            "publish step must upload dist/{asset}"
        );
        assert!(
            readme.contains(asset),
            "README install table must name {asset}"
        );
        assert!(
            notes.contains(asset),
            "release notes for v{version} must name {asset}"
        );
    }
    assert!(
        notes.contains(&sums),
        "release notes for v{version} must name {sums}"
    );
    assert!(
        workflow.contains("-SHA256SUMS.txt"),
        "workflow must generate the SHA256SUMS file the notes promise"
    );

    // Staging copies from the real [[bin]] names: a renamed binary
    // breaks the cp, not the user's download.
    for (crate_toml, staged_from) in [
        (
            "crates/va-desktop/Cargo.toml",
            "target/release/vibe-assembly-desktop.exe",
        ),
        ("crates/va-cli/Cargo.toml", "target/release/vibe-assembly"),
        (
            "crates/va-agent/Cargo.toml",
            "target/release/vibe-assembly-agent",
        ),
    ] {
        let bin = staged_from.rsplit('/').next().unwrap();
        let bin = bin.strip_suffix(".exe").unwrap_or(bin);
        assert!(
            read(crate_toml).contains(&format!("name = \"{bin}\"")),
            "{crate_toml} must declare [[bin]] {bin}"
        );
        assert!(
            workflow.contains(staged_from),
            "workflow must stage from {staged_from}"
        );
    }
}

#[test]
fn release_workflow_is_rehearsable_and_publishes_only_from_a_tag() {
    let workflow = read(".github/workflows/release.yml");
    assert!(
        workflow.contains("workflow_dispatch:"),
        "release workflow must be dispatchable as a dry run (ADR-174)"
    );
    assert!(
        workflow.contains("if: github.ref_type == 'tag'"),
        "publishing must be gated on a tag ref; a dispatch publishes nothing"
    );
    assert!(
        workflow.contains("if: github.ref_type != 'tag'"),
        "the dry run must upload its bundle for inspection"
    );
    assert!(
        workflow.contains("gh release upload") && workflow.contains("--clobber"),
        "a re-run over a partial publish must upload over the release, not strand assets"
    );
    assert_eq!(
        workflow.matches("contents: write").count(),
        1,
        "only the release job may hold contents: write"
    );
    assert!(
        workflow.contains("cancel-in-progress: false"),
        "a queued re-run must never cancel a publish in flight"
    );
}

#[test]
fn readme_doctor_list_matches_the_checks_doctor_runs() {
    // The Doctor paragraph is the first-run contract a stranger reads;
    // it must name the gate checks doctor actually runs (ADR-168/171),
    // not only the workspace/Router ones.
    let readme = read("README.md");
    let doctor = readme
        .split("**Doctor.**")
        .nth(1)
        .expect("README has a Doctor paragraph");
    let doctor = doctor.split("\n\n").next().unwrap();
    for check in ["gate_scope", "gate_toolchain"] {
        assert!(
            doctor.contains(check),
            "README Doctor paragraph must name the {check} check"
        );
    }
}
