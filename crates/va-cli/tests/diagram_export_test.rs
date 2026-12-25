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

#[test]
fn diagram_out_refuses_to_destroy_a_stated_destination() {
    // ADR-470: `graph export-diagram --out` overwrote whatever
    // file the caller named at exit 0: an ordinary existing
    // file, a `.env` secret, and a new file inside `.ai/` all
    // became the diagram spec. The sync export destination
    // guard (ADR-400) never reached this writer. A previous
    // diagram spec still regenerates in place, which is the
    // documented drift remedy.
    let base = std::env::temp_dir().join(format!("va-diagram-out-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join(".ai")).unwrap();
    std::fs::write(
        base.join("Cargo.toml"),
        "[workspace]\nmembers = [\".\"]\n\n[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\ndescription = \"demo\"\n",
    )
    .unwrap();
    let run_out = |path: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"))
            .args(["graph", "--json", "export-diagram", "--out", path])
            .current_dir(&base)
            .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
            .output()
            .expect("run diagram export");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
        )
    };

    // An existing file that is not a diagram spec is the
    // caller's data, not a regeneration target.
    std::fs::write(base.join("diagram.json"), "ORIGINAL\n").unwrap();
    let (code, stdout, stderr) = run_out("diagram.json");
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(
        stdout.contains("\"next_action\":\"fix_arguments\""),
        "{stdout}"
    );
    assert!(stdout.contains("not a diagram spec"), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(base.join("diagram.json")).unwrap(),
        "ORIGINAL\n"
    );

    // A secret-named destination refuses by name, stated or
    // reached through an innocent symlink.
    std::fs::write(base.join(".env"), "SECRET=1\n").unwrap();
    let (code, stdout, stderr) = run_out(".env");
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains("secret"), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(base.join(".env")).unwrap(),
        "SECRET=1\n"
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(base.join(".env"), base.join("link.json")).unwrap();
        let (code, stdout, stderr) = run_out("link.json");
        assert_eq!(code, 2, "{stdout} {stderr}");
        assert_eq!(
            std::fs::read_to_string(base.join(".env")).unwrap(),
            "SECRET=1\n"
        );
    }

    // The workspace state tree is never a diagram destination.
    let (code, stdout, stderr) = run_out(".ai/diagram.json");
    assert_eq!(code, 2, "{stdout} {stderr}");
    assert!(stdout.contains(".ai/"), "{stdout}");
    assert!(!base.join(".ai/diagram.json").exists());

    // Survivors: a new ordinary path writes, and regenerating
    // over the previous spec (the drift remedy) still binds.
    std::fs::remove_file(base.join("diagram.json")).unwrap();
    let (code, stdout, stderr) = run_out("diagram.json");
    assert_eq!(code, 0, "{stdout} {stderr}");
    let spec = std::fs::read_to_string(base.join("diagram.json")).unwrap();
    assert!(
        spec.contains("\"diagram_type\": \"architecture\""),
        "{spec}"
    );
    let (code, stdout, stderr) = run_out("diagram.json");
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(
        std::fs::read_to_string(base.join("diagram.json")).unwrap(),
        spec
    );

    let _ = std::fs::remove_dir_all(&base);
}
