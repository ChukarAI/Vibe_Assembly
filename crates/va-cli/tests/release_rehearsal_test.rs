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
/// ADR-196: ARM64 CLI/agent assets, built and --version-smoked on
/// native ARM runners. They first ship in v3.0.0, so the v2.9.0
/// notes (the last x64-only release) do not name them; every later
/// version's notes must.
const ARM_ASSETS: [&str; 4] = [
    "vibe-assembly-cli-windows-arm64.exe",
    "vibe-assembly-agent-windows-arm64.exe",
    "vibe-assembly-cli-linux-arm64",
    "vibe-assembly-agent-linux-arm64",
];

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
    for asset in ARM_ASSETS {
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
        if version != "2.9.0" {
            assert!(
                notes.contains(asset),
                "release notes for v{version} must name {asset}"
            );
        }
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
fn next_release_draft_and_binary_versions_are_guarded() {
    // ADR-182: the parity test above reads the notes for the
    // *current* workspace version, so the v3.0.0 draft could
    // drift from the asset scheme unnoticed until launch
    // day. Guard the draft too, and pin the workflow checks
    // that keep a mislabelled or draft release from
    // publishing green.
    let workflow = read(".github/workflows/release.yml");
    let version = workspace_version();
    let draft = read(".ai/release-notes-v3.0.0.md");
    for asset in ASSETS.iter().chain(ARM_ASSETS.iter()) {
        assert!(
            draft.contains(asset),
            "v3.0.0 draft notes must name {asset}"
        );
    }
    assert!(
        draft.contains("vibe-assembly-v3.0.0-SHA256SUMS.txt"),
        "v3.0.0 draft notes must name its SHA256SUMS file"
    );
    if version == "3.0.0" {
        assert!(
            !draft.contains("DRAFT (not released"),
            "launch version reached: finalise the v3.0.0 notes (remove the DRAFT marker)"
        );
    } else {
        assert!(
            draft.contains("DRAFT (not released"),
            "pre-launch v3.0.0 notes must stay labelled DRAFT"
        );
    }
    // The workflow refuses DRAFT notes and compares each
    // staged binary's --version against the workspace
    // version; a re-publish ends published, not draft.
    assert!(
        workflow.contains("DRAFT (not released"),
        "verify job must refuse notes still carrying the DRAFT marker"
    );
    for expected in [
        "vibe-assembly-desktop $version",
        "vibe-assembly $version",
        "vibe-assembly-agent $version",
    ] {
        assert!(
            workflow.contains(expected),
            "staging must compare --version against {expected:?}"
        );
    }
    assert!(
        workflow.contains("--draft=false") && workflow.contains("--prerelease=false"),
        "re-publish over an existing release must end published"
    );
    // One shared version: every crate inherits it, so the
    // --version comparison cannot pass on one crate and
    // drift on another.
    for crate_toml in [
        "crates/va-core/Cargo.toml",
        "crates/va-cli/Cargo.toml",
        "crates/va-agent/Cargo.toml",
        "crates/va-desktop/Cargo.toml",
        "crates/va-harness/Cargo.toml",
    ] {
        assert!(
            read(crate_toml).contains("version.workspace = true"),
            "{crate_toml} must inherit the workspace version"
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

/// Extract every `"vibe_assembly_*"` tool name declared as a catalog
/// `"name":` entry in mcp.rs (test-section duplicates dedupe away).
fn catalog_tool_names() -> Vec<String> {
    let mcp = read("crates/va-agent/src/mcp.rs");
    let mut names: Vec<String> = Vec::new();
    for line in mcp.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("\"name\": \"vibe_assembly_") {
            if let Some(end) = rest.find('"') {
                let name = format!("vibe_assembly_{}", &rest[..end]);
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
    }
    names.sort();
    names
}

/// Extract every doctor check name from the `DoctorCheck::pass /
/// warn / fail` constructors in doctor.rs: the first string literal
/// after each constructor is the check `name`.
fn doctor_check_names() -> Vec<String> {
    let doctor = read("crates/va-agent/src/doctor.rs");
    let mut names: Vec<String> = Vec::new();
    let mut rest = doctor.as_str();
    loop {
        let mut next: Option<usize> = None;
        for ctor in [
            "DoctorCheck::pass(",
            "DoctorCheck::warn(",
            "DoctorCheck::fail(",
        ] {
            if let Some(pos) = rest.find(ctor) {
                next = Some(match next {
                    None => pos,
                    Some(prev) => prev.min(pos),
                });
            }
        }
        let Some(pos) = next else { break };
        rest = &rest[pos..];
        let Some(open) = rest.find('"') else { break };
        let after = &rest[open + 1..];
        let Some(close) = after.find('"') else { break };
        let name = after[..close].to_string();
        if !names.contains(&name) {
            names.push(name);
        }
        rest = &after[close..];
    }
    names.sort();
    names
}

#[test]
fn readme_mcp_and_doctor_lists_match_the_code() {
    // ADR-186 launch checklist audit: the README named only 16 of
    // the 26 MCP tools and paraphrased the doctor checks, so a
    // stranger agent had to guess the rest existed. Derive both
    // lists from code; a new tool or check fails here until the
    // README names it.
    let readme = read("README.md");
    let tools = catalog_tool_names();
    assert!(
        tools.len() >= 26,
        "catalog extraction found only {} tools; the guard itself is broken",
        tools.len()
    );
    assert!(
        readme.contains(&format!("{} MCP tools", tools.len())),
        "README must state the current MCP tool count ({})",
        tools.len()
    );
    for tool in &tools {
        assert!(
            readme.contains(tool.as_str()),
            "README MCP list must name {tool}"
        );
    }
    let checks = doctor_check_names();
    assert!(
        checks.len() >= 11,
        "doctor extraction found only {} checks; the guard itself is broken",
        checks.len()
    );
    let doctor = readme
        .split("**Doctor.**")
        .nth(1)
        .expect("README has a Doctor paragraph");
    let doctor = doctor.split("\n\n").next().unwrap();
    for check in &checks {
        assert!(
            doctor.contains(&format!("`{check}`")),
            "README Doctor paragraph must name the `{check}` check by its exact name"
        );
    }
}

#[test]
fn plan_wave_order_and_single_launch_day() {
    // ADR-186: parallel waves landed wave 99 before wave 98 in the
    // plan and duplicated the launch-day entry, so the checklist a
    // launch is driven from contradicted itself.
    let plan = read(".ai/plan-3.0.0.md");
    assert_eq!(
        plan.matches("**Launch day (owner):**").count(),
        1,
        "plan must carry exactly one launch-day entry"
    );
    let pos = |needle: &str| {
        plan.find(needle)
            .unwrap_or_else(|| panic!("plan must contain {needle}"))
    };
    assert!(pos("**Wave 98,") < pos("**Wave 99,"), "wave 98 before 99");
    assert!(pos("**Wave 99,") < pos("**Wave 100,"), "wave 99 before 100");
    assert!(
        pos("**Wave 100,") < pos("**Wave 101,"),
        "wave 100 before 101"
    );
    assert!(
        pos("**Wave 101,") < pos("**Launch day (owner):**"),
        "launch day after the last wave"
    );
}

#[test]
fn arm_assets_build_on_native_arm_runners_and_ci_proves_them() {
    // ADR-196: the ARM64 gap closes with native runners, not
    // cross-compiled hope. The release jobs must run on the ARM
    // labels, stage exactly the ARM asset names, and gate the
    // release job on all four platform/arch builds; CI must prove
    // the headless crates on ARM on every push, so launch day is
    // never the first ARM run. The desktop GUI stays Windows x64:
    // no ARM desktop asset may be staged or promised.
    let workflow = read(".github/workflows/release.yml");
    let ci = read(".github/workflows/ci.yml");
    let readme = read("README.md");
    for label in ["windows-11-arm", "ubuntu-24.04-arm"] {
        assert!(
            workflow.contains(&format!("runs-on: {label}")),
            "release workflow must build ARM assets on the native {label} runner"
        );
        assert!(
            ci.contains(&format!("runs-on: {label}")),
            "CI must prove the headless crates on the native {label} runner"
        );
    }
    assert!(
        workflow.contains("needs: [windows, windows-arm64, linux, linux-arm64]"),
        "the release job must wait for all four platform/arch builds"
    );
    for asset in ARM_ASSETS {
        assert!(
            workflow.contains(&format!("dist/{asset}")),
            "release workflow must stage dist/{asset}"
        );
    }
    assert!(
        !workflow.contains("vibe-assembly-windows-arm64.exe"),
        "no ARM desktop asset until the GUI's own ARM timing"
    );
    assert!(
        readme.contains("| Windows ARM64 | coming soon |"),
        "README must label the Windows ARM64 desktop coming soon, not shipped"
    );
    assert!(
        ci.contains("vibe-assembly-cli-linux-arm64")
            && ci.contains("vibe-assembly-agent-linux-arm64"),
        "CI must package the Linux ARM64 assets it smoke-tests"
    );
}

#[test]
fn readme_test_counts_state_one_suite() {
    // ADR-401: the README states the suite size twice, in
    // the current-status line a stranger reads first and
    // in the development section. Waves updated the first
    // and left the second behind, so the launch proof
    // contradicted itself (1566 tests beside 1560) with
    // no guard binding the two claims. Both claims must
    // state one suite: same total, same passing count,
    // and the passing count exactly the total minus the
    // 2 pre-existing sandbox UDP-discovery failures both
    // claims name.
    let readme = read("README.md");
    let number_before = |end: usize| -> u64 {
        let digits: String = readme[..end]
            .chars()
            .rev()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        digits
            .parse()
            .unwrap_or_else(|_| panic!("README test claim at byte {end} states no number"))
    };
    let mut claims: Vec<(u64, u64)> = Vec::new();
    for (passing_at, _) in readme.match_indices(" passing locally") {
        let passing = number_before(passing_at);
        let tests_at = readme[..passing_at]
            .rfind(" tests")
            .expect("README passing claim follows a tests total");
        let total = number_before(tests_at);
        claims.push((total, passing));
    }
    assert_eq!(
        claims.len(),
        2,
        "README must state the suite size exactly twice: {claims:?}"
    );
    assert_eq!(
        claims[0], claims[1],
        "README test counts must state one suite, not two: {claims:?}"
    );
    assert_eq!(
        claims[0].1 + 2,
        claims[0].0,
        "passing must be the total minus the 2 named sandbox failures: {claims:?}"
    );
}

#[test]
fn agent_quickstart_is_first_and_names_only_shipped_assets_as_shipped() {
    // ADR-612 (wave 527): a cold external agent's first screen is
    // the quickstart, not ADR archaeology. It must sit before the
    // problem/solution prose, name the exact v2.9.0 assets and
    // checksum file the release actually carries (x64 only; the
    // ARM64 assets first ship in the unreleased 3.0.0), carry a
    // copyable MCP config, and state the canonical
    // up/init/doctor/offline-mock order with its expected
    // next_action values, so no step is a forced guess. The moved
    // history must stay reachable in docs/changelog, verbatim
    // enough that nothing load-bearing was lost in the move.
    let readme = read("README.md");
    let quickstart_at = readme
        .find("## Agent quickstart")
        .expect("README has an Agent quickstart");
    let problem_at = readme
        .find("## The problem")
        .expect("README has a problem section");
    assert!(
        quickstart_at < problem_at,
        "the agent quickstart is the first screen, before the prose"
    );
    let quickstart = &readme[quickstart_at..problem_at];
    for shipped in [
        "vibe-assembly-agent-windows-x64.exe",
        "vibe-assembly-cli-windows-x64.exe",
        "vibe-assembly-windows-x64.exe",
        "vibe-assembly-agent-linux-x64",
        "vibe-assembly-cli-linux-x64",
        "vibe-assembly-v2.9.0-SHA256SUMS.txt",
        "https://github.com/ChukarAI/Vibe_Assembly/releases/download/v2.9.0/",
        "\"mcpServers\"",
        "3.0.0, not",
        "not in v2.9.0",
        "encryption: \"none\"",
        "No telemetry",
    ] {
        assert!(
            quickstart.contains(shipped),
            "quickstart must state {shipped}"
        );
    }
    // ARM64 asset names may not be presented as downloadable in
    // the quickstart: they are not in the v2.9.0 release.
    for unshipped in ARM_ASSETS {
        assert!(
            !quickstart.contains(unshipped),
            "quickstart must not name unshipped asset {unshipped} as available"
        );
    }
    // Canonical first-touch order, in order, with the expected
    // structured answers a stranger switches on.
    let mut cursor = 0;
    for step in [
        "vibe-assembly-agent up --json",
        "next_action:\"init_workspace\"",
        "vibe-assembly-agent init . --json",
        "vibe-assembly-agent doctor --json",
        "run --task \"hello\" --mode chat --offline-mock --json",
        "next_action:\"none_complete\"",
    ] {
        let at = quickstart[cursor..]
            .find(step)
            .unwrap_or_else(|| panic!("quickstart step {step} missing or out of order"));
        cursor += at + step.len();
    }
    // ADR-614 (wave 529 cold stranger rehearsal): the exit
    // codes, the human/agent doctor difference, the human
    // dry-run shape, the MCP success shape, and the internal
    // (not external-user) rehearsal label a stranger switches
    // on are stated in the quickstart, never guessed.
    for stated in [
        "exit 0 even when not ready",
        "human `doctor` with no Router exits 0",
        "no `--dry-run` flag on human `run` or",
        "tools/list` with 31 tools",
        "would_run:false",
        "internal rehearsal, not external-user proof",
        "language=rust",
    ] {
        assert!(
            quickstart.contains(stated),
            "quickstart must state {stated}"
        );
    }
    // Install leads with release assets and separates shipped
    // from coming soon; the source build comes after.
    let install_at = readme.find("## Install").expect("README has Install");
    let install = &readme[install_at..];
    let shipped_at = install
        .find("**Shipped in v2.9.0**")
        .expect("Install separates shipped assets");
    let coming_at = install
        .find("**Coming soon, not in v2.9.0**")
        .expect("Install separates coming-soon assets");
    let source_at = install
        .find("**Build from source**")
        .expect("Install keeps the source build");
    assert!(
        shipped_at < coming_at && coming_at < source_at,
        "Install order: shipped, coming soon, then source"
    );
    // The moved ADR history stays reachable and linked, and the
    // measured token table stays in the README.
    assert!(
        readme.contains("docs/changelog/readme-history.md"),
        "README links the moved history"
    );
    let history = read("docs/changelog/readme-history.md");
    for kept in ["ADR-513", "ADR-451", "ADR-463"] {
        assert!(history.contains(kept), "moved history keeps {kept}");
    }
    for table in ["108,730 B", "553,910 B", "Assembly loses on small tasks"] {
        assert!(
            readme.contains(table),
            "measured token claim stays in README: {table}"
        );
    }
}

#[test]
fn final_launch_rehearsal_numbers_labels_and_demo_agree() {
    // ADR-615 (wave 530): the final rehearsal swept one set of
    // numbers across README, the 3.0.0 draft notes, the plan, and
    // eval/README, and audited the beta/coming-soon labels. Pin
    // the shared figures and labels so a later wave cannot move
    // one surface and strand the others, and pin the demo script
    // shape (offline guaranteed, Router optional) and the
    // owner-only gates list in the plan.
    let readme = read("README.md");
    let notes = read(".ai/release-notes-v3.0.0.md");
    let plan = read(".ai/plan-3.0.0.md");
    let eval = read("eval/README.md");
    let demo = read("docs/launch-demo.md");

    // One suite claim: the notes and plan state the same total
    // and passing count the README states (twice, guarded above).
    let total_at = readme.find(" tests in the workspace").unwrap();
    let total: String = readme[..total_at]
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let passing_at = readme.find(" passing locally").unwrap();
    let passing: String = readme[..passing_at]
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    for (surface, text) in [("release notes", &notes), ("plan", &plan)] {
        assert!(
            text.contains(&format!("{total} tests")),
            "{surface} must state the README suite total {total}"
        );
        assert!(
            text.contains(&format!("{passing} passing locally")),
            "{surface} must state the README passing count {passing}"
        );
    }

    // Measured numbers agree wherever they are stated; the
    // losing token cases may not be edited out of any surface
    // that states the win.
    for figure in [
        "45/145", "45/52", "24/94", "24/28", // matcher ADR-608
        "51,402", "303,531", "451,694", // cold-agent ADR-609
    ] {
        for (surface, text) in [
            ("README", &readme),
            ("release notes", &notes),
            ("plan", &plan),
        ] {
            assert!(
                text.contains(figure),
                "{surface} must state the measured figure {figure}"
            );
        }
    }
    for figure in ["45/145", "24/94"] {
        assert!(eval.contains(figure), "eval/README must state {figure}");
    }
    for losing in [
        "108,730", "46,495", "86,715", "85,594", "101,505", "553,910",
    ] {
        for (surface, text) in [
            ("README", &readme),
            ("release notes", &notes),
            ("plan", &plan),
        ] {
            assert!(
                text.contains(losing),
                "{surface} must state the token A/B figure {losing}"
            );
        }
    }
    assert!(
        readme.contains("Assembly loses on small tasks")
            && notes.contains("loses on all 23 small")
            && plan.contains("losing small"),
        "the losing token case is stated on every claiming surface"
    );

    // Honest labels: chat/sync beta, sync plaintext, ARM64
    // CI-built with no owner hardware test, GUI coming soon on
    // ARM64/Linux/macOS, computer-use live behind explicit
    // enable with the Windows trial pending.
    for (surface, text) in [("README", &readme), ("release notes", &notes)] {
        let lower = text.to_lowercase();
        for label in [
            "beta",
            "plaintext",
            "encryption: \"none\"",
            "no owner arm hardware test",
            "coming soon",
            "explicit",
            "windows",
        ] {
            assert!(
                lower.contains(label),
                "{surface} must carry the honest label {label:?}"
            );
        }
    }
    assert!(
        readme.contains("Linux GUI is coming soon"),
        "README must label the Linux GUI coming soon, not silent"
    );
    assert!(
        notes.contains("CI-built")
            && notes.contains("live trial on a Windows host is still pending"),
        "notes must label ARM64 CI-built and the Windows computer-use trial pending"
    );

    // Demo script: offline guaranteed, Router optional, exact
    // expected answers, beta/plaintext labels, no live enable.
    for stated in [
        "offline path is guaranteed",
        "Router path at\nthe end is optional",
        "--offline-mock",
        "\"next_action\": \"init_workspace\"",
        "\"next_action\": \"none_complete\"",
        "\"encryption\": \"none\"",
        "beta",
        "never enables live input",
    ] {
        assert!(demo.contains(stated), "demo must state {stated:?}");
    }
    assert!(
        readme.contains("docs/launch-demo.md"),
        "README must link the launch demo"
    );

    // Owner-only gates are listed as waiting, never as done.
    for gate in [
        "Owner-only gates (waiting on owner, none done)",
        "Windows visual verdict",
        "Windows computer-use live trial",
        "Installer build approval",
        "Bump to 3.0.0",
        "External-user proof",
        "Freestyle key rotation confirmation",
    ] {
        assert!(
            plan.contains(gate),
            "plan must list the owner gate {gate:?}"
        );
    }

    // Quickstart stays a first screen, not a wall: bounded size
    // (ADR-612/614 measured ~10.3 KB; the bound leaves headroom
    // without letting archaeology creep back in).
    let quickstart_at = readme.find("## Agent quickstart").unwrap();
    let problem_at = readme.find("## The problem").unwrap();
    assert!(
        problem_at - quickstart_at <= 12_000,
        "agent quickstart is {} bytes, over the 12000 bound",
        problem_at - quickstart_at
    );
}
