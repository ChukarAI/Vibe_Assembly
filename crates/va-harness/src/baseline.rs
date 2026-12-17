//! Gate baseline auto-detection (ADR-118).
//!
//! Before an agent run's first patch, the canonical check+test
//! gate runs once on the untouched workspace. Failures already
//! present there are the baseline: stated in a `GateBaseline`
//! event and the run summary, and excluded from later gate
//! verdicts, so a change is never blamed (or debug-looped) for
//! failures it did not cause. A NEW failure still fails the
//! gate. This automates the manual `limits.known_failing_tests`
//! list (ADR-109), which still wins when declared: a declared
//! list is reused and no baseline gate runs.
//!
//! Identity rules, fail-closed:
//! - A failing `cargo test` gate passes only when every failing
//!   test name it reports is covered by the declared list or the
//!   baseline. One uncovered name fails the gate.
//! - A failing canonical check (or a test gate that produced no
//!   parseable failing names, e.g. a compile error) passes only
//!   when its normalized failure core (ADR-117 `failure_core`)
//!   is identical to the baseline's. A different core is a new
//!   failure and fails.
//! - A baseline command that timed out or could not start
//!   contributes no exclusions: partial output proves nothing.
//!
//! The captured baseline is cached in
//! `.ai/agent_runs/gate-baseline.json` under a workspace
//! fingerprint (see [`workspace_fingerprint`]) and recorded on
//! the run record, so resume segments reuse the first segment's
//! baseline instead of recapturing on a possibly patched tree.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::experience::failure_core;
use crate::sync_bundle::sha256_hex;

/// Where a run segment's gate baseline came from. Serialized
/// snake_case into the cache file, the run record, and the
/// `GateBaseline` event's `source` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaselineSource {
    /// The gate ran on the untouched workspace this segment.
    Captured,
    /// A fingerprint-matching cache entry was reused; the gate
    /// did not run for the baseline.
    Cache,
    /// `limits.known_failing_tests` was declared and reused;
    /// the gate did not run for the baseline.
    Config,
    /// `limits.baseline` is `"off"`; no baseline exclusions
    /// beyond a declared known-failing list (which would have
    /// read as `Config` instead).
    Off,
    /// A resume segment reused the baseline recorded by the
    /// run's first segment.
    Resumed,
    /// No baseline was obtained; `detail` states why (offline
    /// mock, resume without a recorded baseline, no manifest
    /// for the gate commands, deadline already spent, ...).
    Skipped,
}

impl BaselineSource {
    pub fn as_str(self) -> &'static str {
        match self {
            BaselineSource::Captured => "captured",
            BaselineSource::Cache => "cache",
            BaselineSource::Config => "config",
            BaselineSource::Off => "off",
            BaselineSource::Resumed => "resumed",
            BaselineSource::Skipped => "skipped",
        }
    }
}

/// One resolved gate baseline: what was already failing before
/// the run touched anything, and what it cost to learn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateBaseline {
    pub source: BaselineSource,
    /// The canonical gate commands, check first, test second
    /// when the language has one. Exclusion by signature only
    /// ever applies to these exact command strings.
    pub commands: Vec<String>,
    /// Pre-existing failing test names (full cargo module
    /// paths when captured; operator spellings when from
    /// config). Sorted, deduplicated.
    pub failing_tests: Vec<String>,
    /// Normalized failure core of the baseline check command
    /// when it failed; `None` when it passed, timed out, or
    /// never ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_signature: Option<String>,
    /// Normalized failure core of the baseline test command
    /// when it failed without parseable failing test names
    /// (the compile-error shape); `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_signature: Option<String>,
    /// Wall-clock milliseconds the capture gate took. Zero
    /// when no capture ran (cache/config/off/skipped/resumed
    /// segment); the original capture cost rides in `detail`
    /// for cache/resumed reuse.
    pub duration_ms: u64,
    /// Workspace fingerprint the capture was taken under;
    /// empty when no fingerprint was computed.
    #[serde(default)]
    pub fingerprint: String,
    /// One stated sentence: source, cost, and what is
    /// excluded — or why nothing is. Never empty.
    pub detail: String,
}

impl GateBaseline {
    /// The canonical check command, when one is recorded.
    pub fn check_command(&self) -> Option<&str> {
        self.commands.first().map(String::as_str)
    }

    /// The canonical test command, when the language has one.
    pub fn test_command(&self) -> Option<&str> {
        self.commands.get(1).map(String::as_str)
    }

    /// Whether this baseline excludes anything at all.
    pub fn excludes_anything(&self) -> bool {
        !self.failing_tests.is_empty()
            || self.check_signature.is_some()
            || self.test_signature.is_some()
    }
}

/// How the engine should obtain the gate baseline for one run
/// segment. The agent-run layer resolves this from the role
/// map limits, the run record, and the segment shape; the
/// engine default is `Disabled` (eval fixtures, desktop, and
/// human CLI runs keep their historical gate behaviour and
/// emit no baseline event).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateBaselineSetting {
    Disabled,
    /// `limits.baseline: "off"` and no declared list.
    Off,
    /// Declared `limits.known_failing_tests` wins; reuse it.
    Config,
    /// Fresh segment: reuse a fingerprint-matching cache, else
    /// run the gate once before the first patch.
    Auto,
    /// Resume segment: reuse the recorded baseline verbatim.
    Resumed(Box<GateBaseline>),
    /// No baseline this segment; the string states why.
    Skipped(String),
}

/// Failing test names from cargo-test output: `test NAME ...
/// FAILED` lines (ADR-109 baseline gate).
pub fn failing_test_names(stdout: &str, stderr: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in stdout.lines().chain(stderr.lines()) {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("test ") {
            if let Some(name) = rest.strip_suffix(" ... FAILED") {
                names.push(name.trim().to_string());
            }
        }
    }
    names.sort();
    names.dedup();
    names
}

/// Whether a declared/baseline name covers one failing test
/// from cargo output. Cargo prints unit tests with their
/// module path (`commands::tests::foo`) while operators
/// declare bare test names, so a declaration matches the full
/// path or any `::`-suffixed tail of it (`foo`, `tests::foo`).
/// Exact-only matching made the ADR-109 baseline unusable for
/// unit tests: the gate kept failing on declared environment
/// failures and the debug loop burned the step cap (wave 24).
pub fn known_failing_covers(declared: &str, failing: &str) -> bool {
    failing == declared
        || failing
            .strip_suffix(declared)
            .is_some_and(|head| head.ends_with("::"))
}

/// The verdict on one gate command result after baseline
/// exclusion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateJudgement {
    pub passed: bool,
    /// Failing test names the baseline/config excluded. Empty
    /// when the command passed outright or failed for real.
    pub excluded: Vec<String>,
    /// Stated note for the verification detail when exclusion
    /// decided the verdict; empty otherwise.
    pub note: String,
}

/// Judge one gate result against the declared known-failing
/// list plus the captured baseline. Fail-closed: anything not
/// provably pre-existing fails exactly as before ADR-118.
pub fn judge_gate(
    command: &str,
    success: bool,
    stdout: &str,
    stderr: &str,
    known_failing_tests: &[String],
    baseline: Option<&GateBaseline>,
) -> GateJudgement {
    let plain = |passed: bool| GateJudgement {
        passed,
        excluded: Vec::new(),
        note: String::new(),
    };
    if success {
        return plain(true);
    }
    let baseline_names: &[String] = baseline.map(|b| b.failing_tests.as_slice()).unwrap_or(&[]);
    if command.contains("cargo test")
        && (!known_failing_tests.is_empty() || !baseline_names.is_empty())
    {
        let failing = failing_test_names(stdout, stderr);
        if !failing.is_empty()
            && failing.iter().all(|name| {
                known_failing_tests
                    .iter()
                    .chain(baseline_names.iter())
                    .any(|k| known_failing_covers(k, name))
            })
        {
            return GateJudgement {
                passed: true,
                note: format!(
                    "passed with {} pre-existing failing test(s) excluded by the gate baseline: {}",
                    failing.len(),
                    failing.join(", ")
                ),
                excluded: failing,
            };
        }
        if !failing.is_empty() {
            // Named failures decide by name alone: a signature
            // match must never mask a new failing test hiding
            // past the failure core's four-core cap.
            return plain(false);
        }
    }
    // No parseable failing names: the compile-error shape. The
    // exact canonical command failing with the identical
    // normalized core as at baseline is the same pre-existing
    // failure; anything else is new.
    if let Some(baseline) = baseline {
        let signature = if Some(command) == baseline.check_command() {
            baseline.check_signature.as_deref()
        } else if Some(command) == baseline.test_command() {
            baseline.test_signature.as_deref()
        } else {
            None
        };
        if let Some(signature) = signature {
            if !signature.is_empty() && failure_core(&format!("{stdout}\n{stderr}")) == signature {
                return GateJudgement {
                    passed: true,
                    excluded: Vec::new(),
                    note: format!(
                        "passed: `{command}` fails exactly as it did at the gate baseline \
                         (pre-existing failure, unchanged): {signature}"
                    ),
                };
            }
        }
    }
    plain(false)
}

/// Baseline failing tests that are no longer failing in a full
/// test-gate result: fixed, removed, or renamed by the change.
/// Noted, never an error. Only meaningful for the exact
/// canonical test command — a selected subset not running a
/// baseline test proves nothing about it.
pub fn fixed_baseline_tests(baseline: &GateBaseline, current_failing: &[String]) -> Vec<String> {
    baseline
        .failing_tests
        .iter()
        .filter(|name| {
            !current_failing
                .iter()
                .any(|failing| known_failing_covers(name, failing))
        })
        .cloned()
        .collect()
}

/// One baseline gate command's outcome, as the capture runner
/// reports it. The engine adapts the sandbox executor to this
/// shape; tests script it directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaselineCommandOutcome {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub duration_ms: u64,
}

/// Run the canonical gate once and record what was already
/// failing. `commands` is check first, test second when
/// present. A command that times out or cannot start
/// contributes no exclusions (stated in `detail`); capture
/// itself never fails the run — the gate still enforces every
/// failure it cannot prove pre-existing.
pub fn capture_baseline(
    commands: &[String],
    fingerprint: String,
    mut runner: impl FnMut(&str) -> Result<BaselineCommandOutcome, String>,
) -> GateBaseline {
    let mut failing_tests: Vec<String> = Vec::new();
    let mut check_signature: Option<String> = None;
    let mut test_signature: Option<String> = None;
    let mut duration_ms: u64 = 0;
    let mut notes: Vec<String> = Vec::new();
    for (index, command) in commands.iter().enumerate() {
        let is_test = index == 1;
        match runner(command) {
            Ok(outcome) => {
                duration_ms = duration_ms.saturating_add(outcome.duration_ms);
                if outcome.timed_out {
                    notes.push(format!(
                        "`{command}` timed out during baseline capture, so its failures are not excluded"
                    ));
                    continue;
                }
                if outcome.success {
                    continue;
                }
                if is_test {
                    failing_tests = failing_test_names(&outcome.stdout, &outcome.stderr);
                    if failing_tests.is_empty() {
                        let core = failure_core(&format!("{}\n{}", outcome.stdout, outcome.stderr));
                        if !core.is_empty() {
                            test_signature = Some(core);
                        }
                    }
                } else {
                    let core = failure_core(&format!("{}\n{}", outcome.stdout, outcome.stderr));
                    if !core.is_empty() {
                        check_signature = Some(core);
                    }
                }
            }
            Err(e) => {
                notes.push(format!(
                    "`{command}` could not run during baseline capture ({e}), so its failures are not excluded"
                ));
            }
        }
    }
    failing_tests.sort();
    failing_tests.dedup();
    let mut detail = format!(
        "ran {} before the first patch in {duration_ms} ms; {} pre-existing failing test(s) excluded from gate verdicts",
        commands
            .iter()
            .map(|c| format!("`{c}`"))
            .collect::<Vec<_>>()
            .join(" + "),
        failing_tests.len()
    );
    if !failing_tests.is_empty() {
        detail.push_str(&format!(": {}", failing_tests.join(", ")));
    }
    if let Some(signature) = &check_signature {
        detail.push_str(&format!(
            "; the check gate already failed at baseline ({signature}) and only that identical failure is excluded"
        ));
    }
    if let Some(signature) = &test_signature {
        detail.push_str(&format!(
            "; the test gate already failed at baseline without named tests ({signature}) and only that identical failure is excluded"
        ));
    }
    if !notes.is_empty() {
        detail.push_str(&format!("; {}", notes.join("; ")));
    }
    GateBaseline {
        source: BaselineSource::Captured,
        commands: commands.to_vec(),
        failing_tests,
        check_signature,
        test_signature,
        duration_ms,
        fingerprint,
        detail,
    }
}

/// Manifest/config files whose contents shape what the gate
/// builds and runs. A change to any of them invalidates a
/// cached baseline.
const MANIFEST_NAMES: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "rust-toolchain",
    "go.mod",
    "go.sum",
    "package.json",
    "package-lock.json",
    "pyproject.toml",
    "setup.cfg",
    "pytest.ini",
    "CMakeLists.txt",
    "Makefile",
    "config.toml",
];

/// Directories the fingerprint walk never enters: build
/// output, VCS, dependencies, and the agent's own state
/// (the cache file itself must not invalidate the cache).
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".ai",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    "__pycache__",
];

/// Whether a workspace-relative path (forward slashes) can
/// carry tests, so its presence/absence shapes the baseline.
/// Rust unit tests live inline in `.rs` files, so every `.rs`
/// path counts; other languages use their test-file shapes.
fn is_test_bearing(rel: &str) -> bool {
    let name = rel.rsplit('/').next().unwrap_or(rel);
    rel.starts_with("tests/")
        || rel.contains("/tests/")
        || name.ends_with(".rs")
        || name.contains("_test.")
        || name.starts_with("test_")
        || name.contains(".test.")
        || name.contains(".spec.")
}

/// The workspace fingerprint a cached baseline is keyed by:
/// SHA-256 over the gate commands, the contents of every
/// manifest/config file (dependencies and build config), and
/// the sorted list of test-bearing file paths. Source file
/// *contents* are deliberately not hashed: an agent run
/// patches source by design, and hashing contents would
/// recapture the full gate after every edit, making the cache
/// useless. The honest limit: a test broken by an outside
/// edit between runs, with no manifest or file-list change,
/// is not in the cached baseline and will fail the gate —
/// the failure is stated, never silently excluded, and
/// deleting the cache file (or `limits.baseline: "off"`)
/// forces recapture.
pub fn workspace_fingerprint(root: &Path, commands: &[String]) -> String {
    let mut manifests: Vec<String> = Vec::new();
    let mut test_files: Vec<String> = Vec::new();
    let mut visited: usize = 0;
    let mut truncated = false;
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(rel) = path.strip_prefix(root) else {
                continue;
            };
            let rel = crate::display_rel_path(rel);
            let file_type = entry.file_type().ok();
            if file_type.is_some_and(|t| t.is_dir()) {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !SKIP_DIRS.contains(&name) {
                    stack.push(path);
                }
                continue;
            }
            if !file_type.is_some_and(|t| t.is_file()) {
                continue;
            }
            visited += 1;
            if visited > 50_000 {
                truncated = true;
                continue;
            }
            let name = rel.rsplit('/').next().unwrap_or(&rel);
            if MANIFEST_NAMES.contains(&name) && (name != "config.toml" || rel.contains(".cargo/"))
            {
                // Hash at most 8 MiB of a manifest; the length
                // still rides in the material, so a change past
                // the cap that keeps the length is the only
                // (stated) blind spot.
                let bytes = std::fs::read(&path).unwrap_or_default();
                let hashed = &bytes[..bytes.len().min(8 * 1024 * 1024)];
                manifests.push(format!(
                    "manifest {rel} {} {}",
                    bytes.len(),
                    sha256_hex(hashed)
                ));
            }
            if is_test_bearing(&rel) {
                test_files.push(format!("file {rel}"));
            }
        }
    }
    manifests.sort();
    test_files.sort();
    let mut material = String::new();
    for command in commands {
        material.push_str(&format!("command {command}\n"));
    }
    for line in manifests.iter().chain(test_files.iter()) {
        material.push_str(line);
        material.push('\n');
    }
    if truncated {
        material.push_str("walk-truncated\n");
    }
    sha256_hex(material.as_bytes())
}

/// Cache file for the captured baseline, next to the graph
/// cache in the run-storage area.
pub fn baseline_cache_path(root: &Path) -> PathBuf {
    root.join(".ai")
        .join("agent_runs")
        .join("gate-baseline.json")
}

/// Load a cached baseline when it provably belongs to this
/// workspace shape: same fingerprint, same gate commands.
/// The error string is the stated reason capture must run
/// instead — never a silent miss.
pub fn load_baseline_cache(
    root: &Path,
    fingerprint: &str,
    commands: &[String],
) -> Result<GateBaseline, String> {
    let path = baseline_cache_path(root);
    let text = std::fs::read_to_string(&path).map_err(|_| "no cached baseline".to_string())?;
    let mut cached: GateBaseline =
        serde_json::from_str(&text).map_err(|e| format!("cached baseline is unreadable ({e})"))?;
    if cached.fingerprint != fingerprint {
        return Err(
            "cached baseline fingerprint changed (dependency, gate-config, or test-file-list change)"
                .to_string(),
        );
    }
    if cached.commands != commands {
        return Err("cached baseline was captured for different gate commands".to_string());
    }
    let capture_ms = cached.duration_ms;
    cached.source = BaselineSource::Cache;
    cached.duration_ms = 0;
    cached.detail = format!(
        "reused cached baseline ({} pre-existing failing test(s) excluded; capture cost {capture_ms} ms when taken, gate not re-run for the baseline)",
        cached.failing_tests.len()
    );
    if !cached.failing_tests.is_empty() {
        cached
            .detail
            .push_str(&format!(": {}", cached.failing_tests.join(", ")));
    }
    Ok(cached)
}

/// Persist a captured baseline for later runs. Best-effort,
/// like the graph cache: a failed write costs a recapture
/// next run, never correctness.
pub fn store_baseline_cache(root: &Path, baseline: &GateBaseline) {
    let path = baseline_cache_path(root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(baseline) {
        let _ = std::fs::write(path, text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline_with(names: &[&str]) -> GateBaseline {
        GateBaseline {
            source: BaselineSource::Captured,
            commands: vec![
                "cargo check --all-targets".to_string(),
                "cargo test".to_string(),
            ],
            failing_tests: names.iter().map(|n| n.to_string()).collect(),
            check_signature: None,
            test_signature: None,
            duration_ms: 10,
            fingerprint: "fp".to_string(),
            detail: "test".to_string(),
        }
    }

    fn cargo_test_output(failing: &[&str]) -> String {
        let mut out = String::new();
        for name in failing {
            out.push_str(&format!("test {name} ... FAILED\n"));
        }
        out
    }

    #[test]
    fn judge_excludes_only_baseline_names_and_new_failures_still_fail() {
        let baseline = baseline_with(&["a::tests::old_one", "b::tests::old_two"]);
        let only_old = judge_gate(
            "cargo test",
            false,
            &cargo_test_output(&["a::tests::old_one", "b::tests::old_two"]),
            "",
            &[],
            Some(&baseline),
        );
        assert!(only_old.passed, "{only_old:?}");
        assert_eq!(only_old.excluded.len(), 2);
        assert!(only_old.note.contains("pre-existing"), "{}", only_old.note);

        // One new failure alongside the baseline ones fails.
        let with_new = judge_gate(
            "cargo test",
            false,
            &cargo_test_output(&["a::tests::old_one", "c::tests::brand_new"]),
            "",
            &[],
            Some(&baseline),
        );
        assert!(!with_new.passed);
        assert!(with_new.excluded.is_empty());

        // A selected subset failing only on a baseline test
        // passes; the same subset with no baseline fails.
        let subset = judge_gate(
            "cargo test -- old_one",
            false,
            &cargo_test_output(&["a::tests::old_one"]),
            "",
            &[],
            Some(&baseline),
        );
        assert!(subset.passed);
        let no_baseline = judge_gate(
            "cargo test",
            false,
            &cargo_test_output(&["a::tests::old_one"]),
            "",
            &[],
            None,
        );
        assert!(!no_baseline.passed);

        // Declared bare names still cover module paths
        // (ADR-109), with no captured baseline at all.
        let declared = judge_gate(
            "cargo test",
            false,
            &cargo_test_output(&["a::tests::old_one"]),
            "",
            &["old_one".to_string()],
            None,
        );
        assert!(declared.passed);
    }

    #[test]
    fn judge_signature_exclusion_needs_identical_core_and_exact_command() {
        let same = "error[E0599]: no method named `factory` found for struct `Command`\n";
        let mut baseline = baseline_with(&[]);
        baseline.check_signature = Some(failure_core(same));
        let judged = judge_gate(
            "cargo check --all-targets",
            false,
            "",
            same,
            &[],
            Some(&baseline),
        );
        assert!(judged.passed, "{judged:?}");
        assert!(judged.note.contains("gate baseline"), "{}", judged.note);

        // A different compile error is a new failure.
        let different = judge_gate(
            "cargo check --all-targets",
            false,
            "",
            "error[E0308]: mismatched types\n",
            &[],
            Some(&baseline),
        );
        assert!(!different.passed);

        // The same failure under a different command spelling
        // is not excluded (fail-closed).
        let other_command = judge_gate("cargo check", false, "", same, &[], Some(&baseline));
        assert!(!other_command.passed);
    }

    #[test]
    fn capture_records_names_signatures_and_timeout_honesty() {
        let commands = vec![
            "cargo check --all-targets".to_string(),
            "cargo test".to_string(),
        ];
        let captured = capture_baseline(&commands, "fp".to_string(), |command| {
            if command.contains("check") {
                Ok(BaselineCommandOutcome {
                    success: true,
                    stdout: String::new(),
                    stderr: String::new(),
                    timed_out: false,
                    duration_ms: 100,
                })
            } else {
                Ok(BaselineCommandOutcome {
                    success: false,
                    stdout: cargo_test_output(&["m::tests::pre_existing"]),
                    stderr: String::new(),
                    timed_out: false,
                    duration_ms: 250,
                })
            }
        });
        assert_eq!(captured.failing_tests, vec!["m::tests::pre_existing"]);
        assert_eq!(captured.duration_ms, 350);
        assert!(captured.detail.contains("350 ms"), "{}", captured.detail);
        assert!(
            captured.detail.contains("pre_existing"),
            "{}",
            captured.detail
        );

        // A timed-out test gate excludes nothing, stated.
        let timed_out = capture_baseline(&commands, "fp".to_string(), |command| {
            Ok(BaselineCommandOutcome {
                success: command.contains("check"),
                stdout: cargo_test_output(&["m::tests::partial"]),
                stderr: String::new(),
                timed_out: !command.contains("check"),
                duration_ms: 300_000,
            })
        });
        assert!(timed_out.failing_tests.is_empty());
        assert!(
            timed_out.detail.contains("timed out"),
            "{}",
            timed_out.detail
        );
        assert!(!timed_out.excludes_anything());

        // A check that already fails records its signature.
        let broken_check = capture_baseline(&commands, "fp".to_string(), |_command| {
            Ok(BaselineCommandOutcome {
                success: false,
                stdout: String::new(),
                stderr: "error[E0599]: no method named `factory` found\n".to_string(),
                timed_out: false,
                duration_ms: 5,
            })
        });
        assert!(broken_check.check_signature.is_some());
        assert!(broken_check.test_signature.is_some());
        assert!(
            broken_check.detail.contains("already failed"),
            "{}",
            broken_check.detail
        );
    }

    #[test]
    fn fixed_baseline_tests_are_the_ones_no_longer_failing() {
        let baseline = baseline_with(&["a::tests::old_one", "b::tests::old_two"]);
        assert_eq!(
            fixed_baseline_tests(&baseline, &["a::tests::old_one".to_string()]),
            vec!["b::tests::old_two".to_string()]
        );
        assert_eq!(fixed_baseline_tests(&baseline, &[]).len(), 2);
        assert!(fixed_baseline_tests(
            &baseline,
            &[
                "a::tests::old_one".to_string(),
                "b::tests::old_two".to_string()
            ]
        )
        .is_empty());
    }

    #[test]
    fn fingerprint_invalidates_on_manifest_and_file_list_not_source_contents() {
        let root =
            std::env::temp_dir().join(format!("va-baseline-fingerprint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("Cargo.toml"), "[package]\nname = \"x\"\n").unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn a() {}\n").unwrap();
        let commands = vec!["cargo check --all-targets".into(), "cargo test".into()];
        let first = workspace_fingerprint(&root, &commands);

        // Source contents change: same fingerprint (the cache
        // survives the agent's own patches by design).
        std::fs::write(root.join("src/lib.rs"), "pub fn a() { panic!() }\n").unwrap();
        assert_eq!(workspace_fingerprint(&root, &commands), first);

        // A new test-bearing file invalidates.
        std::fs::write(root.join("src/extra.rs"), "pub fn b() {}\n").unwrap();
        let with_file = workspace_fingerprint(&root, &commands);
        assert_ne!(with_file, first);

        // A manifest (dependency) change invalidates.
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"x\"\n[dependencies]\nserde = \"1\"\n",
        )
        .unwrap();
        assert_ne!(workspace_fingerprint(&root, &commands), with_file);

        // Different gate commands invalidate.
        assert_ne!(
            workspace_fingerprint(&root, &["cargo test".into()]),
            workspace_fingerprint(&root, &commands)
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cache_round_trips_and_mismatch_states_its_reason() {
        let root = std::env::temp_dir().join(format!("va-baseline-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let commands = vec!["cargo check --all-targets".into(), "cargo test".into()];

        let miss = load_baseline_cache(&root, "fp", &commands).unwrap_err();
        assert!(miss.contains("no cached baseline"), "{miss}");

        let mut captured = baseline_with(&["m::tests::pre_existing"]);
        captured.fingerprint = "fp".to_string();
        captured.duration_ms = 1234;
        store_baseline_cache(&root, &captured);
        let reused = load_baseline_cache(&root, "fp", &commands).unwrap();
        assert_eq!(reused.source, BaselineSource::Cache);
        assert_eq!(reused.failing_tests, captured.failing_tests);
        assert_eq!(reused.duration_ms, 0, "reuse costs no gate run");
        assert!(reused.detail.contains("1234 ms"), "{}", reused.detail);

        let stale = load_baseline_cache(&root, "other-fp", &commands).unwrap_err();
        assert!(stale.contains("fingerprint changed"), "{stale}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
