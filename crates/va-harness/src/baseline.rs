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
//!   baseline. One uncovered name fails the gate. A baseline
//!   name with a captured failure fingerprint (ADR-158) covers
//!   only the identical failure: same name, changed assertion
//!   or values is a new failure, not a pre-existing one.
//! - A failing canonical check (or a test gate that produced no
//!   parseable failing names, e.g. a compile error) passes only
//!   when its normalized failure core (ADR-117 `failure_core`)
//!   is identical to the baseline's. A different core is a new
//!   failure and fails.
//! - A baseline command that timed out or could not start
//!   contributes no exclusions: partial output proves nothing.
//! - A gate that did not run at all (ADR-168/169: tool not
//!   found, permission denied, exec format error, missing
//!   interpreter, loader/toolchain absent, sandbox spawn
//!   failure, cargo build directory unwritable) is never a
//!   baseline exclusion and never passes by signature
//!   identity: nothing compiled, so there is no failure to
//!   call pre-existing. The verdict names the remediation
//!   instead.
//!
//! The captured baseline is cached in
//! `.ai/agent_runs/gate-baseline.json` under a workspace
//! fingerprint (see [`workspace_fingerprint`]) and recorded on
//! the run record, so resume segments reuse the first segment's
//! baseline instead of recapturing on a possibly patched tree.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::agent_runs::{
    read_registry_file, refuse_symlinked_registry_dirs, RegistryReadError, RUN_RECORD_MAX_BYTES,
};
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
#[serde(deny_unknown_fields)]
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
    /// Per-test failure fingerprint captured with the baseline
    /// (ADR-158): hash of the panic message plus assertion
    /// left/right values. Name-only exclusion certified a run
    /// Done while its target test still failed differently
    /// (wave-73 eval, `criterion_unmet`): the baseline name was
    /// covered, so the changed failure read as pre-existing.
    /// Exclusion now requires the identical fingerprint when
    /// one was captured; a name without one (pre-ADR-158
    /// records, unparseable section) keeps name-only cover.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failing_test_fingerprints: BTreeMap<String, String>,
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

/// The one baseline shape every writer leaves (ADR-303),
/// checked wherever a baseline is persisted or loaded as an
/// exclusion grant: the cache file and the run record. A
/// baseline excludes gate failures, so its source must agree
/// with what it excludes: off/skipped exclude nothing and
/// carry no fingerprint or capture cost, config carries only
/// declared names, and captured/cache/resumed carry the
/// workspace fingerprint that binds them (cache/resumed at
/// zero capture cost, the reuse shape), sorted deduplicated
/// failing names, failure fingerprints only for listed tests
/// in the sha256 shape capture writes, and signatures only
/// where capture could have produced them (a test signature
/// only beside no named failures, named failures only from
/// the second, test, command). Anything else is a grant
/// nobody proved, and refuses naming the disagreement.
pub fn validate_gate_baseline_shape(baseline: &GateBaseline) -> Result<(), String> {
    let refuse = |why: String| Err(format!("incoherent gate baseline: {why}; refusing"));
    let sha256_hex_shape = |value: &str| {
        value.len() == 64
            && value
                .chars()
                .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
    };
    if baseline.commands.is_empty()
        || baseline.commands.len() > 2
        || baseline.commands.iter().any(|c| c.trim().is_empty())
        || (baseline.commands.len() == 2 && baseline.commands[0] == baseline.commands[1])
    {
        return refuse(format!(
            "commands {:?} are not the canonical check[/test] pair",
            baseline.commands
        ));
    }
    if baseline.detail.trim().is_empty() {
        return refuse("detail is blank; a baseline always states its story".to_string());
    }
    for name in &baseline.failing_tests {
        if name.trim().is_empty() || name.trim() != name {
            return refuse(format!("failing test name `{name}` is blank or padded"));
        }
    }
    // ADR-576: exact uniqueness, not adjacent: a
    // config list states declared order, so a repeat
    // need not sit beside itself, and the writer
    // deduplicates exactly.
    let mut deduped = baseline.failing_tests.clone();
    deduped.sort();
    deduped.dedup();
    if deduped.len() != baseline.failing_tests.len() {
        return refuse("failing tests are not deduplicated".to_string());
    }
    match baseline.source {
        BaselineSource::Off | BaselineSource::Skipped => {
            if baseline.excludes_anything() || !baseline.failing_test_fingerprints.is_empty() {
                return refuse(format!(
                    "source `{}` excludes failures it never captured",
                    baseline.source.as_str()
                ));
            }
            if !baseline.fingerprint.is_empty() || baseline.duration_ms != 0 {
                return refuse(format!(
                    "source `{}` carries a fingerprint/duration_ms from a capture that never ran",
                    baseline.source.as_str()
                ));
            }
        }
        BaselineSource::Config => {
            if !baseline.failing_test_fingerprints.is_empty()
                || baseline.check_signature.is_some()
                || baseline.test_signature.is_some()
            {
                return refuse(
                    "config baseline carries capture fingerprints/signatures; \
                     declared names are its only exclusion"
                        .to_string(),
                );
            }
            if !baseline.fingerprint.is_empty() || baseline.duration_ms != 0 {
                return refuse(
                    "config baseline carries a fingerprint/duration_ms from a capture that never ran"
                        .to_string(),
                );
            }
        }
        BaselineSource::Captured | BaselineSource::Cache | BaselineSource::Resumed => {
            if !sha256_hex_shape(&baseline.fingerprint) {
                return refuse(
                    "captured/cache/resumed baseline fingerprint is not the \
                     sha256 workspace fingerprint capture binds it to"
                        .to_string(),
                );
            }
            if baseline.source != BaselineSource::Captured && baseline.duration_ms != 0 {
                return refuse(format!(
                    "source `{}` states duration_ms {}; reuse costs no gate run",
                    baseline.source.as_str(),
                    baseline.duration_ms
                ));
            }
            let mut sorted = baseline.failing_tests.clone();
            sorted.sort();
            if sorted != baseline.failing_tests {
                return refuse("failing tests are not sorted and deduplicated".to_string());
            }
            if baseline.commands.len() < 2
                && (!baseline.failing_tests.is_empty()
                    || !baseline.failing_test_fingerprints.is_empty()
                    || baseline.test_signature.is_some())
            {
                return refuse(
                    "commands carry no test command, yet the baseline excludes \
                     named tests or a test signature only that command produces"
                        .to_string(),
                );
            }
            if baseline.test_signature.is_some() && !baseline.failing_tests.is_empty() {
                return refuse(
                    "test_signature stands beside named failing tests; capture \
                     records it only when no failing names parsed"
                        .to_string(),
                );
            }
            for (name, fingerprint) in &baseline.failing_test_fingerprints {
                if !baseline.failing_tests.contains(name) {
                    return refuse(format!(
                        "failure fingerprint for `{name}`, which is not a listed failing test"
                    ));
                }
                if !sha256_hex_shape(fingerprint) {
                    return refuse(format!(
                        "failure fingerprint for `{name}` is not the sha256 shape capture writes"
                    ));
                }
            }
        }
    }
    for (field, signature) in [
        ("check_signature", &baseline.check_signature),
        ("test_signature", &baseline.test_signature),
    ] {
        if let Some(signature) = signature {
            if signature.trim().is_empty() || signature.trim() != signature {
                return refuse(format!("{field} is blank or padded"));
            }
        }
    }
    Ok(())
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

/// Per-test failure fingerprints from cargo-test output
/// (ADR-158): for each `---- NAME stdout ----` panic section,
/// hash the panic message and assertion left/right values.
/// Location (`src/lib.rs:23:9`) is excluded: line shifts from
/// unrelated edits must not change identity, but a different
/// assertion or different values must. A section with no
/// panic/left/right lines fingerprints its first three
/// non-empty lines, bounded.
pub fn failing_test_fingerprints(stdout: &str, stderr: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut current: Option<(String, Vec<String>)> = None;
    let mut flush = |current: &mut Option<(String, Vec<String>)>| {
        if let Some((name, lines)) = current.take() {
            let mut parts: Vec<String> = Vec::new();
            let mut iter = lines.iter().peekable();
            while let Some(line) = iter.next() {
                let trimmed = line.trim();
                if trimmed.contains("panicked at") {
                    let inline = trimmed
                        .split_once("panicked at")
                        .map(|(_, rest)| rest.trim())
                        .unwrap_or("");
                    if let Some(quoted) = inline.strip_prefix('\'') {
                        parts.push(quoted.split('\'').next().unwrap_or("").to_string());
                    } else if let Some(next) = iter.peek() {
                        parts.push(next.trim().to_string());
                    }
                } else if trimmed.starts_with("left:") || trimmed.starts_with("right:") {
                    parts.push(trimmed.to_string());
                }
            }
            if parts.is_empty() {
                parts = lines
                    .iter()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .take(3)
                    .collect();
            }
            if !parts.is_empty() {
                let joined = parts.join("\n");
                let bounded: String = joined.chars().take(512).collect();
                out.insert(name, sha256_hex(bounded.as_bytes()));
            }
        }
    };
    for line in stdout.lines().chain(stderr.lines()) {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("---- ") {
            if let Some(name) = rest.strip_suffix(" stdout ----") {
                flush(&mut current);
                current = Some((name.trim().to_string(), Vec::new()));
                continue;
            }
        }
        if trimmed == "failures:" {
            flush(&mut current);
            continue;
        }
        if let Some((_, lines)) = &mut current {
            lines.push(line.to_string());
        }
    }
    flush(&mut current);
    out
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

/// Why a gate command never ran (ADR-169). Every kind is an
/// environment/toolchain failure, not a workspace failure:
/// nothing compiled and no test executed, so there is no
/// failure to call pre-existing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DidNotRunKind {
    /// The shell could not resolve the tool (ADR-168), a
    /// script's interpreter is missing, or `env` could not
    /// find the interpreter a shebang named.
    NotFound,
    /// The tool resolved but is not executable by this user.
    PermissionDenied,
    /// The tool file is not a runnable binary for this
    /// machine (wrong architecture, truncated download).
    ExecFormat,
    /// The dynamic loader could not find a shared library
    /// the tool links against: a broken/partial install.
    LoaderMissing,
    /// The tool is a shim whose real toolchain is absent
    /// (rustup with no installed/default toolchain, go with
    /// a broken GOROOT).
    ToolchainMissing,
    /// The confinement wrapper itself failed to start the
    /// command (bwrap/sandbox-exec), so the shell never ran.
    SandboxSpawn,
    /// Cargo could not create its build directory (a file
    /// where `target/` belongs, unwritable tree, full disk):
    /// it ran, but nothing compiled.
    BuildDirUnwritable,
}

/// A gate result that proves the gate did not run, with the
/// remediation the verdict/capture detail leads with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateDidNotRun {
    pub kind: DidNotRunKind,
    /// The tool that could not run, when the shape names one.
    pub tool: Option<String>,
    /// What is broken and the exact operator fix. The fix
    /// lives outside the workspace (launcher environment,
    /// toolchain install, permissions), never in a patch.
    pub remediation: String,
}

fn valid_tool_token(token: &str) -> Option<String> {
    let token = token.trim().trim_matches('\'').trim_matches('"');
    // A path-shaped token (`/home/op/.cargo/bin/cargo`)
    // names its tool by basename.
    let token = token.rsplit('/').next().unwrap_or(token);
    let token = token.rsplit('\\').next().unwrap_or(token);
    if !token.is_empty()
        && token.len() <= 64
        && token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+'))
        && token.chars().any(|c| c.is_ascii_alphabetic())
    {
        Some(token.to_string())
    } else {
        None
    }
}

const GATE_SHELLS: [&str; 5] = ["sh", "bash", "dash", "zsh", "fish"];

/// The tool segment of a shell-shaped line head
/// (`sh: 1: cargo`, `bash: line 1: /path/cargo`, bare
/// `cargo`), or `None` when the head is not shell-shaped.
/// `bare_ok` allows the single-segment form; it stays off
/// for suffixes real failure text also ends with.
fn shell_shaped_tool(head: &str, bare_ok: bool) -> Option<String> {
    let segments: Vec<&str> = head.split(": ").collect();
    let tool = segments.last().copied().unwrap_or("");
    // `sh: 1: cargo`, `bash: line 1: /path/cargo`, and the
    // zsh line-number form `zsh:1: /path/go` (no space after
    // the first colon, so it lands inside the first segment).
    let shell_shaped = (segments.len() == 1 && bare_ok)
        || segments.first().is_some_and(|first| {
            GATE_SHELLS.contains(first)
                || GATE_SHELLS.iter().any(|shell| {
                    first
                        .strip_prefix(shell)
                        .and_then(|rest| rest.strip_prefix(':'))
                        .is_some_and(|rest| {
                            rest.split(':').next().is_some_and(|n| {
                                !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())
                            })
                        })
                })
        });
    if shell_shaped {
        valid_tool_token(tool)
    } else {
        None
    }
}

fn did_not_run(kind: DidNotRunKind, tool: Option<String>) -> GateDidNotRun {
    let named = tool.as_deref().unwrap_or("the gate tool");
    let remediation = match kind {
        DidNotRunKind::NotFound => match &tool {
            Some(tool) => va_core::tool_not_found_remediation(tool),
            None => "the gate tool is not resolvable on the gate PATH Assembly children \
                     inherit; install it or add its bin directory to the PATH of the \
                     process that launched Assembly, then restart that process (for MCP, \
                     restart the server) so gate children inherit it"
                .to_string(),
        },
        DidNotRunKind::PermissionDenied => format!(
            "`{named}` resolved on the gate PATH but is not executable by this user \
             (permission denied); fix the file's execute permission or ownership, or \
             point the launching process's PATH at a working install, then restart \
             that process (for MCP, restart the server)"
        ),
        DidNotRunKind::ExecFormat => format!(
            "`{named}` resolved on the gate PATH but is not a runnable binary for this \
             machine (exec format error: wrong architecture or a truncated/corrupt \
             install); reinstall `{named}` for this platform or point the launching \
             process's PATH at a working install, then restart that process (for MCP, \
             restart the server)"
        ),
        DidNotRunKind::LoaderMissing => format!(
            "`{named}` could not start because a shared library it links against is \
             missing (broken or partial install); reinstall `{named}` or restore the \
             missing library, then restart the process that launched Assembly (for \
             MCP, restart the server)"
        ),
        DidNotRunKind::ToolchainMissing => {
            if named == "cargo" {
                "the rustup shim resolved but no Rust toolchain is installed or set as \
                 default for this user, so cargo never ran; run `rustup default stable` \
                 (or install the toolchain the workspace pins) under the same \
                 HOME/RUSTUP_HOME the launching process sees, then restart that \
                 process (for MCP, restart the server)"
                    .to_string()
            } else {
                format!(
                    "`{named}` resolved but its toolchain installation is incomplete, \
                     so it never ran; repair the `{named}` install for this user, then \
                     restart the process that launched Assembly (for MCP, restart the \
                     server)"
                )
            }
        }
        DidNotRunKind::SandboxSpawn => "the sandbox wrapper (bwrap/sandbox-exec) failed \
             to start the gate command, so the shell never ran; check that the \
             workspace directory still exists and that user namespaces/sandboxing are \
             permitted on this host, or set the sandbox mode to danger-full-access in \
             the role map if confinement cannot work here"
            .to_string(),
        DidNotRunKind::BuildDirUnwritable => "cargo could not create its build \
             directory, so nothing compiled; remove whatever blocks the `target/` \
             path (a file in its place, wrong ownership/permissions, a full disk) \
             and rerun"
            .to_string(),
    };
    GateDidNotRun {
        kind,
        tool,
        remediation,
    }
}

/// Classify one gate result as did-not-run (ADR-169), when
/// its output is one of the measured environment-failure
/// shapes: shell command-not-found (ADR-168), permission
/// denied, exec format error, missing script interpreter
/// (`env`/bad-interpreter/cannot-execute), dynamic-loader
/// missing library, rustup/go toolchain absent, sandbox
/// wrapper spawn failure, or cargo unable to create its
/// build directory. Deliberately narrow and shell/tool
/// shaped: compiler or test text that merely contains
/// "not found" or "Permission denied" (a missing method, an
/// io-error assertion) never matches, so real failures keep
/// their baseline treatment. A did-not-run gate records no
/// baseline signature, excludes nothing, and never passes
/// by signature identity, including against a baseline
/// captured before this rule existed.
pub fn gate_did_not_run(stdout: &str, stderr: &str) -> Option<GateDidNotRun> {
    for line in stdout.lines().chain(stderr.lines()) {
        let line = line.trim();
        // Sandbox wrapper failed before the shell started:
        // `bwrap: Can't chdir to /gone: No such file or
        // directory`, `bwrap: Creating new namespace failed:
        // Operation not permitted`.
        for wrapper in ["bwrap: ", "sandbox-exec: "] {
            if let Some(rest) = line.strip_prefix(wrapper) {
                if [
                    "failed",
                    "Can't",
                    "Cannot",
                    "can't",
                    "No such file",
                    "Permission denied",
                    "Operation not permitted",
                ]
                .iter()
                .any(|marker| rest.contains(marker))
                {
                    return Some(did_not_run(DidNotRunKind::SandboxSpawn, None));
                }
            }
        }
        // Cargo could not create its build directory.
        if line.starts_with("error: failed to create directory") {
            return Some(did_not_run(
                DidNotRunKind::BuildDirUnwritable,
                Some("cargo".to_string()),
            ));
        }
        // Rustup shim with no toolchain behind it.
        if line.starts_with("error: toolchain '") && line.contains("is not installed") {
            return Some(did_not_run(
                DidNotRunKind::ToolchainMissing,
                Some("cargo".to_string()),
            ));
        }
        if let Some(rest) = line.strip_prefix("error: rustup could not choose a version of ") {
            let tool = rest.split_whitespace().next().and_then(valid_tool_token);
            return Some(did_not_run(DidNotRunKind::ToolchainMissing, tool));
        }
        // Go with a broken GOROOT (string-shape tested; go is
        // not installed on the measuring host).
        if line.starts_with("go: cannot find GOROOT directory:") {
            return Some(did_not_run(
                DidNotRunKind::ToolchainMissing,
                Some("go".to_string()),
            ));
        }
        // Dynamic loader: `cmake: error while loading shared
        // libraries: libf.so: cannot open shared object file:
        // No such file or directory`.
        if let Some((tool, rest)) = line.split_once(": error while loading shared libraries: ") {
            if rest.contains("cannot open shared object file") {
                if let Some(tool) = valid_tool_token(tool) {
                    return Some(did_not_run(DidNotRunKind::LoaderMissing, Some(tool)));
                }
            }
        }
        // `env` could not find the shebang's interpreter:
        // `/usr/bin/env: 'python': No such file or directory`.
        if let Some((_, rest)) = line.split_once("env: ") {
            if line.starts_with("env: ") || line.contains("/env: ") {
                if let Some(tool) = rest
                    .strip_suffix(": No such file or directory")
                    .and_then(valid_tool_token)
                {
                    return Some(did_not_run(DidNotRunKind::NotFound, Some(tool)));
                }
            }
        }
        // Windows cmd.
        if line == "Access is denied." {
            return Some(did_not_run(DidNotRunKind::PermissionDenied, None));
        }
        if let Some(rest) = line.strip_prefix('\'') {
            if let Some((tool, tail)) = rest.split_once('\'') {
                if tail.trim_start().starts_with("is not recognized") {
                    if let Some(tool) = valid_tool_token(tool) {
                        return Some(did_not_run(DidNotRunKind::NotFound, Some(tool)));
                    }
                }
            }
        }
        // zsh: `zsh: command not found: cargo`,
        // `zsh:1: permission denied: cargo`.
        for shell in GATE_SHELLS {
            if let Some(tool) = line
                .strip_prefix(shell)
                .and_then(|rest| rest.strip_prefix(": command not found: "))
            {
                if let Some(tool) = valid_tool_token(tool) {
                    return Some(did_not_run(DidNotRunKind::NotFound, Some(tool)));
                }
            }
        }
        if let Some(tool) = line
            .strip_prefix("zsh:")
            .and_then(|rest| rest.split_once(": permission denied: "))
            .map(|(_, tool)| tool)
        {
            if let Some(tool) = valid_tool_token(tool) {
                return Some(did_not_run(DidNotRunKind::PermissionDenied, Some(tool)));
            }
        }
        // Missing script interpreter, bash/zsh shapes:
        // `bash: line 1: /path/go: cannot execute: required
        // file not found`, `zsh:1: /path/go: bad interpreter:
        // /nonexistent: no such file or directory`.
        if let Some(head) = line.strip_suffix(": cannot execute: required file not found") {
            if let Some(tool) = shell_shaped_tool(head, false) {
                return Some(did_not_run(DidNotRunKind::NotFound, Some(tool)));
            }
        }
        if let Some((head, _)) = line.split_once(": bad interpreter: ") {
            if let Some(tool) = shell_shaped_tool(head, false) {
                return Some(did_not_run(DidNotRunKind::NotFound, Some(tool)));
            }
        }
        // Exec format: `bash: line 1: /path/cc: cannot
        // execute binary file: Exec format error`.
        if let Some(head) = line.strip_suffix(": cannot execute binary file: Exec format error") {
            if let Some(tool) = shell_shaped_tool(head, false) {
                return Some(did_not_run(DidNotRunKind::ExecFormat, Some(tool)));
            }
        }
        if let Some(head) = line.strip_suffix(": Exec format error") {
            if let Some(tool) = shell_shaped_tool(head, false) {
                return Some(did_not_run(DidNotRunKind::ExecFormat, Some(tool)));
            }
        }
        // Permission denied, shell-shaped only: `sh: 1:
        // cargo: Permission denied`, `bash: line 1:
        // /path/cargo: Permission denied`. Bare single-segment
        // stays unmatched: real failure text ends this way
        // too often to trust without the shell prefix.
        if let Some(head) = line.strip_suffix(": Permission denied") {
            if let Some(tool) = shell_shaped_tool(head, false) {
                return Some(did_not_run(DidNotRunKind::PermissionDenied, Some(tool)));
            }
        }
        // Command not found (ADR-168): `sh: 1: cargo: not
        // found` / `bash: cargo: command not found` / bare
        // `cargo: command not found`.
        for suffix in [": command not found", ": not found"] {
            if let Some(head) = line.strip_suffix(suffix) {
                if let Some(tool) = shell_shaped_tool(head, suffix == ": command not found") {
                    return Some(did_not_run(DidNotRunKind::NotFound, Some(tool)));
                }
            }
        }
    }
    None
}

/// The tool a gate command could not resolve, when its
/// output is a command-not-found shape (ADR-168; the
/// NotFound kind of [`gate_did_not_run`], ADR-169).
pub fn command_not_found_tool(stdout: &str, stderr: &str) -> Option<String> {
    gate_did_not_run(stdout, stderr)
        .filter(|did| did.kind == DidNotRunKind::NotFound)
        .and_then(|did| did.tool)
}

/// One shell word, or a separator between simple commands.
enum ShellWord {
    Word(String),
    Separator,
}

/// Read one shell word: quotes group and come off, a backslash
/// escapes the next character outside single quotes, and a
/// command or arithmetic substitution stays inside the word it
/// is part of. `None` is an unterminated quote or substitution:
/// malformed, so no reading of it can earn a gate decision.
fn read_shell_word(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<String> {
    let mut word = String::new();
    while let Some(&next) = chars.peek() {
        match next {
            ' ' | '\t' | '\r' | '\n' | ';' | '(' | ')' | '<' | '>' | '&' | '|' => {
                break;
            }
            '\'' => {
                chars.next();
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(quoted) => word.push(quoted),
                        None => return None,
                    }
                }
            }
            '"' => {
                chars.next();
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => match chars.next() {
                            Some(escaped @ ('"' | '\\' | '$' | '`')) => {
                                word.push(escaped);
                            }
                            Some(other) => {
                                word.push('\\');
                                word.push(other);
                            }
                            None => return None,
                        },
                        Some(quoted) => word.push(quoted),
                        None => return None,
                    }
                }
            }
            '\\' => {
                chars.next();
                let escaped = chars.next()?;
                // A backslash-newline is a line continuation,
                // never word content.
                if escaped != '\n' {
                    word.push(escaped);
                }
            }
            '$' => {
                // `$(...)` / `$((...))` is part of this word,
                // parentheses and all; splitting at its `(` used
                // to invent commands out of its contents.
                let mut lookahead = chars.clone();
                lookahead.next();
                if lookahead.peek() != Some(&'(') {
                    word.push(next);
                    chars.next();
                    continue;
                }
                let mut depth = 0usize;
                let mut quote: Option<char> = None;
                loop {
                    let c = chars.next()?;
                    word.push(c);
                    match quote {
                        Some('\'') => {
                            if c == '\'' {
                                quote = None;
                            }
                        }
                        Some(_) => {
                            if c == '\\' {
                                if let Some(escaped) = chars.next() {
                                    word.push(escaped);
                                }
                            } else if c == '"' {
                                quote = None;
                            }
                        }
                        None => match c {
                            '\'' | '"' => quote = Some(c),
                            '\\' => {
                                if let Some(escaped) = chars.next() {
                                    word.push(escaped);
                                }
                            }
                            '(' => depth += 1,
                            ')' => {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            _ => {}
                        },
                    }
                }
            }
            '`' => {
                word.push(next);
                chars.next();
                loop {
                    match chars.next() {
                        Some('`') => {
                            word.push('`');
                            break;
                        }
                        Some('\\') => {
                            word.push('\\');
                            if let Some(escaped) = chars.next() {
                                word.push(escaped);
                            }
                        }
                        Some(quoted) => word.push(quoted),
                        None => return None,
                    }
                }
            }
            _ => {
                word.push(next);
                chars.next();
            }
        }
    }
    Some(word)
}

/// Split a gate command into shell words the way a shell reads
/// them (ADR-325): quotes group and come off, a backslash
/// escapes the next character outside single quotes, and
/// `;`, `&`, `|`, parentheses, and newlines separate simple
/// commands. A redirection and its target are not a command
/// and not arguments: `echo hi > cargo test` invokes `echo`
/// with `hi` and `test`, and `>out cargo test` invokes cargo.
/// A heredoc body is data, never commands. A `#` at a word
/// start comments out the rest of the line. An unterminated
/// quote is malformed and splits as nothing, so no reading of
/// it can earn a gate decision.
fn shell_words(command: &str) -> Option<Vec<ShellWord>> {
    let mut words = Vec::new();
    let mut chars = command.chars().peekable();
    // Heredocs opened on this line: (delimiter, strip tabs).
    // Their bodies start after the line's newline.
    let mut heredocs: Vec<(String, bool)> = Vec::new();
    while let Some(&c) = chars.peek() {
        match c {
            ' ' | '\t' | '\r' => {
                chars.next();
            }
            '\n' => {
                chars.next();
                words.push(ShellWord::Separator);
                for (delimiter, strip_tabs) in heredocs.drain(..) {
                    loop {
                        let mut line = String::new();
                        let mut hit_newline = false;
                        for next in chars.by_ref() {
                            if next == '\n' {
                                hit_newline = true;
                                break;
                            }
                            line.push(next);
                        }
                        let candidate = if strip_tabs {
                            line.trim_start_matches('\t')
                        } else {
                            line.as_str()
                        };
                        if candidate.trim_end_matches('\r') == delimiter || !hit_newline {
                            break;
                        }
                    }
                }
            }
            ';' | '(' | ')' => {
                chars.next();
                words.push(ShellWord::Separator);
            }
            '&' | '|' => {
                // `&>file` / `&>>file` is a redirection, not a
                // separator; every other run separates.
                let mut lookahead = chars.clone();
                lookahead.next();
                if c == '&' && lookahead.peek() == Some(&'>') {
                    chars.next();
                    consume_redirection(&mut chars, &mut heredocs)?;
                } else {
                    while chars.peek() == Some(&c) {
                        chars.next();
                    }
                    words.push(ShellWord::Separator);
                }
            }
            '<' | '>' => {
                // `<(cmd)` / `>(cmd)` is process substitution:
                // the inner words are commands of their own.
                let mut lookahead = chars.clone();
                lookahead.next();
                if lookahead.peek() == Some(&'(') {
                    chars.next();
                    chars.next();
                    words.push(ShellWord::Separator);
                } else {
                    consume_redirection(&mut chars, &mut heredocs)?;
                }
            }
            '#' => {
                while let Some(&next) = chars.peek() {
                    if next == '\n' {
                        break;
                    }
                    chars.next();
                }
            }
            _ => {
                // An fd number glued to a redirection (`2>err`)
                // is part of the redirection, not an argument;
                // a spaced number (`echo 2 > file`) is one.
                if c.is_ascii_digit() {
                    let mut lookahead = chars.clone();
                    while lookahead.peek().is_some_and(|d| d.is_ascii_digit()) {
                        lookahead.next();
                    }
                    if matches!(lookahead.peek(), Some('<' | '>')) {
                        while chars.peek().is_some_and(|d| d.is_ascii_digit()) {
                            chars.next();
                        }
                        continue;
                    }
                }
                words.push(ShellWord::Word(read_shell_word(&mut chars)?));
            }
        }
    }
    Some(words)
}

/// Consume one redirection operator and its target word,
/// neither of which is a command or an argument. The caller
/// has consumed any fd number or leading `&`; `chars` sits on
/// the `<`/`>` run. A heredoc operator queues its delimiter
/// for the body skip at the line's newline.
fn consume_redirection(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    heredocs: &mut Vec<(String, bool)>,
) -> Option<()> {
    let mut operator = String::new();
    while let Some(&c) = chars.peek() {
        if c == '<' || c == '>' {
            operator.push(c);
            chars.next();
        } else {
            break;
        }
    }
    let mut strip_tabs = false;
    match chars.peek() {
        // `>&1`, `>&-`, `>file` spelled with a clobber `>|`,
        // and `<<-EOF`'s tab strip.
        Some('&' | '|') => {
            chars.next();
        }
        Some('-') if operator == "<<" => {
            strip_tabs = true;
            chars.next();
        }
        _ => {}
    }
    while matches!(chars.peek(), Some(' ' | '\t' | '\r')) {
        chars.next();
    }
    // The target is one word, when one is stated; a separator
    // here is malformed shell, and consuming it would hide
    // the command after it.
    if matches!(
        chars.peek(),
        Some(' ' | '\t' | '\r' | '\n' | ';' | '(' | ')' | '<' | '>' | '&' | '|' | '#') | None
    ) {
        return Some(());
    }
    let target = read_shell_word(chars)?;
    if operator == "<<" && !target.is_empty() {
        heredocs.push((target, strip_tabs));
    }
    Some(())
}

/// Whether a word is a shell environment assignment
/// (`NAME=value`) standing before the invoked program.
fn is_env_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The program name a word invokes: its last path segment,
/// without a Windows `.exe` suffix.
fn program_name(word: &str) -> &str {
    let base = word.rsplit(['/', '\\']).next().unwrap_or(word);
    base.strip_suffix(".exe").unwrap_or(base)
}

/// The simple commands a gate command invokes, each as its
/// argument words with leading environment assignments, shell
/// keywords, and plain wrappers read through, an `env`
/// wrapper kept as a command of its own beside the command it
/// wraps, and a shell `-c` script read as the commands it
/// runs (ADR-325). A mention inside another command's
/// arguments is never an invoked command. A wrapper carrying
/// flags this reader does not model (`command -v cargo`)
/// stays the invoked command itself, so no reading of it
/// earns a gate decision for the words after it.
pub(crate) fn invoked_commands(command: &str, depth: u8) -> Vec<Vec<String>> {
    let Some(words) = shell_words(command) else {
        return Vec::new();
    };
    let mut commands = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let finish = |current: &mut Vec<String>, commands: &mut Vec<Vec<String>>| {
        if current.is_empty() {
            return;
        }
        let mut argv: &[String] = current;
        let mut wrappers: Vec<String> = Vec::new();
        loop {
            while argv.first().is_some_and(|word| is_env_assignment(word)) {
                argv = &argv[1..];
            }
            let Some(first) = argv.first().map(String::as_str) else {
                break;
            };
            match first {
                // Keywords that introduce a command: the
                // command after them is the invoked one.
                "if" | "then" | "else" | "elif" | "while" | "until" | "do" | "!" | "{"
                | "builtin" => {
                    argv = &argv[1..];
                }
                // Headers and closers invoke nothing themselves;
                // the commands they govern are their own simple
                // commands beside them.
                "for" | "select" | "case" | "esac" | "fi" | "done" | "}" => {
                    argv = &[];
                    break;
                }
                "time" => {
                    argv = &argv[1..];
                    if argv.first().is_some_and(|word| word == "-p") {
                        argv = &argv[1..];
                    }
                }
                "command" => {
                    if argv.get(1).is_some_and(|word| word == "-p") {
                        argv = &argv[2..];
                    } else if argv.get(1).is_some_and(|word| word.starts_with('-')) {
                        break;
                    } else {
                        argv = &argv[1..];
                    }
                }
                "exec" => {
                    // `exec -a name cmd`, `exec -c cmd`,
                    // `exec -l cmd`, plain `exec cmd`; any
                    // other flag shape stays unmodelled.
                    match argv.get(1).map(String::as_str) {
                        Some("-a") if argv.len() > 3 => argv = &argv[3..],
                        Some("-c" | "-l") if argv.len() > 2 => argv = &argv[2..],
                        Some(flag) if flag.starts_with('-') => break,
                        _ => argv = &argv[1..],
                    }
                }
                _ if program_name(first) == "env" => {
                    wrappers.push(argv[0].clone());
                    argv = &argv[1..];
                    while argv
                        .first()
                        .is_some_and(|word| word.starts_with('-') || is_env_assignment(word))
                    {
                        argv = &argv[1..];
                    }
                }
                _ => break,
            }
        }
        for wrapper in wrappers {
            commands.push(vec![wrapper]);
        }
        if !argv.is_empty() {
            commands.push(argv.to_vec());
        }
        current.clear();
    };
    for word in words {
        match word {
            ShellWord::Word(word) => current.push(word),
            ShellWord::Separator => finish(&mut current, &mut commands),
        }
    }
    finish(&mut current, &mut commands);
    if depth < 3 {
        let scripts: Vec<String> = commands
            .iter()
            .filter(|argv| GATE_SHELLS.contains(&program_name(&argv[0])))
            .filter_map(|argv| {
                argv.iter()
                    .position(|word| word == "-c")
                    .and_then(|index| argv.get(index + 1))
                    .cloned()
            })
            .collect();
        for script in scripts {
            commands.extend(invoked_commands(&script, depth + 1));
        }
    }
    commands
}

/// Whether the gate command invokes `cargo test` (ADR-325):
/// the cargo program in command position, an optional
/// `+toolchain`, then the `test` subcommand as its own word.
/// `echo cargo test`, `cargo testament`, and `mycargo test`
/// invoke no test gate.
pub(crate) fn command_invokes_cargo_test(command: &str) -> bool {
    invoked_commands(command, 0).iter().any(|argv| {
        program_name(&argv[0]) == "cargo"
            && match argv.get(1).map(String::as_str) {
                Some("test") => true,
                Some(toolchain) if toolchain.starts_with('+') => {
                    argv.get(2).map(String::as_str) == Some("test")
                }
                _ => false,
            }
    })
}

/// Whether the gate command invokes a test gate at all
/// (ADR-325): `cargo test`, the pytest program, or
/// `python -m pytest`, each in command position.
pub(crate) fn command_invokes_test_gate(command: &str) -> bool {
    if command_invokes_cargo_test(command) {
        return true;
    }
    invoked_commands(command, 0).iter().any(|argv| {
        let program = program_name(&argv[0]);
        program == "pytest"
            || ((program == "python"
                || program == "python3"
                || program == "py"
                || program
                    .strip_prefix("python3.")
                    .is_some_and(|minor| minor.chars().all(|c| c.is_ascii_digit())))
                && argv.get(1).map(String::as_str) == Some("-m")
                && argv.get(2).map(String::as_str) == Some("pytest"))
    })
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
    // ADR-168/169: a gate that did not run (tool unresolved,
    // not executable, toolchain/loader absent, sandbox spawn
    // failure, ...) must not pass by baseline signature
    // identity (a baseline captured under the same broken
    // environment recorded exactly this shape before the
    // rule), and the verdict names the fix instead of a bare
    // shell error.
    if let Some(did) = gate_did_not_run(stdout, stderr) {
        return GateJudgement {
            passed: false,
            excluded: Vec::new(),
            note: format!("gate command `{command}` did not run: {}", did.remediation),
        };
    }
    let baseline_names: &[String] = baseline.map(|b| b.failing_tests.as_slice()).unwrap_or(&[]);
    if command_invokes_cargo_test(command)
        && (!known_failing_tests.is_empty() || !baseline_names.is_empty())
    {
        let failing = failing_test_names(stdout, stderr);
        // ADR-158: a baseline name with a captured fingerprint
        // covers only the identical failure. A changed
        // assertion/values under the same name is a new
        // failure the change owns, not a pre-existing one.
        // Operator-declared names stay name-only (the operator
        // declared the test itself, not one failure shape).
        let current_fingerprints = baseline
            .filter(|b| !b.failing_test_fingerprints.is_empty())
            .map(|_| failing_test_fingerprints(stdout, stderr));
        let covered = |name: &str| {
            if known_failing_tests
                .iter()
                .any(|k| known_failing_covers(k, name))
            {
                return true;
            }
            baseline_names.iter().any(|k| {
                if !known_failing_covers(k, name) {
                    return false;
                }
                match baseline.and_then(|b| b.failing_test_fingerprints.get(k)) {
                    None => true,
                    Some(expected) => current_fingerprints
                        .as_ref()
                        .and_then(|prints| prints.get(name))
                        .is_some_and(|actual| actual == expected),
                }
            })
        };
        if !failing.is_empty() && failing.iter().all(|name| covered(name)) {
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
    let mut failing_fingerprints: BTreeMap<String, String> = BTreeMap::new();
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
                // ADR-168/169: a gate that did not run is not
                // a pre-existing failure. Recording its error
                // core as the baseline signature would let
                // every later gate pass by identity without
                // ever compiling.
                if let Some(did) = gate_did_not_run(&outcome.stdout, &outcome.stderr) {
                    notes.push(format!(
                        "`{command}` did not run during baseline capture: {}; its failures are not excluded and the gate will fail until this is fixed",
                        did.remediation
                    ));
                    continue;
                }
                if is_test {
                    failing_tests = failing_test_names(&outcome.stdout, &outcome.stderr);
                    failing_fingerprints =
                        failing_test_fingerprints(&outcome.stdout, &outcome.stderr);
                    failing_fingerprints.retain(|name, _| failing_tests.contains(name));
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
        failing_test_fingerprints: failing_fingerprints,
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
                // (stated) blind spot. ADR-214: stream the
                // prefix instead of slurping a huge manifest
                // whole just to hash its head.
                let (len, hashed) = {
                    use std::io::Read as _;
                    let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    let mut prefix = Vec::new();
                    if let Ok(file) = std::fs::File::open(&path) {
                        let _ = file.take(8 * 1024 * 1024).read_to_end(&mut prefix);
                    }
                    (len, prefix)
                };
                manifests.push(format!("manifest {rel} {} {}", len, sha256_hex(&hashed)));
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
    // ADR-211: bounded regular-file read; a refused cache is a
    // stated recapture reason, never followed outside.
    let text = match read_registry_file(root, &path, RUN_RECORD_MAX_BYTES, "baseline cache") {
        Ok(text) => text,
        Err(RegistryReadError::Missing) => return Err("no cached baseline".to_string()),
        Err(RegistryReadError::Refused(reason)) => {
            return Err(format!("cached baseline is unreadable ({reason})"))
        }
    };
    let mut cached: GateBaseline =
        serde_json::from_str(&text).map_err(|e| format!("cached baseline is unreadable ({e})"))?;
    // ADR-256: the fingerprint map last-wins a repeated test
    // name, swapping the fingerprint exclusion is judged
    // against; an ambiguous cache is a recapture, not a reuse.
    if crate::envelope::has_duplicate_keys(&text) {
        return Err("cached baseline is unreadable (duplicate object keys)".to_string());
    }
    if cached.fingerprint != fingerprint {
        return Err(
            "cached baseline fingerprint changed (dependency, gate-config, or test-file-list change)"
                .to_string(),
        );
    }
    if cached.commands != commands {
        return Err("cached baseline was captured for different gate commands".to_string());
    }
    // ADR-303: the cache file holds only a captured baseline;
    // any other source (or an incoherent exclusion shape) is a
    // recapture reason, never a reuse grant.
    if cached.source != BaselineSource::Captured {
        return Err(format!(
            "cached baseline source is `{}`, not `captured`; recapturing",
            cached.source.as_str()
        ));
    }
    validate_gate_baseline_shape(&cached)
        .map_err(|e| format!("cached baseline is unreadable ({e})"))?;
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
    // ADR-303: only a coherent captured baseline is ever
    // persisted; anything else costs a recapture, never a
    // stored exclusion grant.
    if baseline.source != BaselineSource::Captured
        || validate_gate_baseline_shape(baseline).is_err()
    {
        return;
    }
    // ADR-211: never write through a symlinked registry or a
    // symlinked cache file (the old plain write truncated the
    // symlink target outside the workspace). Best-effort as
    // before: refusal costs a recapture, never correctness.
    if refuse_symlinked_registry_dirs(root, None).is_err() {
        return;
    }
    let path = baseline_cache_path(root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if refuse_symlinked_registry_dirs(root, None).is_err() {
        return;
    }
    match std::fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => return,
        _ => {}
    }
    if let Ok(text) = serde_json::to_string_pretty(baseline) {
        if text.len() as u64 <= RUN_RECORD_MAX_BYTES {
            let _ = va_core::runtime::AtomicStateSync::write_atomic(&path, text.as_bytes());
        }
    }
}

/// Gate package scope (ADR-154): which cargo workspace
/// members the canonical gate may skip while untouched, and
/// when it must expand back to the whole workspace.
///
/// The measured loss: on a fresh workspace the cold baseline
/// and gate compile every member, including a GUI member and
/// its whole dependency graph, before any patch exists — the
/// segment deadline dies on compilation unrelated to the task.
/// Two stated sources may narrow the scope, never a heuristic:
/// the workspace's own `default-members` (cargo already
/// applies it to the bare canonical commands) and the
/// operator's `limits.gate_exclude_packages`. Exclusion is
/// scope, not silence: a touched file inside an excluded
/// member, any Cargo manifest, or an unmappable `.rs` file
/// expands the gate to `--workspace` (every member), and the
/// baseline — captured scoped — then carries no signature
/// exclusion to the expanded commands (exact-command matching;
/// named tests proven failing pre-patch stay excluded), so
/// evidence stays fail-closed. Anything unparseable or
/// inconsistent drops the narrowing and, when cargo would
/// otherwise apply `default-members` the harness cannot map,
/// forces the explicit full-workspace commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateScope {
    /// Excluded member package names, sorted.
    excluded: Vec<String>,
    /// Every member as (package name, workspace-relative dir
    /// with forward slashes; `"."` for a root package).
    members: Vec<(String, String)>,
    /// The operator config contributed an exclusion, so the
    /// base commands must spell `--workspace --exclude ...`
    /// (bare commands would not apply the config, and plain
    /// `--workspace` would re-include default-excluded
    /// members).
    config_applied: bool,
    /// Parse uncertainty while cargo might narrow on its own:
    /// base commands are the explicit full workspace.
    force_full: bool,
    /// One stated sentence for the baseline detail; empty when
    /// the gate is the plain full workspace and nothing was
    /// configured.
    pub note: String,
}

impl GateScope {
    fn plain(note: String, force_full: bool) -> Self {
        Self {
            excluded: Vec::new(),
            members: Vec::new(),
            config_applied: false,
            force_full,
            note,
        }
    }

    /// Whether any member is excluded from the base gate.
    pub fn excludes_anything(&self) -> bool {
        !self.excluded.is_empty()
    }

    fn scoped_command(&self, command: &str, full: bool) -> String {
        let is_check = command == "cargo check --all-targets";
        let is_test = command == "cargo test";
        if !is_check && !is_test {
            return command.to_string();
        }
        if full || self.force_full {
            return format!("{command} --workspace");
        }
        if self.config_applied {
            let excludes = self
                .excluded
                .iter()
                .map(|name| format!(" --exclude {name}"))
                .collect::<String>();
            return format!("{command} --workspace{excludes}");
        }
        // Default-members narrowing only: cargo applies it to
        // the bare command itself.
        command.to_string()
    }

    /// The base canonical gate commands: scoped to the
    /// non-excluded members. Baseline capture and the
    /// pre-patch prompt use these.
    pub fn base_commands(&self, check: &str, test: Option<&str>) -> Vec<String> {
        let mut commands = vec![self.scoped_command(check, false)];
        if let Some(test) = test {
            commands.push(self.scoped_command(test, false));
        }
        commands
    }

    /// Whether the touched paths force the whole workspace
    /// back into the gate (ADR-154 expansion rule).
    pub fn expanded_for_touched(&self, touched: &[PathBuf]) -> bool {
        if self.excluded.is_empty() {
            return false;
        }
        touched.iter().any(|path| {
            let rel = path.to_string_lossy().replace('\\', "/");
            let rel = rel.strip_prefix("./").unwrap_or(&rel);
            let name = rel.rsplit('/').next().unwrap_or(rel);
            // Manifests and build config shape every member's
            // compilation, excluded ones included.
            if name == "Cargo.toml"
                || name == "Cargo.lock"
                || name == "rust-toolchain.toml"
                || name == "rust-toolchain"
                || (rel.contains(".cargo/") && (name == "config.toml" || name == "config"))
            {
                return true;
            }
            // Owning member = longest matching dir prefix; a
            // root package (".") owns everything not claimed
            // by a nested member.
            let owner = self
                .members
                .iter()
                .filter(|(_, dir)| dir == "." || rel == dir || rel.starts_with(&format!("{dir}/")))
                .max_by_key(|(_, dir)| dir.len());
            match owner {
                Some((member, _)) => self.excluded.iter().any(|e| e == member),
                // Unmappable source could belong to an excluded
                // member the parse missed; docs and data files
                // cannot break its compilation.
                None => name.ends_with(".rs"),
            }
        })
    }

    /// The gate commands for a tree whose touched paths are
    /// known: base scope, or the full workspace when the
    /// expansion rule fires.
    pub fn commands_for_touched(
        &self,
        check: &str,
        test: Option<&str>,
        touched: &[PathBuf],
    ) -> Vec<String> {
        let full = self.expanded_for_touched(touched);
        let mut commands = vec![self.scoped_command(check, full)];
        if let Some(test) = test {
            commands.push(self.scoped_command(test, full));
        }
        commands
    }

    /// Every command string that counts as the terminal gate
    /// (base scope and expanded full workspace), so evidence
    /// recorded under either shape is recognised; the Done
    /// backstop separately refuses scoped evidence when the
    /// touched tree required the full workspace.
    pub fn terminal_variants(&self, check: &str, test: Option<&str>) -> Vec<String> {
        let terminal = test.unwrap_or(check);
        let mut variants = vec![
            self.scoped_command(terminal, false),
            self.scoped_command(terminal, true),
        ];
        variants.sort();
        variants.dedup();
        variants
    }

    /// Denial for a Boss-declared success check that re-expands
    /// the gate to the full workspace while the touched tree
    /// does not require it (ADR-154, dogfood-measured: the
    /// Boss declared `cargo check --all-targets --workspace`
    /// for a va-core patch and the cold desktop compile ate
    /// the deadline the scope had just saved). The terminal
    /// gate expands on its own when an excluded package is
    /// touched, so the declared check never needs the wider
    /// shape; the denial names the exact scoped command.
    pub fn declared_success_denial(
        &self,
        success: &str,
        check: &str,
        test: Option<&str>,
        touched: &[PathBuf],
    ) -> Option<String> {
        if !self.excludes_anything() {
            return None;
        }
        let required = self.commands_for_touched(check, test, touched);
        if required.iter().any(|cmd| cmd == success) {
            return None;
        }
        let full = [
            Some(self.scoped_command(check, true)),
            test.map(|t| self.scoped_command(t, true)),
        ];
        if !full.iter().flatten().any(|cmd| cmd == success) {
            return None;
        }
        Some(format!(
            "spec.success `{success}` expands the gate to the full workspace, but the gate scope excludes {} while untouched (ADR-154); declare the canonical scoped check `{}` or null — touching an excluded package expands the terminal gate automatically",
            self.excluded
                .iter()
                .map(|n| format!("`{n}`"))
                .collect::<Vec<_>>()
                .join(", "),
            required.first().map(String::as_str).unwrap_or(check)
        ))
    }
}

/// Quoted strings inside a TOML value fragment (basic and
/// literal strings; escapes only need to not end the string
/// early for the manifest shapes read here).
fn toml_quoted_strings(fragment: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = fragment.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' || c == '\'' {
            let mut value = String::new();
            let mut escaped = false;
            for inner in chars.by_ref() {
                if escaped {
                    value.push(inner);
                    escaped = false;
                } else if inner == '\\' && c == '"' {
                    escaped = true;
                } else if inner == c {
                    break;
                } else {
                    value.push(inner);
                }
            }
            out.push(value);
        }
    }
    out
}

/// The raw value text of `key` inside `[section]`, joining
/// continuation lines until brackets balance. `None` when the
/// section or key is absent. Deliberately a manifest-shape
/// reader, not a TOML parser: anything it cannot read makes
/// the caller fail closed to the full gate.
/// The section name of a TOML header line, tolerating inner
/// whitespace and a trailing comment (`[ workspace ] # x`).
/// Array-of-tables headers (`[[bin]]`) return their name too;
/// they simply never match the sections read here.
fn toml_section_header(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let inner = trimmed.strip_prefix('[')?;
    let end = inner.find(']')?;
    let name = inner[..end].trim().trim_start_matches('[').trim();
    if name.is_empty() {
        return None;
    }
    Some(name.to_string())
}

fn toml_section_value(text: &str, section: &str, key: &str) -> Option<String> {
    let mut in_section = false;
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_section = toml_section_header(trimmed).as_deref() == Some(section);
            continue;
        }
        if !in_section {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix(key) else {
            continue;
        };
        let Some(value) = rest.trim_start().strip_prefix('=') else {
            continue;
        };
        let mut value = value.trim().to_string();
        while value.matches('[').count() > value.matches(']').count() {
            match lines.next() {
                Some(next) => {
                    value.push('\n');
                    value.push_str(next.trim());
                }
                None => break,
            }
        }
        return Some(value);
    }
    None
}

fn toml_section_array(text: &str, section: &str, key: &str) -> Option<Vec<String>> {
    let value = toml_section_value(text, section, key)?;
    let value = value.trim();
    if !value.starts_with('[') {
        return None;
    }
    Some(toml_quoted_strings(value))
}

fn normalize_member_dir(dir: &str) -> String {
    let dir = dir.trim().trim_end_matches('/');
    let dir = dir.strip_prefix("./").unwrap_or(dir);
    if dir.is_empty() {
        ".".to_string()
    } else {
        dir.replace('\\', "/")
    }
}

/// Resolve the gate scope for one workspace root from its
/// manifest and the operator's configured exclusions.
/// Fail-closed throughout: uncertainty means the full gate,
/// stated in `note` whenever anything was configured or
/// cargo might narrow on its own.
pub fn resolve_gate_scope(root: &Path, config_excludes: &[String]) -> GateScope {
    let configured = !config_excludes.is_empty();
    let Ok(manifest) =
        va_core::router::read_workspace_text(root, std::path::Path::new("Cargo.toml"), 1024 * 1024)
    else {
        let note = if configured {
            "gate_exclude_packages ignored: no readable Cargo.toml at the workspace root, so the gate runs unscoped".to_string()
        } else {
            String::new()
        };
        return GateScope::plain(note, false);
    };
    let mentions_default_members = manifest.contains("default-members");
    let uncertain = |why: &str| {
        GateScope::plain(
            format!(
                "gate scope unresolved ({why}); the gate runs on the full workspace{}",
                if configured {
                    " and gate_exclude_packages is ignored"
                } else {
                    ""
                }
            ),
            // Bare commands would let cargo apply a
            // default-members narrowing the harness cannot
            // map to touched files; spell the full workspace.
            mentions_default_members || configured,
        )
    };
    let has_workspace = manifest
        .lines()
        .any(|line| toml_section_header(line).as_deref() == Some("workspace"));
    let root_package = toml_section_value(&manifest, "package", "name")
        .and_then(|value| toml_quoted_strings(&value).into_iter().next());
    if !has_workspace && mentions_default_members {
        // Cargo would apply a narrowing (dotted key, inline
        // table, shape this reader cannot map) that the gate
        // could not expand on touch: spell the full workspace.
        return uncertain("default-members is present without a readable [workspace] section");
    }
    if !has_workspace {
        // Single package: nothing to scope. Excluding the only
        // package would leave no gate at all.
        let note = if configured {
            "gate_exclude_packages ignored: this is a single-package workspace, so the gate runs unscoped".to_string()
        } else {
            String::new()
        };
        return GateScope::plain(note, false);
    }
    let Some(member_entries) = toml_section_array(&manifest, "workspace", "members") else {
        return uncertain("workspace members are not a readable array");
    };
    let workspace_exclude =
        toml_section_array(&manifest, "workspace", "exclude").unwrap_or_default();
    let mut member_dirs: Vec<String> = Vec::new();
    for entry in &member_entries {
        if let Some(prefix) = entry.strip_suffix("/*") {
            if prefix.contains('*') {
                return uncertain("unsupported workspace member glob");
            }
            let prefix = normalize_member_dir(prefix);
            // ADR-214: a member glob escaping the workspace
            // must not list outside directories as members.
            if prefix.split('/').any(|part| part == "..") || prefix.starts_with('/') {
                return uncertain("workspace member glob escapes the workspace");
            }
            let base = if prefix == "." {
                root.to_path_buf()
            } else {
                root.join(&prefix)
            };
            let Ok(entries) = std::fs::read_dir(&base) else {
                return uncertain("workspace member glob directory is unreadable");
            };
            let mut expanded: Vec<String> = entries
                .flatten()
                .filter(|e| e.path().join("Cargo.toml").is_file())
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    let dir = if prefix == "." {
                        name
                    } else {
                        format!("{prefix}/{name}")
                    };
                    let excluded = workspace_exclude.iter().any(|x| {
                        let x = normalize_member_dir(x);
                        dir == x || dir.starts_with(&format!("{x}/"))
                    });
                    (!excluded).then_some(dir)
                })
                .collect();
            expanded.sort();
            member_dirs.extend(expanded);
        } else if entry.contains('*') {
            return uncertain("unsupported workspace member glob");
        } else {
            member_dirs.push(normalize_member_dir(entry));
        }
    }
    if root_package.is_some() && !member_dirs.iter().any(|d| d == ".") {
        member_dirs.push(".".to_string());
    }
    member_dirs.sort();
    member_dirs.dedup();
    if member_dirs.is_empty() {
        return uncertain("workspace has no readable members");
    }
    let mut members: Vec<(String, String)> = Vec::new();
    for dir in &member_dirs {
        let name = if dir == "." {
            root_package.clone()
        } else {
            va_core::router::read_workspace_text(
                root,
                &std::path::Path::new(dir).join("Cargo.toml"),
                1024 * 1024,
            )
            .ok()
            .and_then(|text| toml_section_value(&text, "package", "name"))
            .and_then(|value| toml_quoted_strings(&value).into_iter().next())
        };
        let Some(name) = name.filter(|n| !n.is_empty()) else {
            return uncertain("a workspace member manifest has no readable package name");
        };
        if members.iter().any(|(existing, _)| existing == &name) {
            return uncertain("duplicate workspace member package name");
        }
        members.push((name, dir.clone()));
    }
    // Default-members narrowing: members cargo itself would
    // skip for the bare canonical commands.
    let mut excluded: Vec<String> = Vec::new();
    let mut sources: Vec<String> = Vec::new();
    if let Some(defaults) = toml_section_array(&manifest, "workspace", "default-members") {
        let default_dirs: Vec<String> = defaults.iter().map(|d| normalize_member_dir(d)).collect();
        if default_dirs.is_empty()
            || default_dirs
                .iter()
                .any(|d| !member_dirs.iter().any(|m| m == d))
        {
            return uncertain("default-members does not name workspace members");
        }
        for (name, dir) in &members {
            if !default_dirs.iter().any(|d| d == dir) {
                excluded.push(name.clone());
            }
        }
        if !excluded.is_empty() {
            sources.push("workspace default-members".to_string());
        }
    } else if mentions_default_members {
        return uncertain("default-members is not a readable array");
    }
    // Operator-configured narrowing, validated against the
    // actual members: a typo drops the config exclusion
    // entirely (fuller gate), never a silent partial scope.
    let mut config_applied = false;
    let mut config_note = String::new();
    if configured {
        let unknown: Vec<&String> = config_excludes
            .iter()
            .filter(|name| !members.iter().any(|(member, _)| member == *name))
            .collect();
        if !unknown.is_empty() {
            config_note = format!(
                "gate_exclude_packages ignored: {} is not a workspace member",
                unknown
                    .iter()
                    .map(|n| format!("`{n}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        } else {
            let mut union = excluded.clone();
            for name in config_excludes {
                if !union.iter().any(|e| e == name) {
                    union.push(name.clone());
                }
            }
            if union.len() >= members.len() {
                config_note =
                    "gate_exclude_packages ignored: it would exclude every workspace member and leave no gate"
                        .to_string();
            } else {
                excluded = union;
                config_applied = true;
                sources.push("limits.gate_exclude_packages".to_string());
            }
        }
    }
    excluded.sort();
    excluded.dedup();
    if excluded.len() >= members.len() {
        return uncertain("the gate scope would exclude every workspace member");
    }
    let mut note = String::new();
    if !excluded.is_empty() {
        note = format!(
            "gate scope excludes {} ({}); a patch touching an excluded package or any Cargo manifest expands the terminal gate to the full workspace, and baseline signature exclusions do not carry to the expanded commands",
            excluded
                .iter()
                .map(|n| format!("`{n}`"))
                .collect::<Vec<_>>()
                .join(", "),
            sources.join(" + ")
        );
    }
    if !config_note.is_empty() {
        if !note.is_empty() {
            note.push_str("; ");
        }
        note.push_str(&config_note);
    }
    GateScope {
        excluded,
        members,
        config_applied,
        force_full: false,
        note,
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
            failing_test_fingerprints: Default::default(),
            check_signature: None,
            test_signature: None,
            duration_ms: 10,
            fingerprint: "a".repeat(64),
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

    fn panic_output(name: &str, line: u32, left: i64, right: i64) -> String {
        format!(
            "test {name} ... FAILED\n\nfailures:\n\n---- {name} stdout ----\n\nthread '{name}' panicked at src/lib.rs:{line}:9:\nassertion `left == right` failed\n  left: {left}\n right: {right}\nnote: run with `RUST_BACKTRACE=1` environment variable to display a backtrace\n\n\nfailures:\n    {name}\n"
        )
    }

    #[test]
    fn judge_baseline_exclusion_requires_identical_failure_fingerprint() {
        // Wave-73 eval shape: baseline test still failing after
        // the patch, but with different assertion values, read
        // as pre-existing by name and certified Done.
        let baseline_out = panic_output("tests::inclusive", 21, 6, 10);
        let mut baseline = baseline_with(&["tests::inclusive"]);
        baseline.failing_test_fingerprints = failing_test_fingerprints(&baseline_out, "");
        assert_eq!(baseline.failing_test_fingerprints.len(), 1);

        // Identical failure (line shifted) still excluded.
        let same = judge_gate(
            "cargo test",
            false,
            &panic_output("tests::inclusive", 23, 6, 10),
            "",
            &[],
            Some(&baseline),
        );
        assert!(same.passed, "{same:?}");

        // Same name, changed values: a new failure, gate fails.
        let changed = judge_gate(
            "cargo test",
            false,
            &panic_output("tests::inclusive", 23, 0, -10),
            "",
            &[],
            Some(&baseline),
        );
        assert!(!changed.passed, "{changed:?}");
        assert!(changed.excluded.is_empty());

        // Operator-declared names stay name-only.
        let declared = judge_gate(
            "cargo test",
            false,
            &panic_output("tests::inclusive", 23, 0, -10),
            "",
            &["inclusive".to_string()],
            Some(&baseline),
        );
        assert!(declared.passed, "{declared:?}");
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
    fn judge_baseline_exclusion_binds_the_invoked_test_command() {
        // ADR-325: the exclusion reads the invoked command, not
        // a substring. A command that merely mentions cargo test
        // (echo, grep, a lookalike binary or subcommand) never
        // earns the baseline pass, however its output reads.
        let baseline = baseline_with(&["a::tests::old_one"]);
        let output = cargo_test_output(&["a::tests::old_one"]);
        for command in [
            "echo cargo test",
            "grep -rn \"cargo test\" src",
            "cargo check && echo cargo test",
            "cargo testament",
            "cargo test-foo",
            "mycargo test",
            "cargo-test",
            "pytest -q",
            // A redirection target is a file, never a command:
            // the words after it are the first command's
            // arguments, however they spell a test gate.
            "echo hi > cargo test",
            "echo hi >out.txt cargo test",
            "command -v cargo test",
        ] {
            let judged = judge_gate(command, false, &output, "", &[], Some(&baseline));
            assert!(
                !judged.passed,
                "mention must not earn the exclusion: {command}"
            );
            assert!(judged.excluded.is_empty(), "{command}");
        }
        // Honest invocations keep the exclusion in every
        // spelling a shell would run the same way.
        for command in [
            "cargo test",
            "cargo  test --workspace",
            "cargo +nightly test",
            "RUSTFLAGS=-Awarnings cargo test",
            "env RUSTFLAGS=-Awarnings cargo test",
            "cargo check --all-targets && cargo test",
            "sh -c 'cargo test --workspace'",
            "\"cargo\" test",
            "./tools/cargo test",
            "if cargo test; then echo ok; fi",
            "cargo test > out.txt 2> err.log",
            ">out.txt cargo test",
            "time cargo test",
            "command cargo test",
            "{ cargo test; }",
            "! cargo test",
        ] {
            let judged = judge_gate(command, false, &output, "", &[], Some(&baseline));
            assert!(judged.passed, "honest invocation must exclude: {command}");
            assert_eq!(judged.excluded.len(), 1, "{command}");
        }
        // The test-gate reading the planner clears its excluded
        // record on binds the invoked command the same way,
        // pytest included.
        for command in [
            "cargo test",
            "cargo +nightly test --workspace",
            "pytest -q",
            "python -m pytest -q",
            "python3 -m pytest",
            "./venv/bin/pytest -q",
            "sh -c 'pytest -q'",
        ] {
            assert!(
                command_invokes_test_gate(command),
                "honest test gate: {command}"
            );
        }
        for command in [
            "echo pytest",
            "grep -rn pytest tests",
            "notpytest -q",
            "pytest-cov -q",
            "python -m pytester",
            "cargo check --all-targets",
            "echo cargo test",
        ] {
            assert!(
                !command_invokes_test_gate(command),
                "mention is not a test gate: {command}"
            );
        }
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
    fn unresolvable_gate_tool_never_excludes_and_names_the_fix() {
        // ADR-168, wave-81 shape: driver PATH lacked cargo, the
        // baseline saw `cargo: not found`. That must record no
        // signature, exclude nothing, and a later identical
        // gate failure must fail with the remediation, never
        // pass by signature identity.
        for stderr in [
            "sh: 1: cargo: not found\n",
            "bash: cargo: command not found\n",
            "zsh: command not found: cargo\n",
            "cargo: command not found\n",
            "'cargo' is not recognized as an internal or external command,\n",
        ] {
            assert_eq!(
                command_not_found_tool("", stderr).as_deref(),
                Some("cargo"),
                "{stderr}"
            );
        }
        // Real failure text containing "not found" never matches.
        for stderr in [
            "error[E0599]: no method named `factory` found\n",
            "assertion failed: value not found in map\n",
            "test m::tests::x ... FAILED\n",
        ] {
            assert_eq!(command_not_found_tool("", stderr), None, "{stderr}");
        }

        let commands = vec![
            "cargo check --all-targets".to_string(),
            "cargo test".to_string(),
        ];
        let captured = capture_baseline(&commands, "fp".to_string(), |_command| {
            Ok(BaselineCommandOutcome {
                success: false,
                stdout: String::new(),
                stderr: "sh: 1: cargo: not found\n".to_string(),
                timed_out: false,
                duration_ms: 3,
            })
        });
        assert!(captured.check_signature.is_none());
        assert!(captured.test_signature.is_none());
        assert!(!captured.excludes_anything());
        assert!(
            captured
                .detail
                .contains("did not run during baseline capture"),
            "{}",
            captured.detail
        );
        assert!(
            captured.detail.contains("$HOME/.cargo/bin"),
            "{}",
            captured.detail
        );

        // Even a pre-ADR-168 baseline whose signature IS the
        // not-found core cannot pass the gate.
        let mut legacy = captured.clone();
        legacy.check_signature = Some(failure_core("sh: 1: cargo: not found"));
        let judgement = judge_gate(
            "cargo check --all-targets",
            false,
            "",
            "sh: 1: cargo: not found\n",
            &[],
            Some(&legacy),
        );
        assert!(!judgement.passed);
        assert!(judgement.note.contains("did not run"), "{}", judgement.note);
        assert!(judgement.note.contains("restart"), "{}", judgement.note);
    }

    #[test]
    fn did_not_run_shapes_never_exclude_and_name_the_fix() {
        // ADR-169: every measured environment-failure shape
        // beyond ADR-168's command-not-found. Strings are the
        // exact stderr measured on this host (dash/bash/zsh,
        // env, loader, rustup, bwrap, cargo) except the two
        // labelled string-shape-only (go absent here, Windows
        // cmd). Each must classify, record no baseline
        // signature, exclude nothing, and fail judging even
        // against a legacy baseline whose signature IS this
        // shape's failure core.
        let shapes: &[(&str, DidNotRunKind, Option<&str>)] = &[
            (
                "sh: 1: cargo: Permission denied\n",
                DidNotRunKind::PermissionDenied,
                Some("cargo"),
            ),
            (
                "bash: line 1: /home/op/.cargo/bin/cargo: Permission denied\n",
                DidNotRunKind::PermissionDenied,
                Some("cargo"),
            ),
            (
                "zsh:1: permission denied: cargo\n",
                DidNotRunKind::PermissionDenied,
                Some("cargo"),
            ),
            // String-shape only (Windows cmd, not measurable here).
            (
                "Access is denied.\n",
                DidNotRunKind::PermissionDenied,
                None,
            ),
            (
                "bash: line 1: /usr/local/bin/cc: cannot execute binary file: Exec format error\n",
                DidNotRunKind::ExecFormat,
                Some("cc"),
            ),
            (
                "bash: line 1: /home/op/go/bin/go: cannot execute: required file not found\n",
                DidNotRunKind::NotFound,
                Some("go"),
            ),
            (
                "zsh:1: /home/op/go/bin/go: bad interpreter: /nonexistent/interp: no such file or directory\n",
                DidNotRunKind::NotFound,
                Some("go"),
            ),
            (
                "/usr/bin/env: 'python': No such file or directory\n",
                DidNotRunKind::NotFound,
                Some("python"),
            ),
            (
                "cmake: error while loading shared libraries: libf.so: cannot open shared object file: No such file or directory\n",
                DidNotRunKind::LoaderMissing,
                Some("cmake"),
            ),
            (
                "error: toolchain 'stable-x86_64-unknown-linux-gnu' is not installed\n",
                DidNotRunKind::ToolchainMissing,
                Some("cargo"),
            ),
            (
                "error: rustup could not choose a version of cargo to run, because one wasn't specified explicitly, and no default is configured.\n",
                DidNotRunKind::ToolchainMissing,
                Some("cargo"),
            ),
            // String-shape only (go not installed on the measuring host).
            (
                "go: cannot find GOROOT directory: /usr/local/go\n",
                DidNotRunKind::ToolchainMissing,
                Some("go"),
            ),
            (
                "bwrap: Can't chdir to /gone/workspace: No such file or directory\n",
                DidNotRunKind::SandboxSpawn,
                None,
            ),
            (
                "bwrap: Creating new namespace failed: Operation not permitted\n",
                DidNotRunKind::SandboxSpawn,
                None,
            ),
            (
                "error: failed to create directory `/home/op/ws/target/debug`\n",
                DidNotRunKind::BuildDirUnwritable,
                Some("cargo"),
            ),
        ];
        let commands = vec![
            "cargo check --all-targets".to_string(),
            "cargo test".to_string(),
        ];
        for (stderr, kind, tool) in shapes {
            let did = gate_did_not_run("", stderr)
                .unwrap_or_else(|| panic!("shape must classify did-not-run: {stderr}"));
            assert_eq!(did.kind, *kind, "{stderr}");
            assert_eq!(did.tool.as_deref(), *tool, "{stderr}");
            assert!(!did.remediation.is_empty(), "{stderr}");

            let captured = capture_baseline(&commands, "fp".to_string(), |_command| {
                Ok(BaselineCommandOutcome {
                    success: false,
                    stdout: String::new(),
                    stderr: stderr.to_string(),
                    timed_out: false,
                    duration_ms: 3,
                })
            });
            assert!(captured.check_signature.is_none(), "{stderr}");
            assert!(captured.test_signature.is_none(), "{stderr}");
            assert!(!captured.excludes_anything(), "{stderr}");
            assert!(
                captured
                    .detail
                    .contains("did not run during baseline capture"),
                "{stderr}: {}",
                captured.detail
            );

            // Legacy baseline recorded under the broken
            // environment: identity must never pass.
            let mut legacy = captured.clone();
            legacy.check_signature = Some(failure_core(stderr));
            let judgement = judge_gate(
                "cargo check --all-targets",
                false,
                "",
                stderr,
                &[],
                Some(&legacy),
            );
            assert!(!judgement.passed, "{stderr}");
            assert!(judgement.excluded.is_empty(), "{stderr}");
            assert!(
                judgement.note.contains("did not run"),
                "{stderr}: {}",
                judgement.note
            );
        }
    }

    #[test]
    fn real_failure_text_never_classifies_did_not_run() {
        // ADR-169 narrowness: compiler/test text containing
        // the same words keeps its baseline treatment. A
        // panic asserting an io error, cargo reporting a
        // source-file permission problem mid-build, and a
        // test printing a bwrap-shaped line are real failures
        // the change owns, not environment failures.
        for stderr in [
            "error[E0599]: no method named `factory` found\n",
            "assertion failed: value not found in map\n",
            "thread 'tests::io' panicked at src/lib.rs:9:5:\nPermission denied (os error 13)\n",
            "test m::tests::x ... FAILED\n",
            "error: could not compile `ws` (lib) due to 1 previous error\n",
            "warning: unused variable: `permission_denied`\n",
            "bwrap: all good, namespace created\n",
            "error: failed to run custom build command for `ws v0.1.0`\n",
        ] {
            assert_eq!(gate_did_not_run("", stderr), None, "{stderr}");
        }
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

        let miss = load_baseline_cache(&root, &"a".repeat(64), &commands).unwrap_err();
        assert!(miss.contains("no cached baseline"), "{miss}");

        let mut captured = baseline_with(&["m::tests::pre_existing"]);
        captured.fingerprint = "a".repeat(64);
        captured.duration_ms = 1234;
        store_baseline_cache(&root, &captured);
        let reused = load_baseline_cache(&root, &"a".repeat(64), &commands).unwrap();
        assert_eq!(reused.source, BaselineSource::Cache);
        assert_eq!(reused.failing_tests, captured.failing_tests);
        assert_eq!(reused.duration_ms, 0, "reuse costs no gate run");
        assert!(reused.detail.contains("1234 ms"), "{}", reused.detail);

        let stale = load_baseline_cache(&root, "other-fp", &commands).unwrap_err();
        assert!(stale.contains("fingerprint changed"), "{stale}");
        let _ = std::fs::remove_dir_all(&root);
    }

    fn scope_workspace(tag: &str, root_manifest: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("va-gate-scope-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (dir, name) in [("crates/core", "core"), ("crates/gui", "gui")] {
            std::fs::create_dir_all(root.join(dir).join("src")).unwrap();
            std::fs::write(
                root.join(dir).join("Cargo.toml"),
                format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n"),
            )
            .unwrap();
        }
        std::fs::write(root.join("Cargo.toml"), root_manifest).unwrap();
        root
    }

    #[test]
    fn gate_scope_default_members_scopes_base_and_expands_on_touch() {
        let root = scope_workspace(
            "default",
            "[workspace]\nmembers = [\"crates/core\", \"crates/gui\"]\ndefault-members = [\"crates/core\"]\n",
        );
        let scope = resolve_gate_scope(&root, &[]);
        assert!(scope.excludes_anything());
        assert!(scope.note.contains("`gui`"), "{}", scope.note);
        // Bare commands: cargo applies default-members itself.
        assert_eq!(
            scope.base_commands("cargo check --all-targets", Some("cargo test")),
            vec!["cargo check --all-targets", "cargo test"]
        );
        let untouched = vec![PathBuf::from("crates/core/src/lib.rs")];
        assert!(!scope.expanded_for_touched(&untouched));
        for touched in [
            vec![PathBuf::from("crates/gui/src/main.rs")],
            vec![PathBuf::from("crates/core/Cargo.toml")],
            vec![PathBuf::from("Cargo.lock")],
            vec![PathBuf::from("stray.rs")],
        ] {
            assert!(scope.expanded_for_touched(&touched), "{touched:?}");
            assert_eq!(
                scope.commands_for_touched(
                    "cargo check --all-targets",
                    Some("cargo test"),
                    &touched
                ),
                vec![
                    "cargo check --all-targets --workspace",
                    "cargo test --workspace"
                ]
            );
        }
        // A doc outside every member does not expand the gate.
        assert!(!scope.expanded_for_touched(&[PathBuf::from("README.md")]));
        assert_eq!(
            scope.terminal_variants("cargo check --all-targets", Some("cargo test")),
            vec!["cargo test", "cargo test --workspace"]
        );
        // A Boss-declared full-workspace success check is
        // denied while untouched, naming the scoped command;
        // once the excluded member is touched it is required.
        let denial = scope
            .declared_success_denial(
                "cargo check --all-targets --workspace",
                "cargo check --all-targets",
                Some("cargo test"),
                &untouched,
            )
            .expect("full-workspace declared check must be denied");
        assert!(denial.contains("`gui`"), "{denial}");
        assert!(denial.contains("`cargo check --all-targets`"), "{denial}");
        assert!(scope
            .declared_success_denial(
                "cargo check --all-targets --workspace",
                "cargo check --all-targets",
                Some("cargo test"),
                &[PathBuf::from("crates/gui/src/lib.rs")],
            )
            .is_none());
        assert!(scope
            .declared_success_denial(
                "cargo test -p core",
                "cargo check --all-targets",
                Some("cargo test"),
                &untouched,
            )
            .is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gate_scope_config_exclude_spells_workspace_exclude_and_validates() {
        let root = scope_workspace("config", "[workspace]\nmembers = [\"crates/*\"]\n");
        let scope = resolve_gate_scope(&root, &["gui".to_string()]);
        assert_eq!(
            scope.base_commands("cargo check --all-targets", Some("cargo test")),
            vec![
                "cargo check --all-targets --workspace --exclude gui",
                "cargo test --workspace --exclude gui"
            ]
        );
        assert!(
            scope.note.contains("gate_exclude_packages"),
            "{}",
            scope.note
        );
        // A typo drops the exclusion entirely, stated.
        let typo = resolve_gate_scope(&root, &["guj".to_string()]);
        assert!(!typo.excludes_anything());
        assert!(
            typo.note.contains("not a workspace member"),
            "{}",
            typo.note
        );
        assert_eq!(
            typo.base_commands("cargo check --all-targets", Some("cargo test")),
            vec!["cargo check --all-targets", "cargo test"]
        );
        // Excluding everything leaves no gate: refused.
        let all = resolve_gate_scope(&root, &["core".to_string(), "gui".to_string()]);
        assert!(!all.excludes_anything());
        assert!(all.note.contains("every workspace member"), "{}", all.note);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gate_scope_unparseable_default_members_forces_full_workspace() {
        let root = scope_workspace(
            "uncertain",
            "[workspace]\nmembers = [\"crates/core\", \"crates/gui\"]\ndefault-members = [\"crates/nope\"]\n",
        );
        let scope = resolve_gate_scope(&root, &[]);
        assert!(!scope.excludes_anything());
        assert!(scope.note.contains("full workspace"), "{}", scope.note);
        assert_eq!(
            scope.base_commands("cargo check --all-targets", Some("cargo test")),
            vec![
                "cargo check --all-targets --workspace",
                "cargo test --workspace"
            ]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gate_scope_spaced_headers_parse_and_unmappable_narrowing_forces_full() {
        // `[ workspace ]` is valid TOML cargo honours; the
        // reader must map it, not silently inherit cargo's
        // narrowing with no touch expansion.
        let root = scope_workspace(
            "spaced",
            "[ workspace ] # ws\nmembers = [\"crates/core\", \"crates/gui\"]\ndefault-members = [\"crates/core\"]\n",
        );
        let scope = resolve_gate_scope(&root, &[]);
        assert!(scope.excludes_anything(), "{}", scope.note);
        assert!(scope.expanded_for_touched(&[PathBuf::from("crates/gui/src/lib.rs")]));
        // Build config shapes every member's compilation.
        for touched in [
            ".cargo/config.toml",
            "rust-toolchain.toml",
            "crates/core/rust-toolchain",
        ] {
            assert!(
                scope.expanded_for_touched(&[PathBuf::from(touched)]),
                "{touched}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
        // A dotted-key narrowing cargo applies but this reader
        // cannot map forces the explicit full workspace.
        let root = scope_workspace(
            "dotted",
            "workspace.members = [\"crates/core\", \"crates/gui\"]\nworkspace.default-members = [\"crates/core\"]\n",
        );
        let scope = resolve_gate_scope(&root, &[]);
        assert!(!scope.excludes_anything());
        assert_eq!(
            scope.base_commands("cargo check --all-targets", Some("cargo test")),
            vec![
                "cargo check --all-targets --workspace",
                "cargo test --workspace"
            ]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn duplicate_keys_in_baseline_and_graph_caches_fail_closed() {
        // ADR-256: the baseline cache's fingerprint map
        // last-wins a repeated test name, swapping the failure
        // fingerprint exclusion is judged against; the graph
        // cache dropped a repeated unknown field silently.
        let root = std::env::temp_dir().join(format!(
            "va-baseline-dup-{}-{}",
            std::process::id(),
            crate::agent_runs::now_ms()
        ));
        std::fs::create_dir_all(root.join(".ai").join("agent_runs")).unwrap();
        let commands = vec!["cargo check".to_string(), "cargo test".to_string()];
        let sha = "a".repeat(64);
        let cache = format!(
            r#"{{"source":"captured","commands":["cargo check","cargo test"],"failing_tests":["t::a"],"failing_test_fingerprints":{{"t::a":"{sha}","t::a":"{sha}"}},"duration_ms":1,"fingerprint":"{sha}","detail":"x"}}"#
        );
        std::fs::write(baseline_cache_path(&root), &cache).unwrap();
        let err = load_baseline_cache(&root, &sha, &commands).unwrap_err();
        assert!(err.contains("duplicate"), "{err}");
        // Clean cache still loads.
        let clean = cache.replace(&format!(r#""t::a":"{sha}","#), "");
        std::fs::write(baseline_cache_path(&root), &clean).unwrap();
        assert!(load_baseline_cache(&root, &sha, &commands).is_ok());
        // Graph cache: repeated fingerprint / unknown key is a
        // miss (recapture), never served edges.
        let graph_path = crate::repomap::graph_cache_path(&root);
        std::fs::write(
            &graph_path,
            r#"{"fingerprint":7,"fingerprint":7,"edges":[]}"#,
        )
        .unwrap();
        assert!(
            crate::repomap::load_graph_cache(&root, 7, &crate::repomap::RepoMap::new(&root))
                .is_none()
        );
        std::fs::write(
            &graph_path,
            r#"{"fingerprint":7,"edges":[],"note":1,"note":2}"#,
        )
        .unwrap();
        assert!(
            crate::repomap::load_graph_cache(&root, 7, &crate::repomap::RepoMap::new(&root))
                .is_none()
        );
        std::fs::write(&graph_path, r#"{"fingerprint":7,"edges":[]}"#).unwrap();
        assert_eq!(
            crate::repomap::load_graph_cache(&root, 7, &crate::repomap::RepoMap::new(&root))
                .unwrap()
                .len(),
            0
        );
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn gate_baseline_source_and_exclusion_incoherence_fail_closed() {
        // ADR-303: a baseline is an exclusion grant. Writers
        // leave one story: the cache file holds only a captured
        // baseline, a run record only captured/cache, off and
        // skipped exclude nothing, config carries only declared
        // names, and captured/cache/resumed carry sorted names,
        // subset fingerprints, and signatures only where the
        // capture could have produced them. A crafted cache or
        // record stating otherwise must recapture/refuse, never
        // exclude a failure nobody proved pre-existing.
        let sha = "a".repeat(64);
        let honest = GateBaseline {
            fingerprint: sha.clone(),
            ..baseline_with(&["m::tests::pre_existing"])
        };
        assert!(validate_gate_baseline_shape(&honest).is_ok());

        let mut cases: Vec<(GateBaseline, &str)> = Vec::new();
        let mut case = |b: GateBaseline, needle: &'static str| cases.push((b, needle));
        // Off/skipped/config carrying capture-only exclusions.
        for source in [BaselineSource::Off, BaselineSource::Skipped] {
            case(
                GateBaseline {
                    source,
                    ..honest.clone()
                },
                "excludes",
            );
        }
        case(
            GateBaseline {
                source: BaselineSource::Config,
                check_signature: Some("error core".to_string()),
                fingerprint: String::new(),
                duration_ms: 0,
                ..honest.clone()
            },
            "config",
        );
        // Cache/resumed stating a capture cost; captured/cache
        // without the workspace fingerprint that binds them.
        case(
            GateBaseline {
                source: BaselineSource::Cache,
                ..honest.clone()
            },
            "duration_ms",
        );
        case(
            GateBaseline {
                fingerprint: String::new(),
                ..honest.clone()
            },
            "fingerprint",
        );
        case(
            GateBaseline {
                fingerprint: "fp".to_string(),
                ..honest.clone()
            },
            "fingerprint",
        );
        // Unsorted/duplicate/blank failing names.
        case(baseline_with(&["z::t", "a::t"]), "sorted");
        case(
            GateBaseline {
                fingerprint: sha.clone(),
                ..baseline_with(&["a::t", "a::t"])
            },
            "deduplicated",
        );
        case(
            GateBaseline {
                fingerprint: sha.clone(),
                ..baseline_with(&["  "])
            },
            "failing test",
        );
        // Fingerprint for a test not in the failing list, and a
        // fingerprint value no capture produced.
        let mut orphan = honest.clone();
        orphan
            .failing_test_fingerprints
            .insert("m::tests::other".to_string(), sha.clone());
        case(orphan, "fingerprint");
        let mut forged = honest.clone();
        forged.failing_test_fingerprints.insert(
            "m::tests::pre_existing".to_string(),
            "not-a-sha".to_string(),
        );
        case(forged, "fingerprint");
        // Test signature beside named failures (capture records
        // it only when no names parsed), blank signatures, and
        // exclusions a single check command cannot produce.
        case(
            GateBaseline {
                test_signature: Some("error core".to_string()),
                ..honest.clone()
            },
            "test_signature",
        );
        case(
            GateBaseline {
                check_signature: Some("  ".to_string()),
                ..honest.clone()
            },
            "check_signature",
        );
        case(
            GateBaseline {
                commands: vec!["cargo test".to_string()],
                ..honest.clone()
            },
            "commands",
        );
        case(
            GateBaseline {
                commands: vec![
                    "cargo check".to_string(),
                    "cargo test".to_string(),
                    "cargo clippy".to_string(),
                ],
                ..honest.clone()
            },
            "commands",
        );
        case(
            GateBaseline {
                detail: " ".to_string(),
                ..honest.clone()
            },
            "detail",
        );
        for (baseline, needle) in &cases {
            let error = validate_gate_baseline_shape(baseline)
                .expect_err(&format!("case {baseline:?} must refuse"));
            assert!(error.contains(needle), "case {baseline:?}: {error}");
        }

        // Cache boundary: only a captured baseline loads, and
        // store refuses to persist anything else.
        let root = std::env::temp_dir().join(format!(
            "va-baseline-incoherent-{}-{}",
            std::process::id(),
            crate::agent_runs::now_ms()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let commands = honest.commands.clone();
        let off = GateBaseline {
            source: BaselineSource::Off,
            fingerprint: sha.clone(),
            duration_ms: 0,
            ..honest.clone()
        };
        store_baseline_cache(&root, &off);
        assert!(
            !baseline_cache_path(&root).exists(),
            "store must not persist a non-captured baseline"
        );
        std::fs::create_dir_all(baseline_cache_path(&root).parent().unwrap()).unwrap();
        std::fs::write(
            baseline_cache_path(&root),
            serde_json::to_string(&off).unwrap(),
        )
        .unwrap();
        let error = load_baseline_cache(&root, &sha, &commands).unwrap_err();
        assert!(error.contains("captured"), "{error}");
        // Unknown fields refuse as a recapture reason too.
        let mut value = serde_json::to_value(&honest).unwrap();
        value["note"] = serde_json::json!("forged");
        std::fs::write(baseline_cache_path(&root), value.to_string()).unwrap();
        assert!(load_baseline_cache(&root, &sha, &commands).is_err());
        // Honest captured cache still round-trips.
        store_baseline_cache(&root, &honest);
        assert_eq!(
            load_baseline_cache(&root, &sha, &commands).unwrap().source,
            BaselineSource::Cache
        );

        // Record boundary: only captured/cache persist, so a
        // resumed segment can never inherit an off/config
        // exclusion grant.
        let mut record = crate::agent_runs::RunRecord::new("run-baseline", "task", "code");
        record.gate_baseline = Some(off);
        let error = crate::agent_runs::validate_record_shape(&record).unwrap_err();
        assert!(error.contains("baseline"), "{error}");
        record.gate_baseline = Some(honest);
        assert!(crate::agent_runs::validate_record_shape(&record).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }
}
