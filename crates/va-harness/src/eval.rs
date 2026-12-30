//! Harness eval (ADR-075): fixed tasks, deterministic checks, numbers.
//!
//! The harness is about to change in ways that trade prompt bytes
//! against success (prompt diet, block/full-file dedup, model-aware
//! step sizing). Every such change needs a before/after number, not
//! an opinion. This module is the measuring instrument:
//!
//! * **Fixtures are data** (`eval/fixtures/<name>/` in the repo):
//!   a `fixture.json` (task text, kind, deterministic check command)
//!   plus a `seed/` workspace copied fresh for every attempt. The
//!   check is a command with an exit code and optional stdout
//!   expectation — never a model judging another model.
//! * **The runner drives the real engine** (`Engine` +
//!   `LiveRouterPlanner`, the same construction `agent_run` uses)
//!   in an isolated temp workspace per attempt, against a configured
//!   role map. It reports pass rate, steps, patches, model calls,
//!   prompt bytes sent (system/user split, per role — the ADR-075
//!   counter), completion bytes, wall time, and the stop-reason
//!   distribution, per fixture and in aggregate, as JSON and as a
//!   human summary.
//! * **Offline mode** serves scripted replies from a local fake
//!   Router, so CI can verify the runner itself — fixture loading,
//!   workspace isolation, engine wiring, check execution, report
//!   aggregation — with no network and no model.
//!
//! Measurement only: nothing here changes harness behaviour, and
//! the prompt counter it reads is write-only from the planner's
//! side.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use va_core::agent_roles::AgentRoles;
use va_core::modes::{ExecutionMode, LanguageLens, ReasoningEffort};

use crate::engine::{Engine, StagnationPolicy, StopReason};
use crate::failure::FailureCategory;
use crate::live_planner::{LivePlannerConfig, LiveRouterPlanner, RolePromptUsage};
use crate::session::{ContextWindowConfig, Session};

/// One eval fixture: a task, a seed workspace, and the deterministic
/// check that decides pass/fail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fixture {
    /// Directory name under the fixtures root; the fixture's id.
    pub name: String,
    /// Task family: `create`, `fix-bug`, `add-feature`, `refactor`,
    /// `multi-file`, … (free-form, reported back).
    pub kind: String,
    /// Task text handed to the Boss exactly as an operator would.
    pub task: String,
    /// Seed workspace copied fresh for every attempt.
    pub seed_dir: PathBuf,
    /// Deterministic pass check, run in the attempt workspace after
    /// the engine stops (pass or fail). Exit 0 is necessary.
    pub check_command: String,
    /// When set, the check's stdout must contain this text.
    pub check_stdout_contains: Option<String>,
    /// When set, the check's stdout (trimmed) must equal this text.
    pub check_stdout_exact: Option<String>,
    /// Step cap for one attempt; `None` uses the role map's limit.
    pub max_steps: Option<u32>,
    /// Wall-clock deadline for one attempt; `None` uses the role
    /// map's limit.
    pub run_timeout_ms: Option<u64>,
    /// Timeout for the check command itself.
    pub check_timeout_ms: u64,
}

// ADR-184: unknown fields refuse. A typo'd `max_step` or
// `check_timeout` used to load silently with defaults, so the
// eval measured a different suite than the fixture stated.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureFile {
    kind: String,
    task: String,
    check: CheckFile,
    #[serde(default)]
    max_steps: Option<u32>,
    #[serde(default)]
    run_timeout_ms: Option<u64>,
    #[serde(default)]
    check_timeout_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckFile {
    command: String,
    #[serde(default)]
    stdout_contains: Option<String>,
    #[serde(default)]
    stdout_exact: Option<String>,
}

/// Early-exit threshold (ADR-140): a failed attempt ending in
/// fewer than this many model calls. 20 is the harness
/// leaderboard's early-failure cut (share of failures ending
/// <20 calls correlates r=-0.74 with score across 25 harnesses);
/// kept identical so local numbers stay comparable to that
/// evidence instead of inventing a local cut.
pub const EARLY_EXIT_MAX_CALLS: u64 = 20;

/// Default check-command timeout: a fixture's `cargo test` on a cold
/// temp workspace compiles from scratch.
const DEFAULT_CHECK_TIMEOUT_MS: u64 = 300_000;

/// Whether a name states a fixture definition that cannot
/// bind where it sits (ADR-412): any `.json`-shaped name
/// other than the one binding shape at its level. A fixture
/// binds only as `<name>/fixture.json` beside `<name>/seed/`;
/// a json file at the fixtures root, a second json file
/// inside a fixture directory, and a case-variant or backup
/// suffix each state a fixture no load would ever measure.
/// An unrelated non-json stray states no fixture.
fn fixture_file_cannot_bind(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".json") || lower.contains(".json.")
}

/// Load every fixture under `dir` (one subdirectory per fixture,
/// sorted by name). Fail-closed: a malformed fixture, an empty task
/// or check, a missing seed, or a stated fixture file that
/// cannot bind where it sits (ADR-412) refuses the whole load
/// with the fixture named - an eval that silently skips a
/// broken fixture measures a different suite than the one
/// reported.
pub fn load_fixtures(dir: &Path) -> Result<Vec<Fixture>, String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read fixtures dir {}: {e}", dir.display()))?;
    let mut names: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    for entry in entries {
        scanned += 1;
        if scanned > 8_192 {
            return Err(format!(
                "fixtures dir {} holds more than 8192 entries; refusing to judge it whole, \
                 so a stated fixture past the bound cannot be silently skipped",
                dir.display()
            ));
        }
        let entry =
            entry.map_err(|e| format!("cannot read fixtures dir {}: {e}", dir.display()))?;
        let file_type = entry
            .file_type()
            .map_err(|e| format!("cannot stat {}: {e}", entry.path().display()))?;
        // ADR-184: a symlinked fixture dir used to be silently
        // skipped (a different suite than reported) and a
        // non-UTF-8 name loaded through its lossy rendering,
        // which can name a different directory. Both refuse.
        if file_type.is_symlink() {
            return Err(format!(
                "fixture `{}` is a symlink; fixtures must be real directories under {}",
                entry.file_name().to_string_lossy(),
                dir.display()
            ));
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if file_type.is_dir() {
            if fixture_file_cannot_bind(&name) {
                return Err(format!(
                    "fixture file `{name}` in {} cannot bind: a fixture lives in its own \
                     directory as `<name>/fixture.json` beside `<name>/seed/`; rename or \
                     move it there, or remove it",
                    dir.display()
                ));
            }
            let name = entry.file_name().into_string().map_err(|raw| {
                format!(
                    "fixture directory name `{}` is not valid UTF-8",
                    raw.to_string_lossy()
                )
            })?;
            names.push(name);
        } else if fixture_file_cannot_bind(&name) {
            // ADR-412: a fixture stated as one json file at
            // the root used to filter out here, and the suite
            // measured fewer fixtures than stated at success.
            return Err(format!(
                "fixture file `{name}` in {} cannot bind: a fixture lives in its own \
                 directory as `<name>/fixture.json` beside `<name>/seed/`; rename or \
                 move it there, or remove it",
                dir.display()
            ));
        }
    }
    if names.len() > 1024 {
        return Err(format!(
            "{} fixtures under {}, over the 1024-fixture cap",
            names.len(),
            dir.display()
        ));
    }
    names.sort();
    if names.is_empty() {
        return Err(format!("no fixtures under {}", dir.display()));
    }
    let mut fixtures = Vec::new();
    for name in names {
        fixtures.push(load_fixture(&dir.join(&name), &name)?);
    }
    Ok(fixtures)
}

fn load_fixture(root: &Path, name: &str) -> Result<Fixture, String> {
    // ADR-412: judge every stated fixture file inside the
    // fixture directory, not only the `fixture.json` the
    // loader probes. A second json file here states a
    // fixture definition no load binds; the seed tree is
    // fixture content and is not judged.
    let entries = std::fs::read_dir(root)
        .map_err(|e| format!("fixture `{name}`: cannot read {}: {e}", root.display()))?;
    let mut scanned = 0usize;
    for entry in entries {
        scanned += 1;
        if scanned > 1_024 {
            return Err(format!(
                "fixture `{name}`: {} holds more than 1024 entries; refusing to judge it whole",
                root.display()
            ));
        }
        let entry =
            entry.map_err(|e| format!("fixture `{name}`: cannot read {}: {e}", root.display()))?;
        let entry_name = entry.file_name().to_string_lossy().into_owned();
        if entry_name != "fixture.json" && fixture_file_cannot_bind(&entry_name) {
            return Err(format!(
                "fixture `{name}`: fixture file `{entry_name}` in {} cannot bind: the one \
                 fixture definition here is `fixture.json` beside `seed/`; rename or move \
                 it into its own fixture directory, or remove it",
                root.display()
            ));
        }
    }
    let file = root.join("fixture.json");
    // Bounded, regular-file read (ADR-184): a symlinked or
    // huge fixture.json is not fixture data.
    let metadata = std::fs::symlink_metadata(&file)
        .map_err(|e| format!("fixture `{name}`: cannot read {}: {e}", file.display()))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() > 256 * 1024 {
        return Err(format!(
            "fixture `{name}`: fixture.json must be a regular file of at most 256 KiB"
        ));
    }
    let text = va_core::router::read_bounded_text(&file, 256 * 1024)
        .map_err(|e| format!("fixture `{name}`: cannot read {}: {e}", file.display()))?;
    // ADR-256: name the ambiguity itself; deny_unknown_fields
    // would otherwise report only the repeated unknown field.
    if serde_json::from_str::<serde_json::Value>(&text).is_ok()
        && crate::envelope::has_duplicate_keys(&text)
    {
        return Err(format!(
            "fixture `{name}`: invalid fixture.json: duplicate object keys"
        ));
    }
    let parsed: FixtureFile = serde_json::from_str(&text)
        .map_err(|e| format!("fixture `{name}`: invalid fixture.json: {e}"))?;
    if parsed.kind.trim().is_empty() {
        return Err(format!("fixture `{name}`: kind is empty"));
    }
    if parsed.task.trim().is_empty() {
        return Err(format!("fixture `{name}`: task is empty"));
    }
    if parsed.check.command.trim().is_empty() {
        return Err(format!("fixture `{name}`: check command is empty"));
    }
    if parsed
        .check
        .stdout_contains
        .as_deref()
        .is_some_and(|needle| needle.is_empty())
    {
        return Err(format!(
            "fixture `{name}`: check.stdout_contains is empty (a vacuous pass criterion)"
        ));
    }
    // Bounds mirror the role-map limits (ADR-184): an
    // out-of-range timeout used to reach `Instant + Duration`
    // arithmetic, where u64::MAX milliseconds panics, and a
    // zero check timeout failed every attempt by construction.
    if let Some(steps) = parsed.max_steps {
        if !(1..=1000).contains(&steps) {
            return Err(format!("fixture `{name}`: max_steps must be 1..=1000"));
        }
    }
    if let Some(timeout) = parsed.run_timeout_ms {
        if !(1000..=3_600_000).contains(&timeout) {
            return Err(format!(
                "fixture `{name}`: run_timeout_ms must be 1000..=3600000"
            ));
        }
    }
    if let Some(timeout) = parsed.check_timeout_ms {
        if !(1000..=3_600_000).contains(&timeout) {
            return Err(format!(
                "fixture `{name}`: check_timeout_ms must be 1000..=3600000"
            ));
        }
    }
    let seed_dir = root.join("seed");
    let seed_ok = std::fs::symlink_metadata(&seed_dir)
        .map(|m| m.is_dir() && !m.file_type().is_symlink())
        .unwrap_or(false);
    if !seed_ok {
        return Err(format!(
            "fixture `{name}`: missing seed workspace {} (must be a real directory, not a symlink)",
            seed_dir.display()
        ));
    }
    Ok(Fixture {
        name: name.to_string(),
        kind: parsed.kind,
        task: parsed.task,
        seed_dir,
        check_command: parsed.check.command,
        check_stdout_contains: parsed.check.stdout_contains,
        check_stdout_exact: parsed.check.stdout_exact,
        max_steps: parsed.max_steps,
        run_timeout_ms: parsed.run_timeout_ms,
        check_timeout_ms: parsed.check_timeout_ms.unwrap_or(DEFAULT_CHECK_TIMEOUT_MS),
    })
}

/// How an eval run is configured.
#[derive(Debug, Clone)]
pub struct EvalOptions {
    /// Attempts per fixture (>= 1).
    pub repeats: u32,
    /// The role map every attempt runs under.
    pub roles: AgentRoles,
    /// Offline scripted replies (model reply contents, in order).
    /// When set, each attempt gets a fresh fake Router serving the
    /// script from the top and boss/code/debug are pinned to the
    /// script model — no network, no assignment fetch. When the
    /// script runs out the fake Router answers 400, so an
    /// under-scripted attempt fails honestly instead of hanging.
    pub offline_script: Option<Vec<String>>,
    /// Keep attempt workspaces on disk (for inspecting a failure);
    /// the path is reported per run either way.
    pub keep_workspaces: bool,
    /// Parent directory for attempt workspaces; `None` uses the
    /// system temp dir.
    pub work_root: Option<PathBuf>,
    /// Checkpoint report path (ADR-158): after every attempt
    /// the partial report (`partial: true`) is written here
    /// atomically, so a crash/restart mid-eval keeps every
    /// finished attempt instead of losing the whole sample
    /// (wave 73: a VM restart at fixture 19/24 lost 57
    /// attempts). A checkpoint write failure aborts the eval:
    /// burning model calls with no durable record is worse.
    pub checkpoint_path: Option<PathBuf>,
}

impl EvalOptions {
    pub fn new(roles: AgentRoles) -> Self {
        Self {
            repeats: 1,
            roles,
            offline_script: None,
            keep_workspaces: false,
            work_root: None,
            checkpoint_path: None,
        }
    }
}

/// One attempt's measured outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRunReport {
    pub fixture: String,
    /// 1-based attempt number within the fixture.
    pub attempt: u32,
    /// The deterministic check passed. This is the ground truth; an
    /// engine `ok` with a failing check is a failed attempt, and a
    /// passing check after an engine error still counts (with
    /// `engine_ok: false` beside it, so the shape stays visible).
    pub passed: bool,
    /// The engine itself finished `ok` (Done + every gate).
    pub engine_ok: bool,
    pub stop_reason: StopReason,
    /// Deterministic failure category (ADR-157): `None` on a
    /// passing attempt (the check is ground truth, even when
    /// the engine errored); on a failing attempt the exact
    /// typed label — including `slice_coverage` /
    /// `criterion_unmet` for Done-but-check-failed, which the
    /// stop-reason histogram hides inside `complete`. Absent
    /// in reports written before ADR-157.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_category: Option<FailureCategory>,
    pub steps: u32,
    pub patches: u32,
    pub verifications: u32,
    pub judge_rejections: u32,
    /// Boss planning rounds and completion reviews/rejections
    /// (ADR-178): the logical Boss calls. Wire excess over
    /// plans + reviews in `usage_by_role.boss.calls` is
    /// retries/fallbacks/repairs/orientation, so replan churn
    /// is attributable instead of guessed from meter lines.
    #[serde(default)]
    pub boss_plans: u32,
    #[serde(default)]
    pub completion_reviews: u32,
    #[serde(default)]
    pub completion_review_rejections: u32,
    /// Deterministic rejections (ADR-178, mechanism ADR-176):
    /// rejecting reviews carrying a deterministic item, items
    /// across them, repeat reviews (streak >= 2), model
    /// escalations, and repeat reviews with no fallback
    /// candidate. Zero in reports written before ADR-178 —
    /// which is exactly why wave 91 could not show whether an
    /// escalation happened live.
    #[serde(default)]
    pub deterministic_rejection_reviews: u32,
    #[serde(default)]
    pub deterministic_rejection_items: u32,
    #[serde(default)]
    pub deterministic_rejection_repeats: u32,
    #[serde(default)]
    pub deterministic_rejection_escalations: u32,
    #[serde(default)]
    pub deterministic_rejection_no_candidate_repeats: u32,
    /// Graph queries answered (ADR-096/097): orientation via the
    /// live graph instead of reading files.
    #[serde(default)]
    pub graph_queries: u32,
    /// Code reads inlined (ADR-097): orientation by reading.
    #[serde(default)]
    pub code_reads: u32,
    /// Duplicate orientation requests served from cache without
    /// a budget charge (ADR-102).
    #[serde(default)]
    pub duplicate_orientation: u32,
    /// Finder dispatches (ADR-146): model calls placed,
    /// locations verified against the workspace, claims dropped
    /// by verification. Zero when the Boss never needed search
    /// beyond the graph — the common case, and the point.
    #[serde(default)]
    pub finder_calls: u32,
    #[serde(default)]
    pub finder_verified: u32,
    #[serde(default)]
    pub finder_dropped: u32,
    /// Slice specs the Boss explicitly declared (ADR-147),
    /// and how many carried a non-standard retry policy.
    #[serde(default)]
    pub slice_specs_declared: u32,
    #[serde(default)]
    pub slice_specs_nonstandard_retry: u32,
    /// Run-meter lines shown (ADR-148): Boss replans and
    /// escalation rounds (full decision meter), coder
    /// permission lines (remaining budget only).
    #[serde(default)]
    pub meter_boss_lines: u32,
    #[serde(default)]
    pub meter_escalation_lines: u32,
    #[serde(default)]
    pub meter_coder_lines: u32,
    /// Atomic steps declared (ADR-098): whether the Boss used
    /// the definition+sites mechanism at all.
    #[serde(default)]
    pub atomic_steps: u32,
    /// Parallel steps declared (ADR-119): graph-verified
    /// concurrent coder batches, measured not assumed.
    #[serde(default)]
    pub parallel_steps: u32,
    /// Graph test selection (ADR-099): selected of total
    /// known tests on the last gate decision, with reason.
    #[serde(default)]
    pub test_selected: usize,
    #[serde(default)]
    pub test_total: usize,
    #[serde(default)]
    pub test_selection_reason: String,
    /// Wire attempts sent, retries and fallbacks included.
    pub model_calls: u64,
    /// Prompt bytes sent (system + user, every attempt).
    pub prompt_bytes: u64,
    pub system_bytes: u64,
    pub user_bytes: u64,
    pub completion_bytes: u64,
    pub usage_by_role: BTreeMap<String, RolePromptUsage>,
    /// Coder strength tier the attempt ran under (ADR-081), so a
    /// baseline comparison can tell a sizing/weight change from a
    /// model change. `standard` in reports written before ADR-081.
    #[serde(default)]
    pub code_tier: va_core::model_profile::StrengthTier,
    /// Edit format dispatched for the code role (ADR-131
    /// registry, ADR-145 opt-in): `block`, `whole_file`, or
    /// `hashline`. Always the resolved format, so an A/B
    /// measurement run can never be mislabelled.
    #[serde(default)]
    pub edit_format: String,
    /// Well-formedness (ADR-131): patch attempts emitted,
    /// attempts that never landed (anchor/hash failure or
    /// edit-time compile rejection), whole-file rewrites
    /// applied, envelope coercions, and JSON extractions.
    /// Well-formed rate = (attempts - failures) / attempts.
    #[serde(default)]
    pub patch_attempts: u32,
    #[serde(default)]
    pub patch_apply_failures: u32,
    #[serde(default)]
    pub rewrites_applied: u32,
    /// Hashline edits applied (ADR-145 format mix): the
    /// landed-rate comparison reads attempts/failures for
    /// the dispatched format plus this mix count.
    #[serde(default)]
    pub hashline_applied: u32,
    #[serde(default)]
    pub envelope_repairs: u32,
    #[serde(default)]
    pub json_extractions: u32,
    /// Protocol-termination replies (ADR-140): empty content,
    /// reasoning only, no envelope, empty plan, repeated empty
    /// action — counted whether or not the run recovered.
    #[serde(default)]
    pub protocol_terminations: u32,
    /// Early exit (ADR-140): the attempt failed and ended in
    /// fewer than [`EARLY_EXIT_MAX_CALLS`] model calls — the
    /// harness-leaderboard early-surrender shape (failures ending
    /// <20 calls), measured beside the landed rate so a harness
    /// change that trades persistence for pass rate is visible.
    /// Eval attempts are short, so most failures qualify; the
    /// protocol-terminated subset is the actionable part.
    #[serde(default)]
    pub early_exit: bool,
    pub cost_micros: u64,
    /// Engine wall time (check command excluded).
    pub wall_ms: u64,
    /// Check command exit code; `None` when it timed out or could
    /// not start.
    pub check_exit: Option<i32>,
    /// Tail of the check's combined output, for diagnosing a fail
    /// without re-running.
    pub check_output_tail: String,
    /// Engine error text when the engine did not finish ok.
    pub error: Option<String>,
    /// Attempt workspace (removed after the run unless kept).
    pub workspace: String,
}

/// One fixture's attempts, aggregated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalFixtureReport {
    pub name: String,
    pub kind: String,
    pub runs: Vec<EvalRunReport>,
    pub passes: u32,
    pub pass_rate: f64,
    pub mean_steps: f64,
    pub mean_model_calls: f64,
    pub mean_prompt_bytes: f64,
    pub mean_wall_ms: f64,
}

/// The whole eval, aggregated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    /// True for a checkpoint written mid-eval (ADR-158): the
    /// aggregates cover finished attempts only and must not be
    /// read as the full sample. Absent/false in final reports
    /// and in reports written before ADR-158.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub partial: bool,
    pub fixtures: Vec<EvalFixtureReport>,
    pub fixture_count: usize,
    pub run_count: usize,
    pub passes: usize,
    pub pass_rate: f64,
    pub total_steps: u64,
    pub total_patches: u64,
    pub total_model_calls: u64,
    pub total_prompt_bytes: u64,
    pub total_completion_bytes: u64,
    pub total_wall_ms: u64,
    /// Prompt bytes per passing attempt — the headline efficiency
    /// number a prompt diet must move without dropping pass rate.
    /// `None` when nothing passed (never divide by zero into a
    /// fake efficiency).
    pub prompt_bytes_per_pass: Option<f64>,
    /// Stop-reason histogram over all attempts (`complete` included).
    pub stop_reasons: BTreeMap<String, usize>,
    /// Failure-category histogram over FAILED attempts only
    /// (ADR-157): sums to `run_count - passes`, so the class
    /// eating the pass rate reads directly. Empty in reports
    /// written before ADR-157.
    #[serde(default)]
    pub failure_categories: BTreeMap<String, usize>,
    /// Early-exit attempts (ADR-140): failed with
    /// <[`EARLY_EXIT_MAX_CALLS`] model calls.
    #[serde(default)]
    pub early_exit_attempts: usize,
    /// Early-exit attempts over all attempts (0.0 when none ran).
    #[serde(default)]
    pub early_exit_rate: f64,
    /// Attempts whose stop reason is `protocol_terminated`
    /// (ADR-140): surrender survived re-prompts + escalation on
    /// every candidate.
    #[serde(default)]
    pub protocol_terminated_attempts: usize,
    /// Protocol-termination replies across all attempts,
    /// recovered or not.
    #[serde(default)]
    pub total_protocol_terminations: u64,
    /// ADR-178 totals over all attempts (per-attempt fields
    /// carry the detail; these make the human summary line
    /// read without re-walking fixtures). Zero in old reports.
    #[serde(default)]
    pub total_boss_plans: u64,
    #[serde(default)]
    pub total_completion_reviews: u64,
    #[serde(default)]
    pub total_completion_review_rejections: u64,
    #[serde(default)]
    pub total_deterministic_rejection_reviews: u64,
    #[serde(default)]
    pub total_deterministic_rejection_items: u64,
    #[serde(default)]
    pub total_deterministic_rejection_repeats: u64,
    #[serde(default)]
    pub total_deterministic_rejection_escalations: u64,
    #[serde(default)]
    pub total_deterministic_rejection_no_candidate_repeats: u64,
}

fn mean(values: impl Iterator<Item = f64>, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        values.sum::<f64>() / count as f64
    }
}

/// Run every fixture `options.repeats` times and aggregate. Attempts
/// run sequentially: free-tier endpoints rate-limit, and parallel
/// attempts would measure the limiter, not the harness.
pub fn run_eval(fixtures: &[Fixture], options: &EvalOptions) -> Result<EvalReport, String> {
    if options.repeats == 0 || options.repeats > 100 {
        return Err("eval repeats must be 1..=100".to_string());
    }
    if fixtures.is_empty() {
        return Err("eval needs at least one fixture".to_string());
    }
    // A programmatic fixture name becomes a workspace path
    // component and a report identity (ADR-184): separators,
    // traversal, control characters, and duplicates refuse
    // before any attempt workspace is created or removed.
    let mut seen_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for fixture in fixtures {
        if fixture.name.trim().is_empty()
            || fixture.name.contains(['/', '\\'])
            || fixture.name.chars().any(|c| c.is_control())
            || fixture.name == "."
            || fixture.name == ".."
        {
            return Err(format!(
                "eval fixture name `{}` is not a plain directory name",
                fixture.name
            ));
        }
        if !seen_names.insert(fixture.name.as_str()) {
            return Err(format!(
                "eval fixture name `{}` is duplicated",
                fixture.name
            ));
        }
    }
    // Fail fast on a missing check toolchain: without this, a PATH
    // that lacks e.g. cargo burns every attempt (and its model
    // calls) on `sh: cargo: not found` stagnation instead of
    // refusing before the first attempt (wave 35).
    // ADR-207: refuse a malformed edit-format opt-in before
    // any attempt, so an A/B arm is never silently the
    // registry format.
    crate::edit_format::validate_edit_format_env()?;
    // ADR-221: preflight against the child PATH the check
    // shell actually runs with (absolute entries only),
    // not the parent PATH whose relative entries the
    // scrubbed check environment no longer carries.
    preflight_check_programs(fixtures, Some(va_core::child_path().as_os_str()))?;
    let mut fixture_reports = Vec::new();
    for fixture in fixtures {
        let mut runs = Vec::new();
        for attempt in 1..=options.repeats {
            runs.push(run_attempt(fixture, attempt, options)?);
            if let Some(path) = &options.checkpoint_path {
                let mut partial_reports = fixture_reports.clone();
                partial_reports.push(fixture_report(fixture, &runs));
                let partial = aggregate_reports(partial_reports, true);
                write_report_atomic(path, &partial)?;
            }
        }
        fixture_reports.push(fixture_report(fixture, &runs));
    }
    Ok(aggregate_reports(fixture_reports, false))
}

fn fixture_report(fixture: &Fixture, runs: &[EvalRunReport]) -> EvalFixtureReport {
    let passes = runs.iter().filter(|r| r.passed).count() as u32;
    let count = runs.len();
    EvalFixtureReport {
        name: fixture.name.clone(),
        kind: fixture.kind.clone(),
        pass_rate: if count == 0 {
            0.0
        } else {
            passes as f64 / count as f64
        },
        mean_steps: mean(runs.iter().map(|r| r.steps as f64), count),
        mean_model_calls: mean(runs.iter().map(|r| r.model_calls as f64), count),
        mean_prompt_bytes: mean(runs.iter().map(|r| r.prompt_bytes as f64), count),
        mean_wall_ms: mean(runs.iter().map(|r| r.wall_ms as f64), count),
        passes,
        runs: runs.to_vec(),
    }
}

/// Write a report through the shared atomic writer, so a crash
/// mid-write never leaves a torn checkpoint (ADR-158) and the
/// checkpoint is actually durable (ADR-232): the previous
/// hand-rolled temp + rename fsynced neither the file nor the
/// directory, created its temp at the umask default through a
/// predictable name `fs::write` would follow if pre-planted as
/// a symlink, and still called the result a durable record in
/// its error text. The shared writer creates its temp
/// owner-only with `create_new`, fsyncs content and parent
/// directory, and preserves an existing checkpoint's mode; a
/// brand-new checkpoint lands owner-only like every other
/// state file.
fn write_report_atomic(path: &Path, report: &EvalReport) -> Result<(), String> {
    let text = serde_json::to_string_pretty(report)
        .map_err(|e| format!("cannot serialize eval checkpoint: {e}"))?;
    va_core::runtime::AtomicStateSync::write_atomic(path, text.as_bytes()).map_err(|e| {
        format!(
            "cannot write eval checkpoint {}: {e}; aborting rather than burning model calls with no durable record",
            path.display()
        )
    })
}

fn aggregate_reports(fixture_reports: Vec<EvalFixtureReport>, partial: bool) -> EvalReport {
    let run_count: usize = fixture_reports.iter().map(|f| f.runs.len()).sum();
    let passes: usize = fixture_reports.iter().map(|f| f.passes as usize).sum();
    let mut stop_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut failure_categories: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_prompt_bytes = 0u64;
    for fixture in &fixture_reports {
        for run in &fixture.runs {
            *stop_reasons
                .entry(run.stop_reason.as_str().to_string())
                .or_insert(0) += 1;
            if let Some(category) = run.failure_category {
                *failure_categories
                    .entry(category.as_str().to_string())
                    .or_insert(0) += 1;
            }
            total_prompt_bytes = total_prompt_bytes.saturating_add(run.prompt_bytes);
        }
    }
    let early_exit_attempts = fixture_reports
        .iter()
        .flat_map(|f| f.runs.iter())
        .filter(|r| r.early_exit)
        .count();
    let protocol_terminated_attempts = fixture_reports
        .iter()
        .flat_map(|f| f.runs.iter())
        .filter(|r| r.stop_reason == StopReason::ProtocolTermination)
        .count();
    let total_protocol_terminations: u64 = fixture_reports
        .iter()
        .flat_map(|f| f.runs.iter())
        .map(|r| r.protocol_terminations as u64)
        .sum();
    let sum = |pick: fn(&EvalRunReport) -> u64| -> u64 {
        fixture_reports
            .iter()
            .flat_map(|f| f.runs.iter())
            .map(pick)
            .fold(0u64, |a, b| a.saturating_add(b))
    };
    EvalReport {
        partial,
        fixture_count: fixture_reports.len(),
        run_count,
        passes,
        pass_rate: if run_count == 0 {
            0.0
        } else {
            passes as f64 / run_count as f64
        },
        total_steps: sum(|r| r.steps as u64),
        total_patches: sum(|r| r.patches as u64),
        total_model_calls: sum(|r| r.model_calls),
        total_prompt_bytes,
        total_completion_bytes: sum(|r| r.completion_bytes),
        total_wall_ms: sum(|r| r.wall_ms),
        prompt_bytes_per_pass: if passes > 0 {
            Some(total_prompt_bytes as f64 / passes as f64)
        } else {
            None
        },
        stop_reasons,
        failure_categories,
        early_exit_attempts,
        early_exit_rate: if run_count == 0 {
            0.0
        } else {
            early_exit_attempts as f64 / run_count as f64
        },
        protocol_terminated_attempts,
        total_protocol_terminations,
        total_boss_plans: sum(|r| r.boss_plans as u64),
        total_completion_reviews: sum(|r| r.completion_reviews as u64),
        total_completion_review_rejections: sum(|r| r.completion_review_rejections as u64),
        total_deterministic_rejection_reviews: sum(|r| r.deterministic_rejection_reviews as u64),
        total_deterministic_rejection_items: sum(|r| r.deterministic_rejection_items as u64),
        total_deterministic_rejection_repeats: sum(|r| r.deterministic_rejection_repeats as u64),
        total_deterministic_rejection_escalations: sum(|r| {
            r.deterministic_rejection_escalations as u64
        }),
        total_deterministic_rejection_no_candidate_repeats: sum(|r| {
            r.deterministic_rejection_no_candidate_repeats as u64
        }),
        fixtures: fixture_reports,
    }
}

fn run_attempt(
    fixture: &Fixture,
    attempt: u32,
    options: &EvalOptions,
) -> Result<EvalRunReport, String> {
    let workspace = attempt_workspace(fixture, attempt, options)?;
    let result = run_attempt_in(fixture, attempt, options, &workspace);
    if !options.keep_workspaces {
        let _ = std::fs::remove_dir_all(&workspace);
    }
    result
}

fn attempt_workspace(
    fixture: &Fixture,
    attempt: u32,
    options: &EvalOptions,
) -> Result<PathBuf, String> {
    let parent = options.work_root.clone().unwrap_or_else(std::env::temp_dir);
    // Unique per process + fixture + attempt + instant: two eval
    // processes (or a kept workspace from a previous run) never
    // share an attempt directory.
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let workspace = parent.join(format!(
        "va-eval-{}-{}-{attempt}-{stamp}",
        std::process::id(),
        fixture.name
    ));
    copy_seed(&fixture.seed_dir, &workspace)
        .map_err(|e| format!("fixture `{}`: cannot seed workspace: {e}", fixture.name))?;
    Ok(workspace)
}

/// Copy the seed tree, skipping build output and VCS state a seed
/// should never carry (`target/`, `.git/`). Bounded and
/// fail-closed (ADR-184): a symlink or special file in the seed
/// used to be silently skipped, so the attempt measured a
/// different workspace than the fixture stated; depth, file
/// count, and total bytes are capped so a hostile seed cannot
/// fill the disk once per repeat.
fn copy_seed(from: &Path, to: &Path) -> Result<(), String> {
    #[derive(Default)]
    struct Budget {
        files: usize,
        bytes: u64,
    }
    fn copy_into(from: &Path, to: &Path, depth: usize, budget: &mut Budget) -> Result<(), String> {
        if depth > 32 {
            return Err(format!(
                "seed tree deeper than 32 levels at {}",
                from.display()
            ));
        }
        std::fs::create_dir_all(to).map_err(|e| format!("cannot create {}: {e}", to.display()))?;
        for entry in
            std::fs::read_dir(from).map_err(|e| format!("cannot read {}: {e}", from.display()))?
        {
            let entry = entry.map_err(|e| format!("cannot read {}: {e}", from.display()))?;
            let name = entry.file_name();
            if name == "target" || name == ".git" {
                continue;
            }
            let target = to.join(&name);
            let kind = entry
                .file_type()
                .map_err(|e| format!("cannot stat {}: {e}", entry.path().display()))?;
            if kind.is_dir() {
                copy_into(&entry.path(), &target, depth + 1, budget)?;
            } else if kind.is_file() {
                let len = entry
                    .metadata()
                    .map(|m| m.len())
                    .map_err(|e| format!("cannot stat {}: {e}", entry.path().display()))?;
                budget.files += 1;
                budget.bytes = budget.bytes.saturating_add(len);
                if budget.files > 4096 || budget.bytes > 64 * 1024 * 1024 {
                    return Err(format!(
                        "seed tree over the eval seed cap (4096 files / 64 MiB) at {}",
                        entry.path().display()
                    ));
                }
                std::fs::copy(entry.path(), &target).map_err(|e| {
                    format!(
                        "cannot copy {} to {}: {e}",
                        entry.path().display(),
                        target.display()
                    )
                })?;
            } else {
                return Err(format!(
                    "seed entry {} is a symlink or special file; seeds are plain source trees",
                    entry.path().display()
                ));
            }
        }
        Ok(())
    }
    copy_into(from, to, 0, &mut Budget::default())
}

fn run_attempt_in(
    fixture: &Fixture,
    attempt: u32,
    options: &EvalOptions,
    workspace: &Path,
) -> Result<EvalRunReport, String> {
    let roles = &options.roles;
    let mut config = LivePlannerConfig::default_for(workspace);
    config.mode = ExecutionMode::Code;
    config.language = LanguageLens::Auto;
    // ADR-626: prompt shapes follow the enforced tool scopes,
    // exactly as on a real run.
    config.role_tool_scopes = roles.tool_scopes();
    config.task_prompt = Some(fixture.task.clone());
    config.max_cost_micros = roles.limits.max_cost_micros;
    config.transport_retry_budget_ms = roles.limits.transport_retry_budget_ms;
    config.test_selection_always_full = roles.limits.test_selection_always_full;
    config.gate_exclude_packages = roles.limits.gate_exclude_packages.clone();
    for (role, entry) in &roles.roles {
        config.role_models.insert(role.clone(), entry.model.clone());
        if !entry.fallbacks.is_empty() {
            config
                .role_fallbacks
                .insert(role.clone(), entry.fallbacks.clone());
        }
        if entry.effort != ReasoningEffort::Auto {
            config.role_effort.insert(role.clone(), entry.effort);
        }
        if let Some(cap) = roles.role_cap(role) {
            config.role_cost_caps.insert(role.clone(), cap);
        }
        if let Some(n) = roles.role_max_tokens(role) {
            config.role_max_tokens.insert(role.clone(), n);
        }
        if let Some(n) = roles.role_call_timeout_ms(role) {
            config.role_call_timeout_ms.insert(role.clone(), n);
        }
        if let Some(tier) = roles.role_tier(role) {
            config.role_tier_overrides.insert(role.clone(), tier);
        }
    }

    // ADR-113: a role map naming local targets routes to the
    // accepted node recorded in the attempt workspace, same gate as
    // a run. No local target, no probe.
    if !va_core::agent_roles::local_role_targets(roles).is_empty() {
        config.local_endpoint = va_core::local_node::accepted_local_node(workspace, 400)
            .map(|node| (node.host, node.port));
    }

    // Offline: a fresh fake Router per attempt serving the script
    // from the top, roles pinned to the script model so resolution
    // never reaches for an assignment endpoint.
    let mut fake_router = None;
    if let Some(script) = &options.offline_script {
        let (port, handle) = serve_script(script.clone());
        fake_router = Some(handle);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.endpoint_error = None;
        // The fake Router answers instantly; a short call timeout
        // keeps the ADR-036 deadline reserve (one call timeout)
        // from refusing short scripted attempts. Prompt bytes are
        // unaffected.
        config.timeout_ms = 5_000;
        config.role_fallbacks.clear();
        for role in ["boss", "code", "debug"] {
            config
                .role_models
                .insert(role.to_string(), "offline-script".to_string());
        }
    }

    let mut planner = LiveRouterPlanner::with_config(config);
    planner.begin_task();
    let max_steps = fixture.max_steps.unwrap_or(roles.limits.max_steps).max(1);
    let run_timeout_ms = fixture
        .run_timeout_ms
        .unwrap_or(roles.limits.run_timeout_ms)
        .max(1);
    let mut scopes = BTreeMap::new();
    for role in va_core::knowledge::Role::all() {
        scopes.insert(role.as_str().to_string(), roles.role_scope(role.as_str()));
    }
    let mut engine = Engine::new(workspace)
        .with_sandbox_mode(roles.limits.sandbox_mode)
        .with_max_steps(max_steps)
        .with_profile(ExecutionMode::Code, LanguageLens::Auto)
        .with_context_window(ContextWindowConfig::default())
        .with_stagnation_policy(StagnationPolicy::EscalateTournament)
        .with_deadline(Duration::from_millis(run_timeout_ms))
        // Production configuration: real runs capture a gate
        // baseline (ADR-118), which also arms the edit-time
        // compile check (ADR-130). Eval measuring a
        // baseline-less engine would not measure the shipped
        // harness.
        .with_gate_baseline(crate::baseline::GateBaselineSetting::Auto)
        .with_gate_exclude_packages(roles.limits.gate_exclude_packages.clone())
        .with_tool_scopes(scopes);
    let mut session = Session::new();
    let started = Instant::now();
    let outcome = engine.run(&mut session, &mut planner);
    let wall_ms = started.elapsed().as_millis() as u64;
    if let Some(handle) = fake_router {
        // The script thread exits when the script is consumed or the
        // listener errors; do not join a thread that may still be
        // waiting for a call the run never made.
        drop(handle);
    }
    let stats = engine.stats().clone();
    let usage = planner.prompt_usage().clone();
    let total = planner.prompt_usage_total();
    let (engine_ok, stop_reason, engine_category, error) = match &outcome {
        Ok(_) => (true, StopReason::Complete, None, None),
        Err(e) => (
            false,
            e.stop_reason().0,
            Some(e.failure_category()),
            Some(e.to_string()),
        ),
    };

    let check = run_check(fixture, workspace);
    Ok(EvalRunReport {
        fixture: fixture.name.clone(),
        attempt,
        passed: check.passed,
        engine_ok,
        stop_reason,
        failure_category: FailureCategory::for_eval_attempt(
            check.passed,
            engine_ok,
            stats.patches_applied,
            engine_category,
        ),
        steps: stats.steps,
        patches: stats.patches_applied,
        verifications: stats.verifications_run,
        judge_rejections: stats.judge_rejections,
        boss_plans: planner.boss_plan_count(),
        completion_reviews: planner.completion_review_counts().0,
        completion_review_rejections: planner.completion_review_counts().1,
        deterministic_rejection_reviews: planner.deterministic_rejection_counts().0,
        deterministic_rejection_items: planner.deterministic_rejection_counts().1,
        deterministic_rejection_repeats: planner.deterministic_rejection_counts().2,
        deterministic_rejection_escalations: planner.deterministic_rejection_counts().3,
        deterministic_rejection_no_candidate_repeats: planner.deterministic_rejection_counts().4,
        graph_queries: planner.orientation_counts().0,
        code_reads: planner.orientation_counts().1,
        duplicate_orientation: planner.duplicate_orientation_count(),
        finder_calls: planner.finder_counts().0,
        finder_verified: planner.finder_counts().1,
        finder_dropped: planner.finder_counts().2,
        slice_specs_declared: planner.slice_spec_counts().0,
        slice_specs_nonstandard_retry: planner.slice_spec_counts().1,
        meter_boss_lines: planner.meter_counts().0,
        meter_escalation_lines: planner.meter_counts().1,
        meter_coder_lines: planner.meter_counts().2,
        atomic_steps: planner.atomic_step_count(),
        parallel_steps: planner.parallel_step_count(),
        test_selected: planner.last_test_selection().map(|d| d.0).unwrap_or(0),
        test_total: planner.last_test_selection().map(|d| d.1).unwrap_or(0),
        test_selection_reason: planner
            .last_test_selection()
            .map(|d| d.2.clone())
            .unwrap_or_default(),
        model_calls: total.calls,
        prompt_bytes: total.prompt_bytes(),
        system_bytes: total.system_bytes,
        user_bytes: total.user_bytes,
        completion_bytes: total.completion_bytes,
        usage_by_role: usage,
        code_tier: planner.role_tier("code"),
        edit_format: planner.code_edit_format().as_str().to_string(),
        patch_attempts: stats.patch_attempts,
        patch_apply_failures: stats.patch_apply_failures,
        rewrites_applied: stats.rewrites_applied,
        hashline_applied: stats.hashline_applied,
        envelope_repairs: planner.well_formedness_counts().0,
        json_extractions: planner.well_formedness_counts().1,
        protocol_terminations: planner.protocol_termination_count(),
        early_exit: !check.passed && total.calls < EARLY_EXIT_MAX_CALLS,
        cost_micros: planner.total_cost_micros(),
        wall_ms,
        check_exit: check.exit,
        check_output_tail: check.output_tail,
        error,
        workspace: workspace.display().to_string(),
    })
}

struct CheckOutcome {
    passed: bool,
    exit: Option<i32>,
    output_tail: String,
}

/// Programs a check command invokes: every simple command
/// the shared invoked-command reader binds (keywords,
/// wrappers, redirections, comments, and a shell `-c` script
/// read as the shell reads them), plus every command inside
/// a `$(...)` or backtick substitution, which the shell runs
/// however deeply it is quoted. A substitution spelled inside
/// single quotes or a comment is pattern data and invokes
/// nothing (ADR-144), arithmetic `$((...))` invokes nothing
/// itself, and a function the command defines is not a
/// program the PATH must provide.
fn check_programs(command: &str) -> Vec<String> {
    check_programs_inner(command, 0, &[])
}

fn check_programs_inner(command: &str, depth: u8, inherited: &[String]) -> Vec<String> {
    if depth > 8 {
        return Vec::new();
    }
    let mut defined: Vec<String> = inherited.to_vec();
    for name in defined_functions(command) {
        if !defined.contains(&name) {
            defined.push(name);
        }
    }
    let mut programs: Vec<String> = crate::baseline::invoked_commands(command, 0)
        .iter()
        .filter_map(|argv| argv.first())
        .filter(|program| !defined.contains(program))
        .cloned()
        .collect();
    for script in substitution_scripts(command) {
        programs.extend(check_programs_inner(&script, depth + 1, &defined));
    }
    programs
}

/// Function names a command defines (`name() { ...; }`,
/// `function name { ...; }`), read outside quotes and
/// comments so a quoted mention defines nothing.
fn defined_functions(command: &str) -> Vec<String> {
    let chars: Vec<char> = command.chars().collect();
    let mut masked = chars.clone();
    let mut quote: Option<char> = None;
    let mut comment = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if comment {
            if c == '\n' {
                comment = false;
            } else {
                masked[i] = ' ';
            }
            i += 1;
            continue;
        }
        match quote {
            Some('\'') => {
                masked[i] = ' ';
                if c == '\'' {
                    quote = None;
                }
            }
            Some(_) => {
                masked[i] = ' ';
                if c == '\\' && i + 1 < chars.len() {
                    masked[i + 1] = ' ';
                    i += 1;
                } else if c == '"' {
                    quote = None;
                }
            }
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    masked[i] = ' ';
                }
                '\\' => {
                    masked[i] = ' ';
                    if i + 1 < chars.len() && chars[i + 1] != '\n' {
                        masked[i + 1] = ' ';
                        i += 1;
                    }
                }
                '#' if i == 0
                    || matches!(
                        chars[i - 1],
                        ' ' | '\t' | '\r' | '\n' | ';' | '&' | '|' | '(' | ')'
                    ) =>
                {
                    comment = true;
                    masked[i] = ' ';
                }
                _ => {}
            },
        }
        i += 1;
    }
    let identifier = |from: usize| -> Option<(String, usize)> {
        if from >= masked.len() || !(masked[from].is_ascii_alphabetic() || masked[from] == '_') {
            return None;
        }
        let mut end = from + 1;
        while end < masked.len() && (masked[end].is_ascii_alphanumeric() || masked[end] == '_') {
            end += 1;
        }
        Some((masked[from..end].iter().collect(), end))
    };
    let mut defined = Vec::new();
    let mut i = 0;
    while i < masked.len() {
        let Some((name, end)) = identifier(i) else {
            i += 1;
            continue;
        };
        let mut next = end;
        while next < masked.len() && matches!(masked[next], ' ' | '\t') {
            next += 1;
        }
        if name == "function" {
            if let Some((defined_name, _)) = identifier(next) {
                if !defined.contains(&defined_name) {
                    defined.push(defined_name);
                }
            }
        } else if masked.get(next) == Some(&'(')
            && masked.get(next + 1) == Some(&')')
            && !defined.contains(&name)
        {
            defined.push(name);
        }
        i = end;
    }
    defined
}

/// The scripts inside a command's `$(...)` and backtick
/// substitutions, outermost first. Single-quoted and
/// commented spellings are data; a substitution inside
/// double quotes or inside another substitution still runs,
/// and the recursion in [`check_programs_inner`] reads the
/// nested ones from the extracted script.
fn substitution_scripts(command: &str) -> Vec<String> {
    let chars: Vec<char> = command.chars().collect();
    let mut scripts = Vec::new();
    let mut quote: Option<char> = None;
    let mut comment = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if comment {
            if c == '\n' {
                comment = false;
            }
            i += 1;
            continue;
        }
        match quote {
            Some('\'') => {
                if c == '\'' {
                    quote = None;
                }
                i += 1;
            }
            Some(_) => {
                if c == '\\'
                    && chars
                        .get(i + 1)
                        .is_some_and(|next| matches!(next, '$' | '`' | '"' | '\\' | '\n'))
                {
                    i += 2;
                } else if c == '"' {
                    quote = None;
                    i += 1;
                } else if c == '$' && chars.get(i + 1) == Some(&'(') {
                    i = take_substitution(&chars, i, &mut scripts);
                } else if c == '`' {
                    i = take_backtick(&chars, i, &mut scripts);
                } else {
                    i += 1;
                }
            }
            None => match c {
                '\\' => i += 2,
                '\'' | '"' => {
                    // `$'...'` is ANSI-C quoting: backslash
                    // escapes inside it, and nothing in it runs.
                    if c == '\'' && i > 0 && chars[i - 1] == '$' {
                        i += 1;
                        while i < chars.len() {
                            if chars[i] == '\\' {
                                i += 2;
                            } else if chars[i] == '\'' {
                                i += 1;
                                break;
                            } else {
                                i += 1;
                            }
                        }
                    } else {
                        quote = Some(c);
                        i += 1;
                    }
                }
                '#' if i == 0
                    || matches!(
                        chars[i - 1],
                        ' ' | '\t' | '\r' | '\n' | ';' | '&' | '|' | '(' | ')'
                    ) =>
                {
                    comment = true;
                    i += 1;
                }
                '$' if chars.get(i + 1) == Some(&'(') => {
                    i = take_substitution(&chars, i, &mut scripts);
                }
                '`' => {
                    i = take_backtick(&chars, i, &mut scripts);
                }
                _ => i += 1,
            },
        }
    }
    scripts
}

/// At a `$(`: arithmetic `$((...))` invokes nothing itself,
/// so scanning continues inside it for a nested substitution;
/// a command substitution's script is recorded whole and
/// scanning resumes after its closing parenthesis. Returns
/// the next index to scan.
fn take_substitution(chars: &[char], start: usize, scripts: &mut Vec<String>) -> usize {
    if chars.get(start + 2) == Some(&'(') {
        return start + 2;
    }
    let mut depth = 1usize;
    let mut quote: Option<char> = None;
    let mut i = start + 2;
    while i < chars.len() {
        let c = chars[i];
        match quote {
            Some('\'') => {
                if c == '\'' {
                    quote = None;
                }
                i += 1;
            }
            Some(_) => {
                if c == '\\' {
                    i += 2;
                } else {
                    if c == '"' {
                        quote = None;
                    }
                    i += 1;
                }
            }
            None => match c {
                '\\' => i += 2,
                '\'' | '"' => {
                    quote = Some(c);
                    i += 1;
                }
                '(' => {
                    depth += 1;
                    i += 1;
                }
                ')' => {
                    depth -= 1;
                    i += 1;
                    if depth == 0 {
                        scripts.push(chars[start + 2..i - 1].iter().collect());
                        return i;
                    }
                }
                _ => i += 1,
            },
        }
    }
    // Unterminated: malformed shell, nothing provably runs.
    chars.len()
}

/// At a backtick: record the script up to the closing
/// backtick, with the shell's backslash escapes inside it
/// (`\$`, `` \` ``, `\\`) read through. Returns the next
/// index to scan.
fn take_backtick(chars: &[char], start: usize, scripts: &mut Vec<String>) -> usize {
    let mut script = String::new();
    let mut i = start + 1;
    while i < chars.len() {
        match chars[i] {
            '`' => {
                scripts.push(script);
                return i + 1;
            }
            '\\' if chars
                .get(i + 1)
                .is_some_and(|next| matches!(next, '$' | '`' | '\\')) =>
            {
                script.push(chars[i + 1]);
                i += 2;
            }
            c => {
                script.push(c);
                i += 1;
            }
        }
    }
    chars.len()
}

/// Whether `path` is a file the shell can execute: a regular
/// file carrying an execute bit where the platform has one.
/// A non-executable namesake on PATH is not a resolution;
/// the shell reports permission denied, not a run.
fn executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

/// Whether `program` resolves the way the check shell would
/// find it: a shell builtin needs no file, an absolute path
/// must be executable as written, and a bare name must be
/// executable in some `PATH` directory. A workspace-relative
/// path (`./check.sh`, `scripts/check.sh`) is the seed's or
/// the task's to provide inside the attempt workspace, so
/// the preflight cannot prove it missing and does not refuse
/// it; the check itself still fails honestly if it is absent.
fn program_resolves(program: &str, path: Option<&std::ffi::OsStr>) -> bool {
    // The `sh` builtins a check command can invoke with no
    // PATH at all, `printf` and `[` included.
    const BUILTINS: &[&str] = &[
        ":", ".", "[", "alias", "bg", "break", "builtin", "cd", "command", "continue", "echo",
        "eval", "exec", "exit", "export", "false", "fc", "fg", "getopts", "hash", "jobs", "kill",
        "local", "printf", "pwd", "read", "readonly", "return", "set", "shift", "test", "times",
        "trap", "true", "type", "ulimit", "umask", "unalias", "unset", "wait",
    ];
    if BUILTINS.contains(&program) {
        return true;
    }
    if program.contains('/') {
        let path = Path::new(program);
        return !path.is_absolute() || executable_file(path);
    }
    let Some(path) = path else {
        return false;
    };
    // ADR-221: a relative PATH entry resolves against the
    // attempt workspace; it is not on the child PATH and
    // must not make a planted namesake look resolvable.
    std::env::split_paths(path)
        .filter(|dir| dir.is_absolute())
        .any(|dir| executable_file(&dir.join(program)))
}

/// Refuse the eval before any attempt when a fixture check names a
/// program the scrubbed check environment cannot resolve. The
/// check shell runs with the child `PATH` (ADR-087/168/221:
/// absolute inherited entries plus toolchain bin directories),
/// so resolving against it here is the same lookup the check
/// would do — only earlier, before model calls are spent.
/// Windows `cmd` resolution (PATHEXT, builtins) is not modelled;
/// the preflight is Unix-only and a no-op there.
fn preflight_check_programs(
    fixtures: &[Fixture],
    path: Option<&std::ffi::OsStr>,
) -> Result<(), String> {
    if cfg!(windows) {
        return Ok(());
    }
    for fixture in fixtures {
        for program in check_programs(&fixture.check_command) {
            if !program_resolves(&program, path) {
                return Err(format!(
                    "eval preflight: fixture `{}` check command `{}` needs `{program}`, \
                     which the check shell cannot resolve; fix PATH (the check \
                     environment inherits it) or the check command and re-run — \
                     no attempts were run",
                    fixture.name, fixture.check_command
                ));
            }
        }
    }
    Ok(())
}

/// Run the fixture's deterministic check in the attempt workspace.
/// The command is fixture data from this repo, run through the
/// platform shell exactly as written; a timeout kills it and fails
/// the attempt (a hanging check is a failed check, never a pass).
///
/// Bounded capture (ADR-184, mirroring the sandbox executor's
/// ADR-129 shape, which this path never got): output drains are
/// capped so a spewing check cannot OOM the eval, the child runs
/// in its own process group on Unix so a timeout kills the tree
/// (shell + cargo + test binaries), and pipe collection waits a
/// short grace instead of joining a drain thread whose pipe a
/// surviving grandchild holds open forever. Overflow or
/// incomplete capture fails the attempt stated, never passes on
/// a prefix.
fn run_check(fixture: &Fixture, workspace: &Path) -> CheckOutcome {
    const STDOUT_CAP: usize = 4 * 1024 * 1024;
    const STDERR_CAP: usize = 256 * 1024;
    // ADR-221: the resolved absolute shell, never a bare
    // name a planted `./sh` in the attempt workspace could
    // answer for through a relative PATH entry.
    let mut command = if cfg!(windows) {
        let mut c = std::process::Command::new(va_core::trusted_program("cmd"));
        c.arg("/C").arg(&fixture.check_command);
        c
    } else {
        let mut c = std::process::Command::new(va_core::trusted_program("sh"));
        c.arg("-c").arg(&fixture.check_command);
        c
    };
    command
        .current_dir(workspace)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    va_core::process::quiet_command(&mut command);
    // ADR-087: fixture checks run with the allowlist env only.
    va_core::process::scrub_env(&mut command);
    va_core::own_process_group(&mut command);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            return CheckOutcome {
                passed: false,
                exit: None,
                output_tail: format!("check command could not start: {e}"),
            }
        }
    };
    // ADR-234: a terminating signal to the eval kills the
    // check tree instead of orphaning it.
    let _tree_guard = va_core::guard_child_tree(&child);
    // Drain both pipes on threads so a chatty check cannot
    // deadlock against a full pipe while we poll for exit;
    // keep only the capped prefix and count the rest.
    let drain = |pipe: Option<Box<dyn std::io::Read + Send>>, cap: usize| {
        let (tx, rx) = std::sync::mpsc::channel::<(Vec<u8>, u64)>();
        std::thread::spawn(move || {
            let mut kept: Vec<u8> = Vec::new();
            let mut total: u64 = 0;
            if let Some(mut pipe) = pipe {
                let mut chunk = [0u8; 8192];
                loop {
                    match va_core::process::read_retry_interrupted(&mut pipe, &mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            total += n as u64;
                            if kept.len() < cap {
                                let take = (cap - kept.len()).min(n);
                                kept.extend_from_slice(&chunk[..take]);
                            }
                        }
                    }
                }
            }
            let _ = tx.send((kept, total));
        });
        rx
    };
    let stdout_rx = drain(
        child
            .stdout
            .take()
            .map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
        STDOUT_CAP,
    );
    let stderr_rx = drain(
        child
            .stderr
            .take()
            .map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
        STDERR_CAP,
    );
    let deadline = Instant::now()
        .checked_add(Duration::from_millis(fixture.check_timeout_ms))
        .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));
    let mut timed_out = false;
    let exit = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    va_core::kill_child_tree(&mut child);
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                // ADR-233: a wait failure is not a licence
                // to leave the tree running.
                va_core::kill_child_tree(&mut child);
                let _ = child.wait();
                break None;
            }
        }
    };
    // Bounded collection: pipes normally EOF at once after exit
    // or group kill; a surviving grandchild can hold them open,
    // so wait a grace and mark the capture incomplete.
    let collect = |rx: std::sync::mpsc::Receiver<(Vec<u8>, u64)>| match rx
        .recv_timeout(Duration::from_secs(1))
    {
        Ok(pair) => (pair.0, pair.1, true),
        Err(_) => (Vec::new(), 0, false),
    };
    let (stdout_bytes, stdout_total, stdout_complete) = collect(stdout_rx);
    let (stderr_bytes, _stderr_total, stderr_complete) = collect(stderr_rx);
    let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
    let overflow = stdout_total > STDOUT_CAP as u64;
    let incomplete = !stdout_complete || !stderr_complete;
    let mut passed = exit == Some(0) && !timed_out && !overflow && !incomplete;
    if let Some(needle) = &fixture.check_stdout_contains {
        passed = passed && stdout.contains(needle.as_str());
    }
    if let Some(expected) = &fixture.check_stdout_exact {
        passed = passed && stdout.trim() == expected.trim();
    }
    let mut combined = format!("{stdout}{stderr}");
    if timed_out {
        combined.push_str(&format!(
            "\n[check timed out after {} ms and was killed]",
            fixture.check_timeout_ms
        ));
    }
    if overflow {
        combined.push_str(&format!(
            "\n[check stdout was {stdout_total} bytes, over the {STDOUT_CAP}-byte capture cap; attempt failed closed]"
        ));
    }
    if incomplete {
        combined.push_str(
            "\n[check output pipes stayed open past the collection grace; capture incomplete, attempt failed closed]",
        );
    }
    let tail_start = combined.len().saturating_sub(2000);
    let mut start = tail_start;
    while start < combined.len() && !combined.is_char_boundary(start) {
        start += 1;
    }
    CheckOutcome {
        passed,
        exit,
        output_tail: combined[start..].to_string(),
    }
}

/// Serve scripted model replies on an ephemeral localhost port: one
/// chat-completion response per accepted connection, in order. Past
/// the end of the script the answer is HTTP 400 (not retried, not
/// fallback-eligible), so an under-scripted attempt aborts with the
/// script exhaustion named in its error instead of hanging.
fn serve_script(script: Vec<String>) -> (u16, std::thread::JoinHandle<()>) {
    use std::io::{Read, Write};
    let listener =
        std::net::TcpListener::bind("127.0.0.1:0").expect("bind fake Router for eval script");
    let port = listener.local_addr().expect("fake Router addr").port();
    let handle = std::thread::spawn(move || {
        let mut replies = script.into_iter();
        loop {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            // Bounded request read (ADR-184): the fake Router
            // listens on loopback, so any local process can
            // connect; an unbounded head or a declared
            // content-length must not size an allocation or
            // hold the thread forever.
            let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while stream.read(&mut byte).unwrap_or(0) == 1 {
                head.push(byte[0]);
                if head.len() > 64 * 1024 {
                    return;
                }
                if head.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            let head_text = String::from_utf8_lossy(&head).to_string();
            let content_len = head_text
                .lines()
                .find_map(|l| {
                    l.split_once(':')
                        .filter(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"))
                        .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                })
                .unwrap_or(0);
            if content_len > 16 * 1024 * 1024 {
                return;
            }
            let mut body_buf = vec![0u8; content_len];
            let _ = stream.read_exact(&mut body_buf);
            let (status, body) = match replies.next() {
                Some(content) => (
                    200,
                    serde_json::json!({
                        "choices": [{"message": {"content": content}}],
                        "model": "offline-script"
                    })
                    .to_string(),
                ),
                None => (
                    400,
                    serde_json::json!({
                        "error": {"message": "eval offline script exhausted"}
                    })
                    .to_string(),
                ),
            };
            let response = format!(
                "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                if status == 200 { "OK" } else { "Bad Request" },
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            if status != 200 {
                return;
            }
        }
    });
    (port, handle)
}

/// Human summary: one line per fixture, then the aggregate. The
/// JSON report carries everything; this is the glanceable shape.
pub fn render_human(report: &EvalReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "harness eval: {} fixture(s), {} run(s), {} passed ({:.0}%)\n",
        report.fixture_count,
        report.run_count,
        report.passes,
        report.pass_rate * 100.0
    ));
    for fixture in &report.fixtures {
        out.push_str(&format!(
            "  {:<24} {:<12} {}/{} pass  steps {:.1}  calls {:.1}  prompt {:.0} B  wall {:.0} ms\n",
            fixture.name,
            fixture.kind,
            fixture.passes,
            fixture.runs.len(),
            fixture.mean_steps,
            fixture.mean_model_calls,
            fixture.mean_prompt_bytes,
            fixture.mean_wall_ms
        ));
        for run in &fixture.runs {
            if !run.passed {
                out.push_str(&format!(
                    "    attempt {} FAILED category={} stop={} engine_ok={} check_exit={:?}{}\n",
                    run.attempt,
                    run.failure_category
                        .map(|c| c.as_str())
                        .unwrap_or("unclassified"),
                    run.stop_reason.as_str(),
                    run.engine_ok,
                    run.check_exit,
                    run.error
                        .as_deref()
                        .map(|e| format!(" error={e}"))
                        .unwrap_or_default()
                ));
            }
        }
    }
    out.push_str(&format!(
        "  total: {} steps, {} patches, {} model calls, {} prompt bytes, {} completion bytes, {} ms\n",
        report.total_steps,
        report.total_patches,
        report.total_model_calls,
        report.total_prompt_bytes,
        report.total_completion_bytes,
        report.total_wall_ms
    ));
    match report.prompt_bytes_per_pass {
        Some(per_pass) => out.push_str(&format!("  prompt bytes per pass: {per_pass:.0}\n")),
        None => out.push_str("  prompt bytes per pass: n/a (no passes)\n"),
    }
    let attempts: u64 = report
        .fixtures
        .iter()
        .flat_map(|f| &f.runs)
        .map(|r| r.patch_attempts as u64)
        .sum();
    let apply_failures: u64 = report
        .fixtures
        .iter()
        .flat_map(|f| &f.runs)
        .map(|r| r.patch_apply_failures as u64)
        .sum();
    let repairs: u64 = report
        .fixtures
        .iter()
        .flat_map(|f| &f.runs)
        .map(|r| (r.envelope_repairs + r.json_extractions) as u64)
        .sum();
    if attempts > 0 {
        // ADR-145: name the dispatched format(s) and the
        // landed mix beside the rate, so a hashline A/B run
        // reads as one line against the block/whole-file run.
        let mut formats: Vec<String> = Vec::new();
        for run in report.fixtures.iter().flat_map(|f| &f.runs) {
            if !run.edit_format.is_empty() && !formats.contains(&run.edit_format) {
                formats.push(run.edit_format.clone());
            }
        }
        let rewrites: u64 = report
            .fixtures
            .iter()
            .flat_map(|f| &f.runs)
            .map(|r| r.rewrites_applied as u64)
            .sum();
        let hashline: u64 = report
            .fixtures
            .iter()
            .flat_map(|f| &f.runs)
            .map(|r| r.hashline_applied as u64)
            .sum();
        out.push_str(&format!(
            "  edit well-formedness: {}/{} patch attempts landed ({:.1}%), {} envelope repairs/extractions, format {}, landed mix {} rewrites / {} hashline\n",
            attempts - apply_failures,
            attempts,
            100.0 * (attempts - apply_failures) as f64 / attempts as f64,
            repairs,
            if formats.is_empty() { "unknown".to_string() } else { formats.join("+") },
            rewrites,
            hashline
        ));
    }
    // ADR-146: finder usage beside the other orientation
    // numbers, so a run where the Boss searched is visible and
    // a dropped-claim rate is never inferred from pass rates.
    let finder_calls: u64 = report
        .fixtures
        .iter()
        .flat_map(|f| &f.runs)
        .map(|r| r.finder_calls as u64)
        .sum();
    if finder_calls > 0 {
        let finder_verified: u64 = report
            .fixtures
            .iter()
            .flat_map(|f| &f.runs)
            .map(|r| r.finder_verified as u64)
            .sum();
        let finder_dropped: u64 = report
            .fixtures
            .iter()
            .flat_map(|f| &f.runs)
            .map(|r| r.finder_dropped as u64)
            .sum();
        out.push_str(&format!(
            "  finder: {finder_calls} search call(s), {finder_verified} location(s) verified, {finder_dropped} claim(s) dropped by verification\n"
        ));
    }
    // ADR-147: declared slice specs beside the other
    // mechanism counters, so spec use (and non-standard
    // retry policies) is measured, not inferred.
    let specs_declared: u64 = report
        .fixtures
        .iter()
        .flat_map(|f| &f.runs)
        .map(|r| r.slice_specs_declared as u64)
        .sum();
    if specs_declared > 0 {
        let specs_nonstandard: u64 = report
            .fixtures
            .iter()
            .flat_map(|f| &f.runs)
            .map(|r| r.slice_specs_nonstandard_retry as u64)
            .sum();
        out.push_str(&format!(
            "  slice specs: {specs_declared} declared by the Boss, {specs_nonstandard} with a non-standard retry policy\n"
        ));
    }
    // ADR-148: meter exposure beside the other mechanism
    // counters, so a pass-rate move is never attributed to
    // a meter that was not shown.
    let meter_boss: u64 = report
        .fixtures
        .iter()
        .flat_map(|f| &f.runs)
        .map(|r| r.meter_boss_lines as u64)
        .sum();
    let meter_escalation: u64 = report
        .fixtures
        .iter()
        .flat_map(|f| &f.runs)
        .map(|r| r.meter_escalation_lines as u64)
        .sum();
    let meter_coder: u64 = report
        .fixtures
        .iter()
        .flat_map(|f| &f.runs)
        .map(|r| r.meter_coder_lines as u64)
        .sum();
    if meter_boss + meter_escalation + meter_coder > 0 {
        out.push_str(&format!(
            "  run meter: {meter_boss} boss replan(s), {meter_escalation} escalation(s), {meter_coder} coder permission line(s)\n"
        ));
    }
    // ADR-178: always printed, zeros included — a missing
    // line is what made ADR-176 unobservable in wave 91; an
    // explicit zero is a measurement, not an absence.
    out.push_str(&format!(
        "  boss/review: {} boss plan(s), {} completion review(s), {} rejection(s); deterministic rejections: {} review(s), {} item(s), {} repeat(s), {} escalation(s), {} repeat(s) without candidate\n",
        report.total_boss_plans,
        report.total_completion_reviews,
        report.total_completion_review_rejections,
        report.total_deterministic_rejection_reviews,
        report.total_deterministic_rejection_items,
        report.total_deterministic_rejection_repeats,
        report.total_deterministic_rejection_escalations,
        report.total_deterministic_rejection_no_candidate_repeats
    ));
    out.push_str(&format!(
        "  early exit: {}/{} attempts failed in <{} calls ({:.1}%), {} protocol-terminated, {} protocol-termination replies\n",
        report.early_exit_attempts,
        report.run_count,
        EARLY_EXIT_MAX_CALLS,
        report.early_exit_rate * 100.0,
        report.protocol_terminated_attempts,
        report.total_protocol_terminations
    ));
    let reasons: Vec<String> = report
        .stop_reasons
        .iter()
        .map(|(reason, count)| format!("{reason}={count}"))
        .collect();
    out.push_str(&format!("  stop reasons: {}\n", reasons.join(", ")));
    // ADR-157: the failure-class histogram over failed
    // attempts — which class is eating the pass rate, in one
    // line. Omitted when nothing failed (or an old report).
    if !report.failure_categories.is_empty() {
        let categories: Vec<String> = report
            .failure_categories
            .iter()
            .map(|(category, count)| format!("{category}={count}"))
            .collect();
        out.push_str(&format!(
            "  failure categories (failed attempts): {}\n",
            categories.join(", ")
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patcher::segment_blocks;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va-eval-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    const SEED_LIB: &str = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn it_works() {\n        assert_eq!(add(2, 2), 4);\n    }\n}\n";

    /// Write one greet fixture (seed + fixture.json) under `root`.
    fn write_greet_fixture(root: &Path) {
        let fixture = root.join("greet-fn");
        std::fs::create_dir_all(fixture.join("seed/src")).unwrap();
        std::fs::write(
            fixture.join("seed/Cargo.toml"),
            "[package]\nname = \"greet\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::write(fixture.join("seed/src/lib.rs"), SEED_LIB).unwrap();
        std::fs::write(
            fixture.join("fixture.json"),
            serde_json::json!({
                "kind": "add-feature",
                "task": "Add a greet function.",
                "check": {"command": "cargo test --quiet && grep -q 'pub fn greet' src/lib.rs"},
                "max_steps": 20,
                "run_timeout_ms": 120000
            })
            .to_string(),
        )
        .unwrap();
    }

    /// The scripted Boss/Code/review replies that solve greet-fn.
    fn greet_script() -> Vec<String> {
        let blocks = segment_blocks(SEED_LIB);
        let short = |b: &crate::patcher::Block| format!("{:04X}", (b.hash >> 48) as u16);
        let add_plus_greet = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\npub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}";
        let tests_tail = "    #[test]\n    fn it_works() {\n        assert_eq!(add(2, 2), 4);\n    }\n\n    #[test]\n    fn greet_returns_hello() {\n        assert_eq!(greet(\"World\"), \"Hello, World!\");\n    }\n}";
        let code = format!(
            "{{\"patches\":[{{\"file\":\"src/lib.rs\",\"target_hash\":\"{s0}\",\"replacement\":{r0}}},{{\"file\":\"src/lib.rs\",\"target_hash\":\"{s1}\",\"replacement\":{r1}}}],\"done\":false,\"abort\":null}}",
            s0 = short(&blocks[0]),
            r0 = serde_json::to_string(add_plus_greet).unwrap(),
            s1 = short(&blocks[2]),
            r1 = serde_json::to_string(tests_tail).unwrap(),
        );
        vec![
            "{\"files\":[\"src/lib.rs\"],\"verify\":\"cargo check --all-targets\",\"done\":false}"
                .to_string(),
            code,
            "{\"complete\":true,\"missing\":[]}".to_string(),
        ]
    }

    #[test]
    fn offline_scripted_fixture_runs_end_to_end_and_measures_prompt_bytes() {
        // The CI shape: no network, no model — the runner, the real
        // engine, the check command, and the prompt counter all
        // exercised against a scripted fake Router.
        let root = temp_dir("offline-e2e");
        write_greet_fixture(&root);
        let fixtures = load_fixtures(&root).expect("fixture loads");
        assert_eq!(fixtures.len(), 1);
        let mut options = EvalOptions::new(AgentRoles::default());
        options.offline_script = Some(greet_script());
        options.work_root = Some(root.clone());
        let report = run_eval(&fixtures, &options).expect("eval runs");
        assert_eq!(report.run_count, 1);
        assert_eq!(report.passes, 1, "report: {}", render_human(&report));
        let run = &report.fixtures[0].runs[0];
        assert!(run.passed && run.engine_ok);
        assert_eq!(run.stop_reason, StopReason::Complete);
        // Boss plan + Code patch + completion review.
        assert_eq!(run.model_calls, 3, "run: {run:?}");
        assert!(run.prompt_bytes > 0);
        assert_eq!(run.prompt_bytes, run.system_bytes + run.user_bytes);
        assert!(run.completion_bytes > 0);
        // Per-role accounting names the roles that actually called.
        assert!(run.usage_by_role.contains_key("boss"));
        assert!(run.usage_by_role.contains_key("code"));
        assert_eq!(report.prompt_bytes_per_pass, Some(run.prompt_bytes as f64));
        assert_eq!(report.stop_reasons.get("complete"), Some(&1));
        // ADR-157: a passing attempt carries no failure label
        // and the failed-only histogram stays empty.
        assert_eq!(run.failure_category, None);
        assert!(report.failure_categories.is_empty());
        // The attempt workspace was cleaned up.
        assert!(!Path::new(&run.workspace).exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn deterministic_rejection_is_reported_per_attempt() {
        // ADR-178: wave 91's eval could not show an ADR-176
        // rejection/escalation at all (only judge_rejections +
        // meter). Script: Boss plans, coder says done without
        // the demanded quoted literal, reviewer accepts but
        // the deterministic literal check overrides and
        // rejects; replan, real patch, accepting review. The
        // attempt must carry the deterministic counts and the
        // logical Boss calls beside the wire calls.
        let root = temp_dir("deterministic-report");
        write_greet_fixture(&root);
        std::fs::write(
            root.join("greet-fn/fixture.json"),
            serde_json::json!({
                "kind": "add-feature",
                "task": "Add a greet function returning `\"Hello, {}!\"` with the name substituted.",
                "check": {"command": "cargo test --quiet && grep -q 'pub fn greet' src/lib.rs"},
                "max_steps": 20,
                "run_timeout_ms": 120000
            })
            .to_string(),
        )
        .unwrap();
        let fixtures = load_fixtures(&root).unwrap();
        let greet = greet_script();
        let mut options = EvalOptions::new(AgentRoles::default());
        options.offline_script = Some(vec![
            greet[0].clone(),
            "{\"done\":true}".to_string(),
            greet[2].clone(),
            greet[0].clone(),
            greet[1].clone(),
            greet[2].clone(),
        ]);
        options.work_root = Some(root.clone());
        let report = run_eval(&fixtures, &options).expect("eval runs");
        let run = &report.fixtures[0].runs[0];
        assert!(run.passed, "report: {}", render_human(&report));
        assert_eq!(run.boss_plans, 2, "run: {run:?}");
        assert_eq!(run.completion_reviews, 2, "run: {run:?}");
        assert_eq!(run.completion_review_rejections, 1, "run: {run:?}");
        assert_eq!(run.deterministic_rejection_reviews, 1, "run: {run:?}");
        assert!(run.deterministic_rejection_items >= 1, "run: {run:?}");
        assert_eq!(run.deterministic_rejection_repeats, 0, "run: {run:?}");
        assert_eq!(run.deterministic_rejection_escalations, 0, "run: {run:?}");
        assert_eq!(
            run.deterministic_rejection_no_candidate_repeats, 0,
            "run: {run:?}"
        );
        assert_eq!(report.total_boss_plans, 2);
        assert_eq!(report.total_deterministic_rejection_reviews, 1);
        assert!(
            render_human(&report).contains(
                "boss/review: 2 boss plan(s), 2 completion review(s), 1 rejection(s); deterministic rejections: 1 review(s)"
            ),
            "human: {}",
            render_human(&report)
        );
        // Old reports (fields absent) still deserialize as zero.
        let mut value = serde_json::to_value(&report).unwrap();
        value.as_object_mut().unwrap().remove("total_boss_plans");
        value["fixtures"][0]["runs"][0]
            .as_object_mut()
            .unwrap()
            .remove("deterministic_rejection_reviews");
        let old: EvalReport = serde_json::from_value(value).unwrap();
        assert_eq!(old.total_boss_plans, 0);
        assert_eq!(old.fixtures[0].runs[0].deterministic_rejection_reviews, 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn checkpoint_writes_partial_report_after_each_attempt() {
        // ADR-158: --out is a per-attempt checkpoint. After the
        // eval the file holds the last partial write (the final
        // report is the caller's to write over it); a crash
        // mid-eval would leave exactly this shape.
        let root = temp_dir("checkpoint");
        write_greet_fixture(&root);
        let fixtures = load_fixtures(&root).unwrap();
        let checkpoint = root.join("report.json");
        let mut options = EvalOptions::new(AgentRoles::default());
        options.offline_script = Some(greet_script());
        options.work_root = Some(root.clone());
        options.checkpoint_path = Some(checkpoint.clone());
        let report = run_eval(&fixtures, &options).expect("eval runs");
        assert!(!report.partial);
        let saved: EvalReport =
            serde_json::from_str(&std::fs::read_to_string(&checkpoint).unwrap()).unwrap();
        assert!(saved.partial, "checkpoint must be marked partial");
        assert_eq!(saved.run_count, 1);
        assert_eq!(saved.passes, 1);
        assert!(!root.join("report.json.tmp").exists(), "no torn temp left");

        // An unwritable checkpoint aborts instead of burning
        // attempts with no durable record.
        let mut options = EvalOptions::new(AgentRoles::default());
        options.offline_script = Some(greet_script());
        options.work_root = Some(root.clone());
        options.checkpoint_path = Some(root.join("no-such-dir/report.json"));
        let err = run_eval(&fixtures, &options).expect_err("checkpoint failure aborts");
        assert!(err.contains("checkpoint"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn under_scripted_attempt_fails_honestly_instead_of_hanging() {
        let root = temp_dir("under-scripted");
        write_greet_fixture(&root);
        let fixtures = load_fixtures(&root).unwrap();
        let mut options = EvalOptions::new(AgentRoles::default());
        // Only the Boss reply: the Code call hits script exhaustion.
        options.offline_script = Some(vec![
            "{\"files\":[\"src/lib.rs\"],\"verify\":\"cargo check --all-targets\",\"done\":false}"
                .to_string(),
        ]);
        options.work_root = Some(root.clone());
        let report = run_eval(&fixtures, &options).expect("eval runs");
        let run = &report.fixtures[0].runs[0];
        assert!(!run.passed, "run: {run:?}");
        assert!(!run.engine_ok);
        assert_eq!(report.prompt_bytes_per_pass, None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn early_exit_and_protocol_termination_are_reported() {
        // ADR-140: a Boss that answers empty plans through its
        // bounded re-prompts ends protocol-terminated in 3 calls
        // — an early exit (<20 calls, failed), reported beside
        // the landed rate with the protocol counts.
        let root = temp_dir("early-exit");
        write_greet_fixture(&root);
        let fixtures = load_fixtures(&root).unwrap();
        let mut options = EvalOptions::new(AgentRoles::default());
        options.offline_script = Some(vec![
            "{\"targets\":[],\"done\":false}".to_string(),
            "{}".to_string(),
            "{\"done\":false}".to_string(),
        ]);
        options.work_root = Some(root.clone());
        let report = run_eval(&fixtures, &options).expect("eval runs");
        let run = &report.fixtures[0].runs[0];
        assert!(!run.passed, "run: {run:?}");
        assert_eq!(run.stop_reason, StopReason::ProtocolTermination);
        assert_eq!(run.model_calls, 3, "run: {run:?}");
        assert!(run.early_exit, "run: {run:?}");
        assert_eq!(run.protocol_terminations, 3);
        assert_eq!(report.early_exit_attempts, 1);
        assert_eq!(report.early_exit_rate, 1.0);
        assert_eq!(report.protocol_terminated_attempts, 1);
        assert_eq!(report.total_protocol_terminations, 3);
        // ADR-157: the failed attempt is labelled and the
        // aggregate sums to the failed total (1).
        assert_eq!(run.failure_category, Some(FailureCategory::Protocol));
        assert_eq!(report.failure_categories.get("protocol"), Some(&1));
        assert_eq!(report.failure_categories.values().sum::<usize>(), 1);
        assert!(
            render_human(&report).contains("failure categories (failed attempts): protocol=1"),
            "human: {}",
            render_human(&report)
        );
        assert!(
            render_human(&report).contains("FAILED category=protocol"),
            "human: {}",
            render_human(&report)
        );
        assert!(
            render_human(&report).contains("early exit: 1/1 attempts failed in <20 calls"),
            "human: {}",
            render_human(&report)
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_fixtures_is_fail_closed() {
        let root = temp_dir("fail-closed");
        // Empty dir refuses.
        assert!(load_fixtures(&root).is_err());
        // A fixture with no seed refuses, naming itself.
        let broken = root.join("broken");
        std::fs::create_dir_all(&broken).unwrap();
        std::fs::write(
            broken.join("fixture.json"),
            "{\"kind\":\"create\",\"task\":\"x\",\"check\":{\"command\":\"true\"}}",
        )
        .unwrap();
        let err = load_fixtures(&root).unwrap_err();
        assert!(err.contains("broken"), "err: {err}");
        // An empty task refuses too.
        std::fs::create_dir_all(broken.join("seed")).unwrap();
        std::fs::write(
            broken.join("fixture.json"),
            "{\"kind\":\"create\",\"task\":\"  \",\"check\":{\"command\":\"true\"}}",
        )
        .unwrap();
        assert!(load_fixtures(&root).unwrap_err().contains("task is empty"));
        // ADR-184 shapes: a typo'd field, an out-of-range
        // timeout (u64::MAX used to panic deadline arithmetic),
        // a vacuous stdout_contains, and an empty kind all
        // refuse instead of loading with silent defaults.
        for (doc, needle) in [
            (
                "{\"kind\":\"create\",\"task\":\"x\",\"check\":{\"command\":\"true\"},\"max_step\":5}",
                "unknown field",
            ),
            (
                "{\"kind\":\"create\",\"task\":\"x\",\"check\":{\"command\":\"true\"},\"check_timeout_ms\":18446744073709551615}",
                "check_timeout_ms",
            ),
            (
                "{\"kind\":\"create\",\"task\":\"x\",\"check\":{\"command\":\"true\",\"stdout_contains\":\"\"}}",
                "stdout_contains",
            ),
            (
                "{\"kind\":\" \",\"task\":\"x\",\"check\":{\"command\":\"true\"}}",
                "kind is empty",
            ),
        ] {
            std::fs::write(broken.join("fixture.json"), doc).unwrap();
            let err = load_fixtures(&root).unwrap_err();
            assert!(err.contains(needle), "want {needle}: {err}");
        }
        // A symlink inside the seed refuses the copy instead of
        // silently seeding a different workspace.
        #[cfg(unix)]
        {
            let seed = broken.join("seed");
            std::os::unix::fs::symlink("/etc/hostname", seed.join("linked.txt")).unwrap();
            let dest = root.join("attempt");
            let err = copy_seed(&seed, &dest).unwrap_err();
            assert!(err.contains("symlink"), "{err}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn misplaced_fixture_files_refuse_instead_of_a_smaller_suite() {
        // ADR-412: load_fixtures states its own contract, that
        // an eval which silently skips a broken fixture
        // measures a different suite than the one reported,
        // but discovery judged only directories and filtered
        // every plain file at the fixtures root out before any
        // error could name it, so a fixture stated as one json
        // file at the root, or as a second json file inside a
        // fixture directory, never entered the suite and the
        // reported pass rate measured fewer fixtures than the
        // author stated. The misplaced-file twins ADR-407 to
        // ADR-411 closed the same shape for overlays,
        // conversations, rules, recipes, and run records.
        let root = temp_dir("misplaced-fixtures");
        write_greet_fixture(&root);
        // A valid fixture beside an unrelated stray still binds.
        std::fs::write(root.join("notes.txt"), "stray\n").unwrap();
        assert_eq!(load_fixtures(&root).unwrap().len(), 1);
        for (rel, needle) in [
            ("new-fixture.json", "new-fixture.json"),
            ("fixture.json", "fixture.json"),
            ("new-fixture.JSON", "new-fixture.JSON"),
            ("new-fixture.json.bak", "new-fixture.json.bak"),
            ("greet-fn/extra.json", "extra.json"),
            ("greet-fn/fixture.JSON", "fixture.JSON"),
            ("greet-fn/fixture.json.bak", "fixture.json.bak"),
        ] {
            if cfg!(windows) && rel == "greet-fn/fixture.JSON" {
                continue;
            }
            std::fs::write(root.join(rel), "{}\n").unwrap();
            let err = load_fixtures(&root).unwrap_err();
            assert!(err.contains(needle), "{rel}: {err}");
            assert!(err.contains("cannot bind"), "{rel}: {err}");
            std::fs::remove_file(root.join(rel)).unwrap();
        }
        assert_eq!(load_fixtures(&root).unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn check_timeout_kills_the_tree_and_spew_fails_closed() {
        // A check whose grandchild holds the output pipe past
        // the timeout used to hang the eval on drain-thread
        // join; a spewing check grew capture without bound.
        let root = temp_dir("check-bounds");
        let fixture = Fixture {
            name: "hang".to_string(),
            kind: "create".to_string(),
            task: "x".to_string(),
            seed_dir: root.clone(),
            check_command: "sleep 30 & wait".to_string(),
            check_stdout_contains: None,
            check_stdout_exact: None,
            max_steps: None,
            run_timeout_ms: None,
            check_timeout_ms: 1000,
        };
        let started = Instant::now();
        let outcome = run_check(&fixture, &root);
        assert!(!outcome.passed);
        assert!(
            outcome.output_tail.contains("timed out"),
            "{}",
            outcome.output_tail
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "check collection hung: {:?}",
            started.elapsed()
        );
        let spew = Fixture {
            check_command: "head -c 6000000 /dev/zero | tr '\\0' 'x'".to_string(),
            check_timeout_ms: 30_000,
            ..fixture.clone()
        };
        let outcome = run_check(&spew, &root);
        assert!(!outcome.passed, "spew must fail closed");
        assert!(
            outcome.output_tail.contains("capture cap"),
            "{}",
            outcome.output_tail
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn repeats_aggregate_and_check_stdout_expectations_decide() {
        // A fixture whose seed already satisfies an exact-stdout
        // check, with a script that says done immediately: repeats
        // aggregate, and the check (not the engine) decides pass.
        let root = temp_dir("repeats");
        let fixture = root.join("already-done");
        std::fs::create_dir_all(fixture.join("seed")).unwrap();
        std::fs::write(fixture.join("seed/hello.txt"), "hello\n").unwrap();
        std::fs::write(
            fixture.join("fixture.json"),
            serde_json::json!({
                "kind": "create",
                "task": "Ensure hello.txt contains hello.",
                "check": {"command": "cat hello.txt", "stdout_exact": "hello"}
            })
            .to_string(),
        )
        .unwrap();
        let fixtures = load_fixtures(&root).unwrap();
        let mut options = EvalOptions::new(AgentRoles::default());
        options.repeats = 2;
        // Boss says done; the gate still runs (canonical check on a
        // non-cargo workspace fails closed) — the engine may not
        // finish ok, but the deterministic check is ground truth.
        options.offline_script = Some(vec!["{\"done\":true}".to_string()]);
        options.work_root = Some(root.clone());
        let report = run_eval(&fixtures, &options).expect("eval runs");
        assert_eq!(report.run_count, 2);
        assert_eq!(report.passes, 2, "report: {}", render_human(&report));
        assert_eq!(report.fixtures[0].pass_rate, 1.0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn check_programs_extracts_segment_leading_programs() {
        assert_eq!(
            check_programs("cargo test --quiet && grep -q 'pub fn greet' src/lib.rs"),
            vec!["cargo", "grep"]
        );
        assert_eq!(
            check_programs("cargo check --all-targets && cargo test && ! grep -rnw 'calc' src/"),
            vec!["cargo", "cargo", "grep"]
        );
        assert_eq!(
            check_programs("FOO=1 ./run.sh; cat out.txt"),
            vec!["./run.sh", "cat"]
        );
        assert_eq!(check_programs("true"), vec!["true"]);
        // Separators inside quotes are pattern data, not segments
        // (ADR-144): a quoted `;` must not invent an empty program.
        assert_eq!(
            check_programs(
                "cargo test --quiet && grep -qF 'assert_eq!(clamp_score(150), 100);' src/lib.rs"
            ),
            vec!["cargo", "grep"]
        );
        // Programs inside command substitutions are invoked
        // too; only the quoted separator is pattern data.
        assert_eq!(
            check_programs("test \"$(cargo run --quiet)\" = \"$(printf 'a;b')\" && grep -q x f"),
            vec!["test", "grep", "cargo", "printf"]
        );
    }

    // The preflight is Unix-only (Windows cmd resolution is not
    // modelled), so its refusal is only asserted off Windows.
    #[cfg(not(windows))]
    #[test]
    fn preflight_refuses_missing_check_toolchain_before_attempts() {
        // Wave 35: an eval launched without cargo on PATH burned
        // all 48 attempts on `cargo: not found`. The preflight
        // must refuse up front, naming the fixture and program.
        let root = temp_dir("preflight");
        write_greet_fixture(&root);
        let fixtures = load_fixtures(&root).unwrap();
        let empty = std::ffi::OsString::from("");
        let err = preflight_check_programs(&fixtures, Some(empty.as_os_str())).unwrap_err();
        assert!(err.contains("greet-fn"), "err: {err}");
        assert!(err.contains("`cargo`"), "err: {err}");
        assert!(err.contains("no attempts were run"), "err: {err}");
        // Builtins resolve with no PATH at all; a real PATH with
        // the toolchain passes.
        assert!(program_resolves("true", None));
        assert!(!program_resolves("cargo", None));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(windows))]
    #[test]
    fn preflight_ignores_relative_path_entries() {
        // ADR-221: a check program resolvable only through
        // a relative PATH entry is not resolvable for the
        // scrubbed check shell (absolute child PATH), so
        // the preflight refuses instead of blessing a
        // planted namesake in the attempt workspace.
        let relative = std::ffi::OsString::from(".:bin:");
        assert!(!program_resolves("cargo", Some(relative.as_os_str())));
    }

    #[test]
    fn repo_fixtures_load_and_cover_observed_failure_shapes() {
        // ADR-144: the shipped fixture set is part of the measuring
        // instrument. Pin its size and the failure-shape fixtures so
        // a fixture cannot silently vanish or stop loading; adding
        // fixtures updates this count deliberately, and existing
        // fixtures stay byte-identical for baseline comparability.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/fixtures");
        let fixtures = load_fixtures(&root).expect("repo fixtures load");
        assert_eq!(fixtures.len(), 24, "fixtures: {fixtures:?}");
        let names: Vec<&str> = fixtures.iter().map(|f| f.name.as_str()).collect();
        for expected in [
            "flag-parsed-not-applied",
            "fix-clamp-no-test-weakening",
            "fix-blocked-comment-stub",
            "refactor-rename-ledger",
            "fix-median-large-file",
            "atomic-variant-payload",
            "config-typed-defaults",
            "fix-stale-verified-note",
        ] {
            assert!(names.contains(&expected), "missing {expected}: {names:?}");
        }
        for fixture in &fixtures {
            assert!(!fixture.kind.trim().is_empty(), "{}", fixture.name);
            assert!(
                fixture.seed_dir.join("Cargo.toml").is_file(),
                "{}: seed has no Cargo.toml",
                fixture.name
            );
        }
    }

    /// The eval preflight must bind every program the check
    /// shell will invoke, not only segment-leading words: a
    /// shipped fixture whose cargo runs only inside
    /// `test "$(cargo run ...)"` passed the preflight on the
    /// `test` builtin alone, so a PATH without cargo burned
    /// every attempt instead of refusing before the first.
    /// Keywords, wrappers, redirections, substitutions, and
    /// comments read as the shell reads them; a mention in
    /// quotes or a comment invokes nothing.
    #[test]
    fn check_programs_binds_every_invoked_program() {
        let cases: &[(&str, &[&str])] = &[
            ("test \"$(cargo run --quiet)\" = hi", &["test", "cargo"]),
            ("test \"$(grep -c x f)\" = 1", &["test", "grep"]),
            ("cargo test\nmissingtool --check", &["cargo", "missingtool"]),
            ("if cargo test; then grep -q x f; fi", &["cargo", "grep"]),
            ("env FOO=1 missingtool", &["env", "missingtool"]),
            ("command cargo test", &["cargo"]),
            ("printf 'x\\n' | cargo run", &["printf", "cargo"]),
            ("sh -c 'missingtool --check'", &["sh", "missingtool"]),
            ("X=$(missingtool); true", &["true", "missingtool"]),
            ("test \"`missingtool`\" = hi", &["test", "missingtool"]),
            ("time cargo test", &["cargo"]),
            ("exec cargo test", &["cargo"]),
            ("{ cargo test; }", &["cargo"]),
            ("! grep -q x f", &["grep"]),
            ("cargo test > out.txt 2> err.log", &["cargo"]),
            (">out.txt cargo test", &["cargo"]),
            ("cargo test 2>&1 | tee log.txt", &["cargo", "tee"]),
            ("echo hi > cargo test", &["echo"]),
            ("for f in a b; do grep -q x \"$f\"; done", &["grep"]),
            ("while grep -q x f; do sleep 1; done", &["grep", "sleep"]),
            ("cargo test # ; missingtool", &["cargo"]),
            ("test '$(cargo run)' = hi", &["test"]),
            ("test $((1 + 2)) = 3", &["test"]),
            (
                "test \"$(printf '%s' \"$(cargo run)\")\" = hi",
                &["test", "printf", "cargo"],
            ),
            ("check_it() { cargo test; }; check_it", &["cargo"]),
            ("cat <<EOF\nhello\nEOF\ngrep -q x f", &["cat", "grep"]),
            ("case x in x) cargo test;; esac", &["cargo"]),
        ];
        for (command, want) in cases {
            assert_eq!(check_programs(command), *want, "{command}");
        }
        // Resolution binds executability and the shell's own
        // builtins: `printf` runs with no PATH at all, a
        // non-executable namesake on PATH is not a program the
        // shell can run, and a workspace-relative path is the
        // seed's or the task's to provide, so the preflight
        // cannot prove it missing.
        assert!(program_resolves("printf", None));
        assert!(program_resolves("[", None));
        assert!(program_resolves("./check.sh", None));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let root = temp_dir("preflight-exec");
            let tool = root.join("missingtool");
            std::fs::write(&tool, "#!/bin/sh\n").unwrap();
            std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o644)).unwrap();
            let path = root.as_os_str();
            assert!(!program_resolves("missingtool", Some(path)));
            assert!(!program_resolves(tool.to_str().unwrap(), None));
            std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(program_resolves("missingtool", Some(path)));
            assert!(program_resolves(tool.to_str().unwrap(), None));
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
